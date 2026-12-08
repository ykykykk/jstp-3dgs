"""SpatialBlockEngine: 2-phase bounded-memory block training with snake-order Halo Sync and streaming PLY merger."""
import gc
import json
import math
import os
from pathlib import Path

import torch
from torch import Tensor

from ..config import JSTP3DGSConfig
from ..core.geometry import SpatialBlock, partition_scene_blocks
from ..core.jstp_priors import SceneScaleCalibration
from ..field.explicit import ExplicitGaussianField
from ..field.ply_io import merge_ply_shards, save_standard_ply
from .trainer import ConsolidationReport, SceneTrainer


def _order_blocks_snake(blocks: list[SpatialBlock], means_cpu: Tensor) -> list[SpatialBlock]:
    """Order spatial blocks along nearest-neighbor spatial traversal to maximize finished-neighbor Halo Sync."""
    if len(blocks) <= 2:
        return list(blocks)
    p_min = means_cpu.min(dim=0).values
    p_max = means_cpu.max(dim=0).values
    centers: list[Tensor] = []
    for b in blocks:
        lo = torch.where(b.interior_min < -1e8, p_min, b.interior_min)
        hi = torch.where(b.interior_max > 1e8, p_max, b.interior_max)
        centers.append(0.5 * (lo + hi))
    # Start from the block with highest view coverage for strongest initial anchor halo
    start = max(range(len(blocks)), key=lambda i: (len(blocks[i].view_ids), -i))
    order = [start]
    rem = set(range(len(blocks))) - {start}
    while rem:
        cur_c = centers[order[-1]]
        nxt = min(rem, key=lambda j: float((centers[j] - cur_c).square().sum().item()))
        order.append(nxt)
        rem.remove(nxt)
    return [blocks[i] for i in order]


def _extract_boundary_halo_cpu(
    baked_int: dict[str, Tensor],
    blk: SpatialBlock,
    means_global_min: Tensor,
    means_global_max: Tensor,
    *,
    halo_ratio: float,
    max_halo_splats: int = 48_000,
    is_2dgs: bool = False,
) -> dict[str, Tensor]:
    """Extract clean, non-oversized refined interior Gaussians near a block's faces for fast Halo Sync."""
    m = baked_int["means"]
    n = int(m.size(0))
    if n == 0:
        return {k: v[:0] for k, v in baked_int.items()}
    lo = torch.where(blk.interior_min < -1e8, means_global_min, blk.interior_min)
    hi = torch.where(blk.interior_max > 1e8, means_global_max, blk.interior_max)
    span = (hi - lo).clamp_min(1e-3)
    band = max(0.10, float(halo_ratio) * 1.15) * span

    # Select points within `band` of any finite (non-outermost) interior boundary face
    near_face = torch.zeros(n, dtype=torch.bool)
    for ax in range(3):
        if float(blk.interior_min[ax].item()) > -1e8:
            near_face |= (m[:, ax] - blk.interior_min[ax]) <= band[ax]
        if float(blk.interior_max[ax].item()) < 1e8:
            near_face |= (blk.interior_max[ax] - m[:, ax]) <= band[ax]

    # Strictly filter out giant sky/overdraw blobs & near-invisible fog before syncing into neighbor blocks!
    sc_all = torch.exp(baked_int["log_scales"].float().clamp(-10.0, 4.5))
    s_max = sc_all[:, :2].max(dim=-1).values if is_2dgs else sc_all.max(dim=-1).values
    s_med = float(s_max.median().item()) if n > 0 else 0.05
    max_halo_s = max(0.08, 8.0 * s_med)
    op_all = torch.sigmoid(baked_int["opacity_logits"].reshape(-1).float())
    clean_face = near_face & (s_max <= max_halo_s) & (op_all >= 0.12)
    idx = clean_face.nonzero(as_tuple=False).squeeze(-1)
    if idx.numel() == 0:
        idx = (near_face & (s_max <= max(0.25, 16.0 * s_med))).nonzero(as_tuple=False).squeeze(-1)
    if idx.numel() > max_halo_splats:
        # Prefer highest-opacity crisp boundary splats when capping halo transfer size
        op = op_all[idx]
        idx = idx[torch.topk(op, k=max_halo_splats).indices]

    sh_dc = baked_int["sh_dc"][idx]
    sh_rest = baked_int["sh_rest"][idx]
    sh_coeffs = torch.cat((sh_dc, sh_rest), dim=1) if sh_rest.numel() > 0 else sh_dc
    return {
        "means": baked_int["means"][idx].contiguous(),
        "quats": baked_int["quats"][idx].contiguous(),
        "log_scales": baked_int["log_scales"][idx].contiguous(),
        "opacity_logits": baked_int["opacity_logits"][idx].contiguous(),
        "sh_coeffs": sh_coeffs.contiguous(),
        "interior_min": blk.interior_min.clone(),
        "interior_max": blk.interior_max.clone(),
    }


def _boxes_overlap(a_min: Tensor, a_max: Tensor, b_min: Tensor, b_max: Tensor) -> bool:
    return bool(((a_min <= b_max) & (b_min <= a_max)).all().item())


class SpatialBlockEngine:
    """Bounded-memory multi-block 3DGS engine with CoarseScaffold, snake-order Halo Sync, and streaming PLY merge."""

    def __init__(self, cfg: JSTP3DGSConfig):
        self.cfg = cfg

    def consolidate_blocks(
        self,
        field,
        images,
        cal: SceneScaleCalibration,
        *,
        admitted_views: list[int],
        out_dir: Path,
        anchor_view: int | None = None,
        stage2_reproj_px: float | None = None,
        track_anchors: dict[int, tuple[Tensor, Tensor]] | None = None,
        stop_after_blocks: int = 0,
        eval_heldout_align: bool = True,
    ) -> tuple[ConsolidationReport, Path]:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        if self.cfg.num_spatial_blocks > 0:
            n_blocks = int(self.cfg.num_spatial_blocks)
        else:
            is_huge_res = (images.width * images.height) > 4_000_000
            if len(admitted_views) < 48 and self.cfg.max_gaussians <= 4_000_000 and not is_huge_res:
                n_blocks = 1
            else:
                n_blocks = max(1, math.ceil(self.cfg.max_gaussians / max(1, self.cfg.block_max_gaussians)))
                if len(admitted_views) < 48 and not is_huge_res:
                    n_blocks = min(n_blocks, 2)

        if n_blocks <= 1:
            single_ckpt = (out_dir / "stage3_single" / "step_ckpt.pt") if self.cfg.resume else None
            rep = SceneTrainer(self.cfg).consolidate(
                field,
                images,
                cal,
                admitted_views=admitted_views,
                anchor_view=anchor_view,
                ckpt_path=single_ckpt,
                block_label="Single",
                stage2_reproj_px=stage2_reproj_px,
                track_anchors=track_anchors,
                eval_heldout_align=eval_heldout_align,
            )
            baked = field.bake_to_standard_gaussians(chunk_size=65536)
            ply_path = save_standard_ply(out_dir / "scene.ply", baked)
            return rep, ply_path

        dev = images.device
        shards_dir = out_dir / "stage3_blocks"
        shards_dir.mkdir(parents=True, exist_ok=True)
        coarse_baked: dict[str, Tensor] | None = None
        coarse_sh_all: Tensor | None = None

        # Phase 1: Coarse Scaffold (cameras geometry-locked by default so zero pose_drift leaks into blocks!)
        if self.cfg.block_coarse_steps > 0:
            coarse_ckpt = shards_dir / "coarse_scaffold.pt"
            resumed_coarse = False
            if self.cfg.resume and coarse_ckpt.is_file():
                try:
                    cs = torch.load(coarse_ckpt, map_location="cpu", weights_only=False)
                    if cs.get("field_type", "explicit") == "explicit" and "field" in cs:
                        field.load_checkpoint_payload(cs["field"], dev)
                        resumed_coarse = True
                        print(f"[Stage 3/3 CoarseScaffold] resumed from {coarse_ckpt.name} (G={field.num_gaussians})", flush=True)
                    del cs
                except Exception as exc:
                    print(f"[Stage 3/3 CoarseScaffold Warning] failed to load {coarse_ckpt.name}: {exc!r} (retraining)", flush=True)
                    resumed_coarse = False

            if not resumed_coarse:
                coarse_cfg = self.cfg.with_overrides(
                    num_spatial_blocks=1,
                    max_gaussians=self.cfg.block_coarse_max_gaussians,
                    consolidation_steps=self.cfg.block_coarse_steps,
                    adc_until_step=max(1, int(0.75 * self.cfg.block_coarse_steps)),
                    coarse_warmup_frac=0.0,
                    progressive_sh=True,
                    mcmc_growth_ratio=max(0.12, self.cfg.mcmc_growth_ratio),
                )
                coarse_step_ckpt = (shards_dir / "coarse_step_ckpt.pt") if self.cfg.resume else None
                SceneTrainer(coarse_cfg).consolidate(
                    field,
                    images,
                    cal,
                    admitted_views=admitted_views,
                    anchor_view=anchor_view,
                    ckpt_path=coarse_step_ckpt,
                    block_label="CoarseScaffold",
                    stage2_reproj_px=stage2_reproj_px,
                    track_anchors=track_anchors,
                    eval_heldout_align=False,
                )
                if self.cfg.resume:
                    cs_tmp = coarse_ckpt.with_name(coarse_ckpt.name + ".tmp")
                    torch.save({"field_type": "explicit", "field": field.checkpoint_payload_cpu()}, cs_tmp)
                    os.replace(cs_tmp, coarse_ckpt)

            with torch.no_grad():
                baked_gpu = field.bake_to_standard_gaussians(chunk_size=65536)
                coarse_baked = {k: v.detach().cpu() for k, v in baked_gpu.items()}
                del baked_gpu
                coarse_sh_all = (
                    torch.cat((coarse_baked["sh_dc"], coarse_baked["sh_rest"]), dim=1)
                    if (field.k_sh > 1 and coarse_baked["sh_rest"].numel() > 0)
                    else coarse_baked["sh_dc"]
                )
                if dev.type == "cuda":
                    torch.cuda.empty_cache()

        poses_cpu = {vid: field.view_pose_w2c(vid).detach().cpu() for vid in admitted_views}
        means_cpu = coarse_baked["means"] if coarse_baked is not None else field.means.detach().cpu()
        means_g_min, means_g_max = means_cpu.min(dim=0).values, means_cpu.max(dim=0).values
        K_part = field.view_K(images.width, images.height).detach().cpu()
        blocks = partition_scene_blocks(
            means_cpu,
            poses_cpu,
            num_blocks=n_blocks,
            halo_ratio=self.cfg.block_halo_ratio,
            K=K_part,
            image_size=(images.width, images.height),
        )
        ordered_blocks = _order_blocks_snake(blocks, means_cpu)
        blk_int_cnts = [
            int(((means_cpu >= b.interior_min.view(1, 3)) & (means_cpu < b.interior_max.view(1, 3))).all(dim=-1).sum().item())
            for b in ordered_blocks
        ]
        print(
            f"[Stage 3/3 BlockPartition+SnakeHaloSync] {len(ordered_blocks)} blocks | "
            f"order={[b.block_id for b in ordered_blocks]} | int_pts={blk_int_cnts} | views={[len(b.view_ids) for b in ordered_blocks]}",
            flush=True,
        )

        manifest_path = shards_dir / "manifest.json"
        completed: dict[int, dict] = {}
        if self.cfg.resume and manifest_path.exists():
            try:
                old_mf = json.loads(manifest_path.read_text(encoding="utf-8"))
                for rec in old_mf.get("blocks", []):
                    sp = Path(rec["shard"])
                    if not sp.is_file():
                        sp = shards_dir / sp.name
                    if sp.is_file():
                        completed[int(rec["block_id"])] = {**rec, "shard": sp.name}
            except Exception as exc:
                print(f"[Stage 3/3 Manifest Warning] failed to load {manifest_path.name}: {exc!r} (restarting manifest)", flush=True)
                completed = {}

        snap = field.checkpoint_payload_cpu()
        init_focal = float(torch.exp(snap["log_focal"][0]).item())
        k1_f, k2_f = float(snap["distortion"][0].item()), float(snap["distortion"][1].item())
        admitted_set = set(admitted_views)
        block_by_id = {b.block_id: b for b in blocks}

        agg_stats = {
            "adc_events": 0, "geom_splits": 0, "geom_clones": 0, "pruned": 0,
            "mcmc_relocated": 0, "app_conflict_boosts": 0,
            "psnr_sum": 0.0, "heldout_psnr_list": [], "heldout_aligned_list": [],
            "alpha_sum": 0.0, "peak_vram": 0.0, "backend_used": "torch_tile", "batch_views": 1,
            "gpu_util_means": [], "gpu_util_maxs": [], "mem_util_means": [], "power_means": [],
        }
        shard_paths: list[Path] = []
        global_held_set = (
            {v for v in admitted_views if v % self.cfg.holdout_every == (int(self.cfg.holdout_offset) % self.cfg.holdout_every)}
            if (self.cfg.holdout_every > 0 and len(admitted_views) >= 4)
            else set()
        )
        finished_ids: set[int] = set(completed.keys())
        blocks_trained_now = 0

        for seq_pos, blk in enumerate(ordered_blocks):
            shard_p = shards_dir / f"block_{blk.block_id:03d}.ply"
            halo_p = shards_dir / f"block_{blk.block_id:03d}_halo.pt"
            if blk.block_id in completed and shard_p.is_file():
                rec = completed[blk.block_id]
                shard_paths.append(shard_p)
                agg_stats["adc_events"] += int(rec.get("adc_events", 0))
                agg_stats["geom_splits"] += int(rec.get("geom_splits", 0))
                agg_stats["geom_clones"] += int(rec.get("geom_clones", 0))
                agg_stats["pruned"] += int(rec.get("pruned", 0))
                agg_stats["mcmc_relocated"] += int(rec.get("mcmc_relocated", 0))
                agg_stats["app_conflict_boosts"] += int(rec.get("app_conflict_boosts", 0))
                agg_stats["psnr_sum"] += float(rec.get("train_psnr", 0.0))
                if rec.get("heldout_psnr") is not None:
                    agg_stats["heldout_psnr_list"].append(float(rec["heldout_psnr"]))
                if rec.get("heldout_psnr_pose_aligned") is not None:
                    agg_stats["heldout_aligned_list"].append(float(rec["heldout_psnr_pose_aligned"]))
                agg_stats["alpha_sum"] += float(rec.get("mean_alpha", 1.0))
                agg_stats["peak_vram"] = max(agg_stats["peak_vram"], float(rec.get("peak_vram_mb", 0.0)))
                agg_stats["backend_used"] = str(rec.get("backend_used", agg_stats["backend_used"]))
                agg_stats["batch_views"] = max(agg_stats["batch_views"], int(rec.get("batch_views", 1)))
                u_rec = rec.get("gpu_util_summary") or {}
                if u_rec.get("gpu_util_mean_pct") is not None:
                    agg_stats["gpu_util_means"].append(float(u_rec["gpu_util_mean_pct"]))
                if u_rec.get("gpu_util_max_pct") is not None:
                    agg_stats["gpu_util_maxs"].append(float(u_rec["gpu_util_max_pct"]))
                if u_rec.get("mem_util_mean_pct") is not None:
                    agg_stats["mem_util_means"].append(float(u_rec["mem_util_mean_pct"]))
                if u_rec.get("power_mean_w") is not None:
                    agg_stats["power_means"].append(float(u_rec["power_mean_w"]))
                continue

            hmin, hmax = blk.halo_min.view(1, 3), blk.halo_max.view(1, 3)
            hal_mask = ((snap["means"] >= hmin) & (snap["means"] <= hmax)).all(dim=-1)

            # Halo Sync: load high-res refined boundary halos from adjacent ALREADY-finished neighbors!
            synced_halos: list[dict[str, Tensor]] = []
            superseded_mask = torch.zeros(snap["means"].size(0), dtype=torch.bool)
            for fid in sorted(finished_ids):
                if fid == blk.block_id:
                    continue
                f_blk = block_by_id.get(fid)
                f_halo_p = shards_dir / f"block_{fid:03d}_halo.pt"
                if f_blk is None or not f_halo_p.is_file():
                    continue
                if not _boxes_overlap(blk.halo_min, blk.halo_max, f_blk.interior_min, f_blk.interior_max):
                    continue
                try:
                    hd = torch.load(f_halo_p, map_location="cpu", weights_only=False)
                    if hd["means"].size(0) > 0:
                        synced_halos.append(hd)
                        # Only points inside finished neighbor's interior AND inside current block's halo are replaced by hd!
                        # Finished neighbor's deep interior stays in coarse_ctx_mask so distant background has ZERO holes.
                        in_fin = ((snap["means"] >= f_blk.interior_min.view(1, 3)) & (snap["means"] < f_blk.interior_max.view(1, 3))).all(dim=-1)
                        superseded_mask |= (in_fin & hal_mask)
                except Exception as exc:
                    print(f"[Stage 3/3 HaloSync Warning] skipped corrupted halo {f_halo_p.name}: {exc!r}", flush=True)
                    continue

            # Trainable active points = halo points NOT already superseded by a finished neighbor's high-res halo
            active_mask = hal_mask & (~superseded_mask)
            hal_idx = active_mask.nonzero(as_tuple=False).squeeze(-1)
            if hal_idx.numel() < min(64, snap["means"].size(0)):
                hal_idx = hal_mask.nonzero(as_tuple=False).squeeze(-1)
            if hal_idx.numel() < min(64, snap["means"].size(0)):
                center_b = 0.5 * (
                    torch.where(hmin < -1e8, means_g_min.view(1, 3), hmin)
                    + torch.where(hmax > 1e8, means_g_max.view(1, 3), hmax)
                )
                hal_idx = torch.topk((snap["means"] - center_b).norm(dim=-1), k=min(64, snap["means"].size(0)), largest=False).indices
                active_mask = torch.zeros(snap["means"].size(0), dtype=torch.bool)
                active_mask[hal_idx] = True

            # Build frozen exterior context = [finished neighbors' high-res boundary halos] + [remaining coarse scaffold]
            ctx_gpu: dict[str, Tensor] | None = None
            if self.cfg.block_context_splats and (synced_halos or (coarse_baked is not None and coarse_sh_all is not None)):
                ctx_parts: dict[str, list[Tensor]] = {k: [] for k in ("means", "quats", "log_scales", "opacity_logits", "sh_coeffs")}
                n_synced = 0
                for hd in synced_halos:
                    n_synced += int(hd["means"].size(0))
                    for k in ctx_parts:
                        ctx_parts[k].append(hd[k])
                if coarse_baked is not None and coarse_sh_all is not None:
                    # Keep clean (non-oversized) coarse scaffold everywhere outside active trainable splats AND outside finished neighbor interiors
                    cs_sc = torch.exp(coarse_baked["log_scales"].float().clamp(-10.0, 4.5))
                    cs_smax = cs_sc[:, :2].max(dim=-1).values if getattr(self.cfg, "surface_mode", "3dgs") == "2dgs" else cs_sc.max(dim=-1).values
                    cs_med = float(cs_smax.median().item()) if cs_smax.numel() > 0 else 0.05
                    coarse_ctx_mask = (~active_mask) & (~superseded_mask) & (cs_smax <= max(0.15, 10.0 * cs_med))
                    if coarse_ctx_mask.any():
                        ctx_parts["means"].append(coarse_baked["means"][coarse_ctx_mask])
                        ctx_parts["quats"].append(coarse_baked["quats"][coarse_ctx_mask])
                        ctx_parts["log_scales"].append(coarse_baked["log_scales"][coarse_ctx_mask])
                        ctx_parts["opacity_logits"].append(coarse_baked["opacity_logits"][coarse_ctx_mask])
                        ctx_parts["sh_coeffs"].append(coarse_sh_all[coarse_ctx_mask])
                if ctx_parts["means"]:
                    ctx_gpu = {k: torch.cat(v, dim=0).to(dev) for k, v in ctx_parts.items()}
                    if n_synced > 0:
                        print(
                            f"[Stage 3/3 HaloSync Block {seq_pos + 1}/{len(ordered_blocks)} (id={blk.block_id})] "
                            f"synced {n_synced} high-res boundary splats from {len(synced_halos)} finished neighbor(s)",
                            flush=True,
                        )
            synced_halos.clear()

            b_views = [v for v in blk.view_ids if v in admitted_set] or list(admitted_views)
            local_field = ExplicitGaussianField(
                means=snap["means"][hal_idx],
                quats=snap["quats"][hal_idx],
                log_scales=snap["log_scales"][hal_idx],
                opacity_logits=snap["opacity_logits"][hal_idx],
                sh_dc=snap["sh_dc"][hal_idx],
                sh_rest=snap["sh_rest"][hal_idx],
                num_views=len(images),
                init_focal=init_focal,
                sh_degree=field.sh_degree,
                use_exposure=field.use_exposure,
                k1=k1_f,
                k2=k2_f,
            ).to(dev)
            with torch.no_grad():
                local_field.log_focal.copy_(snap["log_focal"].to(dev))
                local_field.cam_rotvec.copy_(snap["cam_rotvec"].to(dev))
                local_field.cam_trans.copy_(snap["cam_trans"].to(dev))
                local_field.exp_gain.copy_(snap["exp_gain"].to(dev))
                local_field.exp_bias.copy_(snap["exp_bias"].to(dev))
                for bv in b_views:
                    local_field.view_admitted[bv] = True

            blk_cfg = self.cfg.with_overrides(
                max_gaussians=self.cfg.block_max_gaussians,
                holdout_every=0,
                progressive_sh=(False if self.cfg.block_coarse_steps > 0 else self.cfg.progressive_sh),
            )
            b_held = [v for v in b_views if v in global_held_set]
            b_train = [v for v in b_views if v not in global_held_set]
            if not b_train:
                b_held, b_train = [], list(b_views)
            b_anchor = anchor_view if (anchor_view is not None and anchor_view in b_train) else b_train[0]
            blk_ckpt = (shards_dir / f"block_{blk.block_id:03d}_ckpt.pt") if self.cfg.resume else None

            b_rep = SceneTrainer(blk_cfg).consolidate(
                local_field,
                images,
                cal,
                admitted_views=b_views,
                anchor_view=b_anchor,
                ckpt_path=blk_ckpt,
                block_label=f"Block {seq_pos + 1}/{len(ordered_blocks)} (id={blk.block_id})",
                heldout_views_override=b_held,
                freeze_cameras=True,
                freeze_exposure=(self.cfg.block_coarse_steps > 0),
                context_gaussians=ctx_gpu,
                interior_bounds=(blk.interior_min, blk.interior_max),
                halo_bounds=(blk.halo_min, blk.halo_max),
                eval_heldout_align=False,
            )

            baked_int = local_field.extract_interior_baked(blk.interior_min, blk.interior_max, chunk_size=65536)
            save_standard_ply(shard_p, baked_int)
            # Save compact, scale-sanitized high-res boundary halo for downstream snake-ordered neighbor blocks
            halo_cache = _extract_boundary_halo_cpu(
                baked_int, blk, means_g_min, means_g_max,
                halo_ratio=self.cfg.block_halo_ratio,
                max_halo_splats=int(getattr(self.cfg, "halo_max_splats_per_neighbor", 48_000)),
                is_2dgs=(getattr(self.cfg, "surface_mode", "3dgs") == "2dgs"),
            )
            h_tmp = halo_p.with_name(halo_p.name + ".tmp")
            torch.save(halo_cache, h_tmp)
            os.replace(h_tmp, halo_p)
            del halo_cache

            n_int = int(baked_int["means"].size(0))
            shard_paths.append(shard_p)
            finished_ids.add(blk.block_id)

            agg_stats["adc_events"] += b_rep.adc_events
            agg_stats["geom_splits"] += b_rep.geom_splits
            agg_stats["geom_clones"] += b_rep.geom_clones
            agg_stats["pruned"] += b_rep.pruned
            agg_stats["mcmc_relocated"] += b_rep.mcmc_relocated
            agg_stats["app_conflict_boosts"] += b_rep.app_conflict_boosts
            agg_stats["psnr_sum"] += b_rep.train_psnr
            if b_rep.heldout_psnr is not None:
                agg_stats["heldout_psnr_list"].append(b_rep.heldout_psnr)
            if b_rep.heldout_psnr_pose_aligned is not None:
                agg_stats["heldout_aligned_list"].append(b_rep.heldout_psnr_pose_aligned)
            agg_stats["alpha_sum"] += b_rep.mean_alpha
            agg_stats["peak_vram"] = max(agg_stats["peak_vram"], b_rep.peak_vram_mb)
            agg_stats["backend_used"] = b_rep.backend_used
            agg_stats["batch_views"] = max(agg_stats["batch_views"], b_rep.batch_views)
            if b_rep.gpu_util_summary.get("gpu_util_mean_pct") is not None:
                agg_stats["gpu_util_means"].append(float(b_rep.gpu_util_summary["gpu_util_mean_pct"]))
            if b_rep.gpu_util_summary.get("gpu_util_max_pct") is not None:
                agg_stats["gpu_util_maxs"].append(float(b_rep.gpu_util_summary["gpu_util_max_pct"]))
            if b_rep.gpu_util_summary.get("mem_util_mean_pct") is not None:
                agg_stats["mem_util_means"].append(float(b_rep.gpu_util_summary["mem_util_mean_pct"]))
            if b_rep.gpu_util_summary.get("power_mean_w") is not None:
                agg_stats["power_means"].append(float(b_rep.gpu_util_summary["power_mean_w"]))

            completed[blk.block_id] = {
                "block_id": blk.block_id,
                "shard": shard_p.name,
                "num_interior_gaussians": n_int,
                "train_psnr": b_rep.train_psnr,
                "heldout_psnr": b_rep.heldout_psnr,
                "heldout_psnr_pose_aligned": b_rep.heldout_psnr_pose_aligned,
                "mean_alpha": b_rep.mean_alpha,
                "peak_vram_mb": b_rep.peak_vram_mb,
                "backend_used": b_rep.backend_used,
                "batch_views": b_rep.batch_views,
                "adc_events": b_rep.adc_events,
                "geom_splits": b_rep.geom_splits,
                "geom_clones": b_rep.geom_clones,
                "pruned": b_rep.pruned,
                "mcmc_relocated": b_rep.mcmc_relocated,
                "app_conflict_boosts": b_rep.app_conflict_boosts,
                "gpu_util_summary": b_rep.gpu_util_summary,
            }
            mf_tmp = manifest_path.with_name(manifest_path.name + ".tmp")
            mf_tmp.write_text(
                json.dumps({"num_blocks": len(blocks), "blocks": [completed[k] for k in sorted(completed)]}, indent=2),
                encoding="utf-8",
            )
            os.replace(mf_tmp, manifest_path)

            del ctx_gpu, local_field, baked_int
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()

            blocks_trained_now += 1
            if int(stop_after_blocks) > 0 and blocks_trained_now >= int(stop_after_blocks) and len(finished_ids) < len(ordered_blocks):
                print(
                    f"[Stage 3/3 BlockPause] completed {len(finished_ids)}/{len(ordered_blocks)} blocks "
                    f"(trained {blocks_trained_now} this run); pausing cleanly for external backup/resume.",
                    flush=True,
                )
                nb_done = float(max(1, len(finished_ids)))
                held_avg_p = round(sum(agg_stats["heldout_psnr_list"]) / len(agg_stats["heldout_psnr_list"]), 2) if agg_stats["heldout_psnr_list"] else None
                held_al_p = round(sum(agg_stats["heldout_aligned_list"]) / len(agg_stats["heldout_aligned_list"]), 2) if agg_stats["heldout_aligned_list"] else None
                return (
                    ConsolidationReport(
                        steps_run=self.cfg.consolidation_steps * len(finished_ids),
                        adc_events=agg_stats["adc_events"],
                        geom_splits=agg_stats["geom_splits"],
                        geom_clones=agg_stats["geom_clones"],
                        pruned=agg_stats["pruned"],
                        app_conflict_boosts=agg_stats["app_conflict_boosts"],
                        final_gaussians=sum(int(completed[k]["num_interior_gaussians"]) for k in completed),
                        effective_bundle_count=1.0,
                        train_psnr=round(agg_stats["psnr_sum"] / nb_done, 2),
                        heldout_psnr=held_avg_p,
                        heldout_psnr_pose_aligned=held_al_p,
                        peak_vram_mb=round(agg_stats["peak_vram"], 1),
                        mean_alpha=round(agg_stats["alpha_sum"] / nb_done, 4),
                        num_blocks_merged=0,
                        backend_used=agg_stats["backend_used"],
                        history=[],
                        batch_views=agg_stats["batch_views"],
                        gpu_util_summary={},
                        mcmc_relocated=agg_stats["mcmc_relocated"],
                        cameras_frozen=True,
                    ),
                    Path(""),
                )

        # Merge shards in deterministic block_id order
        ordered_shards = [shards_dir / f"block_{b.block_id:03d}.ply" for b in sorted(blocks, key=lambda x: x.block_id)]
        merged_path, total_g = merge_ply_shards(ordered_shards, out_dir / "scene.ply")
        nb = float(max(1, len(blocks)))
        held_avg = round(sum(agg_stats["heldout_psnr_list"]) / len(agg_stats["heldout_psnr_list"]), 2) if agg_stats["heldout_psnr_list"] else None
        held_al_avg = round(sum(agg_stats["heldout_aligned_list"]) / len(agg_stats["heldout_aligned_list"]), 2) if agg_stats["heldout_aligned_list"] else None
        agg_util: dict = {}
        if agg_stats["gpu_util_means"]:
            agg_util["gpu_util_mean_pct"] = round(sum(agg_stats["gpu_util_means"]) / len(agg_stats["gpu_util_means"]), 1)
        if agg_stats["gpu_util_maxs"]:
            agg_util["gpu_util_max_pct"] = round(max(agg_stats["gpu_util_maxs"]), 1)
        if agg_stats["mem_util_means"]:
            agg_util["mem_util_mean_pct"] = round(sum(agg_stats["mem_util_means"]) / len(agg_stats["mem_util_means"]), 1)
        if agg_stats["power_means"]:
            agg_util["power_mean_w"] = round(sum(agg_stats["power_means"]) / len(agg_stats["power_means"]), 1)

        return (
            ConsolidationReport(
                steps_run=self.cfg.consolidation_steps * len(blocks),
                adc_events=agg_stats["adc_events"],
                geom_splits=agg_stats["geom_splits"],
                geom_clones=agg_stats["geom_clones"],
                pruned=agg_stats["pruned"],
                app_conflict_boosts=agg_stats["app_conflict_boosts"],
                final_gaussians=total_g,
                effective_bundle_count=1.0,
                train_psnr=round(agg_stats["psnr_sum"] / nb, 2),
                heldout_psnr=held_avg,
                heldout_psnr_pose_aligned=held_al_avg,
                peak_vram_mb=round(agg_stats["peak_vram"], 1),
                mean_alpha=round(agg_stats["alpha_sum"] / nb, 4),
                num_blocks_merged=len(blocks),
                backend_used=agg_stats["backend_used"],
                history=[],
                batch_views=agg_stats["batch_views"],
                gpu_util_summary=agg_util,
                mcmc_relocated=agg_stats["mcmc_relocated"],
                cameras_frozen=True,
            ),
            merged_path,
        )
