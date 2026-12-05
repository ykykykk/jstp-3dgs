"""SpatialBlockConsolidator: out-of-core spatial block sharding, halo overlap consolidation, and PLY merger."""
import gc
import json
import math
import os
from pathlib import Path

import torch

from ..config import JSTP3DGSConfig
from ..latent_field import JSTPLatentGaussianField
from ..ply_io import merge_ply_shards, save_standard_ply
from ..spatial import partition_scene_blocks
from ..v9_primitives import SceneScaleCalibration
from .joint import ConsolidationReport, JointConsolidator


class SpatialBlockConsolidator:
    """Out-of-core Spatial Block Sharding + Halo-Overlap Consolidation + Streaming Binary PLY Merger."""

    def __init__(self, cfg: JSTP3DGSConfig):
        self.cfg = cfg

    def consolidate_blocks(
        self,
        field: JSTPLatentGaussianField,
        images,
        cal: SceneScaleCalibration,
        *,
        admitted_views: list[int],
        out_dir: Path,
        anchor_view: int | None = None,
    ) -> tuple[ConsolidationReport, Path]:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        n_blocks = (
            self.cfg.num_spatial_blocks
            if self.cfg.num_spatial_blocks > 0
            else max(1, math.ceil(self.cfg.max_gaussians / max(1, self.cfg.block_max_gaussians)))
        )

        if n_blocks <= 1:
            single_ckpt = (out_dir / "stage3_single" / "step_ckpt.pt") if self.cfg.resume else None
            rep = JointConsolidator(self.cfg).consolidate(
                field,
                images,
                cal,
                admitted_views=admitted_views,
                anchor_view=anchor_view,
                ckpt_path=single_ckpt,
                block_label="Single",
            )
            baked = field.bake_to_standard_gaussians(chunk_size=65536)
            ply_path = save_standard_ply(out_dir / "scene.ply", baked)
            return rep, ply_path

        dev = images.device
        shards_dir = out_dir / "stage3_blocks"
        shards_dir.mkdir(parents=True, exist_ok=True)
        coarse_baked: dict[str, torch.Tensor] | None = None
        coarse_sh_all: torch.Tensor | None = None

        if self.cfg.block_coarse_steps > 0:
            coarse_ckpt = shards_dir / "coarse_scaffold.pt"
            _pg_keys = {
                "means", "quats", "base_log_scales", "base_opacity_logits",
                "base_sh_dc", "base_sh_rest", "z_raw", "delta_attr",
            }
            resumed_coarse = False
            if self.cfg.resume and coarse_ckpt.is_file():
                try:
                    cs = torch.load(coarse_ckpt, map_location="cpu", weights_only=False)
                    field._replace_gaussian_tensors(
                        cs["means"].to(dev),
                        cs["quats"].to(dev),
                        cs["base_log_scales"].to(dev),
                        cs["base_opacity_logits"].to(dev),
                        cs["base_sh_dc"].to(dev),
                        cs["base_sh_rest"].to(dev),
                        cs["z_raw"].to(dev),
                        cs["delta_attr"].to(dev),
                    )
                    non_pg = {k: v.to(dev) for k, v in cs["non_pg_state"].items()}
                    field.load_state_dict(non_pg, strict=False)
                    resumed_coarse = True
                    print(
                        f"[Stage 3/3 CoarseScaffold] resumed from {coarse_ckpt.name} (G={field.num_gaussians})",
                        flush=True,
                    )
                    del cs
                except Exception:
                    resumed_coarse = False

            if not resumed_coarse:
                coarse_cfg = self.cfg.with_overrides(
                    num_spatial_blocks=1,
                    max_gaussians=self.cfg.block_coarse_max_gaussians,
                    consolidation_steps=self.cfg.block_coarse_steps,
                    adc_until_step=max(1, int(0.75 * self.cfg.block_coarse_steps)),
                    coarse_warmup_frac=0.10,
                    progressive_sh=True,
                    mcmc_growth_ratio=max(0.12, self.cfg.mcmc_growth_ratio),
                )
                coarse_step_ckpt = (shards_dir / "coarse_step_ckpt.pt") if self.cfg.resume else None
                JointConsolidator(coarse_cfg).consolidate(
                    field,
                    images,
                    cal,
                    admitted_views=admitted_views,
                    anchor_view=anchor_view,
                    ckpt_path=coarse_step_ckpt,
                    block_label="CoarseScaffold",
                )
                if self.cfg.resume:
                    cs_tmp = coarse_ckpt.with_name(coarse_ckpt.name + ".tmp")
                    torch.save(
                        {
                            "means": field.means.detach().cpu(),
                            "quats": field.quats.detach().cpu(),
                            "base_log_scales": field.base_log_scales.detach().cpu(),
                            "base_opacity_logits": field.base_opacity_logits.detach().cpu(),
                            "base_sh_dc": field.base_sh_dc.detach().cpu(),
                            "base_sh_rest": field.base_sh_rest.detach().cpu(),
                            "z_raw": field.z_raw.detach().cpu(),
                            "delta_attr": field.delta_attr.detach().cpu(),
                            "non_pg_state": {
                                k: val.detach().cpu()
                                for k, val in field.state_dict().items()
                                if k not in _pg_keys
                            },
                        },
                        cs_tmp,
                    )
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
        K_part = field.view_K(images.width, images.height).detach().cpu()
        blocks = partition_scene_blocks(
            means_cpu,
            poses_cpu,
            num_blocks=n_blocks,
            halo_ratio=self.cfg.block_halo_ratio,
            K=K_part,
            image_size=(images.width, images.height),
        )
        blk_int_cnts = [
            int(((means_cpu >= b.interior_min.view(1, 3)) & (means_cpu < b.interior_max.view(1, 3))).all(dim=-1).sum().item())
            for b in blocks
        ]
        print(
            f"[Stage 3/3 BlockPartition] {len(blocks)} blocks | int_pts={blk_int_cnts} | views={[len(b.view_ids) for b in blocks]}",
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
            except Exception:
                completed = {}

        # Snapshot CPU global initialization state so VRAM holds only 1 block at a time
        snap = {
            "means": means_cpu,
            "quats": field.quats.detach().cpu(),
            "log_scales": field.base_log_scales.detach().cpu(),
            "op_logits": field.base_opacity_logits.detach().cpu(),
            "sh_dc": field.base_sh_dc.detach().cpu(),
            "sh_rest": field.base_sh_rest.detach().cpu(),
            "z_raw": field.z_raw.detach().cpu(),
            "omega0": field.omega0.detach().cpu(),
            "omega_P": field.omega_P.detach().cpu(),
            "omega_Q": field.omega_Q.detach().cpu(),
            "bundle_tau": field.bundle_tau.detach().cpu(),
            "moe": {k: v.detach().cpu() for k, v in field.moe.state_dict().items()},
            "write_U": field.write_U.detach().cpu(),
            "write_V": field.write_V.detach().cpu(),
            "log_focal": field.log_focal.detach().cpu(),
            "cam_rotvec": field.cam_rotvec.detach().cpu(),
            "cam_trans": field.cam_trans.detach().cpu(),
            "exp_gain": field.exp_gain.detach().cpu(),
            "exp_bias": field.exp_bias.detach().cpu(),
        }
        init_focal = float(torch.exp(snap["log_focal"][0]).item())
        admitted_set = set(admitted_views)

        agg_stats = {
            "rigid_lock_events": 0,
            "adc_events": 0,
            "geom_splits": 0,
            "geom_clones": 0,
            "pruned": 0,
            "mcmc_relocated": 0,
            "app_conflict_boosts": 0,
            "reciprocal_trials": 0,
            "reciprocal_mutual_pulls": 0,
            "reciprocal_mutual_pushes": 0,
            "agem_projections": 0,
            "psnr_sum": 0.0,
            "heldout_psnr_list": [],
            "heldout_aligned_list": [],
            "alpha_sum": 0.0,
            "neff_sum": 0.0,
            "peak_vram": 0.0,
            "backend_used": "torch_tile",
            "batch_views": 1,
            "gpu_util_means": [],
            "gpu_util_maxs": [],
            "mem_util_means": [],
            "power_means": [],
        }
        shard_paths: list[Path] = []
        global_held_set = (
            {
                v
                for idx, v in enumerate(admitted_views)
                if idx % self.cfg.holdout_every == (int(self.cfg.holdout_offset) % self.cfg.holdout_every)
            }
            if (self.cfg.holdout_every > 0 and len(admitted_views) >= 4)
            else set()
        )

        for blk in blocks:
            shard_p = shards_dir / f"block_{blk.block_id:03d}.ply"
            if blk.block_id in completed and shard_p.is_file():
                rec = completed[blk.block_id]
                shard_paths.append(shard_p)
                agg_stats["rigid_lock_events"] += int(rec.get("rigid_lock_events", 0))
                agg_stats["adc_events"] += int(rec.get("adc_events", 0))
                agg_stats["geom_splits"] += int(rec.get("geom_splits", 0))
                agg_stats["geom_clones"] += int(rec.get("geom_clones", 0))
                agg_stats["pruned"] += int(rec.get("pruned", 0))
                agg_stats["mcmc_relocated"] += int(rec.get("mcmc_relocated", 0))
                agg_stats["app_conflict_boosts"] += int(rec.get("app_conflict_boosts", 0))
                agg_stats["reciprocal_trials"] += int(rec.get("reciprocal_trials", 0))
                agg_stats["reciprocal_mutual_pulls"] += int(rec.get("reciprocal_mutual_pulls", 0))
                agg_stats["reciprocal_mutual_pushes"] += int(rec.get("reciprocal_mutual_pushes", 0))
                agg_stats["agem_projections"] += int(rec.get("agem_projections", 0))
                agg_stats["psnr_sum"] += float(rec.get("train_psnr", 0.0))
                if rec.get("heldout_psnr") is not None:
                    agg_stats["heldout_psnr_list"].append(float(rec["heldout_psnr"]))
                if rec.get("heldout_psnr_pose_aligned") is not None:
                    agg_stats["heldout_aligned_list"].append(float(rec["heldout_psnr_pose_aligned"]))
                agg_stats["alpha_sum"] += float(rec.get("mean_alpha", 1.0))
                agg_stats["neff_sum"] += float(rec.get("n_eff", 1.0))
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

            hmin = blk.halo_min.view(1, 3)
            hmax = blk.halo_max.view(1, 3)
            hal_mask = ((snap["means"] >= hmin) & (snap["means"] <= hmax)).all(dim=-1)
            hal_idx = hal_mask.nonzero(as_tuple=False).squeeze(-1)
            if hal_idx.numel() < min(64, snap["means"].size(0)):
                center_b = 0.5 * (
                    torch.where(hmin < -1e8, snap["means"].min(0, keepdim=True).values, hmin)
                    + torch.where(hmax > 1e8, snap["means"].max(0, keepdim=True).values, hmax)
                )
                d_b = (snap["means"] - center_b).norm(dim=-1)
                hal_idx = torch.topk(d_b, k=min(64, snap["means"].size(0)), largest=False).indices
                hal_mask = torch.zeros(snap["means"].size(0), dtype=torch.bool)
                hal_mask[hal_idx] = True

            ctx_gpu: dict[str, torch.Tensor] | None = None
            if self.cfg.block_context_splats and coarse_baked is not None and coarse_sh_all is not None:
                ctx_mask = ~hal_mask
                if ctx_mask.any():
                    ctx_gpu = {
                        "means": coarse_baked["means"][ctx_mask].to(dev),
                        "quats": coarse_baked["quats"][ctx_mask].to(dev),
                        "log_scales": coarse_baked["log_scales"][ctx_mask].to(dev),
                        "opacity_logits": coarse_baked["opacity_logits"][ctx_mask].to(dev),
                        "sh_coeffs": coarse_sh_all[ctx_mask].to(dev),
                    }

            b_views = [v for v in blk.view_ids if v in admitted_set]
            if not b_views:
                b_views = list(admitted_views)

            local_field = JSTPLatentGaussianField(
                means=snap["means"][hal_idx],
                quats=snap["quats"][hal_idx],
                log_scales=snap["log_scales"][hal_idx],
                opacity_logits=snap["op_logits"][hal_idx],
                sh_dc=snap["sh_dc"][hal_idx],
                num_views=len(images),
                init_focal=init_focal,
                sh_degree=field.sh_degree,
                addr_dim=field.addr_dim,
                spec_dim=field.spec_dim,
                omega_rank=field.omega_rank,
                num_experts=field.moe.num_experts,
                top_k_experts=field.moe.top_k,
                use_exposure=field.use_exposure,
                use_transient_mask=field.use_transient_mask,
                use_sparse_delta=field.use_sparse_delta,
                seed=self.cfg.seed + blk.block_id * 17,
            ).to(dev)

            with torch.no_grad():
                local_field.base_sh_rest.copy_(snap["sh_rest"][hal_idx].to(dev))
                local_field.z_raw.copy_(snap["z_raw"][hal_idx].to(dev))
                local_field.omega0.copy_(snap["omega0"].to(dev))
                local_field.omega_P.copy_(snap["omega_P"].to(dev))
                local_field.omega_Q.copy_(snap["omega_Q"].to(dev))
                local_field.bundle_tau.copy_(snap["bundle_tau"].to(dev))
                local_field.moe.load_state_dict({k: v.to(dev) for k, v in snap["moe"].items()})
                local_field.write_U.copy_(snap["write_U"].to(dev))
                local_field.write_V.copy_(snap["write_V"].to(dev))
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
                b_held = []
                b_train = list(b_views)
            b_anchor = anchor_view if (anchor_view is not None and anchor_view in b_train) else b_train[0]
            blk_ckpt = (shards_dir / f"block_{blk.block_id:03d}_ckpt.pt") if self.cfg.resume else None
            b_rep = JointConsolidator(blk_cfg).consolidate(
                local_field,
                images,
                cal,
                admitted_views=b_views,
                anchor_view=b_anchor,
                pose_reg_weight=0.02,
                ckpt_path=blk_ckpt,
                block_label=f"Block {blk.block_id + 1}/{len(blocks)}",
                heldout_views_override=b_held,
                freeze_cameras=True,
                context_gaussians=ctx_gpu,
                interior_bounds=(blk.interior_min, blk.interior_max),
                halo_bounds=(blk.halo_min, blk.halo_max),
            )

            baked_int = local_field.extract_interior_baked(blk.interior_min, blk.interior_max, chunk_size=65536)
            save_standard_ply(shard_p, baked_int)
            n_int = int(baked_int["means"].size(0))
            shard_paths.append(shard_p)

            agg_stats["rigid_lock_events"] += b_rep.rigid_lock_events
            agg_stats["adc_events"] += b_rep.adc_events
            agg_stats["geom_splits"] += b_rep.geom_splits
            agg_stats["geom_clones"] += b_rep.geom_clones
            agg_stats["pruned"] += b_rep.pruned
            agg_stats["mcmc_relocated"] += b_rep.mcmc_relocated
            agg_stats["app_conflict_boosts"] += b_rep.app_conflict_boosts
            agg_stats["reciprocal_trials"] += b_rep.reciprocal_trials
            agg_stats["reciprocal_mutual_pulls"] += b_rep.reciprocal_mutual_pulls
            agg_stats["reciprocal_mutual_pushes"] += b_rep.reciprocal_mutual_pushes
            agg_stats["agem_projections"] += b_rep.agem_projections
            agg_stats["psnr_sum"] += b_rep.train_psnr
            if b_rep.heldout_psnr is not None:
                agg_stats["heldout_psnr_list"].append(b_rep.heldout_psnr)
            if b_rep.heldout_psnr_pose_aligned is not None:
                agg_stats["heldout_aligned_list"].append(b_rep.heldout_psnr_pose_aligned)
            agg_stats["alpha_sum"] += b_rep.mean_alpha
            agg_stats["neff_sum"] += b_rep.effective_bundle_count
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
                "n_eff": b_rep.effective_bundle_count,
                "peak_vram_mb": b_rep.peak_vram_mb,
                "backend_used": b_rep.backend_used,
                "batch_views": b_rep.batch_views,
                "rigid_lock_events": b_rep.rigid_lock_events,
                "adc_events": b_rep.adc_events,
                "geom_splits": b_rep.geom_splits,
                "geom_clones": b_rep.geom_clones,
                "pruned": b_rep.pruned,
                "mcmc_relocated": b_rep.mcmc_relocated,
                "app_conflict_boosts": b_rep.app_conflict_boosts,
                "reciprocal_trials": b_rep.reciprocal_trials,
                "reciprocal_mutual_pulls": b_rep.reciprocal_mutual_pulls,
                "reciprocal_mutual_pushes": b_rep.reciprocal_mutual_pushes,
                "agem_projections": b_rep.agem_projections,
                "gpu_util_summary": b_rep.gpu_util_summary,
            }
            mf_tmp = manifest_path.with_name(manifest_path.name + ".tmp")
            mf_tmp.write_text(
                json.dumps(
                    {
                        "num_blocks": len(blocks),
                        "blocks": [completed[k] for k in sorted(completed.keys())],
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            os.replace(mf_tmp, manifest_path)

            del ctx_gpu, local_field, baked_int
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()

        merged_path, total_g = merge_ply_shards(shard_paths, out_dir / "scene.ply")
        nb = float(max(1, len(blocks)))
        held_avg = (
            round(sum(agg_stats["heldout_psnr_list"]) / len(agg_stats["heldout_psnr_list"]), 2)
            if agg_stats["heldout_psnr_list"]
            else None
        )
        held_al_avg = (
            round(sum(agg_stats["heldout_aligned_list"]) / len(agg_stats["heldout_aligned_list"]), 2)
            if agg_stats["heldout_aligned_list"]
            else None
        )
        agg_util: dict = {}
        if agg_stats["gpu_util_means"]:
            agg_util["gpu_util_mean_pct"] = round(sum(agg_stats["gpu_util_means"]) / len(agg_stats["gpu_util_means"]), 1)
        if agg_stats["gpu_util_maxs"]:
            agg_util["gpu_util_max_pct"] = round(max(agg_stats["gpu_util_maxs"]), 1)
        if agg_stats["mem_util_means"]:
            agg_util["mem_util_mean_pct"] = round(sum(agg_stats["mem_util_means"]) / len(agg_stats["mem_util_means"]), 1)
        if agg_stats["power_means"]:
            agg_util["power_mean_w"] = round(sum(agg_stats["power_means"]) / len(agg_stats["power_means"]), 1)

        agg_rep = ConsolidationReport(
            steps_run=self.cfg.consolidation_steps * len(blocks),
            rigid_lock_events=agg_stats["rigid_lock_events"],
            adc_events=agg_stats["adc_events"],
            geom_splits=agg_stats["geom_splits"],
            geom_clones=agg_stats["geom_clones"],
            pruned=agg_stats["pruned"],
            app_conflict_boosts=agg_stats["app_conflict_boosts"],
            reciprocal_trials=agg_stats["reciprocal_trials"],
            reciprocal_mutual_pulls=agg_stats["reciprocal_mutual_pulls"],
            reciprocal_mutual_pushes=agg_stats["reciprocal_mutual_pushes"],
            agem_projections=agg_stats["agem_projections"],
            final_gaussians=total_g,
            effective_bundle_count=round(agg_stats["neff_sum"] / nb, 2),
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
        )
        return agg_rep, merged_path
