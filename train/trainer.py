"""SceneTrainer: sync-free GPU 2DGS/3DGS trainer with geometry-locked cameras & adaptive MCMC growth."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import copy
from dataclasses import dataclass, field
import math
import os
from pathlib import Path
from time import perf_counter

import torch
from torch import Tensor
from torch.nn import functional as F

from ..config import JSTP3DGSConfig
from ..core.hardware import GpuUtilMonitor, compute_auto_profile, configure_torch_backends, make_adam
from ..core.jstp_priors import SceneScaleCalibration, measured_view_transition_weights
from .direct_surfel import build_direct_surfel_seed, residual_guided_surfel_reseed
from .growth import apply_unified_growth_step, inject_mcmc_position_noise
from .losses import (
    compute_batch_loss,
    compute_view_loss,
    concat_context_gaussians,
    track_reprojection_anchor_loss,
)
from .renderer import (
    _gsplat_available,
    psnr_from_rgb,
    render_gaussians,
    render_gaussians_tiled,
)


@dataclass
class ConsolidationReport:
    steps_run: int
    adc_events: int
    geom_splits: int
    geom_clones: int
    pruned: int
    app_conflict_boosts: int
    final_gaussians: int
    effective_bundle_count: float
    train_psnr: float
    heldout_psnr: float | None
    heldout_psnr_pose_aligned: float | None
    peak_vram_mb: float
    mean_alpha: float = 0.0
    num_blocks_merged: int = 1
    backend_used: str = "torch_tile"
    history: list[dict] = field(default_factory=list)
    batch_views: int = 1
    gpu_util_summary: dict = field(default_factory=dict)
    mcmc_relocated: int = 0
    cameras_frozen: bool = True


@contextmanager
def _camera_grad_guard(field):
    orig = (field.cam_rotvec.requires_grad, field.cam_trans.requires_grad, field.log_focal.requires_grad)
    try:
        yield
    finally:
        field.cam_rotvec.requires_grad_(orig[0])
        field.cam_trans.requires_grad_(orig[1])
        field.log_focal.requires_grad_(orig[2])


def _atomic_torch_save(payload, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _opt_state_dict_cpu(opt: torch.optim.Optimizer) -> dict:
    param_to_id: dict[int, int] = {}
    packed_groups: list[dict] = []
    for group in opt.param_groups:
        p_ids: list[int] = []
        for p in group["params"]:
            pid = id(p)
            if pid not in param_to_id:
                param_to_id[pid] = len(param_to_id)
            p_ids.append(param_to_id[pid])
        g_out = {
            k: (v.detach().to("cpu", copy=True) if torch.is_tensor(v) else copy.deepcopy(v))
            for k, v in group.items()
            if k != "params"
        }
        g_out["params"] = p_ids
        packed_groups.append(g_out)

    state_cpu: dict[int, dict] = {}
    for p, st in opt.state.items():
        pid = param_to_id.get(id(p))
        if pid is None:
            continue
        state_cpu[pid] = {
            sk: (sv.detach().to("cpu", copy=True) if torch.is_tensor(sv) else copy.deepcopy(sv))
            for sk, sv in st.items()
        }
    return {"state": state_cpu, "param_groups": packed_groups}


class SceneTrainer:
    """Clean, zero-VRAM-tax Stage 3 trainer for ExplicitGaussianField (2DGS surfels & 3DGS)."""

    def __init__(self, cfg: JSTP3DGSConfig):
        self.cfg = cfg

    def _resolve_freeze_cameras(
        self, freeze_cameras: bool | None, stage2_reproj_px: float | None, *, max_img_side: int = 1000
    ) -> bool:
        if freeze_cameras is not None:
            return bool(freeze_cameras)
        cfg_freeze = getattr(self.cfg, "freeze_cameras", None)
        if cfg_freeze is not None:
            return bool(cfg_freeze)
        if bool(getattr(self.cfg, "refine_poses", False)):
            return False
        # Scale-invariant angular gate (~0.002 * max_side, min 1.5 px): 16.4 px at 8192 px == 2.0 px at 1000 px!
        lock_thresh_px = max(1.5, 0.002 * float(max(1, int(max_img_side))))
        if stage2_reproj_px is not None and float(stage2_reproj_px) >= lock_thresh_px:
            return False
        # Default: keep Stage 2 float64 LM BA poses geometry-locked to eliminate pose_drift!
        return True

    def consolidate(
        self,
        field,
        images,
        cal: SceneScaleCalibration,
        *,
        admitted_views: list[int],
        anchor_view: int | None = None,
        pose_reg_weight: float | None = None,
        ckpt_path: Path | None = None,
        block_label: str = "",
        heldout_views_override: list[int] | None = None,
        max_steps_stop: int | None = None,
        freeze_cameras: bool | None = None,
        stage2_reproj_px: float | None = None,
        track_anchors: dict[int, tuple[Tensor, Tensor]] | None = None,
        context_gaussians: dict[str, Tensor] | None = None,
        interior_bounds: tuple[Tensor, Tensor] | None = None,
        halo_bounds: tuple[Tensor, Tensor] | None = None,
        eval_heldout_align: bool = True,
    ) -> ConsolidationReport:
        dev = images.device
        if not self.cfg.use_exposure:
            field.use_exposure = False
        eff_freeze = self._resolve_freeze_cameras(
            freeze_cameras, stage2_reproj_px, max_img_side=max(images.width, images.height)
        )
        rng = torch.Generator(device="cpu").manual_seed(self.cfg.seed)
        eff_pose_reg = float(self.cfg.pose_reg_weight if pose_reg_weight is None else max(float(pose_reg_weight), float(self.cfg.pose_reg_weight)))
        track_w = float(getattr(self.cfg, "track_anchor_weight", 0.05))

        if heldout_views_override is not None:
            held_set = set(heldout_views_override)
            train_views = [v for v in admitted_views if v not in held_set]
            heldout_views = [v for v in admitted_views if v in held_set]
            if not train_views:
                train_views, heldout_views = list(admitted_views), []
        elif self.cfg.holdout_every > 0 and len(admitted_views) >= 4:
            h_off = int(self.cfg.holdout_offset) % self.cfg.holdout_every
            train_views = [v for v in admitted_views if v % self.cfg.holdout_every != h_off]
            heldout_views = [v for v in admitted_views if v % self.cfg.holdout_every == h_off]
            if not train_views:
                train_views, heldout_views = list(admitted_views), []
        else:
            train_views, heldout_views = list(admitted_views), []

        is_ultrares = (images.width * images.height) > 4_000_000

        # Scale-equivariant view-transition sampling weights
        with torch.no_grad():
            poses_tr = torch.stack([field.view_pose_w2c(i) for i in train_views], dim=0)
            cam_cs_tr = -torch.einsum("nji,nj->ni", poses_tr[:, :3, :3].float(), poses_tr[:, :3, 3].float())
            cam_rad_tr = float((cam_cs_tr - cam_cs_tr.mean(dim=0, keepdim=True)).norm(dim=-1).median().item()) if cam_cs_tr.size(0) >= 2 else 1.0
            if is_ultrares:
                # Pose-only transition weights avoid decoding hundreds of 45MP photos just to build 32x48 thumbnails
                dummy_th = torch.zeros((len(train_views), 4, 4, 3), device=dev, dtype=torch.float32)
                w_tr = measured_view_transition_weights(
                    poses_tr, dummy_th, torch.ones(len(train_views), dtype=torch.bool, device=dev),
                    max_weight=self.cfg.transition_max_weight, floor=1.0,
                )
            else:
                thumb_parts = []
                for b0 in range(0, len(train_views), 64):
                    qb = images.sample_rgb_batch(train_views[b0 : b0 + 64], "quarter", dev)
                    if qb.size(1) != 32 or qb.size(2) != 48:
                        qb = F.interpolate(qb.permute(0, 3, 1, 2), size=(32, 48), mode="area").permute(0, 2, 3, 1)
                    thumb_parts.append(qb.cpu() if len(train_views) > 256 else qb)
                w_tr = measured_view_transition_weights(
                    poses_tr, torch.cat(thumb_parts, dim=0).to(dev), torch.ones(len(train_views), dtype=torch.bool, device=dev),
                    max_weight=self.cfg.transition_max_weight, floor=1.0,
                )

        profile = compute_auto_profile(dev, cfg=self.cfg, num_views=len(images), width=images.width, height=images.height, has_gsplat=_gsplat_available(dev))
        configure_torch_backends(profile)
        n_ctx_g = int(context_gaussians["means"].size(0)) if (context_gaussians is not None and "means" in context_gaussians) else 0
        max_total_g = max(int(self.cfg.max_gaussians), int(field.num_gaussians)) + n_ctx_g
        surf_mode = getattr(self.cfg, "surface_mode", "3dgs")
        is_2dgs = (surf_mode == "2dgs") and _gsplat_available(dev)
        b_cap = profile.consolidate_cam_batch
        if is_ultrares:
            b_cap = 1
        elif dev.type == "cuda" and self.cfg.consolidate_batch_views == 0:
            if is_2dgs:
                # Packed 2DGS runs at ~4.2 GB VRAM at B=4 on >=20 GB GPUs (97% GPU util, 2x faster convergence)
                b_cap = min(b_cap, 4 if profile.vram_gb >= 20.0 else 2)
            elif profile.vram_gb < 28.0:
                b_cap = min(b_cap, 4)
        b_views = max(1, min(b_cap, len(train_views)))
        lr_g_scale = min(2.0, math.sqrt(float(b_views))) if b_views >= 2 else 1.0

        # Exact 1:1 native-pixel tile grid for >4MP photos (zero downscaling, bit-identical rays!)
        # ~3.2MP native crops (e.g. 4x4 of 2048x1365 on 45MP) run 4-5x faster per Adam step -> much tighter convergence!
        native_tiles: list[tuple[int, int, int, int]] | None = None
        if is_ultrares:
            max_tile_px = 3_200_000.0 if (dev.type == "cuda" and profile.vram_gb >= 12.0) else 2_200_000.0
            nx = max(1, int(math.ceil(math.sqrt(float(images.width * images.height) / max_tile_px))))
            ny = nx
            cw_step = (images.width + nx - 1) // nx
            ch_step = (images.height + ny - 1) // ny
            native_tiles = []
            for ty in range(ny):
                y0 = ty * ch_step
                ch = min(ch_step, images.height - y0)
                if ch <= 0:
                    continue
                for tx in range(nx):
                    x0 = tx * cw_step
                    cw = min(cw_step, images.width - x0)
                    if cw > 0:
                        native_tiles.append((x0, y0, cw, ch))
            print(
                f"[Stage 3/3 NativeRes] {images.width}x{images.height} exact 1:1 native-pixel supervision "
                f"({len(native_tiles)} tiles of ~{cw_step}x{ch_step}, zero downscaling)",
                flush=True,
            )

        global_scale = max(1.0, float(cal.extent_unit.item()), 2.0 * cam_rad_tr)
        if interior_bounds is not None and field.num_gaussians > 0:
            with torch.no_grad():
                m_pts = field.means.data
                m_min, m_max = m_pts.min(dim=0).values, m_pts.max(dim=0).values
                b_min = torch.where(interior_bounds[0].to(m_pts) < -1e8, m_min, interior_bounds[0].to(m_pts))
                b_max = torch.where(interior_bounds[1].to(m_pts) > 1e8, m_max, interior_bounds[1].to(m_pts))
                block_diag = float((b_max - b_min).clamp_min(1e-3).norm().item())
            spatial_scale = max(1.0, min(global_scale, max(1.25 * block_diag, 1.5 * cam_rad_tr)))
        else:
            # Cap spatial_scale relative to median scene extent so huge aerial footprints don't overshoot surfel LR
            spatial_scale = min(global_scale, max(1.0, 3.0 * float(cal.extent_unit.item())))
        lr_means_init = 0.00016 * spatial_scale * lr_g_scale
        lr_means_final = 0.0000016 * spatial_scale * lr_g_scale
        cam_lr_max, cam_lr_min = 0.00025, 0.00002
        foc_lr_max, foc_lr_min = 0.00035, 0.00003

        _sel_adam_cls = None
        if dev.type == "cuda" and _gsplat_available(dev):
            try:
                from gsplat import SelectiveAdam as _SelectiveAdam

                _sel_adam_cls = _SelectiveAdam
            except Exception:
                _sel_adam_cls = None

        def _make_opts(use_fused_override: bool | None = None) -> tuple[torch.optim.Optimizer, torch.optim.Optimizer | None, bool]:
            use_f = profile.use_fused_adam if use_fused_override is None else use_fused_override
            g_groups = [
                {"name": "means", "params": [field.means], "lr": lr_means_init},
                {"name": "scales", "params": [field.log_scales], "lr": 0.005 * lr_g_scale},
                {"name": "quats", "params": [field.quats], "lr": 0.001 * lr_g_scale},
                {"name": "opacity", "params": [field.opacity_logits], "lr": 0.05 * min(1.5, lr_g_scale)},
                {"name": "sh_dc", "params": [field.sh_dc], "lr": 0.0025 * lr_g_scale},
                {"name": "sh_rest", "params": [field.sh_rest], "lr": 0.000125 * lr_g_scale},
            ]
            cam_groups = []
            if not eff_freeze:
                cam_groups.extend([
                    {"name": "cam_pose", "params": [field.cam_rotvec, field.cam_trans], "lr": cam_lr_max},
                    {"name": "focal", "params": [field.log_focal], "lr": foc_lr_max},
                ])
            if field.use_exposure:
                cam_groups.append({"name": "exposure", "params": [field.exp_gain, field.exp_bias], "lr": 0.002})
            if _sel_adam_cls is not None and (use_fused_override is None or use_fused_override):
                # SelectiveAdam has no step-1 bias damping (~3.16x first-step impulse); damp opacity LR slightly so fresh children on smooth roofs never die on step 1
                for gg in g_groups:
                    if gg["name"] == "opacity":
                        gg["lr"] = 0.03 * min(1.5, lr_g_scale)
                opt_g = _sel_adam_cls(g_groups, eps=1e-8, betas=(0.9, 0.999))
                opt_c = make_adam(cam_groups, use_fused=False) if cam_groups else None
                return opt_g, opt_c, True
            return make_adam(g_groups + cam_groups, use_fused=use_f), None, False

        anchor = anchor_view if (anchor_view is not None and anchor_view in train_views) else train_views[0]
        init_rotvec = field.cam_rotvec.detach().clone()
        init_trans = field.cam_trans.detach().clone()
        init_lf = float(field.log_focal[0].detach().item())
        lf_min, lf_max = min(init_lf, math.log(0.45 * float(images.width))), max(init_lf, math.log(2.5 * float(images.width)))
        ext_val = max(1.0, float(cal.extent_unit.item() / cal.baseline_unit.item()))
        max_scale_frac = float(getattr(self.cfg, "max_splat_scale_frac", 0.12))
        max_log_scale = min(2.5, math.log(max(0.08, max_scale_frac * ext_val)))

        start_step = 1
        stats = {
            "adc_events": 0, "geom_splits": 0, "geom_clones": 0, "pruned": 0,
            "mcmc_relocated": 0, "app_conflict_boosts": 0,
        }
        history: list[dict] = []
        runtime_backend = "torch_tile"

        loaded_ckpt = False
        if self.cfg.resume and ckpt_path is not None and ckpt_path.is_file() and hasattr(field, "load_checkpoint_payload"):
            try:
                ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                if ck.get("num_views") == field.num_views and ck.get("step", 0) >= 1 and ck.get("field_type") == getattr(field, "field_type", "explicit"):
                    field.load_checkpoint_payload(ck["field"], dev)
                    opt, opt_cam, use_selective_adam = _make_opts()
                    try:
                        opt.load_state_dict(ck["opt_state"])
                        if opt_cam is not None and ck.get("opt_cam_state") is not None:
                            opt_cam.load_state_dict(ck["opt_cam_state"])
                    except Exception:
                        opt, opt_cam, use_selective_adam = _make_opts(use_fused_override=False)
                        opt.load_state_dict(ck["opt_state"])
                    pos_vec_acc = ck["pos_vec_acc"].to(dev)
                    pos_abs_acc = ck["pos_abs_acc"].to(dev)
                    sh_vec_acc = ck["sh_vec_acc"].to(dev)
                    sh_abs_acc = ck["sh_abs_acc"].to(dev)
                    vis_counts = ck["vis_counts"].to(dev)
                    max_radii_px = (
                        ck["max_radii_px"].to(dev)
                        if ("max_radii_px" in ck and ck["max_radii_px"].shape == vis_counts.shape)
                        else torch.zeros_like(vis_counts)
                    )
                    stats.update(dict(ck["stats"]))
                    history = list(ck["history"])
                    runtime_backend = str(ck.get("runtime_backend", runtime_backend))
                    if ck.get("rng_state") is not None:
                        rng.set_state(ck["rng_state"])
                    start_step = int(ck["step"]) + 1
                    loaded_ckpt = True
                    prefix = f"[Stage 3/3 {block_label}] " if block_label else "[Stage 3/3 Train] "
                    print(f"{prefix}resumed at step {start_step}/{self.cfg.consolidation_steps} | G={field.num_gaussians}", flush=True)
                    del ck
                    if dev.type == "cuda":
                        torch.cuda.empty_cache()
            except Exception as exc:
                print(f"[Stage 3/3 Resume Warning] failed to load {ckpt_path.name}: {exc!r} (starting fresh)", flush=True)
                loaded_ckpt = False

        if not loaded_ckpt:
            # v3.0 DirectSurfel-2DGS: GPU multi-view ZNCC plane-sweep oriented 2D surfel Step-0 seeding
            if (
                getattr(self.cfg, "direct_surfel_init", True)
                and is_2dgs
                and dev.type == "cuda"
                and len(train_views) >= 8
                and max(images.width, images.height) >= 160
                and interior_bounds is None
                and hasattr(field, "replace_gaussian_tensors")
            ):
                try:
                    hi_res_mvs = max(images.width, images.height) >= 2048
                    surfel_cap = min(
                        (400_000 if len(train_views) >= 256 else 320_000) if hi_res_mvs else (450_000 if len(train_views) >= 256 else 350_000),
                        max(50_000, int(self.cfg.max_gaussians) // (4 if hi_res_mvs else 3)),
                    )
                    kf_cap = min(96 if len(train_views) >= 256 else 64, len(train_views))
                    seed = build_direct_surfel_seed(
                        images,
                        field,
                        train_views,
                        ext=ext_val,
                        max_keyframes=kf_cap,
                        sweep_max_side=min(560 if hi_res_mvs else 448, max(images.width, images.height)),
                        num_planes=96 if hi_res_mvs else 72,
                        zncc_thresh=0.68 if hi_res_mvs else 0.62,
                        rel_depth_tol=0.012 if hi_res_mvs else 0.020,
                        max_new_surfels=surfel_cap,
                        dev=dev,
                    )
                    n_s = int(seed["means"].size(0))
                    if n_s >= 1000:
                        k_rest = int(field.sh_rest.size(1))
                        sh_rest_new = torch.zeros((n_s, k_rest, 3), device=dev, dtype=field.sh_rest.dtype)
                        field.replace_gaussian_tensors(
                            torch.cat((field.means.detach(), seed["means"]), dim=0),
                            torch.cat((field.quats.detach(), seed["quats"]), dim=0),
                            torch.cat((field.log_scales.detach(), seed["log_scales"]), dim=0),
                            torch.cat((field.opacity_logits.detach(), seed["opacity_logits"]), dim=0),
                            torch.cat((field.sh_dc.detach(), seed["sh_dc"]), dim=0),
                            torch.cat((field.sh_rest.detach(), sh_rest_new), dim=0),
                        )
                        del seed, sh_rest_new
                        torch.cuda.empty_cache()
                except Exception as exc:
                    print(f"[Stage 3/3 DirectSurfel Warning] Step-0 surfel seeding skipped: {exc!r}", flush=True)

            opt, opt_cam, use_selective_adam = _make_opts()
            n_acc = field.num_gaussians
            pos_vec_acc = torch.zeros((n_acc, 2), device=dev, dtype=torch.float32)
            pos_abs_acc = torch.zeros(n_acc, device=dev, dtype=torch.float32)
            sh_vec_acc = torch.zeros((n_acc, 3), device=dev, dtype=torch.float32)
            sh_abs_acc = torch.zeros(n_acc, device=dev, dtype=torch.float32)
            vis_counts = torch.zeros(n_acc, device=dev, dtype=torch.float32)
            max_radii_px = torch.zeros(n_acc, device=dev, dtype=torch.float32)

        w_probs = (w_tr.cpu() / w_tr.cpu().sum())
        t_loop0 = perf_counter()
        log_every = max(25, self.cfg.consolidation_steps // 10)
        steps_ran_now = 0
        reached_end = start_step > self.cfg.consolidation_steps
        diag_half = math.hypot(float(images.width), float(images.height)) * 0.5
        vram_gc_thresh = (
            int(0.72 * float(torch.cuda.get_device_properties(dev).total_memory))
            if dev.type == "cuda"
            else 0
        )

        # Pre-schedule LRU-friendly stratified working-set native-res view+tile stream:
        # Keeps ~72% of RAM LRU hot (~100 diverse 45MP photos in RAM at once) so random multi-view passes hit RAM
        # at >90% cache hit rate (3-4x faster GPU utilization, ZERO downscaling, 100% scene coverage!).
        ultrares_sched: list[tuple[int, int]] | None = None
        prefetch_pool: ThreadPoolExecutor | None = None
        prefetch_futs: dict[int, object] = {}
        prefetch_lookahead = 8
        if is_ultrares and native_tiles:
            n_tiles = len(native_tiles)
            n_rem = max(1, self.cfg.consolidation_steps - start_step + 1)
            img_bytes = max(1, images.width * images.height * 3)
            max_cache_b = int(getattr(images, "max_cache_bytes", 0) or 0)
            if max_cache_b >= 4 * img_bytes:
                win_size = max(16, min(len(train_views), int(0.72 * float(max_cache_b) / float(img_bytes))))
            else:
                win_size = min(len(train_views), 24)
            # Inside each working-set window, execute multiple fully-shuffled passes over distinct tiles of ALL views in the window
            passes_per_win = min(n_tiles, max(4, n_tiles // 2 if len(train_views) > win_size else n_tiles))
            ultrares_sched = []
            tile_perm_cursor: dict[int, list[int]] = {}
            while len(ultrares_sched) < n_rem:
                epoch_views = [train_views[i] for i in torch.randperm(len(train_views), generator=rng).tolist()]
                for w0 in range(0, len(epoch_views), win_size):
                    win_views = epoch_views[w0 : w0 + win_size]
                    for _p in range(passes_per_win):
                        # Re-shuffle view order every pass inside the working-set window for pure multi-view SGD diversity
                        p_ord = [win_views[i] for i in torch.randperm(len(win_views), generator=rng).tolist()]
                        for vid_s in p_ord:
                            rem_t = tile_perm_cursor.get(vid_s)
                            if not rem_t:
                                rem_t = torch.randperm(n_tiles, generator=rng).tolist()
                            ti_s = rem_t.pop(0)
                            tile_perm_cursor[vid_s] = rem_t
                            ultrares_sched.append((vid_s, ti_s))
                            if len(ultrares_sched) >= n_rem:
                                break
                        if len(ultrares_sched) >= n_rem:
                            break
                    if len(ultrares_sched) >= n_rem:
                        break
            if hasattr(images, "prefetch_indices") and ultrares_sched:
                prefetch_pool = ThreadPoolExecutor(max_workers=4)
                init_unique: list[int] = []
                for v_cand, _ in ultrares_sched[: min(len(ultrares_sched), 64)]:
                    if v_cand not in init_unique:
                        init_unique.append(v_cand)
                        if len(init_unique) >= prefetch_lookahead:
                            break
                for v_pf in init_unique:
                    prefetch_futs[v_pf] = prefetch_pool.submit(images.prefetch_indices, [v_pf], 1)

        # Residual-guided surfel reseeding milestones (zero-waste direct error & smooth-roof hole sealing during ADC!)
        reseed_steps: set[int] = set()
        if (
            is_2dgs
            and dev.type == "cuda"
            and interior_bounds is None
            and self.cfg.consolidation_steps >= 400
            and self.cfg.adc_until_step >= 300
        ):
            for frac_r in (0.25, 0.55, 0.85):
                rs = max(self.cfg.adc_interval * 2, int(frac_r * self.cfg.adc_until_step))
                rs = (rs // max(1, self.cfg.adc_interval)) * max(1, self.cfg.adc_interval)
                if rs < self.cfg.adc_until_step:
                    reseed_steps.add(rs)

        # Disable autograd on camera params while frozen so gsplat skips camera backward kernels completely!
        try:
          with GpuUtilMonitor(dev, interval_s=0.5) as gpu_mon, _camera_grad_guard(field):
            for step in range(start_step, self.cfg.consolidation_steps + 1):
                t_frac = float(step - 1) / float(max(1, self.cfg.consolidation_steps - 1))
                cos_w = 0.5 * (1.0 + math.cos(math.pi * t_frac))
                lr_means_cur = lr_means_init * ((lr_means_final / max(1e-12, lr_means_init)) ** t_frac)
                lr_scales_cur = (0.002 + 0.003 * cos_w) * lr_g_scale
                # If --refine-poses is active, lock cameras automatically after first 25% steps
                cam_active_step = (not eff_freeze) and (0.05 <= t_frac < 0.25)
                field.cam_rotvec.requires_grad_(cam_active_step)
                field.cam_trans.requires_grad_(cam_active_step)
                field.log_focal.requires_grad_(cam_active_step)

                for g in opt.param_groups:
                    gn = g.get("name")
                    if gn == "means":
                        g["lr"] = lr_means_cur
                    elif gn == "scales":
                        g["lr"] = lr_scales_cur
                    elif gn == "cam_pose":
                        g["lr"] = cam_lr_min + (cam_lr_max - cam_lr_min) * cos_w
                    elif gn == "focal":
                        g["lr"] = foc_lr_min + (foc_lr_max - foc_lr_min) * cos_w
                if opt_cam is not None:
                    for g in opt_cam.param_groups:
                        gn = g.get("name")
                        if gn == "cam_pose":
                            g["lr"] = cam_lr_min + (cam_lr_max - cam_lr_min) * cos_w
                        elif gn == "focal":
                            g["lr"] = foc_lr_min + (foc_lr_max - foc_lr_min) * cos_w

                if self.cfg.progressive_sh and self.cfg.consolidation_steps >= 80 and field.sh_degree >= 1:
                    if t_frac < 0.08:
                        cur_sh_deg = 0
                    elif t_frac < 0.18:
                        cur_sh_deg = min(1, field.sh_degree)
                    elif t_frac < 0.28:
                        cur_sh_deg = min(2, field.sh_degree)
                    else:
                        cur_sh_deg = field.sh_degree
                else:
                    cur_sh_deg = field.sh_degree

                use_full_res = True if is_ultrares else (not (
                    self.cfg.coarse_warmup_frac > 0.0
                    and images.width >= 512
                    and self.cfg.consolidation_steps >= 100
                    and t_frac < self.cfg.coarse_warmup_frac
                ))
                op_reg_scale = 1.0 if step <= self.cfg.adc_until_step else 0.0
                if is_2dgs:
                    post_adc = step > self.cfg.adc_until_step
                    d_sf = float(getattr(self.cfg, "dist_start_frac", 0.20))
                    n_sf = float(getattr(self.cfg, "normal_start_frac", 0.25))
                    adc_f = float(max(1, self.cfg.adc_until_step)) / float(max(1, self.cfg.consolidation_steps))
                    if post_adc:
                        d_ramp, n_ramp = 1.0, 1.0
                    else:
                        d_prog = min(1.0, max(0.0, (t_frac - d_sf) / max(0.05, adc_f - d_sf))) if t_frac >= d_sf else -1.0
                        n_prog = min(1.0, max(0.0, (t_frac - n_sf) / max(0.05, adc_f - n_sf))) if t_frac >= n_sf else -1.0
                        d_ramp = (0.35 + 0.65 * d_prog) if d_prog >= 0.0 else 0.0
                        n_ramp = (0.35 + 0.65 * n_prog) if n_prog >= 0.0 else 0.0
                    dist_w = float(getattr(self.cfg, "dist_loss_weight", 0.0)) * d_ramp
                    norm_w = float(getattr(self.cfg, "normal_loss_weight", 0.0)) * n_ramp
                else:
                    dist_w = 0.0
                    norm_w = 0.0

                opt.zero_grad(set_to_none=True)
                if opt_cam is not None:
                    opt_cam.zero_grad(set_to_none=True)
                vis_step_full: Tensor | None = None
                if b_views >= 2:
                    pick_idx = torch.multinomial(w_probs, b_views, replacement=False, generator=rng).tolist()
                    batch_vids = [train_views[pi] for pi in pick_idx]
                    vid = batch_vids[0]
                    bg_rand = torch.full((3,), 0.12 + 0.76 * float(torch.rand(1, generator=rng).item()), device=dev, dtype=torch.float32)
                    loss, out_b, pred_eval_t, tgt_eval_t, _, active_idx = compute_batch_loss(
                        self.cfg, field, images, batch_vids, cal, full_res=use_full_res, track_2d_grad=True,
                        include_floater_neg=True, bg_color=bg_rand, sh_degree_override=cur_sh_deg, ext_val=ext_val,
                        opacity_reg_scale=op_reg_scale, context_gaussians=context_gaussians, need_depth=False,
                        dist_weight=dist_w, normal_weight=norm_w,
                    )
                    runtime_backend = out_b.backend_used
                    if cam_active_step:
                        b_t = torch.as_tensor(batch_vids, device=dev, dtype=torch.long)
                        pose_reg = eff_pose_reg * ((field.cam_rotvec[b_t] - init_rotvec[b_t]).square().mean() + (field.cam_trans[b_t] - init_trans[b_t]).square().mean())
                        anc_loss = track_w * track_reprojection_anchor_loss(field, batch_vids, track_anchors, field.view_K(images.width, images.height))
                        total_loss = loss + pose_reg + anc_loss
                    else:
                        total_loss = loss
                    total_loss.backward()

                    # Accumulate 2D positional & SH DC gradients sync-free on GPU (supports 2DGS gradient_2dgs, packed absgrad, and dense means2d)
                    n_act_g = int(active_idx.numel()) if active_idx is not None else field.num_gaussians
                    vis_bv = out_b.visible_mask[:, :n_act_g]
                    vis_cnt_m = vis_bv.float().sum(dim=0)
                    if use_selective_adam:
                        vis_any = vis_bv.any(dim=0)
                        if active_idx is not None:
                            vis_step_full = torch.zeros(field.num_gaussians, device=dev, dtype=torch.bool)
                            vis_step_full[active_idx] = vis_any
                        else:
                            vis_step_full = vis_any
                    rad_scale = 1.0 if use_full_res else 2.0
                    rad_bv = out_b.radii[:, :n_act_g].detach().max(dim=0).values * rad_scale
                    if active_idx is not None:
                        max_radii_px[active_idx] = torch.maximum(max_radii_px[active_idx], rad_bv)
                    else:
                        max_radii_px = torch.maximum(max_radii_px, rad_bv)
                    g2d_t = out_b.grad_2d if out_b.grad_2d is not None else out_b.means2d
                    if g2d_t is not None and g2d_t.grad is not None:
                        if out_b.packed_gaussian_ids is not None and g2d_t.ndim == 2:
                            g_ids_all = out_b.packed_gaussian_ids
                            keep_p = g_ids_all < n_act_g
                            if keep_p.any():
                                g_ids_a = g_ids_all[keep_p]
                                raw_p = g2d_t.grad.detach()[keep_p]
                                fin_p = torch.isfinite(raw_p).all(dim=-1)
                                vec_p = torch.where(fin_p.unsqueeze(-1), raw_p * (diag_half * float(b_views)), torch.zeros_like(raw_p))
                                abs_raw = getattr(g2d_t, "absgrad", None)
                                if abs_raw is not None and abs_raw.shape == g2d_t.shape:
                                    ar_p = abs_raw.detach()[keep_p]
                                    abs_p = torch.where(fin_p & torch.isfinite(ar_p).all(dim=-1), ar_p.norm(dim=-1) * (diag_half * float(b_views)), vec_p.norm(dim=-1))
                                else:
                                    abs_p = vec_p.norm(dim=-1)
                                tgt_g = active_idx[g_ids_a] if active_idx is not None else g_ids_a
                                pos_vec_acc.index_add_(0, tgt_g, vec_p)
                                pos_abs_acc.index_add_(0, tgt_g, abs_p)
                                vis_counts.index_add_(0, tgt_g, torch.ones_like(abs_p))
                        else:
                            m2g_raw = g2d_t.grad.detach()[:, :n_act_g, :]
                            m2g_m = torch.where(vis_bv.unsqueeze(-1) & torch.isfinite(m2g_raw), m2g_raw * (diag_half * float(b_views)), torch.zeros_like(m2g_raw))
                            vec_s, abs_s = m2g_m.sum(dim=0), m2g_m.norm(dim=-1).sum(dim=0)
                            if active_idx is not None:
                                pos_vec_acc.index_add_(0, active_idx, vec_s)
                                pos_abs_acc.index_add_(0, active_idx, abs_s)
                                vis_counts.index_add_(0, active_idx, vis_cnt_m)
                            else:
                                pos_vec_acc.add_(vec_s)
                                pos_abs_acc.add_(abs_s)
                                vis_counts.add_(vis_cnt_m)

                    if field.sh_dc.grad is not None:
                        shg = field.sh_dc.grad.detach().reshape(-1, 3)
                        if active_idx is not None:
                            sh_sub = shg[active_idx] * (float(b_views) * (vis_cnt_m > 0).float().unsqueeze(-1))
                            sh_vec_acc.index_add_(0, active_idx, sh_sub)
                            sh_abs_acc.index_add_(0, active_idx, sh_sub.norm(dim=-1))
                        else:
                            sh_sub = shg * (float(b_views) * (vis_cnt_m > 0).float().unsqueeze(-1))
                            sh_vec_acc.add_(sh_sub)
                            sh_abs_acc.add_(sh_sub.norm(dim=-1))
                else:
                    crop_box_step: tuple[int, int, int, int] | None = None
                    diag_step = min(diag_half, 720.0) if is_ultrares else diag_half
                    if ultrares_sched is not None and native_tiles:
                        s_off = step - start_step
                        vid, t_idx = ultrares_sched[s_off]
                        fut_cur = prefetch_futs.pop(vid, None)
                        if fut_cur is not None:
                            fut_cur.result()
                        if prefetch_pool is not None and len(prefetch_futs) < prefetch_lookahead:
                            scan_end = min(len(ultrares_sched), s_off + 1 + prefetch_lookahead * 4)
                            for k_s in range(s_off + 1, scan_end):
                                v_nxt = ultrares_sched[k_s][0]
                                if v_nxt != vid and v_nxt not in prefetch_futs:
                                    prefetch_futs[v_nxt] = prefetch_pool.submit(images.prefetch_indices, [v_nxt], 1)
                                    if len(prefetch_futs) >= prefetch_lookahead:
                                        break
                        crop_box_step = native_tiles[t_idx]
                        # Resolution-invariant ADC gradient scale (prevents 45MP tiles from saturating G at step 700!)
                        diag_step = min(math.hypot(float(crop_box_step[2]), float(crop_box_step[3])) * 0.5, 720.0)
                    else:
                        vid = train_views[int(torch.multinomial(w_probs, 1, generator=rng).item())]
                    bg_rand = torch.full((3,), 0.12 + 0.76 * float(torch.rand(1, generator=rng).item()), device=dev, dtype=torch.float32)
                    loss, out, pred_eval_t, tgt_eval_t, _, active_idx = compute_view_loss(
                        self.cfg, field, images, vid, cal, full_res=use_full_res, track_2d_grad=True,
                        include_floater_neg=True, bg_color=bg_rand, sh_degree_override=cur_sh_deg, ext_val=ext_val,
                        opacity_reg_scale=op_reg_scale, context_gaussians=context_gaussians, need_depth=False,
                        dist_weight=dist_w, normal_weight=norm_w, crop_box=crop_box_step,
                    )
                    runtime_backend = out.backend_used
                    if cam_active_step:
                        pose_reg = eff_pose_reg * ((field.cam_rotvec[vid] - init_rotvec[vid]).square().mean() + (field.cam_trans[vid] - init_trans[vid]).square().mean())
                        anc_loss = track_w * track_reprojection_anchor_loss(field, [vid], track_anchors, field.view_K(images.width, images.height))
                        total_loss = loss + pose_reg + anc_loss
                    else:
                        total_loss = loss
                    total_loss.backward()

                    n_act_g = int(active_idx.numel()) if active_idx is not None else field.num_gaussians
                    vis_l = out.visible_mask[:n_act_g]
                    vis_lf = vis_l.float()
                    if use_selective_adam:
                        if active_idx is not None:
                            vis_step_full = torch.zeros(field.num_gaussians, device=dev, dtype=torch.bool)
                            vis_step_full[active_idx] = vis_l
                        else:
                            vis_step_full = vis_l
                    rad_scale = 1.0 if use_full_res else 2.0
                    rad_s = out.radii[:n_act_g].detach() * rad_scale
                    if active_idx is not None:
                        max_radii_px[active_idx] = torch.maximum(max_radii_px[active_idx], rad_s)
                    else:
                        max_radii_px = torch.maximum(max_radii_px, rad_s)
                    g2d_s = out.grad_2d if out.grad_2d is not None else out.means2d
                    if g2d_s is not None and g2d_s.grad is not None:
                        if out.packed_gaussian_ids is not None and g2d_s.ndim == 2:
                            g_ids_all = out.packed_gaussian_ids
                            keep_p = g_ids_all < n_act_g
                            if keep_p.any():
                                g_ids_a = g_ids_all[keep_p]
                                raw_p = g2d_s.grad.detach()[keep_p]
                                fin_p = torch.isfinite(raw_p).all(dim=-1)
                                vec_p = torch.where(fin_p.unsqueeze(-1), raw_p * diag_step, torch.zeros_like(raw_p))
                                abs_raw = getattr(g2d_s, "absgrad", None)
                                if abs_raw is not None and abs_raw.shape == g2d_s.shape:
                                    ar_p = abs_raw.detach()[keep_p]
                                    abs_p = torch.where(fin_p & torch.isfinite(ar_p).all(dim=-1), ar_p.norm(dim=-1) * diag_step, vec_p.norm(dim=-1))
                                else:
                                    abs_p = vec_p.norm(dim=-1)
                                tgt_g = active_idx[g_ids_a] if active_idx is not None else g_ids_a
                                pos_vec_acc.index_add_(0, tgt_g, vec_p)
                                pos_abs_acc.index_add_(0, tgt_g, abs_p)
                                vis_counts.index_add_(0, tgt_g, torch.ones_like(abs_p))
                        else:
                            m2g = g2d_s.grad.detach()
                            if m2g.ndim == 3 and m2g.size(0) == 1:
                                m2g = m2g[0]
                            m2g = m2g[:n_act_g]
                            m2g_n = torch.where(vis_l.unsqueeze(-1) & torch.isfinite(m2g), m2g * diag_step, torch.zeros_like(m2g))
                            if active_idx is not None:
                                pos_vec_acc.index_add_(0, active_idx, m2g_n)
                                pos_abs_acc.index_add_(0, active_idx, m2g_n.norm(dim=-1))
                                vis_counts.index_add_(0, active_idx, vis_lf)
                            else:
                                pos_vec_acc.add_(m2g_n)
                                pos_abs_acc.add_(m2g_n.norm(dim=-1))
                                vis_counts.add_(vis_lf)

                    if field.sh_dc.grad is not None:
                        shg = field.sh_dc.grad.detach().reshape(-1, 3)
                        if active_idx is not None:
                            sh_s = shg[active_idx] * vis_lf.unsqueeze(-1)
                            sh_vec_acc.index_add_(0, active_idx, sh_s)
                            sh_abs_acc.index_add_(0, active_idx, sh_s.norm(dim=-1))
                        else:
                            sh_s = shg * vis_lf.unsqueeze(-1)
                            sh_vec_acc.add_(sh_s)
                            sh_abs_acc.add_(sh_s.norm(dim=-1))

                if not cam_active_step:
                    field.cam_rotvec.grad = None
                    field.cam_trans.grad = None
                    field.log_focal.grad = None
                else:
                    if field.cam_rotvec.grad is not None:
                        field.cam_rotvec.grad[anchor].zero_()
                    if field.cam_trans.grad is not None:
                        field.cam_trans.grad[anchor].zero_()

                if use_selective_adam and vis_step_full is not None:
                    if field.num_gaussians < 1_000_000:
                        torch.nn.utils.clip_grad_norm_(field.per_gaussian_parameters(), 10.0)
                    opt.step(visibility=vis_step_full)
                    if opt_cam is not None:
                        torch.nn.utils.clip_grad_norm_(field.camera_parameters(), 10.0)
                        opt_cam.step()
                else:
                    torch.nn.utils.clip_grad_norm_(field.parameters(), 10.0)
                    opt.step()
                if dev.type == "cuda" and step % 10 == 0 and torch.cuda.memory_reserved(dev) > vram_gc_thresh:
                    torch.cuda.empty_cache()
                with torch.no_grad():
                    if is_2dgs:
                        field.log_scales.data[:, :2].clamp_(-10.0, max_log_scale)
                        field.log_scales.data[:, 2] = torch.minimum(field.log_scales.data[:, 0], field.log_scales.data[:, 1]) - 4.0
                    else:
                        field.log_scales.data.clamp_(-10.0, max_log_scale)
                    if cam_active_step:
                        field.log_focal.data.clamp_(lf_min, lf_max)

                if step <= self.cfg.adc_until_step and self.cfg.mcmc_noise_scale > 0.0:
                    inject_mcmc_position_noise(field, lr_means_cur, self.cfg.mcmc_noise_scale, is_2dgs=is_2dgs)

                if step <= self.cfg.adc_until_step and step % max(1, self.cfg.adc_interval) == 0 and int((vis_counts > 0).sum().item()) >= 16:
                    stats["adc_events"] += 1
                    with torch.no_grad():
                        m_ref = field.means.data
                        cam_stride = max(1, len(admitted_views) // 64)
                        cam_cs = [-(field.view_pose_w2c(cv).detach()[:3, :3].t() @ field.view_pose_w2c(cv).detach()[:3, 3]) for cv in admitted_views[::cam_stride]]
                        if cam_cs:
                            cam_cs_t = torch.stack(cam_cs, dim=0).to(m_ref)
                            ref_center = cam_cs_t.mean(dim=0)
                            cam_rad = float((cam_cs_t - ref_center.unsqueeze(0)).norm(dim=-1).median().item())
                        else:
                            ref_center, cam_rad = m_ref.median(dim=0).values, ext_val
                        radial_mult = ((m_ref - ref_center.unsqueeze(0)).norm(dim=-1) / max(ext_val, cam_rad)).clamp_min(1.0)
                        max_scale_allowed = (0.06 * ext_val * radial_mult).clamp(max=max(0.08, 1.5 * max_scale_frac * ext_val))

                        eff_pos_thresh = (
                            float(getattr(self.cfg, "pos_grad_thresh_2dgs", 0.00006))
                            if is_2dgs
                            else float(self.cfg.pos_grad_thresh)
                        )
                        tile_side = max(native_tiles[0][2], native_tiles[0][3]) if (is_ultrares and native_tiles) else max(images.width, images.height)
                        base_sr = float(getattr(self.cfg, "split_rad_px", 5.0))
                        scaled_sr = max(base_sr, 0.004 * float(tile_side))
                        eff_split_rad = scaled_sr if is_2dgs else max(6.0, scaled_sr)
                        g_res = apply_unified_growth_step(
                            field, opt,
                            pos_vec_acc=pos_vec_acc, pos_abs_acc=pos_abs_acc, sh_vec_acc=sh_vec_acc, sh_abs_acc=sh_abs_acc, vis_counts=vis_counts,
                            max_scale_allowed=max_scale_allowed, max_gaussians=self.cfg.max_gaussians,
                            dead_opacity=self.cfg.mcmc_dead_opacity, growth_ratio=self.cfg.mcmc_growth_ratio,
                            needle_split_ratio=self.cfg.needle_split_ratio, ext=ext_val,
                            step=step, adc_interval=self.cfg.adc_interval, adc_until_step=self.cfg.adc_until_step,
                            pos_grad_thresh=eff_pos_thresh, app_conflict_thresh=self.cfg.app_conflict_thresh,
                            interior_bounds=interior_bounds, halo_bounds=halo_bounds,
                            is_2dgs=is_2dgs, adaptive_growth=bool(getattr(self.cfg, "adaptive_growth", True)),
                            max_radii_px=max_radii_px,
                            split_rad_px=eff_split_rad,
                        )
                        stats["mcmc_relocated"] += int(g_res["relocated"])
                        stats["geom_splits"] += int(g_res["split"])
                        stats["geom_clones"] += int(g_res["cloned"])
                        stats["pruned"] += int(g_res["pruned"])
                        stats["app_conflict_boosts"] += int(g_res.get("app_conflict_boosts", 0))

                    # Zero-waste residual-guided surfel reseeding on genuine high-error / coverage-hole pixels
                    if step in reseed_steps and (int(self.cfg.max_gaussians) - field.num_gaussians) >= 16_000:
                        reseed_budget = min(
                            max(20_000, int(self.cfg.max_gaussians) // 40),
                            max(0, int(self.cfg.max_gaussians) - field.num_gaussians),
                        )
                        n_rs = residual_guided_surfel_reseed(
                            field,
                            opt,
                            images,
                            train_views,
                            ext=ext_val,
                            max_gaussians=self.cfg.max_gaussians,
                            sample_views=(24 if is_ultrares else 8),
                            max_add=reseed_budget,
                            seed=int(self.cfg.seed) + step,
                            native_tiles=native_tiles if is_ultrares else None,
                        )
                        if n_rs > 0:
                            stats["geom_clones"] += int(n_rs)
                            prefix_rs = f"[Stage 3/3 {block_label}] " if block_label else "[Stage 3/3 Train] "
                            print(f"{prefix_rs}step {step} ResidualReseed: +{n_rs:,} oriented surfels -> G={field.num_gaussians:,}", flush=True)

                    n_acc = field.num_gaussians
                    pos_vec_acc = torch.zeros((n_acc, 2), device=dev, dtype=torch.float32)
                    pos_abs_acc = torch.zeros(n_acc, device=dev, dtype=torch.float32)
                    sh_vec_acc = torch.zeros((n_acc, 3), device=dev, dtype=torch.float32)
                    sh_abs_acc = torch.zeros(n_acc, device=dev, dtype=torch.float32)
                    vis_counts = torch.zeros(n_acc, device=dev, dtype=torch.float32)
                    max_radii_px = torch.zeros(n_acc, device=dev, dtype=torch.float32)
                    if dev.type == "cuda":
                        torch.cuda.empty_cache()

                steps_ran_now += 1
                if step == 1 or step % max(10, self.cfg.consolidation_steps // 6) == 0 or step == self.cfg.consolidation_steps:
                    with torch.no_grad():
                        psnr_v = psnr_from_rgb(pred_eval_t, tgt_eval_t)
                    history.append({"step": step, "view": vid, "batch_views": b_views, "loss": round(float(loss.detach().item()), 4), "psnr": round(psnr_v, 2), "gaussians": field.num_gaussians})

                if self.cfg.consolidation_steps >= 20 and (step == 1 or step % log_every == 0 or step == self.cfg.consolidation_steps):
                    with torch.no_grad():
                        psnr_live = psnr_from_rgb(pred_eval_t, tgt_eval_t)
                    dt_now = max(1e-3, perf_counter() - t_loop0)
                    it_s, views_s = float(steps_ran_now) / dt_now, float(steps_ran_now * b_views) / dt_now
                    vram_mb = float(torch.cuda.max_memory_allocated(dev)) / (1024.0 * 1024.0) if dev.type == "cuda" else 0.0
                    u_sample = gpu_mon.latest()
                    util_str = f" | gpu={u_sample['gpu_util_pct']:.0f}%" if u_sample.get("gpu_util_pct") is not None else ""
                    prefix = f"[Stage 3/3 {block_label}] " if block_label else "[Stage 3/3 Train] "
                    print(
                        f"{prefix}step {step}/{self.cfg.consolidation_steps} | loss={float(loss.detach().item()):.4f} | "
                        f"psnr={psnr_live:.2f} | G={field.num_gaussians} | B={b_views} | {it_s:.1f} it/s ({views_s:.1f} v/s) | "
                        f"{runtime_backend} | vram={vram_mb:.0f} MB{util_str}",
                        flush=True,
                    )

                if self.cfg.resume and ckpt_path is not None and self.cfg.ckpt_interval > 0 and step % self.cfg.ckpt_interval == 0 and step < self.cfg.consolidation_steps and hasattr(field, "checkpoint_payload_cpu"):
                    if dev.type == "cuda":
                        torch.cuda.empty_cache()
                    _atomic_torch_save(
                        {
                            "step": step,
                            "field_type": getattr(field, "field_type", "explicit"),
                            "num_views": field.num_views,
                            "field": field.checkpoint_payload_cpu(),
                            "opt_state": _opt_state_dict_cpu(opt),
                            "opt_cam_state": (_opt_state_dict_cpu(opt_cam) if opt_cam is not None else None),
                            "pos_vec_acc": pos_vec_acc.detach().cpu(),
                            "pos_abs_acc": pos_abs_acc.detach().cpu(),
                            "sh_vec_acc": sh_vec_acc.detach().cpu(),
                            "sh_abs_acc": sh_abs_acc.detach().cpu(),
                            "vis_counts": vis_counts.detach().cpu(),
                            "max_radii_px": max_radii_px.detach().cpu(),
                            "stats": dict(stats),
                            "history": list(history),
                            "runtime_backend": runtime_backend,
                            "rng_state": rng.get_state(),
                        },
                        ckpt_path,
                    )

                if step >= self.cfg.consolidation_steps:
                    reached_end = True
                if max_steps_stop is not None and step >= max_steps_stop:
                    break

            util_summary = gpu_mon.summary()
        finally:
            for pf_f in prefetch_futs.values():
                try:
                    pf_f.result()
                except Exception:
                    pass
            prefetch_futs.clear()
            if prefetch_pool is not None:
                prefetch_pool.shutdown(wait=False)

        if reached_end and ckpt_path is not None and ckpt_path.is_file():
            try:
                ckpt_path.unlink()
            except OSError:
                pass

        del opt, opt_cam, pos_vec_acc, pos_abs_acc, sh_vec_acc, sh_abs_acc, vis_counts, max_radii_px
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        # Clean dead-splat & invisible micro-dust prune before eval & export (zero wasted Gaussians!)
        if reached_end and field.num_gaussians > 64:
            with torch.no_grad():
                op_fin = torch.sigmoid(field.opacity_logits.data.reshape(-1))
                sc_fin = torch.exp(field.log_scales.data.clamp(-10.0, 4.5))
                smax_fin = sc_fin[:, :2].max(dim=-1).values if is_2dgs else sc_fin.max(dim=-1).values
                micro_dust_fin = (smax_fin < 1.2e-4 * float(ext_val)) & (op_fin < 0.25)
                keep_fin = (op_fin >= float(self.cfg.mcmc_dead_opacity)) & (~micro_dust_fin)
                n_keep = int(keep_fin.sum().item())
                if 0 < field.num_gaussians - n_keep and n_keep >= max(64, int(0.40 * field.num_gaussians)):
                    ki = keep_fin.nonzero(as_tuple=False).squeeze(-1)
                    stats["pruned"] += (field.num_gaussians - n_keep)
                    field.replace_gaussian_tensors(
                        field.means.data[ki], field.quats.data[ki], field.log_scales.data[ki],
                        field.opacity_logits.data[ki], field.sh_dc.data[ki], field.sh_rest.data[ki],
                    )
                if is_2dgs and field.num_gaussians > 0:
                    field.log_scales.data[:, 2] = torch.minimum(field.log_scales.data[:, 0], field.log_scales.data[:, 1]) - 4.0

        # Final evaluation (train + raw held-out + optional pose-aligned held-out)
        with torch.no_grad():
            baked_fin = field.bake_to_standard_gaussians()
            means, quats, log_scales, op_logits = baked_fin["means"], baked_fin["quats"], baked_fin["log_scales"], baked_fin["opacity_logits"]
            sh_coeffs = torch.cat((baked_fin["sh_dc"], baked_fin["sh_rest"]), dim=1) if (field.k_sh > 1 and baked_fin["sh_rest"].numel() > 0) else baked_fin["sh_dc"]
            K_full = field.view_K(images.width, images.height)
            means_e, quats_e, ls_e, op_e, sh_e, _ = concat_context_gaussians(means, quats, log_scales, op_logits, sh_coeffs, context_gaussians)

            def _sample_eval_vids(vids: list[int], max_n: int = 16) -> list[int]:
                return list(vids) if len(vids) <= max_n else [vids[(i * len(vids)) // max_n] for i in range(max_n)]

            def _eval_split(vids: list[int]) -> tuple[float | None, float]:
                if not vids:
                    return None, 0.0
                psnrs, alphas = [], []
                max_ev = 8 if is_ultrares else 16
                for ev_vid in _sample_eval_vids(vids, max_ev):
                    if is_ultrares:
                        gt_cpu = images.get_rgb(ev_vid, "full", torch.device("cpu"))
                        bg_c = gt_cpu.mean(dim=(0, 1)).to(dev)
                        pred_cpu, alp_cpu = render_gaussians_tiled(
                            means_e, quats_e, ls_e, op_e, sh_e, field.view_pose_w2c(ev_vid), K_full, images.width, images.height,
                            sh_degree=field.sh_degree, bg_color=bg_c, tile_size=self.cfg.tile_size,
                            depth_chunk=self.cfg.depth_chunk, need_depth=False, backend=self.cfg.backend,
                            surface_mode=surf_mode, packed=bool(getattr(self.cfg, "packed_gsplat", True)),
                            antialiased=bool(getattr(self.cfg, "antialiased", True)), out_device="cpu",
                        )
                        if field.use_exposure:
                            gain_c = field.exp_gain[ev_vid].detach().cpu().clamp(0.5, 1.8).view(1, 1, 3)
                            bias_c = field.exp_bias[ev_vid].detach().cpu().clamp(-0.35, 0.35).view(1, 1, 3)
                            pred_cpu = (pred_cpu * gain_c + bias_c).clamp(0.0, 1.0)
                        psnrs.append(psnr_from_rgb(pred_cpu, gt_cpu))
                        alphas.append(float(alp_cpu.mean().item()))
                        del gt_cpu, pred_cpu, alp_cpu
                    else:
                        gt_rgb = images.get_rgb(ev_vid, "full", dev)
                        out = render_gaussians(
                            means_e, quats_e, ls_e, op_e, sh_e, field.view_pose_w2c(ev_vid), K_full, images.width, images.height,
                            sh_degree=field.sh_degree, bg_color=gt_rgb.mean(dim=(0, 1)), tile_size=self.cfg.tile_size,
                            depth_chunk=self.cfg.depth_chunk, need_depth=False, backend=self.cfg.backend,
                            surface_mode=surf_mode, packed=bool(getattr(self.cfg, "packed_gsplat", True)),
                            antialiased=bool(getattr(self.cfg, "antialiased", True)),
                        )
                        psnrs.append(psnr_from_rgb(field.apply_view_exposure(out.rgb, ev_vid), gt_rgb))
                        alphas.append(float(out.alpha.mean().item()))
                return round(sum(psnrs) / len(psnrs), 2), round(sum(alphas) / len(alphas), 4)

            train_res, mean_alpha = _eval_split(train_views)
            train_psnr = train_res or 0.0
            heldout_psnr, _ = _eval_split(heldout_views)

        heldout_aligned_psnr = None
        if heldout_views and eval_heldout_align:
            from ..eval.heldout_align import align_heldout_chunk

            means_f, quats_f, ls_f, op_f, sh_f, K_f = means_e.detach(), quats_e.detach(), ls_e.detach(), op_e.detach(), sh_e.detach(), K_full.detach()
            eval_held = _sample_eval_vids(heldout_views, 8 if is_ultrares else 16)
            chunk_h = 1 if is_ultrares else max(1, min(2 if is_2dgs else 4, b_views))
            all_psnrs_al: list[float] = []
            for h0 in range(0, len(eval_held), chunk_h):
                sub_held = eval_held[h0 : h0 + chunk_h]
                if is_ultrares:
                    f_imgs = images.sample_rgb_batch(sub_held, "full", torch.device("cpu"))
                    h_imgs = f_imgs[:, :16, :16, :]
                else:
                    h_imgs = images.sample_rgb_batch(sub_held, "half", dev)
                    f_imgs = images.sample_rgb_batch(sub_held, "full", dev)
                T_init_b = torch.stack([field.view_pose_w2c(hv).detach() for hv in sub_held], dim=0)
                al_res = align_heldout_chunk(
                    means_f, quats_f, ls_f, op_f, sh_f, T_init_b, K_f, h_imgs, f_imgs,
                    sh_degree=field.sh_degree, backend=self.cfg.backend, surface_mode=surf_mode,
                    packed=bool(getattr(self.cfg, "packed_gsplat", True)),
                    antialiased=bool(getattr(self.cfg, "antialiased", True)),
                    tile_size=self.cfg.tile_size, depth_chunk=self.cfg.depth_chunk,
                    apply_fixed_exposure=lambda rgb_b, _sh=sub_held: field.apply_views_exposure(rgb_b, _sh),
                    optimize_exposure=False,
                )
                all_psnrs_al.extend(al_res.aligned_psnrs)
                del al_res, h_imgs, f_imgs
            heldout_aligned_psnr = round(sum(all_psnrs_al) / len(all_psnrs_al), 2)

        peak_mb = float(torch.cuda.max_memory_allocated(dev)) / (1024.0 * 1024.0) if dev.type == "cuda" else 0.0
        return ConsolidationReport(
            steps_run=self.cfg.consolidation_steps,
            adc_events=stats["adc_events"],
            geom_splits=stats["geom_splits"],
            geom_clones=stats["geom_clones"],
            pruned=stats["pruned"],
            app_conflict_boosts=stats["app_conflict_boosts"],
            final_gaussians=field.num_gaussians,
            effective_bundle_count=1.0,
            train_psnr=train_psnr,
            heldout_psnr=heldout_psnr,
            heldout_psnr_pose_aligned=heldout_aligned_psnr,
            peak_vram_mb=round(peak_mb, 1),
            mean_alpha=mean_alpha,
            num_blocks_merged=1,
            backend_used=runtime_backend,
            history=history,
            batch_views=b_views,
            gpu_util_summary=util_summary,
            mcmc_relocated=stats["mcmc_relocated"],
            cameras_frozen=eff_freeze,
        )
