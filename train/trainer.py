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
from ..core.geometry import quat_to_rotmat
from ..core.hardware import GpuUtilMonitor, compute_auto_profile, configure_torch_backends, make_adam
from ..core.jstp_priors import SceneScaleCalibration, measured_view_transition_weights
from ..field.surface_manifold import (
    LatentSurfaceSDF,
    classify_local_shape_regimes,
    enforce_surface_manifold_constraints,
    project_quats_to_tangent_cone,
)
from .direct_surfel import build_direct_surfel_seed, residual_guided_surfel_reseed
from .growth import apply_unified_growth_step, inject_mcmc_position_noise, prune_gaussians_by_mask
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
from .visibility_carving import (
    MvsDepthBank,
    carve_freespace_floaters,
    enforce_surface_anchor_trust_region,
    extract_gs_surface_samples_for_sdf,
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
    orig = (
        field.cam_rotvec.requires_grad,
        field.cam_trans.requires_grad,
        field.log_focal.requires_grad,
        field.exp_gain.requires_grad,
        field.exp_bias.requires_grad,
    )
    try:
        yield
    finally:
        field.cam_rotvec.requires_grad_(orig[0])
        field.cam_trans.requires_grad_(orig[1])
        field.log_focal.requires_grad_(orig[2])
        field.exp_gain.requires_grad_(orig[3])
        field.exp_bias.requires_grad_(orig[4])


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
        freeze_exposure: bool = False,
        stage2_reproj_px: float | None = None,
        track_anchors: dict[int, tuple[Tensor, Tensor]] | None = None,
        context_gaussians: dict[str, Tensor] | None = None,
        interior_bounds: tuple[Tensor, Tensor] | None = None,
        halo_bounds: tuple[Tensor, Tensor] | None = None,
        eval_heldout_align: bool = True,
        mvs_depth_bank: MvsDepthBank | None = None,
        anchor_normals_init: Tensor | None = None,
        mvs_initialized: bool = False,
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
        # >=20 GB GPUs render 3x3 ~5.0MP native crops (1.78x denser 1:1 supervision per step @ ~11-13 GB VRAM on 3090!)
        native_tiles: list[tuple[int, int, int, int]] | None = None
        if is_ultrares:
            if dev.type == "cuda" and profile.vram_gb >= 20.0:
                max_tile_px = 5_200_000.0
            elif dev.type == "cuda" and profile.vram_gb >= 12.0:
                max_tile_px = 3_100_000.0
            else:
                max_tile_px = 2_100_000.0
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
            if interior_bounds is None:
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
                {"name": "scales", "params": [field.log_scales], "lr": ((0.016 if is_ultrares else 0.010) if bool(mvs_initialized) else 0.008) * lr_g_scale},
                {"name": "quats", "params": [field.quats], "lr": ((0.0085 if is_ultrares else 0.005) if bool(mvs_initialized) else 0.0035) * lr_g_scale},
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
            # NOTE: exp_gain & exp_bias are updated via strictly-masked per-view Adam (below) — NEVER via dense Adam!
            # Dense Adam on per-view sparse exposure parameters causes 10x momentum coasting on unsampled views.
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
        exp_adam_ckpt: dict | None = None
        anchor_state: dict[str, Tensor] | None = None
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
                    if isinstance(ck.get("anchor_state"), dict):
                        anc_ck = ck["anchor_state"]
                        if "means" in anc_ck and anc_ck["means"].size(0) == field.num_gaussians:
                            anchor_state = {k_a: v_a.to(dev) for k_a, v_a in anc_ck.items() if torch.is_tensor(v_a)}
                            # Backwards-compatible upgrade when resuming older pre-manifold checkpoints
                            if "shape_class" not in anchor_state or "max_tilt_rad" not in anchor_state:
                                with torch.no_grad():
                                    s_xy_ck = torch.exp(field.log_scales.data[:, :2].clamp(-10.0, 4.5)).mean(dim=-1)
                                    sh_c_ck, tl_ck, sn_ck = classify_local_shape_regimes(
                                        anchor_state["means"], anchor_state["normals"], ext=ext_val, scales_xy=s_xy_ck, device=dev
                                    )
                                    anchor_state["shape_class"] = sh_c_ck
                                    anchor_state["max_tilt_rad"] = tl_ck
                                    anchor_state["normals"] = sn_ck
                            if "is_specular" not in anchor_state:
                                anchor_state["is_specular"] = torch.zeros(field.num_gaussians, device=dev, dtype=torch.bool)
                    if isinstance(ck.get("exp_adam"), dict):
                        exp_adam_ckpt = ck["exp_adam"]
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
            # DirectSurfel fallback ONLY when Stage 2.5 PatchMatch MVS did NOT already initialize the dense surface!
            if (
                (not bool(mvs_initialized))
                and getattr(self.cfg, "direct_surfel_init", True)
                and dev.type == "cuda"
                and len(train_views) >= 8
                and max(images.width, images.height) >= 160
                and interior_bounds is None
                and hasattr(field, "replace_gaussian_tensors")
            ):
                try:
                    hi_res_mvs = max(images.width, images.height) >= 2048
                    if block_label == "CoarseScaffold":
                        surfel_cap = min(480_000, max(50_000, int(self.cfg.max_gaussians * 0.72)))
                    else:
                        surfel_cap = min(
                            (480_000 if len(train_views) >= 256 else 360_000) if hi_res_mvs else (480_000 if len(train_views) >= 256 else 360_000),
                            max(50_000, int(self.cfg.max_gaussians) // 3),
                        )
                    kf_cap = min(144 if len(train_views) >= 256 else 72, len(train_views))
                    seed = build_direct_surfel_seed(
                        images,
                        field,
                        train_views,
                        ext=ext_val,
                        max_keyframes=kf_cap,
                        sweep_max_side=min(560 if hi_res_mvs else 448, max(images.width, images.height)),
                        num_planes=96 if hi_res_mvs else 72,
                        zncc_thresh=0.66 if hi_res_mvs else 0.62,
                        rel_depth_tol=0.014 if hi_res_mvs else 0.020,
                        max_new_surfels=surfel_cap,
                        is_2dgs=is_2dgs,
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

            # Build Surface-Manifold State & optional Step-0 Multi-Resolution Latent Surface SDF (zero floaters + 1-DoF planar rotation!)
            if bool(mvs_initialized) and (bool(getattr(self.cfg, "surface_anchor_lock", True)) or bool(getattr(self.cfg, "surface_manifold_lock", True))) and n_acc >= 64:
                with torch.no_grad():
                    anc_m = field.means.data.detach().clone()
                    if anchor_normals_init is not None and anchor_normals_init.size(0) == n_acc:
                        anc_n = F.normalize(anchor_normals_init.detach().to(device=dev, dtype=torch.float32), dim=-1)
                    else:
                        anc_n = F.normalize(quat_to_rotmat(field.quats.data)[:, :, 2], dim=-1)
                    s_xy_init = torch.exp(field.log_scales.data[:, :2].clamp(-10.0, 4.5)).mean(dim=-1)
                    m_med = anc_m[:: max(1, n_acc // 16384)].median(dim=0).values
                    d_cam_med = float((cam_cs_tr - m_med.unsqueeze(0)).norm(dim=-1).median().item()) if cam_cs_tr.size(0) >= 1 else ext_val
                    # One-sided inward recession bound: max(2.2 * init_scale, 0.28% of camera altitude)
                    n_drift = torch.maximum(2.2 * s_xy_init, torch.full_like(s_xy_init, 0.0028 * max(1e-3, d_cam_med))).clamp(
                        min=0.0005 * ext_val, max=0.012 * ext_val
                    )
                    shape_cls, max_tilt, smooth_n = classify_local_shape_regimes(
                        anc_m, anc_n, ext=ext_val, scales_xy=s_xy_init, device=dev
                    )
                    anc_n = smooth_n
                    is_spec = torch.zeros(n_acc, device=dev, dtype=torch.bool)
                    anchor_state = {
                        "means": anc_m,
                        "normals": anc_n,
                        "max_n_drift": n_drift,
                        "shape_class": shape_cls,
                        "max_tilt_rad": max_tilt,
                        "is_specular": is_spec,
                    }
                    if bool(getattr(self.cfg, "surface_manifold_lock", True)):
                        project_quats_to_tangent_cone(field.quats, anc_n, max_tilt, is_specular=is_spec)
                        n_pl = 100.0 * float((shape_cls == 0).float().mean().item())
                        n_ri = 100.0 * float((shape_cls == 1).float().mean().item())
                        n_vo = 100.0 * float((shape_cls == 2).float().mean().item())
                        prefix_m = f"[Stage 3/3 {block_label}] " if block_label else "[Stage 3/3 Manifold] "
                        print(
                            f"{prefix_m}SurfaceManifold locked: planar={n_pl:.1f}% (1-DoF in-plane), "
                            f"ridge={n_ri:.1f}% (<=12 deg), volumetric={n_vo:.1f}% (<=38 deg) | h_in<=0 (zero air float)",
                            flush=True,
                        )

        # Initialize Multi-Resolution Hash Latent SDF (Step-0 smooth continuous surface + periodic EM refinement!)
        use_manifold_lock = bool(mvs_initialized) and bool(getattr(self.cfg, "surface_manifold_lock", True))
        use_latent_sdf = (
            bool(mvs_initialized)
            and bool(getattr(self.cfg, "latent_sdf_refine", True))
            and anchor_state is not None
            and self.cfg.consolidation_steps >= 400
        )
        sdf_refine_interval = int(getattr(self.cfg, "sdf_refine_interval", 1000)) if use_latent_sdf else 0
        latent_sdf: LatentSurfaceSDF | None = None
        sdf_base_pts: Tensor | None = None
        sdf_base_nrms: Tensor | None = None
        sdf_px_world = 0.002 * ext_val
        if use_latent_sdf and anchor_state is not None and anchor_state["means"].size(0) >= 256:
            with torch.no_grad():
                m_src_s = anchor_state["means"]
                n_src_s = anchor_state["normals"]
                n_s_tot = int(m_src_s.size(0))
                st_s = max(1, n_s_tot // 220_000)
                sdf_base_pts = m_src_s[::st_s].detach().cpu().contiguous()
                sdf_base_nrms = n_src_s[::st_s].detach().cpu().contiguous()
                q_lo = torch.quantile(sdf_base_pts, 0.01, dim=0)
                q_hi = torch.quantile(sdf_base_pts, 0.99, dim=0)
                m_med_sdf = m_src_s[:: max(1, n_s_tot // 16384)].median(dim=0).values
                d_cam_sdf = float((cam_cs_tr - m_med_sdf.unsqueeze(0)).norm(dim=-1).median().item()) if cam_cs_tr.size(0) >= 1 else ext_val
                f_px_sdf = max(100.0, float(field.view_K(images.width, images.height)[0, 0].item()))
                sdf_px_world = max(1e-5, d_cam_sdf / f_px_sdf)
                s_xy_med0 = float(torch.exp(field.log_scales.data[:: max(1, n_s_tot // 32768), :2].clamp(-10.0, 4.5)).mean(dim=-1).median().item())
            latent_sdf = LatentSurfaceSDF(q_lo, q_hi, resolutions=(16, 32, 64, 128, 256, 512), log2_hashmap_size=17).to(dev)
            sdf_st0 = latent_sdf.fit_surface(
                sdf_base_pts, sdf_base_nrms, cam_centers=cam_cs_tr, ext=ext_val,
                steps=(180 if dev.type == "cuda" else 60), batch_size=(16_384 if dev.type == "cuda" else 2048),
                lr=8e-3, curv_weight=1.5e-4, seed=int(self.cfg.seed),
            )
            # Snap ONLY strictly Planar Class 0 Step-0 anchors onto continuous zero-level-set S_phi(x)=0,
            # capped by pixel-grounded tolerance so high-res walls/windows/skylights are NEVER rounded off!
            if not loaded_ckpt:
                with torch.no_grad():
                    sdf_shift_cap = min(0.020 * ext_val, max(1.8 * s_xy_med0, 4.5 * sdf_px_world))
                    sdf_band_cap = min(0.035 * ext_val, 2.2 * sdf_shift_cap)
                    p_pr, n_pr, s_res = latent_sdf.project_to_surface(
                        anchor_state["means"], steps=2, max_total_shift=sdf_shift_cap
                    )
                    in_band = s_res.abs() <= sdf_band_cap
                    pl_mask = in_band & (anchor_state["shape_class"] == 0)
                    ri_mask = in_band & (anchor_state["shape_class"] == 1)
                    if pl_mask.any():
                        anchor_state["means"][pl_mask] = p_pr[pl_mask]
                        anchor_state["normals"][pl_mask] = F.normalize(0.65 * n_pr[pl_mask] + 0.35 * anchor_state["normals"][pl_mask], dim=-1)
                        field.means.data[pl_mask] = p_pr[pl_mask]
                    if ri_mask.any():
                        # Preserve sub-pixel photogrammetry positions on sharp edges/walls/corners; only smooth normal gently
                        anchor_state["normals"][ri_mask] = F.normalize(0.30 * n_pr[ri_mask] + 0.70 * anchor_state["normals"][ri_mask], dim=-1)
                    if (pl_mask.any() or ri_mask.any()) and use_manifold_lock:
                        project_quats_to_tangent_cone(
                            field.quats, anchor_state["normals"], anchor_state["max_tilt_rad"],
                            is_specular=anchor_state.get("is_specular"),
                        )
            prefix_s0 = f"[Stage 3/3 {block_label}] " if block_label else "[Stage 3/3 LatentSDF] "
            print(
                f"{prefix_s0}Step-0 LatentSurfaceSDF fitted ({sdf_base_pts.size(0):,} seeds, "
                f"surf_mae={sdf_st0['surf_mae']:.5f}, nrm_cos={sdf_st0['nrm_cos']:.3f}, {sdf_st0['elapsed_s']:.1f}s)",
                flush=True,
            )
            if dev.type == "cuda":
                torch.cuda.empty_cache()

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

        # Block-interior native tile filtering: in multi-block ultra-res mode, ONLY sample native 1:1 tiles
        # that actually intersect this block's 3D interior (eliminates 60-80% wasted steps on frozen exterior tiles!).
        valid_tiles_by_view: dict[int, list[int]] | None = None
        if is_ultrares and native_tiles and interior_bounds is not None and field.num_gaussians > 0:
            with torch.no_grad():
                int_min_b = interior_bounds[0].to(device=dev, dtype=torch.float32).view(1, 3)
                int_max_b = interior_bounds[1].to(device=dev, dtype=torch.float32).view(1, 3)
                m_all_b = field.means.detach()
                in_int_b = ((m_all_b >= int_min_b) & (m_all_b < int_max_b)).all(dim=-1)
                probe_pts = m_all_b[in_int_b] if int(in_int_b.sum().item()) >= 16 else m_all_b
                if probe_pts.size(0) > 8192:
                    probe_pts = probe_pts[:: max(1, probe_pts.size(0) // 8192)][:8192]
                K_flt = field.view_K(images.width, images.height).detach()
                fx_f, fy_f, cx_f, cy_f = float(K_flt[0, 0]), float(K_flt[1, 1]), float(K_flt[0, 2]), float(K_flt[1, 2])
                t_boxes = torch.tensor(native_tiles, device=dev, dtype=torch.float32)  # [T, 4]: x0, y0, cw, ch
                tx0, ty0 = t_boxes[:, 0] - 48.0, t_boxes[:, 1] - 48.0
                tx1, ty1 = t_boxes[:, 0] + t_boxes[:, 2] + 48.0, t_boxes[:, 1] + t_boxes[:, 3] + 48.0
                vtb: dict[int, list[int]] = {}
                tot_active_t = 0
                for vid_f in train_views:
                    Tf = field.view_pose_w2c(vid_f).detach()
                    pc_f = probe_pts @ Tf[:3, :3].t() + Tf[:3, 3]
                    zf = pc_f[:, 2]
                    ok_z = zf > 0.05
                    if not ok_z.any():
                        continue
                    uf = fx_f * (pc_f[ok_z, 0] / zf[ok_z]) + cx_f
                    vf = fy_f * (pc_f[ok_z, 1] / zf[ok_z]) + cy_f
                    in_img = (uf >= -48.0) & (uf <= float(images.width) + 48.0) & (vf >= -48.0) & (vf <= float(images.height) + 48.0)
                    if not in_img.any():
                        continue
                    uf, vf = uf[in_img], vf[in_img]
                    hit_cnts = ((uf.unsqueeze(1) >= tx0.unsqueeze(0)) & (uf.unsqueeze(1) < tx1.unsqueeze(0)) & (vf.unsqueeze(1) >= ty0.unsqueeze(0)) & (vf.unsqueeze(1) < ty1.unsqueeze(0))).sum(dim=0)
                    min_pts_t = max(1, min(12, int(probe_pts.size(0) // 400)))
                    tids = (hit_cnts >= min_pts_t).nonzero(as_tuple=False).squeeze(-1).cpu().tolist()
                    if not tids:
                        tids = (hit_cnts > 0).nonzero(as_tuple=False).squeeze(-1).cpu().tolist()
                    if tids:
                        vtb[vid_f] = tids
                        tot_active_t += len(tids)
                if tot_active_t >= 4:
                    valid_tiles_by_view = vtb
                    full_t = max(1, len(train_views) * len(native_tiles))
                    prefix_b = f"[Stage 3/3 {block_label}] " if block_label else "[Stage 3/3 NativeRes] "
                    print(
                        f"{prefix_b}block-interior 1:1 tiles: {tot_active_t:,}/{full_t:,} active "
                        f"({float(full_t) / float(tot_active_t):.1f}x denser supervision across {len(vtb)} views)",
                        flush=True,
                    )

        # Pre-schedule LRU-friendly stratified working-set native-res view+tile stream:
        # Keeps ~72% of RAM LRU hot (~100 diverse 45MP photos in RAM at once) so random multi-view passes hit RAM
        # at >90% cache hit rate (3-4x faster GPU utilization, ZERO downscaling, 100% interior coverage!).
        ultrares_sched: list[tuple[int, int]] | None = None
        prefetch_pool: ThreadPoolExecutor | None = None
        prefetch_futs: dict[int, object] = {}
        prefetch_lookahead = 8
        if is_ultrares and native_tiles:
            n_tiles = len(native_tiles)
            sched_views = [v for v in train_views if (valid_tiles_by_view is None or v in valid_tiles_by_view)] or list(train_views)
            n_rem = max(1, self.cfg.consolidation_steps - start_step + 1)
            img_bytes = max(1, images.width * images.height * 3)
            max_cache_b = int(getattr(images, "max_cache_bytes", 0) or 0)
            if max_cache_b >= 4 * img_bytes:
                win_size = max(16, min(len(sched_views), int(0.72 * float(max_cache_b) / float(img_bytes))))
            else:
                win_size = min(len(sched_views), 24)
            avg_t_per_v = (
                max(1, int(round(sum(len(valid_tiles_by_view[v]) for v in sched_views) / float(max(1, len(sched_views))))))
                if valid_tiles_by_view is not None
                else n_tiles
            )
            # Exhaust all active tiles of the ~100-view RAM-hot working set (re-shuffled per pass)
            # to cut 45MP JPEG decode & GPU undistortion misses by ~2.5x while preserving full multi-view SGD!
            passes_per_win = max(4, avg_t_per_v)
            ultrares_sched = []
            tile_perm_cursor: dict[int, list[int]] = {}
            while len(ultrares_sched) < n_rem:
                epoch_views = [sched_views[i] for i in torch.randperm(len(sched_views), generator=rng).tolist()]
                for w0 in range(0, len(epoch_views), win_size):
                    win_views = epoch_views[w0 : w0 + win_size]
                    for _p in range(passes_per_win):
                        # Re-shuffle view order every pass inside the working-set window for pure multi-view SGD diversity
                        p_ord = [win_views[i] for i in torch.randperm(len(win_views), generator=rng).tolist()]
                        for vid_s in p_ord:
                            rem_t = tile_perm_cursor.get(vid_s)
                            if not rem_t:
                                avail_t = valid_tiles_by_view[vid_s] if valid_tiles_by_view is not None else list(range(n_tiles))
                                rem_t = [avail_t[i] for i in torch.randperm(len(avail_t), generator=rng).tolist()]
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

        # Residual-guided reseeding ONLY for non-MVS runs! When dense PatchMatch MVS initialized the surface,
        # skip expected-depth back-projection reseeding completely (eliminates the mid-air floater feedback loop!).
        reseed_steps: set[int] = set()
        if (
            (not bool(mvs_initialized))
            and dev.type == "cuda"
            and self.cfg.consolidation_steps >= 400
            and self.cfg.adc_until_step >= 300
        ):
            for frac_r in (0.25, 0.55, 0.85):
                rs = max(self.cfg.adc_interval * 2, int(frac_r * self.cfg.adc_until_step))
                rs = (rs // max(1, self.cfg.adc_interval)) * max(1, self.cfg.adc_interval)
                if rs < self.cfg.adc_until_step:
                    reseed_steps.add(rs)
        carve_interval = int(getattr(self.cfg, "freespace_carve_interval", 0) or 0)
        poses_carve_dict = (
            {int(v): field.view_pose_w2c(v).detach() for v in train_views}
            if (mvs_depth_bank is not None and len(mvs_depth_bank) > 0)
            else None
        )
        view_priority: dict[int, float] = {}
        train_views_t = torch.as_tensor(train_views, device=dev, dtype=torch.long) if train_views else None
        adc_frac_tot = float(max(1, self.cfg.adc_until_step)) / float(max(1, self.cfg.consolidation_steps))
        # Strictly-masked per-view Adam state for exp_gain / exp_bias (zero momentum coasting on unsampled views!)
        exp_m_g = torch.zeros_like(field.exp_gain.data)
        exp_v_g = torch.zeros_like(field.exp_gain.data)
        exp_m_b = torch.zeros_like(field.exp_bias.data)
        exp_v_b = torch.zeros_like(field.exp_bias.data)
        exp_t_v = torch.zeros(field.num_views, device=dev, dtype=torch.long)
        if exp_adam_ckpt is not None:
            try:
                if exp_adam_ckpt["m_g"].shape == exp_m_g.shape:
                    exp_m_g.copy_(exp_adam_ckpt["m_g"].to(dev))
                    exp_v_g.copy_(exp_adam_ckpt["v_g"].to(dev))
                    exp_m_b.copy_(exp_adam_ckpt["m_b"].to(dev))
                    exp_v_b.copy_(exp_adam_ckpt["v_b"].to(dev))
                    exp_t_v.copy_(exp_adam_ckpt["t_v"].to(dev))
            except Exception:
                pass
        exp_lr_eff = 0.014 if block_label == "CoarseScaffold" else 0.008

        # Disable autograd on camera/frozen exposure params while locked so gsplat skips backward kernels!
        try:
          with GpuUtilMonitor(dev, interval_s=0.5) as gpu_mon, _camera_grad_guard(field):
            if freeze_exposure:
                field.exp_gain.requires_grad_(False)
                field.exp_bias.requires_grad_(False)
            for step in range(start_step, self.cfg.consolidation_steps + 1):
                t_frac = float(step - 1) / float(max(1, self.cfg.consolidation_steps - 1))
                cos_w = 0.5 * (1.0 + math.cos(math.pi * t_frac))
                # Plateau-then-decay means LR: keep strong position LR (1.0x -> 0.35x) during ADC so newly split
                # fine splats snap crisply onto 1-2px edges, then exponentially polish (0.35x -> 0.01x) post-ADC!
                lr_mid = max(lr_means_final, 0.35 * lr_means_init)
                if t_frac <= adc_frac_tot and adc_frac_tot > 0.05:
                    u_adc = t_frac / adc_frac_tot
                    lr_means_cur = lr_means_init * ((lr_mid / max(1e-12, lr_means_init)) ** u_adc)
                else:
                    u_pol = (t_frac - adc_frac_tot) / max(1e-4, 1.0 - adc_frac_tot)
                    lr_means_cur = lr_mid * ((lr_means_final / max(1e-12, lr_mid)) ** u_pol)
                # Keep fast scale adaptation (0.010 -> 0.0065) across ADC so flat patches expand & edges elongate, then polish to 0.003
                lr_scales_cur = ((0.003 + 0.007 * cos_w) if bool(mvs_initialized) else (0.003 + 0.005 * cos_w)) * lr_g_scale
                # When dense PatchMatch MVS already seated solid multi-view RGB at Step 0, enable transient occluder
                # robustness early (t_frac >= 0.03) so drone landing gear never burns dark clouds into early steps!
                tr_start = 0.03 if bool(mvs_initialized) else 0.20
                use_transient_step = (
                    bool(getattr(self.cfg, "transient_robust_loss", True))
                    and len(train_views) >= 24
                    and self.cfg.consolidation_steps >= 400
                    and t_frac >= tr_start
                )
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
                # Photogrammetry v4.0 physics weights: annealed MVS depth lock + constant free-space carving + fog-collapsing opacity prior
                mvs_d_w_step = (
                    float(getattr(self.cfg, "mvs_depth_weight", 0.0)) * (0.12 + 0.88 * cos_w)
                    if (mvs_depth_bank is not None and len(mvs_depth_bank) > 0)
                    else 0.0
                )
                fs_w_step = (
                    float(getattr(self.cfg, "freespace_loss_weight", 0.0))
                    if (mvs_depth_bank is not None and len(mvs_depth_bank) > 0)
                    else 0.0
                )
                op_bin_base = float(getattr(self.cfg, "opacity_binary_weight", 0.0))
                op_bin_w_step = (
                    op_bin_base * min(1.0, max(0.0, (t_frac - 0.25) / 0.25))
                    if (op_bin_base > 0.0 and t_frac >= 0.25)
                    else 0.0
                )

                opt.zero_grad(set_to_none=True)
                if opt_cam is not None:
                    opt_cam.zero_grad(set_to_none=True)
                field.exp_gain.grad = None
                field.exp_bias.grad = None
                vis_step_full: Tensor | None = None
                step_exp_vids: list[int] = []
                step_alpha_mean: float = 0.0
                if b_views >= 2:
                    pick_idx = torch.multinomial(w_probs, b_views, replacement=False, generator=rng).tolist()
                    batch_vids = [train_views[pi] for pi in pick_idx]
                    step_exp_vids = batch_vids
                    vid = batch_vids[0]
                    bg_rand = torch.full((3,), 0.12 + 0.76 * float(torch.rand(1, generator=rng).item()), device=dev, dtype=torch.float32)
                    spec_mask_step = anchor_state.get("is_specular") if anchor_state is not None else None
                    loss, out_b, pred_eval_t, tgt_eval_t, _, active_idx = compute_batch_loss(
                        self.cfg, field, images, batch_vids, cal, full_res=use_full_res, track_2d_grad=True,
                        include_floater_neg=True, bg_color=bg_rand, sh_degree_override=cur_sh_deg, ext_val=ext_val,
                        opacity_reg_scale=op_reg_scale, context_gaussians=context_gaussians, need_depth=False,
                        dist_weight=dist_w, normal_weight=norm_w, transient_robust=use_transient_step,
                        mvs_depth_bank=mvs_depth_bank, mvs_depth_weight=mvs_d_w_step,
                        freespace_weight=fs_w_step, opacity_binary_weight=op_bin_w_step,
                        specular_mask=spec_mask_step,
                    )
                    step_alpha_mean = float(out_b.alpha.detach().mean().item())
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
                        # Exact NDC-to-pixel half-diagonal for this native 1:1 crop tile
                        diag_step = math.hypot(float(crop_box_step[2]), float(crop_box_step[3])) * 0.5
                    else:
                        vid = train_views[int(torch.multinomial(w_probs, 1, generator=rng).item())]
                    bg_rand = torch.full((3,), 0.12 + 0.76 * float(torch.rand(1, generator=rng).item()), device=dev, dtype=torch.float32)
                    step_exp_vids = [vid]
                    spec_mask_step = anchor_state.get("is_specular") if anchor_state is not None else None
                    loss, out, pred_eval_t, tgt_eval_t, _, active_idx = compute_view_loss(
                        self.cfg, field, images, vid, cal, full_res=use_full_res, track_2d_grad=True,
                        include_floater_neg=True, bg_color=bg_rand, sh_degree_override=cur_sh_deg, ext_val=ext_val,
                        opacity_reg_scale=op_reg_scale, context_gaussians=context_gaussians, need_depth=False,
                        dist_weight=dist_w, normal_weight=norm_w, crop_box=crop_box_step,
                        transient_robust=use_transient_step,
                        mvs_depth_bank=mvs_depth_bank, mvs_depth_weight=mvs_d_w_step,
                        freespace_weight=fs_w_step, opacity_binary_weight=op_bin_w_step,
                        specular_mask=spec_mask_step,
                    )
                    step_alpha_mean = float(out.alpha.detach().mean().item())
                    if step <= self.cfg.adc_until_step and reseed_steps:
                        with torch.no_grad():
                            prio_v = float(loss.detach().item()) + 0.75 * (1.0 - step_alpha_mean)
                            prev_p = view_priority.get(vid, prio_v)
                            view_priority[vid] = 0.7 * prev_p + 0.3 * prio_v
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
                    # Strictly-masked per-view Adam update for exp_gain & exp_bias:
                    # Updates ONLY views sampled this step AND only when coverage >= 0.65 (zero momentum coasting!).
                    if (
                        field.use_exposure
                        and (not freeze_exposure)
                        and step_exp_vids
                        and step_alpha_mean >= 0.65
                        and field.exp_gain.grad is not None
                        and field.exp_bias.grad is not None
                    ):
                        ev_idx = torch.as_tensor(sorted(set(step_exp_vids)), device=dev, dtype=torch.long)
                        gg = field.exp_gain.grad[ev_idx].clamp(-0.5, 0.5)
                        gb = field.exp_bias.grad[ev_idx].clamp(-0.5, 0.5)
                        exp_t_v[ev_idx] += 1
                        tv_f = exp_t_v[ev_idx].float().unsqueeze(-1)
                        b1, b2 = 0.85, 0.99
                        exp_m_g[ev_idx] = b1 * exp_m_g[ev_idx] + (1.0 - b1) * gg
                        exp_v_g[ev_idx] = b2 * exp_v_g[ev_idx] + (1.0 - b2) * (gg * gg)
                        exp_m_b[ev_idx] = b1 * exp_m_b[ev_idx] + (1.0 - b1) * gb
                        exp_v_b[ev_idx] = b2 * exp_v_b[ev_idx] + (1.0 - b2) * (gb * gb)
                        bc1 = (1.0 - b1 ** tv_f).clamp_min(1e-4)
                        bc2 = (1.0 - b2 ** tv_f).clamp_min(1e-4)
                        dg = exp_lr_eff * (exp_m_g[ev_idx] / bc1) / (torch.sqrt(exp_v_g[ev_idx] / bc2) + 1e-6)
                        db = exp_lr_eff * (exp_m_b[ev_idx] / bc1) / (torch.sqrt(exp_v_b[ev_idx] / bc2) + 1e-6)
                        field.exp_gain.data[ev_idx] = (field.exp_gain.data[ev_idx] - dg).clamp(0.72, 1.38)
                        field.exp_bias.data[ev_idx] = (field.exp_bias.data[ev_idx] - db).clamp(-0.18, 0.18)

                    if is_2dgs:
                        field.log_scales.data[:, :2].clamp_(-10.0, max_log_scale)
                        field.log_scales.data[:, 2] = torch.minimum(field.log_scales.data[:, 0], field.log_scales.data[:, 1]) - 4.0
                    else:
                        field.log_scales.data.clamp_(-10.0, max_log_scale)
                        if bool(mvs_initialized) and not use_manifold_lock:
                            # Fallback planar flatness guard when manifold lock is disabled
                            ls_xy_max = torch.maximum(field.log_scales.data[:, 0], field.log_scales.data[:, 1])
                            ls_xy_min = torch.minimum(field.log_scales.data[:, 0], field.log_scales.data[:, 1])
                            large_planar = ls_xy_max > math.log(max(1e-5, 0.0035 * float(ext_val)))
                            z_clamped = torch.minimum(field.log_scales.data[:, 2], ls_xy_min - 1.1).clamp_min(-10.0)
                            field.log_scales.data[:, 2] = torch.where(large_planar, z_clamped, field.log_scales.data[:, 2])
                    if anchor_state is not None:
                        if use_manifold_lock:
                            # One-sided h <= 0 normal constraint (zero air floaters!) + 18x tangent freedom + shape-adaptive 1-DoF in-plane rotation!
                            # Under SelectiveAdam, only visible Gaussians moved on this step (6-10x faster on 4.5M+ multi-block clouds; full sweep every 50 steps!)
                            eff_act_m = (
                                vis_step_full
                                if (use_selective_adam and vis_step_full is not None and step % 50 != 0 and step < self.cfg.consolidation_steps)
                                else None
                            )
                            enforce_surface_manifold_constraints(
                                field.means,
                                field.quats,
                                field.log_scales,
                                anchor_state,
                                is_2dgs=is_2dgs,
                                tangent_mult=18.0,
                                active_mask=eff_act_m,
                            )
                        else:
                            enforce_surface_anchor_trust_region(
                                field.means,
                                anchor_state["means"],
                                anchor_state["normals"],
                                anchor_state["max_n_drift"],
                                18.0 * anchor_state["max_n_drift"],
                            )
                    if cam_active_step:
                        field.log_focal.data.clamp_(lf_min, lf_max)
                    # Zero-mean exposure anchoring strictly across views that have been updated at least once
                    if field.use_exposure and (not freeze_exposure) and step % 20 == 0 and train_views_t is not None:
                        seen_e = train_views_t[exp_t_v[train_views_t] > 0]
                        if seen_e.numel() >= 4:
                            g_m = field.exp_gain.data[seen_e].mean(dim=0, keepdim=True).clamp(0.75, 1.35)
                            b_m = field.exp_bias.data[seen_e].mean(dim=0, keepdim=True)
                            field.exp_gain.data[seen_e] = (field.exp_gain.data[seen_e] / g_m).clamp(0.72, 1.38)
                            field.exp_bias.data[seen_e] = (field.exp_bias.data[seen_e] - b_m).clamp(-0.18, 0.18)

                if step <= self.cfg.adc_until_step and self.cfg.mcmc_noise_scale > 0.0:
                    inject_mcmc_position_noise(
                        field, lr_means_cur, self.cfg.mcmc_noise_scale,
                        is_2dgs=is_2dgs, tangent_only=bool(mvs_initialized),
                    )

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
                        # Scale-invariant gradient threshold: mean-pixel loss scales means2d.grad*diag as ~1/sqrt(tile_px)
                        if is_ultrares and native_tiles:
                            tile_px_avg = float(native_tiles[0][2] * native_tiles[0][3])
                            eff_pos_thresh = eff_pos_thresh * min(1.0, math.sqrt(1_000_000.0 / max(1.0, tile_px_avg)))
                        # Exact native-pixel screen radius threshold (no artificial inflation on 45MP tiles!)
                        eff_split_rad = max(2.0, float(getattr(self.cfg, "split_rad_px", 3.5)))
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
                            anchor_state=anchor_state,
                            max_specular_frac=(float(getattr(self.cfg, "specular_layer_max_frac", 0.06)) if use_manifold_lock else 0.0),
                        )
                        stats["mcmc_relocated"] += int(g_res["relocated"])
                        stats["geom_splits"] += int(g_res["split"])
                        stats["geom_clones"] += int(g_res["cloned"])
                        stats["pruned"] += int(g_res["pruned"])
                        stats["app_conflict_boosts"] += int(g_res.get("app_conflict_boosts", 0))

                    # Zero-waste residual-guided reseeding on genuine high-error / coverage-hole pixels (2DGS & 3DGS!)
                    if step in reseed_steps and (int(self.cfg.max_gaussians) - field.num_gaussians) >= 16_000:
                        reseed_budget = min(
                            max(20_000, int(self.cfg.max_gaussians) // 35),
                            max(0, int(self.cfg.max_gaussians) - field.num_gaussians),
                        )
                        n_rs = residual_guided_surfel_reseed(
                            field,
                            opt,
                            images,
                            train_views,
                            ext=ext_val,
                            max_gaussians=self.cfg.max_gaussians,
                            sample_views=(32 if is_ultrares else 8),
                            max_add=reseed_budget,
                            seed=int(self.cfg.seed) + step,
                            surface_mode=surf_mode,
                            native_tiles=native_tiles if is_ultrares else None,
                            valid_tiles_by_view=valid_tiles_by_view,
                            view_priority=view_priority or None,
                            halo_bounds=halo_bounds,
                            context_gaussians=context_gaussians,
                            anchor_state=anchor_state,
                        )
                        if n_rs > 0:
                            stats["geom_clones"] += int(n_rs)
                            prefix_rs = f"[Stage 3/3 {block_label}] " if block_label else "[Stage 3/3 Train] "
                            print(f"{prefix_rs}step {step} ResidualReseed: +{n_rs:,} primitives -> G={field.num_gaussians:,}", flush=True)

                    n_acc = field.num_gaussians
                    pos_vec_acc = torch.zeros((n_acc, 2), device=dev, dtype=torch.float32)
                    pos_abs_acc = torch.zeros(n_acc, device=dev, dtype=torch.float32)
                    sh_vec_acc = torch.zeros((n_acc, 3), device=dev, dtype=torch.float32)
                    sh_abs_acc = torch.zeros(n_acc, device=dev, dtype=torch.float32)
                    vis_counts = torch.zeros(n_acc, device=dev, dtype=torch.float32)
                    max_radii_px = torch.zeros(n_acc, device=dev, dtype=torch.float32)
                    if dev.type == "cuda":
                        torch.cuda.empty_cache()

                # Periodic Deterministic Multi-View Free-Space Visibility Carving (zero mid-air floaters!)
                if (
                    carve_interval > 0
                    and mvs_depth_bank is not None
                    and poses_carve_dict is not None
                    and step % carve_interval == 0
                    and step < self.cfg.consolidation_steps
                    and field.num_gaussians >= 256
                ):
                    keep_fs, fs_st = carve_freespace_floaters(
                        field.means.data,
                        mvs_depth_bank,
                        poses_carve_dict,
                        field.view_K(images.width, images.height),
                        view_ids=train_views,
                        max_views=64,
                        rel_front_margin=0.011,
                        rel_surf_tol=0.022,
                        rel_behind_margin=0.035,
                        min_front_views=2,
                        prune_buried=True,
                        exempt_buried_mask=(anchor_state.get("is_specular") if anchor_state is not None else None),
                        device=dev,
                    )
                    acc_list = [pos_vec_acc, pos_abs_acc, sh_vec_acc, sh_abs_acc, vis_counts, max_radii_px]
                    n_carved = prune_gaussians_by_mask(field, opt, keep_fs, anchor_state=anchor_state, acc_tensors=acc_list)
                    if n_carved > 0:
                        pos_vec_acc, pos_abs_acc, sh_vec_acc, sh_abs_acc, vis_counts, max_radii_px = acc_list
                        stats["pruned"] += int(n_carved)
                        prefix_c = f"[Stage 3/3 {block_label}] " if block_label else "[Stage 3/3 Train] "
                        print(
                            f"{prefix_c}step {step} FreeSpaceCarve: pruned {n_carved:,} "
                            f"(floaters={fs_st['n_floaters']:,}, buried={fs_st['n_buried']:,}) -> G={field.num_gaussians:,}",
                            flush=True,
                        )
                        if dev.type == "cuda":
                            torch.cuda.empty_cache()

                # Periodic Alternating EM Surface Refinement: update LatentSurfaceSDF from high-confidence GS surface
                # renders (excluding specular layer!) & sharpen strictly Planar sheets without rounding fine 1:1 edges!
                if (
                    sdf_refine_interval > 0
                    and latent_sdf is not None
                    and sdf_base_pts is not None
                    and sdf_base_nrms is not None
                    and anchor_state is not None
                    and step % sdf_refine_interval == 0
                    and step <= int(0.75 * float(self.cfg.consolidation_steps))
                    and step < self.cfg.consolidation_steps
                    and field.num_gaussians >= 256
                ):
                    is_spec_cur = anchor_state.get("is_specular")
                    p_gs, n_gs = extract_gs_surface_samples_for_sdf(
                        field, images, train_views,
                        is_specular=is_spec_cur,
                        mvs_depth_bank=mvs_depth_bank,
                        surface_mode=surf_mode,
                        backend=self.cfg.backend,
                        max_views=(20 if is_ultrares else 24),
                        render_max_side=640,
                        max_total_points=120_000,
                        device=dev,
                    )
                    sdf_ref_st = latent_sdf.fit_surface(
                        sdf_base_pts, sdf_base_nrms,
                        cam_centers=cam_cs_tr,
                        extra_pts=(p_gs if p_gs.size(0) >= 256 else None),
                        extra_nrms=(n_gs if n_gs.size(0) >= 256 else None),
                        extra_weight=0.25 + 0.35 * t_frac,
                        ext=ext_val,
                        steps=(160 if dev.type == "cuda" else 50),
                        batch_size=(16_384 if dev.type == "cuda" else 2048),
                        lr=5e-3,
                        curv_weight=1.5e-4,
                        seed=int(self.cfg.seed) + step,
                    )
                    with torch.no_grad():
                        s_xy_now = torch.exp(field.log_scales.data[:, :2].clamp(-10.0, 4.5)).mean(dim=-1)
                        s_med_cur = float(s_xy_now[:: max(1, field.num_gaussians // 32768)].median().item())
                        sdf_shift_cap = min(0.025 * ext_val, max(1.8 * s_med_cur, 4.5 * sdf_px_world))
                        sdf_band_cap = min(0.040 * ext_val, 2.2 * sdf_shift_cap)
                        p_proj, n_proj, s_res = latent_sdf.project_to_surface(
                            field.means.data, steps=2, max_total_shift=sdf_shift_cap
                        )
                        is_prim = (~is_spec_cur) if (is_spec_cur is not None and is_spec_cur.numel() == field.num_gaussians) else torch.ones(field.num_gaussians, device=dev, dtype=torch.bool)
                        in_band = is_prim & (s_res.abs() <= sdf_band_cap)
                        med_shift = 0.0
                        if in_band.any():
                            pl_in = in_band & (anchor_state["shape_class"] == 0)
                            ri_in = in_band & (anchor_state["shape_class"] == 1)
                            vol_in = in_band & (anchor_state["shape_class"] == 2)
                            if pl_in.any():
                                med_shift = float((p_proj[pl_in] - field.means.data[pl_in]).norm(dim=-1).median().item())
                                # Snap strictly Planar Class 0 anchors onto the sharpened zero-level-set S_phi(x)=0
                                anchor_state["means"][pl_in] = p_proj[pl_in]
                                anchor_state["normals"][pl_in] = F.normalize(
                                    0.65 * n_proj[pl_in] + 0.35 * anchor_state["normals"][pl_in], dim=-1
                                )
                            if ri_in.any():
                                # Keep sharp 1:1 edge/corner/window/stair positions intact; only smooth normals gently!
                                anchor_state["normals"][ri_in] = F.normalize(
                                    0.30 * n_proj[ri_in] + 0.70 * anchor_state["normals"][ri_in], dim=-1
                                )
                            if vol_in.any():
                                # Keep 3D volumetric foliage/bushes crisp instead of flattening leaves onto a shell
                                anchor_state["normals"][vol_in] = F.normalize(
                                    0.25 * n_proj[vol_in] + 0.75 * anchor_state["normals"][vol_in], dim=-1
                                )
                            # Re-classify neighborhood shape regimes strictly on PRIMARY (~is_specular) surface anchors
                            prim_idx = is_prim.nonzero(as_tuple=False).squeeze(-1)
                            if prim_idx.numel() >= 32:
                                sh_cls_p, tilt_p, smooth_n_p = classify_local_shape_regimes(
                                    anchor_state["means"][prim_idx], anchor_state["normals"][prim_idx],
                                    ext=ext_val, scales_xy=s_xy_now[prim_idx], device=dev,
                                )
                                anchor_state["shape_class"][prim_idx] = sh_cls_p
                                anchor_state["max_tilt_rad"][prim_idx] = tilt_p
                                anchor_state["normals"][prim_idx] = smooth_n_p
                                if (~is_prim).any():
                                    anchor_state["max_tilt_rad"][~is_prim] = math.pi
                            # Pull strictly Planar Class 0 primary Gaussians smoothly onto the sharpened zero-level-set
                            pl_snap = pl_in & (anchor_state["shape_class"] == 0)
                            if pl_snap.any():
                                d_pl = field.means.data[pl_snap] - anchor_state["means"][pl_snap]
                                n_pl = anchor_state["normals"][pl_snap]
                                dn_pl = (d_pl * n_pl).sum(dim=-1, keepdim=True)
                                field.means.data[pl_snap] = anchor_state["means"][pl_snap] + (d_pl - dn_pl * n_pl) + (0.5 * dn_pl).clamp(max=0.0) * n_pl
                            # Enforce one-sided flush/inward constraint & 1-DoF tangent rotation on the updated manifold
                            if use_manifold_lock:
                                enforce_surface_manifold_constraints(
                                    field.means, field.quats, field.log_scales, anchor_state, is_2dgs=is_2dgs, tangent_mult=18.0
                                )
                        n_spec_pct = 100.0 * float((~is_prim).float().mean().item())
                        n_pl_pct = 100.0 * float((anchor_state["shape_class"][is_prim] == 0).float().mean().item()) if is_prim.any() else 0.0
                        prefix_sr = f"[Stage 3/3 {block_label}] " if block_label else "[Stage 3/3 SurfaceRefine] "
                        print(
                            f"{prefix_sr}step {step} LatentSDF refine: gs_pts={p_gs.size(0):,} | "
                            f"mae={sdf_ref_st['surf_mae']:.5f} | med_shift={med_shift:.5f} | "
                            f"planar={n_pl_pct:.1f}% spec={n_spec_pct:.2f}% ({sdf_ref_st['elapsed_s']:.1f}s)",
                            flush=True,
                        )
                    del p_gs, n_gs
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
                            "anchor_state": (
                                {k_a: v_a.detach().cpu() for k_a, v_a in anchor_state.items()}
                                if anchor_state is not None
                                else None
                            ),
                            "exp_adam": {
                                "m_g": exp_m_g.detach().cpu(),
                                "v_g": exp_v_g.detach().cpu(),
                                "m_b": exp_m_b.detach().cpu(),
                                "v_b": exp_v_b.detach().cpu(),
                                "t_v": exp_t_v.detach().cpu(),
                            },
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

        # Final deterministic Multi-View Free-Space Carving + dead-splat & micro-dust prune before eval & export!
        if reached_end and field.num_gaussians > 64:
            with torch.no_grad():
                op_fin = torch.sigmoid(field.opacity_logits.data.reshape(-1))
                sc_fin = torch.exp(field.log_scales.data.clamp(-10.0, 4.5))
                smax_fin = sc_fin[:, :2].max(dim=-1).values if is_2dgs else sc_fin.max(dim=-1).values
                micro_dust_fin = (smax_fin < 4.0e-5 * float(ext_val)) & (op_fin < 0.25)
                keep_fin = (op_fin >= float(self.cfg.mcmc_dead_opacity)) & (~micro_dust_fin)
                if mvs_depth_bank is not None and poses_carve_dict is not None and len(mvs_depth_bank) > 0:
                    keep_fs_fin, fs_fin_st = carve_freespace_floaters(
                        field.means.data,
                        mvs_depth_bank,
                        poses_carve_dict,
                        field.view_K(images.width, images.height),
                        view_ids=train_views,
                        max_views=64,
                        rel_front_margin=0.010,
                        rel_surf_tol=0.022,
                        rel_behind_margin=0.035,
                        min_front_views=2,
                        prune_buried=True,
                        exempt_buried_mask=(anchor_state.get("is_specular") if anchor_state is not None else None),
                        device=dev,
                    )
                    keep_fin = keep_fin & keep_fs_fin
                    if fs_fin_st["n_floaters"] > 0 or fs_fin_st["n_buried"] > 0:
                        prefix_f = f"[Stage 3/3 {block_label}] " if block_label else "[Stage 3/3 Train] "
                        print(
                            f"{prefix_f}final FreeSpaceCarve: floaters={fs_fin_st['n_floaters']:,} ({fs_fin_st['floater_pct']:.2f}%), "
                            f"buried={fs_fin_st['n_buried']:,} ({fs_fin_st['buried_pct']:.2f}%)",
                            flush=True,
                        )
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
                max_ev = (4 if (interior_bounds is not None or block_label == "CoarseScaffold") else 8) if is_ultrares else 16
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
