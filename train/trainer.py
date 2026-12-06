"""SceneTrainer: sync-free GPU 3DGS trainer with geometry-locked cameras (zero pose_drift) & unified JSTP-MCMC."""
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
from ..core.geometry import se3_exp
from ..core.hardware import GpuUtilMonitor, compute_auto_profile, configure_torch_backends, make_adam
from ..core.jstp_priors import SceneScaleCalibration, measured_view_transition_weights
from .growth import apply_unified_growth_step, inject_mcmc_position_noise
from .losses import (
    compute_batch_loss,
    compute_view_loss,
    concat_context_gaussians,
    track_reprojection_anchor_loss,
)
from .renderer import (
    _gsplat_available,
    photometric_loss_batch,
    psnr_from_rgb,
    render_gaussians,
    render_gaussians_batch,
)


@dataclass
class ConsolidationReport:
    steps_run: int
    rigid_lock_events: int
    adc_events: int
    geom_splits: int
    geom_clones: int
    pruned: int
    app_conflict_boosts: int
    reciprocal_trials: int
    reciprocal_mutual_pulls: int
    reciprocal_mutual_pushes: int
    agem_projections: int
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
    """Clean, zero-VRAM-tax Stage 3 trainer for ExplicitGaussianField and AnchorLatentGaussianField."""

    def __init__(self, cfg: JSTP3DGSConfig):
        self.cfg = cfg

    def _resolve_freeze_cameras(
        self, freeze_cameras: bool | None, stage2_reproj_px: float | None
    ) -> bool:
        if freeze_cameras is not None:
            return bool(freeze_cameras)
        cfg_freeze = getattr(self.cfg, "freeze_cameras", None)
        if cfg_freeze is not None:
            return bool(cfg_freeze)
        if bool(getattr(self.cfg, "refine_poses", False)):
            return False
        if stage2_reproj_px is not None and float(stage2_reproj_px) >= 1.5:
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
        is_anchor = getattr(field, "field_type", "explicit") == "anchor_latent"
        eff_freeze = self._resolve_freeze_cameras(freeze_cameras, stage2_reproj_px)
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

        # §6.7 Measured factual view-transition weights
        with torch.no_grad():
            poses_tr = torch.stack([field.view_pose_w2c(i) for i in train_views], dim=0)
            cam_cs_tr = -torch.einsum("nji,nj->ni", poses_tr[:, :3, :3].float(), poses_tr[:, :3, 3].float())
            cam_rad_tr = float((cam_cs_tr - cam_cs_tr.mean(dim=0, keepdim=True)).norm(dim=-1).median().item()) if cam_cs_tr.size(0) >= 2 else 1.0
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
        if dev.type == "cuda" and self.cfg.consolidate_batch_views == 0:
            if is_2dgs:
                # 2DGS packed=False peaks at B=2 on <=26GB GPUs (36-52 views/s at <2GB VRAM on RTX 3090)
                b_cap = min(b_cap, 2 if profile.vram_gb < 36.0 else 4)
            elif profile.vram_gb < 28.0:
                b_cap = min(b_cap, 4)
        b_views = max(1, min(b_cap, len(train_views)))
        lr_g_scale = min(2.0, math.sqrt(float(b_views))) if b_views >= 2 else 1.0

        spatial_scale = max(1.0, float(cal.extent_unit.item()), 2.0 * cam_rad_tr)
        lr_means_init = 0.00016 * spatial_scale * lr_g_scale
        lr_means_final = 0.0000016 * spatial_scale * lr_g_scale
        cam_lr_max, cam_lr_min = 0.00025, 0.00002
        foc_lr_max, foc_lr_min = 0.00035, 0.00003

        def _make_opt(use_fused_override: bool | None = None) -> torch.optim.Optimizer:
            use_f = profile.use_fused_adam if use_fused_override is None else use_fused_override
            if is_anchor:
                g_groups = [
                    {"name": "means", "params": [field.anchor_means], "lr": lr_means_init},
                    {"name": "scales", "params": [field.anchor_log_scales], "lr": 0.005 * lr_g_scale},
                    {"name": "opacity", "params": [field.anchor_opacity_logits], "lr": 0.05 * min(1.5, lr_g_scale)},
                    {"name": "sh_dc", "params": [field.anchor_sh_dc], "lr": 0.0025 * lr_g_scale},
                    {"name": "latent_addr", "params": [field.anchor_z, field.child_offsets], "lr": 0.0025 * lr_g_scale},
                    {
                        "name": "write_head",
                        "params": [field.omega_P, field.omega_Q, field.bundle_tau, *list(field.head_fc1.parameters()), *list(field.head_fc2.parameters())],
                        "lr": 0.002 * lr_g_scale,
                    },
                ]
            else:
                g_groups = [
                    {"name": "means", "params": [field.means], "lr": lr_means_init},
                    {"name": "scales", "params": [field.log_scales], "lr": 0.005 * lr_g_scale},
                    {"name": "quats", "params": [field.quats], "lr": 0.001 * lr_g_scale},
                    {"name": "opacity", "params": [field.opacity_logits], "lr": 0.05 * min(1.5, lr_g_scale)},
                    {"name": "sh_dc", "params": [field.sh_dc], "lr": 0.0025 * lr_g_scale},
                    {"name": "sh_rest", "params": [field.sh_rest], "lr": 0.000125 * lr_g_scale},
                ]
            if not eff_freeze:
                g_groups.extend([
                    {"name": "cam_pose", "params": [field.cam_rotvec, field.cam_trans], "lr": cam_lr_max},
                    {"name": "focal", "params": [field.log_focal], "lr": foc_lr_max},
                ])
            if field.use_exposure:
                g_groups.append({"name": "exposure", "params": [field.exp_gain, field.exp_bias], "lr": 0.002})
            return make_adam(g_groups, use_fused=use_f)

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
                    opt = _make_opt()
                    try:
                        opt.load_state_dict(ck["opt_state"])
                    except Exception:
                        opt = _make_opt(use_fused_override=False)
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
            except Exception:
                loaded_ckpt = False

        if not loaded_ckpt:
            opt = _make_opt()
            n_acc = field.num_anchors if is_anchor else field.num_gaussians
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

        # Disable autograd on camera params while frozen so gsplat skips camera backward kernels completely!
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

                use_full_res = not (
                    self.cfg.coarse_warmup_frac > 0.0
                    and images.width >= 512
                    and self.cfg.consolidation_steps >= 100
                    and t_frac < self.cfg.coarse_warmup_frac
                )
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

                    # Accumulate 2D positional & SH DC gradients sync-free on GPU (supports 2DGS gradient_2dgs, packed 3DGS absgrad, and dense means2d)
                    n_act_g = (int(active_idx.numel()) * field.k_children) if (is_anchor and active_idx is not None) else (int(active_idx.numel()) if active_idx is not None else field.num_gaussians)
                    vis_bv = out_b.visible_mask[:, :n_act_g]
                    vis_cnt_m = vis_bv.float().sum(dim=0)
                    rad_scale = 1.0 if use_full_res else 2.0
                    rad_bv = out_b.radii[:, :n_act_g].detach().max(dim=0).values * rad_scale
                    if not is_anchor:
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
                                if is_anchor:
                                    a_ids = g_ids_a // field.k_children
                                    inv_k = 1.0 / float(field.k_children)
                                    tgt_a = active_idx[a_ids] if active_idx is not None else a_ids
                                    pos_vec_acc.index_add_(0, tgt_a, vec_p * inv_k)
                                    pos_abs_acc.index_add_(0, tgt_a, abs_p * inv_k)
                                    vis_counts.index_add_(0, tgt_a, torch.full_like(abs_p, inv_k))
                                else:
                                    tgt_g = active_idx[g_ids_a] if active_idx is not None else g_ids_a
                                    pos_vec_acc.index_add_(0, tgt_g, vec_p)
                                    pos_abs_acc.index_add_(0, tgt_g, abs_p)
                                    vis_counts.index_add_(0, tgt_g, torch.ones_like(abs_p))
                        else:
                            m2g_raw = g2d_t.grad.detach()[:, :n_act_g, :]
                            m2g_m = torch.where(vis_bv.unsqueeze(-1) & torch.isfinite(m2g_raw), m2g_raw * (diag_half * float(b_views)), torch.zeros_like(m2g_raw))
                            vec_s, abs_s = m2g_m.sum(dim=0), m2g_m.norm(dim=-1).sum(dim=0)
                            if is_anchor:
                                a_n = int(active_idx.numel()) if active_idx is not None else field.num_anchors
                                vec_a = vec_s.view(a_n, field.k_children, 2).mean(dim=1)
                                abs_a = abs_s.view(a_n, field.k_children).mean(dim=1)
                                vc_a = vis_cnt_m.view(a_n, field.k_children).mean(dim=1)
                                if active_idx is not None:
                                    pos_vec_acc.index_add_(0, active_idx, vec_a)
                                    pos_abs_acc.index_add_(0, active_idx, abs_a)
                                    vis_counts.index_add_(0, active_idx, vc_a)
                                else:
                                    pos_vec_acc.add_(vec_a)
                                    pos_abs_acc.add_(abs_a)
                                    vis_counts.add_(vc_a)
                            elif active_idx is not None:
                                pos_vec_acc.index_add_(0, active_idx, vec_s)
                                pos_abs_acc.index_add_(0, active_idx, abs_s)
                                vis_counts.index_add_(0, active_idx, vis_cnt_m)
                            else:
                                pos_vec_acc.add_(vec_s)
                                pos_abs_acc.add_(abs_s)
                                vis_counts.add_(vis_cnt_m)

                    sh_param = field.anchor_sh_dc if is_anchor else field.sh_dc
                    if sh_param.grad is not None:
                        shg = sh_param.grad.detach().reshape(-1, 3)
                        if is_anchor and active_idx is not None:
                            sh_sub = shg[active_idx] * float(b_views)
                            sh_vec_acc.index_add_(0, active_idx, sh_sub)
                            sh_abs_acc.index_add_(0, active_idx, sh_sub.norm(dim=-1))
                        elif active_idx is not None:
                            sh_sub = shg[active_idx] * (float(b_views) * (vis_cnt_m > 0).float().unsqueeze(-1))
                            sh_vec_acc.index_add_(0, active_idx, sh_sub)
                            sh_abs_acc.index_add_(0, active_idx, sh_sub.norm(dim=-1))
                        else:
                            mask_vis = (vis_cnt_m > 0).float().unsqueeze(-1) if not is_anchor else 1.0
                            sh_sub = shg * (float(b_views) * mask_vis)
                            sh_vec_acc.add_(sh_sub)
                            sh_abs_acc.add_(sh_sub.norm(dim=-1))
                else:
                    vid = train_views[int(torch.multinomial(w_probs, 1, generator=rng).item())]
                    bg_rand = torch.full((3,), 0.12 + 0.76 * float(torch.rand(1, generator=rng).item()), device=dev, dtype=torch.float32)
                    loss, out, pred_eval_t, tgt_eval_t, _, active_idx = compute_view_loss(
                        self.cfg, field, images, vid, cal, full_res=use_full_res, track_2d_grad=True,
                        include_floater_neg=True, bg_color=bg_rand, sh_degree_override=cur_sh_deg, ext_val=ext_val,
                        opacity_reg_scale=op_reg_scale, context_gaussians=context_gaussians, need_depth=False,
                        dist_weight=dist_w, normal_weight=norm_w,
                    )
                    runtime_backend = out.backend_used
                    if cam_active_step:
                        pose_reg = eff_pose_reg * ((field.cam_rotvec[vid] - init_rotvec[vid]).square().mean() + (field.cam_trans[vid] - init_trans[vid]).square().mean())
                        anc_loss = track_w * track_reprojection_anchor_loss(field, [vid], track_anchors, field.view_K(images.width, images.height))
                        total_loss = loss + pose_reg + anc_loss
                    else:
                        total_loss = loss
                    total_loss.backward()

                    n_act_g = (int(active_idx.numel()) * field.k_children) if (is_anchor and active_idx is not None) else (int(active_idx.numel()) if active_idx is not None else field.num_gaussians)
                    vis_l = out.visible_mask[:n_act_g]
                    vis_lf = vis_l.float()
                    rad_scale = 1.0 if use_full_res else 2.0
                    rad_s = out.radii[:n_act_g].detach() * rad_scale
                    if not is_anchor:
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
                                vec_p = torch.where(fin_p.unsqueeze(-1), raw_p * diag_half, torch.zeros_like(raw_p))
                                abs_raw = getattr(g2d_s, "absgrad", None)
                                if abs_raw is not None and abs_raw.shape == g2d_s.shape:
                                    ar_p = abs_raw.detach()[keep_p]
                                    abs_p = torch.where(fin_p & torch.isfinite(ar_p).all(dim=-1), ar_p.norm(dim=-1) * diag_half, vec_p.norm(dim=-1))
                                else:
                                    abs_p = vec_p.norm(dim=-1)
                                if is_anchor:
                                    a_ids = g_ids_a // field.k_children
                                    inv_k = 1.0 / float(field.k_children)
                                    tgt_a = active_idx[a_ids] if active_idx is not None else a_ids
                                    pos_vec_acc.index_add_(0, tgt_a, vec_p * inv_k)
                                    pos_abs_acc.index_add_(0, tgt_a, abs_p * inv_k)
                                    vis_counts.index_add_(0, tgt_a, torch.full_like(abs_p, inv_k))
                                else:
                                    tgt_g = active_idx[g_ids_a] if active_idx is not None else g_ids_a
                                    pos_vec_acc.index_add_(0, tgt_g, vec_p)
                                    pos_abs_acc.index_add_(0, tgt_g, abs_p)
                                    vis_counts.index_add_(0, tgt_g, torch.ones_like(abs_p))
                        else:
                            m2g = g2d_s.grad.detach()
                            if m2g.ndim == 3 and m2g.size(0) == 1:
                                m2g = m2g[0]
                            m2g = m2g[:n_act_g]
                            m2g_n = torch.where(vis_l.unsqueeze(-1) & torch.isfinite(m2g), m2g * diag_half, torch.zeros_like(m2g))
                            if is_anchor:
                                a_n = int(active_idx.numel()) if active_idx is not None else field.num_anchors
                                va = m2g_n.view(a_n, field.k_children, 2).mean(dim=1)
                                aa = m2g_n.norm(dim=-1).view(a_n, field.k_children).mean(dim=1)
                                vca = vis_lf.view(a_n, field.k_children).mean(dim=1)
                                if active_idx is not None:
                                    pos_vec_acc.index_add_(0, active_idx, va)
                                    pos_abs_acc.index_add_(0, active_idx, aa)
                                    vis_counts.index_add_(0, active_idx, vca)
                                else:
                                    pos_vec_acc.add_(va)
                                    pos_abs_acc.add_(aa)
                                    vis_counts.add_(vca)
                            elif active_idx is not None:
                                pos_vec_acc.index_add_(0, active_idx, m2g_n)
                                pos_abs_acc.index_add_(0, active_idx, m2g_n.norm(dim=-1))
                                vis_counts.index_add_(0, active_idx, vis_lf)
                            else:
                                pos_vec_acc.add_(m2g_n)
                                pos_abs_acc.add_(m2g_n.norm(dim=-1))
                                vis_counts.add_(vis_lf)

                    sh_param = field.anchor_sh_dc if is_anchor else field.sh_dc
                    if sh_param.grad is not None:
                        shg = sh_param.grad.detach().reshape(-1, 3)
                        if is_anchor and active_idx is not None:
                            sh_vec_acc.index_add_(0, active_idx, shg[active_idx])
                            sh_abs_acc.index_add_(0, active_idx, shg[active_idx].norm(dim=-1))
                        elif active_idx is not None:
                            sh_s = shg[active_idx] * vis_lf.unsqueeze(-1)
                            sh_vec_acc.index_add_(0, active_idx, sh_s)
                            sh_abs_acc.index_add_(0, active_idx, sh_s.norm(dim=-1))
                        else:
                            sh_s = shg * (vis_lf.unsqueeze(-1) if not is_anchor else 1.0)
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

                torch.nn.utils.clip_grad_norm_(field.parameters(), 10.0)
                opt.step()
                if dev.type == "cuda" and step % 10 == 0 and torch.cuda.memory_reserved(dev) > vram_gc_thresh:
                    torch.cuda.empty_cache()
                with torch.no_grad():
                    if not is_anchor:
                        if is_2dgs:
                            field.log_scales.data[:, :2].clamp_(-10.0, max_log_scale)
                            field.log_scales.data[:, 2] = torch.minimum(field.log_scales.data[:, 0], field.log_scales.data[:, 1]) - 4.0
                        else:
                            field.log_scales.data.clamp_(-10.0, max_log_scale)
                    else:
                        field.anchor_log_scales.data.clamp_(-10.0, max_log_scale)
                    if cam_active_step:
                        field.log_focal.data.clamp_(lf_min, lf_max)

                if step <= self.cfg.adc_until_step and self.cfg.mcmc_noise_scale > 0.0:
                    inject_mcmc_position_noise(field, lr_means_cur, self.cfg.mcmc_noise_scale, is_2dgs=is_2dgs)

                if step <= self.cfg.adc_until_step and step % max(1, self.cfg.adc_interval) == 0 and int((vis_counts > 0).sum().item()) >= 16:
                    stats["adc_events"] += 1
                    with torch.no_grad():
                        m_ref = field.anchor_means.data if is_anchor else field.means.data
                        cam_stride = max(1, len(admitted_views) // 64)
                        cam_cs = [-(field.view_pose_w2c(cv).detach()[:3, :3].t() @ field.view_pose_w2c(cv).detach()[:3, 3]) for cv in admitted_views[::cam_stride]]
                        if cam_cs:
                            cam_cs_t = torch.stack(cam_cs, dim=0).to(m_ref)
                            ref_center = cam_cs_t.mean(dim=0)
                            cam_rad = float((cam_cs_t - ref_center.unsqueeze(0)).norm(dim=-1).median().item())
                        else:
                            ref_center, cam_rad = m_ref.median(dim=0).values, ext_val
                        radial_mult = ((m_ref - ref_center.unsqueeze(0)).norm(dim=-1) / max(ext_val, cam_rad)).clamp_min(1.0)
                        max_scale_allowed = (0.08 * ext_val * radial_mult).clamp(max=max(0.15, 2.0 * max_scale_frac * ext_val))

                        eff_pos_thresh = (
                            float(getattr(self.cfg, "pos_grad_thresh_2dgs", 0.00006))
                            if is_2dgs
                            else float(self.cfg.pos_grad_thresh)
                        )
                        eff_split_rad = float(getattr(self.cfg, "split_rad_px", 5.0)) if is_2dgs else max(6.0, float(getattr(self.cfg, "split_rad_px", 5.0)))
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
                            max_radii_px=None if is_anchor else max_radii_px,
                            split_rad_px=eff_split_rad,
                        )
                        stats["mcmc_relocated"] += int(g_res["relocated"])
                        stats["geom_splits"] += int(g_res["split"])
                        stats["geom_clones"] += int(g_res["cloned"])
                        stats["pruned"] += int(g_res["pruned"])
                        stats["app_conflict_boosts"] += int(g_res.get("app_conflict_boosts", 0))

                    n_acc = field.num_anchors if is_anchor else field.num_gaussians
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

        if reached_end and ckpt_path is not None and ckpt_path.is_file():
            try:
                ckpt_path.unlink()
            except OSError:
                pass

        del opt, pos_vec_acc, pos_abs_acc, sh_vec_acc, sh_abs_acc, vis_counts, max_radii_px
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        # Clean dead-splat prune (< mcmc_dead_opacity) on explicit field before eval & export
        if (not is_anchor) and reached_end and field.num_gaussians > 64:
            with torch.no_grad():
                op_fin = torch.sigmoid(field.opacity_logits.data.reshape(-1))
                keep_fin = op_fin >= float(self.cfg.mcmc_dead_opacity)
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
                for ev_vid in _sample_eval_vids(vids, 16):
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
            means_f, quats_f, ls_f, op_f, sh_f, K_f = means_e.detach(), quats_e.detach(), ls_e.detach(), op_e.detach(), sh_e.detach(), K_full.detach()
            eval_held = _sample_eval_vids(heldout_views, 16)
            chunk_h = max(1, min(2 if is_2dgs else 4, b_views))
            all_psnrs_al: list[float] = []
            for h0 in range(0, len(eval_held), chunk_h):
                sub_held = eval_held[h0 : h0 + chunk_h]
                c_eval = len(sub_held)
                h_imgs = images.sample_rgb_batch(sub_held, "half", dev)
                f_imgs = images.sample_rgb_batch(sub_held, "full", dev)
                hh, hw = h_imgs.shape[1], h_imgs.shape[2]
                Kh = torch.diag(torch.tensor([float(hw) / float(images.width), float(hh) / float(images.height), 1.0], device=dev)) @ K_f
                bg_half, bg_full = h_imgs.mean(dim=(1, 2)), f_imgs.mean(dim=(1, 2))
                T_init_b = torch.stack([field.view_pose_w2c(hv).detach() for hv in sub_held], dim=0)

                with torch.no_grad():
                    out_raw_b = render_gaussians_batch(
                        means_f, quats_f, ls_f, op_f, sh_f, T_init_b, K_f, images.width, images.height,
                        sh_degree=field.sh_degree, bg_color=bg_full, tile_size=self.cfg.tile_size,
                        depth_chunk=self.cfg.depth_chunk, need_depth=False, backend=self.cfg.backend,
                        surface_mode=surf_mode, packed=bool(getattr(self.cfg, "packed_gsplat", True)),
                        antialiased=bool(getattr(self.cfg, "antialiased", True)),
                    )
                    best_psnr = [psnr_from_rgb(field.apply_views_exposure(out_raw_b.rgb, sub_held)[ci], f_imgs[ci]) for ci in range(c_eval)]

                d_xi = torch.zeros((c_eval, 6), device=dev, dtype=torch.float32, requires_grad=True)
                for n_st, lr0, lr1, use_h in ((30, 0.003, 0.0006, True), (30, 0.001, 0.0001, False)):
                    opt_h = torch.optim.Adam([d_xi], lr=lr0)
                    for st_h in range(n_st):
                        opt_h.param_groups[0]["lr"] = lr0 + (lr1 - lr0) * (float(st_h) / float(max(1, n_st - 1)))
                        opt_h.zero_grad(set_to_none=True)
                        T_h = torch.bmm(se3_exp(d_xi), T_init_b)
                        out_h = render_gaussians_batch(
                            means_f, quats_f, ls_f, op_f, sh_f, T_h, Kh if use_h else K_f, hw if use_h else images.width, hh if use_h else images.height,
                            sh_degree=field.sh_degree, bg_color=bg_half if use_h else bg_full, tile_size=self.cfg.tile_size,
                            depth_chunk=self.cfg.depth_chunk, scale_blur_factor=(1.2 if use_h else 1.0), need_depth=False, backend=self.cfg.backend,
                            surface_mode=surf_mode, packed=bool(getattr(self.cfg, "packed_gsplat", True)),
                            antialiased=bool(getattr(self.cfg, "antialiased", True)),
                        )
                        (photometric_loss_batch(field.apply_views_exposure(out_h.rgb, sub_held), h_imgs if use_h else f_imgs, reduction="mean") * float(c_eval)).backward()
                        torch.nn.utils.clip_grad_norm_([d_xi], 1.0)
                        opt_h.step()
                    with torch.no_grad():
                        out_e = render_gaussians_batch(
                            means_f, quats_f, ls_f, op_f, sh_f, torch.bmm(se3_exp(d_xi), T_init_b).detach(), K_f, images.width, images.height,
                            sh_degree=field.sh_degree, bg_color=bg_full, tile_size=self.cfg.tile_size,
                            depth_chunk=self.cfg.depth_chunk, need_depth=False, backend=self.cfg.backend,
                            surface_mode=surf_mode, packed=bool(getattr(self.cfg, "packed_gsplat", True)),
                            antialiased=bool(getattr(self.cfg, "antialiased", True)),
                        )
                        pred_e = field.apply_views_exposure(out_e.rgb, sub_held)
                        for ci in range(c_eval):
                            best_psnr[ci] = max(best_psnr[ci], psnr_from_rgb(pred_e[ci], f_imgs[ci]))
                    del opt_h
                all_psnrs_al.extend(best_psnr)
                del d_xi, h_imgs, f_imgs
            heldout_aligned_psnr = round(sum(all_psnrs_al) / len(all_psnrs_al), 2)

        peak_mb = float(torch.cuda.max_memory_allocated(dev)) / (1024.0 * 1024.0) if dev.type == "cuda" else 0.0
        return ConsolidationReport(
            steps_run=self.cfg.consolidation_steps,
            rigid_lock_events=0,
            adc_events=stats["adc_events"],
            geom_splits=stats["geom_splits"],
            geom_clones=stats["geom_clones"],
            pruned=stats["pruned"],
            app_conflict_boosts=stats["app_conflict_boosts"],
            reciprocal_trials=0,
            reciprocal_mutual_pulls=0,
            reciprocal_mutual_pushes=0,
            agem_projections=0,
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
