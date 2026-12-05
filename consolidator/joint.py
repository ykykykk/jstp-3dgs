"""JointConsolidator: sync-free batched joint pose/latent-Gaussian optimization, MCMC relocation, and A-GEM."""
from dataclasses import dataclass, field
import copy
import json
import math
import os
from pathlib import Path
from time import perf_counter

import torch
from torch import Tensor
from torch.nn import functional as F

from ..config import JSTP3DGSConfig
from ..geometry import rigid_pose_flow_correlation
from ..hardware import GpuUtilMonitor, compute_auto_profile, configure_torch_backends, make_adam
from ..latent_field import JSTPLatentGaussianField
from ..renderer import (
    _gsplat_available,
    photometric_loss_batch,
    psnr_from_rgb,
    render_gaussians,
    render_gaussians_batch,
)
from ..v9_primitives import (
    SceneScaleCalibration,
    measured_view_transition_weights,
    project_non_interfering,
)
from .adc_mcmc import apply_mcmc_step, inject_mcmc_position_noise, preserve_adam_after_adc
from .losses import (
    _concat_context_gaussians,
    _select_stratified_witnesses,
    compute_batch_loss,
    compute_view_loss,
    reciprocal_trial_write,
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


def _atomic_torch_save(payload, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _opt_state_dict_cpu(opt: torch.optim.Optimizer) -> dict:
    """Build a PyTorch-compatible optimizer state_dict directly on CPU without cloning moment tensors on GPU."""
    param_to_id: dict[int, int] = {}
    next_id = 0
    packed_groups: list[dict] = []
    for group in opt.param_groups:
        p_ids: list[int] = []
        for p in group["params"]:
            pid = id(p)
            if pid not in param_to_id:
                param_to_id[pid] = next_id
                next_id += 1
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
        st_cpu: dict = {}
        for sk, sv in st.items():
            if torch.is_tensor(sv):
                st_cpu[sk] = sv.detach().to("cpu", copy=True)
            else:
                st_cpu[sk] = copy.deepcopy(sv)
        state_cpu[pid] = st_cpu

    return {"state": state_cpu, "param_groups": packed_groups}


class JointConsolidator:
    """Jointly consolidates camera poses, view exposures/masks, and latent-coverage Gaussians."""

    def __init__(self, cfg: JSTP3DGSConfig):
        self.cfg = cfg

    def _compute_view_loss(
        self,
        field: JSTPLatentGaussianField,
        images,
        view_idx: int,
        cal: SceneScaleCalibration,
        *,
        full_res: bool = True,
        track_2d_grad: bool = False,
        include_floater_neg: bool = True,
        bg_color: Tensor | None = None,
        sh_degree_override: int | None = None,
        ext_val: float | None = None,
        opacity_reg_scale: float = 1.0,
        context_gaussians: dict[str, Tensor] | None = None,
        need_depth: bool = True,
    ) -> tuple[Tensor, object, Tensor, Tensor, Tensor, Tensor, Tensor | None]:
        return compute_view_loss(
            self.cfg,
            field,
            images,
            view_idx,
            cal,
            full_res=full_res,
            track_2d_grad=track_2d_grad,
            include_floater_neg=include_floater_neg,
            bg_color=bg_color,
            sh_degree_override=sh_degree_override,
            ext_val=ext_val,
            opacity_reg_scale=opacity_reg_scale,
            context_gaussians=context_gaussians,
            need_depth=need_depth,
        )

    def _compute_batch_loss(
        self,
        field: JSTPLatentGaussianField,
        images,
        view_indices: list[int],
        cal: SceneScaleCalibration,
        *,
        full_res: bool = True,
        track_2d_grad: bool = False,
        include_floater_neg: bool = True,
        bg_color: Tensor | None = None,
        sh_degree_override: int | None = None,
        ext_val: float | None = None,
        opacity_reg_scale: float = 1.0,
        context_gaussians: dict[str, Tensor] | None = None,
        need_depth: bool = True,
    ) -> tuple[Tensor, object, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor | None]:
        return compute_batch_loss(
            self.cfg,
            field,
            images,
            view_indices,
            cal,
            full_res=full_res,
            track_2d_grad=track_2d_grad,
            include_floater_neg=include_floater_neg,
            bg_color=bg_color,
            sh_degree_override=sh_degree_override,
            ext_val=ext_val,
            opacity_reg_scale=opacity_reg_scale,
            context_gaussians=context_gaussians,
            need_depth=need_depth,
        )

    @torch.no_grad()
    def _reciprocal_trial_write(
        self,
        field: JSTPLatentGaussianField,
        images,
        train_views: list[int],
        cal: SceneScaleCalibration,
        rng: torch.Generator,
        *,
        context_gaussians: dict[str, Tensor] | None = None,
    ) -> tuple[int, int, int]:
        return reciprocal_trial_write(
            self.cfg,
            field,
            images,
            train_views,
            cal,
            rng,
            context_gaussians=context_gaussians,
        )

    def consolidate(
        self,
        field: JSTPLatentGaussianField,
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
        freeze_cameras: bool = False,
        context_gaussians: dict[str, Tensor] | None = None,
        interior_bounds: tuple[Tensor, Tensor] | None = None,
        halo_bounds: tuple[Tensor, Tensor] | None = None,
    ) -> ConsolidationReport:
        """Run joint consolidation on admitted views (holding out holdout_every or override if configured)."""
        dev = images.device
        if not self.cfg.use_exposure:
            field.use_exposure = False
        rng = torch.Generator(device="cpu").manual_seed(self.cfg.seed)
        eff_pose_reg = float(self.cfg.pose_reg_weight if pose_reg_weight is None else max(float(pose_reg_weight), float(self.cfg.pose_reg_weight)))

        if heldout_views_override is not None:
            held_set = set(heldout_views_override)
            train_views = [v for v in admitted_views if v not in held_set]
            heldout_views = [v for v in admitted_views if v in held_set]
            if not train_views:
                train_views = list(admitted_views)
                heldout_views = []
        elif self.cfg.holdout_every > 0 and len(admitted_views) >= 4:
            h_off = int(self.cfg.holdout_offset) % self.cfg.holdout_every
            train_views = [v for idx, v in enumerate(admitted_views) if idx % self.cfg.holdout_every != h_off]
            heldout_views = [v for idx, v in enumerate(admitted_views) if v not in train_views]
            if not train_views:
                train_views = admitted_views
                heldout_views = []
        else:
            train_views = list(admitted_views)
            heldout_views = []

        # §6.7 Measured factual view-transition weights computed in streamed 64-view mini-batches
        with torch.no_grad():
            poses_tr = torch.stack([field.view_pose_w2c(i) for i in train_views], dim=0)
            cam_cs_tr = -torch.einsum("nji,nj->ni", poses_tr[:, :3, :3].float(), poses_tr[:, :3, 3].float())
            cam_rad_tr = (
                float((cam_cs_tr - cam_cs_tr.mean(dim=0, keepdim=True)).norm(dim=-1).median().item())
                if cam_cs_tr.size(0) >= 2
                else 1.0
            )
            thumb_parts: list[Tensor] = []
            for b0 in range(0, len(train_views), 64):
                b_vids = train_views[b0 : b0 + 64]
                q_batch = images.sample_rgb_batch(b_vids, "quarter", dev)
                if q_batch.size(1) != 32 or q_batch.size(2) != 48:
                    q_batch = F.interpolate(
                        q_batch.permute(0, 3, 1, 2), size=(32, 48), mode="area"
                    ).permute(0, 2, 3, 1)
                thumb_parts.append(q_batch.cpu() if len(train_views) > 256 else q_batch)
            imgs_tr_q = torch.cat(thumb_parts, dim=0).to(dev)
            valid_tr = torch.ones(len(train_views), dtype=torch.bool, device=dev)
            w_tr = measured_view_transition_weights(
                poses_tr,
                imgs_tr_q,
                valid_tr,
                max_weight=self.cfg.transition_max_weight,
                floor=1.0,
            )

        profile = compute_auto_profile(
            dev,
            cfg=self.cfg,
            num_views=len(images),
            width=images.width,
            height=images.height,
            has_gsplat=_gsplat_available(dev),
        )
        configure_torch_backends(profile)
        b_views = max(1, min(profile.consolidate_cam_batch, len(train_views)))
        lr_g_scale = min(2.0, math.sqrt(float(b_views))) if b_views >= 2 else 1.0

        cam_lr_max = 0.00025 if self.cfg.mcmc_relocate else 0.0008
        cam_lr_min = 0.00003 if self.cfg.mcmc_relocate else 0.0001
        foc_lr_max = 0.00040 if self.cfg.mcmc_relocate else 0.0012
        foc_lr_min = 0.00004 if self.cfg.mcmc_relocate else 0.0001
        spatial_scale = max(1.0, float(cal.extent_unit.item()), 2.0 * cam_rad_tr)
        lr_means_init = 0.00016 * spatial_scale * lr_g_scale
        lr_means_final = 0.0000016 * spatial_scale * lr_g_scale

        def _make_opt(use_fused_override: bool | None = None) -> torch.optim.Optimizer:
            latent_params = [
                field.z_raw,
                *( [field.delta_attr] if field.use_sparse_delta else [] ),
                field.omega_P,
                field.omega_Q,
                field.bundle_tau,
                *list(field.moe.parameters()),
            ]
            use_f = profile.use_fused_adam if use_fused_override is None else use_fused_override
            if self.cfg.mcmc_relocate:
                g_groups = [
                    {"name": "means", "params": [field.means], "lr": lr_means_init},
                    {"name": "scales", "params": [field.base_log_scales], "lr": 0.005 * lr_g_scale},
                    {"name": "quats", "params": [field.quats], "lr": 0.001 * lr_g_scale},
                    {"name": "opacity", "params": [field.base_opacity_logits], "lr": 0.05 * min(1.5, lr_g_scale)},
                    {"name": "sh_dc", "params": [field.base_sh_dc], "lr": 0.0025 * lr_g_scale},
                    {"name": "sh_rest", "params": [field.base_sh_rest], "lr": 0.000125 * lr_g_scale},
                    {"name": "latent_addr", "params": latent_params, "lr": 0.0015 * lr_g_scale},
                    {"name": "write_uv", "params": [field.write_U, field.write_V], "lr": 0.0025 * lr_g_scale},
                ]
            else:
                g_groups = [
                    {"name": "means", "params": [field.means], "lr": 0.0032 * lr_g_scale},
                    {"name": "geom_base", "params": [field.quats, field.base_log_scales], "lr": 0.009 * lr_g_scale},
                    {"name": "opacity", "params": [field.base_opacity_logits], "lr": 0.025 * lr_g_scale},
                    {"name": "sh_base", "params": [field.base_sh_dc, field.base_sh_rest], "lr": 0.007 * lr_g_scale},
                    {"name": "latent_addr", "params": latent_params, "lr": 0.004 * lr_g_scale},
                    {"name": "write_uv", "params": [field.write_U, field.write_V], "lr": 0.008 * lr_g_scale},
                ]
            return make_adam(
                [
                    *g_groups,
                    *(
                        []
                        if freeze_cameras
                        else [
                            {"name": "cam_pose", "params": [field.cam_rotvec, field.cam_trans], "lr": cam_lr_max},
                            {"name": "focal", "params": [field.log_focal], "lr": foc_lr_max},
                        ]
                    ),
                    *(
                        [{"name": "exposure", "params": [field.exp_gain, field.exp_bias], "lr": 0.002}]
                        if self.cfg.use_exposure
                        else []
                    ),
                    *(
                        [{"name": "transient", "params": [field.transient_logits], "lr": 0.01}]
                        if self.cfg.use_transient_mask
                        else []
                    ),
                ],
                use_fused=use_f,
            )

        anchor = anchor_view if (anchor_view is not None and anchor_view in train_views) else train_views[0]
        init_rotvec = field.cam_rotvec.detach().clone()
        init_trans = field.cam_trans.detach().clone()
        init_lf = float(field.log_focal[0].detach().item())
        lf_min = min(init_lf, math.log(0.45 * float(images.width)))
        lf_max = max(init_lf, math.log(2.5 * float(images.width)))
        ext_val = max(1.0, float(cal.extent_unit.item() / cal.baseline_unit.item()))

        start_step = 1
        stats = {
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
        }
        history: list[dict] = []
        ema_photo_t: Tensor | None = None
        runtime_backend = "torch_tile"

        _pg_keys = {
            "means", "quats", "base_log_scales", "base_opacity_logits",
            "base_sh_dc", "base_sh_rest", "z_raw", "delta_attr",
        }
        loaded_ckpt = False
        if self.cfg.resume and ckpt_path is not None and ckpt_path.is_file():
            try:
                ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                if ck.get("num_views") == field.num_views and ck.get("step", 0) >= 1:
                    field._replace_gaussian_tensors(
                        ck["means"].to(dev),
                        ck["quats"].to(dev),
                        ck["base_log_scales"].to(dev),
                        ck["base_opacity_logits"].to(dev),
                        ck["base_sh_dc"].to(dev),
                        ck["base_sh_rest"].to(dev),
                        ck["z_raw"].to(dev),
                        ck["delta_attr"].to(dev),
                    )
                    non_pg = {k: v.to(dev) for k, v in ck["non_pg_state"].items()}
                    field.load_state_dict(non_pg, strict=False)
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
                    stats.update(dict(ck["stats"]))
                    history = list(ck["history"])
                    if ck.get("ema_photo_loss") is not None:
                        ema_photo_t = torch.tensor(float(ck["ema_photo_loss"]), device=dev, dtype=torch.float32)
                    runtime_backend = str(ck.get("runtime_backend", runtime_backend))
                    if ck.get("rng_state") is not None:
                        rng.set_state(ck["rng_state"])
                    start_step = int(ck["step"]) + 1
                    loaded_ckpt = True
                    prefix = f"[Stage 3/3 {block_label}] " if block_label else "[Stage 3/3 Consolidate] "
                    print(
                        f"{prefix}resumed at step {start_step}/{self.cfg.consolidation_steps} | G={field.num_gaussians}",
                        flush=True,
                    )
                    del ck
            except Exception:
                loaded_ckpt = False

        if not loaded_ckpt:
            opt = _make_opt()
            n_g = field.num_gaussians
            pos_vec_acc = torch.zeros((n_g, 2), device=dev, dtype=torch.float32)
            pos_abs_acc = torch.zeros(n_g, device=dev, dtype=torch.float32)
            sh_vec_acc = torch.zeros((n_g, 3), device=dev, dtype=torch.float32)
            sh_abs_acc = torch.zeros(n_g, device=dev, dtype=torch.float32)
            vis_counts = torch.zeros(n_g, device=dev, dtype=torch.float32)

        w_probs = w_tr.cpu()
        w_probs = w_probs / w_probs.sum()

        witness_pool = _select_stratified_witnesses(poses_tr, train_views, self.cfg.witness_views)
        gauss_params = field.gaussian_parameters()
        t_loop0 = perf_counter()
        log_every = max(25, self.cfg.consolidation_steps // 10)
        steps_ran_now = 0
        reached_end = start_step > self.cfg.consolidation_steps
        rigid_check_stride = 16 if self.cfg.mcmc_relocate else 4

        with GpuUtilMonitor(dev, interval_s=0.5) as gpu_mon:
            for step in range(start_step, self.cfg.consolidation_steps + 1):
                t_frac = float(step - 1) / float(max(1, self.cfg.consolidation_steps - 1))
                cos_w = 0.5 * (1.0 + math.cos(math.pi * t_frac))
                if self.cfg.mcmc_relocate:
                    lr_means_cur = lr_means_init * ((lr_means_final / max(1e-12, lr_means_init)) ** t_frac)
                    lr_scales_cur = (0.002 + 0.003 * cos_w) * lr_g_scale
                    lr_latent_cur = (0.00015 + 0.00135 * cos_w) * lr_g_scale
                    lr_write_cur = (0.0002 + 0.0023 * cos_w) * lr_g_scale
                else:
                    lr_means_cur = (0.0004 + (0.0032 - 0.0004) * cos_w) * lr_g_scale
                for g in opt.param_groups:
                    gname = g.get("name")
                    if gname == "means":
                        g["lr"] = lr_means_cur
                    elif self.cfg.mcmc_relocate and gname == "scales":
                        g["lr"] = lr_scales_cur
                    elif self.cfg.mcmc_relocate and gname == "latent_addr":
                        g["lr"] = lr_latent_cur
                    elif self.cfg.mcmc_relocate and gname == "write_uv":
                        g["lr"] = lr_write_cur
                    elif gname == "cam_pose":
                        g["lr"] = cam_lr_min + (cam_lr_max - cam_lr_min) * cos_w
                    elif gname == "focal":
                        g["lr"] = foc_lr_min + (foc_lr_max - foc_lr_min) * cos_w

                if self.cfg.mcmc_relocate and self.cfg.progressive_sh and self.cfg.consolidation_steps >= 80 and field.sh_degree >= 2:
                    if t_frac < 0.08:
                        cur_sh_deg = 0
                    elif t_frac < 0.18:
                        cur_sh_deg = min(1, field.sh_degree)
                    elif t_frac < 0.28:
                        cur_sh_deg = min(2, field.sh_degree)
                    else:
                        cur_sh_deg = field.sh_degree
                elif self.cfg.progressive_sh and self.cfg.consolidation_steps >= 80 and field.sh_degree >= 1:
                    if t_frac < 0.20:
                        cur_sh_deg = 0
                    elif t_frac < 0.50:
                        cur_sh_deg = min(1, field.sh_degree)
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
                op_reg_scale = 1.0 if (not self.cfg.mcmc_relocate or step <= self.cfg.adc_until_step) else 0.0

                opt.zero_grad(set_to_none=True)
                if b_views >= 2:
                    do_rigid_check = not (freeze_cameras or (step % rigid_check_stride != 1) or (self.cfg.mcmc_relocate and t_frac < 0.08))
                    pick_idx = torch.multinomial(w_probs, b_views, replacement=False, generator=rng).tolist()
                    batch_vids = [train_views[pi] for pi in pick_idx]
                    vid = batch_vids[0]
                    g_bg = 0.12 + 0.76 * float(torch.rand(1, generator=rng).item())
                    bg_rand = torch.full((3,), g_bg, device=dev, dtype=torch.float32)
                    loss, out_b, pred_b, tgt_b, gated, sh_coeffs, p_loss_det, active_idx = self._compute_batch_loss(
                        field,
                        images,
                        batch_vids,
                        cal,
                        full_res=use_full_res,
                        track_2d_grad=True,
                        include_floater_neg=True,
                        bg_color=bg_rand,
                        sh_degree_override=cur_sh_deg,
                        ext_val=ext_val,
                        opacity_reg_scale=op_reg_scale,
                        context_gaussians=context_gaussians,
                        need_depth=do_rigid_check,
                    )
                    runtime_backend = out_b.backend_used
                    ema_photo_t = p_loss_det if ema_photo_t is None else (0.9 * ema_photo_t + 0.1 * p_loss_det)

                    if freeze_cameras:
                        pose_reg = loss.new_zeros(())
                    else:
                        b_t = torch.as_tensor(batch_vids, device=dev, dtype=torch.long)
                        pose_reg = eff_pose_reg * (
                            (field.cam_rotvec[b_t] - init_rotvec[b_t]).square().mean()
                            + (field.cam_trans[b_t] - init_trans[b_t]).square().mean()
                        )
                    n_eff = field.effective_bundle_count(gated) if gated.numel() > 0 else loss.new_zeros(())
                    use_neff = (p_loss_det <= ema_photo_t * 1.05).to(loss.dtype)
                    total_loss = loss + use_neff * (0.002 * (n_eff / float(field.bundle_dim))) + pose_reg
                    total_loss.backward()

                    n_act_b = int(active_idx.numel()) if active_idx is not None else field.num_gaussians
                    if (
                        not freeze_cameras
                        and field.log_focal.grad is None
                        and out_b.means2d.grad is not None
                    ):
                        rw, rh = float(tgt_b.size(2)), float(tgt_b.size(1))
                        c_xy = out_b.means2d.new_tensor([rw * 0.5, rh * 0.5])
                        m2_d = out_b.means2d.detach()[:, :n_act_b, :]
                        m2_g = out_b.means2d.grad.detach()[:, :n_act_b, :]
                        valid_m2 = out_b.visible_mask[:, :n_act_b].unsqueeze(-1) & torch.isfinite(m2_g) & torch.isfinite(m2_d)
                        g_lf = torch.where(valid_m2, m2_g * (m2_d - c_xy), torch.zeros_like(m2_g)).sum()
                        field.log_focal.grad = torch.where(
                            torch.isfinite(g_lf),
                            g_lf.reshape_as(field.log_focal).to(field.log_focal.dtype),
                            torch.zeros_like(field.log_focal),
                        )

                    if not do_rigid_check:
                        rigid_locked = False
                    else:
                        K_cur = field.view_K(images.width, images.height)
                        if not use_full_res:
                            sx_c = float(tgt_b.size(2)) / float(images.width)
                            sy_c = float(tgt_b.size(1)) / float(images.height)
                            K_cur = torch.diag(torch.tensor([sx_c, sy_c, 1.0], device=dev)) @ K_cur
                        r2_rigid, dxi_rigid = rigid_pose_flow_correlation(
                            pred_b[0].detach(), tgt_b[0], out_b.depth[0].detach(), out_b.alpha[0].detach(), K_cur
                        )
                        rigid_locked = (r2_rigid >= self.cfg.rigid_flow_lock_thresh) and (dxi_rigid > 0.015)
                        if rigid_locked:
                            stats["rigid_lock_events"] += 1

                    # Sync-free GPU gradient accumulation (no .any(), no boolean indexing)
                    vis_bv = out_b.visible_mask[:, :n_act_b]  # [B, M]
                    vis_f = vis_bv.float()
                    vis_cnt_m = vis_f.sum(dim=0)  # [M]
                    vis_any_m = (vis_cnt_m > 0).float()  # [M]
                    if out_b.means2d.grad is not None and not rigid_locked:
                        diag = math.hypot(float(images.width), float(images.height)) * 0.5
                        m2g_raw = out_b.means2d.grad.detach()[:, :n_act_b, :]
                        valid_g = vis_bv.unsqueeze(-1) & torch.isfinite(m2g_raw)
                        m2g_masked = torch.where(valid_g, m2g_raw * (diag * float(b_views)), torch.zeros_like(m2g_raw))
                        m2g_vec_sum = m2g_masked.sum(dim=0)  # [M, 2]
                        m2g_abs_sum = m2g_masked.norm(dim=-1).sum(dim=0)  # [M]
                        if active_idx is not None:
                            pos_vec_acc.index_add_(0, active_idx, m2g_vec_sum)
                            pos_abs_acc.index_add_(0, active_idx, m2g_abs_sum)
                            vis_counts.index_add_(0, active_idx, vis_cnt_m)
                        else:
                            pos_vec_acc.add_(m2g_vec_sum)
                            pos_abs_acc.add_(m2g_abs_sum)
                            vis_counts.add_(vis_cnt_m)

                    if field.base_sh_dc.grad is not None:
                        shg_vec = field.base_sh_dc.grad.detach().reshape(field.num_gaussians, 3)
                        if active_idx is not None:
                            shg_sub = shg_vec[active_idx] * (float(b_views) * vis_any_m.unsqueeze(-1))
                            sh_vec_acc.index_add_(0, active_idx, shg_sub)
                            sh_abs_acc.index_add_(0, active_idx, shg_sub.norm(dim=-1))
                        else:
                            shg_sub = shg_vec * (float(b_views) * vis_any_m.unsqueeze(-1))
                            sh_vec_acc.add_(shg_sub)
                            sh_abs_acc.add_(shg_sub.norm(dim=-1))

                    pred_eval_t, tgt_eval_t = pred_b, tgt_b
                else:
                    do_rigid_check = not (freeze_cameras or (self.cfg.mcmc_relocate and t_frac < 0.08))
                    pick_i = int(torch.multinomial(w_probs, 1, generator=rng).item())
                    vid = train_views[pick_i]
                    g_bg = 0.12 + 0.76 * float(torch.rand(1, generator=rng).item())
                    bg_rand = torch.full((3,), g_bg, device=dev, dtype=torch.float32)

                    loss, out, pred, gated, sh_coeffs, p_loss_det, active_idx = self._compute_view_loss(
                        field,
                        images,
                        vid,
                        cal,
                        full_res=use_full_res,
                        track_2d_grad=True,
                        include_floater_neg=True,
                        bg_color=bg_rand,
                        sh_degree_override=cur_sh_deg,
                        ext_val=ext_val,
                        opacity_reg_scale=op_reg_scale,
                        context_gaussians=context_gaussians,
                        need_depth=do_rigid_check,
                    )
                    runtime_backend = out.backend_used
                    ema_photo_t = p_loss_det if ema_photo_t is None else (0.9 * ema_photo_t + 0.1 * p_loss_det)

                    if freeze_cameras:
                        pose_reg = loss.new_zeros(())
                    else:
                        pose_reg = eff_pose_reg * (
                            (field.cam_rotvec[vid] - init_rotvec[vid]).square().mean()
                            + (field.cam_trans[vid] - init_trans[vid]).square().mean()
                        )
                    n_eff = field.effective_bundle_count(gated) if gated.numel() > 0 else loss.new_zeros(())
                    use_neff = (p_loss_det <= ema_photo_t * 1.05).to(loss.dtype)
                    total_loss = loss + use_neff * (0.002 * (n_eff / float(field.bundle_dim))) + pose_reg
                    total_loss.backward()

                    item = images.items[vid]
                    tgt_cmp = item.rgb if use_full_res else item.rgb_half
                    n_act_s = int(active_idx.numel()) if active_idx is not None else field.num_gaussians
                    if (
                        not freeze_cameras
                        and field.log_focal.grad is None
                        and out.means2d.grad is not None
                    ):
                        rw, rh = float(tgt_cmp.size(1)), float(tgt_cmp.size(0))
                        m2 = out.means2d.detach().reshape(-1, 2)[:n_act_s]
                        m2_g = out.means2d.grad.detach().reshape(-1, 2)[:n_act_s]
                        c_xy = m2.new_tensor([rw * 0.5, rh * 0.5])
                        valid_m2 = out.visible_mask[:n_act_s].reshape(-1, 1) & torch.isfinite(m2_g) & torch.isfinite(m2)
                        g_lf = torch.where(valid_m2, m2_g * (m2 - c_xy), torch.zeros_like(m2_g)).sum()
                        field.log_focal.grad = torch.where(
                            torch.isfinite(g_lf),
                            g_lf.reshape_as(field.log_focal).to(field.log_focal.dtype),
                            torch.zeros_like(field.log_focal),
                        )
                    if not do_rigid_check:
                        rigid_locked = False
                    else:
                        K_cur = field.view_K(images.width, images.height)
                        if not use_full_res:
                            sx_c = float(tgt_cmp.size(1)) / float(images.width)
                            sy_c = float(tgt_cmp.size(0)) / float(images.height)
                            K_cur = torch.diag(torch.tensor([sx_c, sy_c, 1.0], device=dev)) @ K_cur
                        r2_rigid, dxi_rigid = rigid_pose_flow_correlation(
                            pred.detach(), tgt_cmp, out.depth.detach(), out.alpha.detach(), K_cur
                        )
                        rigid_locked = (r2_rigid >= self.cfg.rigid_flow_lock_thresh) and (dxi_rigid > 0.015)
                        if rigid_locked:
                            stats["rigid_lock_events"] += 1

                    vis_local = out.visible_mask[:n_act_s]
                    vis_local_f = vis_local.float()
                    if out.means2d.grad is not None and not rigid_locked:
                        m2g = out.means2d.grad.detach()
                        if m2g.ndim == 3 and m2g.size(0) == 1:
                            m2g = m2g[0]
                        m2g = m2g[:n_act_s]
                        diag = math.hypot(float(images.width), float(images.height)) * 0.5
                        valid_g = vis_local.unsqueeze(-1) & torch.isfinite(m2g)
                        m2g_norm = torch.where(valid_g, m2g * diag, torch.zeros_like(m2g))
                        if active_idx is not None:
                            pos_vec_acc.index_add_(0, active_idx, m2g_norm)
                            pos_abs_acc.index_add_(0, active_idx, m2g_norm.norm(dim=-1))
                            vis_counts.index_add_(0, active_idx, vis_local_f)
                        else:
                            pos_vec_acc.add_(m2g_norm)
                            pos_abs_acc.add_(m2g_norm.norm(dim=-1))
                            vis_counts.add_(vis_local_f)

                    if field.base_sh_dc.grad is not None:
                        shg_vec = field.base_sh_dc.grad.detach().reshape(field.num_gaussians, 3)
                        if active_idx is not None:
                            shg_sub = shg_vec[active_idx] * vis_local_f.unsqueeze(-1)
                            sh_vec_acc.index_add_(0, active_idx, shg_sub)
                            sh_abs_acc.index_add_(0, active_idx, shg_sub.norm(dim=-1))
                        else:
                            shg_sub = shg_vec * vis_local_f.unsqueeze(-1)
                            sh_vec_acc.add_(shg_sub)
                            sh_abs_acc.add_(shg_sub.norm(dim=-1))

                    pred_eval_t, tgt_eval_t = pred, tgt_cmp

                if len(train_views) >= 2 and (step % max(1, self.cfg.witness_interval) == 0):
                    wit_vid = witness_pool[step % len(witness_pool)]
                    if wit_vid != vid:
                        g_new = [None if p.grad is None else p.grad.detach().clone() for p in gauss_params]
                        for p in gauss_params:
                            p.grad = None
                        wit_loss, _, _, _, _, _, _ = self._compute_view_loss(
                            field,
                            images,
                            wit_vid,
                            cal,
                            full_res=False,
                            track_2d_grad=False,
                            include_floater_neg=False,
                            sh_degree_override=cur_sh_deg,
                            ext_val=ext_val,
                            opacity_reg_scale=op_reg_scale,
                            context_gaussians=context_gaussians,
                            need_depth=False,
                        )
                        g_anc = list(torch.autograd.grad(wit_loss, gauss_params, allow_unused=True))
                        del wit_loss
                        dot_acc = None
                        anc_acc = None
                        for gn, ga in zip(g_new, g_anc):
                            if gn is None or ga is None:
                                continue
                            d_t = (gn.float() * ga.float()).sum()
                            a_t = ga.float().square().sum()
                            dot_acc = d_t if dot_acc is None else dot_acc + d_t
                            anc_acc = a_t if anc_acc is None else anc_acc + a_t
                        if dot_acc is not None and anc_acc is not None:
                            dot_val = float(dot_acc.item())
                            if dot_val < 0.0:
                                stats["agem_projections"] += 1
                                scale_proj = dot_val / (float(anc_acc.item()) + 1e-8)
                                for gn, ga in zip(g_new, g_anc):
                                    if gn is not None and ga is not None:
                                        gn.add_(ga.to(gn.dtype), alpha=-scale_proj)
                        for p, gn in zip(gauss_params, g_new):
                            if gn is not None:
                                p.grad = gn if gn.dtype == p.dtype else gn.to(p.dtype)
                        del g_new, g_anc

                if freeze_cameras or (self.cfg.mcmc_relocate and t_frac < 0.08):
                    field.cam_rotvec.grad = None
                    field.cam_trans.grad = None
                    field.log_focal.grad = None
                else:
                    if field.cam_rotvec.grad is not None:
                        field.cam_rotvec.grad[anchor].zero_()
                    if field.cam_trans.grad is not None:
                        field.cam_trans.grad[anchor].zero_()

                torch.nn.utils.clip_grad_norm_(field.parameters(), 10.0 if self.cfg.mcmc_relocate else 2.0)
                opt.step()
                if not freeze_cameras and not (self.cfg.mcmc_relocate and t_frac < 0.08):
                    with torch.no_grad():
                        field.log_focal.data.clamp_(lf_min, lf_max)

                if self.cfg.mcmc_relocate and step <= self.cfg.adc_until_step and self.cfg.mcmc_noise_scale > 0.0:
                    inject_mcmc_position_noise(field, lr_means_cur, self.cfg.mcmc_noise_scale)

                if step % max(1, self.cfg.reciprocal_interval) == 0:
                    trials, pulls, pushes = self._reciprocal_trial_write(
                        field, images, train_views, cal, rng, context_gaussians=context_gaussians
                    )
                    stats["reciprocal_trials"] += trials
                    stats["reciprocal_mutual_pulls"] += pulls
                    stats["reciprocal_mutual_pushes"] += pushes

                if (
                    step <= self.cfg.adc_until_step
                    and step % max(1, self.cfg.adc_interval) == 0
                    and int((vis_counts > 0).sum().item()) >= 16
                ):
                    stats["adc_events"] += 1
                    cnt = vis_counts.clamp_min(1.0)
                    avg_pos_vec = pos_vec_acc.norm(dim=-1) / cnt
                    avg_pos_abs = pos_abs_acc / cnt
                    pos_conflict = (avg_pos_abs - avg_pos_vec) / avg_pos_abs.clamp_min(1e-6)
                    avg_sh_vec = sh_vec_acc.norm(dim=-1) / cnt
                    avg_sh_abs = sh_abs_acc / cnt
                    sh_conflict = (avg_sh_abs - avg_sh_vec) / avg_sh_abs.clamp_min(1e-6)

                    ext = ext_val
                    with torch.no_grad():
                        if field.num_gaussians <= 32768:
                            means_tmp, _, log_s, op_log, _, _, _ = field.effective_attributes()
                        else:
                            n_tot_c = field.num_gaussians
                            means_tmp = field.means.detach()
                            ls_parts: list[Tensor] = []
                            op_parts: list[Tensor] = []
                            for s0 in range(0, n_tot_c, 65536):
                                idx_c = torch.arange(s0, min(n_tot_c, s0 + 65536), device=dev, dtype=torch.long)
                                _, _, ls_c, op_c, _, _, _ = field.effective_attributes_subset(idx_c, include_shared=True)
                                ls_parts.append(ls_c.detach())
                                op_parts.append(op_c.detach())
                            log_s = torch.cat(ls_parts, dim=0)
                            op_log = torch.cat(op_parts, dim=0)
                            del ls_parts, op_parts
                        scales_max = torch.exp(log_s).max(dim=-1).values
                        op = torch.sigmoid(op_log.reshape(-1))

                        app_only = (
                            (avg_pos_abs < self.cfg.pos_grad_thresh)
                            & ((sh_conflict > 0.20) | (avg_sh_abs > avg_sh_abs.median() * 1.8))
                            & (avg_sh_abs > 1e-4)
                            & (vis_counts >= 1.0)
                        )
                        if app_only.any():
                            boost_n = int(app_only.sum().item())
                            stats["app_conflict_boosts"] += boost_n
                            field.z_raw.data[app_only] = F.normalize(
                                field.z_raw.data[app_only] + 0.08 * torch.randn_like(field.z_raw.data[app_only]),
                                dim=-1,
                            )

                        admitted_seq = list(admitted_views)
                        cam_stride = max(1, len(admitted_seq) // 64)
                        cam_cs = []
                        for cvid in admitted_seq[::cam_stride]:
                            Tv = field.view_pose_w2c(cvid).detach()
                            cam_cs.append(-(Tv[:3, :3].t() @ Tv[:3, 3]))
                        if cam_cs:
                            cam_cs_t = torch.stack(cam_cs, dim=0).to(device=means_tmp.device, dtype=means_tmp.dtype)
                            ref_center = cam_cs_t.mean(dim=0)
                            cam_rad = float((cam_cs_t - ref_center.unsqueeze(0)).norm(dim=-1).median().item())
                        else:
                            ref_center = means_tmp.median(dim=0).values
                            cam_rad = ext
                        r_ref = max(ext, cam_rad)
                        r_dist = (means_tmp - ref_center.unsqueeze(0)).norm(dim=-1)
                        radial_mult = (r_dist / r_ref).clamp_min(1.0)
                        max_scale_allowed = (0.65 * ext * radial_mult).clamp(max=4.0 * ext)

                        if self.cfg.mcmc_relocate:
                            mcmc_res = apply_mcmc_step(
                                field,
                                opt,
                                avg_pos_abs=avg_pos_abs,
                                log_s=log_s,
                                op_log=op_log,
                                max_scale_allowed=max_scale_allowed,
                                max_gaussians=self.cfg.max_gaussians,
                                mcmc_dead_opacity=self.cfg.mcmc_dead_opacity,
                                mcmc_growth_ratio=self.cfg.mcmc_growth_ratio,
                                needle_split_ratio=self.cfg.needle_split_ratio,
                                ext=ext,
                                pos_grad_thresh=self.cfg.pos_grad_thresh,
                                step=step,
                                adc_interval=self.cfg.adc_interval,
                                adc_until_step=self.cfg.adc_until_step,
                                interior_bounds=interior_bounds,
                                halo_bounds=halo_bounds,
                            )
                            stats["mcmc_relocated"] += int(mcmc_res["relocated"])
                            stats["geom_splits"] += int(mcmc_res["split"])
                            stats["geom_clones"] += int(mcmc_res["cloned"])
                            stats["pruned"] += int(mcmc_res["pruned"])
                        else:
                            old_per_g = field.per_gaussian_parameters()
                            need_densify = (avg_pos_abs >= self.cfg.pos_grad_thresh) | (
                                (pos_conflict > self.cfg.app_conflict_thresh) & (avg_pos_abs >= 0.5 * self.cfg.pos_grad_thresh)
                            )
                            split_mask = need_densify & (scales_max > 0.035 * ext)
                            clone_mask = need_densify & (scales_max <= 0.035 * ext)
                            keep_mask = (
                                ((op > 0.015) | ((vis_counts == 0) & (op > 0.006)))
                                & (scales_max < max_scale_allowed)
                            )
                            priority = avg_pos_abs * (1.0 + pos_conflict)

                            adc_res = field.apply_adc_step(
                                split_mask=split_mask,
                                clone_mask=clone_mask,
                                keep_mask=keep_mask,
                                max_gaussians=self.cfg.max_gaussians,
                                priority_score=priority,
                            )
                            stats["geom_splits"] += int(adc_res["split"])
                            stats["geom_clones"] += int(adc_res["cloned"])
                            stats["pruned"] += int(adc_res["pruned"])
                            preserve_adam_after_adc(
                                opt,
                                old_per_g,
                                field.per_gaussian_parameters(),
                                adc_res["surv_idx"],
                                int(adc_res["n_added"]),
                            )

                    gauss_params = field.gaussian_parameters()
                    n_g = field.num_gaussians
                    pos_vec_acc = torch.zeros((n_g, 2), device=dev, dtype=torch.float32)
                    pos_abs_acc = torch.zeros(n_g, device=dev, dtype=torch.float32)
                    sh_vec_acc = torch.zeros((n_g, 3), device=dev, dtype=torch.float32)
                    sh_abs_acc = torch.zeros(n_g, device=dev, dtype=torch.float32)
                    vis_counts = torch.zeros(n_g, device=dev, dtype=torch.float32)
                    if dev.type == "cuda":
                        torch.cuda.empty_cache()

                if (
                    not self.cfg.mcmc_relocate
                    and self.cfg.opacity_reset_interval > 0
                    and step % self.cfg.opacity_reset_interval == 0
                    and step < self.cfg.consolidation_steps
                    and step <= int(0.55 * self.cfg.consolidation_steps)
                    and (self.cfg.adc_until_step <= 0 or step <= self.cfg.adc_until_step)
                ):
                    field.damp_effective_opacity(max_logit=-1.2, min_logit=-2.6)

                steps_ran_now += 1
                if step == 1 or step % max(10, self.cfg.consolidation_steps // 6) == 0 or step == self.cfg.consolidation_steps:
                    with torch.no_grad():
                        psnr_v = psnr_from_rgb(pred_eval_t, tgt_eval_t)
                    history.append(
                        {
                            "step": step,
                            "view": vid,
                            "batch_views": b_views,
                            "loss": round(float(loss.detach().item()), 4),
                            "psnr": round(psnr_v, 2),
                            "gaussians": field.num_gaussians,
                            "n_eff": round(float(n_eff.detach().item()), 2),
                            "rigid_locked": rigid_locked,
                        }
                    )

                if self.cfg.consolidation_steps >= 20 and (
                    step == 1 or step % log_every == 0 or step == self.cfg.consolidation_steps
                ):
                    with torch.no_grad():
                        psnr_live = psnr_from_rgb(pred_eval_t, tgt_eval_t)
                    dt_now = max(1e-3, perf_counter() - t_loop0)
                    it_s = float(steps_ran_now) / dt_now
                    views_s = float(steps_ran_now * b_views) / dt_now
                    vram_mb = (
                        float(torch.cuda.max_memory_allocated(dev)) / (1024.0 * 1024.0)
                        if dev.type == "cuda"
                        else 0.0
                    )
                    u_sample = gpu_mon.latest()
                    util_str = (
                        f" | gpu={u_sample['gpu_util_pct']:.0f}%"
                        if u_sample.get("gpu_util_pct") is not None
                        else ""
                    )
                    prefix = f"[Stage 3/3 {block_label}] " if block_label else "[Stage 3/3 Consolidate] "
                    print(
                        f"{prefix}step {step}/{self.cfg.consolidation_steps} | "
                        f"loss={float(loss.detach().item()):.4f} | psnr={psnr_live:.2f} | "
                        f"G={field.num_gaussians} | B={b_views} | {it_s:.1f} it/s ({views_s:.1f} v/s) | "
                        f"{runtime_backend} | vram={vram_mb:.0f} MB{util_str}",
                        flush=True,
                    )

                if (
                    self.cfg.resume
                    and ckpt_path is not None
                    and self.cfg.ckpt_interval > 0
                    and step % self.cfg.ckpt_interval == 0
                    and step < self.cfg.consolidation_steps
                ):
                    if dev.type == "cuda":
                        torch.cuda.empty_cache()
                    _atomic_torch_save(
                        {
                            "step": step,
                            "num_gaussians": field.num_gaussians,
                            "num_views": field.num_views,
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
                            "opt_state": _opt_state_dict_cpu(opt),
                            "pos_vec_acc": pos_vec_acc.detach().cpu(),
                            "pos_abs_acc": pos_abs_acc.detach().cpu(),
                            "sh_vec_acc": sh_vec_acc.detach().cpu(),
                            "sh_abs_acc": sh_abs_acc.detach().cpu(),
                            "vis_counts": vis_counts.detach().cpu(),
                            "stats": dict(stats),
                            "history": list(history),
                            "ema_photo_loss": float(ema_photo_t.item()) if ema_photo_t is not None else None,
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

        # Free optimizer moments and accumulators before final MCMC prune, bake, and held-out eval
        del opt, pos_vec_acc, pos_abs_acc, sh_vec_acc, sh_abs_acc, vis_counts, gauss_params
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        # Final MCMC cleanup of strictly dead (< 0.08 opacity) Gaussians before bake & eval
        if self.cfg.mcmc_relocate and reached_end and field.num_gaussians > 64:
            with torch.no_grad():
                n_tot_fin = field.num_gaussians
                if n_tot_fin > 32768:
                    op_parts: list[Tensor] = []
                    for s0 in range(0, n_tot_fin, 65536):
                        idx_c = torch.arange(s0, min(n_tot_fin, s0 + 65536), device=dev, dtype=torch.long)
                        _, _, _, op_c, _, _, _ = field.effective_attributes_subset(idx_c, include_shared=True)
                        op_parts.append(op_c.detach().reshape(-1))
                    op_fin = torch.sigmoid(torch.cat(op_parts, dim=0))
                    del op_parts
                else:
                    op_fin = torch.sigmoid(field.effective_attributes()[3].reshape(-1))
                keep_fin = op_fin >= 0.08
                n_keep_fin = int(keep_fin.sum().item())
                if 0 < n_tot_fin - n_keep_fin and n_keep_fin >= max(64, int(0.80 * n_tot_fin)):
                    keep_idx_fin = keep_fin.nonzero(as_tuple=False).squeeze(-1)
                    field._replace_gaussian_tensors(
                        field.means.data[keep_idx_fin],
                        field.quats.data[keep_idx_fin],
                        field.base_log_scales.data[keep_idx_fin],
                        field.base_opacity_logits.data[keep_idx_fin],
                        field.base_sh_dc.data[keep_idx_fin],
                        field.base_sh_rest.data[keep_idx_fin],
                        field.z_raw.data[keep_idx_fin],
                        field.delta_attr.data[keep_idx_fin] if field.use_sparse_delta else field.delta_attr.data,
                    )
                    stats["pruned"] += (n_tot_fin - n_keep_fin)

        # Final chunked bake & evaluation
        with torch.no_grad():
            if field.num_gaussians <= 32768:
                means, quats, log_scales, op_logits, sh_coeffs, _, gated = field.effective_attributes()
                n_eff_final = float(field.effective_bundle_count(gated).item())
            else:
                baked_fin = field.bake_to_standard_gaussians(chunk_size=65536)
                means = baked_fin["means"]
                quats = baked_fin["quats"]
                log_scales = baked_fin["log_scales"]
                op_logits = baked_fin["opacity_logits"]
                sh_coeffs = torch.cat((baked_fin["sh_dc"], baked_fin["sh_rest"]), dim=1) if field.k_sh > 1 else baked_fin["sh_dc"]
                step_sub = max(1, field.num_gaussians // 4096)
                idx_sub = torch.arange(0, field.num_gaussians, step_sub, device=dev, dtype=torch.long)
                _, _, _, _, _, _, gated_sub = field.effective_attributes_subset(idx_sub)
                n_eff_final = float(field.effective_bundle_count(gated_sub).item())
            K_full = field.view_K(images.width, images.height)
            means_e, quats_e, ls_e, op_e, sh_e, _ = _concat_context_gaussians(
                means, quats, log_scales, op_logits, sh_coeffs, context_gaussians
            )

            def _sample_eval_vids(vids: list[int], max_n: int = 16) -> list[int]:
                if len(vids) <= max_n:
                    return list(vids)
                return [vids[(i * len(vids)) // max_n] for i in range(max_n)]

            def _eval_split(vids: list[int]) -> tuple[float | None, float]:
                if not vids:
                    return None, 0.0
                sample_vids = _sample_eval_vids(vids, max_n=16)
                psnrs = []
                alphas = []
                for ev_vid in sample_vids:
                    item = images.items[ev_vid]
                    out = render_gaussians(
                        means_e,
                        quats_e,
                        ls_e,
                        op_e,
                        sh_e,
                        field.view_pose_w2c(ev_vid),
                        K_full,
                        images.width,
                        images.height,
                        sh_degree=field.sh_degree,
                        bg_color=item.rgb.mean(dim=(0, 1)),
                        tile_size=self.cfg.tile_size,
                        depth_chunk=self.cfg.depth_chunk,
                        need_depth=False,
                        backend=self.cfg.backend,
                    )
                    pred = field.apply_view_exposure(out.rgb, ev_vid)
                    psnrs.append(psnr_from_rgb(pred, item.rgb))
                    alphas.append(float(out.alpha.mean().item()))
                return round(sum(psnrs) / len(psnrs), 2), round(sum(alphas) / len(alphas), 4)

            train_res, mean_alpha = _eval_split(train_views)
            train_psnr = train_res or 0.0
            heldout_psnr, _ = _eval_split(heldout_views)

        # Coarse-to-fine batched frozen-Gaussian camera-frame twist test-time pose alignment on held-out views
        heldout_aligned_psnr = None
        if heldout_views:
            from ..geometry import se3_exp

            means_f = means_e.detach()
            quats_f = quats_e.detach()
            ls_f = ls_e.detach()
            op_f = op_e.detach()
            sh_f = sh_e.detach()
            K_f = K_full.detach()
            eval_held = _sample_eval_vids(heldout_views, max_n=16)
            chunk_h = max(2, min(4, b_views))
            all_psnrs_al: list[float] = []

            for h0 in range(0, len(eval_held), chunk_h):
                sub_held = eval_held[h0 : h0 + chunk_h]
                c_eval = len(sub_held)
                h_imgs = images.sample_rgb_batch(sub_held, "half", dev)
                f_imgs = images.sample_rgb_batch(sub_held, "full", dev)
                hh, hw = h_imgs.shape[1], h_imgs.shape[2]
                sx_h = float(hw) / float(images.width)
                sy_h = float(hh) / float(images.height)
                Kh = torch.diag(torch.tensor([sx_h, sy_h, 1.0], device=dev)) @ K_f
                bg_half = h_imgs.mean(dim=(1, 2))
                bg_full = f_imgs.mean(dim=(1, 2))
                T_init_b = torch.stack([field.view_pose_w2c(hv).detach() for hv in sub_held], dim=0)

                with torch.no_grad():
                    out_raw_b = render_gaussians_batch(
                        means_f,
                        quats_f,
                        ls_f,
                        op_f,
                        sh_f,
                        T_init_b,
                        K_f,
                        images.width,
                        images.height,
                        sh_degree=field.sh_degree,
                        bg_color=bg_full,
                        tile_size=self.cfg.tile_size,
                        depth_chunk=self.cfg.depth_chunk,
                        scale_blur_factor=1.0,
                        need_depth=False,
                        backend=self.cfg.backend,
                    )
                    pred_raw_b = field.apply_views_exposure(out_raw_b.rgb, sub_held)
                    raw_psnrs = [psnr_from_rgb(pred_raw_b[ci], f_imgs[ci]) for ci in range(c_eval)]

                d_xi = torch.zeros((c_eval, 6), device=dev, dtype=torch.float32, requires_grad=True)
                gain_h = torch.ones((c_eval, 1, 1, 3), device=dev, dtype=torch.float32, requires_grad=self.cfg.use_exposure)
                bias_h = torch.zeros((c_eval, 1, 1, 3), device=dev, dtype=torch.float32, requires_grad=self.cfg.use_exposure)
                params_h = [d_xi, gain_h, bias_h] if self.cfg.use_exposure else [d_xi]

                def _apply_local_exp(rgb_bhwc: Tensor) -> Tensor:
                    if not self.cfg.use_exposure:
                        return rgb_bhwc
                    return (rgb_bhwc * gain_h.clamp(0.5, 1.8) + bias_h.clamp(-0.35, 0.35)).clamp(0.0, 1.0)

                best_psnr = list(raw_psnrs)
                opt_h1 = torch.optim.Adam(params_h, lr=0.003)
                for st_h in range(30):
                    lr_h1 = 0.003 + (0.0006 - 0.003) * (float(st_h) / 29.0)
                    for g_h in opt_h1.param_groups:
                        g_h["lr"] = lr_h1
                    opt_h1.zero_grad(set_to_none=True)
                    T_h = torch.bmm(se3_exp(d_xi), T_init_b)
                    out_h = render_gaussians_batch(
                        means_f,
                        quats_f,
                        ls_f,
                        op_f,
                        sh_f,
                        T_h,
                        Kh,
                        hw,
                        hh,
                        sh_degree=field.sh_degree,
                        bg_color=bg_half,
                        tile_size=self.cfg.tile_size,
                        depth_chunk=self.cfg.depth_chunk,
                        scale_blur_factor=1.2,
                        need_depth=False,
                        backend=self.cfg.backend,
                    )
                    pred_h = _apply_local_exp(out_h.rgb)
                    exp_reg_h = (
                        0.05 * ((gain_h - 1.0).square().mean() + bias_h.square().mean())
                        if self.cfg.use_exposure
                        else pred_h.new_zeros(())
                    )
                    loss_h = photometric_loss_batch(pred_h, h_imgs, reduction="mean") * float(c_eval) + exp_reg_h
                    loss_h.backward()
                    torch.nn.utils.clip_grad_norm_([d_xi], 1.0)
                    opt_h1.step()

                with torch.no_grad():
                    T_coarse_b = torch.bmm(se3_exp(d_xi), T_init_b).detach()
                    out_c_b = render_gaussians_batch(
                        means_f,
                        quats_f,
                        ls_f,
                        op_f,
                        sh_f,
                        T_coarse_b,
                        K_f,
                        images.width,
                        images.height,
                        sh_degree=field.sh_degree,
                        bg_color=bg_full,
                        tile_size=self.cfg.tile_size,
                        depth_chunk=self.cfg.depth_chunk,
                        need_depth=False,
                        backend=self.cfg.backend,
                    )
                    pred_c_b = _apply_local_exp(out_c_b.rgb)
                    for ci in range(c_eval):
                        best_psnr[ci] = max(best_psnr[ci], psnr_from_rgb(pred_c_b[ci], f_imgs[ci]))

                opt_h2 = torch.optim.Adam(params_h, lr=0.001)
                for st_h in range(30):
                    lr_h2 = 0.001 + (0.0001 - 0.001) * (float(st_h) / 29.0)
                    for g_h in opt_h2.param_groups:
                        g_h["lr"] = lr_h2
                    opt_h2.zero_grad(set_to_none=True)
                    T_h = torch.bmm(se3_exp(d_xi), T_init_b)
                    out_h = render_gaussians_batch(
                        means_f,
                        quats_f,
                        ls_f,
                        op_f,
                        sh_f,
                        T_h,
                        K_f,
                        images.width,
                        images.height,
                        sh_degree=field.sh_degree,
                        bg_color=bg_full,
                        tile_size=self.cfg.tile_size,
                        depth_chunk=self.cfg.depth_chunk,
                        scale_blur_factor=1.0,
                        need_depth=False,
                        backend=self.cfg.backend,
                    )
                    pred_h = _apply_local_exp(out_h.rgb)
                    exp_reg_h = (
                        0.05 * ((gain_h - 1.0).square().mean() + bias_h.square().mean())
                        if self.cfg.use_exposure
                        else pred_h.new_zeros(())
                    )
                    loss_h = photometric_loss_batch(pred_h, f_imgs, reduction="mean") * float(c_eval) + exp_reg_h
                    loss_h.backward()
                    torch.nn.utils.clip_grad_norm_([d_xi], 1.0)
                    opt_h2.step()

                with torch.no_grad():
                    T_final_b = torch.bmm(se3_exp(d_xi), T_init_b).detach()
                    out_eval_b = render_gaussians_batch(
                        means_f,
                        quats_f,
                        ls_f,
                        op_f,
                        sh_f,
                        T_final_b,
                        K_f,
                        images.width,
                        images.height,
                        sh_degree=field.sh_degree,
                        bg_color=bg_full,
                        tile_size=self.cfg.tile_size,
                        depth_chunk=self.cfg.depth_chunk,
                        need_depth=False,
                        backend=self.cfg.backend,
                    )
                    pred_eval_b = _apply_local_exp(out_eval_b.rgb)
                    for ci in range(c_eval):
                        best_psnr[ci] = max(best_psnr[ci], psnr_from_rgb(pred_eval_b[ci], f_imgs[ci]))
                    all_psnrs_al.extend(best_psnr)
                del opt_h1, opt_h2, d_xi, gain_h, bias_h, h_imgs, f_imgs
            heldout_aligned_psnr = round(sum(all_psnrs_al) / len(all_psnrs_al), 2)

        peak_mb = (
            float(torch.cuda.max_memory_allocated(dev)) / (1024.0 * 1024.0)
            if dev.type == "cuda"
            else 0.0
        )

        return ConsolidationReport(
            steps_run=self.cfg.consolidation_steps,
            rigid_lock_events=stats["rigid_lock_events"],
            adc_events=stats["adc_events"],
            geom_splits=stats["geom_splits"],
            geom_clones=stats["geom_clones"],
            pruned=stats["pruned"],
            app_conflict_boosts=stats["app_conflict_boosts"],
            reciprocal_trials=stats["reciprocal_trials"],
            reciprocal_mutual_pulls=stats["reciprocal_mutual_pulls"],
            reciprocal_mutual_pushes=stats["reciprocal_mutual_pushes"],
            agem_projections=stats["agem_projections"],
            final_gaussians=field.num_gaussians,
            effective_bundle_count=round(n_eff_final, 2),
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
        )
