"""JointConsolidator & SpatialBlockConsolidator: frustum-culled latent synthesis, sharded consolidation, §6.7 transition weights, 4-way ADC & A-GEM."""
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
from time import perf_counter

import torch
from torch import Tensor
from torch.nn import functional as F

from .config import JSTP3DGSConfig
from .geometry import rigid_pose_flow_correlation
from .hardware import compute_auto_profile, configure_torch_backends, make_adam, sample_gpu_utilization
from .latent_field import JSTPLatentGaussianField
from .ply_io import merge_ply_shards, save_standard_ply
from .renderer import (
    _gsplat_available,
    photometric_loss,
    photometric_loss_batch,
    psnr_from_rgb,
    render_gaussians,
    render_gaussians_batch,
)
from .spatial import partition_scene_blocks
from .v9_primitives import (
    SceneScaleCalibration,
    measured_view_transition_weights,
    project_non_interfering,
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


def _atomic_torch_save(payload, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _select_stratified_witnesses(poses_w2c: Tensor, view_ids: list[int], k: int) -> list[int]:
    """Deterministically select spatially stratified A-GEM witness views via farthest-point sampling."""
    m = len(view_ids)
    k_eff = max(1, min(int(k), m))
    if m <= k_eff:
        return list(view_ids)
    R = poses_w2c[:, :3, :3].float()
    t = poses_w2c[:, :3, 3].float()
    centers = -torch.einsum("nji,nj->ni", R, t)  # [M, 3]
    chosen_local = [0]
    min_d2 = (centers - centers[0:1]).square().sum(dim=-1)
    min_d2[0] = -1.0
    for _ in range(1, k_eff):
        nxt = int(min_d2.argmax().item())
        chosen_local.append(nxt)
        d2 = (centers - centers[nxt : nxt + 1]).square().sum(dim=-1)
        min_d2 = torch.minimum(min_d2, d2)
        min_d2[nxt] = -1.0
    return [view_ids[i] for i in chosen_local]


@torch.no_grad()
def preserve_adam_after_adc(
    opt: torch.optim.Optimizer,
    old_params: list[torch.nn.Parameter],
    new_params: list[torch.nn.Parameter],
    surv_idx: Tensor,
    n_added: int,
) -> None:
    """Migrate Adam moments cleanly after ADC: slice surviving rows, zero-init children, preserve all other params."""
    replace_map = {old_p: new_p for old_p, new_p in zip(old_params, new_params, strict=True)}
    for group in opt.param_groups:
        group["params"] = [replace_map.get(p, p) for p in group["params"]]

    for old_p, new_p in zip(old_params, new_params, strict=True):
        old_st = opt.state.pop(old_p, None)
        if not old_st:
            continue
        new_st = {}
        for k, v in old_st.items():
            if torch.is_tensor(v) and v.ndim >= 1 and v.size(0) == old_p.size(0):
                idx_d = surv_idx.to(v.device)
                zeros_add = torch.zeros((n_added, *v.shape[1:]), device=v.device, dtype=v.dtype)
                new_st[k] = torch.cat((v[idx_d], zeros_add), dim=0)
            elif torch.is_tensor(v):
                new_st[k] = v.clone()
            else:
                new_st[k] = v
        opt.state[new_p] = new_st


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
    ) -> tuple[Tensor, object, Tensor, Tensor, Tensor, Tensor, Tensor | None]:
        item = images.items[view_idx]
        tgt = item.rgb if full_res else item.rgb_half
        h, w, _ = tgt.shape
        K = field.view_K(images.width, images.height)
        if not full_res:
            sx = float(w) / float(images.width)
            sy = float(h) / float(images.height)
            scale_m = torch.diag(torch.tensor([sx, sy, 1.0], device=tgt.device))
            K = scale_m @ K

        T_w2c = field.view_pose_w2c(view_idx)
        active_idx: Tensor | None = None
        if self.cfg.frustum_cull_latent and field.num_gaussians > 256:
            active_idx, means, quats, log_scales, op_logits, sh_coeffs, moe_aux, gated, _ = (
                field.effective_attributes_for_view(T_w2c, K, w, h)
            )
        else:
            means, quats, log_scales, op_logits, sh_coeffs, moe_aux, gated = field.effective_attributes()

        bg = tgt.mean(dim=(0, 1)) if bg_color is None else bg_color.to(device=tgt.device, dtype=torch.float32)
        sh_deg_use = field.sh_degree if sh_degree_override is None else min(field.sh_degree, max(0, int(sh_degree_override)))
        out = render_gaussians(
            means,
            quats,
            log_scales,
            op_logits,
            sh_coeffs,
            T_w2c,
            K,
            w,
            h,
            sh_degree=sh_deg_use,
            bg_color=bg,
            tile_size=self.cfg.tile_size,
            depth_chunk=self.cfg.depth_chunk,
            track_2d_grad=track_2d_grad,
            backend=self.cfg.backend,
        )
        pred = field.apply_view_exposure(out.rgb, view_idx)
        valid_map = field.view_valid_map(view_idx, h, w) if self.cfg.use_transient_mask else None
        p_loss = photometric_loss(pred, tgt, weight_hw=valid_map)

        mask_reg = (
            0.03 * F.binary_cross_entropy(valid_map.clamp(1e-4, 1.0 - 1e-4), torch.ones_like(valid_map))
            if valid_map is not None
            else p_loss.new_zeros(())
        )
        sparse_reg = (
            self.cfg.sparse_delta_reg * field.delta_attr.abs().mean()
            if (field.use_sparse_delta and field.delta_attr.numel() > 0)
            else p_loss.new_zeros(())
        )
        rest_reg = (
            0.002 * field.base_sh_rest.square().mean()
            if field.base_sh_rest.numel() > 0
            else p_loss.new_zeros(())
        )
        needle_reg = (
            0.002 * F.relu((log_scales.max(dim=-1).values - log_scales.min(dim=-1).values) - math.log(12.0)).square().mean()
            if log_scales.numel() > 0
            else p_loss.new_zeros(())
        )
        exp_reg = (
            0.05 * ((field.exp_gain[view_idx] - 1.0).square().mean() + field.exp_bias[view_idx].square().mean())
            if self.cfg.use_exposure
            else p_loss.new_zeros(())
        )
        loss = p_loss + mask_reg + sparse_reg + rest_reg + needle_reg + exp_reg + self.cfg.moe_aux_weight * moe_aux

        # §10.7 Conditional Negative Floater Suppression: -log(1 - P(floater))
        if include_floater_neg and self.cfg.floater_neg_weight > 0.0 and out.depths_cam.numel() > 0:
            near_thresh = self.cfg.near_plane_guard * float(cal.extent_unit.item() / cal.baseline_unit.item())
            near_thresh = max(0.08, min(0.6, near_thresh))
            op = torch.sigmoid(op_logits.reshape(-1))
            p_near = torch.sigmoid((near_thresh - out.depths_cam) * 18.0)
            near_active = (out.depths_cam > -0.1) & (p_near > 0.05)
            if near_active.any():
                p_floater = (op[near_active] * p_near[near_active]).clamp(0.0, 0.98)
                neg_loss = -torch.log((1.0 - p_floater).clamp_min(1e-4)).mean()
                loss = loss + self.cfg.floater_neg_weight * neg_loss

        return loss, out, pred, gated, sh_coeffs, p_loss.detach(), active_idx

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
    ) -> tuple[Tensor, object, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor | None]:
        dev = field.means.device
        scale = "full" if full_res else "half"
        tgt_b = images.sample_rgb_batch(view_indices, scale, dev)
        h, w = tgt_b.shape[1], tgt_b.shape[2]
        K = field.view_K(images.width, images.height)
        if not full_res:
            sx = float(w) / float(images.width)
            sy = float(h) / float(images.height)
            K = torch.diag(torch.tensor([sx, sy, 1.0], device=dev)) @ K

        T_b = field.view_poses_w2c_batch(view_indices)
        active_idx: Tensor | None = None
        if self.cfg.frustum_cull_latent and field.num_gaussians > 256:
            active_idx, means, quats, log_scales, op_logits, sh_coeffs, moe_aux, gated, _ = (
                field.effective_attributes_for_views(T_b, K, w, h)
            )
        else:
            means, quats, log_scales, op_logits, sh_coeffs, moe_aux, gated = field.effective_attributes()

        bg = tgt_b.mean(dim=(1, 2)) if bg_color is None else bg_color.to(device=dev, dtype=torch.float32)
        sh_deg_use = field.sh_degree if sh_degree_override is None else min(field.sh_degree, max(0, int(sh_degree_override)))
        out_b = render_gaussians_batch(
            means,
            quats,
            log_scales,
            op_logits,
            sh_coeffs,
            T_b,
            K,
            w,
            h,
            sh_degree=sh_deg_use,
            bg_color=bg,
            tile_size=self.cfg.tile_size,
            depth_chunk=self.cfg.depth_chunk,
            track_2d_grad=track_2d_grad,
            backend=self.cfg.backend,
        )
        pred_b = field.apply_views_exposure(out_b.rgb, view_indices)
        valid_maps = field.views_valid_map(view_indices, h, w) if self.cfg.use_transient_mask else None
        p_loss = photometric_loss_batch(pred_b, tgt_b, weight_bhw=valid_maps, reduction="mean")

        mask_reg = (
            0.03 * F.binary_cross_entropy(valid_maps.clamp(1e-4, 1.0 - 1e-4), torch.ones_like(valid_maps))
            if valid_maps is not None
            else p_loss.new_zeros(())
        )
        sparse_reg = (
            self.cfg.sparse_delta_reg * field.delta_attr.abs().mean()
            if (field.use_sparse_delta and field.delta_attr.numel() > 0)
            else p_loss.new_zeros(())
        )
        rest_reg = (
            0.002 * field.base_sh_rest.square().mean()
            if field.base_sh_rest.numel() > 0
            else p_loss.new_zeros(())
        )
        needle_reg = (
            0.002 * F.relu((log_scales.max(dim=-1).values - log_scales.min(dim=-1).values) - math.log(12.0)).square().mean()
            if log_scales.numel() > 0
            else p_loss.new_zeros(())
        )
        if self.cfg.use_exposure:
            idx_t = torch.as_tensor(view_indices, device=dev, dtype=torch.long)
            exp_reg = 0.05 * (
                (field.exp_gain[idx_t] - 1.0).square().mean() + field.exp_bias[idx_t].square().mean()
            )
        else:
            exp_reg = p_loss.new_zeros(())
        loss = p_loss + mask_reg + sparse_reg + rest_reg + needle_reg + exp_reg + self.cfg.moe_aux_weight * moe_aux

        if include_floater_neg and self.cfg.floater_neg_weight > 0.0 and out_b.depths_cam.numel() > 0:
            near_thresh = self.cfg.near_plane_guard * float(cal.extent_unit.item() / cal.baseline_unit.item())
            near_thresh = max(0.08, min(0.6, near_thresh))
            op = torch.sigmoid(op_logits.reshape(-1)).unsqueeze(0).expand_as(out_b.depths_cam)
            p_near = torch.sigmoid((near_thresh - out_b.depths_cam) * 18.0)
            near_active = (out_b.depths_cam > -0.1) & (p_near > 0.05)
            if near_active.any():
                p_floater = (op[near_active] * p_near[near_active]).clamp(0.0, 0.98)
                neg_loss = -torch.log((1.0 - p_floater).clamp_min(1e-4)).mean()
                loss = loss + self.cfg.floater_neg_weight * neg_loss

        return loss, out_b, pred_b, tgt_b, gated, sh_coeffs, p_loss.detach(), active_idx

    @torch.no_grad()
    def _reciprocal_trial_write(
        self,
        field: JSTPLatentGaussianField,
        images,
        train_views: list[int],
        cal: SceneScaleCalibration,
        rng: torch.Generator,
    ) -> tuple[int, int, int]:
        """§6.6 / §6.6.1: targeted reciprocal trial write over high-activity clusters via shared-delta gradient cosine."""
        n = field.num_gaussians
        if n < 32 or len(train_views) < 2:
            return 0, 0, 0
        dev = field.means.device
        ext = max(1.0, float(cal.extent_unit.item() / cal.baseline_unit.item()))

        perm = torch.randperm(len(train_views), generator=rng).tolist()
        va, vb = train_views[perm[0]], train_views[perm[1]]

        def _view_subset_idx(vid: int) -> Tensor:
            item = images.items[vid]
            th, tw, _ = item.rgb_half.shape
            K = torch.diag(
                torch.tensor([float(tw) / images.width, float(th) / images.height, 1.0], device=dev)
            ) @ field.view_K(images.width, images.height)
            if self.cfg.frustum_cull_latent and n > 256:
                act_idx, *_ = field.effective_attributes_for_view(field.view_pose_w2c(vid), K, tw, th)
                return act_idx
            return torch.arange(n, device=dev, dtype=torch.long)

        def _eval_view_photo(vid: int, idx_sub: Tensor) -> float:
            if idx_sub.numel() == 0:
                return 1.0
            item = images.items[vid]
            tgt = item.rgb_half
            th, tw, _ = tgt.shape
            K = torch.diag(
                torch.tensor([float(tw) / images.width, float(th) / images.height, 1.0], device=dev)
            ) @ field.view_K(images.width, images.height)
            means, quats, log_scales, op_logits, sh_coeffs, _, _ = field.effective_attributes_subset(idx_sub)
            out = render_gaussians(
                means,
                quats,
                log_scales,
                op_logits,
                sh_coeffs,
                field.view_pose_w2c(vid),
                K,
                tw,
                th,
                sh_degree=field.sh_degree,
                bg_color=tgt.mean(dim=(0, 1)),
                tile_size=self.cfg.tile_size,
                depth_chunk=self.cfg.depth_chunk,
                backend=self.cfg.backend,
            )
            return float(photometric_loss(field.apply_view_exposure(out.rgb, vid), tgt).item())

        def _grad_write_and_shared(vid: int, idx_sub: Tensor) -> tuple[Tensor, Tensor, Tensor]:
            if idx_sub.numel() == 0:
                return (
                    torch.zeros_like(field.write_V),
                    torch.zeros((0, field.attr_dim), device=dev),
                    torch.zeros(0, dtype=torch.bool, device=dev),
                )
            with torch.enable_grad():
                item = images.items[vid]
                tgt = item.rgb_half
                th, tw, _ = tgt.shape
                K = torch.diag(
                    torch.tensor([float(tw) / images.width, float(th) / images.height, 1.0], device=dev)
                ) @ field.view_K(images.width, images.height).detach()
                m_sub = idx_sub.numel()
                shared, _, _ = field.shared_delta(z_override=field.z_raw[idx_sub])
                total_delta = (shared + field.delta_attr[idx_sub].detach()) if field.use_sparse_delta else shared
                d_scale = total_delta[:, :3].clamp(-2.5, 2.5)
                d_op = total_delta[:, 3:4].clamp(-1.5, 1.5)
                d_sh = total_delta[:, 4:].view(m_sub, field.k_sh, 3)
                base_dc = field.base_sh_dc[idx_sub]
                base_sh = (
                    torch.cat((base_dc, field.base_sh_rest[idx_sub]), dim=1)
                    if field.k_sh > 1
                    else base_dc
                ).detach()
                log_scales = (field.base_log_scales[idx_sub].detach() + d_scale).clamp(-10.0, 4.5)
                opacity_logits = (field.base_opacity_logits[idx_sub].detach() + d_op).clamp(-8.0, 8.0)
                sh_coeffs = base_sh + d_sh

                out = render_gaussians(
                    field.means[idx_sub].detach(),
                    field.quats[idx_sub].detach(),
                    log_scales,
                    opacity_logits,
                    sh_coeffs,
                    field.view_pose_w2c(vid).detach(),
                    K,
                    tw,
                    th,
                    sh_degree=field.sh_degree,
                    bg_color=tgt.mean(dim=(0, 1)),
                    tile_size=self.cfg.tile_size,
                    depth_chunk=self.cfg.depth_chunk,
                    backend=self.cfg.backend,
                )
                l_v = photometric_loss(field.apply_view_exposure(out.rgb, vid), tgt)
                gv, gs = torch.autograd.grad(l_v, [field.write_V, shared], allow_unused=True)
                vis_mask = out.visible_mask.clone()
                if gv is None:
                    gv = torch.zeros_like(field.write_V)
                if gs is None:
                    gs = torch.zeros((m_sub, field.attr_dim), device=dev, dtype=torch.float32)
                return gv.detach(), gs.detach(), vis_mask

        sub_a = _view_subset_idx(va)
        sub_b = _view_subset_idx(vb)
        base_a = _eval_view_photo(va, sub_a)
        base_b = _eval_view_photo(vb, sub_b)
        g_a, g_shared_a, vis_a = _grad_write_and_shared(va, sub_a)
        g_b, g_shared_b, vis_b = _grad_write_and_shared(vb, sub_b)
        if not vis_a.any() or not vis_b.any():
            return 0, 0, 0

        V_orig = field.write_V.data.clone()
        step_lr = 0.015

        field.write_V.data.copy_(V_orig - step_lr * g_a / g_a.norm().clamp_min(1e-6))
        gain_a_on_b = base_b - _eval_view_photo(vb, sub_b)

        field.write_V.data.copy_(V_orig - step_lr * g_b / g_b.norm().clamp_min(1e-6))
        gain_b_on_a = base_a - _eval_view_photo(va, sub_a)

        field.write_V.data.copy_(V_orig)

        loc_a = vis_a.nonzero(as_tuple=False).squeeze(-1)
        loc_b = vis_b.nonzero(as_tuple=False).squeeze(-1)
        if len(loc_a) == 0 or len(loc_b) == 0:
            return 1, 0, 0

        ga_mag = g_shared_a[loc_a].norm(dim=-1)
        gb_mag = g_shared_b[loc_b].norm(dim=-1)
        ka = min(64, len(loc_a))
        kb = min(64, len(loc_b))
        sel_loc_a = loc_a[torch.topk(ga_mag, k=ka).indices]
        sel_loc_b = loc_b[torch.topk(gb_mag, k=kb).indices]
        top_a = sub_a[sel_loc_a]
        top_b = sub_b[sel_loc_b]

        nz_a = g_shared_a[sel_loc_a].norm(dim=-1) > 1e-7
        nz_b = g_shared_b[sel_loc_b].norm(dim=-1) > 1e-7
        fa_g = F.normalize(g_shared_a[sel_loc_a], dim=-1)
        fb_g = F.normalize(g_shared_b[sel_loc_b], dim=-1)
        C = fa_g @ fb_g.t()
        D = torch.cdist(field.means.data[top_a], field.means.data[top_b])
        valid_pair = (D >= 0.08 * ext) & (top_a.unsqueeze(1) != top_b.unsqueeze(0)) & nz_a.unsqueeze(1) & nz_b.unsqueeze(0)

        pulls = 0
        pushes = 0
        k_max = self.cfg.reciprocal_pairs
        if gain_a_on_b > 1e-5 and gain_b_on_a > 1e-5:
            cand = valid_pair & (C > 0.25)
            if cand.any():
                score_c = torch.where(cand, C, torch.full_like(C, -2.0))
                _, flat_idx = torch.topk(score_c.reshape(-1), k=min(k_max, int(cand.sum().item())))
                pos_i = flat_idx // kb
                pos_j = flat_idx % kb
                sel_a = top_a[pos_i]
                sel_b = top_b[pos_j]
                za = F.normalize(field.z_raw.data[sel_a], dim=-1)
                zb = F.normalize(field.z_raw.data[sel_b], dim=-1)
                alpha_pull = min(0.10, 4.0 * min(gain_a_on_b, gain_b_on_a))
                dz = torch.zeros_like(field.z_raw.data)
                cnt_z = torch.zeros((n, 1), device=dev, dtype=field.z_raw.dtype)
                dz.index_add_(0, sel_a, alpha_pull * (zb - za))
                dz.index_add_(0, sel_b, alpha_pull * (za - zb))
                ones = torch.ones((len(sel_a), 1), device=dev, dtype=field.z_raw.dtype)
                cnt_z.index_add_(0, sel_a, ones)
                cnt_z.index_add_(0, sel_b, ones)
                touched = cnt_z.squeeze(-1) > 0
                field.z_raw.data[touched] = F.normalize(
                    F.normalize(field.z_raw.data[touched], dim=-1) + dz[touched] / cnt_z[touched], dim=-1
                )
                pulls = len(sel_a)
        elif gain_a_on_b < -1e-4 and gain_b_on_a < -1e-4:
            z_top_a = F.normalize(field.z_raw.data[top_a], dim=-1)
            z_top_b = F.normalize(field.z_raw.data[top_b], dim=-1)
            Z_sim = z_top_a @ z_top_b.t()
            cand = valid_pair & (C < -0.15) & (Z_sim > 0.45)
            if cand.any():
                score_neg = torch.where(cand, -C * Z_sim, torch.full_like(C, -2.0))
                _, flat_idx = torch.topk(score_neg.reshape(-1), k=min(k_max, int(cand.sum().item())))
                pos_i = flat_idx // kb
                pos_j = flat_idx % kb
                sel_a = top_a[pos_i]
                sel_b = top_b[pos_j]
                za = F.normalize(field.z_raw.data[sel_a], dim=-1)
                zb = F.normalize(field.z_raw.data[sel_b], dim=-1)
                alpha_push = 0.05
                dz = torch.zeros_like(field.z_raw.data)
                cnt_z = torch.zeros((n, 1), device=dev, dtype=field.z_raw.dtype)
                dz.index_add_(0, sel_a, -alpha_push * zb)
                dz.index_add_(0, sel_b, -alpha_push * za)
                ones = torch.ones((len(sel_a), 1), device=dev, dtype=field.z_raw.dtype)
                cnt_z.index_add_(0, sel_a, ones)
                cnt_z.index_add_(0, sel_b, ones)
                touched = cnt_z.squeeze(-1) > 0
                field.z_raw.data[touched] = F.normalize(
                    F.normalize(field.z_raw.data[touched], dim=-1) + dz[touched] / cnt_z[touched], dim=-1
                )
                pushes = len(sel_a)

        return 1, pulls, pushes

    def consolidate(
        self,
        field: JSTPLatentGaussianField,
        images,
        cal: SceneScaleCalibration,
        *,
        admitted_views: list[int],
        anchor_view: int | None = None,
        pose_reg_weight: float = 0.015,
        ckpt_path: Path | None = None,
        block_label: str = "",
        heldout_views_override: list[int] | None = None,
        max_steps_stop: int | None = None,
        freeze_cameras: bool = False,
    ) -> ConsolidationReport:
        """Run joint consolidation on admitted views (holding out holdout_every or override if configured)."""
        dev = images.device
        rng = torch.Generator(device="cpu").manual_seed(self.cfg.seed)

        if heldout_views_override is not None:
            held_set = set(heldout_views_override)
            train_views = [v for v in admitted_views if v not in held_set]
            heldout_views = [v for v in admitted_views if v in held_set]
            if not train_views:
                train_views = list(admitted_views)
                heldout_views = []
        elif self.cfg.holdout_every > 0 and len(admitted_views) >= 4:
            train_views = [v for idx, v in enumerate(admitted_views) if idx % self.cfg.holdout_every != (self.cfg.holdout_every - 1)]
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

        # Build Adam optimizer with named parameter groups for cosine LR & ADC momentum preservation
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
            return make_adam(
                [
                    {"name": "means", "params": [field.means], "lr": 0.0032 * lr_g_scale},
                    {
                        "name": "geom_base",
                        "params": [field.quats, field.base_log_scales],
                        "lr": 0.009 * lr_g_scale,
                    },
                    {"name": "opacity", "params": [field.base_opacity_logits], "lr": 0.025 * lr_g_scale},
                    {"name": "sh_base", "params": [field.base_sh_dc, field.base_sh_rest], "lr": 0.007 * lr_g_scale},
                    {"name": "latent_addr", "params": latent_params, "lr": 0.004 * lr_g_scale},
                    {"name": "write_uv", "params": [field.write_U, field.write_V], "lr": 0.008 * lr_g_scale},
                    *(
                        []
                        if freeze_cameras
                        else [
                            {"name": "cam_pose", "params": [field.cam_rotvec, field.cam_trans], "lr": 0.0008},
                            {"name": "focal", "params": [field.log_focal], "lr": 0.0012},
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

        start_step = 1
        stats = {
            "rigid_lock_events": 0,
            "adc_events": 0,
            "geom_splits": 0,
            "geom_clones": 0,
            "pruned": 0,
            "app_conflict_boosts": 0,
            "reciprocal_trials": 0,
            "reciprocal_mutual_pulls": 0,
            "reciprocal_mutual_pushes": 0,
            "agem_projections": 0,
        }
        history: list[dict] = []
        ema_photo_loss: float | None = None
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
                    stats = dict(ck["stats"])
                    history = list(ck["history"])
                    ema_photo_loss = ck["ema_photo_loss"]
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
        util_samples: list[dict[str, float]] = []

        for step in range(start_step, self.cfg.consolidation_steps + 1):
            t_frac = float(step - 1) / float(max(1, self.cfg.consolidation_steps - 1))
            cos_w = 0.5 * (1.0 + math.cos(math.pi * t_frac))
            for g in opt.param_groups:
                gname = g.get("name")
                if gname == "means":
                    g["lr"] = (0.0004 + (0.0032 - 0.0004) * cos_w) * lr_g_scale
                elif gname == "cam_pose":
                    g["lr"] = 0.0001 + (0.0008 - 0.0001) * cos_w
                elif gname == "focal":
                    g["lr"] = 0.0001 + (0.0012 - 0.0001) * cos_w

            # Quality curriculum: progressive SH + coarse resolution warmup
            if self.cfg.progressive_sh and self.cfg.consolidation_steps >= 80 and field.sh_degree >= 1:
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

            opt.zero_grad(set_to_none=True)
            if b_views >= 2:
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
                )
                runtime_backend = out_b.backend_used
                p_val = float(p_loss_det.item())
                ema_photo_loss = p_val if ema_photo_loss is None else (0.9 * ema_photo_loss + 0.1 * p_val)

                if freeze_cameras:
                    pose_reg = loss.new_zeros(())
                else:
                    b_t = torch.as_tensor(batch_vids, device=dev, dtype=torch.long)
                    pose_reg = pose_reg_weight * (
                        (field.cam_rotvec[b_t] - init_rotvec[b_t]).square().mean()
                        + (field.cam_trans[b_t] - init_trans[b_t]).square().mean()
                    )
                n_eff = field.effective_bundle_count(gated) if gated.numel() > 0 else loss.new_zeros(())
                if p_val <= ema_photo_loss * 1.05:
                    total_loss = loss + 0.002 * (n_eff / float(field.bundle_dim)) + pose_reg
                else:
                    total_loss = loss + pose_reg
                total_loss.backward()
                if (
                    not freeze_cameras
                    and field.log_focal.grad is None
                    and out_b.means2d.grad is not None
                    and out_b.visible_mask.any()
                ):
                    rw, rh = float(tgt_b.size(2)), float(tgt_b.size(1))
                    c_xy = out_b.means2d.new_tensor([rw * 0.5, rh * 0.5])
                    g_lf = (out_b.means2d.grad.detach() * (out_b.means2d.detach() - c_xy))[out_b.visible_mask].sum()
                    if torch.isfinite(g_lf):
                        field.log_focal.grad = g_lf.reshape_as(field.log_focal).to(field.log_focal.dtype)

                if freeze_cameras or (step % 4 != 1):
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

                vis_bv = out_b.visible_mask  # [B, M]
                vis_cnt_m = vis_bv.float().sum(dim=0)  # [M]
                nz_m = vis_cnt_m > 0
                if nz_m.any():
                    vis_global = active_idx[nz_m] if active_idx is not None else nz_m
                    if out_b.means2d.grad is not None and not rigid_locked:
                        diag = math.hypot(float(images.width), float(images.height)) * 0.5
                        m2g_norm = out_b.means2d.grad.detach() * (diag * float(b_views))  # [B, M, 2]
                        m2g_masked = m2g_norm * vis_bv.float().unsqueeze(-1)
                        m2g_vec_sum = m2g_masked.sum(dim=0)  # [M, 2]
                        m2g_abs_sum = m2g_masked.norm(dim=-1).sum(dim=0)  # [M]
                        pos_vec_acc[vis_global] += m2g_vec_sum[nz_m]
                        pos_abs_acc[vis_global] += m2g_abs_sum[nz_m]
                        vis_counts[vis_global] += vis_cnt_m[nz_m]

                    if field.base_sh_dc.grad is not None:
                        shg_vec = field.base_sh_dc.grad.detach().reshape(field.num_gaussians, 3)
                        shg_b = shg_vec[vis_global] * float(b_views)
                        sh_vec_acc[vis_global] += shg_b
                        sh_abs_acc[vis_global] += shg_b.norm(dim=-1)

                pred_eval_t, tgt_eval_t = pred_b, tgt_b
            else:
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
                )
                runtime_backend = out.backend_used
                p_val = float(p_loss_det.item())
                ema_photo_loss = p_val if ema_photo_loss is None else (0.9 * ema_photo_loss + 0.1 * p_val)

                if freeze_cameras:
                    pose_reg = loss.new_zeros(())
                else:
                    pose_reg = pose_reg_weight * (
                        (field.cam_rotvec[vid] - init_rotvec[vid]).square().mean()
                        + (field.cam_trans[vid] - init_trans[vid]).square().mean()
                    )
                n_eff = field.effective_bundle_count(gated) if gated.numel() > 0 else loss.new_zeros(())
                if p_val <= ema_photo_loss * 1.05:
                    total_loss = loss + 0.002 * (n_eff / float(field.bundle_dim)) + pose_reg
                else:
                    total_loss = loss + pose_reg
                total_loss.backward()

                item = images.items[vid]
                tgt_cmp = item.rgb if use_full_res else item.rgb_half
                if (
                    not freeze_cameras
                    and field.log_focal.grad is None
                    and out.means2d.grad is not None
                    and out.visible_mask.any()
                ):
                    rw, rh = float(tgt_cmp.size(1)), float(tgt_cmp.size(0))
                    m2 = out.means2d.detach().reshape(-1, 2)
                    m2_g = out.means2d.grad.detach().reshape(-1, 2)
                    vis_flat = out.visible_mask.reshape(-1)
                    c_xy = m2.new_tensor([rw * 0.5, rh * 0.5])
                    g_lf = (m2_g * (m2 - c_xy))[vis_flat].sum()
                    if torch.isfinite(g_lf):
                        field.log_focal.grad = g_lf.reshape_as(field.log_focal).to(field.log_focal.dtype)
                if freeze_cameras:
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

                vis_local = out.visible_mask
                vis_global = active_idx[vis_local] if active_idx is not None else vis_local

                if out.means2d.grad is not None and not rigid_locked and vis_global.numel() > 0:
                    m2g = out.means2d.grad.detach()
                    if m2g.ndim == 3 and m2g.size(0) == 1:
                        m2g = m2g[0]
                    diag = math.hypot(float(images.width), float(images.height)) * 0.5
                    m2g_norm = m2g * diag
                    pos_vec_acc[vis_global] += m2g_norm[vis_local]
                    pos_abs_acc[vis_global] += m2g_norm[vis_local].norm(dim=-1)
                    vis_counts[vis_global] += 1.0

                if field.base_sh_dc.grad is not None and vis_global.numel() > 0:
                    shg_vec = field.base_sh_dc.grad.detach().reshape(field.num_gaussians, 3)
                    sh_vec_acc[vis_global] += shg_vec[vis_global]
                    sh_abs_acc[vis_global] += shg_vec[vis_global].norm(dim=-1)

                pred_eval_t, tgt_eval_t = pred, tgt_cmp

            if len(train_views) >= 2 and (step % max(1, self.cfg.witness_interval) == 0):
                wit_vid = witness_pool[step % len(witness_pool)]
                if wit_vid != vid:
                    g_new = [None if p.grad is None else p.grad.detach().clone() for p in gauss_params]
                    wit_loss, _, _, _, _, _, _ = self._compute_view_loss(
                        field,
                        images,
                        wit_vid,
                        cal,
                        full_res=False,
                        track_2d_grad=False,
                        include_floater_neg=False,
                    )
                    g_anc = list(torch.autograd.grad(wit_loss, gauss_params, allow_unused=True))

                    dot_before = sum(
                        float((gn * ga).sum().item())
                        for gn, ga in zip(g_new, g_anc)
                        if gn is not None and ga is not None
                    )
                    g_proj = project_non_interfering(g_new, g_anc)
                    if dot_before < 0.0:
                        stats["agem_projections"] += 1
                    for p, gp in zip(gauss_params, g_proj):
                        if gp is not None:
                            p.grad = gp.to(p.dtype)

            if freeze_cameras:
                field.cam_rotvec.grad = None
                field.cam_trans.grad = None
                field.log_focal.grad = None
            else:
                if field.cam_rotvec.grad is not None:
                    field.cam_rotvec.grad[anchor].zero_()
                if field.cam_trans.grad is not None:
                    field.cam_trans.grad[anchor].zero_()

            torch.nn.utils.clip_grad_norm_(field.parameters(), 2.0)
            opt.step()
            if not freeze_cameras:
                with torch.no_grad():
                    field.log_focal.data.clamp_(lf_min, lf_max)

            if step % max(1, self.cfg.reciprocal_interval) == 0:
                trials, pulls, pushes = self._reciprocal_trial_write(field, images, train_views, cal, rng)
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

                ext = float(cal.extent_unit.item() / cal.baseline_unit.item())
                ext = max(ext, 1.0)
                old_per_g = field.per_gaussian_parameters()
                with torch.no_grad():
                    if field.num_gaussians <= 32768:
                        means_tmp, _, log_s, op_log, _, _, _ = field.effective_attributes()
                    else:
                        baked_tmp = field.bake_to_standard_gaussians(chunk_size=32768)
                        means_tmp = baked_tmp["means"]
                        log_s = baked_tmp["log_scales"]
                        op_log = baked_tmp["opacity_logits"]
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

                    need_densify = (avg_pos_abs >= self.cfg.pos_grad_thresh) | (
                        (pos_conflict > self.cfg.app_conflict_thresh) & (avg_pos_abs >= 0.5 * self.cfg.pos_grad_thresh)
                    )
                    split_mask = need_densify & (scales_max > 0.035 * ext)
                    clone_mask = need_densify & (scales_max <= 0.035 * ext)
                    admitted_seq = list(admitted_views)
                    cam_stride = max(1, len(admitted_seq) // 64)
                    cam_cs = []
                    for vid in admitted_seq[::cam_stride]:
                        Tv = field.view_pose_w2c(vid).detach()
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

            if (
                self.cfg.opacity_reset_interval > 0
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
                u_sample = sample_gpu_utilization() if dev.type == "cuda" else {}
                if u_sample:
                    util_samples.append(u_sample)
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
                        "opt_state": opt.state_dict(),
                        "pos_vec_acc": pos_vec_acc.detach().cpu(),
                        "pos_abs_acc": pos_abs_acc.detach().cpu(),
                        "sh_vec_acc": sh_vec_acc.detach().cpu(),
                        "sh_abs_acc": sh_abs_acc.detach().cpu(),
                        "vis_counts": vis_counts.detach().cpu(),
                        "stats": dict(stats),
                        "history": list(history),
                        "ema_photo_loss": ema_photo_loss,
                        "runtime_backend": runtime_backend,
                        "rng_state": rng.get_state(),
                    },
                    ckpt_path,
                )

            if step >= self.cfg.consolidation_steps:
                reached_end = True
            if max_steps_stop is not None and step >= max_steps_stop:
                break

        if reached_end and ckpt_path is not None and ckpt_path.is_file():
            try:
                ckpt_path.unlink()
            except OSError:
                pass

        # Final chunked bake & evaluation
        with torch.no_grad():
            if field.num_gaussians <= 32768:
                means, quats, log_scales, op_logits, sh_coeffs, _, gated = field.effective_attributes()
                n_eff_final = float(field.effective_bundle_count(gated).item())
            else:
                baked_fin = field.bake_to_standard_gaussians(chunk_size=32768)
                means = baked_fin["means"]
                quats = baked_fin["quats"]
                log_scales = baked_fin["log_scales"]
                op_logits = baked_tmp = baked_fin["opacity_logits"]
                sh_coeffs = torch.cat((baked_fin["sh_dc"], baked_fin["sh_rest"]), dim=1) if field.k_sh > 1 else baked_fin["sh_dc"]
                step_sub = max(1, field.num_gaussians // 4096)
                idx_sub = torch.arange(0, field.num_gaussians, step_sub, device=dev, dtype=torch.long)
                _, _, _, _, _, _, gated_sub = field.effective_attributes_subset(idx_sub)
                n_eff_final = float(field.effective_bundle_count(gated_sub).item())
            K_full = field.view_K(images.width, images.height)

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
                for vid in sample_vids:
                    item = images.items[vid]
                    out = render_gaussians(
                        means,
                        quats,
                        log_scales,
                        op_logits,
                        sh_coeffs,
                        field.view_pose_w2c(vid),
                        K_full,
                        images.width,
                        images.height,
                        sh_degree=field.sh_degree,
                        bg_color=item.rgb.mean(dim=(0, 1)),
                        tile_size=self.cfg.tile_size,
                        depth_chunk=self.cfg.depth_chunk,
                        backend=self.cfg.backend,
                    )
                    pred = field.apply_view_exposure(out.rgb, vid)
                    psnrs.append(psnr_from_rgb(pred, item.rgb))
                    alphas.append(float(out.alpha.mean().item()))
                return round(sum(psnrs) / len(psnrs), 2), round(sum(alphas) / len(alphas), 4)

            train_res, mean_alpha = _eval_split(train_views)
            train_psnr = train_res or 0.0
            heldout_psnr, _ = _eval_split(heldout_views)

        # Coarse-to-fine batched frozen-Gaussian camera-frame twist test-time pose alignment on held-out views
        heldout_aligned_psnr = None
        if heldout_views:
            from .geometry import se3_exp

            means_f = means.detach()
            quats_f = quats.detach()
            ls_f = log_scales.detach()
            op_f = op_logits.detach()
            sh_f = sh_coeffs.detach()
            K_f = K_full.detach()
            eval_held = _sample_eval_vids(heldout_views, max_n=16)
            c_eval = len(eval_held)

            h_imgs = images.sample_rgb_batch(eval_held, "half", dev)
            f_imgs = images.sample_rgb_batch(eval_held, "full", dev)
            hh, hw, _ = h_imgs.shape[1], h_imgs.shape[2], h_imgs.shape[3]
            sx_h = float(hw) / float(images.width)
            sy_h = float(hh) / float(images.height)
            Kh = torch.diag(torch.tensor([sx_h, sy_h, 1.0], device=dev)) @ K_f
            bg_half = h_imgs.mean(dim=(1, 2))
            bg_full = f_imgs.mean(dim=(1, 2))
            T_init_b = torch.stack([field.view_pose_w2c(vid).detach() for vid in eval_held], dim=0)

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
                    backend=self.cfg.backend,
                )
                pred_raw_b = field.apply_views_exposure(out_raw_b.rgb, eval_held)
                raw_psnrs = [psnr_from_rgb(pred_raw_b[ci], f_imgs[ci]) for ci in range(c_eval)]

            d_xi = torch.zeros((c_eval, 6), device=dev, dtype=torch.float32, requires_grad=True)
            gain_h = torch.ones((c_eval, 1, 1, 3), device=dev, dtype=torch.float32, requires_grad=self.cfg.use_exposure)
            bias_h = torch.zeros((c_eval, 1, 1, 3), device=dev, dtype=torch.float32, requires_grad=self.cfg.use_exposure)
            params_h = [d_xi, gain_h, bias_h] if self.cfg.use_exposure else [d_xi]

            def _apply_local_exp(rgb_bhwc: Tensor) -> Tensor:
                if not self.cfg.use_exposure:
                    return rgb_bhwc
                return (rgb_bhwc * gain_h.clamp(0.5, 1.8) + bias_h.clamp(-0.35, 0.35)).clamp(0.0, 1.0)

            opt_h1 = torch.optim.Adam(params_h, lr=0.015)
            for _ in range(25):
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

            opt_h2 = torch.optim.Adam(params_h, lr=0.005)
            for _ in range(25):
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
                    backend=self.cfg.backend,
                )
                pred_eval_b = _apply_local_exp(out_eval_b.rgb)
                psnrs_al = [
                    max(raw_psnrs[ci], psnr_from_rgb(pred_eval_b[ci], f_imgs[ci]))
                    for ci in range(c_eval)
                ]
            heldout_aligned_psnr = round(sum(psnrs_al) / len(psnrs_al), 2)

        peak_mb = (
            float(torch.cuda.max_memory_allocated(dev)) / (1024.0 * 1024.0)
            if dev.type == "cuda"
            else 0.0
        )

        util_summary: dict = {}
        if util_samples:
            gpu_vals = [s["gpu_util_pct"] for s in util_samples if "gpu_util_pct" in s]
            mem_vals = [s["mem_util_pct"] for s in util_samples if "mem_util_pct" in s]
            pwr_vals = [s["power_w"] for s in util_samples if "power_w" in s]
            if gpu_vals:
                util_summary["gpu_util_mean_pct"] = round(sum(gpu_vals) / len(gpu_vals), 1)
                util_summary["gpu_util_max_pct"] = round(max(gpu_vals), 1)
            if mem_vals:
                util_summary["mem_util_mean_pct"] = round(sum(mem_vals) / len(mem_vals), 1)
            if pwr_vals:
                util_summary["power_mean_w"] = round(sum(pwr_vals) / len(pwr_vals), 1)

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
        )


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
            baked = field.bake_to_standard_gaussians(chunk_size=32768)
            ply_path = save_standard_ply(out_dir / "scene.ply", baked)
            return rep, ply_path

        dev = images.device
        poses_cpu = {vid: field.view_pose_w2c(vid).detach().cpu() for vid in admitted_views}
        means_cpu = field.means.detach().cpu()
        blocks = partition_scene_blocks(
            means_cpu,
            poses_cpu,
            num_blocks=n_blocks,
            halo_ratio=self.cfg.block_halo_ratio,
        )

        shards_dir = out_dir / "stage3_blocks"
        shards_dir.mkdir(parents=True, exist_ok=True)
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
                        completed[int(rec["block_id"])] = {**rec, "shard": str(sp)}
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
        }
        shard_paths: list[Path] = []
        global_held_set = (
            {v for idx, v in enumerate(admitted_views) if idx % self.cfg.holdout_every == (self.cfg.holdout_every - 1)}
            if (self.cfg.holdout_every > 0 and len(admitted_views) >= 4)
            else set()
        )

        for blk in blocks:
            shard_p = shards_dir / f"block_{blk.block_id:03d}.ply"
            if blk.block_id in completed and shard_p.is_file():
                rec = completed[blk.block_id]
                shard_paths.append(shard_p)
                agg_stats["psnr_sum"] += float(rec.get("train_psnr", 0.0))
                if rec.get("heldout_psnr") is not None:
                    agg_stats["heldout_psnr_list"].append(float(rec["heldout_psnr"]))
                if rec.get("heldout_psnr_pose_aligned") is not None:
                    agg_stats["heldout_aligned_list"].append(float(rec["heldout_psnr_pose_aligned"]))
                agg_stats["alpha_sum"] += float(rec.get("mean_alpha", 1.0))
                agg_stats["neff_sum"] += float(rec.get("n_eff", 1.0))
                agg_stats["peak_vram"] = max(agg_stats["peak_vram"], float(rec.get("peak_vram_mb", 0.0)))
                agg_stats["backend_used"] = str(rec.get("backend_used", agg_stats["backend_used"]))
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
            )

            baked_int = local_field.extract_interior_baked(blk.interior_min, blk.interior_max, chunk_size=32768)
            save_standard_ply(shard_p, baked_int)
            n_int = int(baked_int["means"].size(0))
            shard_paths.append(shard_p)

            agg_stats["rigid_lock_events"] += b_rep.rigid_lock_events
            agg_stats["adc_events"] += b_rep.adc_events
            agg_stats["geom_splits"] += b_rep.geom_splits
            agg_stats["geom_clones"] += b_rep.geom_clones
            agg_stats["pruned"] += b_rep.pruned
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

            del local_field, baked_int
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
        )
        return agg_rep, merged_path
