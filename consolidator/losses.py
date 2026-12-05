"""Sync-free photometric/geometric losses, witness selection, and reciprocal trial write for JointConsolidator."""
import math

import torch
from torch import Tensor
from torch.nn import functional as F

from ..config import JSTP3DGSConfig
from ..latent_field import JSTPLatentGaussianField
from ..renderer import (
    photometric_loss,
    photometric_loss_batch,
    render_gaussians,
    render_gaussians_batch,
)
from ..v9_primitives import SceneScaleCalibration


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


def _regularization_terms(
    cfg: JSTP3DGSConfig,
    field: JSTPLatentGaussianField,
    log_scales: Tensor,
    op_logits: Tensor,
    valid_map: Tensor | None,
    p_loss: Tensor,
    ext_norm: float,
    *,
    exp_reg: Tensor,
    moe_aux: Tensor,
    opacity_reg_scale: float = 1.0,
) -> Tensor:
    mask_reg = (
        0.03 * F.binary_cross_entropy(valid_map.clamp(1e-4, 1.0 - 1e-4), torch.ones_like(valid_map))
        if valid_map is not None
        else p_loss.new_zeros(())
    )
    sparse_reg = (
        cfg.sparse_delta_reg * field.delta_attr.abs().mean()
        if (field.use_sparse_delta and field.delta_attr.numel() > 0)
        else p_loss.new_zeros(())
    )
    rest_reg = (
        0.002 * field.base_sh_rest.square().mean()
        if field.base_sh_rest.numel() > 0
        else p_loss.new_zeros(())
    )
    needle_reg = (
        float(cfg.needle_reg_weight)
        * F.relu(
            (log_scales.max(dim=-1).values - log_scales.min(dim=-1).values)
            - math.log(max(1.5, float(cfg.needle_aspect_thresh)))
        )
        .square()
        .mean()
        if (log_scales.numel() > 0 and cfg.needle_reg_weight > 0.0)
        else p_loss.new_zeros(())
    )
    op_reg = (
        float(cfg.opacity_reg_weight) * float(opacity_reg_scale) * torch.sigmoid(op_logits.reshape(-1)).mean()
        if (op_logits.numel() > 0 and cfg.opacity_reg_weight > 0.0 and opacity_reg_scale > 0.0)
        else p_loss.new_zeros(())
    )
    scale_reg = (
        float(cfg.scale_reg_weight) * (torch.exp(log_scales.clamp(-10.0, 4.5)).mean() / max(1.0, ext_norm))
        if (log_scales.numel() > 0 and cfg.scale_reg_weight > 0.0)
        else p_loss.new_zeros(())
    )
    return p_loss + mask_reg + sparse_reg + rest_reg + needle_reg + op_reg + scale_reg + exp_reg + cfg.moe_aux_weight * moe_aux


def _floater_suppression_loss(d_cam: Tensor, vis_mask: Tensor, op: Tensor, near_thresh: float) -> Tensor:
    """Sync-free floater penalty ignoring culled or non-finite depth slots."""
    vis_m = vis_mask & torch.isfinite(d_cam)
    d_safe = torch.where(vis_m, d_cam, torch.full_like(d_cam, 1e4))
    p_near = torch.sigmoid((near_thresh - d_safe) * 18.0)
    near_w = (vis_m & (d_safe > -0.1) & (p_near > 0.05)).to(op.dtype)
    p_floater = (op * p_near).clamp(0.0, 0.98)
    return -torch.log((1.0 - p_floater * near_w).clamp_min(1e-4)).sum() / near_w.sum().clamp_min(1.0)


def _concat_context_gaussians(
    means: Tensor,
    quats: Tensor,
    log_scales: Tensor,
    op_logits: Tensor,
    sh_coeffs: Tensor,
    context_gaussians: dict[str, Tensor] | None,
    *,
    T_w2c: Tensor | None = None,
    K: Tensor | None = None,
    width: int = 0,
    height: int = 0,
    margin: float = 0.35,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, int]:
    """Append frustum-culled frozen exterior context splats (SH-aligned) after active trainable splats."""
    n_act = int(means.size(0))
    if context_gaussians is None or context_gaussians["means"].size(0) == 0:
        return means, quats, log_scales, op_logits, sh_coeffs, n_act
    ctx_m = context_gaussians["means"].detach()
    ctx_q = context_gaussians["quats"].detach()
    ctx_ls = context_gaussians["log_scales"].detach()
    ctx_op = context_gaussians["opacity_logits"].detach()
    ctx_sh = context_gaussians["sh_coeffs"].detach()
    if T_w2c is not None and K is not None and width > 0 and height > 0:
        with torch.no_grad():
            T_b = T_w2c.unsqueeze(0) if T_w2c.ndim == 2 else T_w2c
            c = T_b.size(0)
            K_b = K.unsqueeze(0).expand(c, 3, 3) if K.ndim == 2 else K
            R = T_b[:, :3, :3].float()
            t = T_b[:, :3, 3].float()
            p_cam = torch.einsum("cij,nj->cni", R, ctx_m.float()) + t.unsqueeze(1)
            z_all = p_cam[..., 2]
            z_safe = z_all.clamp_min(0.05)
            fx = K_b[:, 0, 0].float().unsqueeze(1)
            fy = K_b[:, 1, 1].float().unsqueeze(1)
            cx = K_b[:, 0, 2].float().unsqueeze(1)
            cy = K_b[:, 1, 2].float().unsqueeze(1)
            u = fx * (p_cam[..., 0] / z_safe) + cx
            v = fy * (p_cam[..., 1] / z_safe) + cy
            near_keep = z_all < 0.8
            in_box = (
                (u >= -margin * float(width))
                & (u <= (1.0 + margin) * float(width))
                & (v >= -margin * float(height))
                & (v <= (1.0 + margin) * float(height))
            )
            union_mask = ((z_all > 0.05) & (near_keep | in_box)).any(dim=0)
            ctx_idx = union_mask.nonzero(as_tuple=False).squeeze(-1)
        if ctx_idx.numel() == 0:
            return means, quats, log_scales, op_logits, sh_coeffs, n_act
        if ctx_idx.numel() < ctx_m.size(0):
            ctx_m = ctx_m[ctx_idx]
            ctx_q = ctx_q[ctx_idx]
            ctx_ls = ctx_ls[ctx_idx]
            ctx_op = ctx_op[ctx_idx]
            ctx_sh = ctx_sh[ctx_idx]

    k_sh = int(sh_coeffs.size(1))
    if ctx_sh.size(1) > k_sh:
        ctx_sh = ctx_sh[:, :k_sh, :]
    elif ctx_sh.size(1) < k_sh:
        pad = torch.zeros((ctx_sh.size(0), k_sh - ctx_sh.size(1), 3), device=ctx_sh.device, dtype=ctx_sh.dtype)
        ctx_sh = torch.cat((ctx_sh, pad), dim=1)
    return (
        torch.cat((means, ctx_m), dim=0),
        torch.cat((quats, ctx_q), dim=0),
        torch.cat((log_scales, ctx_ls), dim=0),
        torch.cat((op_logits, ctx_op), dim=0),
        torch.cat((sh_coeffs, ctx_sh), dim=0),
        n_act,
    )


def compute_view_loss(
    cfg: JSTP3DGSConfig,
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
    if cfg.frustum_cull_latent and field.num_gaussians > 256:
        active_idx, means, quats, log_scales, op_logits, sh_coeffs, moe_aux, gated, _ = (
            field.effective_attributes_for_view(T_w2c, K, w, h)
        )
    else:
        means, quats, log_scales, op_logits, sh_coeffs, moe_aux, gated = field.effective_attributes()

    bg = tgt.mean(dim=(0, 1)) if bg_color is None else bg_color.to(device=tgt.device, dtype=torch.float32)
    sh_deg_use = field.sh_degree if sh_degree_override is None else min(field.sh_degree, max(0, int(sh_degree_override)))
    r_means, r_quats, r_ls, r_op, r_sh, n_act = _concat_context_gaussians(
        means, quats, log_scales, op_logits, sh_coeffs, context_gaussians,
        T_w2c=T_w2c, K=K, width=w, height=h,
    )
    out = render_gaussians(
        r_means,
        r_quats,
        r_ls,
        r_op,
        r_sh,
        T_w2c,
        K,
        w,
        h,
        sh_degree=sh_deg_use,
        bg_color=bg,
        tile_size=cfg.tile_size,
        depth_chunk=cfg.depth_chunk,
        track_2d_grad=track_2d_grad,
        need_depth=need_depth,
        backend=cfg.backend,
    )
    pred = field.apply_view_exposure(out.rgb, view_idx)
    valid_map = field.view_valid_map(view_idx, h, w) if cfg.use_transient_mask else None
    p_loss = photometric_loss(pred, tgt, weight_hw=valid_map)

    exp_reg = (
        0.05 * ((field.exp_gain[view_idx] - 1.0).square().mean() + field.exp_bias[view_idx].square().mean())
        if cfg.use_exposure
        else p_loss.new_zeros(())
    )
    ext_norm = max(1.0, float(cal.extent_unit.item() / cal.baseline_unit.item()) if ext_val is None else float(ext_val))
    loss = _regularization_terms(
        cfg,
        field,
        log_scales,
        op_logits,
        valid_map,
        p_loss,
        ext_norm,
        exp_reg=exp_reg,
        moe_aux=moe_aux,
        opacity_reg_scale=opacity_reg_scale,
    )

    # §10.7 Sync-free Conditional Negative Floater Suppression: -log(1 - P(floater))
    if include_floater_neg and cfg.floater_neg_weight > 0.0 and out.depths_cam.numel() > 0:
        near_thresh = max(0.08, min(0.6, cfg.near_plane_guard * ext_norm))
        op = torch.sigmoid(op_logits.reshape(-1))
        neg_loss = _floater_suppression_loss(out.depths_cam[:n_act], out.visible_mask[:n_act], op, near_thresh)
        loss = loss + cfg.floater_neg_weight * neg_loss

    return loss, out, pred, gated, sh_coeffs, p_loss.detach(), active_idx


def compute_batch_loss(
    cfg: JSTP3DGSConfig,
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
    if cfg.frustum_cull_latent and field.num_gaussians > 256:
        active_idx, means, quats, log_scales, op_logits, sh_coeffs, moe_aux, gated, _ = (
            field.effective_attributes_for_views(T_b, K, w, h)
        )
    else:
        means, quats, log_scales, op_logits, sh_coeffs, moe_aux, gated = field.effective_attributes()

    bg = tgt_b.mean(dim=(1, 2)) if bg_color is None else bg_color.to(device=dev, dtype=torch.float32)
    sh_deg_use = field.sh_degree if sh_degree_override is None else min(field.sh_degree, max(0, int(sh_degree_override)))
    r_means, r_quats, r_ls, r_op, r_sh, n_act = _concat_context_gaussians(
        means, quats, log_scales, op_logits, sh_coeffs, context_gaussians,
        T_w2c=T_b, K=K, width=w, height=h,
    )
    out_b = render_gaussians_batch(
        r_means,
        r_quats,
        r_ls,
        r_op,
        r_sh,
        T_b,
        K,
        w,
        h,
        sh_degree=sh_deg_use,
        bg_color=bg,
        tile_size=cfg.tile_size,
        depth_chunk=cfg.depth_chunk,
        track_2d_grad=track_2d_grad,
        need_depth=need_depth,
        backend=cfg.backend,
    )
    pred_b = field.apply_views_exposure(out_b.rgb, view_indices)
    valid_maps = field.views_valid_map(view_indices, h, w) if cfg.use_transient_mask else None
    p_loss = photometric_loss_batch(pred_b, tgt_b, weight_bhw=valid_maps, reduction="mean")

    if cfg.use_exposure:
        idx_t = torch.as_tensor(view_indices, device=dev, dtype=torch.long)
        exp_reg = 0.05 * ((field.exp_gain[idx_t] - 1.0).square().mean() + field.exp_bias[idx_t].square().mean())
    else:
        exp_reg = p_loss.new_zeros(())

    ext_norm = max(1.0, float(cal.extent_unit.item() / cal.baseline_unit.item()) if ext_val is None else float(ext_val))
    loss = _regularization_terms(
        cfg,
        field,
        log_scales,
        op_logits,
        valid_maps,
        p_loss,
        ext_norm,
        exp_reg=exp_reg,
        moe_aux=moe_aux,
        opacity_reg_scale=opacity_reg_scale,
    )

    if include_floater_neg and cfg.floater_neg_weight > 0.0 and out_b.depths_cam.numel() > 0:
        near_thresh = max(0.08, min(0.6, cfg.near_plane_guard * ext_norm))
        op = torch.sigmoid(op_logits.reshape(-1)).unsqueeze(0).expand(out_b.depths_cam.size(0), n_act)
        neg_loss = _floater_suppression_loss(out_b.depths_cam[:, :n_act], out_b.visible_mask[:, :n_act], op, near_thresh)
        loss = loss + cfg.floater_neg_weight * neg_loss

    return loss, out_b, pred_b, tgt_b, gated, sh_coeffs, p_loss.detach(), active_idx


@torch.no_grad()
def reciprocal_trial_write(
    cfg: JSTP3DGSConfig,
    field: JSTPLatentGaussianField,
    images,
    train_views: list[int],
    cal: SceneScaleCalibration,
    rng: torch.Generator,
    *,
    context_gaussians: dict[str, Tensor] | None = None,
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
        if cfg.frustum_cull_latent and n > 256:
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
        T_v = field.view_pose_w2c(vid)
        means, quats, log_scales, op_logits, sh_coeffs, _, _ = field.effective_attributes_subset(idx_sub)
        r_m, r_q, r_ls, r_op, r_sh, _ = _concat_context_gaussians(
            means, quats, log_scales, op_logits, sh_coeffs, context_gaussians,
            T_w2c=T_v, K=K, width=tw, height=th,
        )
        out = render_gaussians(
            r_m,
            r_q,
            r_ls,
            r_op,
            r_sh,
            T_v,
            K,
            tw,
            th,
            sh_degree=field.sh_degree,
            bg_color=tgt.mean(dim=(0, 1)),
            tile_size=cfg.tile_size,
            depth_chunk=cfg.depth_chunk,
            need_depth=False,
            backend=cfg.backend,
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
            T_v = field.view_pose_w2c(vid).detach()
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

            r_m, r_q, r_ls, r_op, r_sh, n_act = _concat_context_gaussians(
                field.means[idx_sub].detach(),
                field.quats[idx_sub].detach(),
                log_scales,
                opacity_logits,
                sh_coeffs,
                context_gaussians,
                T_w2c=T_v,
                K=K,
                width=tw,
                height=th,
            )
            out = render_gaussians(
                r_m,
                r_q,
                r_ls,
                r_op,
                r_sh,
                T_v,
                K,
                tw,
                th,
                sh_degree=field.sh_degree,
                bg_color=tgt.mean(dim=(0, 1)),
                tile_size=cfg.tile_size,
                depth_chunk=cfg.depth_chunk,
                need_depth=False,
                backend=cfg.backend,
            )
            l_v = photometric_loss(field.apply_view_exposure(out.rgb, vid), tgt)
            gv, gs = torch.autograd.grad(l_v, [field.write_V, shared], allow_unused=True)
            vis_mask = out.visible_mask[:n_act].clone()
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
    k_max = cfg.reciprocal_pairs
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
