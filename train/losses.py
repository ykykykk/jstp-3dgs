"""Photometric, surfel-friendly geometric regularization, context-halo concatenation, and 2D-3D track anchor losses."""
import math

import torch
from torch import Tensor
from torch.nn import functional as F

from ..config import JSTP3DGSConfig
from ..core.jstp_priors import (
    SceneScaleCalibration,
    near_camera_floater_penalty,
    needle_aspect_penalty,
)
from .renderer import (
    photometric_loss,
    photometric_loss_batch,
    render_gaussians,
    render_gaussians_batch,
)
from .visibility_carving import (
    MvsDepthBank,
    freespace_ray_penalty_loss,
    mvs_depth_supervision_loss,
    opacity_binary_sharpness_loss,
)


def concat_context_gaussians(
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
    """Append frustum-culled frozen exterior/halo context splats (SH-aligned) after active trainable splats."""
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
            p_cam = torch.einsum("cij,nj->cni", T_b[:, :3, :3].float(), ctx_m.float()) + T_b[:, :3, 3].float().unsqueeze(1)
            z = p_cam[..., 2]
            z_safe = z.clamp_min(0.05)
            u = K_b[:, 0, 0].float().unsqueeze(1) * (p_cam[..., 0] / z_safe) + K_b[:, 0, 2].float().unsqueeze(1)
            v = K_b[:, 1, 1].float().unsqueeze(1) * (p_cam[..., 1] / z_safe) + K_b[:, 1, 2].float().unsqueeze(1)
            in_box = (u >= -margin * width) & (u <= (1.0 + margin) * width) & (v >= -margin * height) & (v <= (1.0 + margin) * height)
            ctx_idx = ((z > 0.05) & ((z < 0.8) | in_box)).any(dim=0).nonzero(as_tuple=False).squeeze(-1)
        if ctx_idx.numel() == 0:
            return means, quats, log_scales, op_logits, sh_coeffs, n_act
        if ctx_idx.numel() < ctx_m.size(0):
            ctx_m, ctx_q, ctx_ls, ctx_op, ctx_sh = ctx_m[ctx_idx], ctx_q[ctx_idx], ctx_ls[ctx_idx], ctx_op[ctx_idx], ctx_sh[ctx_idx]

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


def track_reprojection_anchor_loss(
    field,
    view_indices: list[int],
    track_anchors: dict[int, tuple[Tensor, Tensor]] | None,
    K_full: Tensor,
    *,
    huber_px: float = 2.5,
) -> Tensor:
    """2D-3D geometric track-reprojection loss preventing camera pose drift when --refine-poses is active."""
    dev = K_full.device
    if not track_anchors:
        return K_full.new_zeros(())
    fx = K_full[0, 0].clamp_min(20.0)
    fy = K_full[1, 1].clamp_min(20.0)
    cx = K_full[0, 2]
    cy = K_full[1, 2]
    delta = float(huber_px) / float(fx.detach().item())

    losses: list[Tensor] = []
    for vid in view_indices:
        anc = track_anchors.get(int(vid))
        if anc is None:
            continue
        pts3d_c, obs_px_c = anc
        if pts3d_c.size(0) < 4:
            continue
        pts3d = pts3d_c.to(dev, dtype=torch.float32)
        obs_px = obs_px_c.to(dev, dtype=torch.float32)
        T = field.view_pose_w2c(vid)
        pc = pts3d @ T[:3, :3].t() + T[:3, 3]
        z = pc[:, 2]
        valid = z > 0.05
        if not valid.any():
            continue
        uv_pred = pc[valid, :2] / z[valid].unsqueeze(-1)
        uv_obs = torch.stack(((obs_px[valid, 0] - cx) / fx, (obs_px[valid, 1] - cy) / fy), dim=-1)
        err = (uv_pred - uv_obs).norm(dim=-1)
        huber = torch.where(err <= delta, 0.5 * err * err, delta * (err - 0.5 * delta))
        losses.append(huber.mean())
    if not losses:
        return K_full.new_zeros(())
    return torch.stack(losses).mean()


def _field_radial_coeffs(field, c: int, dev: torch.device) -> Tensor | None:
    """Return [C, 6] radial_coeffs for gsplat when Brown-Conrady k1/k2 distortion is non-zero."""
    dist = getattr(field, "distortion", None)
    if torch.is_tensor(dist) and dist.numel() >= 2:
        k1 = float(dist[0].item())
        k2 = float(dist[1].item())
    else:
        k1 = float(getattr(field, "k1", 0.0) or 0.0)
        k2 = float(getattr(field, "k2", 0.0) or 0.0)
    if abs(k1) < 1e-8 and abs(k2) < 1e-8:
        return None
    rc = torch.zeros((c, 6), device=dev, dtype=torch.float32)
    rc[:, 0] = k1
    rc[:, 1] = k2
    return rc


def _surface_geometry_loss(
    alpha: Tensor,
    normals: Tensor | None,
    normals_from_depth: Tensor | None,
    distort: Tensor | None,
    *,
    dist_weight: float = 0.0,
    normal_weight: float = 0.0,
) -> Tensor:
    """2DGS geometric surface priors: depth distortion (surface compaction) + normal-depth consistency."""
    loss = alpha.new_zeros(())
    if dist_weight > 0.0 and distort is not None:
        d_fin = torch.where(torch.isfinite(distort), distort, torch.zeros_like(distort))
        loss = loss + float(dist_weight) * d_fin.mean()
    if normal_weight > 0.0 and normals is not None and normals_from_depth is not None:
        rn_norm = normals.norm(dim=-1)
        rnd_norm = normals_from_depth.norm(dim=-1)
        valid = (
            (alpha.detach() > 0.25)
            & (rn_norm.detach() > 1e-3)
            & (rnd_norm.detach() > 1e-3)
            & torch.isfinite(rn_norm)
            & torch.isfinite(rnd_norm)
        )
        if valid.any():
            rn_u = normals / rn_norm.unsqueeze(-1).clamp_min(1e-6)
            rnd_u = normals_from_depth.detach() / rnd_norm.detach().unsqueeze(-1).clamp_min(1e-6)
            align_err = (1.0 - (rn_u * rnd_u).sum(dim=-1)).clamp(0.0, 2.0)
            w_n = alpha.detach().clamp(0.0, 1.0) * valid.float()
            loss = loss + float(normal_weight) * ((align_err * w_n).sum() / w_n.sum().clamp_min(1.0))
    return loss


def _regularization_terms(
    cfg: JSTP3DGSConfig,
    field,
    log_scales: Tensor,
    op_logits: Tensor,
    p_loss: Tensor,
    ext_norm: float,
    *,
    exp_reg: Tensor,
    opacity_reg_scale: float = 1.0,
    vis_mask: Tensor | None = None,
    sh_coeffs: Tensor | None = None,
    specular_mask: Tensor | None = None,
) -> Tensor:
    # Sync-free visible-only regularization: invisible out-of-frustum Gaussians receive exact 0.0
    # gradient so Adam's g/|g| normalization never drains their opacity, scale, or SH3 specular colors.
    use_vis = vis_mask is not None and vis_mask.numel() == log_scales.size(0)
    vis_f = vis_mask.to(dtype=log_scales.dtype) if use_vis else None
    vis_cnt = vis_f.sum().clamp_min(1.0) if vis_f is not None else None
    is_2dgs = getattr(cfg, "surface_mode", "3dgs") == "2dgs"

    sh_rest = sh_coeffs[:, 1:, :] if (sh_coeffs is not None and sh_coeffs.ndim == 3 and sh_coeffs.size(1) > 1) else getattr(field, "sh_rest", None)
    if sh_rest is not None and sh_rest.numel() > 0:
        sh_sq = sh_rest.square().mean(dim=(1, 2))
        # Decoupled specular/reflection layer receives 10x lighter SH3 damping so glass/water/metal reflections stay sharp!
        if specular_mask is not None and specular_mask.numel() == sh_sq.size(0):
            w_sh = torch.where(specular_mask.to(sh_sq.device), torch.full_like(sh_sq, 0.0002), torch.full_like(sh_sq, 0.002))
        else:
            w_sh = 0.002
        if vis_f is not None and sh_rest.size(0) == log_scales.size(0):
            rest_reg = (w_sh * sh_sq * vis_f).sum() / vis_cnt
        else:
            rest_reg = (w_sh * sh_sq).mean()
    else:
        rest_reg = p_loss.new_zeros(())

    if log_scales.numel() > 0 and cfg.needle_reg_weight > 0.0:
        ls_f = log_scales.float()
        lim = math.log(max(1.5, float(cfg.needle_aspect_thresh)))
        if is_2dgs:
            # 2DGS tangent disk aspect: |log(s_x) - log(s_y)| only (zero penalty on flat surfel thickness s_z!)
            excess = torch.relu((ls_f[:, 0] - ls_f[:, 1]).abs() - lim)
        else:
            # Surfel-safe 3DGS needle penalty: penalize 1D needles (s_max / s_mid), NEVER flat 2D disks (s_max ≈ s_mid >> s_min)!
            ls_sorted = ls_f.sort(dim=-1).values
            ex_needle = torch.relu((ls_sorted[:, 2] - ls_sorted[:, 1]) - lim)
            ex_flat = torch.relu((ls_sorted[:, 2] - ls_sorted[:, 0]) - math.log(max(32.0, 5.0 * float(cfg.needle_aspect_thresh))))
            excess = ex_needle + 0.5 * ex_flat
        if vis_f is not None:
            needle_reg = float(cfg.needle_reg_weight) * (excess.square() * vis_f).sum() / vis_cnt
        else:
            needle_reg = float(cfg.needle_reg_weight) * excess.square().mean()
    else:
        needle_reg = p_loss.new_zeros(())

    if op_logits.numel() > 0 and cfg.opacity_reg_weight > 0.0 and opacity_reg_scale > 0.0:
        op_s = torch.sigmoid(op_logits.reshape(-1))
        op_mean = (op_s * vis_f).sum() / vis_cnt if vis_f is not None else op_s.mean()
        op_reg = float(cfg.opacity_reg_weight) * float(opacity_reg_scale) * op_mean
    else:
        op_reg = p_loss.new_zeros(())

    if log_scales.numel() > 0 and cfg.scale_reg_weight > 0.0:
        # Giant-only barrier (>0.06 * ext): preserves large flat-surface Gaussians while curbing giant sky/billboard slabs!
        ls_sc = log_scales[:, :2] if is_2dgs else log_scales
        sc_max = torch.exp(ls_sc.clamp(-10.0, 4.5)).max(dim=-1).values
        sc_lim = 0.06 * max(1.0, ext_norm)
        sc_excess = torch.relu(sc_max - sc_lim) / max(1.0, ext_norm)
        sc_mean = (sc_excess * vis_f).sum() / vis_cnt if vis_f is not None else sc_excess.mean()
        scale_reg = float(cfg.scale_reg_weight) * sc_mean
    else:
        scale_reg = p_loss.new_zeros(())

    return p_loss + rest_reg + needle_reg + op_reg + scale_reg + exp_reg


@torch.no_grad()
def _transient_occluder_weights(pred: Tensor, tgt: Tensor, alpha: Tensor) -> Tensor:
    """Unsupervised statistical weight map down-weighting transient/camera-occluder blobs (e.g. drone landing gear).

    Strictly preserves 1.0 weight on coverage holes (alpha <= 0.75) and fine static details, only smoothly damping
    large contiguous high-residual outlier blocks (> median + 4.5*MAD and > 0.22) on already-covered surfaces.
    Supports both [H, W, 3] and [B, H, W, 3].
    """
    single = pred.ndim == 3
    p_b = pred.unsqueeze(0) if single else pred
    t_b = tgt.unsqueeze(0) if single else tgt
    a_b = alpha.unsqueeze(0) if single else alpha
    if int(p_b.size(1)) < 16 or int(p_b.size(2)) < 16 or int(p_b.size(0)) == 0:
        ones = torch.ones_like(a_b)
        return ones[0] if single else ones
    l1 = (p_b.detach().float() - t_b.detach().float()).abs().mean(dim=-1)  # [B, H, W]
    # 15x15 smoothed patch residual isolates macroscopic occluders (landing gear, moving cars) from sharp 1-3px edges
    blk = F.avg_pool2d(l1.unsqueeze(1), kernel_size=15, stride=1, padding=7).squeeze(1)
    b = blk.size(0)
    flat = blk.reshape(b, -1)
    # Fast strided quantile on large crops (>128k px) keeps GPU cost < 0.2ms
    if flat.size(1) > 65536:
        sub = flat[:, :: max(1, flat.size(1) // 32768)]
    else:
        sub = flat
    med = sub.median(dim=1).values  # [B]
    mad = (sub - med.unsqueeze(1)).abs().median(dim=1).values  # [B]
    # Cap thr <= 0.28 so even when a macroscopic occluder (e.g. drone landing gear) fills >50% of a 1:1 crop tile,
    # its 15x15 smoothed residual still gets cleanly downweighted instead of pulling up the tile median!
    thr = (med + 4.5 * mad).clamp(min=0.18, max=0.28).view(b, 1, 1)
    excess = (blk - thr).clamp_min(0.0)
    w_raw = (1.0 / (1.0 + (excess / 0.10).square())).clamp_min(0.02)
    w = torch.where(a_b.detach() > 0.75, w_raw, torch.ones_like(w_raw))
    return w[0] if single else w


def compute_view_loss(
    cfg: JSTP3DGSConfig,
    field,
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
    need_depth: bool = False,
    dist_weight: float = 0.0,
    normal_weight: float = 0.0,
    crop_box: tuple[int, int, int, int] | None = None,
    transient_robust: bool = False,
    mvs_depth_bank: MvsDepthBank | None = None,
    mvs_depth_weight: float = 0.0,
    freespace_weight: float = 0.0,
    opacity_binary_weight: float = 0.0,
    specular_mask: Tensor | None = None,
) -> tuple[Tensor, object, Tensor, Tensor, Tensor, Tensor | None]:
    dev = field.means.device
    K = field.view_K(images.width, images.height)
    if crop_box is not None:
        x0, y0, cw, ch = crop_box
        tgt = images.get_rgb_crop(view_idx, x0, y0, cw, ch, dev)
        h, w, _ = tgt.shape
        K = K.clone()
        K[0, 2] = K[0, 2] - float(x0)
        K[1, 2] = K[1, 2] - float(y0)
    else:
        tgt = images.get_rgb(view_idx, "full" if full_res else "half", dev)
        h, w, _ = tgt.shape
        if not full_res:
            K = torch.diag(torch.tensor([float(w) / float(images.width), float(h) / float(images.height), 1.0], device=dev)) @ K
    T_w2c = field.view_pose_w2c(view_idx)

    # Fetch verified MVS depth for this view/crop if available (strictly nearest-neighbor at edges)
    mvs_sample = (
        mvs_depth_bank.sample_for_render(view_idx, out_w=w, out_h=h, crop_box=crop_box, device=dev)
        if (mvs_depth_bank is not None and (float(mvs_depth_weight) > 0.0 or float(freespace_weight) > 0.0))
        else None
    )
    d_mvs = mvs_sample[0] if mvs_sample is not None else None
    v_mvs = mvs_sample[1] if mvs_sample is not None else None

    sh_deg_use = field.sh_degree if sh_degree_override is None else min(field.sh_degree, max(0, int(sh_degree_override)))
    active_idx, means, quats, log_scales, op_logits, sh_coeffs = field.render_attributes_for_views(
        T_w2c, K, w, h, sh_degree_override=sh_deg_use
    )
    bg = tgt.mean(dim=(0, 1)) if bg_color is None else bg_color.to(device=dev, dtype=torch.float32)
    r_means, r_quats, r_ls, r_op, r_sh, n_act = concat_context_gaussians(
        means, quats, log_scales, op_logits, sh_coeffs, context_gaussians, T_w2c=T_w2c, K=K, width=w, height=h
    )
    surf_mode = getattr(cfg, "surface_mode", "3dgs")
    want_depth_sup = d_mvs is not None and float(mvs_depth_weight) > 0.0
    want_geom = bool(need_depth or want_depth_sup or dist_weight > 0.0 or normal_weight > 0.0)
    out = render_gaussians(
        r_means, r_quats, r_ls, r_op, r_sh, T_w2c, K, w, h,
        sh_degree=sh_deg_use, bg_color=bg, tile_size=cfg.tile_size, depth_chunk=cfg.depth_chunk,
        track_2d_grad=track_2d_grad, need_depth=want_geom, backend=cfg.backend,
        surface_mode=surf_mode, packed=bool(getattr(cfg, "packed_gsplat", True)),
        absgrad=True, antialiased=bool(getattr(cfg, "antialiased", True)),
        expected_depth=True, distloss=(dist_weight > 0.0), depth_mode="median",
        radial_coeffs=_field_radial_coeffs(field, 1, dev) if surf_mode != "2dgs" else None,
    )
    pred = field.apply_view_exposure(out.rgb, view_idx)
    w_rob = _transient_occluder_weights(pred, tgt, out.alpha) if transient_robust else None
    valid_b = images.get_valid_mask(w, h, crop_box=crop_box, device=dev) if hasattr(images, "get_valid_mask") else None
    if valid_b is not None:
        w_rob = valid_b.float() if w_rob is None else (w_rob * valid_b.float())
    p_loss = photometric_loss(pred, tgt, weight_hw=w_rob)
    exp_reg = (
        0.005 * ((field.exp_gain[view_idx] - 1.0).square().mean() + field.exp_bias[view_idx].square().mean())
        if field.use_exposure
        else p_loss.new_zeros(())
    )
    ext_norm = max(1.0, float(cal.extent_unit.item() / cal.baseline_unit.item()) if ext_val is None else float(ext_val))
    vis_act = out.visible_mask[:n_act]
    spec_act = (
        (specular_mask[active_idx] if active_idx is not None else specular_mask)
        if (specular_mask is not None and int(specular_mask.numel()) == int(field.num_gaussians))
        else None
    )
    loss = _regularization_terms(
        cfg, field, log_scales, op_logits, p_loss, ext_norm,
        exp_reg=exp_reg, opacity_reg_scale=opacity_reg_scale, vis_mask=vis_act, sh_coeffs=sh_coeffs,
        specular_mask=spec_act,
    )
    if float(opacity_binary_weight) > 0.0:
        op_bin_vis = (vis_act & (~spec_act.to(vis_act.device))) if spec_act is not None else vis_act
        loss = loss + opacity_binary_sharpness_loss(op_logits, vis_mask=op_bin_vis, weight=opacity_binary_weight)
    if want_depth_sup:
        pred_d = out.median_depth if (surf_mode == "2dgs" and out.median_depth is not None) else out.depth
        loss = loss + mvs_depth_supervision_loss(pred_d, out.alpha, d_mvs, v_mvs, weight=mvs_depth_weight)
    if d_mvs is not None and float(freespace_weight) > 0.0:
        loss = loss + freespace_ray_penalty_loss(
            means, op_logits, T_w2c, K, w, h, d_mvs, v_mvs, weight=freespace_weight
        )
    if dist_weight > 0.0 or normal_weight > 0.0:
        loss = loss + _surface_geometry_loss(
            out.alpha, out.normals, out.normals_from_depth, out.distort,
            dist_weight=dist_weight, normal_weight=normal_weight,
        )
    if include_floater_neg and cfg.floater_neg_weight > 0.0 and out.depths_cam.numel() > 0:
        near_thresh = max(0.08, min(0.6, cfg.near_plane_guard * ext_norm))
        loss = loss + float(cfg.floater_neg_weight) * near_camera_floater_penalty(
            out.depths_cam[:n_act], vis_act, torch.sigmoid(op_logits.reshape(-1)), near_radius=near_thresh
        )
    return loss, out, pred, tgt, p_loss.detach(), active_idx


def compute_batch_loss(
    cfg: JSTP3DGSConfig,
    field,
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
    need_depth: bool = False,
    dist_weight: float = 0.0,
    normal_weight: float = 0.0,
    transient_robust: bool = False,
    mvs_depth_bank: MvsDepthBank | None = None,
    mvs_depth_weight: float = 0.0,
    freespace_weight: float = 0.0,
    opacity_binary_weight: float = 0.0,
    specular_mask: Tensor | None = None,
) -> tuple[Tensor, object, Tensor, Tensor, Tensor, Tensor | None]:
    dev = field.means.device
    tgt_b = images.sample_rgb_batch(view_indices, "full" if full_res else "half", dev)
    h, w = tgt_b.shape[1], tgt_b.shape[2]
    K = field.view_K(images.width, images.height)
    if not full_res:
        K = torch.diag(torch.tensor([float(w) / float(images.width), float(h) / float(images.height), 1.0], device=dev)) @ K
    T_b = field.view_poses_w2c_batch(view_indices)

    mvs_samples = (
        [mvs_depth_bank.sample_for_render(v, out_w=w, out_h=h, device=dev) for v in view_indices]
        if (mvs_depth_bank is not None and (float(mvs_depth_weight) > 0.0 or float(freespace_weight) > 0.0))
        else None
    )
    any_mvs = mvs_samples is not None and any(s is not None for s in mvs_samples)

    sh_deg_use = field.sh_degree if sh_degree_override is None else min(field.sh_degree, max(0, int(sh_degree_override)))
    active_idx, means, quats, log_scales, op_logits, sh_coeffs = field.render_attributes_for_views(
        T_b, K, w, h, sh_degree_override=sh_deg_use
    )
    bg = tgt_b.mean(dim=(1, 2)) if bg_color is None else bg_color.to(device=dev, dtype=torch.float32)
    r_means, r_quats, r_ls, r_op, r_sh, n_act = concat_context_gaussians(
        means, quats, log_scales, op_logits, sh_coeffs, context_gaussians, T_w2c=T_b, K=K, width=w, height=h
    )
    surf_mode = getattr(cfg, "surface_mode", "3dgs")
    want_depth_sup = any_mvs and float(mvs_depth_weight) > 0.0
    want_geom = bool(need_depth or want_depth_sup or dist_weight > 0.0 or normal_weight > 0.0)
    out_b = render_gaussians_batch(
        r_means, r_quats, r_ls, r_op, r_sh, T_b, K, w, h,
        sh_degree=sh_deg_use, bg_color=bg, tile_size=cfg.tile_size, depth_chunk=cfg.depth_chunk,
        track_2d_grad=track_2d_grad, need_depth=want_geom, backend=cfg.backend,
        surface_mode=surf_mode, packed=bool(getattr(cfg, "packed_gsplat", True)),
        absgrad=True, antialiased=bool(getattr(cfg, "antialiased", True)),
        expected_depth=True, distloss=(dist_weight > 0.0), depth_mode="median",
        radial_coeffs=_field_radial_coeffs(field, len(view_indices), dev) if surf_mode != "2dgs" else None,
    )
    pred_b = field.apply_views_exposure(out_b.rgb, view_indices)
    w_rob_b = _transient_occluder_weights(pred_b, tgt_b, out_b.alpha) if transient_robust else None
    valid_b = images.get_valid_mask(w, h, device=dev) if hasattr(images, "get_valid_mask") else None
    if valid_b is not None:
        vb_f = valid_b.float().unsqueeze(0).expand(len(view_indices), h, w)
        w_rob_b = vb_f if w_rob_b is None else (w_rob_b * vb_f)
    p_loss = photometric_loss_batch(pred_b, tgt_b, weight_bhw=w_rob_b, reduction="mean")
    if field.use_exposure:
        idx_t = torch.as_tensor(view_indices, device=dev, dtype=torch.long)
        exp_reg = 0.005 * ((field.exp_gain[idx_t] - 1.0).square().mean() + field.exp_bias[idx_t].square().mean())
    else:
        exp_reg = p_loss.new_zeros(())
    ext_norm = max(1.0, float(cal.extent_unit.item() / cal.baseline_unit.item()) if ext_val is None else float(ext_val))
    vis_act_b = out_b.visible_mask[:, :n_act].any(dim=0)
    spec_act_b = (
        (specular_mask[active_idx] if active_idx is not None else specular_mask)
        if (specular_mask is not None and int(specular_mask.numel()) == int(field.num_gaussians))
        else None
    )
    loss = _regularization_terms(
        cfg, field, log_scales, op_logits, p_loss, ext_norm,
        exp_reg=exp_reg, opacity_reg_scale=opacity_reg_scale, vis_mask=vis_act_b, sh_coeffs=sh_coeffs,
        specular_mask=spec_act_b,
    )
    if float(opacity_binary_weight) > 0.0:
        op_bin_vis_b = (vis_act_b & (~spec_act_b.to(vis_act_b.device))) if spec_act_b is not None else vis_act_b
        loss = loss + opacity_binary_sharpness_loss(op_logits, vis_mask=op_bin_vis_b, weight=opacity_binary_weight)
    if any_mvs and mvs_samples is not None:
        d_losses, fs_losses = [], []
        pred_d_b = out_b.median_depth if (surf_mode == "2dgs" and out_b.median_depth is not None) else out_b.depth
        for bi, samp in enumerate(mvs_samples):
            if samp is None:
                continue
            dm_i, vm_i = samp
            if want_depth_sup and pred_d_b is not None:
                d_losses.append(mvs_depth_supervision_loss(pred_d_b[bi], out_b.alpha[bi], dm_i, vm_i, weight=mvs_depth_weight))
            if float(freespace_weight) > 0.0:
                fs_losses.append(freespace_ray_penalty_loss(means, op_logits, T_b[bi], K, w, h, dm_i, vm_i, weight=freespace_weight))
        if d_losses:
            loss = loss + torch.stack(d_losses).mean()
        if fs_losses:
            loss = loss + torch.stack(fs_losses).mean()
    if dist_weight > 0.0 or normal_weight > 0.0:
        loss = loss + _surface_geometry_loss(
            out_b.alpha, out_b.normals, out_b.normals_from_depth, out_b.distort,
            dist_weight=dist_weight, normal_weight=normal_weight,
        )
    if include_floater_neg and cfg.floater_neg_weight > 0.0 and out_b.depths_cam.numel() > 0:
        near_thresh = max(0.08, min(0.6, cfg.near_plane_guard * ext_norm))
        op = torch.sigmoid(op_logits.reshape(-1)).unsqueeze(0).expand(out_b.depths_cam.size(0), n_act)
        loss = loss + float(cfg.floater_neg_weight) * near_camera_floater_penalty(
            out_b.depths_cam[:, :n_act], out_b.visible_mask[:, :n_act], op, near_radius=near_thresh
        )
    return loss, out_b, pred_b, tgt_b, p_loss.detach(), active_idx
