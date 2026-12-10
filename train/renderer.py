"""Dual-backend differentiable 2DGS/3DGS rasterizer (CUDA gsplat fast path + torch_tile fallback) & SSIM."""
import importlib.metadata
import importlib.util
import math
import os
import shutil
import sys
import warnings

import torch
from torch import Tensor
from torch.nn import functional as F

from .renderer_torch import (
    C0,
    C1,
    C2,
    C3,
    BatchRenderOutput,
    RenderOutput,
    _composite_tile_group,
    _render_torch_tile,
    eval_sh,
)


_GSPLAT_IMPORT_OK: bool | None = None
_GSPLAT_FALLBACK_WARNED: bool = False


def _gsplat_available(device: torch.device) -> bool:
    global _GSPLAT_IMPORT_OK
    if device.type != "cuda":
        return False
    if "gsplat" in sys.modules:
        return sys.modules["gsplat"] is not None
    if _GSPLAT_IMPORT_OK is None:
        try:
            import gsplat  # noqa: F401
            _GSPLAT_IMPORT_OK = True
        except Exception:
            _GSPLAT_IMPORT_OK = False
    return _GSPLAT_IMPORT_OK


def _gsplat_2dgs_available(device: torch.device) -> bool:
    if not _gsplat_available(device):
        return False
    try:
        import gsplat
        return hasattr(gsplat, "rasterization_2dgs")
    except Exception:
        return False


def _prepare_bg(bg_color: Tensor | None, c: int, dev: torch.device) -> Tensor:
    if bg_color is None:
        return torch.zeros((c, 1, 1, 3), device=dev, dtype=torch.float32)
    if bg_color.ndim == 1:
        return bg_color.to(device=dev, dtype=torch.float32).view(1, 1, 1, 3).expand(c, 1, 1, 3)
    if bg_color.ndim == 2:
        return bg_color.to(device=dev, dtype=torch.float32).view(c, 1, 1, 3)
    return bg_color.to(device=dev, dtype=torch.float32).reshape(c, 1, 1, 3)


def _render_gsplat_2dgs_batch(
    means: Tensor,
    quats: Tensor,
    log_scales: Tensor,
    opacity_logits: Tensor,
    sh_coeffs: Tensor,
    T_w2c: Tensor,
    K: Tensor,
    width: int,
    height: int,
    *,
    sh_degree: int = 2,
    bg_color: Tensor | None = None,
    tile_size: int = 16,
    scale_blur_factor: float = 1.0,
    track_2d_grad: bool = False,
    need_depth: bool = True,
    packed: bool = True,
    absgrad: bool = False,
    distloss: bool = False,
    depth_mode: str = "median",
) -> BatchRenderOutput:
    """Native CUDA 2DGS rasterizer with direct packed primitive pipeline (fixes gsplat 1.5.3 packed SH bug)."""
    import gsplat

    dev = means.device
    n = means.size(0)
    T_b = T_w2c.unsqueeze(0) if T_w2c.ndim == 2 else T_w2c
    c = T_b.size(0)
    K_b = K.unsqueeze(0).expand(c, 3, 3) if K.ndim == 2 else K
    bg = _prepare_bg(bg_color, c, dev)

    def _empty_2dgs_out(is_packed: bool) -> BatchRenderOutput:
        z_img = torch.zeros((c, height, width), device=dev, dtype=torch.float32)
        z_nrm = torch.zeros((c, height, width, 3), device=dev, dtype=torch.float32)
        return BatchRenderOutput(
            rgb=bg.expand(c, height, width, 3).clone(),
            depth=z_img,
            alpha=z_img.clone(),
            means2d=torch.zeros((0, 2) if is_packed else (c, n, 2), device=dev, dtype=torch.float32),
            radii=torch.zeros((c, n), device=dev, dtype=torch.float32),
            depths_cam=torch.full((c, n), 1e4, device=dev, dtype=torch.float32),
            visible_mask=torch.zeros((c, n), dtype=torch.bool, device=dev),
            backend_used="gsplat_2dgs_packed" if is_packed else "gsplat_2dgs",
            median_depth=z_img.clone(),
            normals=z_nrm,
            normals_from_depth=z_nrm.clone(),
            distort=z_img.clone(),
            packed_gaussian_ids=(torch.zeros((0,), device=dev, dtype=torch.long) if is_packed else None),
            packed_camera_ids=(torch.zeros((0,), device=dev, dtype=torch.long) if is_packed else None),
        )

    if n == 0:
        return _empty_2dgs_out(bool(packed))

    qf = quats.float()
    qn = (qf / torch.sqrt((qf * qf).sum(dim=-1, keepdim=True) + 1e-12)).contiguous()
    scales = (torch.exp(log_scales.float().clamp(-10.0, 4.5)) * float(scale_blur_factor)).contiguous()
    op = torch.sigmoid(opacity_logits.float().reshape(-1)).contiguous()
    eps2d = 0.3 * float(scale_blur_factor * scale_blur_factor)
    rmode = "RGB+ED" if (need_depth or distloss) else "RGB"
    means_f = means.float().contiguous()
    sh_f = sh_coeffs.float().contiguous()
    vm_f = T_b.float().contiguous()
    K_f = K_b.float().contiguous()
    max_deg = max(0, int(math.isqrt(max(1, sh_f.size(1)))) - 1)
    eff_sh_deg = min(int(sh_degree), max_deg)

    if packed:
        from gsplat.cuda._wrapper import (
            fully_fused_projection_2dgs,
            isect_offset_encode,
            isect_tiles,
            rasterize_to_pixels_2dgs,
            spherical_harmonics,
        )
        from gsplat.utils import depth_to_normal

        _, camera_ids, gaussian_ids, radii_p, means2d_p, depths_p, ray_transforms, normals_p = (
            fully_fused_projection_2dgs(
                means_f, qn, scales, vm_f, K_f, width, height, eps2d, 0.05, 1e10, 0.0, True, False
            )
        )
        if gaussian_ids.numel() == 0:
            return _empty_2dgs_out(True)

        g_ids = gaussian_ids.long()
        cam_ids = camera_ids.long()
        op_p = op[g_ids]
        densify = torch.zeros_like(means2d_p, dtype=means_f.dtype, requires_grad=torch.is_grad_enabled())
        if track_2d_grad:
            if densify.requires_grad:
                densify.retain_grad()
            if means2d_p.requires_grad:
                means2d_p.retain_grad()

        tw = math.ceil(width / float(tile_size))
        th = math.ceil(height / float(tile_size))
        _, isect_ids, flatten_ids = isect_tiles(
            means2d_p,
            radii_p,
            depths_p,
            tile_size,
            tw,
            th,
            packed=True,
            n_images=c,
            image_ids=camera_ids,
            gaussian_ids=gaussian_ids,
        )
        isect_offsets = isect_offset_encode(isect_ids, c, tw, th).reshape(c, th, tw)

        c2w = torch.linalg.inv(vm_f)
        dirs = means_f[g_ids] - c2w[cam_ids, :3, 3]
        shs_p = sh_f[g_ids]
        colors_p = spherical_harmonics(eff_sh_deg, dirs, shs_p, masks=(radii_p > 0).all(dim=-1))
        colors_p = torch.clamp_min(colors_p + 0.5, 0.0)
        if rmode == "RGB+ED":
            colors_in = torch.cat((colors_p, depths_p[..., None]), dim=-1)
        else:
            colors_in = colors_p

        renders, alphas, r_normals, r_distort, r_median = rasterize_to_pixels_2dgs(
            means2d_p,
            ray_transforms,
            colors_in,
            op_p,
            normals_p,
            densify,
            width,
            height,
            tile_size,
            isect_offsets,
            flatten_ids,
            backgrounds=None,
            packed=True,
            absgrad=bool(absgrad),
            distloss=bool(distloss),
        )
        alpha = alphas[:, :, :, 0]
        rgb = renders[:, :, :, :3] + (1.0 - alpha.unsqueeze(-1)) * bg
        if rmode == "RGB+ED" and renders.size(-1) >= 4:
            depth = renders[:, :, :, 3] / alphas[:, :, :, 0].clamp(min=1e-10)
            depth_for_nrm = r_median if depth_mode == "median" else depth.unsqueeze(-1)
            nrm_d_raw = depth_to_normal(depth_for_nrm, c2w, K_f)
            nrm_d = nrm_d_raw.unsqueeze(0) if nrm_d_raw.ndim == 3 else nrm_d_raw
        else:
            depth = torch.zeros((c, height, width), device=dev, dtype=torch.float32)
            nrm_d = None
        median_d = r_median[:, :, :, 0] if (r_median is not None and r_median.ndim == 4) else depth
        dist_map = r_distort[:, :, :, 0] if (r_distort is not None and r_distort.ndim == 4) else None
        nrm_w = torch.einsum("cij,chwj->chwi", c2w[:, :3, :3], r_normals) if (r_normals is not None and r_normals.ndim == 4) else None

        rad_1d = radii_p.max(dim=-1).values.reshape(-1) if radii_p.ndim >= 2 else radii_p.reshape(-1)
        vis_p = rad_1d > 0
        vis_mask = torch.zeros((c, n), dtype=torch.bool, device=dev)
        radii = torch.zeros((c, n), dtype=torch.float32, device=dev)
        depths_cam = torch.full((c, n), 1e4, dtype=torch.float32, device=dev)
        if vis_p.any():
            vc, vg = cam_ids[vis_p], g_ids[vis_p]
            vis_mask[vc, vg] = True
            radii[vc, vg] = rad_1d[vis_p].float()
            dp = depths_p.reshape(-1)[vis_p].float()
            depths_cam[vc, vg] = torch.where(torch.isfinite(dp), dp, torch.full_like(dp, 1e4))

        return BatchRenderOutput(
            rgb=rgb,
            depth=depth,
            alpha=alpha,
            means2d=means2d_p,
            radii=radii,
            depths_cam=depths_cam,
            visible_mask=vis_mask,
            backend_used="gsplat_2dgs_packed",
            median_depth=median_d,
            normals=nrm_w,
            normals_from_depth=nrm_d,
            distort=dist_map,
            grad_2d=densify,
            packed_gaussian_ids=g_ids,
            packed_camera_ids=cam_ids,
        )

    renders, alphas, r_normals, r_normals_depth, r_distort, r_median, meta = gsplat.rasterization_2dgs(
        means=means_f,
        quats=qn,
        scales=scales,
        opacities=op,
        colors=sh_f,
        viewmats=vm_f,
        Ks=K_f,
        width=width,
        height=height,
        near_plane=0.05,
        eps2d=eps2d,
        sh_degree=eff_sh_deg,
        render_mode=rmode,
        backgrounds=None,
        tile_size=tile_size,
        packed=False,
        absgrad=bool(absgrad),
        distloss=bool(distloss),
        depth_mode=str(depth_mode),
    )
    alpha = alphas[:, :, :, 0]
    rgb = renders[:, :, :, :3] + (1.0 - alpha.unsqueeze(-1)) * bg
    depth = renders[:, :, :, 3] if (rmode == "RGB+ED" and renders.size(-1) >= 4) else torch.zeros((c, height, width), device=dev, dtype=torch.float32)
    median_d = r_median[:, :, :, 0] if (r_median is not None and r_median.ndim == 4) else depth
    dist_map = r_distort[:, :, :, 0] if (r_distort is not None and r_distort.ndim == 4) else None
    nrm_w = r_normals if (r_normals is not None and r_normals.ndim == 4) else None
    nrm_d = None
    if r_normals_depth is not None:
        # gsplat 1.5.3 calls .squeeze(0) on render_normals_from_depth, dropping C when C==1
        nrm_d = r_normals_depth.unsqueeze(0) if r_normals_depth.ndim == 3 else r_normals_depth

    m2d = meta.get("means2d")
    if m2d is None:
        m2d = torch.zeros((c, n, 2), device=dev, dtype=torch.float32)
    elif m2d.ndim == 2:
        m2d = m2d.unsqueeze(0).expand(c, n, 2)
    g2d = meta.get("gradient_2dgs")
    if g2d is None:
        g2d = m2d
    if track_2d_grad:
        if g2d.requires_grad:
            g2d.retain_grad()
        if m2d is not g2d and m2d.requires_grad:
            m2d.retain_grad()

    radii_raw = meta.get("radii", torch.zeros((c, n), device=dev))
    if radii_raw.ndim >= 3:
        radii = radii_raw.max(dim=-1).values.reshape(c, n)
    else:
        radii = radii_raw.reshape(c, n)
    vis_mask = radii > 0
    depths_raw = meta.get("depths", torch.ones((c, n), device=dev)).reshape(c, n)
    z_det = torch.einsum("cj,nj->cn", T_b[:, 2, :3].detach().float(), means.detach().float()) + T_b[:, 2, 3:4].detach().float()
    z_det = torch.where(torch.isfinite(z_det), z_det, torch.full_like(z_det, 1e4))
    depths_cam = torch.where(vis_mask & torch.isfinite(depths_raw), depths_raw, z_det)
    return BatchRenderOutput(
        rgb=rgb,
        depth=depth,
        alpha=alpha,
        means2d=m2d,
        radii=radii,
        depths_cam=depths_cam,
        visible_mask=vis_mask,
        backend_used="gsplat_2dgs",
        median_depth=median_d,
        normals=nrm_w,
        normals_from_depth=nrm_d,
        distort=dist_map,
        grad_2d=g2d,
    )


def _render_gsplat_batch(
    means: Tensor,
    quats: Tensor,
    log_scales: Tensor,
    opacity_logits: Tensor,
    sh_coeffs: Tensor,
    T_w2c: Tensor,
    K: Tensor,
    width: int,
    height: int,
    *,
    sh_degree: int = 2,
    bg_color: Tensor | None = None,
    tile_size: int = 16,
    scale_blur_factor: float = 1.0,
    track_2d_grad: bool = False,
    need_depth: bool = True,
    packed: bool = False,
    absgrad: bool = False,
    antialiased: bool = False,
    expected_depth: bool = False,
    radial_coeffs: Tensor | None = None,
) -> BatchRenderOutput:
    import gsplat

    dev = means.device
    n = means.size(0)
    T_b = T_w2c.unsqueeze(0) if T_w2c.ndim == 2 else T_w2c
    c = T_b.size(0)
    K_b = K.unsqueeze(0).expand(c, 3, 3) if K.ndim == 2 else K
    bg = _prepare_bg(bg_color, c, dev)

    if n == 0:
        return BatchRenderOutput(
            rgb=bg.expand(c, height, width, 3).clone(),
            depth=torch.zeros((c, height, width), device=dev, dtype=torch.float32),
            alpha=torch.zeros((c, height, width), device=dev, dtype=torch.float32),
            means2d=torch.zeros((c, 0, 2), device=dev, dtype=torch.float32),
            radii=torch.zeros((c, 0), device=dev, dtype=torch.float32),
            depths_cam=torch.zeros((c, 0), device=dev, dtype=torch.float32),
            visible_mask=torch.zeros((c, 0), dtype=torch.bool, device=dev),
            backend_used="gsplat",
        )

    qf = quats.float()
    qn = (qf / torch.sqrt((qf * qf).sum(dim=-1, keepdim=True) + 1e-12)).contiguous()
    scales = (torch.exp(log_scales.float().clamp(-10.0, 5.0)) * float(scale_blur_factor)).contiguous()
    op = torch.sigmoid(opacity_logits.float().reshape(-1)).contiguous()
    eps2d = 0.3 * float(scale_blur_factor * scale_blur_factor)
    rmode = ("RGB+ED" if expected_depth else "RGB+D") if need_depth else "RGB"
    r_kwargs: dict = dict(
        means=means.float().contiguous(),
        quats=qn,
        scales=scales,
        opacities=op,
        colors=sh_coeffs.float().contiguous(),
        viewmats=T_b.float().contiguous(),
        Ks=K_b.float().contiguous(),
        width=width,
        height=height,
        near_plane=0.05,
        eps2d=eps2d,
        sh_degree=sh_degree,
        render_mode=rmode,
        backgrounds=None,
        tile_size=tile_size,
        packed=bool(packed),
        absgrad=bool(absgrad),
        rasterize_mode=("antialiased" if antialiased else "classic"),
    )
    if radial_coeffs is not None:
        r_kwargs["radial_coeffs"] = radial_coeffs.to(device=dev, dtype=torch.float32).contiguous()
        r_kwargs["with_ut"] = True
        r_kwargs["with_eval3d"] = True
    renders, alphas, meta = gsplat.rasterization(**r_kwargs)
    alpha = alphas[:, :, :, 0]
    rgb = renders[:, :, :, :3] + (1.0 - alpha.unsqueeze(-1)) * bg
    depth = renders[:, :, :, 3] if need_depth else torch.zeros((c, height, width), device=dev, dtype=torch.float32)

    if packed:
        m2d = meta.get("means2d")
        if m2d is None:
            m2d = torch.zeros((0, 2), device=dev, dtype=torch.float32)
        if track_2d_grad and m2d.requires_grad:
            m2d.retain_grad()
        g_ids = meta.get("gaussian_ids")
        cam_ids = meta.get("camera_ids")
        if g_ids is None or cam_ids is None:
            g_ids = torch.zeros((0,), device=dev, dtype=torch.long)
            cam_ids = torch.zeros((0,), device=dev, dtype=torch.long)
        else:
            g_ids = g_ids.long()
            cam_ids = cam_ids.long()
        radii_raw = meta.get("radii", torch.zeros((g_ids.numel(),), device=dev))
        rad_1d = radii_raw.max(dim=-1).values.reshape(-1) if radii_raw.ndim >= 2 else radii_raw.reshape(-1)
        vis_p = rad_1d > 0
        vis_mask = torch.zeros((c, n), dtype=torch.bool, device=dev)
        radii = torch.zeros((c, n), dtype=torch.float32, device=dev)
        depths_cam = torch.full((c, n), 1e4, dtype=torch.float32, device=dev)
        if vis_p.any():
            vc, vg = cam_ids[vis_p], g_ids[vis_p]
            vis_mask[vc, vg] = True
            radii[vc, vg] = rad_1d[vis_p].float()
            d_raw = meta.get("depths")
            if d_raw is not None and d_raw.numel() == g_ids.numel():
                dp = d_raw.reshape(-1)[vis_p].float()
                depths_cam[vc, vg] = torch.where(torch.isfinite(dp), dp, torch.full_like(dp, 1e4))
        return BatchRenderOutput(
            rgb=rgb,
            depth=depth,
            alpha=alpha,
            means2d=m2d,
            radii=radii,
            depths_cam=depths_cam,
            visible_mask=vis_mask,
            backend_used="gsplat",
            grad_2d=m2d,
            packed_gaussian_ids=g_ids,
            packed_camera_ids=cam_ids,
        )

    m2d = meta.get("means2d")
    if m2d is None:
        m2d = torch.zeros((c, n, 2), device=dev, dtype=torch.float32)
    elif m2d.ndim == 2:
        m2d = m2d.unsqueeze(0).expand(c, n, 2)
    if track_2d_grad and m2d.requires_grad:
        m2d.retain_grad()
    radii_raw = meta.get("radii", torch.zeros((c, n), device=dev))
    if radii_raw.ndim >= 3:
        radii = radii_raw.max(dim=-1).values.reshape(c, n)
    else:
        radii = radii_raw.reshape(c, n)
    vis_mask = radii > 0
    depths_raw = meta.get("depths", torch.ones((c, n), device=dev)).reshape(c, n)
    z_det = torch.einsum("cj,nj->cn", T_b[:, 2, :3].detach().float(), means.detach().float()) + T_b[:, 2, 3:4].detach().float()
    z_det = torch.where(torch.isfinite(z_det), z_det, torch.full_like(z_det, 1e4))
    depths_cam = torch.where(vis_mask & torch.isfinite(depths_raw), depths_raw, z_det)
    return BatchRenderOutput(
        rgb=rgb,
        depth=depth,
        alpha=alpha,
        means2d=m2d,
        radii=radii,
        depths_cam=depths_cam,
        visible_mask=vis_mask,
        backend_used="gsplat",
        grad_2d=m2d,
    )


def _render_gsplat(
    means: Tensor,
    quats: Tensor,
    log_scales: Tensor,
    opacity_logits: Tensor,
    sh_coeffs: Tensor,
    T_w2c: Tensor,
    K: Tensor,
    width: int,
    height: int,
    *,
    sh_degree: int = 2,
    bg_color: Tensor | None = None,
    tile_size: int = 16,
    scale_blur_factor: float = 1.0,
    track_2d_grad: bool = False,
    need_depth: bool = True,
    surface_mode: str = "3dgs",
    packed: bool = False,
    absgrad: bool = False,
    antialiased: bool = False,
    distloss: bool = False,
    depth_mode: str = "median",
    expected_depth: bool = False,
    radial_coeffs: Tensor | None = None,
) -> RenderOutput:
    if surface_mode == "2dgs" and _gsplat_2dgs_available(means.device):
        out_b = _render_gsplat_2dgs_batch(
            means, quats, log_scales, opacity_logits, sh_coeffs,
            T_w2c.unsqueeze(0), K.unsqueeze(0), width, height,
            sh_degree=sh_degree, bg_color=bg_color, tile_size=tile_size,
            scale_blur_factor=scale_blur_factor, track_2d_grad=track_2d_grad,
            need_depth=need_depth, packed=packed, distloss=distloss, depth_mode=depth_mode,
        )
    else:
        out_b = _render_gsplat_batch(
            means, quats, log_scales, opacity_logits, sh_coeffs,
            T_w2c.unsqueeze(0), K.unsqueeze(0), width, height,
            sh_degree=sh_degree, bg_color=bg_color, tile_size=tile_size,
            scale_blur_factor=scale_blur_factor, track_2d_grad=track_2d_grad,
            need_depth=need_depth, packed=packed, absgrad=absgrad,
            antialiased=antialiased, expected_depth=expected_depth,
            radial_coeffs=radial_coeffs,
        )
    return RenderOutput(
        rgb=out_b.rgb[0],
        depth=out_b.depth[0],
        alpha=out_b.alpha[0],
        means2d=out_b.means2d,
        radii=out_b.radii[0],
        depths_cam=out_b.depths_cam[0],
        visible_mask=out_b.visible_mask[0],
        backend_used=out_b.backend_used,
        median_depth=(out_b.median_depth[0] if out_b.median_depth is not None else None),
        normals=(out_b.normals[0] if out_b.normals is not None else None),
        normals_from_depth=(out_b.normals_from_depth[0] if out_b.normals_from_depth is not None else None),
        distort=(out_b.distort[0] if out_b.distort is not None else None),
        grad_2d=out_b.grad_2d,
        packed_gaussian_ids=out_b.packed_gaussian_ids,
        packed_camera_ids=out_b.packed_camera_ids,
    )


def render_gaussians_batch(
    means: Tensor,
    quats: Tensor,
    log_scales: Tensor,
    opacity_logits: Tensor,
    sh_coeffs: Tensor,
    T_w2c: Tensor,
    K: Tensor,
    width: int,
    height: int,
    *,
    sh_degree: int = 2,
    bg_color: Tensor | None = None,
    tile_size: int = 16,
    depth_chunk: int = 48,
    scale_blur_factor: float = 1.0,
    track_2d_grad: bool = False,
    need_depth: bool = True,
    backend: str = "auto",
    surface_mode: str = "3dgs",
    packed: bool = False,
    absgrad: bool = False,
    antialiased: bool = False,
    distloss: bool = False,
    depth_mode: str = "median",
    expected_depth: bool = False,
    radial_coeffs: Tensor | None = None,
    _force_sparse_binning: bool = False,
) -> BatchRenderOutput:
    """Unified differentiable batched multi-view 2DGS/3DGS rasterizer."""
    global _GSPLAT_FALLBACK_WARNED
    T_b = T_w2c.unsqueeze(0) if T_w2c.ndim == 2 else T_w2c
    c = T_b.size(0)
    K_b = K.unsqueeze(0).expand(c, 3, 3) if K.ndim == 2 else K

    use_gsplat = backend == "gsplat" or (
        backend == "auto" and (not _force_sparse_binning) and _gsplat_available(means.device)
    )
    if use_gsplat:
        try:
            if surface_mode == "2dgs" and _gsplat_2dgs_available(means.device):
                return _render_gsplat_2dgs_batch(
                    means, quats, log_scales, opacity_logits, sh_coeffs,
                    T_b, K_b, width, height,
                    sh_degree=sh_degree, bg_color=bg_color, tile_size=tile_size,
                    scale_blur_factor=scale_blur_factor, track_2d_grad=track_2d_grad,
                    need_depth=need_depth, packed=packed, absgrad=absgrad, distloss=distloss, depth_mode=depth_mode,
                )
            return _render_gsplat_batch(
                means, quats, log_scales, opacity_logits, sh_coeffs,
                T_b, K_b, width, height,
                sh_degree=sh_degree, bg_color=bg_color, tile_size=tile_size,
                scale_blur_factor=scale_blur_factor, track_2d_grad=track_2d_grad,
                need_depth=need_depth, packed=packed, absgrad=absgrad,
                antialiased=antialiased, expected_depth=expected_depth,
                radial_coeffs=radial_coeffs,
            )
        except Exception as exc:
            if backend == "gsplat":
                raise
            if not _GSPLAT_FALLBACK_WARNED:
                _GSPLAT_FALLBACK_WARNED = True
                warnings.warn(f"gsplat failed ({exc!r}); falling back to torch_tile", RuntimeWarning)

    outs: list[RenderOutput] = []
    n = means.size(0)
    for ci in range(c):
        bg_i = None if bg_color is None else (bg_color[ci] if bg_color.ndim >= 2 else bg_color)
        outs.append(
            _render_torch_tile(
                means,
                quats,
                log_scales,
                opacity_logits,
                sh_coeffs,
                T_b[ci],
                K_b[ci],
                width,
                height,
                sh_degree=sh_degree,
                bg_color=bg_i,
                tile_size=tile_size,
                depth_chunk=depth_chunk,
                scale_blur_factor=scale_blur_factor,
                track_2d_grad=track_2d_grad,
                _force_sparse_binning=_force_sparse_binning,
            )
        )
    means2d = torch.stack([o.means2d.reshape(n, 2) for o in outs], dim=0).detach()
    if track_2d_grad and any(o.means2d.requires_grad for o in outs):
        means2d.requires_grad_(True)
        for ci, o in enumerate(outs):
            if o.means2d.requires_grad:
                def _hook(grad: Tensor, idx_c: int = ci, buf: Tensor = means2d) -> None:
                    if buf.grad is None:
                        buf.grad = torch.zeros_like(buf)
                    buf.grad[idx_c].add_(grad.reshape(n, 2))

                o.means2d.register_hook(_hook)
    return BatchRenderOutput(
        rgb=torch.stack([o.rgb for o in outs], dim=0),
        depth=torch.stack([o.depth for o in outs], dim=0),
        alpha=torch.stack([o.alpha for o in outs], dim=0),
        means2d=means2d,
        radii=torch.stack([o.radii for o in outs], dim=0),
        depths_cam=torch.stack([o.depths_cam for o in outs], dim=0),
        visible_mask=torch.stack([o.visible_mask for o in outs], dim=0),
        backend_used="torch_tile",
    )


def render_gaussians(
    means: Tensor,
    quats: Tensor,
    log_scales: Tensor,
    opacity_logits: Tensor,
    sh_coeffs: Tensor,
    T_w2c: Tensor,
    K: Tensor,
    width: int,
    height: int,
    *,
    sh_degree: int = 2,
    bg_color: Tensor | None = None,
    tile_size: int = 16,
    depth_chunk: int = 48,
    scale_blur_factor: float = 1.0,
    track_2d_grad: bool = False,
    need_depth: bool = True,
    backend: str = "auto",
    surface_mode: str = "3dgs",
    packed: bool = False,
    absgrad: bool = False,
    antialiased: bool = False,
    distloss: bool = False,
    depth_mode: str = "median",
    expected_depth: bool = False,
    radial_coeffs: Tensor | None = None,
    _force_sparse_binning: bool = False,
) -> RenderOutput:
    """Unified differentiable 2DGS/3DGS renderer (uses gsplat when requested & available, else pure-PyTorch tile)."""
    global _GSPLAT_FALLBACK_WARNED
    use_gsplat = backend == "gsplat" or (
        backend == "auto" and (not _force_sparse_binning) and _gsplat_available(means.device)
    )
    if use_gsplat:
        try:
            return _render_gsplat(
                means, quats, log_scales, opacity_logits, sh_coeffs,
                T_w2c, K, width, height,
                sh_degree=sh_degree, bg_color=bg_color, tile_size=tile_size,
                scale_blur_factor=scale_blur_factor, track_2d_grad=track_2d_grad,
                need_depth=need_depth, surface_mode=surface_mode, packed=packed,
                absgrad=absgrad, antialiased=antialiased, distloss=distloss,
                depth_mode=depth_mode, expected_depth=expected_depth,
                radial_coeffs=radial_coeffs,
            )
        except Exception as exc:
            if backend == "gsplat":
                raise
            if not _GSPLAT_FALLBACK_WARNED:
                _GSPLAT_FALLBACK_WARNED = True
                warnings.warn(f"gsplat failed ({exc!r}); falling back to torch_tile", RuntimeWarning)
    return _render_torch_tile(
        means,
        quats,
        log_scales,
        opacity_logits,
        sh_coeffs,
        T_w2c,
        K,
        width,
        height,
        sh_degree=sh_degree,
        bg_color=bg_color,
        tile_size=tile_size,
        depth_chunk=depth_chunk,
        scale_blur_factor=scale_blur_factor,
        track_2d_grad=track_2d_grad,
        _force_sparse_binning=_force_sparse_binning,
    )


def get_backend_diagnostics() -> dict:
    """Inspect runtime hardware, compiler toolchain, and rasterizer scalability readiness."""
    cuda_avail = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if cuda_avail else None
    vram_gb = (
        round(float(torch.cuda.get_device_properties(0).total_memory) / (1024.0 ** 3), 2)
        if cuda_avail
        else 0.0
    )

    ram_gb = 0.0
    try:
        if os.name == "nt":
            import ctypes

            class _MemStat(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemStat()
            stat.dwLength = ctypes.sizeof(_MemStat)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                ram_gb = round(float(stat.ullTotalPhys) / (1024.0 ** 3), 2)
        elif hasattr(os, "sysconf") and "SC_PAGE_SIZE" in os.sysconf_names and "SC_PHYS_PAGES" in os.sysconf_names:
            ram_gb = round(
                float(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")) / (1024.0 ** 3),
                2,
            )
        elif os.path.exists("/proc/meminfo"):
            with open("/proc/meminfo", encoding="utf-8") as mf:
                for line in mf:
                    if line.startswith("MemTotal:"):
                        kb = float(line.split()[1])
                        ram_gb = round(kb / (1024.0 ** 2), 2)
                        break
    except Exception:
        ram_gb = 0.0

    has_gsplat = (
        ("gsplat" in sys.modules and sys.modules["gsplat"] is not None)
        or (importlib.util.find_spec("gsplat") is not None)
    )
    has_diff_gs = importlib.util.find_spec("diff_gaussian_rasterization") is not None
    has_triton = importlib.util.find_spec("triton") is not None
    gsplat_ver = None
    if has_gsplat:
        try:
            gsplat_ver = importlib.metadata.version("gsplat")
        except Exception:
            gsplat_ver = getattr(sys.modules.get("gsplat"), "__version__", None)
    nvcc_path = shutil.which("nvcc")
    cl_path = shutil.which("cl")
    ninja_path = shutil.which("ninja")
    gcc_path = shutil.which("gcc")
    gxx_path = shutil.which("g++")

    from ..config import JSTP3DGSConfig
    from ..core.hardware import compute_auto_profile, profile_to_dict

    auto_profile = compute_auto_profile(
        torch.device("cuda" if cuda_avail else "cpu"),
        cfg=JSTP3DGSConfig(),
        num_views=1,
        width=800,
        height=534,
        has_gsplat=bool(cuda_avail and has_gsplat),
    )

    return {
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "cuda_available": cuda_avail,
        "gpu_name": gpu_name,
        "gpu_vram_gb": vram_gb,
        "system_ram_gb": ram_gb,
        "cpu_count": os.cpu_count() or 1,
        "active_default_backend": "gsplat" if (cuda_avail and has_gsplat) else "torch_tile",
        "gsplat_version": gsplat_ver,
        "packages": {
            "gsplat": has_gsplat,
            "diff_gaussian_rasterization": has_diff_gs,
            "triton": has_triton,
        },
        "build_tools": {
            "nvcc": nvcc_path,
            "msvc_cl": cl_path,
            "ninja": ninja_path,
            "gcc": gcc_path,
            "g++": gxx_path,
        },
        "scalability_recommendations": {
            "streaming_data_max_images": 10000 if ram_gb >= 32 else 2500,
            "block_max_gaussians": 500000 if vram_gb >= 16 else 250000,
            "gsplat_speedup_note": (
                f"gsplat ({gsplat_ver or 'installed'}) — native CUDA rasterizer active for 1M–10M+ Gaussians."
                if has_gsplat
                else "Using pure-PyTorch sparse-binned torch_tile backend. Install prebuilt gsplat wheel (matching torch+cuda) or Ninja + CUDA toolkit build for 20x-50x rasterization speedup on 500k+ Gaussians per block."
            ),
        },
        "auto_compute_profile": profile_to_dict(auto_profile),
    }


def check_gsplat_parity() -> dict:
    """Run a tiny CUDA parity check between torch_tile and gsplat (forward + backward)."""
    if not torch.cuda.is_available() or not _gsplat_available(torch.device("cuda")):
        return {
            "ok": False,
            "skipped": True,
            "reason": "Requires CUDA GPU and installed gsplat package.",
        }
    dev = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(77)
    n = 64
    m0 = (torch.randn((n, 3), generator=gen) * 0.35 + torch.tensor([0.0, 0.0, 2.8])).to(dev)
    q0 = F.normalize(torch.randn((n, 4), generator=gen), dim=-1).to(dev)
    ls0 = torch.full((n, 3), -2.3, device=dev, dtype=torch.float32)
    op0 = (torch.randn((n, 1), generator=gen) * 0.5 + 0.4).to(dev)
    sh0 = (torch.randn((n, 4, 3), generator=gen) * 0.25).to(dev)
    T = torch.eye(4, device=dev, dtype=torch.float32)
    K = torch.tensor([[72.0, 0.0, 32.0], [0.0, 72.0, 24.0], [0.0, 0.0, 1.0]], device=dev)
    bg = torch.tensor([0.1, 0.2, 0.3], device=dev)

    m_t = m0.clone().requires_grad_(True)
    o_t = render_gaussians(
        m_t, q0, ls0, op0, sh0, T, K, 64, 48,
        sh_degree=1, bg_color=bg, track_2d_grad=True, backend="torch_tile",
    )
    (o_t.rgb.pow(2).sum() + 0.1 * o_t.depth.sum()).backward()

    m_g = m0.clone().requires_grad_(True)
    o_g = render_gaussians(
        m_g, q0, ls0, op0, sh0, T, K, 64, 48,
        sh_degree=1, bg_color=bg, track_2d_grad=True, backend="gsplat",
    )
    (o_g.rgb.pow(2).sum() + 0.1 * o_g.depth.sum()).backward()

    m2d_g = o_g.means2d.grad
    m2d_shape = list(m2d_g.shape) if m2d_g is not None else None
    m2d_ok = (m2d_g is not None) and bool(torch.isfinite(m2d_g).all().item())
    means_grad_diff = (
        float((m_t.grad - m_g.grad).abs().max().item())
        if (m_t.grad is not None and m_g.grad is not None)
        else float("inf")
    )
    means_grad_scale = float(m_t.grad.abs().max().clamp_min(1e-6).item()) if m_t.grad is not None else 1.0
    means_grad_rel_diff = means_grad_diff / means_grad_scale if math.isfinite(means_grad_diff) else float("inf")
    means_grad_cos = (
        float(F.cosine_similarity(m_t.grad.reshape(-1), m_g.grad.reshape(-1), dim=0).item())
        if (m_t.grad is not None and m_g.grad is not None)
        else 0.0
    )
    rgb_diff = float((o_t.rgb - o_g.rgb).abs().max().item())
    depth_diff = float((o_t.depth - o_g.depth).abs().max().item())
    alpha_diff = float((o_t.alpha - o_g.alpha).abs().max().item())
    shape_ok = (
        o_g.radii.shape == (n,)
        and o_g.visible_mask.shape == (n,)
        and o_g.depths_cam.shape == (n,)
    )
    ok = bool(
        shape_ok
        and m2d_ok
        and rgb_diff < 2e-2
        and alpha_diff < 2e-2
        and means_grad_rel_diff < 0.05
        and means_grad_cos > 0.995
    )
    return {
        "ok": ok,
        "skipped": False,
        "rgb_max_diff": round(rgb_diff, 6),
        "depth_max_diff": round(depth_diff, 6),
        "alpha_max_diff": round(alpha_diff, 6),
        "means2d_grad_shape": m2d_shape,
        "means_grad_max_diff": round(means_grad_diff, 6),
        "means_grad_rel_diff": round(means_grad_rel_diff, 6),
        "means_grad_cos": round(means_grad_cos, 6),
        "shape_ok": shape_ok,
    }


_SSIM_KERNEL_1D_CACHE: dict[tuple[int, str], tuple[Tensor, Tensor]] = {}


def _ssim_kernels_1d(window_size: int, channels: int, device: torch.device) -> tuple[Tensor, Tensor]:
    """Cached separable 1D Gaussian kernels (1xW and Wx1) — 5.5x fewer FLOPs than 2D conv, bit-identical SSIM."""
    key = (window_size, str(device))
    pair = _SSIM_KERNEL_1D_CACHE.get(key)
    if pair is None:
        coords = torch.arange(window_size, device=device, dtype=torch.float32) - window_size // 2
        g = torch.exp(-(coords * coords) / (2.0 * 1.5 * 1.5))
        g = g / g.sum()
        kh = g.view(1, 1, 1, window_size).contiguous()
        kv = g.view(1, 1, window_size, 1).contiguous()
        _SSIM_KERNEL_1D_CACHE[key] = (kh, kv)
        pair = (kh, kv)
    kh, kv = pair
    return kh.expand(channels, 1, 1, window_size).contiguous(), kv.expand(channels, 1, window_size, 1).contiguous()


def ssim_score_batch(pred_bhwc: Tensor, target_bhwc: Tensor, window_size: int = 11) -> Tensor:
    """Fast numerically exact fp32 separable Gaussian SSIM map [B, H, W] (immune to bf16 ex2-mu^2 cancellation)."""
    b, h, w, c = pred_bhwc.shape
    pad = window_size // 2
    # Strictly force fp32: bfloat16's 7-bit mantissa causes catastrophic cancellation in ex2 - mu_x^2 on smooth
    # surfaces (rounding error ~2e-3 > C2=9e-4), which can flip denominator sign and explode gradients!
    # Reshaping [B, 5*C, H, W] -> [B*5*C, 1, H, W] avoids slow cuDNN grouped-conv paths (~2.6x faster in fp32).
    with torch.amp.autocast(device_type=pred_bhwc.device.type, enabled=False):
        x = pred_bhwc.permute(0, 3, 1, 2).float()
        y = target_bhwc.permute(0, 3, 1, 2).float()
        packed = torch.cat((x, y, x * x, y * y, x * y), dim=1)
        c5 = packed.size(1)
        kh1, kv1 = _ssim_kernels_1d(window_size, 1, x.device)
        p_1ch = packed.reshape(b * c5, 1, h, w)
        blur = F.conv2d(F.conv2d(p_1ch, kh1, padding=(0, pad)), kv1, padding=(pad, 0)).view(b, c5, h, w)
        mu_x, mu_y, ex2, ey2, exy = blur.split(c, dim=1)
        mu_x2, mu_y2, mu_xy = mu_x * mu_x, mu_y * mu_y, mu_x * mu_y
        sig_x2 = (ex2 - mu_x2).clamp_min(0.0)
        sig_y2 = (ey2 - mu_y2).clamp_min(0.0)
        sig_xy = exy - mu_xy

        c1, c2 = 0.01 ** 2, 0.03 ** 2
        num = (2.0 * mu_xy + c1) * (2.0 * sig_xy + c2)
        den = (mu_x2 + mu_y2 + c1) * (sig_x2 + sig_y2 + c2).clamp_min(1e-8)
        return (num / den).mean(dim=1)  # [B, H, W]


def ssim_score(pred_hwc: Tensor, target_hwc: Tensor, window_size: int = 11) -> Tensor:
    """Pure-PyTorch differentiable SSIM map [H, W]."""
    return ssim_score_batch(pred_hwc.unsqueeze(0), target_hwc.unsqueeze(0), window_size=window_size)[0]


def photometric_loss_batch(
    pred_bhwc: Tensor,
    target_bhwc: Tensor,
    weight_bhw: Tensor | None = None,
    reduction: str = "mean",
) -> Tensor:
    """Batched 0.8 * L1 + 0.2 * (1 - SSIM) photometric loss returning [B] or scalar."""
    l1_map = (pred_bhwc.float() - target_bhwc.float()).abs().mean(dim=-1)
    dssim_map = (1.0 - ssim_score_batch(pred_bhwc, target_bhwc)).clamp(0.0, 2.0) * 0.5
    total_map = 0.8 * l1_map + 0.2 * dssim_map
    if weight_bhw is not None:
        w = weight_bhw.float()
        per_view = (total_map * w).sum(dim=(-2, -1)) / w.sum(dim=(-2, -1)).clamp_min(1.0)
    else:
        per_view = total_map.mean(dim=(-2, -1))
    if reduction == "none":
        return per_view
    if reduction == "mean":
        return per_view.mean()
    raise ValueError(f"Unknown reduction {reduction!r}")


def photometric_loss(pred_hwc: Tensor, target_hwc: Tensor, weight_hw: Tensor | None = None) -> Tensor:
    """Standard 0.8 * L1 + 0.2 * (1 - SSIM) loss with optional per-pixel weight [H, W]."""
    return photometric_loss_batch(
        pred_hwc.unsqueeze(0),
        target_hwc.unsqueeze(0),
        None if weight_hw is None else weight_hw.unsqueeze(0),
        reduction="mean",
    )


def psnr_from_rgb(pred_hwc: Tensor, target_hwc: Tensor) -> float:
    mse = float(((pred_hwc.float().clamp(0.0, 1.0) - target_hwc.float().clamp(0.0, 1.0)) ** 2).mean().item())
    return -10.0 * math.log10(max(mse, 1e-10))


@torch.no_grad()
def render_gaussians_tiled(
    means: Tensor,
    quats: Tensor,
    log_scales: Tensor,
    opacity_logits: Tensor,
    sh_coeffs: Tensor,
    T_w2c: Tensor,
    K: Tensor,
    width: int,
    height: int,
    *,
    max_tile_edge: int = 2048,
    out_device: torch.device | str | None = None,
    **render_kwargs,
) -> tuple[Tensor, Tensor]:
    """Exact 1:1 native-pixel tiled inference renderer (bit-identical to full-frame, O(1) VRAM on 45MP+ images!).

    Returns (rgb [H, W, 3], alpha [H, W]) on `out_device` (default CPU when W*H > 4M else means.device).
    """
    dev = means.device
    w_i, h_i = int(width), int(height)
    if w_i * h_i <= 4_000_000:
        out = render_gaussians(
            means, quats, log_scales, opacity_logits, sh_coeffs, T_w2c, K, w_i, h_i, **render_kwargs
        )
        dst = dev if out_device is None else torch.device(out_device)
        return out.rgb.to(dst), out.alpha.to(dst)

    dst = torch.device("cpu") if out_device is None else torch.device(out_device)
    rgb_full = torch.empty((h_i, w_i, 3), device=dst, dtype=torch.float32)
    alpha_full = torch.empty((h_i, w_i), device=dst, dtype=torch.float32)
    step = max(256, int(max_tile_edge))
    K_base = K.detach().to(dev, dtype=torch.float32)
    for y0 in range(0, h_i, step):
        ch = min(step, h_i - y0)
        for x0 in range(0, w_i, step):
            cw = min(step, w_i - x0)
            K_t = K_base.clone()
            K_t[0, 2] = K_base[0, 2] - float(x0)
            K_t[1, 2] = K_base[1, 2] - float(y0)
            out_t = render_gaussians(
                means, quats, log_scales, opacity_logits, sh_coeffs, T_w2c, K_t, cw, ch, **render_kwargs
            )
            rgb_full[y0 : y0 + ch, x0 : x0 + cw] = out_t.rgb.to(dst)
            alpha_full[y0 : y0 + ch, x0 : x0 + cw] = out_t.alpha.to(dst)
            del out_t
    return rgb_full, alpha_full
