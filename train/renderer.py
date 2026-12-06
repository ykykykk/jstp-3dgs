"""Dual-backend differentiable 3D Gaussian Splatting rasterizer + sparse tile binning + SSIM + diagnostics."""
from dataclasses import dataclass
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

from ..core.geometry import quat_to_rotmat


C0 = 0.28209479177387814
C1 = 0.4886025119029199
C2 = (
    1.0925484305920792,
    -1.0925484305920792,
    0.31539156525252005,
    -1.0925484305920792,
    0.5462742152960396,
)
C3 = (
    -0.5900435899266435,
    2.890611442640554,
    -0.4570457994644658,
    0.3731763325901154,
    -0.4570457994644658,
    1.445305721320277,
    -0.5900435899266435,
)


@dataclass
class RenderOutput:
    rgb: Tensor          # [H, W, 3]
    depth: Tensor        # [H, W]
    alpha: Tensor        # [H, W]
    means2d: Tensor      # [N, 2] or [1, N, 2] or [nnz, 2]
    radii: Tensor        # [N]
    depths_cam: Tensor   # [N]
    visible_mask: Tensor # [N]
    backend_used: str
    median_depth: Tensor | None = None        # [H, W] exact 2DGS ray-splat median depth
    normals: Tensor | None = None             # [H, W, 3] world-space analytical surfel normals
    normals_from_depth: Tensor | None = None  # [H, W, 3] world-space normals derived from depth
    distort: Tensor | None = None             # [H, W] 2DGS per-pixel depth distortion map
    grad_2d: Tensor | None = None             # Tensor carrying 2D densification grad (gradient_2dgs or means2d)
    packed_gaussian_ids: Tensor | None = None # [nnz] when packed=True
    packed_camera_ids: Tensor | None = None   # [nnz] when packed=True


@dataclass
class BatchRenderOutput:
    rgb: Tensor          # [C, H, W, 3]
    depth: Tensor        # [C, H, W]
    alpha: Tensor        # [C, H, W]
    means2d: Tensor      # [C, N, 2] or [nnz, 2]
    radii: Tensor        # [C, N]
    depths_cam: Tensor   # [C, N]
    visible_mask: Tensor # [C, N]
    backend_used: str
    median_depth: Tensor | None = None        # [C, H, W]
    normals: Tensor | None = None             # [C, H, W, 3]
    normals_from_depth: Tensor | None = None  # [C, H, W, 3]
    distort: Tensor | None = None             # [C, H, W]
    grad_2d: Tensor | None = None             # Tensor carrying 2D densification grad
    packed_gaussian_ids: Tensor | None = None # [nnz] when packed=True
    packed_camera_ids: Tensor | None = None   # [nnz] when packed=True


def eval_sh(deg: int, dirs: Tensor, sh: Tensor) -> Tensor:
    """Evaluate spherical harmonics up to degree 3 for unit view directions [N, 3] and sh [N, K, 3]."""
    res = C0 * sh[:, 0, :]
    if deg >= 1 and sh.size(1) >= 4:
        x, y, z = dirs[:, 0:1], dirs[:, 1:2], dirs[:, 2:3]
        res = res + C1 * (-y * sh[:, 1, :] + z * sh[:, 2, :] - x * sh[:, 3, :])
        if deg >= 2 and sh.size(1) >= 9:
            xx, yy, zz = x * x, y * y, z * z
            xy, yz, xz = x * y, y * z, x * z
            res = (
                res
                + C2[0] * xy * sh[:, 4, :]
                + C2[1] * yz * sh[:, 5, :]
                + C2[2] * (2.0 * zz - xx - yy) * sh[:, 6, :]
                + C2[3] * xz * sh[:, 7, :]
                + C2[4] * (xx - yy) * sh[:, 8, :]
            )
            if deg >= 3 and sh.size(1) >= 16:
                res = (
                    res
                    + C3[0] * y * (3.0 * xx - yy) * sh[:, 9, :]
                    + C3[1] * xy * z * sh[:, 10, :]
                    + C3[2] * y * (4.0 * zz - xx - yy) * sh[:, 11, :]
                    + C3[3] * z * (2.0 * zz - 3.0 * xx - 3.0 * yy) * sh[:, 12, :]
                    + C3[4] * x * (4.0 * zz - xx - yy) * sh[:, 13, :]
                    + C3[5] * z * (xx - yy) * sh[:, 14, :]
                    + C3[6] * x * (xx - 3.0 * yy) * sh[:, 15, :]
                )
    return torch.clamp_min(res + 0.5, 0.0)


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


def _composite_tile_group(
    t_local: Tensor,
    g_idx: Tensor,
    c_act: Tensor,
    tile_ids_global: Tensor,
    tx0_all: Tensor,
    ty0_all: Tensor,
    px_l: Tensor,
    py_l: Tensor,
    xy_pad: Tensor,
    conic_pad: Tensor,
    op_pad: Tensor,
    col_pad: Tensor,
    z_pad: Tensor,
    bg: Tensor,
    m_act: int,
    p_tile: int,
    depth_chunk: int,
) -> tuple[Tensor, Tensor, Tensor]:
    """Composite depth-ordered Gaussians for a bounded sub-batch of active tiles."""
    dev = xy_pad.device
    b_act = len(tile_ids_global)
    max_cnt = int(c_act.max().item())
    starts = torch.cumsum(c_act, dim=0) - c_act
    slot = torch.arange(len(t_local), device=dev) - starts[t_local]

    px = tx0_all[tile_ids_global].unsqueeze(1) + px_l.unsqueeze(0)  # [B_act, P_tile]
    py = ty0_all[tile_ids_global].unsqueeze(1) + py_l.unsqueeze(0)

    T_acc = torch.ones((b_act, p_tile), device=dev, dtype=torch.float32)
    rgb_acc = torch.zeros((b_act, p_tile, 3), device=dev, dtype=torch.float32)
    depth_acc = torch.zeros((b_act, p_tile), device=dev, dtype=torch.float32)

    n_chunks = (max_cnt + depth_chunk - 1) // depth_chunk
    for ch_idx, c0 in enumerate(range(0, max_cnt, depth_chunk)):
        ck = min(depth_chunk, max_cnt - c0)
        in_c = (slot >= c0) & (slot < c0 + ck)
        g_mat = torch.full((b_act, ck), m_act, dtype=torch.long, device=dev)
        g_mat[t_local[in_c], slot[in_c] - c0] = g_idx[in_c]

        xy_c = xy_pad[g_mat]       # [B_act, ck, 2]
        con_c = conic_pad[g_mat]   # [B_act, ck, 3]
        op_c = op_pad[g_mat]       # [B_act, ck]
        col_c = col_pad[g_mat]     # [B_act, ck, 3]
        z_c = z_pad[g_mat]         # [B_act, ck]

        dx = px.unsqueeze(-1) - xy_c[:, None, :, 0]  # [B_act, P_tile, ck]
        dy = py.unsqueeze(-1) - xy_c[:, None, :, 1]
        cxx = con_c[:, None, :, 0]
        cxy = con_c[:, None, :, 1]
        cyy = con_c[:, None, :, 2]

        power = -0.5 * (cxx * dx * dx + 2.0 * cxy * dx * dy + cyy * dy * dy)
        valid_p = power >= -16.0
        a_g = (op_c.unsqueeze(1) * torch.exp(power.clamp(-24.0, 0.0))) * valid_p.float()
        a_g = a_g.clamp(0.0, 0.99)

        one_minus = 1.0 - a_g
        ones_lead = torch.ones((b_act, p_tile, 1), device=dev, dtype=torch.float32)
        trans_local = torch.cumprod(torch.cat((ones_lead, one_minus[..., :-1]), dim=-1), dim=-1)
        w = T_acc.unsqueeze(-1) * trans_local * a_g

        rgb_acc = rgb_acc + torch.einsum("bpk,bkc->bpc", w, col_c)
        depth_acc = depth_acc + (w * z_c.unsqueeze(1)).sum(dim=-1)
        T_acc = T_acc * one_minus.prod(dim=-1)

        # Avoid per-chunk CUDA-CPU sync stalls on small/medium batches; check early exit only every 4 chunks
        if n_chunks >= 4 and (ch_idx % 4 == 3) and (c0 + ck < max_cnt):
            if float(T_acc.max().item()) < 1e-4:
                break

    rgb_out_tile = rgb_acc + T_acc.unsqueeze(-1) * bg.view(1, 1, 3)
    return rgb_out_tile, depth_acc, 1.0 - T_acc


def _render_torch_tile(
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
    _force_sparse_binning: bool = False,
) -> RenderOutput:
    dev = means.device
    n = means.size(0)
    bg = torch.zeros(3, device=dev, dtype=torch.float32) if bg_color is None else bg_color.to(device=dev, dtype=torch.float32)

    if n == 0:
        empty_rgb = bg.view(1, 1, 3).expand(height, width, 3).clone()
        return RenderOutput(
            rgb=empty_rgb,
            depth=torch.zeros((height, width), device=dev),
            alpha=torch.zeros((height, width), device=dev),
            means2d=torch.zeros((0, 2), device=dev),
            radii=torch.zeros(0, device=dev),
            depths_cam=torch.zeros(0, device=dev),
            visible_mask=torch.zeros(0, dtype=torch.bool, device=dev),
            backend_used="torch_tile",
        )

    R_w2c = T_w2c[:3, :3].float()
    t_w2c = T_w2c[:3, 3].float()
    fx, fy, cx, cy = K[0, 0].float(), K[1, 1].float(), K[0, 2].float(), K[1, 2].float()

    p_cam = means.float() @ R_w2c.t() + t_w2c  # [N, 3]
    z = p_cam[:, 2]
    z_safe = torch.where(z > 0.05, z, torch.full_like(z, 0.05))
    u_all = fx * (p_cam[:, 0] / z_safe) + cx
    v_all = fy * (p_cam[:, 1] / z_safe) + cy
    means2d_all = torch.stack((u_all, v_all), dim=-1)  # [N, 2]
    if track_2d_grad and means2d_all.requires_grad:
        means2d_all.retain_grad()

    vis_frustum = z > 0.05
    vis_idx_raw = vis_frustum.nonzero(as_tuple=False).squeeze(-1)
    if len(vis_idx_raw) == 0:
        empty_rgb = bg.view(1, 1, 3).expand(height, width, 3).clone()
        return RenderOutput(
            rgb=empty_rgb,
            depth=torch.zeros((height, width), device=dev),
            alpha=torch.zeros((height, width), device=dev),
            means2d=means2d_all,
            radii=torch.zeros(n, device=dev),
            depths_cam=z,
            visible_mask=torch.zeros(n, dtype=torch.bool, device=dev),
            backend_used="torch_tile",
        )

    # Sort front-to-back by depth before tile binning
    z_sub = z[vis_idx_raw]
    order = torch.argsort(z_sub)
    idx_sorted = vis_idx_raw[order]
    p_vis = p_cam[idx_sorted]
    zv = p_vis[:, 2]
    xy_vis = means2d_all[idx_sorted]

    # EWA projection Jacobian with frustum clamping
    lim_x = 1.3 * (0.5 * float(width) / fx.detach().clamp_min(1.0))
    lim_y = 1.3 * (0.5 * float(height) / fy.detach().clamp_min(1.0))
    xz = (p_vis[:, 0] / zv).clamp(-lim_x, lim_x)
    yz = (p_vis[:, 1] / zv).clamp(-lim_y, lim_y)
    tx = xz * zv
    ty = yz * zv
    zero_v = torch.zeros_like(zv)
    j_row0 = torch.stack((fx / zv, zero_v, -fx * tx / (zv * zv)), dim=-1)
    j_row1 = torch.stack((zero_v, fy / zv, -fy * ty / (zv * zv)), dim=-1)
    J = torch.stack((j_row0, j_row1), dim=-2)  # [M, 2, 3]

    R_g = quat_to_rotmat(quats[idx_sorted].float())
    scales = torch.exp(log_scales[idx_sorted].float().clamp(-10.0, 5.0)) * float(scale_blur_factor)
    M_cam = R_w2c.unsqueeze(0) @ (R_g * scales.unsqueeze(-2))
    Sigma_cam = M_cam @ M_cam.transpose(-1, -2)
    cov2d = J @ Sigma_cam @ J.transpose(-1, -2)

    low_pass = 0.3 * float(scale_blur_factor * scale_blur_factor)
    s_xx = cov2d[:, 0, 0] + low_pass
    s_xy = cov2d[:, 0, 1]
    s_yy = cov2d[:, 1, 1] + low_pass
    det = s_xx * s_yy - s_xy * s_xy
    valid_det = det > 1e-6

    inv_det = 1.0 / det.clamp_min(1e-6)
    conic = torch.stack((s_yy * inv_det, -s_xy * inv_det, s_xx * inv_det), dim=-1)

    mid = 0.5 * (s_xx + s_yy)
    disc = torch.sqrt((mid * mid - det).clamp_min(1e-8))
    lam_max = mid + disc
    max_rad = float(max(width, height))
    rad = torch.ceil(3.0 * torch.sqrt(lam_max.clamp_min(1e-6))).clamp(1.0, max_rad)

    # Filter to Gaussians whose 2D bounding box actually intersects [0, W-1] x [0, H-1]
    gx0 = xy_vis[:, 0] - rad
    gx1 = xy_vis[:, 0] + rad
    gy0 = xy_vis[:, 1] - rad
    gy1 = xy_vis[:, 1] + rad
    on_screen = valid_det & (gx1 >= 0.0) & (gx0 <= float(width - 1)) & (gy1 >= 0.0) & (gy0 <= float(height - 1))
    act_pos = on_screen.nonzero(as_tuple=False).squeeze(-1)

    radii_full = torch.zeros(n, device=dev, dtype=torch.float32)
    visible_full = torch.zeros(n, device=dev, dtype=torch.bool)
    if len(act_pos) == 0:
        empty_rgb = bg.view(1, 1, 3).expand(height, width, 3).clone()
        return RenderOutput(
            rgb=empty_rgb,
            depth=torch.zeros((height, width), device=dev),
            alpha=torch.zeros((height, width), device=dev),
            means2d=means2d_all,
            radii=radii_full,
            depths_cam=z,
            visible_mask=visible_full,
            backend_used="torch_tile",
        )

    idx_act = idx_sorted[act_pos]
    radii_full[idx_act] = rad[act_pos].detach()
    visible_full[idx_act] = True

    xy_act = xy_vis[act_pos]
    conic_act = conic[act_pos]
    z_act = zv[act_pos]
    op_act = torch.sigmoid(opacity_logits[idx_act].float().reshape(-1)).clamp(0.0, 0.995)
    gx0_a, gx1_a = gx0[act_pos], gx1[act_pos]
    gy0_a, gy1_a = gy0[act_pos], gy1[act_pos]

    c_cam = -(R_w2c.t() @ t_w2c)
    dirs = means[idx_act].float() - c_cam.unsqueeze(0)
    dirs = dirs / torch.sqrt((dirs * dirs).sum(dim=-1, keepdim=True) + 1e-12)
    colors_act = eval_sh(sh_degree, dirs, sh_coeffs[idx_act].float())  # [M_act, 3]

    # Pad 1 dummy zero-opacity slot at index M_act for vectorized batched tile gathering
    m_act = xy_act.size(0)
    xy_pad = torch.cat((xy_act, torch.zeros((1, 2), device=dev)), dim=0)
    conic_pad = torch.cat((conic_act, torch.zeros((1, 3), device=dev)), dim=0)
    z_pad = torch.cat((z_act, torch.ones(1, device=dev)), dim=0)
    op_pad = torch.cat((op_act, torch.zeros(1, device=dev)), dim=0)
    col_pad = torch.cat((colors_act, torch.zeros((1, 3), device=dev)), dim=0)

    # Tile grid setup
    nx = (width + tile_size - 1) // tile_size
    ny = (height + tile_size - 1) // tile_size
    t_total = nx * ny
    tx_grid = torch.arange(nx, device=dev, dtype=torch.float32) * float(tile_size)
    ty_grid = torch.arange(ny, device=dev, dtype=torch.float32) * float(tile_size)
    ty_mesh, tx_mesh = torch.meshgrid(ty_grid, tx_grid, indexing="ij")
    tx0_all = tx_mesh.reshape(-1)
    ty0_all = ty_mesh.reshape(-1)
    tx1_all = (tx0_all + float(tile_size - 1)).clamp(max=float(width - 1))
    ty1_all = (ty0_all + float(tile_size - 1)).clamp(max=float(height - 1))

    # Local pixel offsets inside a tile (exact pixel centers +0.5 matching gsplat / 3DGS): [P_tile]
    ox = torch.arange(tile_size, device=dev, dtype=torch.float32) + 0.5
    oy = torch.arange(tile_size, device=dev, dtype=torch.float32) + 0.5
    py_l, px_l = torch.meshgrid(oy, ox, indexing="ij")
    px_l = px_l.reshape(-1)
    py_l = py_l.reshape(-1)
    p_tile = tile_size * tile_size

    rgb_tiles = bg.view(1, 1, 3).expand(t_total, p_tile, 3).clone()
    depth_tiles = torch.zeros((t_total, p_tile), device=dev, dtype=torch.float32)
    alpha_tiles = torch.zeros((t_total, p_tile), device=dev, dtype=torch.float32)

    # Choose sparse tile-key binning for large Gaussian counts (avoids O(M * tiles) dense boolean table)
    if _force_sparse_binning or m_act > 4096:
        tx0_g = (torch.ceil(gx0_a.clamp(0.0, float(width - 1))).to(torch.long) // tile_size).clamp(0, nx - 1)
        tx1_g = (torch.floor(gx1_a.clamp(0.0, float(width - 1))).to(torch.long) // tile_size).clamp(0, nx - 1)
        ty0_g = (torch.ceil(gy0_a.clamp(0.0, float(height - 1))).to(torch.long) // tile_size).clamp(0, ny - 1)
        ty1_g = (torch.floor(gy1_a.clamp(0.0, float(height - 1))).to(torch.long) // tile_size).clamp(0, ny - 1)

        nx_g = (tx1_g - tx0_g + 1).clamp_min(0)
        ny_g = (ty1_g - ty0_g + 1).clamp_min(0)
        nt_g = nx_g * ny_g

        key_chunks: list[Tensor] = []
        g_chunk = 8192
        for g0 in range(0, m_act, g_chunk):
            g1 = min(m_act, g0 + g_chunk)
            nt_c = nt_g[g0:g1]
            p_tot = int(nt_c.sum().item())
            if p_tot == 0:
                continue
            g_ids_c = torch.arange(g0, g1, device=dev, dtype=torch.long)
            g_rep = torch.repeat_interleave(g_ids_c, nt_c)
            starts_c = torch.cumsum(nt_c, dim=0) - nt_c
            loc_off = torch.arange(p_tot, device=dev, dtype=torch.long) - torch.repeat_interleave(starts_c, nt_c)
            nx_rep = torch.repeat_interleave(nx_g[g0:g1], nt_c)
            dx_t = loc_off % nx_rep
            dy_t = loc_off // nx_rep
            tile_id = (ty0_g[g_rep] + dy_t) * nx + (tx0_g[g_rep] + dx_t)
            # Pack (tile_id << 28) | g_idx -> sorting gives exact (tile_id, front-to-back depth) order
            key_chunks.append((tile_id.to(torch.int64) << 28) | g_rep.to(torch.int64))

        if key_chunks:
            keys_sorted = torch.sort(torch.cat(key_chunks, dim=0)).values
            sorted_tiles = (keys_sorted >> 28).to(torch.long)
            sorted_g = (keys_sorted & ((1 << 28) - 1)).to(torch.long)
            uniq_tiles, tile_counts = torch.unique_consecutive(sorted_tiles, return_counts=True)
            tile_offsets = torch.cumsum(tile_counts, dim=0) - tile_counts

            n_uniq = uniq_tiles.size(0)
            tb0 = 0
            while tb0 < n_uniq:
                # Cap each sub-batch to <= 32_000 (tile * overlap) entries so VRAM remains tightly bounded
                max_c = int(tile_counts[tb0 : min(n_uniq, tb0 + 64)].max().item())
                sub_b = max(4, min(64, 32_000 // max(1, max_c)))
                tb1 = min(n_uniq, tb0 + sub_b)
                b_counts = tile_counts[tb0:tb1]
                max_b = int(b_counts.max().item())
                while sub_b > 4 and (tb1 - tb0) * max_b > 32_000:
                    sub_b = max(4, 32_000 // max(1, max_b))
                    tb1 = min(n_uniq, tb0 + sub_b)
                    b_counts = tile_counts[tb0:tb1]
                    max_b = int(b_counts.max().item())

                p0 = int(tile_offsets[tb0].item())
                p1 = int((tile_offsets[tb1 - 1] + tile_counts[tb1 - 1]).item())
                g_sub = sorted_g[p0:p1]
                t_local = torch.repeat_interleave(
                    torch.arange(tb1 - tb0, device=dev, dtype=torch.long), b_counts
                )
                t_glob = uniq_tiles[tb0:tb1]
                rgb_out_tile, depth_acc, alpha_out = _composite_tile_group(
                    t_local,
                    g_sub,
                    b_counts,
                    t_glob,
                    tx0_all,
                    ty0_all,
                    px_l,
                    py_l,
                    xy_pad,
                    conic_pad,
                    op_pad,
                    col_pad,
                    z_pad,
                    bg,
                    m_act,
                    p_tile,
                    depth_chunk,
                )
                rgb_tiles = rgb_tiles.index_copy(0, t_glob, rgb_out_tile)
                depth_tiles = depth_tiles.index_copy(0, t_glob, depth_acc)
                alpha_tiles = alpha_tiles.index_copy(0, t_glob, alpha_out)
                tb0 = tb1
    else:
        # Dense overlap table for <= 4096 active Gaussians
        tile_batch = max(16, min(64, 1_500_000 // max(1, m_act)))
        for tb0 in range(0, t_total, tile_batch):
            tb1 = min(t_total, tb0 + tile_batch)
            bx0 = tx0_all[tb0:tb1].unsqueeze(0)
            bx1 = tx1_all[tb0:tb1].unsqueeze(0)
            by0 = ty0_all[tb0:tb1].unsqueeze(0)
            by1 = ty1_all[tb0:tb1].unsqueeze(0)

            ov = (
                (gx1_a.unsqueeze(1) >= bx0)
                & (gx0_a.unsqueeze(1) <= bx1)
                & (gy1_a.unsqueeze(1) >= by0)
                & (gy0_a.unsqueeze(1) <= by1)
            )  # [M_act, B_t]
            counts = ov.sum(dim=0)
            act_cols_all = (counts > 0).nonzero(as_tuple=False).squeeze(-1)
            if len(act_cols_all) == 0:
                continue

            max_cnt_all = int(counts[act_cols_all].max().item())
            sub_b = (
                max(4, 32_000 // max(1, max_cnt_all))
                if (len(act_cols_all) * max_cnt_all > 32_000)
                else len(act_cols_all)
            )

            for sb0 in range(0, len(act_cols_all), sub_b):
                act_cols = act_cols_all[sb0 : sb0 + sub_b]
                ov_act = ov[:, act_cols]
                c_act = counts[act_cols]
                t_local, g_idx = ov_act.t().nonzero(as_tuple=True)
                tile_ids_global = tb0 + act_cols
                rgb_out_tile, depth_acc, alpha_out = _composite_tile_group(
                    t_local,
                    g_idx,
                    c_act,
                    tile_ids_global,
                    tx0_all,
                    ty0_all,
                    px_l,
                    py_l,
                    xy_pad,
                    conic_pad,
                    op_pad,
                    col_pad,
                    z_pad,
                    bg,
                    m_act,
                    p_tile,
                    depth_chunk,
                )
                rgb_tiles = rgb_tiles.index_copy(0, tile_ids_global, rgb_out_tile)
                depth_tiles = depth_tiles.index_copy(0, tile_ids_global, depth_acc)
                alpha_tiles = alpha_tiles.index_copy(0, tile_ids_global, alpha_out)

    # Unpack tiles [ny*nx, ts*ts, ...] -> [ny*ts, nx*ts, ...][:H, :W]
    rgb_img = (
        rgb_tiles.view(ny, nx, tile_size, tile_size, 3)
        .permute(0, 2, 1, 3, 4)
        .reshape(ny * tile_size, nx * tile_size, 3)[:height, :width, :]
        .contiguous()
    )
    depth_img = (
        depth_tiles.view(ny, nx, tile_size, tile_size)
        .permute(0, 2, 1, 3)
        .reshape(ny * tile_size, nx * tile_size)[:height, :width]
        .contiguous()
    )
    alpha_img = (
        alpha_tiles.view(ny, nx, tile_size, tile_size)
        .permute(0, 2, 1, 3)
        .reshape(ny * tile_size, nx * tile_size)[:height, :width]
        .contiguous()
    )

    return RenderOutput(
        rgb=rgb_img,
        depth=depth_img,
        alpha=alpha_img,
        means2d=means2d_all,
        radii=radii_full,
        depths_cam=z,
        visible_mask=visible_full,
        backend_used="torch_tile",
    )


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
    distloss: bool = False,
    depth_mode: str = "median",
) -> BatchRenderOutput:
    """Native CUDA 2D Gaussian Splatting (surfel) rasterizer returning RGB, median/expected depth, normals, and distortion."""
    import gsplat

    dev = means.device
    n = means.size(0)
    T_b = T_w2c.unsqueeze(0) if T_w2c.ndim == 2 else T_w2c
    c = T_b.size(0)
    K_b = K.unsqueeze(0).expand(c, 3, 3) if K.ndim == 2 else K
    bg = _prepare_bg(bg_color, c, dev)

    if n == 0:
        z_img = torch.zeros((c, height, width), device=dev, dtype=torch.float32)
        z_nrm = torch.zeros((c, height, width, 3), device=dev, dtype=torch.float32)
        return BatchRenderOutput(
            rgb=bg.expand(c, height, width, 3).clone(),
            depth=z_img,
            alpha=z_img.clone(),
            means2d=torch.zeros((c, 0, 2), device=dev, dtype=torch.float32),
            radii=torch.zeros((c, 0), device=dev, dtype=torch.float32),
            depths_cam=torch.zeros((c, 0), device=dev, dtype=torch.float32),
            visible_mask=torch.zeros((c, 0), dtype=torch.bool, device=dev),
            backend_used="gsplat_2dgs",
            median_depth=z_img.clone(),
            normals=z_nrm,
            normals_from_depth=z_nrm.clone(),
            distort=z_img.clone(),
        )

    qf = quats.float()
    qn = (qf / torch.sqrt((qf * qf).sum(dim=-1, keepdim=True) + 1e-12)).contiguous()
    scales = (torch.exp(log_scales.float().clamp(-10.0, 4.5)) * float(scale_blur_factor)).contiguous()
    op = torch.sigmoid(opacity_logits.float().reshape(-1)).contiguous()
    eps2d = 0.3 * float(scale_blur_factor * scale_blur_factor)
    rmode = "RGB+ED" if (need_depth or distloss) else "RGB"
    # Note: gsplat 1.5.3 rasterization_2dgs has a known SH-indexing bug when packed=True, so keep packed=False here
    # and cap B<=2 on <=24GB GPUs (achieves 36-52 views/s at <2GB VRAM on RTX 3090).
    renders, alphas, r_normals, r_normals_depth, r_distort, r_median, meta = gsplat.rasterization_2dgs(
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
        packed=False,
        absgrad=False,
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
            need_depth=need_depth, distloss=distloss, depth_mode=depth_mode,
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
                    need_depth=need_depth, distloss=distloss, depth_mode=depth_mode,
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


_SSIM_KERNEL_CACHE: dict[tuple[int, str], Tensor] = {}


def _ssim_window(window_size: int, channels: int, device: torch.device) -> Tensor:
    key = (window_size, str(device))
    k = _SSIM_KERNEL_CACHE.get(key)
    if k is None:
        coords = torch.arange(window_size, device=device, dtype=torch.float32) - window_size // 2
        g = torch.exp(-(coords * coords) / (2.0 * 1.5 * 1.5))
        g = g / g.sum()
        w2d = (g[:, None] * g[None, :]).unsqueeze(0).unsqueeze(0)
        _SSIM_KERNEL_CACHE[key] = w2d
        k = w2d
    return k.expand(channels, 1, window_size, window_size).contiguous()


def ssim_score_batch(pred_bhwc: Tensor, target_bhwc: Tensor, window_size: int = 11) -> Tensor:
    """Pure-PyTorch differentiable batched SSIM map [B, H, W]."""
    x = pred_bhwc.permute(0, 3, 1, 2).float()
    y = target_bhwc.permute(0, 3, 1, 2).float()
    c = x.size(1)
    win = _ssim_window(window_size, c, x.device)
    pad = window_size // 2

    mu_x = F.conv2d(x, win, padding=pad, groups=c)
    mu_y = F.conv2d(y, win, padding=pad, groups=c)
    mu_x2, mu_y2, mu_xy = mu_x * mu_x, mu_y * mu_y, mu_x * mu_y
    sig_x2 = F.conv2d(x * x, win, padding=pad, groups=c) - mu_x2
    sig_y2 = F.conv2d(y * y, win, padding=pad, groups=c) - mu_y2
    sig_xy = F.conv2d(x * y, win, padding=pad, groups=c) - mu_xy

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
