"""Pure-PyTorch differentiable tile 3DGS rasterizer fallback & shared render output dataclasses."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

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

    z_sub = z[vis_idx_raw]
    order = torch.argsort(z_sub)
    idx_sorted = vis_idx_raw[order]
    p_vis = p_cam[idx_sorted]
    zv = p_vis[:, 2]
    xy_vis = means2d_all[idx_sorted]

    # Exact principal-point-aware Jacobian frustum clamp (identical to +-1.3*0.5*W/fx when centered, exact for K_crop tiles!)
    fx_c = fx.detach().clamp_min(1.0)
    fy_c = fy.detach().clamp_min(1.0)
    cx_d, cy_d = cx.detach(), cy.detach()
    lim_x_lo = (-cx_d - 0.15 * float(width)) / fx_c
    lim_x_hi = (float(width) - cx_d + 0.15 * float(width)) / fx_c
    lim_y_lo = (-cy_d - 0.15 * float(height)) / fy_c
    lim_y_hi = (float(height) - cy_d + 0.15 * float(height)) / fy_c
    xz = (p_vis[:, 0] / zv).clamp(lim_x_lo, lim_x_hi)
    yz = (p_vis[:, 1] / zv).clamp(lim_y_lo, lim_y_hi)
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

    m_act = xy_act.size(0)
    xy_pad = torch.cat((xy_act, torch.zeros((1, 2), device=dev)), dim=0)
    conic_pad = torch.cat((conic_act, torch.zeros((1, 3), device=dev)), dim=0)
    z_pad = torch.cat((z_act, torch.ones(1, device=dev)), dim=0)
    op_pad = torch.cat((op_act, torch.zeros(1, device=dev)), dim=0)
    col_pad = torch.cat((colors_act, torch.zeros((1, 3), device=dev)), dim=0)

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

    ox = torch.arange(tile_size, device=dev, dtype=torch.float32) + 0.5
    oy = torch.arange(tile_size, device=dev, dtype=torch.float32) + 0.5
    py_l, px_l = torch.meshgrid(oy, ox, indexing="ij")
    px_l = px_l.reshape(-1)
    py_l = py_l.reshape(-1)
    p_tile = tile_size * tile_size

    rgb_tiles = bg.view(1, 1, 3).expand(t_total, p_tile, 3).clone()
    depth_tiles = torch.zeros((t_total, p_tile), device=dev, dtype=torch.float32)
    alpha_tiles = torch.zeros((t_total, p_tile), device=dev, dtype=torch.float32)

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
            )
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
