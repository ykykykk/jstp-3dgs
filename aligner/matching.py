"""Pure-PyTorch GPU Multi-Scale DoG + Sub-Pixel RootSIFT, Batched Lowe Matching, LO-F-RANSAC & Focal Sweep."""
import math

import torch
from torch import Tensor
from torch.nn import functional as F

from ..geometry import se3_from_rt, triangulate_points


def _gaussian_1d_kernel(sigma: float, device: torch.device, dtype: torch.dtype = torch.float32) -> Tensor:
    radius = max(1, int(math.ceil(3.0 * sigma)))
    x = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    k = torch.exp(-(x * x) / (2.0 * sigma * sigma))
    return k / k.sum()


def _gauss_blur_b1hw(img: Tensor, sigma: float) -> Tensor:
    if sigma < 0.15:
        return img
    k = _gaussian_1d_kernel(sigma, img.device, img.dtype)
    r = k.numel() // 2
    # Clamp pad radius if spatial dim is tiny
    h, w = img.shape[-2], img.shape[-1]
    pad_w = min(r, max(0, w - 1))
    pad_h = min(r, max(0, h - 1))
    x = F.pad(img, (r, r, 0, 0), mode="reflect" if pad_w >= r else "replicate")
    x = F.conv2d(x, k.view(1, 1, 1, -1))
    x = F.pad(x, (0, 0, r, r), mode="reflect" if pad_h >= r else "replicate")
    return F.conv2d(x, k.view(1, 1, -1, 1))


def _build_sift_spatial_basis(device: torch.device) -> Tensor:
    """Precompute [16, 256] fixed Gaussian-weighted bilinear spatial weights over 4x4 SIFT cells."""
    # Sample coordinates p in [-7.5, -6.5, ..., +7.5] mapped onto cell centers [-6, -2, +2, +6] -> c in [0, 1, 2, 3]
    pts_1d = torch.arange(-7.5, 8.0, 1.0, device=device, dtype=torch.float32)  # [16]
    py, px = torch.meshgrid(pts_1d, pts_1d, indexing="ij")
    px = px.reshape(256)
    py = py.reshape(256)
    gauss_w = torch.exp(-(px * px + py * py) / (2.0 * 8.0 * 8.0))  # sigma = 8.0 samples = 0.5 * 16

    cx_cont = (px + 8.0) / 4.0 - 0.5  # in [-0.375, 3.375]
    cy_cont = (py + 8.0) / 4.0 - 0.5
    W = torch.zeros((16, 256), device=device, dtype=torch.float32)
    for cell_y in range(4):
        wy = (1.0 - (cy_cont - float(cell_y)).abs()).clamp_min(0.0)
        for cell_x in range(4):
            wx = (1.0 - (cx_cont - float(cell_x)).abs()).clamp_min(0.0)
            W[cell_y * 4 + cell_x] = wx * wy * gauss_w
    return W  # [16, 256]


def _extract_sift_from_batch_chunk(
    rgb_bhwc: Tensor,
    orig_w: int,
    orig_h: int,
    *,
    max_keypoints: int,
    max_side: int,
    contrast_thresh: float,
    edge_thresh: float,
) -> list[tuple[Tensor, Tensor, Tensor, Tensor]]:
    dev = rgb_bhwc.device
    b = rgb_bhwc.size(0)
    gray = (0.299 * rgb_bhwc[..., 0] + 0.587 * rgb_bhwc[..., 1] + 0.114 * rgb_bhwc[..., 2]).unsqueeze(1).float()

    # Cap working image longest side while recording exact coordinate ratio to original image
    h_in, w_in = gray.shape[2], gray.shape[3]
    if max_side > 0 and max(h_in, w_in) > max_side:
        sc = float(max_side) / float(max(h_in, w_in))
        w_work = max(16, int(round(w_in * sc)))
        h_work = max(16, int(round(h_in * sc)))
        gray = F.interpolate(gray, size=(h_work, w_work), mode="bilinear", align_corners=False, antialias=True)
    else:
        w_work, h_work = w_in, h_in

    # Upsample 2x for small/medium images (<= 960 px) so octave-0 recovers crisp fine corners
    upsample = 2.0 if max(w_work, h_work) <= 960 else 1.0
    if upsample > 1.0:
        base_img = F.interpolate(gray, scale_factor=upsample, mode="bilinear", align_corners=False)
        sigma_assumed = 0.5 * upsample
    else:
        base_img = gray
        sigma_assumed = 0.5

    sigma0 = 1.6
    n_intervals = 3
    n_scales = n_intervals + 3  # 6 Gaussian levels -> 5 DoG layers -> 3 inner scale layers
    k_factor = 2.0 ** (1.0 / float(n_intervals))
    sigmas = [sigma0 * (k_factor ** s) for s in range(n_scales)]
    diff_sigmas = [math.sqrt(max(1e-6, sigmas[0] ** 2 - sigma_assumed ** 2))]
    for s in range(1, n_scales):
        diff_sigmas.append(math.sqrt(max(1e-6, sigmas[s] ** 2 - sigmas[s - 1] ** 2)))

    min_dim0 = min(base_img.shape[2], base_img.shape[3])
    num_octaves = max(2, min(5, int(math.floor(math.log2(max(16, min_dim0)))) - 3))

    # Build Gaussian & DoG pyramids + scale gradients
    oct_gauss: list[list[Tensor]] = []
    oct_dogs: list[Tensor] = []  # each [B, 5, H_o, W_o]
    cur = _gauss_blur_b1hw(base_img, diff_sigmas[0])
    for _o in range(num_octaves):
        if min(cur.shape[2], cur.shape[3]) < 12:
            break
        levels = [cur]
        for s in range(1, n_scales):
            levels.append(_gauss_blur_b1hw(levels[-1], diff_sigmas[s]))
        dogs = torch.cat([levels[s + 1] - levels[s] for s in range(n_scales - 1)], dim=1)  # [B, 5, H_o, W_o]
        oct_gauss.append(levels)
        oct_dogs.append(dogs)
        cur = levels[n_intervals][:, :, ::2, ::2]

    edge_limit = ((edge_thresh + 1.0) ** 2) / edge_thresh
    spatial_basis = _build_sift_spatial_basis(dev)  # [16, 256]

    # Precompute Descriptor 16x16 relative grid
    pts_1d = torch.arange(-7.5, 8.0, 1.0, device=dev, dtype=torch.float32) * 0.75  # total span [-5.625, +5.625] * sigma
    ry_grid, rx_grid = torch.meshgrid(pts_1d, pts_1d, indexing="ij")
    rx_flat = rx_grid.reshape(1, 256)
    ry_flat = ry_grid.reshape(1, 256)

    # Precompute 11x11 orientation window offsets in units of sigma
    ori_1d = torch.linspace(-4.0, 4.0, 11, device=dev, dtype=torch.float32)
    oy_grid, ox_grid = torch.meshgrid(ori_1d, ori_1d, indexing="ij")
    ox_ori = ox_grid.reshape(1, 121)
    oy_ori = oy_grid.reshape(1, 121)
    gauss_ori = torch.exp(-(ox_ori * ox_ori + oy_ori * oy_ori) / (2.0 * 1.5 * 1.5))  # [1, 121]

    def _run_with_contrast(c_thr: float) -> list[tuple[Tensor, Tensor, Tensor, Tensor]]:
        prelim_thr = 0.5 * (c_thr / float(n_intervals))
        eff_thr = c_thr / float(n_intervals)

        per_view_xy: list[list[Tensor]] = [[] for _ in range(b)]
        per_view_desc: list[list[Tensor]] = [[] for _ in range(b)]
        per_view_sc: list[list[Tensor]] = [[] for _ in range(b)]
        # Also accumulate 16-cell spatial intensity/gradient stats for global retrieval descriptor
        per_view_global_acc = torch.zeros((b, 128), device=dev, dtype=torch.float32)

        for o_idx, (levels, dog) in enumerate(zip(oct_gauss, oct_dogs, strict=True)):
            _, n_dog, ho, wo = dog.shape
            if ho < 8 or wo < 8 or n_dog < 3:
                continue

            # 3x3x3 extrema via max_pool3d on [B, 1, D, H, W]
            dog_5d = dog.unsqueeze(1)
            mx_pos = F.max_pool3d(dog_5d, kernel_size=3, stride=1, padding=1)[:, 0]
            mx_neg = F.max_pool3d(-dog_5d, kernel_size=3, stride=1, padding=1)[:, 0]
            inner_max = (dog >= mx_pos - 1e-12) & (dog > prelim_thr)
            inner_min = ((-dog) >= mx_neg - 1e-12) & ((-dog) > prelim_thr)
            is_ext = inner_max | inner_min

            # Exclude outer scale slices & 2-px border
            valid_box = torch.zeros((ho, wo), dtype=torch.bool, device=dev)
            b_mar = 2 if min(ho, wo) >= 12 else 1
            valid_box[b_mar : ho - b_mar, b_mar : wo - b_mar] = True
            is_ext[:, 0, :, :] = False
            is_ext[:, n_dog - 1, :, :] = False
            is_ext = is_ext & valid_box.view(1, 1, ho, wo)

            cand_idx = is_ext.nonzero(as_tuple=False)  # [N_cand, 4]: (bi, s, y, x)
            if cand_idx.size(0) == 0:
                continue

            bi = cand_idx[:, 0]
            si = cand_idx[:, 1]
            yi = cand_idx[:, 2]
            xi = cand_idx[:, 3]

            # 3D quadratic Taylor sub-pixel localization (+ optional 1 recenter step)
            for _step_t in range(2):
                ym = (yi - 1).clamp(0, ho - 1)
                yp = (yi + 1).clamp(0, ho - 1)
                xm = (xi - 1).clamp(0, wo - 1)
                xp = (xi + 1).clamp(0, wo - 1)
                sm = (si - 1).clamp(0, n_dog - 1)
                sp = (si + 1).clamp(0, n_dog - 1)

                v0 = dog[bi, si, yi, xi]
                dx = 0.5 * (dog[bi, si, yi, xp] - dog[bi, si, yi, xm])
                dy = 0.5 * (dog[bi, si, yp, xi] - dog[bi, si, ym, xi])
                ds = 0.5 * (dog[bi, sp, yi, xi] - dog[bi, sm, yi, xi])

                dxx = dog[bi, si, yi, xp] - 2.0 * v0 + dog[bi, si, yi, xm]
                dyy = dog[bi, si, yp, xi] - 2.0 * v0 + dog[bi, si, ym, xi]
                dss = dog[bi, sp, yi, xi] - 2.0 * v0 + dog[bi, sm, yi, xi]
                dxy = 0.25 * (
                    dog[bi, si, yp, xp] - dog[bi, si, yp, xm] - dog[bi, si, ym, xp] + dog[bi, si, ym, xm]
                )
                dxs = 0.25 * (
                    dog[bi, sp, yi, xp] - dog[bi, sp, yi, xm] - dog[bi, sm, yi, xp] + dog[bi, sm, yi, xm]
                )
                dys = 0.25 * (
                    dog[bi, sp, yp, xi] - dog[bi, sp, ym, xi] - dog[bi, sm, yp, xi] + dog[bi, sm, ym, xi]
                )

                H = torch.stack(
                    (
                        torch.stack((dxx, dxy, dxs), dim=-1),
                        torch.stack((dxy, dyy, dys), dim=-1),
                        torch.stack((dxs, dys, dss), dim=-1),
                    ),
                    dim=-2,
                ).double()  # [N, 3, 3]
                g_t = torch.stack((dx, dy, ds), dim=-1).double()  # [N, 3]
                # Regularize tiny singular Hessians safely before batch solve
                H_reg = H + torch.eye(3, device=dev, dtype=torch.float64).unsqueeze(0) * 1e-10
                try:
                    delta = torch.linalg.solve(H_reg, -g_t).float()
                except RuntimeError:
                    delta = torch.linalg.lstsq(H_reg, (-g_t).unsqueeze(-1)).solution.squeeze(-1).float()

                if _step_t == 0:
                    need_recenter = (
                        (delta[:, 0].abs() > 0.5) | (delta[:, 1].abs() > 0.5) | (delta[:, 2].abs() > 0.5)
                    ) & (delta.abs().amax(dim=-1) < 1.5)
                    if not need_recenter.any():
                        break
                    xi = (xi + delta[:, 0].round().long().clamp(-1, 1) * need_recenter.long()).clamp(1, wo - 2)
                    yi = (yi + delta[:, 1].round().long().clamp(-1, 1) * need_recenter.long()).clamp(1, ho - 2)
                    si = (si + delta[:, 2].round().long().clamp(-1, 1) * need_recenter.long()).clamp(1, n_dog - 2)

            v_fin = dog[bi, si, yi, xi]
            d_hat = v_fin + 0.5 * (
                delta[:, 0] * 0.5 * (dog[bi, si, yi, (xi + 1).clamp(0, wo - 1)] - dog[bi, si, yi, (xi - 1).clamp(0, wo - 1)])
                + delta[:, 1] * 0.5 * (dog[bi, si, (yi + 1).clamp(0, ho - 1), xi] - dog[bi, si, (yi - 1).clamp(0, ho - 1), xi])
                + delta[:, 2] * 0.5 * (dog[bi, (si + 1).clamp(0, n_dog - 1), yi, xi] - dog[bi, (si - 1).clamp(0, n_dog - 1), yi, xi])
            )
            tr_xy = dxx + dyy
            det_xy = dxx * dyy - dxy * dxy
            s_cont = si.float() + delta[:, 2]
            ok_loc = (
                torch.isfinite(delta).all(dim=-1)
                & (delta[:, 0].abs() <= 0.6)
                & (delta[:, 1].abs() <= 0.6)
                & (delta[:, 2].abs() <= 0.6)
                & (d_hat.abs() >= eff_thr)
                & (det_xy > 1e-10)
                & ((tr_xy * tr_xy) < edge_limit * det_xy)
                & (s_cont >= 0.5)
                & (s_cont <= float(n_dog - 1.5))
            )
            if not ok_loc.any():
                continue

            bi = bi[ok_loc]
            si_k = si[ok_loc]
            xf = xi[ok_loc].float() + delta[ok_loc, 0]
            yf = yi[ok_loc].float() + delta[ok_loc, 1]
            sc_f = d_hat[ok_loc].abs()
            sigma_oct = sigma0 * torch.pow(2.0, (si_k.float() + delta[ok_loc, 2]) / float(n_intervals))

            # Map exact continuous octave coord to original image corner-0 coord (matching gsplat/COLMAP)
            pow2 = float(1 << o_idx)
            x_orig = ((xf * pow2 + 0.5) / upsample) * (float(orig_w) / float(w_work))
            y_orig = ((yf * pow2 + 0.5) / upsample) * (float(orig_h) / float(h_work))
            in_bounds = (x_orig >= 0.5) & (x_orig <= float(orig_w) - 0.5) & (y_orig >= 0.5) & (y_orig <= float(orig_h) - 0.5)
            if not in_bounds.any():
                continue

            bi = bi[in_bounds]
            si_k = si_k[in_bounds]
            xf = xf[in_bounds]
            yf = yf[in_bounds]
            x_orig = x_orig[in_bounds]
            y_orig = y_orig[in_bounds]
            sc_f = sc_f[in_bounds]
            sigma_oct = sigma_oct[in_bounds]

            # Cap raw per-octave detections to keep descriptor cost bounded on extreme textures
            if max_keypoints > 0 and bi.numel() > b * max_keypoints * 3:
                keep_cap: list[Tensor] = []
                cap_per_b = max(256, max_keypoints * 3)
                for bv in range(b):
                    m_bv = (bi == bv).nonzero(as_tuple=False).squeeze(-1)
                    if m_bv.numel() > cap_per_b:
                        tk = torch.topk(sc_f[m_bv], k=cap_per_b).indices
                        keep_cap.append(m_bv[tk])
                    elif m_bv.numel() > 0:
                        keep_cap.append(m_bv)
                if keep_cap:
                    c_all = torch.cat(keep_cap, dim=0)
                    bi, si_k = bi[c_all], si_k[c_all]
                    xf, yf = xf[c_all], yf[c_all]
                    x_orig, y_orig = x_orig[c_all], y_orig[c_all]
                    sc_f, sigma_oct = sc_f[c_all], sigma_oct[c_all]

            # Process orientation + 128D RootSIFT grouped by discrete scale level
            for s_lev in sorted(si_k.unique().tolist()):
                ms = si_k == int(s_lev)
                k_s = int(ms.sum().item())
                if k_s == 0:
                    continue
                L_img = levels[int(s_lev)]  # [B, 1, ho, wo]
                gx_map = 0.5 * F.pad(L_img[:, :, :, 2:] - L_img[:, :, :, :-2], (1, 1, 0, 0), mode="replicate")
                gy_map = 0.5 * F.pad(L_img[:, :, 2:, :] - L_img[:, :, :-2, :], (0, 0, 1, 1), mode="replicate")
                gxy_map = torch.cat((gx_map, gy_map), dim=1)  # [B, 2, ho, wo]

                bi_s = bi[ms]
                xf_s = xf[ms]
                yf_s = yf[ms]
                sig_s = sigma_oct[ms]

                # 1. Dominant orientation (36 bins) per keypoint via batched grid_sample
                # Sample per batch index b to keep grid_sample input size [1, 2, ho, wo] cleanly vectorized
                theta_s = torch.zeros(k_s, device=dev, dtype=torch.float32)
                desc_s = torch.zeros((k_s, 128), device=dev, dtype=torch.float32)

                for bv in range(b):
                    mb = bi_s == bv
                    if not mb.any():
                        continue
                    idx_b = mb.nonzero(as_tuple=False).squeeze(-1)
                    kb = idx_b.numel()
                    xb = xf_s[idx_b].unsqueeze(-1)
                    yb = yf_s[idx_b].unsqueeze(-1)
                    sb = sig_s[idx_b].unsqueeze(-1)

                    xs_o = xb + ox_ori * sb  # [Kb, 121]
                    ys_o = yb + oy_ori * sb
                    gx_n = ((xs_o + 0.5) * 2.0 / float(wo)) - 1.0
                    gy_n = ((ys_o + 0.5) * 2.0 / float(ho)) - 1.0
                    grid_o = torch.stack((gx_n, gy_n), dim=-1).unsqueeze(0)  # [1, Kb, 121, 2]
                    samp_o = F.grid_sample(gxy_map[bv : bv + 1], grid_o, mode="bilinear", padding_mode="zeros", align_corners=False)[0]
                    # [2, Kb, 121]
                    gx_o = samp_o[0]
                    gy_o = samp_o[1]
                    mag_o = torch.sqrt(gx_o * gx_o + gy_o * gy_o + 1e-16) * gauss_ori
                    ang_o = torch.atan2(gy_o, gx_o) % (2.0 * math.pi)  # [Kb, 121]
                    bin_f = ang_o * (36.0 / (2.0 * math.pi))
                    b0 = torch.floor(bin_f).long() % 36
                    b1 = (b0 + 1) % 36
                    frac = bin_f - torch.floor(bin_f)
                    hist = torch.zeros((kb, 36), device=dev, dtype=torch.float32)
                    hist.scatter_add_(1, b0, mag_o * (1.0 - frac))
                    hist.scatter_add_(1, b1, mag_o * frac)
                    # Circular smooth [0.25, 0.5, 0.25] x2
                    for _ in range(2):
                        hist = 0.25 * torch.roll(hist, 1, dims=1) + 0.5 * hist + 0.25 * torch.roll(hist, -1, dims=1)
                    pk_b = hist.argmax(dim=-1)
                    rows_kb = torch.arange(kb, device=dev)
                    hl = hist[rows_kb, (pk_b - 1) % 36]
                    hc = hist[rows_kb, pk_b]
                    hr = hist[rows_kb, (pk_b + 1) % 36]
                    denom_p = 2.0 * (hl - 2.0 * hc + hr)
                    off_p = torch.where(denom_p.abs() > 1e-8, (hl - hr) / denom_p, torch.zeros_like(hc)).clamp(-0.5, 0.5)
                    th_b = ((pk_b.float() + off_p) * (2.0 * math.pi / 36.0))
                    theta_s[idx_b] = th_b

                    # 2. Rotated 16x16 RootSIFT descriptor
                    cos_t = torch.cos(th_b).unsqueeze(-1)
                    sin_t = torch.sin(th_b).unsqueeze(-1)
                    dx_r = (cos_t * rx_flat - sin_t * ry_flat) * sb
                    dy_r = (sin_t * rx_flat + cos_t * ry_flat) * sb
                    xs_d = xb + dx_r  # [Kb, 256]
                    ys_d = yb + dy_r
                    grid_d = torch.stack(
                        (((xs_d + 0.5) * 2.0 / float(wo)) - 1.0, ((ys_d + 0.5) * 2.0 / float(ho)) - 1.0),
                        dim=-1,
                    ).unsqueeze(0)  # [1, Kb, 256, 2]
                    samp_d = F.grid_sample(gxy_map[bv : bv + 1], grid_d, mode="bilinear", padding_mode="zeros", align_corners=False)[0]
                    gx_d = samp_d[0]
                    gy_d = samp_d[1]
                    # Rotate gradient into canonical keypoint orientation
                    gxr = cos_t * gx_d + sin_t * gy_d
                    gyr = -sin_t * gx_d + cos_t * gy_d
                    mag_d = torch.sqrt(gxr * gxr + gyr * gyr + 1e-16)
                    ang_r = torch.atan2(gyr, gxr) % (2.0 * math.pi)
                    ob_f = ang_r * (8.0 / (2.0 * math.pi))
                    ob0 = torch.floor(ob_f).long() % 8
                    ob1 = (ob0 + 1) % 8
                    ofrac = ob_f - torch.floor(ob_f)

                    ori_votes = torch.zeros((kb, 256, 8), device=dev, dtype=torch.float32)
                    ori_votes.scatter_add_(2, ob0.unsqueeze(-1), (mag_d * (1.0 - ofrac)).unsqueeze(-1))
                    ori_votes.scatter_add_(2, ob1.unsqueeze(-1), (mag_d * ofrac).unsqueeze(-1))
                    # Spatial accumulation [16, 256] x [Kb, 256, 8] -> [Kb, 16, 8] -> [Kb, 128]
                    raw_desc = torch.einsum("sp,kpo->kso", spatial_basis, ori_votes).reshape(kb, 128)
                    raw_desc = F.normalize(raw_desc, dim=-1).clamp(max=0.2)
                    sift_n = F.normalize(raw_desc, dim=-1)
                    # RootSIFT normalization: L1-normalized sqrt (equivalent to L2 normalize(sqrt(sift_L1)))
                    rootsift = F.normalize(sift_n.clamp_min(0.0).sqrt(), dim=-1)
                    desc_s[idx_b] = rootsift
                    per_view_global_acc[bv] = per_view_global_acc[bv] + rootsift.mean(dim=0)

                xy_s = torch.stack((x_orig[ms], y_orig[ms]), dim=-1)
                for bv in range(b):
                    mb = bi_s == bv
                    if mb.any():
                        per_view_xy[bv].append(xy_s[mb])
                        per_view_desc[bv].append(desc_s[mb])
                        per_view_sc[bv].append(sc_f[ms][mb])

        results: list[tuple[Tensor, Tensor, Tensor, Tensor]] = []
        gx_img = (gray[:, 0, :, 1:] - gray[:, 0, :, :-1]).abs()
        gy_img = (gray[:, 0, 1:, :] - gray[:, 0, :-1, :]).abs()
        grad_mag_img = F.pad(gx_img, (0, 1, 0, 0)) + F.pad(gy_img, (0, 0, 0, 1))
        pooled_grid = F.adaptive_avg_pool2d(grad_mag_img.unsqueeze(1), (4, 4)).reshape(b, 16)
        rgb_grid = F.adaptive_avg_pool2d(rgb_bhwc.permute(0, 3, 1, 2).float(), (4, 4)).reshape(b, 48)

        for bv in range(b):
            if per_view_xy[bv]:
                xy_all = torch.cat(per_view_xy[bv], dim=0)
                desc_all = torch.cat(per_view_desc[bv], dim=0)
                sc_all = torch.cat(per_view_sc[bv], dim=0)
                # Deduplicate near-identical peaks at overlapping octave scales & balance across 16x12 grid cells
                if max_keypoints > 0 and xy_all.size(0) > max_keypoints:
                    n_gx, n_gy = 16, 12
                    cx_i = (xy_all[:, 0] * (n_gx / max(1.0, float(orig_w)))).long().clamp(0, n_gx - 1)
                    cy_i = (xy_all[:, 1] * (n_gy / max(1.0, float(orig_h)))).long().clamp(0, n_gy - 1)
                    cell_id = cy_i * n_gx + cx_i
                    order_sc = torch.argsort(sc_all, descending=True)
                    cell_sorted = cell_id[order_sc].cpu().tolist()
                    per_cell_cap = max(2, math.ceil(1.5 * max_keypoints / float(n_gx * n_gy)))
                    counts = [0] * (n_gx * n_gy)
                    picked_ord: list[int] = []
                    for pos_o, cid in enumerate(cell_sorted):
                        if counts[cid] < per_cell_cap:
                            counts[cid] += 1
                            picked_ord.append(pos_o)
                    picked_idx = order_sc[torch.tensor(picked_ord, device=dev, dtype=torch.long)]
                    if picked_idx.numel() > max_keypoints:
                        top_f = torch.topk(sc_all[picked_idx], k=max_keypoints).indices
                        picked_idx = picked_idx[top_f]
                    elif picked_idx.numel() < max_keypoints and picked_idx.numel() < xy_all.size(0):
                        # Top off with remaining strongest keypoints globally
                        used = torch.zeros(xy_all.size(0), dtype=torch.bool, device=dev)
                        used[picked_idx] = True
                        rem_idx = (~used).nonzero(as_tuple=False).squeeze(-1)
                        need = min(max_keypoints - picked_idx.numel(), rem_idx.numel())
                        if need > 0:
                            top_rem = torch.topk(sc_all[rem_idx], k=need).indices
                            picked_idx = torch.cat((picked_idx, rem_idx[top_rem]), dim=0)
                    xy_all = xy_all[picked_idx]
                    desc_all = desc_all[picked_idx]
                    sc_all = sc_all[picked_idx]
                desc_store = desc_all.to(torch.float16 if dev.type == "cuda" else torch.float32)
            else:
                xy_all = torch.zeros((0, 2), device=dev, dtype=torch.float32)
                desc_store = torch.zeros((0, 128), device=dev, dtype=torch.float16 if dev.type == "cuda" else torch.float32)
                sc_all = torch.zeros(0, device=dev, dtype=torch.float32)

            # Build normalized 64-D visual retrieval descriptor combining pooled RootSIFT + spatial color/grad
            rs_proj = per_view_global_acc[bv].view(16, 8).mean(dim=1)
            g_vec = torch.cat((F.normalize(per_view_global_acc[bv], dim=0), F.normalize(rgb_grid[bv], dim=0), F.normalize(pooled_grid[bv], dim=0), rs_proj), dim=0)
            g_desc = F.normalize(g_vec, dim=0)
            results.append((xy_all, desc_store, sc_all, g_desc))
        return results

    res = _run_with_contrast(contrast_thresh)
    min_got = min(r[0].size(0) for r in res) if res else 0
    if min_got < 96:
        res_low = _run_with_contrast(min(0.004, 0.25 * contrast_thresh))
        merged: list[tuple[Tensor, Tensor, Tensor, Tensor]] = []
        for r0, r1 in zip(res, res_low, strict=True):
            merged.append(r1 if r1[0].size(0) > r0[0].size(0) else r0)
        return merged
    return res


@torch.no_grad()
def extract_rootsift_keypoints_batch(
    images_or_tensor,
    *,
    max_keypoints: int = 4096,
    max_side: int = 1600,
    contrast_thresh: float = 0.015,
    edge_thresh: float = 10.0,
    batch_size: int = 8,
    device: torch.device | None = None,
) -> list[tuple[Tensor, Tensor, Tensor, Tensor]]:
    """Extract GPU-batched multi-scale DoG + sub-pixel 128-D RootSIFT features per image."""
    is_store = hasattr(images_or_tensor, "sample_rgb_batch")
    if is_store:
        n = len(images_or_tensor)
        orig_w = int(images_or_tensor.width)
        orig_h = int(images_or_tensor.height)
        dev = device or images_or_tensor.device
    else:
        n, orig_h, orig_w, _ = images_or_tensor.shape
        dev = device or images_or_tensor.device

    # Keep per-chunk work bounded cleanly on both small CPUs and large GPUs
    px_area = max(1, orig_w * orig_h)
    auto_bs = max(1, min(batch_size, 12 if px_area <= 500_000 else (6 if px_area <= 1_500_000 else 3)))
    if dev.type != "cuda":
        auto_bs = max(1, min(auto_bs, 4))

    compact = n > 32
    log_every = max(100, n // 10) if n >= 200 else 0
    out: list[tuple[Tensor, Tensor, Tensor, Tensor]] = []
    for i0 in range(0, n, auto_bs):
        i1 = min(n, i0 + auto_bs)
        if is_store:
            rgb_b = images_or_tensor.sample_rgb_batch(list(range(i0, i1)), scale="full", device=dev)
        else:
            rgb_b = images_or_tensor[i0:i1].to(dev, dtype=torch.float32)

        chunk_res = _extract_sift_from_batch_chunk(
            rgb_b,
            orig_w,
            orig_h,
            max_keypoints=max_keypoints,
            max_side=max_side,
            contrast_thresh=contrast_thresh,
            edge_thresh=edge_thresh,
        )
        for xy, desc, sc, g_desc in chunk_res:
            if compact:
                out.append((xy.detach().cpu().float(), desc.detach().cpu(), sc.detach().cpu().float(), g_desc.detach().to(dev)))
            else:
                out.append((xy.detach(), desc.detach(), sc.detach(), g_desc.detach()))
        if log_every > 0 and ((i1 == n) or (i0 // log_every) < (i1 // log_every)):
            print(f"[Stage 1/3 RootSIFT] extracted {i1}/{n} views", flush=True)
    return out


@torch.no_grad()
def match_rootsift_pairs_gpu(
    sift_xy: list[Tensor],
    sift_desc: list[Tensor],
    sift_score: list[Tensor],
    pairs: list[tuple[int, int]],
    *,
    dev: torch.device,
    ratio_thresh: float = 0.80,
    max_matches: int = 1024,
    batch_size: int = 32,
) -> dict[tuple[int, int], tuple[Tensor, Tensor, Tensor, Tensor, Tensor]]:
    """Batched mutual-NN + bidirectional Lowe ratio test on 128-D RootSIFT descriptors."""
    if not pairs:
        return {}
    v = len(sift_xy)
    k_max = max((xy.size(0) for xy in sift_xy), default=0)
    if k_max < 8:
        return {}

    mat_dtype = torch.float16 if dev.type == "cuda" else torch.float32
    xy_pad = torch.zeros((v, k_max, 2), device=dev, dtype=torch.float32)
    desc_pad = torch.zeros((v, k_max, 128), device=dev, dtype=mat_dtype)
    sc_pad = torch.zeros((v, k_max), device=dev, dtype=torch.float32)
    k_cnts = [0] * v
    for vi in range(v):
        k = sift_xy[vi].size(0)
        k_cnts[vi] = k
        if k > 0:
            xy_pad[vi, :k] = sift_xy[vi].to(dev, dtype=torch.float32)
            desc_pad[vi, :k] = F.normalize(sift_desc[vi].to(dev, dtype=torch.float32), dim=-1).to(mat_dtype)
            sc_pad[vi, :k] = sift_score[vi].to(dev, dtype=torch.float32)

    ratio_sq = float(ratio_thresh) ** 2
    rev_ratio_sq = float(min(0.92, ratio_thresh + 0.08)) ** 2
    eff_bs = max(1, min(batch_size, 16 if (dev.type != "cuda" and k_max > 512) else (24 if k_max >= 3000 else batch_size)))

    keep_cpu = len(pairs) > 2000
    log_every = max(500, len(pairs) // 10) if len(pairs) >= 2000 else 0
    out: dict[tuple[int, int], tuple[Tensor, Tensor, Tensor, Tensor, Tensor]] = {}
    for s0 in range(0, len(pairs), eff_bs):
        chunk = pairs[s0 : s0 + eff_bs]
        b = len(chunk)
        ia = torch.tensor([p[0] for p in chunk], device=dev, dtype=torch.long)
        jb = torch.tensor([p[1] for p in chunk], device=dev, dtype=torch.long)

        # Pad mask prevents invalid slots from winning top2
        cos_mat = torch.bmm(desc_pad[ia], desc_pad[jb].transpose(1, 2)).float()  # [B, K, K]
        for pi, (vi, vj) in enumerate(chunk):
            ka, kb = k_cnts[vi], k_cnts[vj]
            if ka < 8 or kb < 8:
                continue
            cm = cos_mat[pi, :ka, :kb]
            top2_ab = torch.topk(cm, k=2, dim=1)
            best_b = top2_ab.indices[:, 0]
            c1_ab = top2_ab.values[:, 0]
            c2_ab = top2_ab.values[:, 1]

            top2_ba = torch.topk(cm, k=2, dim=0)
            best_a = top2_ba.indices[0, :]
            c1_ba = top2_ba.values[0, :]
            c2_ba = top2_ba.values[1, :]

            idx_a = torch.arange(ka, device=dev)
            mutual = best_a[best_b] == idx_a
            if not mutual.any():
                continue

            ma = idx_a[mutual]
            mb = best_b[mutual]
            c1 = c1_ab[ma].clamp(-1.0, 1.0)
            c2_a = c2_ab[ma].clamp(-1.0, 1.0)
            c2_b = c2_ba[mb].clamp(-1.0, 1.0)
            d1_sq = (2.0 - 2.0 * c1).clamp_min(1e-7)
            d2a_sq = (2.0 - 2.0 * c2_a).clamp_min(1e-7)
            d2b_sq = (2.0 - 2.0 * c2_b).clamp_min(1e-7)

            pass_lowe = (d1_sq < ratio_sq * d2a_sq) & (d1_sq < rev_ratio_sq * d2b_sq) & (c1 > 0.50)
            if not pass_lowe.any():
                continue

            ma = ma[pass_lowe]
            mb = mb[pass_lowe]
            c1 = c1[pass_lowe]
            ratio_margin = (1.0 - torch.sqrt(d1_sq[pass_lowe] / d2a_sq[pass_lowe])).clamp_min(0.05)
            scores = c1 * (0.4 + 0.6 * ratio_margin) * (0.5 + 0.5 * (sc_pad[vi, ma] * sc_pad[vj, mb]).sqrt().clamp(0.0, 1.0))

            k_take = min(max_matches, ma.numel())
            top_idx = torch.topk(scores, k=k_take).indices
            idx_i = ma[top_idx]
            idx_j = mb[top_idx]
            pts_i = xy_pad[vi, idx_i].clone()
            pts_j = xy_pad[vj, idx_j].clone()
            sc_out = scores[top_idx].clamp_min(1e-3)
            if keep_cpu:
                out[(vi, vj)] = (idx_i.cpu(), idx_j.cpu(), pts_i.cpu(), pts_j.cpu(), sc_out.cpu())
            else:
                out[(vi, vj)] = (idx_i, idx_j, pts_i, pts_j, sc_out)
        done = min(len(pairs), s0 + b)
        if log_every > 0 and ((done == len(pairs)) or (s0 // log_every) < (done // log_every)):
            print(f"[Stage 1/3 PairMatch] {done}/{len(pairs)} pairs (matched={len(out)})", flush=True)
    return out


def _hartley_norm_2d(pts: Tensor) -> tuple[Tensor, Tensor]:
    """Normalize [..., N, 2] points in float64 to zero mean and sqrt(2) RMS distance."""
    p64 = pts.double()
    mean = p64.mean(dim=-2, keepdim=True)
    sh = p64 - mean
    rms = torch.sqrt(sh.square().sum(dim=-1).mean(dim=-1, keepdim=True).clamp_min(1e-12))
    s = math.sqrt(2.0) / rms
    normed = sh * s.unsqueeze(-1)
    if p64.ndim == 2:
        sv = s[0]
        mx, my = mean[0, 0], mean[0, 1]
        T = torch.zeros((3, 3), device=pts.device, dtype=torch.float64)
        T[0, 0] = sv
        T[1, 1] = sv
        T[0, 2] = -sv * mx
        T[1, 2] = -sv * my
        T[2, 2] = 1.0
        return normed, T
    b = p64.size(0)
    T = torch.zeros((b, 3, 3), device=pts.device, dtype=torch.float64)
    sv = s.squeeze(-1)
    T[:, 0, 0] = sv
    T[:, 1, 1] = sv
    T[:, 2, 2] = 1.0
    T[:, 0, 2] = -sv * mean[:, 0, 0]
    T[:, 1, 2] = -sv * mean[:, 0, 1]
    return normed, T


def _sampson_sq(pts1_px: Tensor, pts2_px: Tensor, F_mat: Tensor) -> Tensor:
    n = pts1_px.size(0)
    p1 = pts1_px.double()
    p2 = pts2_px.double()
    ones = torch.ones((n, 1), device=pts1_px.device, dtype=torch.float64)
    x1 = torch.cat((p1, ones), dim=-1)
    x2 = torch.cat((p2, ones), dim=-1)
    F64 = F_mat.double()
    if F64.ndim == 2:
        Fx1 = x1 @ F64.t()
        Ftx2 = x2 @ F64
        num = (x2 * Fx1).sum(dim=-1)
        denom = Fx1[:, 0].square() + Fx1[:, 1].square() + Ftx2[:, 0].square() + Ftx2[:, 1].square() + 1e-12
        return num.square() / denom
    Fx1 = torch.einsum("bij,nj->bni", F64, x1)
    Ftx2 = torch.einsum("bji,nj->bni", F64, x2)
    num = (Fx1 * x2.unsqueeze(0)).sum(dim=-1)
    denom = Fx1[..., 0].square() + Fx1[..., 1].square() + Ftx2[..., 0].square() + Ftx2[..., 1].square() + 1e-12
    return num.square() / denom


def _fit_fundamental_weighted(pts1_px: Tensor, pts2_px: Tensor, w: Tensor) -> Tensor | None:
    if pts1_px.size(0) < 8:
        return None
    p1_h, T1 = _hartley_norm_2d(pts1_px)
    p2_h, T2 = _hartley_norm_2d(pts2_px)
    x1, y1 = p1_h[:, 0], p1_h[:, 1]
    x2, y2 = p2_h[:, 0], p2_h[:, 1]
    ones = torch.ones_like(x1)
    A = torch.stack((x2 * x1, x2 * y1, x2, y2 * x1, y2 * y1, y2, x1, y1, ones), dim=-1)
    wt = w.double().clamp_min(1e-6).unsqueeze(-1)
    AtWA = A.t() @ (wt * A)
    try:
        _, eigvecs = torch.linalg.eigh(AtWA)
        Fh = eigvecs[:, 0].reshape(3, 3)
        U, S, Vh = torch.linalg.svd(Fh)
        Fh_r2 = U @ torch.diag(torch.stack((S[0], S[1], S.new_zeros(())))) @ Vh
        F_px = T2.t() @ Fh_r2 @ T1
        fn = F_px.norm()
        return (F_px / fn).float() if float(fn.item()) > 1e-12 else None
    except RuntimeError:
        return None


@torch.no_grad()
def estimate_fundamental_ransac(
    pts1_px: Tensor,
    pts2_px: Tensor,
    weights: Tensor | None = None,
    *,
    iters: int = 512,
    thresh_px: float = 2.5,
    min_inliers: int = 16,
    seed: int = 42,
) -> tuple[Tensor | None, Tensor, int]:
    """GPU-batched Hartley 8-pt Fundamental LO-RANSAC in pixel coordinates."""
    n = pts1_px.size(0)
    dev = pts1_px.device
    if n < max(8, min_inliers):
        return None, torch.zeros(n, dtype=torch.bool, device=dev), 0

    w = torch.ones(n, device=dev, dtype=torch.float32) if weights is None else weights.float().clamp_min(1e-4)
    gen = torch.Generator(device=dev).manual_seed(seed)
    p_sub = w / w.sum()
    idx = torch.multinomial(p_sub.expand(iters, -1), 8, replacement=False, generator=gen)

    p1_h, T1_h = _hartley_norm_2d(pts1_px[idx])
    p2_h, T2_h = _hartley_norm_2d(pts2_px[idx])
    x1, y1 = p1_h[..., 0], p1_h[..., 1]
    x2, y2 = p2_h[..., 0], p2_h[..., 1]
    ones = torch.ones_like(x1)
    A = torch.stack((x2 * x1, x2 * y1, x2, y2 * x1, y2 * y1, y2, x1, y1, ones), dim=-1)  # [B, 8, 9]
    _, eigvecs = torch.linalg.eigh(A.transpose(-1, -2) @ A)
    F_h = eigvecs[:, :, 0].reshape(iters, 3, 3)

    # Enforce rank-2 singularity in batched SVD
    U, S, Vh = torch.linalg.svd(F_h)
    S_r2 = torch.stack((S[:, 0], S[:, 1], torch.zeros_like(S[:, 2])), dim=-1)
    F_h_r2 = torch.bmm(U * S_r2.unsqueeze(1), Vh)
    F_cands = torch.bmm(T2_h.transpose(-1, -2), torch.bmm(F_h_r2, T1_h))

    t2 = float(thresh_px) ** 2
    errs = _sampson_sq(pts1_px, pts2_px, F_cands)  # [B, N] float64
    msac = ((1.0 - errs / t2).clamp_min(0.0) * w.double().unsqueeze(0)).sum(dim=-1)
    best_b = int(msac.argmax().item())

    F_best = F_cands[best_b]
    inl = errs[best_b] < t2
    best_msac = float(msac[best_b].item())

    # 2 rounds of IRLS LO-RANSAC refinement over all inliers
    for _ in range(2):
        if int(inl.sum().item()) < max(8, min_inliers):
            break
        e_in = errs[best_b] if _ == 0 else _sampson_sq(pts1_px, pts2_px, F_best)
        irls_w = w[inl] / (1.0 + e_in[inl].float() / t2).clamp_min(1.0)
        F_ref = _fit_fundamental_weighted(pts1_px[inl], pts2_px[inl], irls_w)
        if F_ref is None:
            break
        err_ref = _sampson_sq(pts1_px, pts2_px, F_ref)
        inl_ref = err_ref < t2
        msac_ref = float(((1.0 - err_ref / t2).clamp_min(0.0) * w.double()).sum().item())
        if msac_ref >= best_msac and int(inl_ref.sum().item()) >= min_inliers:
            best_msac = msac_ref
            F_best = F_ref.double()
            inl = inl_ref

    n_inl = int(inl.sum().item())
    if n_inl < min_inliers:
        return None, torch.zeros(n, dtype=torch.bool, device=dev), 0
    F_out = (F_best / F_best.norm().clamp_min(1e-12)).float().detach()
    return F_out, inl, n_inl


@torch.no_grad()
def estimate_homography_inlier_ratio(
    pts1_px: Tensor,
    pts2_px: Tensor,
    *,
    iters: int = 64,
    thresh_px: float = 3.0,
    seed: int = 42,
) -> float:
    """Fast batched 4-pt DLT Homography RANSAC returning H-inlier / total ratio (detects degenerate planar pairs)."""
    n = pts1_px.size(0)
    dev = pts1_px.device
    if n < 8:
        return 1.0
    gen = torch.Generator(device="cpu").manual_seed(seed)
    idx = torch.multinomial(torch.ones((iters, n), device="cpu"), 4, replacement=False, generator=gen).to(dev)
    p1_h, T1 = _hartley_norm_2d(pts1_px[idx])
    p2_h, T2 = _hartley_norm_2d(pts2_px[idx])

    x1, y1 = p1_h[..., 0], p1_h[..., 1]
    x2, y2 = p2_h[..., 0], p2_h[..., 1]
    ones = torch.ones_like(x1)
    zeros = torch.zeros_like(x1)
    r_x = torch.stack((-x1, -y1, -ones, zeros, zeros, zeros, x2 * x1, x2 * y1, x2), dim=-1)
    r_y = torch.stack((zeros, zeros, zeros, -x1, -y1, -ones, y2 * x1, y2 * y1, y2), dim=-1)
    A = torch.cat((r_x, r_y), dim=1)  # [B, 8, 9]
    _, eigvecs = torch.linalg.eigh(A.transpose(-1, -2) @ A)
    H_h = eigvecs[:, :, 0].reshape(iters, 3, 3)
    T2_inv = torch.linalg.inv(T2)
    H_cands = torch.bmm(T2_inv, torch.bmm(H_h, T1))  # [B, 3, 3]

    ones_n = torch.ones((n, 1), device=dev, dtype=torch.float64)
    X1 = torch.cat((pts1_px.double(), ones_n), dim=-1)
    proj = torch.einsum("bij,nj->bni", H_cands, X1)
    w_p = torch.where(proj[..., 2:3].abs() < 1e-8, proj[..., 2:3].new_full((), 1e-8), proj[..., 2:3])
    uv_p = proj[..., :2] / w_p
    err = (uv_p - pts2_px.double().unsqueeze(0)).norm(dim=-1)
    inl_max = int((err < thresh_px).sum(dim=-1).max().item())
    return float(inl_max) / float(max(1, n))


@torch.no_grad()
def estimate_focal_from_fundamental_edges(
    edges: dict,
    width: int,
    height: int,
    *,
    dev: torch.device,
) -> tuple[float, float]:
    """Self-calibrate focal length via Kruppa singular-value test across stratified informative F-edges."""
    cx, cy = 0.5 * float(width), 0.5 * float(height)
    max_wh = float(max(width, height))
    default_f = 0.95 * max_wh

    cands = []
    for e in edges.values():
        if getattr(e, "F_mat", None) is not None and int(getattr(e, "num_inliers", 0)) >= 20:
            cands.append(e)
    if not cands:
        return default_f, 1.0

    # Deterministic stratified edge sampling (up to 2048 edges):
    # (a) up to 512 explicitly non-planar edges (homography_ratio < 0.78)
    # (b) up to 512 highest-inlier edges overall
    # (c) uniformly strided fill from remaining num_inliers >= 25 (then >= 20) edges
    non_planar = [e for e in cands if float(getattr(e, "homography_ratio", 1.0)) < 0.78]
    non_planar.sort(
        key=lambda e: (
            float(e.num_inliers) * max(0.05, 1.15 - float(getattr(e, "homography_ratio", 0.5))),
            int(getattr(e, "i", 0)),
            int(getattr(e, "j", 0)),
        ),
        reverse=True,
    )
    all_by_inl = sorted(
        cands,
        key=lambda e: (int(e.num_inliers), -int(getattr(e, "i", 0)), -int(getattr(e, "j", 0))),
        reverse=True,
    )

    pool: list = []
    seen_ids: set[int] = set()
    for e in non_planar[:512]:
        eid = id(e)
        if eid not in seen_ids:
            seen_ids.add(eid)
            pool.append(e)
    added_top = 0
    for e in all_by_inl:
        eid = id(e)
        if eid not in seen_ids:
            seen_ids.add(eid)
            pool.append(e)
            added_top += 1
            if added_top >= 512 or len(pool) >= 2048:
                break

    if len(pool) < 2048:
        need = 2048 - len(pool)
        rem_ge25 = [e for e in all_by_inl if id(e) not in seen_ids and int(e.num_inliers) >= 25]
        if len(rem_ge25) <= need:
            for e in rem_ge25:
                seen_ids.add(id(e))
                pool.append(e)
        else:
            step = len(rem_ge25) / float(need)
            for idx_s in range(need):
                e = rem_ge25[min(len(rem_ge25) - 1, int(idx_s * step))]
                eid = id(e)
                if eid not in seen_ids:
                    seen_ids.add(eid)
                    pool.append(e)
        if len(pool) < 2048:
            rem_ge20 = [e for e in all_by_inl if id(e) not in seen_ids]
            need2 = 2048 - len(pool)
            step2 = max(1.0, len(rem_ge20) / float(max(1, need2)))
            for idx_s in range(min(need2, len(rem_ge20))):
                e = rem_ge20[min(len(rem_ge20) - 1, int(idx_s * step2))]
                eid = id(e)
                if eid not in seen_ids:
                    seen_ids.add(eid)
                    pool.append(e)

    if len(pool) < 4:
        return default_f, 1.0

    T_c = torch.tensor(
        [[1.0, 0.0, cx], [0.0, 1.0, cy], [0.0, 0.0, 1.0]],
        device=dev,
        dtype=torch.float64,
    )
    F_mats = torch.stack([e.F_mat.to(dev, dtype=torch.float64) for e in pool], dim=0)
    F_centered = T_c.t().unsqueeze(0) @ F_mats @ T_c.unsqueeze(0)  # [E, 3, 3]
    ni_t = torch.tensor([float(max(1, int(e.num_inliers))) for e in pool], device=dev, dtype=torch.float64)
    hr_t = torch.tensor([float(getattr(e, "homography_ratio", 0.5)) for e in pool], device=dev, dtype=torch.float64)

    ratios = torch.exp(torch.linspace(math.log(0.45), math.log(1.50), 61, device=dev, dtype=torch.float64))
    fs = ratios * max_wh  # [61]
    K_diag = torch.stack((fs, fs, torch.ones_like(fs)), dim=-1)  # [61, 3]
    # E[r, e] = diag(f, f, 1) @ F_centered[e] @ diag(f, f, 1)
    E_grid = K_diag[:, None, :, None] * F_centered.unsqueeze(0) * K_diag[:, None, None, :]  # [61, E, 3, 3]
    svals = torch.linalg.svdvals(E_grid)  # [61, E, 3], sorted descending
    s1 = svals[..., 0]
    s2 = svals[..., 1]
    cost_edge = (s1 - s2) / (s1 + s2 + 1e-12)  # [61, E]

    # Filter out flat planar/critical-motion pairs where Kruppa singular values lack focal sensitivity
    c_min = cost_edge.min(dim=0).values
    c_rng = cost_edge.max(dim=0).values - c_min
    m_tier1 = (c_rng > 0.05) & (c_min < 0.15)
    m_tier2 = (c_rng > 0.02) & (c_min < 0.20)
    used_informative = True
    if int(m_tier1.sum().item()) >= 6:
        m_inf = m_tier1
    elif int(m_tier2.sum().item()) >= 4:
        m_inf = m_tier2
    else:
        m_inf = None
        used_informative = False

    if used_informative and m_inf is not None:
        cost_sel = cost_edge[:, m_inf]
        weights = ni_t[m_inf].sqrt() * c_rng[m_inf] * (1.05 - hr_t[m_inf]).clamp_min(0.25)
        prior_w = 0.002
    else:
        cost_sel = cost_edge
        weights = ni_t.sqrt() * (1.05 - hr_t).clamp_min(0.15)
        prior_w = 0.025

    weights = weights / weights.sum().clamp_min(1e-12)
    huber_c = torch.where(cost_sel < 0.2, cost_sel, 0.2 * (1.0 + torch.log((cost_sel / 0.2).clamp_min(1.0))))
    prior = prior_w * torch.log(ratios / 0.95).square()
    total_cost = (huber_c * weights.unsqueeze(0)).sum(dim=-1) + prior
    best_idx = int(total_cost.argmin().item())
    best_cost = float(cost_sel[best_idx].median().item())
    best_f = float(fs[best_idx].item())
    if best_cost > 0.28 and (not used_informative) and len(non_planar) < 6:
        return default_f, best_cost
    return best_f, best_cost


@torch.no_grad()
def decompose_essential_from_F(
    F_mat: Tensor,
    K1: Tensor,
    K2: Tensor,
    pts1_px: Tensor,
    pts2_px: Tensor,
) -> tuple[Tensor, Tensor, float]:
    """Recover exact relative SE(3) (T_21 with unit translation) from F and intrinsics via 4-way cheirality."""
    dev = F_mat.device
    F64 = F_mat.to(dev, dtype=torch.float64)
    K1_64 = K1.to(dev, dtype=torch.float64)
    K2_64 = K2.to(dev, dtype=torch.float64)
    E = K2_64.t() @ F64 @ K1_64
    U, _, Vh = torch.linalg.svd(E)
    if float(torch.linalg.det(U).item()) < 0.0:
        U = torch.cat((U[:, :2], -U[:, 2:3]), dim=1)
    if float(torch.linalg.det(Vh).item()) < 0.0:
        Vh = torch.cat((Vh[:2, :], -Vh[2:3, :]), dim=0)

    W = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], device=dev, dtype=torch.float64)
    R1 = (U @ W @ Vh).float()
    R2 = (U @ W.t() @ Vh).float()
    t_u = (U[:, 2] / U[:, 2].norm().clamp_min(1e-12)).float()

    p1_n = torch.stack(
        ((pts1_px[:, 0] - K1[0, 2]) / K1[0, 0], (pts1_px[:, 1] - K1[1, 2]) / K1[1, 1]),
        dim=-1,
    )
    p2_n = torch.stack(
        ((pts2_px[:, 0] - K2[0, 2]) / K2[0, 0], (pts2_px[:, 1] - K2[1, 2]) / K2[1, 1]),
        dim=-1,
    )
    T_eye = torch.eye(4, device=dev, dtype=torch.float32)

    sub = slice(None, min(256, pts1_px.size(0)))
    p1s, p2s = p1_n[sub], p2_n[sub]
    best_cnt = -1
    best_T = se3_from_rt(R1, t_u)
    best_ok = torch.zeros(pts1_px.size(0), dtype=torch.bool, device=dev)
    best_par = 0.0

    for Rc in (R1, R2):
        for tc in (t_u, -t_u):
            Tc = se3_from_rt(Rc, tc)
            pts3d_s, ok_s = triangulate_points(p1s, p2s, T_eye, Tc, min_parallax_deg=0.1, max_reproj_norm=0.04)
            p2c = pts3d_s @ Rc.t() + tc
            score = int(((pts3d_s[:, 2] > 0.05) & (p2c[:, 2] > 0.05)).sum().item()) + 2 * int(ok_s.sum().item())
            if score > best_cnt:
                best_cnt = score
                best_T = Tc

    pts3d, ok_full = triangulate_points(p1_n, p2_n, T_eye, best_T, min_parallax_deg=0.2, max_reproj_norm=0.025)
    if int(ok_full.sum().item()) >= 4:
        pts_v = pts3d[ok_full]
        R_b, t_b = best_T[:3, :3], best_T[:3, 3]
        c2 = -(R_b.t() @ t_b)
        v1 = pts_v
        v2 = pts_v - c2.unsqueeze(0)
        cos_p = ((v1 * v2).sum(dim=-1) / (v1.norm(dim=-1) * v2.norm(dim=-1)).clamp_min(1e-8)).clamp(-1.0, 1.0)
        best_par = float(torch.acos(cos_p).median().item() * (180.0 / math.pi))
        best_ok = ok_full
    return best_T, best_ok, best_par


@torch.no_grad()
def build_scene_bow_tfidf_sim(
    sift_descs: list[Tensor | None],
    dev: torch.device,
    *,
    num_words: int = 1024,
    iters: int = 12,
    seed: int = 42,
) -> Tensor | None:
    """Build GPU scene-adaptive soft-assigned BoW TF-IDF cosine similarity [V, V] from RootSIFT descriptors."""
    v = len(sift_descs)
    if v < 2:
        return None

    norm_views: list[Tensor | None] = []
    nonempty_parts: list[Tensor] = []
    total_desc = 0
    for d in sift_descs:
        if d is not None and d.numel() > 0 and d.size(0) > 0:
            dn = F.normalize(d.detach().float(), dim=-1)
            norm_views.append(dn)
            nonempty_parts.append(dn)
            total_desc += int(dn.size(0))
        else:
            norm_views.append(None)

    if len(nonempty_parts) < 2 or total_desc < 128:
        return None

    per_v = max(8, math.ceil(65536 / max(1, len(nonempty_parts))))
    samp_parts: list[Tensor] = []
    for dn in nonempty_parts:
        if dn.size(0) > per_v:
            st = max(1, dn.size(0) // per_v)
            samp_parts.append(dn[::st][:per_v])
        else:
            samp_parts.append(dn)
    samp = torch.cat(samp_parts, dim=0)[:65536].to(dev)
    del samp_parts

    k_words = min(int(num_words), int(samp.size(0)), max(64, int(samp.size(0)) // 16))
    k_words = max(2, k_words)
    g_gen = torch.Generator(device="cpu").manual_seed(int(seed))
    perm = torch.randperm(samp.size(0), generator=g_gen)[:k_words].to(dev)
    cents = samp[perm].clone()

    for _ in range(max(1, int(iters))):
        acc = torch.zeros_like(cents)
        cnt = torch.zeros(k_words, device=dev, dtype=torch.float32)
        for c0 in range(0, samp.size(0), 8192):
            sub = samp[c0 : c0 + 8192]
            idx_k = (sub @ cents.t()).argmax(dim=-1)
            acc.index_add_(0, idx_k, sub)
            cnt.index_add_(0, idx_k, torch.ones_like(idx_k, dtype=torch.float32))
        alive = cnt > 0
        if alive.any():
            cents[alive] = F.normalize(acc[alive], dim=-1)

    bow = torch.zeros((v, k_words), device=dev, dtype=torch.float32)
    k_soft = min(3, k_words)
    cents_t = cents.t()
    for vi, dv_cpu in enumerate(norm_views):
        if dv_cpu is None or dv_cpu.size(0) == 0:
            continue
        dv = dv_cpu.to(dev)
        top_vals, top_idx = torch.topk(dv @ cents_t, k=k_soft, dim=-1)
        w_soft = F.softmax(top_vals * 10.0, dim=-1)
        bow[vi].scatter_add_(0, top_idx.reshape(-1), w_soft.reshape(-1))

    df = (bow > 0.1).float().sum(dim=0).clamp_min(1.0)
    idf = torch.log((float(v) + 1.0) / (df + 1.0)) + 1.0
    bow_tfidf = F.normalize(bow * idf.unsqueeze(0), dim=-1)
    return bow_tfidf @ bow_tfidf.t()
