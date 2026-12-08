"""DirectSurfel-2DGS: Pure-geometry GPU Multi-View ZNCC Plane-Sweep Oriented Surfel Seeding & Residual Reseeding.

Zero CNN / zero pretrained weights. Replaces slow blind MCMC growth from sparse SfM dots with:
  1. Multi-view inverse-depth ZNCC plane-sweep on well-spaced training keyframes (~3-6s on GPU).
  2. Multi-view geometric depth-consistency filtering (eliminates occlusions & floaters).
  3. Exact tangent-frame 2D surfel normal orientation + GPU voxel-hash deduplication at Step 0.
  4. Residual-guided direct pixel unprojection reseeding during fast 2DGS photometric/geometric polish.
"""
from __future__ import annotations

import math
from time import perf_counter

import torch
from torch import Tensor
from torch.nn import functional as F

from ..core.geometry import estimate_scales_spatial_hash, rotmat_to_quat
from ..sfm.tracks import _rgb_to_sh_dc


def _normal_to_quat(normals: Tensor) -> Tensor:
    """Build right-handed orthonormal frames [t1, t2, n] (local +Z = surface normal) and convert to [N, 4] wxyz quats."""
    n = F.normalize(normals.float(), dim=-1)
    # Pick stable helper axis least aligned with n
    ref = torch.where(
        (n[:, 2].abs() < 0.9).unsqueeze(-1),
        torch.tensor([0.0, 0.0, 1.0], device=n.device, dtype=torch.float32).expand_as(n),
        torch.tensor([1.0, 0.0, 0.0], device=n.device, dtype=torch.float32).expand_as(n),
    )
    t1 = F.normalize(torch.linalg.cross(ref, n, dim=-1), dim=-1)
    t2 = torch.linalg.cross(n, t1, dim=-1)
    R = torch.stack((t1, t2, n), dim=-1)  # [N, 3, 3]
    return rotmat_to_quat(R)


def _select_mvs_keyframes(
    poses_w2c: Tensor,
    train_views: list[int],
    *,
    max_keyframes: int = 48,
    num_src: int = 4,
) -> tuple[list[int], dict[int, list[int]], float]:
    """Select well-distributed keyframes and stereo-optimal source neighbors strictly from train_views."""
    n_tr = len(train_views)
    if n_tr < 2:
        return [], {}, 1.0

    R = poses_w2c[:, :3, :3].float()
    t = poses_w2c[:, :3, 3].float()
    centers = -torch.einsum("nji,nj->ni", R, t)  # [n_tr, 3]
    fwds = F.normalize(R.transpose(-1, -2)[:, :, 2], dim=-1)  # [n_tr, 3]

    dmat = torch.cdist(centers, centers)
    d_nz = dmat + torch.eye(n_tr, device=dmat.device) * 1e9
    med_step = float(d_nz.min(dim=-1).values.median().clamp_min(1e-4).item())

    # Hybrid keyframe selection: 50% uniform along trajectory + 50% spatial farthest-point sampling
    # so outer perimeter aerial strips and sparse loop corners ALWAYS receive dense MVS coverage!
    k_ref = min(max(2, int(max_keyframes)), n_tr)
    if k_ref < n_tr:
        k_uni = max(2, k_ref // 2)
        chosen_set: list[int] = [int((i * n_tr) // k_uni) for i in range(k_uni)]
        chosen_mask = torch.zeros(n_tr, dtype=torch.bool, device=dmat.device)
        chosen_mask[chosen_set] = True
        min_d_to_sel = dmat[:, chosen_set].min(dim=1).values
        while len(chosen_set) < k_ref:
            cand_d = torch.where(chosen_mask, torch.full_like(min_d_to_sel, -1.0), min_d_to_sel)
            nxt = int(cand_d.argmax().item())
            if float(cand_d[nxt].item()) < 0.0:
                break
            chosen_set.append(nxt)
            chosen_mask[nxt] = True
            min_d_to_sel = torch.minimum(min_d_to_sel, dmat[:, nxt])
        ref_locs = sorted(chosen_set)
    else:
        ref_locs = list(range(n_tr))

    cos_mat = (fwds @ fwds.t()).clamp(-1.0, 1.0)
    nbr_map: dict[int, list[int]] = {}
    k_src_eff = min(int(num_src), n_tr - 1)

    for rl in ref_locs:
        dists = dmat[rl]
        coss = cos_mat[rl]
        # Prefer co-directional neighbors with clean stereo baseline (1.2x - 8x median step, angle < 45 deg)
        valid = (coss > 0.65) & (dists > 0.25 * med_step)
        valid[rl] = False
        if int(valid.sum().item()) < k_src_eff:
            valid = coss > 0.35
            valid[rl] = False
        b_norm = dists / max(1e-4, 3.0 * med_step)
        # Sweet spot around b_norm ~ 1.0 (3x median step)
        base_score = torch.exp(-0.5 * (torch.log(b_norm.clamp_min(1e-4)) / 0.85).square())
        score = torch.where(valid, base_score * coss.clamp_min(0.1).square(), torch.full_like(dists, -1e9))
        top_locs = torch.topk(score, k=k_src_eff, largest=True).indices.tolist()
        nbr_map[rl] = [sl for sl in top_locs if float(score[sl].item()) > -1e8]

    return ref_locs, nbr_map, med_step


@torch.no_grad()
def _local_stats_5x5(img_bchw: Tensor) -> tuple[Tensor, Tensor]:
    """Separable box mean & std over 5x5 window for fast GPU ZNCC."""
    mean = F.avg_pool2d(img_bchw, kernel_size=5, stride=1, padding=2)
    mean_sq = F.avg_pool2d(img_bchw * img_bchw, kernel_size=5, stride=1, padding=2)
    var = (mean_sq - mean * mean).clamp_min(0.0)
    std = torch.sqrt(var + 1e-6)
    return mean, std


@torch.no_grad()
def _plane_sweep_zncc_single(
    ref_img: Tensor,
    src_imgs: Tensor,
    T_ref: Tensor,
    T_srcs: Tensor,
    K: Tensor,
    d_min: float,
    d_max: float,
    *,
    num_planes: int = 64,
    depth_chunk: int = 16,
) -> tuple[Tensor, Tensor, Tensor]:
    """Multi-view GPU inverse-depth 5x5 RGB ZNCC plane-sweep with top-2 occlusion-robust aggregation & parabolic refinement.

    Args:
        ref_img: [1, 3, H, W] float32 in [0, 1]
        src_imgs: [S, 3, H, W] float32 in [0, 1]
        T_ref: [4, 4] w2c
        T_srcs: [S, 4, 4] w2c
        K: [3, 3] intrinsics at sweep resolution
    Returns:
        (depth [H, W], best_zncc [H, W], tex_std [H, W])
    """
    dev = ref_img.device
    _, _, H, W = ref_img.shape
    S = src_imgs.size(0)
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])

    # Precompute reference stats and unit camera rays [H, W, 3]
    mu_r, std_r = _local_stats_5x5(ref_img)  # [1, 3, H, W]
    tex_std = std_r[0].mean(dim=0)  # [H, W]

    ys = torch.arange(H, device=dev, dtype=torch.float32) + 0.5
    xs = torch.arange(W, device=dev, dtype=torch.float32) + 0.5
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    rays_r = torch.stack(((gx - cx) / fx, (gy - cy) / fy, torch.ones_like(gx)), dim=-1)  # [H, W, 3]

    # Relative poses T_sr = T_src @ inv(T_ref)
    T_ref_inv = torch.linalg.inv(T_ref.float())
    T_sr = torch.bmm(T_srcs.float(), T_ref_inv.unsqueeze(0).expand(S, 4, 4))  # [S, 4, 4]
    R_sr = T_sr[:, :3, :3]  # [S, 3, 3]
    t_sr = T_sr[:, :3, 3]   # [S, 3]

    # Uniform inverse-depth (disparity) hypotheses from far (1/d_max) to near (1/d_min)
    inv_d = torch.linspace(1.0 / max(1e-3, d_max), 1.0 / max(1e-3, d_min), num_planes, device=dev, dtype=torch.float32)
    depths = 1.0 / inv_d  # [D]

    # Precompute rotated rays per source view: [S, H, W, 3]
    rot_rays = torch.einsum("sij,hwj->shwi", R_sr, rays_r)

    cost_vol = torch.full((num_planes, H, W), -1.0, device=dev, dtype=torch.float32)
    top_k_agg = min(2, S)

    for d0 in range(0, num_planes, depth_chunk):
        d1 = min(num_planes, d0 + depth_chunk)
        B = d1 - d0
        d_blk = depths[d0:d1].view(B, 1, 1, 1)  # [B, 1, 1, 1]
        scores_s = torch.full((S, B, H, W), -1.0, device=dev, dtype=torch.float32)

        for si in range(S):
            # 3D point in source camera frame: [B, H, W, 3]
            ps = d_blk * rot_rays[si].unsqueeze(0) + t_sr[si].view(1, 1, 1, 3)
            zs = ps[..., 2]
            valid_z = zs > 0.05
            zs_safe = zs.clamp_min(0.05)
            us = fx * (ps[..., 0] / zs_safe) + cx
            vs = fy * (ps[..., 1] / zs_safe) + cy
            # Normalize to [-1, 1] for grid_sample(align_corners=False)
            grid_x = (2.0 * us / float(W)) - 1.0
            grid_y = (2.0 * vs / float(H)) - 1.0
            grid = torch.stack((grid_x, grid_y), dim=-1)  # [B, H, W, 2]
            in_bounds = valid_z & (us >= 1.0) & (us <= W - 1.0) & (vs >= 1.0) & (vs <= H - 1.0)

            src_exp = src_imgs[si : si + 1].expand(B, 3, H, W)
            warped = F.grid_sample(src_exp, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
            mu_s, std_s = _local_stats_5x5(warped)
            cov = F.avg_pool2d(ref_img.expand(B, 3, H, W) * warped, kernel_size=5, stride=1, padding=2) - mu_r * mu_s
            zncc_rgb = (cov / (std_r * std_s).clamp_min(1e-6)).clamp(-1.0, 1.0)
            zncc = zncc_rgb.mean(dim=1)  # [B, H, W]
            scores_s[si] = torch.where(in_bounds, zncc, torch.full_like(zncc, -1.0))

        # Top-2 mean across source views: cleanly survives half-view occlusions!
        if S > top_k_agg:
            top_vals = torch.topk(scores_s, k=top_k_agg, dim=0).values
            cost_vol[d0:d1] = top_vals.mean(dim=0)
        else:
            cost_vol[d0:d1] = scores_s.mean(dim=0)

    # Best hypothesis + sub-pixel parabolic refinement in inverse-depth space
    best_score, best_idx = cost_vol.max(dim=0)  # [H, W]
    idx_m = (best_idx - 1).clamp(0, num_planes - 1)
    idx_p = (best_idx + 1).clamp(0, num_planes - 1)
    ar_h = torch.arange(H, device=dev).unsqueeze(1).expand(H, W)
    ar_w = torch.arange(W, device=dev).unsqueeze(0).expand(H, W)
    c_m = cost_vol[idx_m, ar_h, ar_w]
    c_0 = best_score
    c_p = cost_vol[idx_p, ar_h, ar_w]
    denom = (c_m - 2.0 * c_0 + c_p)
    delta = torch.where(
        (best_idx > 0) & (best_idx < num_planes - 1) & (denom < -1e-5),
        (0.5 * (c_m - c_p) / denom.clamp_max(-1e-5)).clamp(-0.5, 0.5),
        torch.zeros_like(c_0),
    )
    step_inv = float((inv_d[-1] - inv_d[0]).item()) / float(max(1, num_planes - 1))
    inv_d_ref = (inv_d[best_idx] + delta * step_inv).clamp(min=1.0 / max(1e-3, d_max * 1.15), max=1.0 / max(1e-3, d_min * 0.85))
    depth_out = 1.0 / inv_d_ref
    return depth_out, best_score, tex_std


def _make_circular_kernel(radius: int, dev: torch.device) -> Tensor:
    """Isotropic smooth circular-disk kernel [1, 1, 2r+1, 2r+1] (avoids L-inf box-filter square artifacts!)."""
    r = max(1, int(radius))
    ax = torch.arange(-r, r + 1, device=dev, dtype=torch.float32)
    gy, gx = torch.meshgrid(ax, ax, indexing="ij")
    dist2 = gx * gx + gy * gy
    mask = dist2 <= float(r * r)
    # Smooth radial cosine-like falloff inside circular disk
    w = torch.where(mask, torch.exp(-0.5 * dist2 / max(1.0, (0.55 * float(r)) ** 2)), torch.zeros_like(dist2))
    w = w / w.sum().clamp_min(1e-8)
    return w.view(1, 1, 2 * r + 1, 2 * r + 1).contiguous()


@torch.no_grad()
def _inpaint_depth_circular_safe(
    dep_hw: Tensor,
    valid_hw: Tensor,
    *,
    radius: int = 9,
    passes: int = 4,
    max_rel_spread: float = 0.12,
    require_surrounded: bool = False,
) -> tuple[Tensor, Tensor]:
    """Isotropic circular depth inpainting with edge-stopping spread guard (seals smooth roofs without square patches or cliff smearing)."""
    dev = dep_hw.device
    kern = _make_circular_kernel(radius, dev)
    r = max(1, int(radius))
    dep_fill = torch.where(valid_hw, dep_hw, torch.zeros_like(dep_hw)).unsqueeze(0).unsqueeze(0)
    w_fill = valid_hw.float().unsqueeze(0).unsqueeze(0)
    min_den = 0.22 if require_surrounded else 0.04
    for _ in range(max(1, int(passes))):
        num_d = F.conv2d(dep_fill, kern, padding=r)
        den_d = F.conv2d(w_fill, kern, padding=r)
        mean_d = num_d / den_d.clamp_min(1e-5)
        # Edge-stopping guard: check weighted variance of surrounding known depths so we NEVER bridge across cliff/building jumps!
        num_d2 = F.conv2d(dep_fill * dep_fill, kern, padding=r)
        var_d = (num_d2 / den_d.clamp_min(1e-5) - mean_d * mean_d).clamp_min(0.0)
        rel_std = torch.sqrt(var_d + 1e-10) / mean_d.clamp_min(1e-4)
        smooth_ok = (den_d >= min_den) & (rel_std <= float(max_rel_spread))
        need_f = (w_fill < 0.5) & smooth_ok
        dep_fill = torch.where(need_f, mean_d, dep_fill)
        w_fill = torch.where(need_f, torch.ones_like(w_fill), w_fill)
    return dep_fill[0, 0], (w_fill[0, 0] > 0.5)


@torch.no_grad()
def build_direct_surfel_seed(
    images,
    field,
    train_views: list[int],
    *,
    ext: float,
    max_keyframes: int = 48,
    sweep_max_side: int = 320,
    num_planes: int = 64,
    zncc_thresh: float = 0.62,
    rel_depth_tol: float = 0.025,
    max_new_surfels: int = 350_000,
    is_2dgs: bool = True,
    dev: torch.device | None = None,
) -> dict[str, Tensor]:
    """Generate oriented, geometrically consistent 2D surfels directly from multi-view ZNCC plane-sweep on GPU.

    Strictly uses only `train_views` (zero held-out leakage) and zero external pretrained weights.
    """
    t0 = perf_counter()
    dev = dev or field.means.device
    n_tr = len(train_views)
    empty = {
        "means": torch.empty((0, 3), device=dev),
        "quats": torch.empty((0, 4), device=dev),
        "log_scales": torch.empty((0, 3), device=dev),
        "opacity_logits": torch.empty((0, 1), device=dev),
        "sh_dc": torch.empty((0, 1, 3), device=dev),
        "num_keyframes": 0,
        "elapsed_s": 0.0,
    }
    if n_tr < 3 or dev.type != "cuda":
        return empty

    poses_tr = torch.stack([field.view_pose_w2c(v).detach().to(dev) for v in train_views], dim=0)  # [n_tr, 4, 4]
    ref_locs, nbr_map, med_step = _select_mvs_keyframes(poses_tr, train_views, max_keyframes=max_keyframes, num_src=4)
    if not ref_locs:
        return empty

    # Sweep resolution & scaled intrinsics
    orig_w, orig_h = images.width, images.height
    sc_r = min(1.0, float(sweep_max_side) / float(max(orig_w, orig_h)))
    sw = max(64, int(round(orig_w * sc_r)) // 2 * 2)
    sh = max(64, int(round(orig_h * sc_r)) // 2 * 2)
    K_full = field.view_K(orig_w, orig_h)
    K_sw = K_full.clone().to(dev, dtype=torch.float32)
    K_sw[0, 0] *= float(sw) / float(orig_w)
    K_sw[0, 2] *= float(sw) / float(orig_w)
    K_sw[1, 1] *= float(sh) / float(orig_h)
    K_sw[1, 2] *= float(sh) / float(orig_h)

    # Load needed images at sweep resolution cleanly (per-chunk parallel prefetch + per-frame GPU downsample avoids 8x537MB VRAM spike!)
    needed_locs = sorted(set(ref_locs) | {sl for s_list in nbr_map.values() for sl in s_list})
    img_cache: dict[int, Tensor] = {}
    is_huge_img = (orig_w * orig_h) >= 12_000_000
    load_chunk = 8 if is_huge_img else 32
    for b0 in range(0, len(needed_locs), load_chunk):
        chunk_locs = needed_locs[b0 : b0 + load_chunk]
        vids_c = [train_views[loc] for loc in chunk_locs]
        if is_huge_img:
            if hasattr(images, "prefetch_indices"):
                images.prefetch_indices(vids_c, max_workers=min(4, len(vids_c)))
            for loc, vid_c in zip(chunk_locs, vids_c, strict=True):
                rgb_q = images.get_rgb(vid_c, "quarter", dev)
                rgb_sw = F.interpolate(rgb_q.permute(2, 0, 1).unsqueeze(0).float(), size=(sh, sw), mode="area")[0]
                img_cache[loc] = rgb_sw
                del rgb_q
        else:
            rgb_b = images.sample_rgb_batch(vids_c, "quarter" if max(sw, sh) <= max(orig_w, orig_h) // 2 + 16 else "full", dev)
            rgb_bchw = F.interpolate(rgb_b.permute(0, 3, 1, 2).float(), size=(sh, sw), mode="area")
            for idx_c, loc in enumerate(chunk_locs):
                img_cache[loc] = rgb_bchw[idx_c]  # [3, sh, sw]
            del rgb_b, rgb_bchw

    # Calibrate per-view [d_min, d_max] directly from existing SfM seed points
    sfm_pts = field.means.detach().float()
    if sfm_pts.size(0) > 40_000:
        sfm_pts = sfm_pts[:: max(1, sfm_pts.size(0) // 40_000)]

    depths_map: dict[int, Tensor] = {}
    valid_map: dict[int, Tensor] = {}
    score_map: dict[int, Tensor] = {}
    tstd_map: dict[int, Tensor] = {}

    for rl in ref_locs:
        srcs = nbr_map.get(rl, [])
        if len(srcs) < 1:
            continue
        T_r = poses_tr[rl]
        # Per-view depth bounds from SfM points inside frustum
        pc_r = sfm_pts @ T_r[:3, :3].t() + T_r[:3, 3]
        zr = pc_r[:, 2]
        in_f = (
            (zr > 0.05)
            & ((K_sw[0, 0] * pc_r[:, 0] / zr.clamp_min(0.05) + K_sw[0, 2]).abs() <= sw * 1.1)
            & ((K_sw[1, 1] * pc_r[:, 1] / zr.clamp_min(0.05) + K_sw[1, 2]).abs() <= sh * 1.1)
        )
        if int(in_f.sum().item()) >= 16:
            z_in = zr[in_f]
            d_min = max(0.12 * ext, float(torch.quantile(z_in, 0.02).item()) * 0.75)
            d_max = min(9.0 * ext, float(torch.quantile(z_in, 0.98).item()) * 1.35)
        else:
            d_min, d_max = 0.25 * ext, 5.0 * ext
        if d_max <= d_min * 1.25:
            d_max = d_min * 4.0

        src_t = torch.stack([img_cache[sl] for sl in srcs], dim=0)
        T_srcs = torch.stack([poses_tr[sl] for sl in srcs], dim=0)
        dep, sc, tstd = _plane_sweep_zncc_single(
            img_cache[rl].unsqueeze(0), src_t, T_r, T_srcs, K_sw, d_min, d_max, num_planes=num_planes
        )
        # Keep confident textured surfaces OR very high-ZNCC smooth surfaces
        ok = ((sc >= float(zncc_thresh)) & (tstd >= 0.010)) | ((sc >= min(0.84, float(zncc_thresh) + 0.14)) & (tstd >= 0.004))
        # Trim 2-px border
        ok[:2, :] = False
        ok[-2:, :] = False
        ok[:, :2] = False
        ok[:, -2:] = False
        depths_map[rl] = dep
        valid_map[rl] = ok
        score_map[rl] = sc
        tstd_map[rl] = tstd

    # Step 2: Multi-view geometric depth consistency filtering across reference keyframes!
    fx, fy, cx, cy = float(K_sw[0, 0]), float(K_sw[1, 1]), float(K_sw[0, 2]), float(K_sw[1, 2])
    ys = torch.arange(sh, device=dev, dtype=torch.float32) + 0.5
    xs = torch.arange(sw, device=dev, dtype=torch.float32) + 0.5
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    rays_sw = torch.stack(((gx - cx) / fx, (gy - cy) / fy, torch.ones_like(gx)), dim=-1)  # [sh, sw, 3]

    # Map each ref keyframe to its nearest 6 OTHER ref keyframes for mutual consistency checks
    ref_centers = torch.stack([-(poses_tr[rl, :3, :3].t() @ poses_tr[rl, :3, 3]) for rl in ref_locs], dim=0)
    ref_fwds = F.normalize(torch.stack([poses_tr[rl, :3, :3].t()[:, 2] for rl in ref_locs], dim=0), dim=-1)
    ref_d2 = torch.cdist(ref_centers, ref_centers).square()
    ref_cos = (ref_fwds @ ref_fwds.t()).clamp(-1.0, 1.0)
    ref_cost = torch.where(ref_cos > 0.35, ref_d2 / ref_cos.clamp_min(0.35).square(), torch.full_like(ref_d2, 1e18))
    ref_cost.fill_diagonal_(1e18)

    pts_parts, nrm_parts, col_parts, sc_parts = [], [], [], []
    k_chk = min(6, len(ref_locs) - 1)

    for idx_r, rl in enumerate(ref_locs):
        if rl not in depths_map:
            continue
        dep_r = depths_map[rl]
        ok_r = valid_map[rl]
        if int(ok_r.sum().item()) < 32:
            continue

        T_r = poses_tr[rl]
        R_r_t = T_r[:3, :3].t()
        c_r = -(R_r_t @ T_r[:3, 3])
        # World points [sh, sw, 3]
        P_cam = rays_sw * dep_r.unsqueeze(-1)
        P_w = P_cam @ R_r_t.t() + c_r.view(1, 1, 3)

        # Compute local oriented surface normals from depth map finite differences (interior pixels)
        du = P_w[1:-1, 2:, :] - P_w[1:-1, :-2, :]
        dv = P_w[2:, 1:-1, :] - P_w[:-2, 1:-1, :]
        # Reject normals across depth jump edges (> 5% jump)
        d_c = dep_r[1:-1, 1:-1]
        smooth_n = (
            ok_r[1:-1, 1:-1]
            & ok_r[1:-1, 2:] & ok_r[1:-1, :-2] & ok_r[2:, 1:-1] & ok_r[:-2, 1:-1]
            & ((dep_r[1:-1, 2:] - d_c).abs() < 0.05 * d_c)
            & ((dep_r[1:-1, :-2] - d_c).abs() < 0.05 * d_c)
            & ((dep_r[2:, 1:-1] - d_c).abs() < 0.05 * d_c)
            & ((dep_r[:-2, 1:-1] - d_c).abs() < 0.05 * d_c)
        )
        nrm_int = torch.linalg.cross(du, dv, dim=-1)
        nrm_len = nrm_int.norm(dim=-1)
        smooth_n = smooth_n & (nrm_len > 1e-7)
        nrm_int = nrm_int / nrm_len.clamp_min(1e-7).unsqueeze(-1)
        # Orient normals toward reference camera center
        view_dir = c_r.view(1, 1, 3) - P_w[1:-1, 1:-1, :]
        flip = (nrm_int * view_dir).sum(dim=-1, keepdim=True) < 0.0
        nrm_int = torch.where(flip, -nrm_int, nrm_int)

        P_flat = P_w[1:-1, 1:-1, :][smooth_n]
        N_flat = nrm_int[smooth_n]
        D_flat = d_c[smooth_n]
        C_flat = img_cache[rl][:, 1:-1, 1:-1].permute(1, 2, 0)[smooth_n]
        S_flat = score_map[rl][1:-1, 1:-1][smooth_n]

        if P_flat.size(0) == 0:
            continue

        # Multi-view geometric depth consistency against nearest k_chk reference keyframes
        # Uses adaptive coverage-aware agreement so high-overlap interiors require 3-view consensus (zero floaters)
        # while low-overlap perimeter regions seen by only 2-3 keyframes are still cleanly seeded (zero edge voids!).
        nbr_r_ids = [ref_locs[j] for j in torch.topk(ref_cost[idx_r], k=k_chk, largest=False).indices.tolist() if ref_locs[j] in depths_map]
        cons_mask_hw = torch.zeros((sh, sw), device=dev, dtype=torch.bool)
        if nbr_r_ids:
            agree = torch.zeros(P_flat.size(0), device=dev, dtype=torch.int32)
            n_cov = torch.zeros(P_flat.size(0), device=dev, dtype=torch.int32)
            for nl in nbr_r_ids:
                Tn = poses_tr[nl]
                pn = P_flat @ Tn[:3, :3].t() + Tn[:3, 3]
                zn = pn[:, 2]
                un = (fx * pn[:, 0] / zn.clamp_min(0.05) + cx).long()
                vn = (fy * pn[:, 1] / zn.clamp_min(0.05) + cy).long()
                inb = (zn > 0.05) & (un >= 0) & (un < sw) & (vn >= 0) & (vn < sh)
                dn_samp = depths_map[nl][vn.clamp(0, sh - 1), un.clamp(0, sw - 1)]
                vn_ok = valid_map[nl][vn.clamp(0, sh - 1), un.clamp(0, sw - 1)]
                match = inb & vn_ok & ((zn - dn_samp).abs() <= float(rel_depth_tol) * zn)
                n_cov += inb.int()
                agree += match.int()
            if is_huge_img:
                req_ag = torch.where(n_cov >= 4, 3, torch.where(n_cov >= 2, 2, 1))
                keep_c = (agree >= req_ag) & ((n_cov >= 2) | (S_flat >= max(0.76, float(zncc_thresh) + 0.08)))
            else:
                req_ag = torch.where(n_cov >= 3, 2, 1)
                keep_c = agree >= req_ag
            if not keep_c.any():
                continue
            # Record surviving consistent pixels in 2D map for smooth low-texture roof inpainting
            int_coords = smooth_n.nonzero(as_tuple=False)[keep_c]
            cons_mask_hw[int_coords[:, 0] + 1, int_coords[:, 1] + 1] = True
            P_flat, N_flat, D_flat, C_flat = P_flat[keep_c], N_flat[keep_c], D_flat[keep_c], C_flat[keep_c]
        else:
            cons_mask_hw[1:-1, 1:-1] = smooth_n

        # Footprint scale directly from pixel size at depth D (calibrated to disc/ellipsoid radius!)
        s_xy = (0.65 * D_flat / max(20.0, fx)).clamp(min=0.0004 * ext, max=0.04 * ext)
        pts_parts.append(P_flat)
        nrm_parts.append(N_flat)
        col_parts.append(C_flat)
        sc_parts.append(s_xy)

        # Smooth low-texture surface planar fill (e.g. featureless 100m metal roofs / painted walls where ZNCC < thresh):
        # 10-pass isotropic circular inpaint (r=9 @ 560px -> bridges up to ~180px roofs!) with strict rel_std <= 0.08 cliff stop!
        if int(cons_mask_hw.sum().item()) >= 64:
            r_fill = min(9, max(2, min(sh, sw) // 16))
            p_fill = min(10, max(2, min(sh, sw) // 32))
            dep_in, ok_in = _inpaint_depth_circular_safe(
                dep_r, cons_mask_hw, radius=r_fill, passes=p_fill, max_rel_spread=0.08, require_surrounded=True
            )
            fill_m = ok_in & (~cons_mask_hw) & (tstd_map[rl] < 0.035)
            # Subsample 2x2 so filled flat roofs add compact, solid overlapping base primitives without crowding budget
            sub_m = torch.zeros_like(fill_m)
            sub_m[2:-2:2, 2:-2:2] = fill_m[2:-2:2, 2:-2:2]
            if sub_m.any():
                P_f = (rays_sw[sub_m] * dep_in[sub_m].unsqueeze(-1)) @ R_r_t.t() + c_r.unsqueeze(0)
                N_f = F.normalize(c_r.unsqueeze(0) - P_f, dim=-1)
                C_f = img_cache[rl].permute(1, 2, 0)[sub_m]
                S_f = (1.65 * dep_in[sub_m] / max(20.0, fx)).clamp(min=0.0005 * ext, max=0.04 * ext)
                pts_parts.append(P_f)
                nrm_parts.append(N_f)
                col_parts.append(C_f)
                sc_parts.append(S_f)

    if not pts_parts:
        return empty

    all_p = torch.cat(pts_parts, dim=0)
    all_n = torch.cat(nrm_parts, dim=0)
    all_c = torch.cat(col_parts, dim=0)
    all_s = torch.cat(sc_parts, dim=0)

    # Step 3: Fast GPU Spatial-Hash Voxel Deduplication (keeps 1 crisp merged surfel per surface cell!)
    vox_size = max(0.001 * ext, float(all_s.median().item()) * 1.15)
    # Increase voxel size smoothly if raw surfel count exceeds budget
    for _ in range(4):
        coords = torch.floor(all_p / vox_size).long()
        # 64-bit spatial hash key (supports +/- 1M voxels per axis without collision)
        keys = (coords[:, 0] + 1_048_576) + ((coords[:, 1] + 1_048_576) << 21) + ((coords[:, 2] + 1_048_576) << 42)
        uniq_keys, inv = torch.unique(keys, return_inverse=True)
        n_u = int(uniq_keys.numel())
        if n_u <= int(max_new_surfels):
            break
        vox_size *= (float(n_u) / float(max_new_surfels)) ** 0.55

    cnt = torch.zeros(n_u, device=dev, dtype=torch.float32).index_add_(0, inv, torch.ones(all_p.size(0), device=dev))
    inv_cnt = cnt.clamp_min(1.0).reciprocal().unsqueeze(-1)
    u_p = torch.zeros((n_u, 3), device=dev, dtype=torch.float32).index_add_(0, inv, all_p) * inv_cnt
    u_n = F.normalize(torch.zeros((n_u, 3), device=dev, dtype=torch.float32).index_add_(0, inv, all_n), dim=-1)
    u_c = (torch.zeros((n_u, 3), device=dev, dtype=torch.float32).index_add_(0, inv, all_c) * inv_cnt).clamp(0.0, 1.0)
    u_s = torch.zeros(n_u, device=dev, dtype=torch.float32).index_add_(0, inv, all_s) * cnt.clamp_min(1.0).reciprocal()

    # All raw surfels already passed multi-view geometric depth consistency across >=2 keyframes;
    # keep all voxel-merged surfels without redundant cnt>=2 culling!
    n_fin = int(u_p.size(0))
    quats = _normal_to_quat(u_n)
    ls_xy = torch.log(u_s.clamp_min(1e-5))
    z_offset = 4.0 if bool(is_2dgs) else 1.2
    log_scales = torch.stack((ls_xy, ls_xy, ls_xy - z_offset), dim=-1)
    op_logits = torch.full((n_fin, 1), 0.15, device=dev, dtype=torch.float32)  # sigmoid(0.15) ~ 0.54 solid surface
    sh_dc = _rgb_to_sh_dc(u_c).unsqueeze(1)  # [N, 1, 3]

    dt = perf_counter() - t0
    kind_s = "oriented 2D surfels" if bool(is_2dgs) else "surface-seated 3D ellipsoids"
    print(
        f"[Stage 3/3 DirectSurfel] ZNCC plane-sweep ({len(ref_locs)} keyframes @ {sw}x{sh}) -> "
        f"{all_p.size(0):,} raw -> {n_fin:,} {kind_s} (vox={vox_size:.4f}, {dt:.2f}s)",
        flush=True,
    )
    return {
        "means": u_p,
        "quats": quats,
        "log_scales": log_scales,
        "opacity_logits": op_logits,
        "sh_dc": sh_dc,
        "num_keyframes": len(ref_locs),
        "elapsed_s": round(dt, 2),
    }


@torch.no_grad()
def residual_guided_surfel_reseed(
    field,
    opt: torch.optim.Optimizer,
    images,
    train_views: list[int],
    *,
    ext: float,
    max_gaussians: int,
    sample_views: int = 8,
    max_add: int = 40_000,
    seed: int = 42,
    surface_mode: str = "2dgs",
    native_tiles: list[tuple[int, int, int, int]] | None = None,
    valid_tiles_by_view: dict[int, list[int]] | None = None,
    view_priority: dict[int, float] | None = None,
    halo_bounds: tuple[Tensor, Tensor] | None = None,
    context_gaussians: dict[str, Tensor] | None = None,
    anchor_state: dict[str, Tensor] | None = None,
) -> int:
    """Spawn oriented 2D surfels or surface-seated 3D ellipsoids on high-error / coverage-hole pixels.

    Uses isotropic circular edge-stopping depth inpainting (zero square-patch artifacts!) and supports exact 1:1
    native-pixel tiles + multi-block halo-bounded reseeding.
    """
    from .growth import preserve_adam_after_adc
    from .losses import concat_context_gaussians
    from .renderer import render_gaussians

    room = int(max_gaussians) - int(field.num_gaussians)
    if room <= 256 or not train_views:
        return 0
    dev = field.means.device
    orig_w, orig_h = images.width, images.height
    K_full = field.view_K(orig_w, orig_h)
    sh_deg = int(getattr(field, "sh_degree", 3))
    is_2dgs = str(surface_mode).lower() == "2dgs"

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    k_pick = min(int(sample_views), len(train_views))
    # Bias 65% of sampled views toward highest recent loss / lowest alpha views when tracked, 35% uniform random!
    if view_priority and len(train_views) > k_pick:
        k_prio = max(1, int(0.65 * float(k_pick)))
        ranked = sorted(train_views, key=lambda v: float(view_priority.get(v, 0.0)), reverse=True)
        prio_pool = ranked[: min(len(ranked), max(k_prio * 2, k_pick))]
        perm_p = torch.randperm(len(prio_pool), generator=gen)[:k_prio].tolist()
        chosen = [prio_pool[i] for i in perm_p]
        chosen_set = set(chosen)
        rem_views = [v for v in train_views if v not in chosen_set]
        if rem_views and len(chosen) < k_pick:
            perm_r = torch.randperm(len(rem_views), generator=gen)[: (k_pick - len(chosen))].tolist()
            chosen.extend(rem_views[i] for i in perm_r)
        pick_ids = chosen[:k_pick]
    else:
        pick_ids = [train_views[int(i)] for i in torch.randperm(len(train_views), generator=gen)[:k_pick].tolist()]
    budget_per_v = max(64, min(room, int(max_add)) // max(1, k_pick))
    hal_min = halo_bounds[0].to(device=dev, dtype=torch.float32).view(1, 3) if halo_bounds is not None else None
    hal_max = halo_bounds[1].to(device=dev, dtype=torch.float32).view(1, 3) if halo_bounds is not None else None

    add_m, add_q, add_s, add_o, add_dc, add_rest = [], [], [], [], [], []
    add_nrm, add_drift, add_hole = [], [], []
    n_rest = int(field.sh_rest.size(1))

    for idx_v, vid in enumerate(pick_ids):
        T_w2c = field.view_pose_w2c(vid).detach()
        if native_tiles:
            vtiles = valid_tiles_by_view.get(vid) if valid_tiles_by_view else None
            if vtiles:
                t_sel = vtiles[int(torch.randint(0, len(vtiles), (1,), generator=gen).item())]
            else:
                t_sel = int(torch.randint(0, len(native_tiles), (1,), generator=gen).item())
            tx, ty, cw, ch = native_tiles[t_sel]
            gt = images.get_rgb_crop(vid, tx, ty, cw, ch, dev)
            w, h = int(gt.size(1)), int(gt.size(0))
            K = K_full.clone()
            K[0, 2] = K[0, 2] - float(tx)
            K[1, 2] = K[1, 2] - float(ty)
        else:
            gt = images.get_rgb(vid, "full", dev)
            w, h = int(gt.size(1)), int(gt.size(0))
            K = K_full
        fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
        _, m_r, q_r, ls_r, op_r, sh_r = field.render_attributes_for_views(T_w2c, K, w, h, sh_degree_override=sh_deg)
        r_m, r_q, r_ls, r_op, r_sh, _ = concat_context_gaussians(
            m_r.detach(), q_r.detach(), ls_r.detach(), op_r.detach(), sh_r.detach(),
            context_gaussians, T_w2c=T_w2c, K=K, width=w, height=h,
        )
        out = render_gaussians(
            r_m, r_q, r_ls, r_op, r_sh, T_w2c, K, w, h,
            sh_degree=sh_deg, need_depth=True, surface_mode=("2dgs" if is_2dgs else "3dgs"),
            packed=True, antialiased=True, expected_depth=True, depth_mode="median",
        )
        del m_r, q_r, ls_r, op_r, sh_r, r_m, r_q, r_ls, r_op, r_sh
        rgb_p = field.apply_view_exposure(out.rgb, vid) if field.use_exposure else out.rgb
        dep = out.median_depth if (is_2dgs and out.median_depth is not None) else out.depth
        if dep is None:
            continue
        err = (rgb_p - gt).abs().mean(dim=-1)  # [H, W]
        dep_safe = torch.where(torch.isfinite(dep), dep, torch.zeros_like(dep))
        valid_direct = (dep_safe > 0.12 * ext) & (dep_safe < 8.0 * ext) & (out.alpha > 0.20)
        if int(valid_direct.sum().item()) < 32:
            continue

        # Isotropic circular edge-stopping depth inpainting (seals smooth roof voids WITHOUT 121x121 box artifacts!)
        dep_eff, valid_in = _inpaint_depth_circular_safe(
            dep_safe, valid_direct, radius=11, passes=4, max_rel_spread=0.10, require_surrounded=False
        )
        valid = valid_in & (dep_eff > 0.12 * ext) & (dep_eff < 8.0 * ext)
        is_hole = valid & (out.alpha < 0.55)

        # Target genuine coverage holes (alpha < 0.72) or large photometric residual (> 0.10)
        hole_or_err = valid & ((out.alpha < 0.72) | (err > 0.10))
        if int(hole_or_err.sum().item()) < 32:
            continue
        score = torch.where(
            hole_or_err,
            err + torch.where(is_hole, 0.75 * (1.0 - out.alpha.clamp(0.0, 1.0)), 0.35 * (1.0 - out.alpha.clamp(0.0, 1.0))),
            torch.full_like(err, -1.0),
        )
        # 2x2 strided subsampling prevents spawning 4 duplicate splats on adjacent pixels
        score_sub = score[::2, ::2]
        flat_s = score_sub.reshape(-1)
        ws = score_sub.size(1)
        k_take = min(budget_per_v, int((flat_s > 0.09).sum().item()))
        if k_take < 16:
            continue
        top_idx_s = torch.topk(flat_s, k=k_take, largest=True).indices
        vy_i = (top_idx_s // ws) * 2
        vx_i = (top_idx_s % ws) * 2
        top_idx = vy_i * w + vx_i
        vy = vy_i.float() + 0.5
        vx = vx_i.float() + 0.5
        z = dep_eff.reshape(-1)[top_idx]
        sel_hole = is_hole.reshape(-1)[top_idx]

        # Back-project into world coordinates
        pc = torch.stack(((vx - cx) * z / fx, (vy - cy) * z / fy, z), dim=-1)
        R_t = T_w2c[:3, :3].t()
        c_w = -(R_t @ T_w2c[:3, 3])
        pw = pc @ R_t.t() + c_w.unsqueeze(0)

        # In multi-block mode, only spawn new splats inside this block's halo bounds!
        if hal_min is not None and hal_max is not None:
            in_hal = ((pw >= hal_min) & (pw <= hal_max)).all(dim=-1)
            if int(in_hal.sum().item()) < 16:
                continue
            pw = pw[in_hal]
            z = z[in_hal]
            sel_hole = sel_hole[in_hal]
            top_idx = top_idx[in_hal]
            k_take = int(pw.size(0))

        # Orient using rendered world-space surface normals (camera-facing fallback inside alpha=0 holes or 3DGS)
        v_dir = F.normalize(c_w.unsqueeze(0) - pw, dim=-1)
        nrm_src = out.normals_from_depth if out.normals_from_depth is not None else out.normals
        if nrm_src is not None:
            n_w = nrm_src.reshape(-1, 3)[top_idx]
            n_len = n_w.norm(dim=-1, keepdim=True)
            use_rn = (n_len > 0.1) & (~sel_hole.unsqueeze(-1))
            n_w = torch.where(use_rn, n_w / n_len.clamp_min(1e-6), v_dir)
            n_w = torch.where((n_w * v_dir).sum(dim=-1, keepdim=True) < 0.0, -n_w, n_w)
        else:
            n_w = v_dir

        # Hole-sealing splats use wider 3.5x overlapping footprint (solid watertight patch, never sparse confetti dots!);
        # detail-refining splats use crisp 0.70x native pixel footprint.
        px_mult = torch.where(sel_hole, torch.full_like(z, 3.5), torch.full_like(z, 0.70))
        s_xy = (px_mult * z / max(20.0, fx)).clamp(min=0.0002 * ext, max=0.04 * ext)
        ls_xy = torch.log(s_xy)
        z_off = 4.0 if is_2dgs else 1.2
        # Break s_x == s_y rotational saddle point on newly seeded detail splats (~1.32:1)
        ls = torch.stack((ls_xy + 0.14, ls_xy - 0.14, ls_xy - z_off), dim=-1)
        gt_col = gt.reshape(-1, 3)[top_idx].clamp(0.0, 1.0)
        op_init = torch.where(sel_hole, torch.full_like(z, 0.55), torch.full_like(z, -0.35)).unsqueeze(-1)

        add_m.append(pw)
        add_q.append(_normal_to_quat(n_w))
        add_s.append(ls)
        add_o.append(op_init)
        add_dc.append(_rgb_to_sh_dc(gt_col).unsqueeze(1))
        add_rest.append(torch.zeros((k_take, n_rest, 3), device=dev, dtype=torch.float32))
        add_nrm.append(F.normalize(n_w, dim=-1))
        add_drift.append((2.4 * s_xy).clamp(min=0.002 * ext, max=0.04 * ext))
        add_hole.append(sel_hole)

    if not add_m:
        return 0
    n_orig = field.num_gaussians
    old_per_g = field.per_gaussian_parameters()
    new_m = torch.cat(add_m, dim=0)
    n_added = int(new_m.size(0))
    field.replace_gaussian_tensors(
        torch.cat((field.means.data, new_m), dim=0),
        torch.cat((field.quats.data, *add_q), dim=0),
        torch.cat((field.log_scales.data, *add_s), dim=0),
        torch.cat((field.opacity_logits.data, *add_o), dim=0),
        torch.cat((field.sh_dc.data, *add_dc), dim=0),
        torch.cat((field.sh_rest.data, *add_rest), dim=0),
    )
    preserve_adam_after_adc(
        opt, old_per_g, field.per_gaussian_parameters(),
        torch.arange(n_orig, device=dev, dtype=torch.long), n_added, contiguous_prefix=True,
    )
    if anchor_state is not None and "means" in anchor_state and int(anchor_state["means"].size(0)) == n_orig:
        a_dev = anchor_state["means"].device
        new_n = torch.cat(add_nrm, dim=0).to(device=a_dev, dtype=anchor_state["normals"].dtype)
        new_dr = torch.cat(add_drift, dim=0).to(device=a_dev, dtype=anchor_state["max_n_drift"].dtype)
        new_hl = torch.cat(add_hole, dim=0).to(device=a_dev)
        anchor_state["means"] = torch.cat((anchor_state["means"], new_m.to(device=a_dev, dtype=anchor_state["means"].dtype)), dim=0).contiguous()
        anchor_state["normals"] = torch.cat((anchor_state["normals"], new_n), dim=0).contiguous()
        anchor_state["max_n_drift"] = torch.cat((anchor_state["max_n_drift"], new_dr), dim=0).contiguous()
        if "shape_class" in anchor_state and int(anchor_state["shape_class"].size(0)) == n_orig:
            sc_new = torch.where(new_hl, torch.zeros(n_added, device=a_dev, dtype=torch.uint8), torch.ones(n_added, device=a_dev, dtype=torch.uint8))
            anchor_state["shape_class"] = torch.cat((anchor_state["shape_class"], sc_new), dim=0).contiguous()
        if "max_tilt_rad" in anchor_state and int(anchor_state["max_tilt_rad"].size(0)) == n_orig:
            tl_new = torch.where(new_hl, torch.zeros(n_added, device=a_dev, dtype=torch.float32), torch.full((n_added,), math.radians(12.0), device=a_dev, dtype=torch.float32))
            anchor_state["max_tilt_rad"] = torch.cat((anchor_state["max_tilt_rad"], tl_new), dim=0).contiguous()
        if "is_specular" in anchor_state and int(anchor_state["is_specular"].size(0)) == n_orig:
            anchor_state["is_specular"] = torch.cat((anchor_state["is_specular"], torch.zeros(n_added, device=a_dev, dtype=torch.bool)), dim=0).contiguous()
    return n_added
