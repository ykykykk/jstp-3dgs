"""O(N) spatial hashing, 7-DoF Umeyama Sim(3) alignment, and disjoint spatial block partitioning."""
from dataclasses import dataclass
import math

import torch
from torch import Tensor

from .geometry import se3_from_rt


def _spatial_voxel_hash(pts: Tensor, p_min: Tensor, voxel_size: float) -> Tensor:
    """Compute 64-bit spatial voxel hash keys for [N, 3] points."""
    coords = torch.floor((pts - p_min.unsqueeze(0)) / max(voxel_size, 1e-6)).to(torch.int64)
    vx, vy, vz = coords[:, 0], coords[:, 1], coords[:, 2]
    return (vx * 73856093) ^ (vy * 19349663) ^ (vz * 83492791)


def _linear_voxel_key(pts: Tensor, p_min: Tensor, span: float, grid_res: int) -> Tensor:
    """Compute lexicographical grid key preserving x-locality for fast sorted window KNN."""
    h = max(span / float(max(2, grid_res)), 1e-6)
    coords = torch.floor((pts - p_min.unsqueeze(0)) / h).to(torch.int64).clamp(0, grid_res + 1)
    stride = int(grid_res) + 4
    return coords[:, 0] + coords[:, 1] * stride + coords[:, 2] * (stride * stride)


@torch.no_grad()
def estimate_scales_spatial_hash(pts: Tensor, extent: float, *, k: int = 3) -> Tensor:
    """Estimate O(N log N) isotropic initial log-scales [N, 3] without O(N^2) distance matrices."""
    n = pts.size(0)
    dev = pts.device
    if n == 0:
        return torch.zeros((0, 3), device=dev, dtype=torch.float32)
    if n < 4:
        return torch.full((n, 3), math.log(max(0.03 * extent, 1e-3)), device=dev, dtype=torch.float32)

    pts_f = pts.float()
    k_eff = min(k, n - 1)
    if n <= 1024:
        d = torch.cdist(pts_f, pts_f) + torch.eye(n, device=dev) * 1e6
        nn_d = d.topk(k_eff, dim=-1, largest=False).values.mean(dim=-1)
    else:
        p_min = pts_f.min(dim=0).values
        p_max = pts_f.max(dim=0).values
        span = max(float(extent), float((p_max - p_min).norm().item()), 1e-3)
        res_f = int(max(12, min(256, round((float(n) ** (1.0 / 3.0)) * 0.7))))
        res_c = max(6, res_f // 4)

        best_k_d = torch.full((n, k_eff), 1e9, device=dev, dtype=torch.float32)
        for grid_res, half_win in ((res_f, 8), (res_c, 6)):
            keys = _linear_voxel_key(pts_f, p_min, span, grid_res)
            order = torch.argsort(keys)
            pts_s = pts_f[order]
            offs = torch.tensor(
                [o for o in range(-half_win, half_win + 1) if o != 0],
                device=dev,
                dtype=torch.long,
            )
            cur_k_s = torch.empty((n, k_eff), device=dev, dtype=torch.float32)
            chunk = 65536
            for s0 in range(0, n, chunk):
                s1 = min(n, s0 + chunk)
                idx = torch.arange(s0, s1, device=dev, dtype=torch.long).unsqueeze(1)
                nbr = idx + offs.unsqueeze(0)
                invalid = (nbr < 0) | (nbr >= n)
                nbr_c = nbr.clamp(0, n - 1)
                d_w = (pts_s[s0:s1].unsqueeze(1) - pts_s[nbr_c]).norm(dim=-1)
                d_w = d_w.masked_fill(invalid | (d_w <= 1e-9), 1e9)
                cur_k_s[s0:s1] = d_w.topk(k_eff, dim=-1, largest=False).values

            cur_orig = torch.empty_like(cur_k_s)
            cur_orig[order] = cur_k_s
            merged = torch.cat((best_k_d, cur_orig), dim=-1)
            best_k_d = merged.topk(k_eff, dim=-1, largest=False).values

        # Deterministic strided fallback guarantees valid distance even for completely isolated outlier points
        n_samp = min(128, n)
        step = max(1, n // n_samp)
        samp = pts_f[::step][:n_samp]
        chunk_fb = 32768
        for s0 in range(0, n, chunk_fb):
            s1 = min(n, s0 + chunk_fb)
            d_fb = torch.cdist(pts_f[s0:s1], samp)
            d_fb = d_fb.masked_fill(d_fb <= 1e-9, 1e9)
            k_fb = d_fb.topk(min(k_eff, samp.size(0)), dim=-1, largest=False).values
            best_k_d[s0:s1] = torch.cat((best_k_d[s0:s1], k_fb), dim=-1).topk(k_eff, dim=-1, largest=False).values

        nn_d = best_k_d.clamp(max=1e4).mean(dim=-1)

    s = (0.65 * nn_d).clamp(0.015 * max(extent, 1e-3), 0.25 * max(extent, 1e-3))
    return torch.log(s).unsqueeze(-1).expand(-1, 3).contiguous()


@torch.no_grad()
def assign_neighbor_indices_hash(query_pts: Tensor, ref_pts: Tensor) -> Tensor:
    """Find O((N_q + N_r) log N_r) nearest neighbor index in ref_pts for every point in query_pts."""
    n_q = query_pts.size(0)
    n_r = ref_pts.size(0)
    dev = query_pts.device
    if n_q == 0 or n_r == 0:
        return torch.zeros(n_q, device=dev, dtype=torch.long)

    q_f = query_pts.float()
    r_f = ref_pts.float()
    if n_q * n_r <= 4_000_000:
        return torch.cdist(q_f, r_f).argmin(dim=-1)

    if n_r > 65_536:
        step = max(1, n_r // 65_536)
        r_samp = r_f[::step][:65_536]
    else:
        r_samp = r_f
    r_lo = torch.quantile(r_samp, 0.01, dim=0)
    r_hi = torch.quantile(r_samp, 0.99, dim=0)
    span_xyz = (r_hi - r_lo).clamp_min(1e-3)

    res_f = int(max(16, min(192, round((float(n_r) ** (1.0 / 3.0)) * 1.35))))
    res_c = max(8, res_f // 2)

    def _shifted_lex_key(
        pts: Tensor,
        origin: Tensor,
        span: Tensor,
        grid_res: int,
        shift: float,
    ) -> Tensor:
        h_xyz = span / float(max(2, grid_res))
        coords = (
            torch.floor((pts - origin.unsqueeze(0)) / h_xyz.unsqueeze(0) + shift)
            .to(torch.int64)
            .clamp(0, grid_res + 1)
        )
        stride = int(grid_res) + 4
        return coords[:, 0] + coords[:, 1] * stride + coords[:, 2] * (stride * stride)

    best_idx = torch.zeros(n_q, device=dev, dtype=torch.long)
    best_d2 = torch.full((n_q,), float("inf"), device=dev, dtype=torch.float32)

    offs = torch.arange(-6, 18, device=dev, dtype=torch.long)
    for grid_res, shift in ((res_f, 0.0), (res_f, 0.5), (res_c, 0.25)):
        k_r = _shifted_lex_key(r_f, r_lo, span_xyz, grid_res, shift)
        k_q = _shifted_lex_key(q_f, r_lo, span_xyz, grid_res, shift)
        order_r = torch.argsort(k_r)
        k_r_s = k_r[order_r]
        pos = torch.searchsorted(k_r_s, k_q)

        chunk = 65536
        for s0 in range(0, n_q, chunk):
            s1 = min(n_q, s0 + chunk)
            cand_s = (pos[s0:s1].unsqueeze(1) + offs.unsqueeze(0)).clamp(0, n_r - 1)
            cand_r = order_r[cand_s]
            diff = q_f[s0:s1].unsqueeze(1) - r_f[cand_r]
            d2 = (diff * diff).sum(dim=-1)
            loc_min_d2, loc_arg = d2.min(dim=-1)
            improved = loc_min_d2 < best_d2[s0:s1]
            best_d2[s0:s1] = torch.where(improved, loc_min_d2, best_d2[s0:s1])
            chosen_r = cand_r.gather(1, loc_arg.unsqueeze(1)).squeeze(1)
            best_idx[s0:s1] = torch.where(improved, chosen_r, best_idx[s0:s1])

    # Strided coarse fallback to prevent any empty hash bucket miss
    stride = max(1, n_r // 512)
    fb_ids = torch.arange(0, n_r, stride, device=dev, dtype=torch.long)[:512]
    r_fb = r_f[fb_ids]
    chunk_q = 8192
    for s0 in range(0, n_q, chunk_q):
        s1 = min(n_q, s0 + chunk_q)
        diff = q_f[s0:s1].unsqueeze(1) - r_fb.unsqueeze(0)
        d2 = (diff * diff).sum(dim=-1)
        loc_min_d2, loc_arg = d2.min(dim=-1)
        improved = loc_min_d2 < best_d2[s0:s1]
        best_d2[s0:s1] = torch.where(improved, loc_min_d2, best_d2[s0:s1])
        best_idx[s0:s1] = torch.where(improved, fb_ids[loc_arg], best_idx[s0:s1])

    return best_idx


@torch.no_grad()
def estimate_sim3_umeyama(
    src_pts: Tensor,
    dst_pts: Tensor,
    *,
    with_scale: bool = True,
) -> tuple[float, Tensor, Tensor]:
    """Closed-form Umeyama 7-DoF Sim(3) fitting dst ~= scale * R @ src + t."""
    if src_pts.size(0) < 3 or dst_pts.size(0) != src_pts.size(0):
        raise ValueError(f"Need >=3 matched point pairs for Umeyama Sim(3), got {src_pts.shape} vs {dst_pts.shape}")

    src = src_pts.float()
    dst = dst_pts.float()
    dev = src.device

    mu_s = src.mean(dim=0)
    mu_d = dst.mean(dim=0)
    sc = src - mu_s
    dc = dst - mu_d
    var_s = float((sc * sc).sum(dim=-1).mean().clamp_min(1e-10).item())
    cov = (dc.t() @ sc) / float(src.size(0))

    U, S, Vh = torch.linalg.svd(cov)
    det_sign = 1.0 if float(torch.linalg.det(U @ Vh).item()) >= 0.0 else -1.0
    D = torch.diag(torch.tensor([1.0, 1.0, det_sign], device=dev, dtype=torch.float32))
    R = U @ D @ Vh
    if with_scale:
        scale = max(1e-4, float((D.diagonal() * S).sum().item()) / var_s)
    else:
        scale = 1.0
    t = mu_d - scale * (R @ mu_s)
    return scale, R.detach(), t.detach()


@torch.no_grad()
def apply_sim3_to_points(pts: Tensor, scale: float, R_sim: Tensor, t_sim: Tensor) -> Tensor:
    """Transform 3D points [..., 3] via X_dst = scale * R_sim @ X_src + t_sim."""
    R = R_sim.to(device=pts.device, dtype=torch.float32)
    t = t_sim.to(device=pts.device, dtype=torch.float32)
    return float(scale) * (pts.float() @ R.t()) + t


@torch.no_grad()
def apply_sim3_to_pose_w2c(T_w2c: Tensor, scale: float, R_sim: Tensor, t_sim: Tensor) -> Tensor:
    """Transform a world-to-camera pose into the scaled/rotated destination world frame cleanly."""
    dev = T_w2c.device
    R_src = T_w2c[:3, :3].float()
    t_src = T_w2c[:3, 3].float()
    R = R_sim.to(device=dev, dtype=torch.float32)
    t = t_sim.to(device=dev, dtype=torch.float32)
    R_dst = R_src @ R.t()
    t_dst = float(scale) * t_src - (R_dst @ t)
    return se3_from_rt(R_dst, t_dst)


@torch.no_grad()
def _two_cam_sim3(
    common: list[int],
    poses_src: dict[int, Tensor],
    poses_dst: dict[int, Tensor],
    dev: torch.device,
) -> tuple[float, Tensor, Tensor]:
    """Closed-form 2-view Sim(3) from shared camera centers and orientations."""
    ps = torch.stack([-(poses_src[v][:3, :3].t() @ poses_src[v][:3, 3]).to(dev, dtype=torch.float32) for v in common], dim=0)
    pd = torch.stack([-(poses_dst[v][:3, :3].t() @ poses_dst[v][:3, 3]).to(dev, dtype=torch.float32) for v in common], dim=0)
    ds = float((ps[1] - ps[0]).norm().clamp_min(1e-5).item())
    dd = float((pd[1] - pd[0]).norm().clamp_min(1e-5).item())
    scale = max(1e-4, dd / ds)
    R_sum = torch.zeros((3, 3), device=dev, dtype=torch.float32)
    for v in common:
        Rs = poses_src[v][:3, :3].to(dev, dtype=torch.float32)
        Rd = poses_dst[v][:3, :3].to(dev, dtype=torch.float32)
        R_sum = R_sum + (Rd.t() @ Rs)
    U, _, Vh = torch.linalg.svd(R_sum)
    det_sign = 1.0 if float(torch.linalg.det(U @ Vh).item()) >= 0.0 else -1.0
    D = torch.diag(torch.tensor([1.0, 1.0, det_sign], device=dev, dtype=torch.float32))
    R_sim = U @ D @ Vh
    t_sim = pd.mean(dim=0) - scale * (R_sim @ ps.mean(dim=0))
    return scale, R_sim.detach(), t_sim.detach()


@torch.no_grad()
def estimate_sim3_from_poses(
    poses_src: dict[int, Tensor],
    poses_dst: dict[int, Tensor],
    *,
    shared_tracks_src: Tensor | None = None,
    shared_tracks_dst: Tensor | None = None,
    ransac_iters: int = 64,
    seed: int = 42,
) -> tuple[float, Tensor, Tensor, int]:
    """Estimate robust 7-DoF Sim(3) from shared cameras (+ optional shared 3D points) via RANSAC + Umeyama."""
    common = sorted(set(poses_src.keys()) & set(poses_dst.keys()))
    if len(common) == 0 and (shared_tracks_src is None or shared_tracks_src.size(0) < 3):
        raise ValueError("Need overlapping views or >=3 shared 3D tracks to estimate Sim(3) bridge")

    dev = next(iter(poses_dst.values())).device if poses_dst else shared_tracks_dst.device
    c_src_list = [-(poses_src[v][:3, :3].t() @ poses_src[v][:3, 3]).to(dev, dtype=torch.float32) for v in common]
    c_dst_list = [-(poses_dst[v][:3, :3].t() @ poses_dst[v][:3, 3]).to(dev, dtype=torch.float32) for v in common]
    n_cam = len(c_src_list)

    has_tracks = shared_tracks_src is not None and shared_tracks_dst is not None and shared_tracks_src.size(0) > 0
    if not has_tracks:
        if n_cam == 2:
            scale, R_sim, t_sim = _two_cam_sim3(common, poses_src, poses_dst, dev)
            return scale, R_sim, t_sim, 2
        if n_cam < 2:
            raise ValueError("Need at least 2 shared views to estimate Sim(3) bridge")
        pts_s = torch.stack(c_src_list, dim=0)
        pts_d = torch.stack(c_dst_list, dim=0)
    else:
        pts_s = torch.cat(
            ([torch.stack(c_src_list, dim=0)] if c_src_list else []) + [shared_tracks_src.to(dev, dtype=torch.float32)],
            dim=0,
        )
        pts_d = torch.cat(
            ([torch.stack(c_dst_list, dim=0)] if c_dst_list else []) + [shared_tracks_dst.to(dev, dtype=torch.float32)],
            dim=0,
        )

    s_cam_ref: float | None = None
    seed_sim3: tuple[float, Tensor, Tensor] | None = None
    if n_cam >= 2:
        c_s_t = torch.stack(c_src_list, dim=0)
        c_d_t = torch.stack(c_dst_list, dim=0)
        ratios: list[float] = []
        for i in range(n_cam):
            for j in range(i + 1, n_cam):
                ds = float((c_s_t[j] - c_s_t[i]).norm().item())
                dd = float((c_d_t[j] - c_d_t[i]).norm().item())
                if ds > 1e-4 and dd > 1e-4:
                    ratios.append(dd / ds)
        if ratios:
            s_cam_ref = float(torch.tensor(ratios, dtype=torch.float32).median().item())
        if n_cam == 2:
            seed_sim3 = _two_cam_sim3(common, poses_src, poses_dst, dev)
        else:
            seed_sim3 = estimate_sim3_umeyama(c_s_t, c_d_t, with_scale=True)

    def _scale_ok(sc: float) -> bool:
        if s_cam_ref is None:
            return True
        return (0.4 * s_cam_ref) <= sc <= (2.5 * s_cam_ref)

    m = pts_s.size(0)
    if m == 3:
        scale, R_sim, t_sim = estimate_sim3_umeyama(pts_s, pts_d, with_scale=True)
        if seed_sim3 is not None and not _scale_ok(scale):
            return seed_sim3[0], seed_sim3[1], seed_sim3[2], n_cam
        return scale, R_sim, t_sim, 3

    dst_span = float((pts_d - pts_d.mean(dim=0)).norm(dim=-1).median().clamp_min(1e-2).item())
    thresh = max(1e-2, 0.08 * dst_span)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    def _eval_candidate(s_c: float, R_c: Tensor, t_c: Tensor) -> tuple[float, Tensor] | None:
        pred_d = apply_sim3_to_points(pts_s, s_c, R_c, t_c)
        err = (pred_d - pts_d).norm(dim=-1)
        inl = err < thresh
        cam_inliers = int(inl[:n_cam].sum().item()) if n_cam > 0 else 0
        if n_cam >= 2 and cam_inliers < min(2, n_cam):
            return None
        if int(inl.sum().item()) < 3:
            return None
        score = (
            float(inl.sum().item())
            + 4.0 * float(cam_inliers)
            - 0.05 * float(err.clamp(max=thresh).mean().item()) / max(thresh, 1e-4)
        )
        return score, inl

    best_inl_mask = torch.zeros(m, dtype=torch.bool, device=dev)
    best_score = -1e18
    seed_score = -1e18
    if seed_sim3 is not None:
        ev = _eval_candidate(*seed_sim3)
        if ev is not None:
            seed_score, best_inl_mask = ev
            best_score = seed_score

    candidate_beat_seed = seed_sim3 is None
    for _ in range(max(1, ransac_iters)):
        idx = torch.randperm(m, generator=gen)[:3].to(dev)
        s_cand, R_cand, t_cand = estimate_sim3_umeyama(pts_s[idx], pts_d[idx], with_scale=True)
        if not _scale_ok(s_cand):
            continue
        ev = _eval_candidate(s_cand, R_cand, t_cand)
        if ev is None:
            continue
        score, inl = ev
        if score > best_score:
            best_score = score
            best_inl_mask = inl
            if seed_sim3 is None or score > seed_score:
                candidate_beat_seed = True

    if seed_sim3 is not None and not candidate_beat_seed:
        return seed_sim3[0], seed_sim3[1], seed_sim3[2], max(n_cam, int(best_inl_mask.sum().item()))

    if int(best_inl_mask.sum().item()) >= 3:
        scale, R_sim, t_sim = estimate_sim3_umeyama(pts_s[best_inl_mask], pts_d[best_inl_mask], with_scale=True)
        n_inl = int(best_inl_mask.sum().item())
    else:
        scale, R_sim, t_sim = estimate_sim3_umeyama(pts_s, pts_d, with_scale=True)
        n_inl = m

    if seed_sim3 is not None and not _scale_ok(scale):
        return seed_sim3[0], seed_sim3[1], seed_sim3[2], max(n_cam, int(best_inl_mask.sum().item()))
    return scale, R_sim, t_sim, n_inl


@dataclass
class SpatialBlock:
    block_id: int
    interior_min: Tensor  # [3] CPU float32
    interior_max: Tensor  # [3] CPU float32
    halo_min: Tensor      # [3] CPU float32
    halo_max: Tensor      # [3] CPU float32
    view_ids: list[int]


def _factor_grid(num_blocks: int, spans: list[float]) -> list[int]:
    """Factor num_blocks along the 3 coordinate axes proportional to spatial extent."""
    counts = [1, 1, 1]
    rem = max(1, int(num_blocks))
    # Factor prime divisors descending, assigning each factor to axis with largest span / counts[ax]
    factors: list[int] = []
    d = 2
    while d * d <= rem:
        while rem % d == 0:
            factors.append(d)
            rem //= d
        d += 1
    if rem > 1:
        factors.append(rem)
    for f in sorted(factors, reverse=True):
        eff = [spans[ax] / float(counts[ax]) for ax in range(3)]
        best_ax = max(range(3), key=lambda ax: eff[ax])
        counts[best_ax] *= f
    return counts


@torch.no_grad()
def partition_scene_blocks(
    pts3d: Tensor,
    poses_w2c: dict[int, Tensor],
    *,
    num_blocks: int,
    halo_ratio: float = 0.20,
    min_views_per_block: int = 4,
    K: Tensor | None = None,
    image_size: tuple[int, int] | None = None,
    min_vis_frac: float = 0.02,
) -> list[SpatialBlock]:
    """Partition 3D space via recursive local-median KD-tree and assign frustum-visible camera views."""
    all_vids = sorted(poses_w2c.keys())
    if num_blocks <= 1 or pts3d.size(0) < 16:
        inf_min = torch.full((3,), -1e9, dtype=torch.float32)
        inf_max = torch.full((3,), 1e9, dtype=torch.float32)
        return [
            SpatialBlock(
                block_id=0,
                interior_min=inf_min,
                interior_max=inf_max,
                halo_min=inf_min,
                halo_max=inf_max,
                view_ids=all_vids,
            )
        ]

    pts = pts3d.detach().cpu().float()
    if pts.size(0) > 65_536:
        stride = max(1, pts.size(0) // 65_536)
        pts_q = pts[::stride][:65_536]
    else:
        pts_q = pts

    q_low_glob = torch.quantile(pts_q, 0.02, dim=0)
    q_high_glob = torch.quantile(pts_q, 0.98, dim=0)
    spans_glob = (q_high_glob - q_low_glob).clamp_min(0.25)
    scene_rad = float(spans_glob.norm().item())

    leaves: list[tuple[list[float], list[float], list[float], list[float], Tensor]] = []

    def _choose_cut(col: Tensor, frac: float, lo_b: float, hi_b: float) -> float | None:
        n_c = int(col.numel())
        if n_c < 2:
            return None
        c_min = float(col.min().item())
        c_max = float(col.max().item())
        if (c_max - c_min) <= 1e-6:
            return None
        q_val = float(torch.quantile(col, frac).item())
        mid_val = float(col.mean().item())
        box_mid = 0.5 * (c_min + c_max)
        # Try exact quantile first; fall back to mean/box_mid if quantile pins all points to one side
        for cand in (q_val, mid_val, box_mid):
            if (lo_b + 1e-6) < cand < (hi_b - 1e-6):
                n_l = int((col < cand).sum().item())
                n_r = n_c - n_l
                if n_l > 0 and n_r > 0:
                    return cand
        # If ties stacked on c_min or c_max, split cleanly right above c_min / below c_max
        above_min = col[col > (c_min + 1e-7)]
        if above_min.numel() > 0:
            cand = 0.5 * (c_min + float(above_min.min().item()))
            if (lo_b + 1e-6) < cand < (hi_b - 1e-6) and 0 < int((col < cand).sum().item()) < n_c:
                return cand
        return None

    def _split_node(
        k: int,
        pts_node: Tensor,
        int_min: list[float],
        int_max: list[float],
        hal_min: list[float],
        hal_max: list[float],
        axis_splits: list[int],
    ) -> None:
        if k <= 1:
            leaves.append((int_min, int_max, hal_min, hal_max, pts_node))
            return

        k_left = k // 2
        k_right = k - k_left
        frac = float(k_left) / float(k)

        if pts_node.size(0) >= 4:
            q05 = torch.quantile(pts_node, 0.05, dim=0)
            q95 = torch.quantile(pts_node, 0.95, dim=0)
            local_spans = (q95 - q05).clamp_min(0.0).tolist()
        elif pts_node.size(0) >= 2:
            q05 = pts_node.min(dim=0).values
            q95 = pts_node.max(dim=0).values
            local_spans = (q95 - q05).clamp_min(0.0).tolist()
        else:
            q05 = q_low_glob
            q95 = q_high_glob
            local_spans = [
                max(
                    0.0,
                    (float(q_high_glob[ax].item()) if int_max[ax] > 1e8 else int_max[ax])
                    - (float(q_low_glob[ax].item()) if int_min[ax] < -1e8 else int_min[ax]),
                )
                for ax in range(3)
            ]

        # Prioritize balanced 3D subdivision while adapting to tilted/elongated geometry
        ax_order = sorted(
            range(3),
            key=lambda ax: float(local_spans[ax]) / (1.0 + 0.50 * float(axis_splits[ax])),
            reverse=True,
        )

        chosen_ax: int | None = None
        chosen_cut: float | None = None
        for ax in ax_order:
            cut = _choose_cut(pts_node[:, ax], frac, int_min[ax], int_max[ax])
            if cut is not None:
                chosen_ax = ax
                chosen_cut = cut
                break

        if chosen_ax is None or chosen_cut is None:
            # Geometric fallback when subtree has <2 distinct points: split widest bounded span
            best_span = -1.0
            for ax in range(3):
                lo_f = float(q_low_glob[ax].item()) if int_min[ax] < -1e8 else int_min[ax]
                hi_f = float(q_high_glob[ax].item()) if int_max[ax] > 1e8 else int_max[ax]
                sp = (hi_f - lo_f) / (1.0 + 0.50 * float(axis_splits[ax]))
                if (hi_f - lo_f) > 2e-5 and sp > best_span:
                    best_span = sp
                    chosen_ax = ax
                    chosen_cut = 0.5 * (lo_f + hi_f)
            if chosen_ax is None or chosen_cut is None:
                chosen_ax = 0
                lo_f = -1.0 if int_min[0] < -1e8 else int_min[0]
                hi_f = 1.0 if int_max[0] > 1e8 else int_max[0]
                chosen_cut = 0.5 * (lo_f + hi_f)

        ref_lo = float(q05[chosen_ax].item()) if int_min[chosen_ax] < -1e8 else int_min[chosen_ax]
        ref_hi = float(q95[chosen_ax].item()) if int_max[chosen_ax] > 1e8 else int_max[chosen_ax]
        span_left = max(0.05, chosen_cut - ref_lo)
        span_right = max(0.05, ref_hi - chosen_cut)
        pad = float(halo_ratio) * min(span_left, span_right)

        imin_l, imax_l = list(int_min), list(int_max)
        hmin_l, hmax_l = list(hal_min), list(hal_max)
        imax_l[chosen_ax] = chosen_cut
        hmax_l[chosen_ax] = min(hal_max[chosen_ax], chosen_cut + pad)

        imin_r, imax_r = list(int_min), list(int_max)
        hmin_r, hmax_r = list(hal_min), list(hal_max)
        imin_r[chosen_ax] = chosen_cut
        hmin_r[chosen_ax] = max(hal_min[chosen_ax], chosen_cut - pad)

        mask_left = pts_node[:, chosen_ax] < chosen_cut if pts_node.numel() > 0 else torch.zeros(0, dtype=torch.bool)
        pts_left = pts_node[mask_left]
        pts_right = pts_node[~mask_left]
        sp_l = list(axis_splits)
        sp_l[chosen_ax] += 1
        sp_r = list(axis_splits)
        sp_r[chosen_ax] += 1

        _split_node(k_left, pts_left, imin_l, imax_l, hmin_l, hmax_l, sp_l)
        _split_node(k_right, pts_right, imin_r, imax_r, hmin_r, hmax_r, sp_r)

    _split_node(
        int(num_blocks),
        pts_q,
        [-1e9, -1e9, -1e9],
        [1e9, 1e9, 1e9],
        [-1e9, -1e9, -1e9],
        [1e9, 1e9, 1e9],
        [0, 0, 0],
    )

    if all_vids:
        R_all = torch.stack([poses_w2c[v][:3, :3].detach().cpu().float() for v in all_vids], dim=0)
        t_all = torch.stack([poses_w2c[v][:3, 3].detach().cpu().float() for v in all_vids], dim=0)
        cam_centers = -torch.einsum("vij,vi->vj", R_all, t_all)
        cam_fwds = R_all[:, 2, :]
    else:
        R_all = torch.zeros((0, 3, 3), dtype=torch.float32)
        t_all = torch.zeros((0, 3), dtype=torch.float32)
        cam_centers = torch.zeros((0, 3), dtype=torch.float32)
        cam_fwds = torch.zeros((0, 3), dtype=torch.float32)

    use_frustum = (K is not None) and (image_size is not None) and (len(all_vids) > 0)
    if use_frustum and K is not None and image_size is not None:
        K_cpu = K.detach().cpu().float()
        fx = float(K_cpu[0, 0].item())
        fy = float(K_cpu[1, 1].item())
        cx = float(K_cpu[0, 2].item())
        cy = float(K_cpu[1, 2].item())
        img_w, img_h = float(image_size[0]), float(image_size[1])
    else:
        fx = fy = cx = cy = img_w = img_h = 0.0

    blocks: list[SpatialBlock] = []
    for bid, (imin_l, imax_l, hmin_l, hmax_l, pts_leaf) in enumerate(leaves):
        int_min = torch.tensor(imin_l, dtype=torch.float32)
        int_max = torch.tensor(imax_l, dtype=torch.float32)
        hal_min = torch.tensor(hmin_l, dtype=torch.float32)
        hal_max = torch.tensor(hmax_l, dtype=torch.float32)

        ref_min = torch.where(hal_min < -1e8, q_low_glob, hal_min)
        ref_max = torch.where(hal_max > 1e8, q_high_glob, hal_max)
        box_center = 0.5 * (ref_min + ref_max)
        box_span = float((ref_max - ref_min).norm().clamp_min(0.5).item())

        if len(all_vids) == 0:
            assigned_vids: list[int] = []
        else:
            clamped = torch.max(torch.min(cam_centers, ref_max.unsqueeze(0)), ref_min.unsqueeze(0))
            dist_box = (cam_centers - clamped).norm(dim=-1)
            k_min = min(len(all_vids), max(1, min_views_per_block))

            if use_frustum:
                probe_pts = pts_leaf
                if probe_pts.size(0) == 0:
                    m_h = ((pts_q >= hal_min.view(1, 3)) & (pts_q <= hal_max.view(1, 3))).all(dim=-1)
                    probe_pts = pts_q[m_h]
                if probe_pts.size(0) > 2048:
                    st_p = max(1, probe_pts.size(0) // 2048)
                    probe_pts = probe_pts[::st_p][:2048]

                if probe_pts.size(0) > 0:
                    pc = torch.einsum("vij,pj->vpi", R_all, probe_pts) + t_all.unsqueeze(1)
                    z = pc[..., 2]
                    u = fx * (pc[..., 0] / z.clamp_min(1e-5)) + cx
                    v = fy * (pc[..., 1] / z.clamp_min(1e-5)) + cy
                    vis = (z > 0.05) & (u >= 0.0) & (u < img_w) & (v >= 0.0) & (v < img_h)
                    vis_frac = vis.float().mean(dim=1)
                    picked = (vis_frac >= float(min_vis_frac)).nonzero(as_tuple=False).squeeze(-1).tolist()
                    if len(picked) < k_min:
                        vis_vals = vis_frac.tolist()
                        dist_vals = dist_box.tolist()
                        ranked = sorted(
                            range(len(all_vids)),
                            key=lambda vi: (vis_vals[vi] > 0.0, vis_vals[vi], -dist_vals[vi]),
                            reverse=True,
                        )
                        picked = ranked[:k_min]
                    assigned_vids = sorted({all_vids[pi] for pi in picked})
                else:
                    picked = torch.topk(dist_box, k=k_min, largest=False).indices.tolist()
                    assigned_vids = sorted({all_vids[pi] for pi in picked})
            else:
                to_box = box_center.unsqueeze(0) - cam_centers
                to_box_n = to_box / to_box.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                in_front = (to_box_n * cam_fwds).sum(dim=-1) > 0.15
                near = (dist_box <= max(2.2 * box_span, 0.9 * scene_rad)) & (in_front | (dist_box <= box_span))
                picked = near.nonzero(as_tuple=False).squeeze(-1).tolist()
                if len(picked) < k_min:
                    picked = torch.topk(dist_box, k=k_min, largest=False).indices.tolist()
                assigned_vids = sorted({all_vids[pi] for pi in picked})

        blocks.append(
            SpatialBlock(
                block_id=bid,
                interior_min=int_min,
                interior_max=int_max,
                halo_min=hal_min,
                halo_max=hal_max,
                view_ids=assigned_vids,
            )
        )

    return blocks
