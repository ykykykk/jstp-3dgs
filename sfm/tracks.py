"""Indexed multi-view 3D TrackBank, graph partitioning, multi-view DLT retriangulation & cross-world merging."""
from dataclasses import dataclass, field
import gc
import math
import sys
from typing import Callable

import torch
from torch import Tensor
from torch.nn import functional as F

from ..core.geometry import RelativePoseBeam, apply_radial_distortion, apply_sim3_to_points, undistort_norm_points

C0: float = 0.28209479177387814


def _trim_linux_heap() -> None:
    if sys.platform.startswith("linux"):
        try:
            import ctypes

            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass


@dataclass
class _PairEdge:
    i: int
    j: int
    pts_i_px: Tensor
    pts_j_px: Tensor
    pts_i_norm: Tensor
    pts_j_norm: Tensor
    weights: Tensor
    beams: list[RelativePoseBeam]
    idx_i: Tensor | None = None
    idx_j: Tensor | None = None
    F_mat: Tensor | None = None
    num_inliers: int = 0
    homography_ratio: float = 1.0


@dataclass
class _Track:
    xyz: Tensor
    feat: Tensor
    obs: dict[int, Tensor]
    obs_kp: dict[int, int] = field(default_factory=dict)


class TrackBank:
    """Indexed multi-view 3D track bank avoiding O(N_tracks) linear scans."""

    def __init__(self) -> None:
        self.tracks: list[_Track | None] = []
        self.view_to_tracks: dict[int, set[int]] = {}
        self.kp_to_track: dict[tuple[int, int], int] = {}
        self.active_count: int = 0
        self._view_obs_cache: dict[int, tuple[list[int], Tensor, Tensor]] = {}
        self._all_active_cache: tuple[list[int], Tensor, Tensor] | None = None

    def __len__(self) -> int:
        return self.active_count

    def clear(self) -> None:
        self.tracks.clear()
        self.view_to_tracks.clear()
        self.kp_to_track.clear()
        self._view_obs_cache.clear()
        self._all_active_cache = None
        self.active_count = 0

    def add_track(self, tr: _Track) -> int:
        tid = len(self.tracks)
        self.tracks.append(tr)
        self.active_count += 1
        self._all_active_cache = None
        for vid in tr.obs:
            self.view_to_tracks.setdefault(vid, set()).add(tid)
            self._view_obs_cache.pop(vid, None)
        for vid, kp_idx in tr.obs_kp.items():
            if kp_idx >= 0:
                self.kp_to_track[(int(vid), int(kp_idx))] = tid
        return tid

    def add_observation(
        self,
        tid: int,
        vid: int,
        px: Tensor,
        *,
        pt_w: Tensor | None = None,
        feat_u: Tensor | None = None,
        kp_idx: int | None = None,
    ) -> None:
        tr = self.tracks[tid]
        if tr is None:
            return
        if kp_idx is not None and int(kp_idx) >= 0:
            tr.obs_kp[int(vid)] = int(kp_idx)
            self.kp_to_track[(int(vid), int(kp_idx))] = tid
        if vid not in tr.obs:
            n_old = len(tr.obs)
            tr.obs[vid] = px.detach().to(tr.xyz.device)
            self.view_to_tracks.setdefault(vid, set()).add(tid)
            if pt_w is not None and n_old > 0:
                tr.xyz = ((float(n_old) * tr.xyz + pt_w.to(tr.xyz.device)) / float(n_old + 1)).detach()
            if feat_u is not None and 0 < n_old < 2 and feat_u.numel() == tr.feat.numel():
                tr.feat = (
                    F.normalize(float(n_old) * tr.feat.float() + feat_u.to(tr.feat.device, dtype=torch.float32), dim=0)
                    .to(tr.feat.dtype)
                    .detach()
                )
            self._all_active_cache = None
            for v_obs in tr.obs:
                self._view_obs_cache.pop(v_obs, None)

    def remove_observation(self, tid: int, vid: int) -> None:
        tr = self.tracks[tid]
        if tr is None:
            return
        kp = tr.obs_kp.pop(vid, None)
        if kp is not None and self.kp_to_track.get((vid, kp)) == tid:
            self.kp_to_track.pop((vid, kp), None)
        if vid in tr.obs:
            tr.obs.pop(vid, None)
            s = self.view_to_tracks.get(vid)
            if s is not None:
                s.discard(tid)
            self._view_obs_cache.pop(vid, None)
        if len(tr.obs) < 2:
            self.remove_batch({tid})

    def merge_tracks(self, tid_keep: int, tid_drop: int) -> int:
        if tid_keep == tid_drop:
            return tid_keep
        tr_k, tr_d = self.tracks[tid_keep], self.tracks[tid_drop]
        if tr_k is None:
            return tid_drop
        if tr_d is None:
            return tid_keep
        nk, nd = max(1, len(tr_k.obs)), max(1, len(tr_d.obs))
        tr_k.xyz = ((float(nk) * tr_k.xyz + float(nd) * tr_d.xyz.to(tr_k.xyz.device)) / float(nk + nd)).detach()
        tr_k.feat = (
            F.normalize(
                float(nk) * tr_k.feat.float() + float(nd) * tr_d.feat.to(tr_k.feat.device, dtype=torch.float32), dim=0
            )
            .to(tr_k.feat.dtype)
            .detach()
        )
        for vid, px in tr_d.obs.items():
            if vid not in tr_k.obs:
                tr_k.obs[vid] = px.detach().to(tr_k.xyz.device)
                self.view_to_tracks.setdefault(vid, set()).add(tid_keep)
                kp = tr_d.obs_kp.get(vid)
                if kp is not None and kp >= 0:
                    tr_k.obs_kp[vid] = kp
                    self.kp_to_track[(vid, kp)] = tid_keep
        for vid in list(tr_d.obs.keys()):
            s = self.view_to_tracks.get(vid)
            if s is not None:
                s.discard(tid_drop)
            self._view_obs_cache.pop(vid, None)
        for vid, kp in tr_d.obs_kp.items():
            if self.kp_to_track.get((vid, kp)) == tid_drop:
                if tr_k.obs_kp.get(vid) == kp:
                    self.kp_to_track[(vid, kp)] = tid_keep
                else:
                    self.kp_to_track.pop((vid, kp), None)
        for vid in tr_k.obs:
            self._view_obs_cache.pop(vid, None)
        self.tracks[tid_drop] = None
        self.active_count -= 1
        self._all_active_cache = None
        return tid_keep

    def remove_batch(self, drop_tids: set[int]) -> None:
        if not drop_tids:
            return
        self._all_active_cache = None
        for tid in drop_tids:
            tr = self.tracks[tid]
            if tr is None:
                continue
            for vid, kp in tr.obs_kp.items():
                if self.kp_to_track.get((vid, kp)) == tid:
                    self.kp_to_track.pop((vid, kp), None)
            for vid in tr.obs:
                s = self.view_to_tracks.get(vid)
                if s is not None:
                    s.discard(tid)
                self._view_obs_cache.pop(vid, None)
            self.tracks[tid] = None
            self.active_count -= 1

    def update_xyz_batch(self, tids: list[int], new_xyz: Tensor) -> None:
        if not tids:
            return
        first_tr = next((self.tracks[t] for t in tids if self.tracks[t] is not None), None)
        if first_tr is None:
            return
        new_xyz_dst = new_xyz.detach().to(first_tr.xyz.device)
        self._all_active_cache = None
        if len(tids) > 64:
            self._view_obs_cache.clear()
            for i, tid in enumerate(tids):
                tr = self.tracks[tid]
                if tr is not None:
                    tr.xyz = new_xyz_dst[i]
        else:
            for i, tid in enumerate(tids):
                tr = self.tracks[tid]
                if tr is not None:
                    tr.xyz = new_xyz_dst[i]
                    for v_obs in tr.obs:
                        self._view_obs_cache.pop(v_obs, None)

    def get_view_obs(
        self, vid: int, device: torch.device | None = None
    ) -> tuple[list[int], Tensor | None, Tensor | None]:
        cached = self._view_obs_cache.get(vid)
        if cached is not None:
            valid_tids, px_t, xyz_t = cached
            if device is not None and (px_t.device != device or xyz_t.device != device):
                px_d, xyz_d = px_t.to(device), xyz_t.to(device)
                self._view_obs_cache[vid] = (valid_tids, px_d, xyz_d)
                return valid_tids, px_d, xyz_d
            return valid_tids, px_t, xyz_t

        tids = sorted(self.view_to_tracks.get(vid, ()))
        if not tids:
            return [], None, None
        pxs, xyzs, valid_tids = [], [], []
        for tid in tids:
            tr = self.tracks[tid]
            if tr is None or vid not in tr.obs:
                continue
            valid_tids.append(tid)
            pxs.append(tr.obs[vid])
            xyzs.append(tr.xyz)
        if not valid_tids:
            return [], None, None
        px_t, xyz_t = torch.stack(pxs, dim=0), torch.stack(xyzs, dim=0)
        if device is not None:
            px_t, xyz_t = px_t.to(device), xyz_t.to(device)
        self._view_obs_cache[vid] = (valid_tids, px_t, xyz_t)
        return valid_tids, px_t, xyz_t

    def get_ba_tensors(
        self, solve_views: set[int], device: torch.device
    ) -> tuple[list[int], Tensor | None, list[int], Tensor | None, Tensor | None, Tensor | None]:
        solve_sorted = sorted(solve_views)
        vid_to_loc = {vid: vi for vi, vid in enumerate(solve_sorted)}
        tid_counts: dict[int, int] = {}
        per_view_data: list[tuple[int, int, list[int], Tensor]] = []
        for vid in solve_sorted:
            tids_v, px_v, _ = self.get_view_obs(vid, device=device)
            if not tids_v or px_v is None:
                continue
            for t in tids_v:
                tid_counts[t] = tid_counts.get(t, 0) + 1
            per_view_data.append((vid, vid_to_loc[vid], tids_v, px_v))

        active_tids = sorted(t for t, c in tid_counts.items() if c >= 2)
        if len(active_tids) < 4:
            return active_tids, None, [], None, None, None
        tid_to_loc = {t: idx for idx, t in enumerate(active_tids)}
        pts_t = torch.stack([self.tracks[t].xyz for t in active_tids], dim=0).to(device=device, dtype=torch.float32)

        obs_v_ids: list[int] = []
        obs_v_locs: list[int] = []
        obs_pt_idx_parts: list[Tensor] = []
        obs_px_parts: list[Tensor] = []
        for vid, v_loc, tids_v, px_v in per_view_data:
            sel_pos: list[int] = []
            sel_pt_idx: list[int] = []
            for pos, t in enumerate(tids_v):
                pt_loc = tid_to_loc.get(t)
                if pt_loc is not None:
                    sel_pos.append(pos)
                    sel_pt_idx.append(pt_loc)
                    obs_v_ids.append(vid)
                    obs_v_locs.append(v_loc)
            if sel_pos:
                pos_t = torch.tensor(sel_pos, device=device, dtype=torch.long)
                obs_pt_idx_parts.append(torch.tensor(sel_pt_idx, device=device, dtype=torch.long))
                obs_px_parts.append(px_v[pos_t])

        if len(obs_v_ids) < 8:
            return active_tids, pts_t, [], None, None, None
        return (
            active_tids,
            pts_t,
            obs_v_ids,
            torch.tensor(obs_v_locs, device=device, dtype=torch.long),
            torch.cat(obs_pt_idx_parts, dim=0),
            torch.cat(obs_px_parts, dim=0),
        )

    def active_tids_for_views(self, views: set[int], *, min_obs: int = 2) -> list[int]:
        cand_counts: dict[int, int] = {}
        for vid in views:
            for tid in self.view_to_tracks.get(vid, ()):
                if self.tracks[tid] is not None:
                    cand_counts[tid] = cand_counts.get(tid, 0) + 1
        return [tid for tid, cnt in cand_counts.items() if cnt >= min_obs]

    def all_active(self, device: torch.device | None = None) -> tuple[list[int], Tensor, Tensor]:
        if self._all_active_cache is not None:
            tids_c, xt_c, ft_c = self._all_active_cache
            if device is not None and (xt_c.device != device or ft_c.device != device):
                xt_d, ft_d = xt_c.to(device), ft_c.to(device)
                self._all_active_cache = (tids_c, xt_d, ft_d)
                return tids_c, xt_d, ft_d
            return tids_c, xt_c, ft_c

        tids, xyzs, feats = [], [], []
        for tid, tr in enumerate(self.tracks):
            if tr is not None:
                tids.append(tid)
                xyzs.append(tr.xyz)
                feats.append(tr.feat)
        if not tids:
            dev = device or torch.device("cpu")
            return [], torch.zeros((0, 3), device=dev), torch.zeros((0, 1), device=dev)
        target_dim = max(int(f.numel()) for f in feats)
        if any(int(f.numel()) != target_dim for f in feats):
            feats = [
                f if int(f.numel()) == target_dim else (f[:target_dim] if int(f.numel()) > target_dim else F.pad(f, (0, target_dim - int(f.numel()))))
                for f in feats
            ]
        xt, ft = torch.stack(xyzs, dim=0), torch.stack(feats, dim=0)
        if device is not None:
            xt, ft = xt.to(device), ft.to(device)
        self._all_active_cache = (tids, xt, ft)
        return tids, xt, ft


@dataclass
class AlignmentReport:
    admitted_views: list[int]
    rejected_views: list[int]
    reserve_events: int
    loop_closures: int
    num_tracks: int
    seed_pair: tuple[int, int]
    sensory_stats: dict[str, float] = field(default_factory=dict)
    per_view_status: list[dict] = field(default_factory=list)
    ba_median_reproj_norm: float = 0.0
    num_local_worlds: int = 1
    ba_median_reproj_px: float = 0.0
    stage1_seconds: float = 0.0
    stage2_seconds: float = 0.0
    calibrated_focal_px: float = 0.0
    focal_sweep_px: float = 0.0
    calibrated_k1: float = 0.0
    calibrated_k2: float = 0.0
    stage1_peak_vram_mb: float = 0.0
    stage2_peak_vram_mb: float = 0.0


def _rgb_to_sh_dc(rgb: Tensor) -> Tensor:
    return (rgb.float().clamp(0.0, 1.0) - 0.5) / C0


def _sample_rgb_at_px(img_hwc: Tensor, pts_px: Tensor) -> Tensor:
    h, w, _ = img_hwc.shape
    xs = pts_px[:, 0].floor().long().clamp(0, w - 1)
    ys = pts_px[:, 1].floor().long().clamp(0, h - 1)
    return img_hwc[ys, xs]


@torch.no_grad()
def clean_sparse_point_cloud(
    pts_xyz: Tensor,
    poses_w2c: dict[int, Tensor] | Tensor | None = None,
    *,
    ext: float = 0.0,
    min_keep_frac: float = 0.88,
) -> Tensor:
    """Photogrammetry-grade statistical & spatial-isolation outlier filter for sparse SfM clouds.

    Returns a boolean keep mask [N] eliminating wild high-altitude/far-field triangulation outliers
    that otherwise inflate MVS depth bounds and seed mid-air floaters.
    """
    n = int(pts_xyz.size(0))
    dev = pts_xyz.device
    if n == 0:
        return torch.zeros((0,), device=dev, dtype=torch.bool)
    pts = pts_xyz.detach().float()
    keep = torch.isfinite(pts).all(dim=-1)
    if int(keep.sum().item()) < 64:
        return keep

    pts_fin = pts[keep]
    med = pts_fin.median(dim=0).values
    rad = (pts_fin - med.unsqueeze(0)).norm(dim=-1)
    q25, q50, q75, q95 = (
        float(torch.quantile(rad, 0.25).item()),
        float(torch.quantile(rad, 0.50).item()),
        float(torch.quantile(rad, 0.75).item()),
        float(torch.quantile(rad, 0.95).item()),
    )
    iqr = max(1e-4, q75 - q25)
    ext_eff = max(float(ext), q50, iqr)
    # 1. Global radial envelope: discard extreme distant/high-altitude outliers (e.g. +2000m wild rays)
    r_max = max(q95 * 1.85, q50 + 6.0 * iqr, 4.0 * ext_eff)
    rad_all = (pts - med.unsqueeze(0)).norm(dim=-1)
    cand = keep & (rad_all <= r_max)

    # 2. Camera-distance sanity envelope (reject points impossibly far from all cameras)
    cam_cs: Tensor | None = None
    if isinstance(poses_w2c, dict) and poses_w2c:
        cs_list = [-(T[:3, :3].detach().float().t() @ T[:3, 3].detach().float()) for T in poses_w2c.values()]
        cam_cs = torch.stack(cs_list, dim=0).to(dev)
    elif torch.is_tensor(poses_w2c) and poses_w2c.ndim == 3 and poses_w2c.size(0) > 0:
        R_c = poses_w2c[:, :3, :3].detach().float().to(dev)
        t_c = poses_w2c[:, :3, 3].detach().float().to(dev)
        cam_cs = -torch.einsum("nji,nj->ni", R_c, t_c)

    if cam_cs is not None and cam_cs.size(0) >= 2 and int(cand.sum().item()) >= 64:
        cam_sub = cam_cs[:: max(1, cam_cs.size(0) // 128)][:128]
        d_cam = torch.empty(n, device=dev, dtype=torch.float32)
        for s0 in range(0, n, 16384):
            s1 = min(n, s0 + 16384)
            d_cam[s0:s1] = torch.cdist(pts[s0:s1], cam_sub).min(dim=-1).values
        d_med = float(d_cam[cand].median().item())
        d_q90 = float(torch.quantile(d_cam[cand], 0.90).item())
        d_lo = max(1e-4, 0.04 * d_med)
        d_hi = max(5.5 * d_med, 2.8 * d_q90)
        cand = cand & (d_cam >= d_lo) & (d_cam <= d_hi)

    # 3. Fast O(N) GPU 3x3x3 voxel-hash spatial isolation filter (prunes solitary mid-air stray dots)
    if int(cand.sum().item()) >= 512:
        c_idx = cand.nonzero(as_tuple=False).squeeze(-1)
        p_c = pts[c_idx]
        vox = max(1e-4, 0.06 * max(iqr, q50 * 0.5))
        g = torch.floor(p_c / vox).long()
        # Shift into positive 20-bit signed range (supports +/- 500k cells per axis)
        gx = (g[:, 0] + 524_288).clamp(1, 1_048_574)
        gy = (g[:, 1] + 524_288).clamp(1, 1_048_574)
        gz = (g[:, 2] + 524_288).clamp(1, 1_048_574)
        keys = gx + (gy << 20) + (gz << 40)
        uniq_k, inv, cnts = torch.unique(keys, return_inverse=True, return_counts=True)
        # Count neighbors in own voxel + 26 adjacent voxels via binary search on sorted unique keys
        nbr_cnt = cnts[inv].clone()
        sort_k, sort_ord = torch.sort(uniq_k)
        sort_c = cnts[sort_ord]
        n_uk = int(sort_k.numel())
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    if dx == 0 and dy == 0 and dz == 0:
                        continue
                    q_k = (gx + dx) + ((gy + dy) << 20) + ((gz + dz) << 40)
                    pos = torch.searchsorted(sort_k, q_k).clamp(0, n_uk - 1)
                    hit = sort_k[pos] == q_k
                    nbr_cnt += torch.where(hit, sort_c[pos], torch.zeros_like(nbr_cnt))
        # Prune points with < 3 total points in 3x3x3 neighborhood (isolated floating dots!)
        iso_ok = nbr_cnt >= 3
        if float(iso_ok.float().mean().item()) >= float(min_keep_frac):
            cand_new = torch.zeros_like(cand)
            cand_new[c_idx[iso_ok]] = True
            cand = cand_new

    if float(cand.float().mean().item()) < float(min_keep_frac):
        return keep
    return cand


@torch.no_grad()
def export_track_anchors(
    track_bank: TrackBank,
    admitted_views: list[int],
    *,
    max_per_view: int = 256,
) -> dict[int, tuple[Tensor, Tensor]]:
    """Export compact CPU float32 (pts3d [K, 3], obs_px [K, 2]) anchors per view for pose regularization."""
    out: dict[int, tuple[Tensor, Tensor]] = {}
    cap = max(8, int(max_per_view))
    for vid in admitted_views:
        tids = sorted(track_bank.view_to_tracks.get(vid, ()))
        if not tids:
            continue
        # Prefer tracks with highest multi-view support
        scored = [
            (len(track_bank.tracks[t].obs), t)
            for t in tids
            if track_bank.tracks[t] is not None and vid in track_bank.tracks[t].obs
        ]
        if not scored:
            continue
        scored.sort(reverse=True)
        picked = [t for _, t in scored[:cap]]
        pts3d = torch.stack([track_bank.tracks[t].xyz.detach().cpu().float() for t in picked], dim=0)
        obs_px = torch.stack([track_bank.tracks[t].obs[vid].detach().cpu().float() for t in picked], dim=0)
        out[int(vid)] = (pts3d, obs_px)
    return out


def partition_view_graph_into_worlds(
    num_views: int,
    edges: dict[tuple[int, int], _PairEdge],
    *,
    world_size: int = 48,
    overlap: int = 6,
) -> list[list[int]]:
    """Partition visual topology graph into overlapping Local Worlds with guaranteed bridge overlap."""
    if num_views <= world_size:
        return [list(range(num_views))]

    adj: dict[int, list[tuple[int, int]]] = {i: [] for i in range(num_views)}
    deg: dict[int, int] = {i: 0 for i in range(num_views)}
    for (i, j), e in edges.items():
        n_inl = int(getattr(e, "num_inliers", 0) or 0)
        if n_inl <= 0 and getattr(e, "beams", None):
            n_inl = int(e.beams[0].inliers)
        w = max(1, n_inl)
        adj[i].append((j, w))
        adj[j].append((i, w))
        deg[i] += w
        deg[j] += w
    for i in adj:
        adj[i].sort(key=lambda x: x[1], reverse=True)

    worlds: list[list[int]] = []
    covered: set[int] = set()
    uncovered: set[int] = set(range(num_views))
    covered_conn = [0] * num_views
    ov_target = max(2, min(overlap, world_size // 2))

    def _mark_covered(nodes: list[int]) -> None:
        for u in nodes:
            if u not in covered:
                covered.add(u)
                uncovered.discard(u)
                for nbr, w in adj[u]:
                    covered_conn[nbr] += w

    while uncovered:
        if not covered:
            seed = max(range(num_views), key=lambda x: deg[x])
            core_budget = world_size
        else:
            seed = max(uncovered, key=lambda u: (covered_conn[u], deg[u]))
            core_budget = max(2, world_size - ov_target)

        core: list[int] = [seed]
        core_set = {seed}
        frontier_scores: dict[int, int] = {}
        for nbr, w in adj[seed]:
            if nbr not in covered and nbr not in core_set:
                frontier_scores[nbr] = frontier_scores.get(nbr, 0) + w

        while len(core) < core_budget and frontier_scores:
            nxt = max(frontier_scores, key=lambda x: frontier_scores[x])
            frontier_scores.pop(nxt)
            if nxt in covered or nxt in core_set:
                continue
            core.append(nxt)
            core_set.add(nxt)
            for nbr, w in adj[nxt]:
                if nbr not in covered and nbr not in core_set:
                    frontier_scores[nbr] = frontier_scores.get(nbr, 0) + w

        _mark_covered(core)

        bridge: list[int] = []
        if len(worlds) >= 1:
            bridge_scores: dict[int, int] = {}
            for u in core:
                for nbr, w in adj[u]:
                    if nbr not in core_set and nbr in covered:
                        bridge_scores[nbr] = bridge_scores.get(nbr, 0) + w
            k_bridge = min(max(ov_target, world_size - len(core)), len(bridge_scores))
            if k_bridge > 0:
                bridge = sorted(bridge_scores, key=lambda x: bridge_scores[x], reverse=True)[:k_bridge]

        subset = sorted(set(core) | set(bridge))
        if len(subset) < min(world_size, num_views) and len(worlds) >= 1:
            subset_set = set(subset)
            cand_scores: dict[int, int] = {}
            for u in subset:
                for nbr, w in adj[u]:
                    if nbr not in subset_set and nbr in covered:
                        cand_scores[nbr] = cand_scores.get(nbr, 0) + w
            target_sub = min(world_size, len(core) + max(ov_target, min(32, world_size // 4)))
            need = max(0, target_sub - len(subset))
            picked_extra = sorted(cand_scores, key=lambda x: cand_scores[x], reverse=True)[:need]
            if not picked_extra and len(subset) < min(world_size, 4):
                need_min = min(world_size, 4) - len(subset)
                for i in covered:
                    if i not in subset_set:
                        picked_extra.append(i)
                        if len(picked_extra) >= need_min:
                            break
            subset = sorted(subset_set | set(picked_extra))

        worlds.append(subset)

    return worlds


@torch.no_grad()
def retriangulate_tracks(
    track_bank: TrackBank,
    poses_w2c: dict[int, Tensor],
    K_fn: Callable[[int], Tensor],
    *,
    min_parallax_deg: float = 1.0,
    max_reproj_px: float = 3.0,
    max_rad: float = 15.0,
    device: torch.device | None = None,
    min_surviving_tracks: int = 6,
    k1: float = 0.0,
    k2: float = 0.0,
) -> int:
    """Vectorized float64 multi-view DLT retriangulation + observation/parallax pruning."""
    if len(track_bank) == 0:
        return 0
    first_tr = next((tr for tr in track_bank.tracks if tr is not None), None)
    if first_tr is None:
        return 0
    dev = device or first_tr.xyz.device

    valid_vids = sorted(poses_w2c.keys())
    if len(valid_vids) < 2:
        return 0
    P_all = torch.stack([poses_w2c[v][:3, :4].to(dev, dtype=torch.float64) for v in valid_vids], dim=0)
    C_all = -torch.bmm(P_all[:, :3, :3].transpose(1, 2), P_all[:, :3, 3:4]).squeeze(-1)
    K_all = torch.stack([K_fn(v).to(dev, dtype=torch.float64) for v in valid_vids], dim=0)
    fx_v, fy_v, cx_v, cy_v = K_all[:, 0, 0], K_all[:, 1, 1], K_all[:, 0, 2], K_all[:, 1, 2]

    cand_tids, _, obs_vids_flat, obs_v, obs_t, obs_px_f32 = track_bank.get_ba_tensors(set(valid_vids), dev)
    if not cand_tids or obs_v is None or obs_t is None or obs_px_f32 is None:
        return 0
    t_cnt = len(cand_tids)
    obs_px = obs_px_f32.to(dev, dtype=torch.float64)
    m_tot = int(obs_px.size(0))
    chunk_m = 262_144
    has_dist = abs(k1) > 1e-12 or abs(k2) > 1e-12

    ATA = torch.zeros((t_cnt, 4, 4), device=dev, dtype=torch.float64)
    for m0 in range(0, m_tot, chunk_m):
        m1 = min(m_tot, m0 + chunk_m)
        ov_c, ot_c, px_c = obs_v[m0:m1], obs_t[m0:m1], obs_px[m0:m1]
        xy_n = torch.stack(((px_c[:, 0] - cx_v[ov_c]) / fx_v[ov_c], (px_c[:, 1] - cy_v[ov_c]) / fy_v[ov_c]), dim=-1)
        if has_dist:
            xy_n = undistort_norm_points(xy_n, k1, k2)
        xn, yn = xy_n[:, 0], xy_n[:, 1]
        P_c = P_all[ov_c]
        r0 = xn.unsqueeze(-1) * P_c[:, 2, :] - P_c[:, 0, :]
        r1 = yn.unsqueeze(-1) * P_c[:, 2, :] - P_c[:, 1, :]
        r0 = r0 / r0.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        r1 = r1 / r1.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        ATA.index_add_(0, ot_c, torch.bmm(r0.unsqueeze(-1), r0.unsqueeze(1)) + torch.bmm(r1.unsqueeze(-1), r1.unsqueeze(1)))
        del ov_c, ot_c, px_c, xy_n, xn, yn, P_c, r0, r1

    if dev.type == "cuda" and t_cnt > 2048:
        Xh = torch.cat([torch.linalg.eigh(ATA[s0 : s0 + 2048])[1][:, :, 0] for s0 in range(0, t_cnt, 2048)], dim=0)
    else:
        Xh = torch.linalg.eigh(ATA)[1][:, :, 0]
    del ATA
    Xh = Xh * torch.where(Xh[:, 3:4] < 0, -1.0, 1.0)
    X_new = Xh[:, :3] / Xh[:, 3:4].clamp_min(1e-9)

    obs_ok = torch.empty(m_tot, device=dev, dtype=torch.bool)
    sum_rays = torch.zeros((t_cnt, 3), device=dev, dtype=torch.float64)
    ok_cnt = torch.zeros(t_cnt, device=dev, dtype=torch.long)
    for m0 in range(0, m_tot, chunk_m):
        m1 = min(m_tot, m0 + chunk_m)
        ov_c, ot_c, px_c = obs_v[m0:m1], obs_t[m0:m1], obs_px[m0:m1]
        X_c, P_c = X_new[ot_c], P_all[ov_c]
        p_cam = torch.bmm(P_c[:, :3, :3], X_c.unsqueeze(-1)).squeeze(-1) + P_c[:, :3, 3]
        z_obs = p_cam[:, 2]
        ab = p_cam[:, :2] / z_obs.clamp_min(1e-6).unsqueeze(-1)
        if has_dist:
            ab = apply_radial_distortion(ab, k1, k2)
        uv_px = torch.stack((fx_v[ov_c] * ab[:, 0] + cx_v[ov_c], fy_v[ov_c] * ab[:, 1] + cy_v[ov_c]), dim=-1)
        reproj_err = (uv_px - px_c).norm(dim=-1)
        obs_ok_c = torch.isfinite(p_cam).all(dim=-1) & (z_obs > 0.05) & (reproj_err <= max_reproj_px)
        obs_ok[m0:m1] = obs_ok_c

        rays_c = F.normalize(X_c - C_all[ov_c], dim=-1)
        sum_rays.index_add_(0, ot_c, torch.where(obs_ok_c.unsqueeze(-1), rays_c, torch.zeros_like(rays_c)))
        ok_cnt.index_add_(0, ot_c, obs_ok_c.long())
        del ov_c, ot_c, px_c, X_c, P_c, p_cam, z_obs, ab, uv_px, reproj_err, obs_ok_c, rays_c

    mean_ray = F.normalize(sum_rays, dim=-1)
    min_cos = torch.ones(t_cnt, device=dev, dtype=torch.float64)
    for m0 in range(0, m_tot, chunk_m):
        m1 = min(m_tot, m0 + chunk_m)
        ov_c, ot_c = obs_v[m0:m1], obs_t[m0:m1]
        rays_c = F.normalize(X_new[ot_c] - C_all[ov_c], dim=-1)
        cos_ok = torch.where(obs_ok[m0:m1], (rays_c * mean_ray[ot_c]).sum(dim=-1).clamp(-1.0, 1.0), torch.ones_like(ov_c, dtype=torch.float64))
        if hasattr(min_cos, "scatter_reduce_"):
            min_cos.scatter_reduce_(0, ot_c, cos_ok, reduce="amin", include_self=True)
        else:
            for k_i in range(ot_c.numel()):
                tl, cv = int(ot_c[k_i].item()), float(cos_ok[k_i].item())
                if cv < float(min_cos[tl].item()):
                    min_cos[tl] = cv
        del ov_c, ot_c, rays_c, cos_ok

    cos_par_thresh = math.cos(math.radians(max(0.05, 0.5 * min_parallax_deg)))
    rad_ok = torch.isfinite(X_new).all(dim=-1) & (X_new.norm(dim=-1) <= max_rad) & (Xh[:, 3] > 1e-8)
    keep_list = ((ok_cnt >= 2) & rad_ok & (min_cos <= cos_par_thresh)).cpu().tolist()
    if sum(1 for k in keep_list if k) < min_surviving_tracks and len(track_bank) >= min_surviving_tracks:
        return 0

    bad_m_idx = (~obs_ok).nonzero(as_tuple=False).squeeze(-1)
    bad_obs_by_t: dict[int, list[int]] = {}
    if bad_m_idx.numel() > 0:
        for mi_b, t_loc_b in zip(bad_m_idx.cpu().tolist(), obs_t[bad_m_idx].cpu().tolist()):
            bad_obs_by_t.setdefault(int(t_loc_b), []).append(obs_vids_flat[int(mi_b)])

    drop_tids: set[int] = set()
    update_tids: list[int] = []
    update_locs: list[int] = []
    X_new_f32 = X_new.float().detach()
    for t_loc, tid in enumerate(cand_tids):
        if not keep_list[t_loc]:
            drop_tids.add(tid)
            continue
        for vid in bad_obs_by_t.get(t_loc, ()):
            track_bank.remove_observation(tid, vid)
        if track_bank.tracks[tid] is not None and len(track_bank.tracks[tid].obs) >= 2:
            update_tids.append(tid)
            update_locs.append(t_loc)

    if update_tids:
        track_bank.update_xyz_batch(update_tids, X_new_f32[torch.tensor(update_locs, device=dev, dtype=torch.long)])
    if drop_tids and (len(track_bank) - len(drop_tids)) >= min_surviving_tracks:
        track_bank.remove_batch(drop_tids)
    return len(drop_tids)


@torch.no_grad()
def merge_cross_world_tracks(
    world_tracks_list: list[TrackBank] | None,
    sim3_transforms: list[tuple[float, Tensor, Tensor]],
    connected_worlds: list[int],
    global_poses: dict[int, Tensor],
    K_fn: Callable[[int], Tensor],
    *,
    px_thresh: float = 2.5,
    max_rad: float = 15.0,
    retri_reproj_px: float | None = None,
    device: torch.device | None = None,
    world_track_loader: Callable[[int], TrackBank] | None = None,
    consume_inputs: bool = False,
    track_storage_device: torch.device | None = None,
    feat_dtype: torch.dtype | None = None,
) -> TrackBank:
    """Merge local world TrackBanks into global coordinates (streaming/out-of-core when loader is given)."""
    dev = device or (next(iter(global_poses.values())).device if global_poses else torch.device("cpu"))
    store_dev = track_storage_device or dev
    consume = bool(consume_inputs or (world_track_loader is not None))
    merged = TrackBank()
    if not connected_worlds or (world_track_loader is None and world_tracks_list is None):
        return merged

    admitted_set = set(global_poses.keys())
    all_raw_tracks: list[_Track | None] = []
    track_world: list[int] = []
    for idx_w, wi in enumerate(connected_worlds):
        tb_w = world_track_loader(wi) if world_track_loader is not None else world_tracks_list[wi]
        sw, Rw, tw = sim3_transforms[wi]
        active_trs = [tr for tr in tb_w.tracks if tr is not None]
        if active_trs:
            xyz_g = (
                apply_sim3_to_points(
                    torch.stack([tr.xyz for tr in active_trs], dim=0).to(dev, dtype=torch.float32), sw, Rw, tw
                )
                .to(store_dev)
                .detach()
            )
            f0_shape = active_trs[0].feat.shape
            same_f_shape = all(tr.feat.shape == f0_shape for tr in active_trs)
            if same_f_shape:
                f_dt = feat_dtype or active_trs[0].feat.dtype
                feats_g = torch.stack([tr.feat for tr in active_trs], dim=0).to(device=store_dev, dtype=f_dt).detach()
            else:
                feats_g = None
            for idx_tr, tr in enumerate(active_trs):
                feat_i = (
                    feats_g[idx_tr]
                    if feats_g is not None
                    else tr.feat.to(device=store_dev, dtype=(feat_dtype or tr.feat.dtype)).detach()
                )
                if consume:
                    if len(tr.obs) != sum(1 for v in tr.obs if v in admitted_set):
                        for v_drop in [v for v in tr.obs if v not in admitted_set]:
                            tr.obs.pop(v_drop, None)
                    for v_kp_drop in [v for v in tr.obs_kp if v not in tr.obs]:
                        tr.obs_kp.pop(v_kp_drop, None)
                    if len(tr.obs) >= 2:
                        for v_obs, px in tr.obs.items():
                            if px.device != store_dev:
                                tr.obs[v_obs] = px.to(store_dev).detach()
                        tr.xyz = xyz_g[idx_tr]
                        tr.feat = feat_i
                        all_raw_tracks.append(tr)
                        track_world.append(wi)
                else:
                    obs_filt = {v: px.to(store_dev).detach() for v, px in tr.obs.items() if v in admitted_set}
                    kp_filt = {v: kp for v, kp in tr.obs_kp.items() if v in obs_filt}
                    if len(obs_filt) >= 2:
                        all_raw_tracks.append(_Track(xyz=xyz_g[idx_tr], feat=feat_i, obs=obs_filt, obs_kp=kp_filt))
                        track_world.append(wi)
            del xyz_g, feats_g
        if world_track_loader is not None:
            tb_w.clear()
            del tb_w, active_trs
            if (idx_w + 1) % 4 == 0:
                gc.collect()
                _trim_linux_heap()

    n_tot = len(all_raw_tracks)
    if n_tot == 0:
        return merged

    parent = list(range(n_tot))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    kp_owner: dict[tuple[int, int], int] = {}
    view_entries: dict[int, list[int]] = {}
    for tid_r, tr in enumerate(all_raw_tracks):
        if tr is None:
            continue
        for vid in tr.obs:
            view_entries.setdefault(vid, []).append(tid_r)
            kp = tr.obs_kp.get(vid, -1)
            if kp >= 0:
                prev = kp_owner.get((vid, kp))
                if prev is None:
                    kp_owner[(vid, kp)] = tid_r
                else:
                    _union(prev, tid_r)

    sub_px = min(1.5, float(px_thresh))
    for vid, t_list in view_entries.items():
        if len(t_list) < 2:
            continue
        w_ids = torch.tensor([track_world[t] for t in t_list], device=dev, dtype=torch.long)
        if int(w_ids.min().item()) == int(w_ids.max().item()):
            continue
        has_kp = torch.tensor(
            [all_raw_tracks[t].obs_kp.get(vid, -1) >= 0 for t in t_list],
            device=dev,
            dtype=torch.bool,
        )
        if bool(has_kp.all().item()):
            continue
        pxs = torch.stack([all_raw_tracks[t].obs[vid] for t in t_list], dim=0).to(dev, dtype=torch.float32)
        xyzs = torch.stack([all_raw_tracks[t].xyz for t in t_list], dim=0).to(dev, dtype=torch.float32)
        feats = F.normalize(torch.stack([all_raw_tracks[t].feat for t in t_list], dim=0).to(dev, dtype=torch.float32), dim=-1)
        xyz_thr = 0.5 * float((xyzs - xyzs.mean(dim=0)).norm(dim=-1).median().clamp_min(0.5).item())
        for c0 in range(0, len(t_list), 512):
            c1 = min(len(t_list), c0 + 512)
            hits = (
                (w_ids[c0:c1, None] != w_ids[None, :])
                & ((~has_kp[c0:c1, None]) | (~has_kp[None, :]))
                & (torch.cdist(pxs[c0:c1], pxs) < sub_px)
                & (torch.cdist(xyzs[c0:c1], xyzs) < xyz_thr)
                & ((feats[c0:c1] @ feats.t()) > 0.78)
            )
            ri, ci = hits.nonzero(as_tuple=True)
            for li, lj in zip(ri.tolist(), ci.tolist()):
                gi = c0 + li
                if lj > gi:
                    _union(t_list[gi], t_list[lj])

    kp_owner.clear()
    view_entries.clear()
    track_world.clear()

    groups: dict[int, list[int]] = {}
    for tid_r in range(n_tot):
        groups.setdefault(_find(tid_r), []).append(tid_r)

    for grp in groups.values():
        if len(grp) == 1:
            ti0 = grp[0]
            tr0 = all_raw_tracks[ti0]
            if tr0 is None:
                continue
            if consume:
                all_raw_tracks[ti0] = None
                merged.add_track(tr0)
            else:
                merged.add_track(_Track(xyz=tr0.xyz.detach(), feat=tr0.feat.detach(), obs=dict(tr0.obs), obs_kp=dict(tr0.obs_kp)))
        else:
            tr_first = all_raw_tracks[grp[0]]
            if tr_first is None:
                continue
            out_f_dtype = feat_dtype or tr_first.feat.dtype
            xyz_acc = torch.zeros(3, device=store_dev, dtype=torch.float32)
            feat_acc = torch.zeros(tr_first.feat.shape, device=store_dev, dtype=torch.float32)
            w_tot = 0.0
            obs_m: dict[int, Tensor] = tr_first.obs if consume else {}
            kp_m: dict[int, int] = tr_first.obs_kp if consume else {}
            for pos_g, ti in enumerate(grp):
                tr = all_raw_tracks[ti]
                if tr is None:
                    continue
                w_i = float(len(tr.obs))
                xyz_acc = xyz_acc + w_i * tr.xyz.to(store_dev, dtype=torch.float32)
                feat_acc = feat_acc + w_i * tr.feat.to(store_dev, dtype=torch.float32)
                w_tot += w_i
                if not (consume and pos_g == 0):
                    for vid, px in tr.obs.items():
                        if vid not in obs_m:
                            obs_m[vid] = px
                            if vid in tr.obs_kp:
                                kp_m[vid] = tr.obs_kp[vid]
                if consume:
                    all_raw_tracks[ti] = None
            if len(obs_m) >= 2:
                merged.add_track(
                    _Track(
                        xyz=(xyz_acc / max(1.0, w_tot)).detach(),
                        feat=F.normalize(feat_acc, dim=0).to(out_f_dtype).detach(),
                        obs=obs_m,
                        obs_kp=kp_m,
                    )
                )

    all_raw_tracks.clear()
    groups.clear()
    parent.clear()
    gc.collect()
    _trim_linux_heap()

    retriangulate_tracks(
        merged,
        global_poses,
        K_fn,
        min_parallax_deg=0.5,
        max_reproj_px=(float(retri_reproj_px) if retri_reproj_px is not None else max(6.0, px_thresh * 2.0)),
        max_rad=max_rad,
        device=dev,
    )
    return merged


@torch.no_grad()
def fuse_cross_world_edges(
    track_bank: TrackBank,
    edges: dict[tuple[int, int], _PairEdge],
    view_to_worlds: dict[int, list[int]],
    global_poses: dict[int, Tensor],
    K_fn: Callable[[int], Tensor],
    *,
    max_reproj_px: float = 6.0,
    device: torch.device | None = None,
) -> tuple[int, int]:
    """Fuse disjoint & overlap-boundary cross-world matches into existing TrackBank landmarks."""
    dev = device or (next(iter(global_poses.values())).device if global_poses else torch.device("cpu"))
    if not global_poses or not edges:
        return 0, 0

    t_cache: dict[int, Tensor] = {vid: global_poses[vid].to(dev, dtype=torch.float32) for vid in global_poses}
    k_cache: dict[int, Tensor] = {}

    def _get_K(vid: int) -> Tensor:
        k_m = k_cache.get(vid)
        if k_m is None:
            k_m = K_fn(vid).to(dev, dtype=torch.float32)
            k_cache[vid] = k_m
        return k_m

    max_px = float(max_reproj_px)
    conflict_px = max(1.5, min(6.0, 0.5 * max_px))

    def _batch_reproj_ok(xyzs: list[Tensor], vid: int, pxs: Tensor) -> list[bool]:
        if not xyzs:
            return []
        T, K = t_cache[vid], _get_K(vid)
        p_cam = torch.stack(xyzs, dim=0).to(dev, dtype=torch.float32) @ T[:3, :3].t() + T[:3, 3]
        z = p_cam[:, 2]
        z_safe = torch.where(torch.isfinite(z) & (z > 0.05), z, torch.ones_like(z))
        uv = (p_cam[:, :2] / z_safe.unsqueeze(-1)) @ K[:2, :2].t() + K[:2, 2]
        err = (uv - pxs.to(dev, dtype=torch.float32)).norm(dim=-1)
        return (torch.isfinite(z) & (z > 0.05) & torch.isfinite(err) & (err <= max_px)).cpu().tolist()

    def _reproj_ok_single(xyz: Tensor, vid: int, px: Tensor) -> bool:
        T, K = t_cache[vid], _get_K(vid)
        p_cam = T[:3, :3] @ xyz.to(dev, dtype=torch.float32) + T[:3, 3]
        z = float(p_cam[2].item())
        if z <= 0.05 or not math.isfinite(z):
            return False
        uv = (K[:2, :2] @ (p_cam[:2] / z)) + K[:2, 2]
        err = float((uv - px.to(dev, dtype=torch.float32)).norm().item())
        return math.isfinite(err) and err <= max_px

    def _no_shared_view_conflict(tr_a: _Track, tr_b: _Track) -> bool:
        for sv in set(tr_a.obs.keys()) & set(tr_b.obs.keys()):
            d_sv = float((tr_a.obs[sv].to(dev, dtype=torch.float32) - tr_b.obs[sv].to(dev, dtype=torch.float32)).norm().item())
            kpa, kpb = tr_a.obs_kp.get(sv, -1), tr_b.obs_kp.get(sv, -1)
            if (kpa >= 0 and kpb >= 0 and kpa != kpb and d_sv > 1.5) or d_sv > conflict_px:
                return False
        return True

    world_sets = {vid: set(w_ids) for vid, w_ids in view_to_worlds.items()}
    n_merged = 0
    n_obs_added = 0

    for (i, j) in sorted(edges):
        if i not in global_poses or j not in global_poses:
            continue
        wi_set, wj_set = world_sets.get(i), world_sets.get(j)
        if wi_set is not None and wj_set is not None and wi_set == wj_set and len(wi_set) == 1:
            continue
        edge = edges[(i, j)]
        if edge.idx_i is None or edge.idx_j is None or edge.idx_i.numel() == 0:
            continue

        ki_list, kj_list = edge.idx_i.tolist(), edge.idx_j.tolist()
        px_i_all, px_j_all = edge.pts_i_px.to(dev, dtype=torch.float32), edge.pts_j_px.to(dev, dtype=torch.float32)
        n_m = min(len(ki_list), len(kj_list), int(px_i_all.size(0)), int(px_j_all.size(0)))

        cand_rows: list[tuple[int, int, int, int]] = []
        xyz_need_j, m_need_j, xyz_need_i, m_need_i = [], [], [], []
        for m_idx in range(n_m):
            ki, kj = int(ki_list[m_idx]), int(kj_list[m_idx])
            if ki < 0 or kj < 0:
                continue
            tid_i, tid_j = track_bank.kp_to_track.get((i, ki)), track_bank.kp_to_track.get((j, kj))
            tr_i = track_bank.tracks[tid_i] if (tid_i is not None and 0 <= tid_i < len(track_bank.tracks)) else None
            tr_j = track_bank.tracks[tid_j] if (tid_j is not None and 0 <= tid_j < len(track_bank.tracks)) else None
            if tr_i is None:
                tid_i = None
            if tr_j is None:
                tid_j = None
            if tid_i is not None and tid_j is not None:
                if tid_i != tid_j:
                    cand_rows.append((m_idx, ki, kj, 0))
                    xyz_need_j.append(tr_i.xyz)
                    m_need_j.append(m_idx)
                    xyz_need_i.append(tr_j.xyz)
                    m_need_i.append(m_idx)
            elif tid_i is not None and tr_i is not None and j not in tr_i.obs:
                cand_rows.append((m_idx, ki, kj, 1))
                xyz_need_j.append(tr_i.xyz)
                m_need_j.append(m_idx)
            elif tid_j is not None and tr_j is not None and i not in tr_j.obs:
                cand_rows.append((m_idx, ki, kj, 2))
                xyz_need_i.append(tr_j.xyz)
                m_need_i.append(m_idx)

        if not cand_rows:
            continue

        ok_j_map = (
            dict(zip(m_need_j, _batch_reproj_ok(xyz_need_j, j, px_j_all[torch.tensor(m_need_j, device=dev, dtype=torch.long)])))
            if xyz_need_j
            else {}
        )
        ok_i_map = (
            dict(zip(m_need_i, _batch_reproj_ok(xyz_need_i, i, px_i_all[torch.tensor(m_need_i, device=dev, dtype=torch.long)])))
            if xyz_need_i
            else {}
        )

        for m_idx, ki, kj, kind in cand_rows:
            if (kind == 0 and not (ok_j_map.get(m_idx, False) and ok_i_map.get(m_idx, False))) or (
                kind == 1 and not ok_j_map.get(m_idx, False)
            ) or (kind == 2 and not ok_i_map.get(m_idx, False)):
                continue
            tid_i, tid_j = track_bank.kp_to_track.get((i, ki)), track_bank.kp_to_track.get((j, kj))
            tr_i = track_bank.tracks[tid_i] if (tid_i is not None and 0 <= tid_i < len(track_bank.tracks)) else None
            tr_j = track_bank.tracks[tid_j] if (tid_j is not None and 0 <= tid_j < len(track_bank.tracks)) else None
            if tr_i is None:
                tid_i = None
            if tr_j is None:
                tid_j = None
            px_i, px_j = px_i_all[m_idx], px_j_all[m_idx]
            if tid_i is not None and tid_j is not None:
                if tid_i != tid_j and _no_shared_view_conflict(tr_i, tr_j):
                    if _reproj_ok_single(tr_i.xyz, j, px_j) and _reproj_ok_single(tr_j.xyz, i, px_i):
                        track_bank.merge_tracks(tid_i, tid_j)
                        n_merged += 1
            elif tid_i is not None and tr_i is not None:
                if j not in tr_i.obs and _reproj_ok_single(tr_i.xyz, j, px_j):
                    track_bank.add_observation(tid_i, j, px_j, kp_idx=kj)
                    n_obs_added += 1
            elif tid_j is not None and tr_j is not None:
                if i not in tr_j.obs and _reproj_ok_single(tr_j.xyz, i, px_i):
                    track_bank.add_observation(tid_j, i, px_i, kp_idx=ki)
                    n_obs_added += 1

    return n_merged, n_obs_added
