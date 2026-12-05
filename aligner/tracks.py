"""Indexed multi-view 3D TrackBank, graph partitioning, multi-view DLT retriangulation & cross-world merging."""
from dataclasses import dataclass, field
import math
from typing import Callable

import torch
from torch import Tensor
from torch.nn import functional as F

from ..geometry import RelativePoseBeam
from ..renderer import C0
from ..spatial import apply_sim3_to_points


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
            tr.obs[vid] = px.detach()
            self.view_to_tracks.setdefault(vid, set()).add(tid)
            if pt_w is not None and n_old > 0:
                tr.xyz = ((float(n_old) * tr.xyz + pt_w.to(tr.xyz.device)) / float(n_old + 1)).detach()
            if feat_u is not None and 0 < n_old < 2 and feat_u.numel() == tr.feat.numel():
                tr.feat = F.normalize(float(n_old) * tr.feat + feat_u.to(tr.feat.device), dim=0).detach()
            self._all_active_cache = None
            for v_obs in tr.obs:
                self._view_obs_cache.pop(v_obs, None)

    def remove_observation(self, tid: int, vid: int) -> None:
        tr = self.tracks[tid]
        if tr is None:
            return
        kp = tr.obs_kp.pop(vid, None)
        if kp is not None:
            cur = self.kp_to_track.get((vid, kp))
            if cur == tid:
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
        tr_k = self.tracks[tid_keep]
        tr_d = self.tracks[tid_drop]
        if tr_k is None:
            return tid_drop
        if tr_d is None:
            return tid_keep
        nk = max(1, len(tr_k.obs))
        nd = max(1, len(tr_d.obs))
        tr_k.xyz = ((float(nk) * tr_k.xyz + float(nd) * tr_d.xyz.to(tr_k.xyz.device)) / float(nk + nd)).detach()
        tr_k.feat = F.normalize(
            float(nk) * tr_k.feat + float(nd) * tr_d.feat.to(tr_k.feat.device), dim=0
        ).detach()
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
                self.kp_to_track[(vid, kp)] = tid_keep if tr_k.obs_kp.get(vid) == kp else -1
                if self.kp_to_track.get((vid, kp)) == -1:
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
        self._all_active_cache = None
        if len(tids) > 64:
            self._view_obs_cache.clear()
            for i, tid in enumerate(tids):
                tr = self.tracks[tid]
                if tr is not None:
                    tr.xyz = new_xyz[i].detach()
        else:
            for i, tid in enumerate(tids):
                tr = self.tracks[tid]
                if tr is not None:
                    tr.xyz = new_xyz[i].detach()
                    for v_obs in tr.obs:
                        self._view_obs_cache.pop(v_obs, None)

    def get_view_obs(
        self, vid: int, device: torch.device | None = None
    ) -> tuple[list[int], Tensor | None, Tensor | None]:
        cached = self._view_obs_cache.get(vid)
        if cached is not None:
            valid_tids, px_t, xyz_t = cached
            if device is not None and (px_t.device != device or xyz_t.device != device):
                px_d = px_t.to(device)
                xyz_d = xyz_t.to(device)
                self._view_obs_cache[vid] = (valid_tids, px_d, xyz_d)
                return valid_tids, px_d, xyz_d
            return valid_tids, px_t, xyz_t

        tids = sorted(self.view_to_tracks.get(vid, ()))
        if not tids:
            return [], None, None
        pxs = []
        xyzs = []
        valid_tids = []
        for tid in tids:
            tr = self.tracks[tid]
            if tr is None or vid not in tr.obs:
                continue
            valid_tids.append(tid)
            pxs.append(tr.obs[vid])
            xyzs.append(tr.xyz)
        if not valid_tids:
            return [], None, None
        px_t = torch.stack(pxs, dim=0)
        xyz_t = torch.stack(xyzs, dim=0)
        if device is not None:
            px_t = px_t.to(device)
            xyz_t = xyz_t.to(device)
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
        v_loc_t = torch.tensor(obs_v_locs, device=device, dtype=torch.long)
        obs_pt_idx_t = torch.cat(obs_pt_idx_parts, dim=0)
        obs_px_t = torch.cat(obs_px_parts, dim=0)
        return active_tids, pts_t, obs_v_ids, v_loc_t, obs_pt_idx_t, obs_px_t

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
                xt_d = xt_c.to(device)
                ft_d = ft_c.to(device)
                self._all_active_cache = (tids_c, xt_d, ft_d)
                return tids_c, xt_d, ft_d
            return tids_c, xt_c, ft_c

        tids: list[int] = []
        xyzs: list[Tensor] = []
        feats: list[Tensor] = []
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
            norm_feats: list[Tensor] = []
            for f in feats:
                if int(f.numel()) == target_dim:
                    norm_feats.append(f)
                elif int(f.numel()) > target_dim:
                    norm_feats.append(f[:target_dim])
                else:
                    norm_feats.append(F.pad(f, (0, target_dim - int(f.numel()))))
            feats = norm_feats
        xt = torch.stack(xyzs, dim=0)
        ft = torch.stack(feats, dim=0)
        if device is not None:
            xt = xt.to(device)
            ft = ft.to(device)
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
    sensory_stats: dict[str, float]
    per_view_status: list[dict] = field(default_factory=list)
    ba_median_reproj_norm: float = 0.0
    num_local_worlds: int = 1
    ba_median_reproj_px: float = 0.0
    stage1_seconds: float = 0.0
    stage2_seconds: float = 0.0
    calibrated_focal_px: float = 0.0
    focal_sweep_px: float = 0.0


def _rgb_to_sh_dc(rgb: Tensor) -> Tensor:
    return (rgb.float().clamp(0.0, 1.0) - 0.5) / C0


def _sample_rgb_at_px(img_hwc: Tensor, pts_px: Tensor) -> Tensor:
    h, w, _ = img_hwc.shape
    xs = pts_px[:, 0].floor().long().clamp(0, w - 1)
    ys = pts_px[:, 1].floor().long().clamp(0, h - 1)
    return img_hwc[ys, xs]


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
                sorted_b = sorted(bridge_scores, key=lambda x: bridge_scores[x], reverse=True)
                bridge = sorted_b[:k_bridge]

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
                used = subset_set
                need_min = min(world_size, 4) - len(subset)
                for i in covered:
                    if i not in used:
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
) -> int:
    """Vectorized float64 multi-view DLT retriangulation + observation/parallax pruning."""
    tids_all, _, _ = track_bank.all_active(device=device)
    if not tids_all:
        return 0
    dev = device or track_bank.tracks[tids_all[0]].xyz.device

    valid_vids = sorted(poses_w2c.keys())
    if len(valid_vids) < 2:
        return 0
    vid_to_loc = {v: i for i, v in enumerate(valid_vids)}
    P_all = torch.stack([poses_w2c[v][:3, :4].to(dev, dtype=torch.float64) for v in valid_vids], dim=0)
    C_all = -torch.bmm(P_all[:, :3, :3].transpose(1, 2), P_all[:, :3, 3:4]).squeeze(-1)  # [V, 3]
    K_all = torch.stack([K_fn(v).to(dev, dtype=torch.float64) for v in valid_vids], dim=0)
    fx_v = K_all[:, 0, 0]
    fy_v = K_all[:, 1, 1]
    cx_v = K_all[:, 0, 2]
    cy_v = K_all[:, 1, 2]

    cand_tids, _, obs_vids_flat, obs_v, obs_t, obs_px_f32 = track_bank.get_ba_tensors(set(valid_vids), dev)
    if not cand_tids or obs_v is None or obs_t is None or obs_px_f32 is None:
        return 0
    t_cnt = len(cand_tids)
    obs_px = obs_px_f32.to(dev, dtype=torch.float64)  # [M, 2]

    xn = (obs_px[:, 0] - cx_v[obs_v]) / fx_v[obs_v]
    yn = (obs_px[:, 1] - cy_v[obs_v]) / fy_v[obs_v]
    P_obs = P_all[obs_v]  # [M, 3, 4]
    r0 = xn.unsqueeze(-1) * P_obs[:, 2, :] - P_obs[:, 0, :]
    r1 = yn.unsqueeze(-1) * P_obs[:, 2, :] - P_obs[:, 1, :]
    # Normalize rows for conditioning before squaring
    r0 = r0 / r0.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    r1 = r1 / r1.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    M_obs = torch.bmm(r0.unsqueeze(-1), r0.unsqueeze(1)) + torch.bmm(r1.unsqueeze(-1), r1.unsqueeze(1))

    ATA = torch.zeros((t_cnt, 4, 4), device=dev, dtype=torch.float64)
    ATA.index_add_(0, obs_t, M_obs)
    # Chunk CUDA batched eigh to prevent PyTorch/cuSOLVER syevjBatched ~550KB/matrix workspace OOM
    if dev.type == "cuda" and t_cnt > 512:
        xh_parts: list[Tensor] = []
        for s0 in range(0, t_cnt, 512):
            _, ev_c = torch.linalg.eigh(ATA[s0 : s0 + 512])
            xh_parts.append(ev_c[:, :, 0])
        Xh = torch.cat(xh_parts, dim=0)
    else:
        _, eigvecs = torch.linalg.eigh(ATA)
        Xh = eigvecs[:, :, 0]  # [T, 4]
    w_sign = torch.where(Xh[:, 3:4] < 0, -1.0, 1.0)
    Xh = Xh * w_sign
    w_safe = Xh[:, 3:4].clamp_min(1e-9)
    X_new = Xh[:, :3] / w_safe  # [T, 3]

    # Check reprojection + depth + parallax across all observations
    X_obs = X_new[obs_t]
    p_cam = torch.bmm(P_obs[:, :3, :3], X_obs.unsqueeze(-1)).squeeze(-1) + P_obs[:, :3, 3]
    z_obs = p_cam[:, 2]
    uv_px = torch.stack(
        (
            fx_v[obs_v] * (p_cam[:, 0] / z_obs.clamp_min(1e-6)) + cx_v[obs_v],
            fy_v[obs_v] * (p_cam[:, 1] / z_obs.clamp_min(1e-6)) + cy_v[obs_v],
        ),
        dim=-1,
    )
    reproj_err = (uv_px - obs_px).norm(dim=-1)
    obs_finite = torch.isfinite(p_cam).all(dim=-1)
    obs_ok = obs_finite & (z_obs > 0.05) & (reproj_err <= max_reproj_px)

    # Compute ray vectors to verify multi-view parallax
    C_obs = C_all[obs_v]
    rays = F.normalize(X_obs - C_obs, dim=-1)
    rays_good = torch.where(obs_ok.unsqueeze(-1), rays, torch.zeros_like(rays))
    sum_rays = torch.zeros((t_cnt, 3), device=dev, dtype=torch.float64)
    sum_rays.index_add_(0, obs_t, rays_good)
    mean_ray = F.normalize(sum_rays, dim=-1)
    cos_to_mean = (rays * mean_ray[obs_t]).sum(dim=-1).clamp(-1.0, 1.0)
    cos_to_mean_ok = torch.where(obs_ok, cos_to_mean, torch.ones_like(cos_to_mean))

    ok_cnt = torch.zeros(t_cnt, device=dev, dtype=torch.long)
    ok_cnt.index_add_(0, obs_t, obs_ok.long())
    min_cos = torch.ones(t_cnt, device=dev, dtype=torch.float64)
    if hasattr(min_cos, "scatter_reduce_"):
        min_cos.scatter_reduce_(0, obs_t, cos_to_mean_ok, reduce="amin", include_self=True)
    else:
        for k_i in range(obs_t.numel()):
            tl = int(obs_t[k_i].item())
            cv = float(cos_to_mean_ok[k_i].item())
            if cv < float(min_cos[tl].item()):
                min_cos[tl] = cv

    cos_par_thresh = math.cos(math.radians(max(0.05, 0.5 * min_parallax_deg)))
    rad_ok = torch.isfinite(X_new).all(dim=-1) & (X_new.norm(dim=-1) <= max_rad) & (Xh[:, 3] > 1e-8)
    track_keep = (ok_cnt >= 2) & rad_ok & (min_cos <= cos_par_thresh)

    # Apply updates & removals (respecting safety floor)
    keep_list = track_keep.cpu().tolist()
    surviving_count = sum(1 for k in keep_list if k)
    if surviving_count < min_surviving_tracks and len(track_bank) >= min_surviving_tracks:
        return 0

    drop_tids: set[int] = set()
    update_tids: list[int] = []
    update_xyz: list[Tensor] = []

    bad_m_idx = (~obs_ok).nonzero(as_tuple=False).squeeze(-1)
    bad_obs_by_t: dict[int, list[int]] = {}
    if bad_m_idx.numel() > 0:
        bad_m_list = bad_m_idx.cpu().tolist()
        bad_t_list = obs_t[bad_m_idx].cpu().tolist()
        for mi_b, t_loc_b in zip(bad_m_list, bad_t_list):
            bad_obs_by_t.setdefault(int(t_loc_b), []).append(obs_vids_flat[int(mi_b)])

    X_new_f32 = X_new.float().detach()
    for t_loc, tid in enumerate(cand_tids):
        if not keep_list[t_loc]:
            drop_tids.add(tid)
            continue
        for vid in bad_obs_by_t.get(t_loc, ()):
            track_bank.remove_observation(tid, vid)
        if track_bank.tracks[tid] is not None and len(track_bank.tracks[tid].obs) >= 2:
            update_tids.append(tid)
            update_xyz.append(X_new_f32[t_loc])

    if update_tids:
        track_bank.update_xyz_batch(update_tids, torch.stack(update_xyz, dim=0))
    if drop_tids and (len(track_bank) - len(drop_tids)) >= min_surviving_tracks:
        track_bank.remove_batch(drop_tids)
    return len(drop_tids)


@torch.no_grad()
def merge_cross_world_tracks(
    world_tracks_list: list[TrackBank],
    sim3_transforms: list[tuple[float, Tensor, Tensor]],
    connected_worlds: list[int],
    global_poses: dict[int, Tensor],
    K_fn: Callable[[int], Tensor],
    *,
    px_thresh: float = 2.5,
    max_rad: float = 15.0,
    retri_reproj_px: float | None = None,
    device: torch.device | None = None,
) -> TrackBank:
    """Merge local world TrackBanks into global coordinates by unifying shared view/keypoint observations."""
    dev = device or (next(iter(global_poses.values())).device if global_poses else torch.device("cpu"))
    merged = TrackBank()
    if not connected_worlds:
        return merged

    admitted_set = set(global_poses.keys())
    all_raw_tracks: list[_Track] = []
    track_world: list[int] = []
    for wi in connected_worlds:
        tb_w = world_tracks_list[wi]
        sw, Rw, tw = sim3_transforms[wi]
        active_trs = [tr for tr in tb_w.tracks if tr is not None]
        if not active_trs:
            continue
        xyz_g = apply_sim3_to_points(
            torch.stack([tr.xyz for tr in active_trs], dim=0).to(dev), sw, Rw, tw
        )
        for idx_tr, tr in enumerate(active_trs):
            obs_filt = {v: px.to(dev).detach() for v, px in tr.obs.items() if v in admitted_set}
            kp_filt = {v: kp for v, kp in tr.obs_kp.items() if v in obs_filt}
            if len(obs_filt) >= 2:
                all_raw_tracks.append(
                    _Track(
                        xyz=xyz_g[idx_tr].detach(),
                        feat=tr.feat.to(dev).detach(),
                        obs=obs_filt,
                        obs_kp=kp_filt,
                    )
                )
                track_world.append(wi)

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

    # 1. Exact keypoint-index match in shared views
    kp_owner: dict[tuple[int, int], int] = {}
    view_entries: dict[int, list[int]] = {}
    for tid_r, tr in enumerate(all_raw_tracks):
        for vid in tr.obs:
            view_entries.setdefault(vid, []).append(tid_r)
            kp = tr.obs_kp.get(vid, -1)
            if kp >= 0:
                key = (vid, kp)
                prev = kp_owner.get(key)
                if prev is None:
                    kp_owner[key] = tid_r
                else:
                    _union(prev, tid_r)

    # 2. Sub-pixel + descriptor fallback ONLY across distinct worlds without exact kp_idx
    # (never transitively collapse distinct same-world keypoints!)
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
        pxs = torch.stack([all_raw_tracks[t].obs[vid] for t in t_list], dim=0)
        xyzs = torch.stack([all_raw_tracks[t].xyz for t in t_list], dim=0)
        feats = F.normalize(torch.stack([all_raw_tracks[t].feat for t in t_list], dim=0), dim=-1)
        scale_v = float((xyzs - xyzs.mean(dim=0)).norm(dim=-1).median().clamp_min(0.5).item())
        xyz_thr = 0.5 * scale_v
        chunk = 512
        for c0 in range(0, len(t_list), chunk):
            c1 = min(len(t_list), c0 + chunk)
            d_px = torch.cdist(pxs[c0:c1], pxs)
            d_3d = torch.cdist(xyzs[c0:c1], xyzs)
            cos_f = feats[c0:c1] @ feats.t()
            cross_w = w_ids[c0:c1, None] != w_ids[None, :]
            kp_gap = (~has_kp[c0:c1, None]) | (~has_kp[None, :])
            hits = cross_w & kp_gap & (d_px < sub_px) & (d_3d < xyz_thr) & (cos_f > 0.78)
            ri, ci = hits.nonzero(as_tuple=True)
            for li, lj in zip(ri.tolist(), ci.tolist()):
                gi = c0 + li
                if lj > gi:
                    _union(t_list[gi], t_list[lj])

    groups: dict[int, list[int]] = {}
    for tid_r in range(n_tot):
        groups.setdefault(_find(tid_r), []).append(tid_r)

    for grp in groups.values():
        if len(grp) == 1:
            tr0 = all_raw_tracks[grp[0]]
            merged.add_track(
                _Track(
                    xyz=tr0.xyz.detach(),
                    feat=tr0.feat.detach(),
                    obs=dict(tr0.obs),
                    obs_kp=dict(tr0.obs_kp),
                )
            )
        else:
            xyz_acc = torch.zeros(3, device=dev, dtype=torch.float32)
            feat_acc = torch.zeros_like(all_raw_tracks[grp[0]].feat)
            w_tot = 0.0
            obs_m: dict[int, Tensor] = {}
            kp_m: dict[int, int] = {}
            for ti in grp:
                tr = all_raw_tracks[ti]
                w_i = float(len(tr.obs))
                xyz_acc = xyz_acc + w_i * tr.xyz
                feat_acc = feat_acc + w_i * tr.feat
                w_tot += w_i
                for vid, px in tr.obs.items():
                    if vid not in obs_m:
                        obs_m[vid] = px
                        if vid in tr.obs_kp:
                            kp_m[vid] = tr.obs_kp[vid]
            if len(obs_m) >= 2:
                merged.add_track(
                    _Track(
                        xyz=(xyz_acc / max(1.0, w_tot)).detach(),
                        feat=F.normalize(feat_acc, dim=0).detach(),
                        obs=obs_m,
                        obs_kp=kp_m,
                    )
                )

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
        T = t_cache[vid]
        K = _get_K(vid)
        X = torch.stack(xyzs, dim=0).to(dev, dtype=torch.float32)  # [M, 3]
        p_cam = X @ T[:3, :3].t() + T[:3, 3]
        z = p_cam[:, 2]
        z_safe = torch.where(torch.isfinite(z) & (z > 0.05), z, torch.ones_like(z))
        uv = (p_cam[:, :2] / z_safe.unsqueeze(-1)) @ K[:2, :2].t() + K[:2, 2]
        err = (uv - pxs.to(dev, dtype=torch.float32)).norm(dim=-1)
        ok = torch.isfinite(z) & (z > 0.05) & torch.isfinite(err) & (err <= max_px)
        return ok.cpu().tolist()

    def _reproj_ok_single(xyz: Tensor, vid: int, px: Tensor) -> bool:
        T = t_cache[vid]
        K = _get_K(vid)
        p_cam = T[:3, :3] @ xyz.to(dev, dtype=torch.float32) + T[:3, 3]
        z = float(p_cam[2].item())
        if z <= 0.05 or not math.isfinite(z):
            return False
        uv = (K[:2, :2] @ (p_cam[:2] / z)) + K[:2, 2]
        err = float((uv - px.to(dev, dtype=torch.float32)).norm().item())
        return math.isfinite(err) and err <= max_px

    def _no_shared_view_conflict(tr_a: _Track, tr_b: _Track) -> bool:
        shared_vs = set(tr_a.obs.keys()) & set(tr_b.obs.keys())
        for sv in shared_vs:
            d_sv = float((tr_a.obs[sv].to(dev, dtype=torch.float32) - tr_b.obs[sv].to(dev, dtype=torch.float32)).norm().item())
            kpa = tr_a.obs_kp.get(sv, -1)
            kpb = tr_b.obs_kp.get(sv, -1)
            if kpa >= 0 and kpb >= 0 and kpa != kpb and d_sv > 1.5:
                return False
            if d_sv > conflict_px:
                return False
        return True

    world_sets: dict[int, set[int]] = {vid: set(w_ids) for vid, w_ids in view_to_worlds.items()}
    n_merged = 0
    n_obs_added = 0

    for (i, j) in sorted(edges):
        if i not in global_poses or j not in global_poses:
            continue
        wi_set = world_sets.get(i)
        wj_set = world_sets.get(j)
        if wi_set is not None and wj_set is not None and wi_set == wj_set and len(wi_set) == 1:
            continue
        edge = edges[(i, j)]
        if edge.idx_i is None or edge.idx_j is None or edge.idx_i.numel() == 0:
            continue

        ki_list = edge.idx_i.tolist()
        kj_list = edge.idx_j.tolist()
        px_i_all = edge.pts_i_px.to(dev, dtype=torch.float32)
        px_j_all = edge.pts_j_px.to(dev, dtype=torch.float32)
        n_m = min(len(ki_list), len(kj_list), int(px_i_all.size(0)), int(px_j_all.size(0)))

        # Pre-filter candidates and batch-check projections in 2 vectorized ops per edge
        cand_rows: list[tuple[int, int, int, int]] = []  # (m_idx, ki, kj, kind: 0=both, 1=add_j, 2=add_i)
        xyz_need_j: list[Tensor] = []
        m_need_j: list[int] = []
        xyz_need_i: list[Tensor] = []
        m_need_i: list[int] = []

        for m_idx in range(n_m):
            ki = int(ki_list[m_idx])
            kj = int(kj_list[m_idx])
            if ki < 0 or kj < 0:
                continue
            tid_i = track_bank.kp_to_track.get((i, ki))
            tid_j = track_bank.kp_to_track.get((j, kj))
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
            elif tid_i is not None and tr_i is not None:
                if j not in tr_i.obs:
                    cand_rows.append((m_idx, ki, kj, 1))
                    xyz_need_j.append(tr_i.xyz)
                    m_need_j.append(m_idx)
            elif tid_j is not None and tr_j is not None:
                if i not in tr_j.obs:
                    cand_rows.append((m_idx, ki, kj, 2))
                    xyz_need_i.append(tr_j.xyz)
                    m_need_i.append(m_idx)

        if not cand_rows:
            continue

        ok_j_map: dict[int, bool] = {}
        if xyz_need_j:
            m_j_t = torch.tensor(m_need_j, device=dev, dtype=torch.long)
            ok_j_list = _batch_reproj_ok(xyz_need_j, j, px_j_all[m_j_t])
            ok_j_map = dict(zip(m_need_j, ok_j_list))
        ok_i_map: dict[int, bool] = {}
        if xyz_need_i:
            m_i_t = torch.tensor(m_need_i, device=dev, dtype=torch.long)
            ok_i_list = _batch_reproj_ok(xyz_need_i, i, px_i_all[m_i_t])
            ok_i_map = dict(zip(m_need_i, ok_i_list))

        for m_idx, ki, kj, kind in cand_rows:
            if kind == 0:
                if not (ok_j_map.get(m_idx, False) and ok_i_map.get(m_idx, False)):
                    continue
            elif kind == 1:
                if not ok_j_map.get(m_idx, False):
                    continue
            else:
                if not ok_i_map.get(m_idx, False):
                    continue

            # Re-resolve live track IDs since earlier candidates in the same edge may mutate TrackBank
            tid_i = track_bank.kp_to_track.get((i, ki))
            tid_j = track_bank.kp_to_track.get((j, kj))
            tr_i = track_bank.tracks[tid_i] if (tid_i is not None and 0 <= tid_i < len(track_bank.tracks)) else None
            tr_j = track_bank.tracks[tid_j] if (tid_j is not None and 0 <= tid_j < len(track_bank.tracks)) else None
            if tr_i is None:
                tid_i = None
            if tr_j is None:
                tid_j = None

            px_i = px_i_all[m_idx]
            px_j = px_j_all[m_idx]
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
