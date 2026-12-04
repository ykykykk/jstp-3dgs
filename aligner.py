"""Scalable JSTP pose-free alignment: TrackBank, Windowed/Global BA, Frontier Wave Admission & HierarchicalWorldAligner."""
from dataclasses import dataclass, field
import math
import os
from pathlib import Path
from time import perf_counter

import torch
from torch import Tensor
from torch.nn import functional as F

from .config import JSTP3DGSConfig
from .geometry import (
    RelativePoseBeam,
    estimate_essential_beams,
    estimate_pnp_beams,
    mat_to_rodrigues,
    optimize_sim3_pose_graph,
    pixel_to_norm,
    rodrigues_to_mat,
    rotation_angle_deg,
    se3_exp,
    se3_from_rt,
    se3_invert,
    se3_log,
    sparse_bundle_adjustment,
    triangulate_points,
)
from .hardware import AutoComputeProfile, compute_auto_profile, configure_torch_backends, make_adam
from .latent_field import JSTPLatentGaussianField
from .renderer import C0, _gsplat_available, photometric_loss_batch, render_gaussians_batch
from .sensory import EncodedView, JSTPSensoryEncoder, match_pairs_batch_gpu
from .spatial import (
    apply_sim3_to_points,
    apply_sim3_to_pose_w2c,
    estimate_scales_spatial_hash,
    estimate_sim3_from_poses,
)
from .v9_primitives import BeatTape, SceneScaleCalibration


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


@dataclass
class _Track:
    xyz: Tensor
    feat: Tensor
    obs: dict[int, Tensor]


class TrackBank:
    """Indexed multi-view 3D track bank avoiding O(N_tracks) linear scans."""

    def __init__(self) -> None:
        self.tracks: list[_Track | None] = []
        self.view_to_tracks: dict[int, set[int]] = {}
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
        return tid

    def add_observation(
        self,
        tid: int,
        vid: int,
        px: Tensor,
        *,
        pt_w: Tensor | None = None,
        feat_u: Tensor | None = None,
    ) -> None:
        tr = self.tracks[tid]
        if tr is None:
            return
        if vid not in tr.obs:
            n_old = len(tr.obs)
            tr.obs[vid] = px.detach()
            self.view_to_tracks.setdefault(vid, set()).add(tid)
            if pt_w is not None:
                tr.xyz = ((float(n_old) * tr.xyz + pt_w.to(tr.xyz.device)) / float(n_old + 1)).detach()
            if feat_u is not None:
                tr.feat = F.normalize(float(n_old) * tr.feat + feat_u.to(tr.feat.device), dim=0).detach()
            self._all_active_cache = None
            for v_obs in tr.obs:
                self._view_obs_cache.pop(v_obs, None)

    def remove_batch(self, drop_tids: set[int]) -> None:
        if not drop_tids:
            return
        self._all_active_cache = None
        for tid in drop_tids:
            tr = self.tracks[tid]
            if tr is None:
                continue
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
        w = max(1, e.beams[0].inliers)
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
            # Pick uncovered view with strongest connections to already-covered views in O(|uncovered|)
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

        # Attach bridge overlap views from previously covered worlds connected to this core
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
        # Ensure minimum viable world size when overlapping neighbors exist
        if len(subset) < min(world_size, num_views) and len(worlds) >= 1:
            subset_set = set(subset)
            cand_scores: dict[int, int] = {}
            for u in subset:
                for nbr, w in adj[u]:
                    if nbr not in subset_set and nbr in covered:
                        cand_scores[nbr] = cand_scores.get(nbr, 0) + w
            need = min(world_size, num_views) - len(subset)
            picked_extra = sorted(cand_scores, key=lambda x: cand_scores[x], reverse=True)[:need]
            if len(picked_extra) < need:
                used = subset_set | set(picked_extra)
                for i in covered:
                    if i not in used:
                        picked_extra.append(i)
                        if len(picked_extra) >= need:
                            break
            subset = sorted(subset_set | set(picked_extra))

        worlds.append(subset)

    return worlds


class LocalWorldAligner:
    """JSTP native pose-free aligner (zero COLMAP, zero external 3D weights)."""

    def __init__(self, cfg: JSTP3DGSConfig):
        self.cfg = cfg

    def _build_sparse_edges(
        self,
        images,
        encoded: list[EncodedView],
        *,
        profile: AutoComputeProfile | None = None,
    ) -> dict[tuple[int, int], _PairEdge]:
        v = len(images)
        dev = images.device
        descs = torch.stack([e.desc.float() for e in encoded], dim=0)  # [V, D]
        pairs: set[tuple[int, int]] = set()
        if v <= 12:
            for i in range(v):
                for j in range(i + 1, v):
                    pairs.add((i, j))
        else:
            # Chunked top-k descriptor graph avoids O(V^2) dense similarity memory allocation
            k_nbr = min(v - 1, self.cfg.top_k_neighbors)
            chunk = 512
            descs_norm = F.normalize(descs, dim=-1)
            descs_t = descs_norm.t()
            for c0 in range(0, v, chunk):
                c1 = min(v, c0 + chunk)
                sim_c = descs_norm[c0:c1] @ descs_t  # [B_c, V]
                rows = torch.arange(c0, c1, device=sim_c.device)
                sim_c[torch.arange(c1 - c0, device=sim_c.device), rows] = -1e9
                top_mat = torch.topk(sim_c, k=k_nbr, dim=-1).indices.tolist()
                for local_i, nbrs in enumerate(top_mat):
                    i = c0 + local_i
                    for j in nbrs:
                        a, b = (i, j) if i < j else (j, i)
                        pairs.add((a, b))
                    for stride_j in ((i + 1) % v, (i + max(2, v // 4)) % v):
                        if stride_j != i:
                            a, b = (i, stride_j) if i < stride_j else (stride_j, i)
                            pairs.add((a, b))

            # Connect consecutive photos ordered by EXIF timestamp if available
            metas = [images.get_meta(i) if hasattr(images, "get_meta") else images.items[i] for i in range(v)]
            ts_order = [m.index for m in sorted(metas, key=lambda m: (m.exif_timestamp, m.name))]
            for k_t in range(len(ts_order) - 1):
                i, j = ts_order[k_t], ts_order[k_t + 1]
                a, b = (i, j) if i < j else (j, i)
                pairs.add((a, b))

        edges: dict[tuple[int, int], _PairEdge] = {}
        w, h = images.width, images.height
        keep_cpu = v > 32
        store_dev = torch.device("cpu") if keep_cpu else dev
        match_bs = profile.pair_match_batch if profile is not None else 128

        matched_map = match_pairs_batch_gpu(
            encoded,
            sorted(pairs),
            w,
            h,
            dev=dev,
            max_matches=self.cfg.max_matches_per_pair,
            batch_size=match_bs,
        )
        k_cache = [
            (images.get_K(idx, "full", dev) if hasattr(images, "get_K") else images.items[idx].K(1.0, dev))
            for idx in range(v)
        ]

        for (i, j), (pts_i, pts_j, weights) in sorted(matched_map.items()):
            if len(pts_i) < max(8, self.cfg.min_inliers):
                continue
            pts_i_d = pts_i.to(dev)
            pts_j_d = pts_j.to(dev)
            w_d = weights.to(dev)
            pi_n = pixel_to_norm(pts_i_d, k_cache[i])
            pj_n = pixel_to_norm(pts_j_d, k_cache[j])
            beams = estimate_essential_beams(
                pi_n,
                pj_n,
                w_d,
                beam_width=self.cfg.beam_width,
                iters=self.cfg.ransac_iters,
                min_inliers=self.cfg.min_inliers,
                seed=self.cfg.seed + i * 97 + j,
            )
            if not beams:
                continue
            if keep_cpu:
                beams = [
                    RelativePoseBeam(
                        T_21=b.T_21.cpu(),
                        inlier_mask=b.inlier_mask.cpu(),
                        inliers=b.inliers,
                        score=b.score,
                        parallax_deg=b.parallax_deg,
                    )
                    for b in beams
                ]
            edges[(i, j)] = _PairEdge(
                i=i,
                j=j,
                pts_i_px=pts_i_d.to(store_dev),
                pts_j_px=pts_j_d.to(store_dev),
                pts_i_norm=pi_n.to(store_dev),
                pts_j_norm=pj_n.to(store_dev),
                weights=w_d.to(store_dev),
                beams=beams,
            )
        return edges

    def _select_seed_pair(
        self,
        edges: dict[tuple[int, int], _PairEdge],
        width: int,
        height: int,
        dev: torch.device,
    ) -> tuple[_PairEdge, RelativePoseBeam, Tensor, Tensor]:
        deg: dict[int, int] = {}
        adj: dict[int, set[int]] = {}
        for e in edges.values():
            w_inl = max(1, e.beams[0].inliers)
            deg[e.i] = deg.get(e.i, 0) + w_inl
            deg[e.j] = deg.get(e.j, 0) + w_inl
            adj.setdefault(e.i, set()).add(e.j)
            adj.setdefault(e.j, set()).add(e.i)
        max_deg = max(deg.values(), default=1)
        norm_deg = {k: float(v) / float(max(1, max_deg)) for k, v in deg.items()}

        best_tier1_score = -1.0
        best_tier1_pack = None
        best_fallback_score = -1.0
        best_fallback_pack = None
        T_eye = torch.eye(4, device=dev, dtype=torch.float32)

        for edge in edges.values():
            b0 = edge.beams[0]
            inl = b0.inlier_mask.to(dev)
            pts3d, ok = triangulate_points(
                edge.pts_i_norm.to(dev)[inl],
                edge.pts_j_norm.to(dev)[inl],
                T_eye,
                b0.T_21.to(dev),
                min_parallax_deg=0.5,
                max_reproj_norm=0.06,
            )
            n_tri = int(ok.sum().item())
            if n_tri < 8:
                continue
            med_depth = float(pts3d[ok, 2].median().item())
            if not math.isfinite(med_depth) or med_depth <= 0.05:
                continue

            par_score = min(1.0, max(0.05, b0.parallax_deg / 15.0))
            if b0.parallax_deg > 60.0:
                par_score *= 0.6
            depth_penalty = ((12.0 / med_depth) ** 2) if med_depth > 12.0 else 1.0

            pi_ok = edge.pts_i_px.to(dev)[inl][ok]
            span_x = float(pi_ok[:, 0].std().item()) / max(1.0, float(width))
            span_y = float(pi_ok[:, 1].std().item()) / max(1.0, float(height))
            spread_bonus = 0.5 + min(1.5, 4.0 * math.sqrt(max(1e-6, span_x * span_y)))
            n_common = len(adj.get(edge.i, set()) & adj.get(edge.j, set()))
            centrality_bonus = (
                0.5 + 0.5 * math.sqrt(max(1e-6, norm_deg.get(edge.i, 0.0) * norm_deg.get(edge.j, 0.0)))
            ) * (1.0 + 0.12 * min(6, n_common))

            score = (float(n_tri) + 0.15 * b0.score) * par_score * depth_penalty * spread_bonus * centrality_bonus
            pack = (edge, b0, pts3d, ok)
            if b0.parallax_deg >= 5.0 and med_depth <= 12.0:
                if score > best_tier1_score:
                    best_tier1_score = score
                    best_tier1_pack = pack
            if score > best_fallback_score:
                best_fallback_score = score
                best_fallback_pack = pack

        best_pack = best_tier1_pack if best_tier1_pack is not None else best_fallback_pack
        if best_pack is None:
            raise RuntimeError(
                "LocalWorldAligner could not find any image pair with sufficient parallax & geometric inliers."
            )
        return best_pack

    def _verify_candidate_poses_batch(
        self,
        field: JSTPLatentGaussianField,
        images,
        items: list[tuple[int, Tensor]],
        *,
        steps: int,
        profile: AutoComputeProfile | None = None,
    ) -> list[tuple[Tensor, float, float]]:
        """§3.6 Real-pixel gate batched across multiple camera hypotheses using a single effective attribute pass."""
        if not items:
            return []
        dev = images.device
        c = len(items)
        vids = [vid for vid, _ in items]
        req_prev = [p.requires_grad for p in field.gaussian_parameters()]
        for p in field.gaussian_parameters():
            p.requires_grad_(False)

        with torch.no_grad():
            K_base = field.view_K(images.width, images.height).detach()
            means, quats, log_scales, op_logits, sh_coeffs, _, _ = field.effective_attributes()

        T_init_b = torch.stack([T.detach().to(dev, dtype=torch.float32) for _, T in items], dim=0)
        d_xi = torch.zeros((c, 6), device=dev, dtype=torch.float32, requires_grad=True)
        gain_v = torch.ones((c, 1, 1, 3), device=dev, requires_grad=self.cfg.use_exposure)
        bias_v = torch.zeros((c, 1, 1, 3), device=dev, requires_grad=self.cfg.use_exposure)
        params = [d_xi, gain_v, bias_v] if self.cfg.use_exposure else [d_xi]
        use_fused = profile.use_fused_adam if profile is not None else (dev.type == "cuda")
        opt = make_adam(params, lr=self.cfg.verify_lr, use_fused=use_fused)

        q_imgs = images.sample_rgb_batch(vids, "quarter", dev)
        h_imgs = images.sample_rgb_batch(vids, "half", dev)
        qh, qw = q_imgs.shape[1], q_imgs.shape[2]
        hh, hw = h_imgs.shape[1], h_imgs.shape[2]
        Kq = torch.diag(torch.tensor([float(qw) / images.width, float(qh) / images.height, 1.0], device=dev)) @ K_base
        Kh = torch.diag(torch.tensor([float(hw) / images.width, float(hh) / images.height, 1.0], device=dev)) @ K_base

        half_steps = max(1, steps // 2)
        bg_q = q_imgs.mean(dim=(1, 2))
        bg_h = h_imgs.mean(dim=(1, 2))

        for s in range(steps):
            opt.zero_grad(set_to_none=True)
            T_b = torch.bmm(se3_exp(d_xi), T_init_b)
            if s < half_steps:
                tgt_b, K_cur, blur, bg_cur = q_imgs, Kq, 1.5, bg_q
                w_cur, h_cur = qw, qh
            else:
                tgt_b, K_cur, blur, bg_cur = h_imgs, Kh, 1.0, bg_h
                w_cur, h_cur = hw, hh

            out_b = render_gaussians_batch(
                means,
                quats,
                log_scales,
                op_logits,
                sh_coeffs,
                T_b,
                K_cur,
                w_cur,
                h_cur,
                sh_degree=field.sh_degree,
                bg_color=bg_cur,
                tile_size=self.cfg.tile_size,
                depth_chunk=self.cfg.depth_chunk,
                scale_blur_factor=blur,
                backend=self.cfg.backend,
            )
            pred_b = (out_b.rgb * gain_v.clamp(0.6, 1.6) + bias_v.clamp(-0.25, 0.25)).clamp(0.0, 1.0)
            cov_reg = 0.04 * (1.0 - out_b.alpha.mean())
            loss = photometric_loss_batch(pred_b, tgt_b, reduction="mean") + cov_reg
            loss.backward()
            torch.nn.utils.clip_grad_norm_([d_xi], 1.0)
            opt.step()

        results: list[tuple[Tensor, float, float]] = []
        with torch.no_grad():
            T_final_b = torch.bmm(se3_exp(d_xi), T_init_b).detach()
            out_eval = render_gaussians_batch(
                means,
                quats,
                log_scales,
                op_logits,
                sh_coeffs,
                T_final_b,
                Kh,
                hw,
                hh,
                sh_degree=field.sh_degree,
                bg_color=bg_h,
                tile_size=self.cfg.tile_size,
                depth_chunk=self.cfg.depth_chunk,
                scale_blur_factor=1.0,
                backend=self.cfg.backend,
            )
            pred_eval = (out_eval.rgb * gain_v.clamp(0.6, 1.6) + bias_v.clamp(-0.25, 0.25)).clamp(0.0, 1.0)
            alpha_cov_list = (out_eval.alpha > 0.15).float().mean(dim=(-2, -1)).tolist()
            flat_err_list = photometric_loss_batch(
                bg_h.view(c, 1, 1, 3).expand_as(h_imgs), h_imgs, reduction="none"
            ).tolist()
            photo_err_list = photometric_loss_batch(pred_eval, h_imgs, reduction="none").tolist()

            for ci in range(c):
                a_cov = float(alpha_cov_list[ci])
                p_err = float(photo_err_list[ci])
                f_err = float(flat_err_list[ci])
                if a_cov < 0.08:
                    p_err += 0.25 * (0.08 - a_cov) / 0.08
                if p_err >= f_err - 0.012:
                    p_err += 0.20
                results.append((T_final_b[ci], p_err, a_cov))

        for p, prev_req in zip(field.gaussian_parameters(), req_prev, strict=True):
            p.requires_grad_(prev_req)

        return results

    def _verify_candidate_pose(
        self,
        field: JSTPLatentGaussianField,
        images,
        view_idx: int,
        T_init: Tensor,
        *,
        steps: int,
    ) -> tuple[Tensor, float, float]:
        """Single-view wrapper around batched real-pixel pose gate."""
        return self._verify_candidate_poses_batch(field, images, [(view_idx, T_init)], steps=steps)[0]

    def _gather_pnp_candidates(
        self,
        u: int,
        admitted: set[int],
        edges: dict[tuple[int, int], _PairEdge],
        track_bank: TrackBank,
        encoded: list[EncodedView],
        poses_w2c: dict[int, Tensor],
        images,
        *,
        ext: float = 1.0,
    ) -> list[Tensor]:
        dev = images.device
        Ku = images.items[u].K(1.0, dev)

        pts3d_list: list[Tensor] = []
        pts2d_list: list[Tensor] = []
        w_list: list[Tensor] = []

        # 1. Indexed TrackBank lookup along edge links with admitted views
        for a in sorted(admitted):
            key = (a, u) if a < u else (u, a)
            edge = edges.get(key)
            if edge is None:
                continue
            tids, t_pxs, t_xyzs = track_bank.get_view_obs(a, device=dev)
            if t_pxs is None or t_xyzs is None:
                continue
            union_mask = torch.zeros_like(edge.beams[0].inlier_mask)
            for b in edge.beams:
                union_mask = union_mask | b.inlier_mask
            m_dev = union_mask.to(dev)
            pa_px = (edge.pts_i_px if edge.i == a else edge.pts_j_px).to(dev)[m_dev]
            pu_px = (edge.pts_j_px if edge.i == a else edge.pts_i_px).to(dev)[m_dev]
            ew = edge.weights.to(dev)[m_dev]
            dists = torch.cdist(pa_px, t_pxs)  # [M, T_a]
            min_d, min_idx = dists.min(dim=-1)
            hit = min_d < max(4.5, 0.025 * float(images.width))
            if hit.any():
                hit_i = hit.nonzero(as_tuple=False).squeeze(-1)
                idx_sel = min_idx[hit_i]
                pts3d_list.append(t_xyzs[idx_sel])
                pts2d_list.append(pu_px[hit_i])
                w_list.append(ew[hit_i])

        # 2. Direct feature-to-track matching across active tracks
        _, tr_xyz_all, tr_feat_all = track_bank.all_active(device=dev)
        if tr_xyz_all.size(0) >= 6:
            tr_feat_n = F.normalize(tr_feat_all.float(), dim=-1)
            u_feat = F.normalize(encoded[u].kpts_feat.to(dev, dtype=torch.float32), dim=-1)
            u_xy = encoded[u].kpts_xy.to(dev, dtype=torch.float32)
            u_sc = encoded[u].kpts_scope.to(dev, dtype=torch.float32)
            sim_tk = u_feat @ tr_feat_n.t()
            best_tr = sim_tk.argmax(dim=1)
            best_sim = sim_tk.gather(1, best_tr.unsqueeze(-1)).squeeze(-1)
            best_kp_for_tr = sim_tk.argmax(dim=0)
            kp_ids = torch.arange(u_feat.size(0), device=dev)
            mutual_tk = (best_kp_for_tr[best_tr] == kp_ids) & (best_sim > 0.58)
            if mutual_tk.any():
                ki_t = mutual_tk.nonzero(as_tuple=False).squeeze(-1)
                pts3d_list.append(tr_xyz_all[best_tr[ki_t]])
                pts2d_list.append(u_xy[ki_t])
                w_list.append(best_sim[ki_t] * u_sc[ki_t])

        cands: list[Tensor] = []
        if pts3d_list:
            pts3d_t = torch.cat(pts3d_list, dim=0)
            pts2d_cat = torch.cat(pts2d_list, dim=0)
            wt = torch.cat(w_list, dim=0)
            if pts3d_t.size(0) >= 6:
                pts2d_n = pixel_to_norm(pts2d_cat, Ku)
                pnp_beams = estimate_pnp_beams(
                    pts3d_t,
                    pts2d_n,
                    wt,
                    beam_width=self.cfg.beam_width,
                    iters=self.cfg.pnp_iters,
                    thresh=0.04,
                    min_inliers=6,
                    seed=self.cfg.seed + u * 31,
                )
                for pb in pnp_beams:
                    cands.append(pb.T_w2c)

        # 3. Neighbor Essential-chained pose proposals calibrated by local track depth
        if len(cands) < self.cfg.beam_width:
            T_eye = torch.eye(4, device=dev, dtype=torch.float32)
            for a in sorted(admitted):
                key = (a, u) if a < u else (u, a)
                edge = edges.get(key)
                if edge is None:
                    continue
                Ta = poses_w2c[a].detach().to(dev)
                d_world: float | None = None
                _, _, tr_a_xyz = track_bank.get_view_obs(a, device=dev)
                pts_for_depth = tr_a_xyz if (tr_a_xyz is not None and tr_a_xyz.size(0) >= 4) else tr_xyz_all
                if pts_for_depth is not None and pts_for_depth.size(0) >= 4:
                    pc_a = pts_for_depth @ Ta[:3, :3].t() + Ta[:3, 3]
                    z_a = pc_a[:, 2]
                    if int((z_a > 0.05).sum().item()) >= 4:
                        d_world = float(z_a[z_a > 0.05].median().item())

                for rel_beam in edge.beams[:2]:
                    T_rel = rel_beam.T_21.to(dev) if edge.i == a else se3_invert(rel_beam.T_21.to(dev))
                    if d_world is not None and d_world > 0.05:
                        m_rel = rel_beam.inlier_mask.to(dev)
                        pa_n = (edge.pts_i_norm if edge.i == a else edge.pts_j_norm).to(dev)[m_rel]
                        pu_n = (edge.pts_j_norm if edge.i == a else edge.pts_i_norm).to(dev)[m_rel]
                        pts_r, ok_r = triangulate_points(
                            pa_n, pu_n, T_eye, T_rel, min_parallax_deg=0.5, max_reproj_norm=0.06
                        )
                        z_ok_r = ok_r & (pts_r[:, 2] > 0.05)
                        if int(z_ok_r.sum().item()) >= 4:
                            d_rel = float(pts_r[z_ok_r, 2].median().item())
                            if d_rel > 0.05:
                                rel_scale = max(0.15, min(4.0, d_world / d_rel))
                                T_rel = T_rel.clone()
                                T_rel[:3, 3] = T_rel[:3, 3] * float(rel_scale)

                    T_prop = T_rel @ Ta
                    c_prop = -(T_prop[:3, :3].t() @ T_prop[:3, 3])
                    dup = False
                    for c_prev_T in cands:
                        r_diff = rotation_angle_deg(T_prop[:3, :3], c_prev_T[:3, :3])
                        c_prev = -(c_prev_T[:3, :3].t() @ c_prev_T[:3, 3])
                        t_diff = float((c_prop - c_prev).norm().item())
                        if r_diff < 8.0 and t_diff < 0.15 * max(ext, 1.0):
                            dup = True
                            break
                    if not dup:
                        cands.append(T_prop)
                    if len(cands) >= self.cfg.beam_width:
                        break
                if len(cands) >= self.cfg.beam_width:
                    break

        return cands[: self.cfg.beam_width]

    def _run_sparse_ba(
        self,
        poses_w2c: dict[int, Tensor],
        images,
        track_bank: TrackBank,
        admitted: set[int],
        *,
        anchor_view: int,
        scale_ref_view: int | None,
        window_views: set[int] | None = None,
        frozen_views: set[int] | None = None,
        steps: int,
        max_rad: float,
        field: JSTPLatentGaussianField | None = None,
        local_slot_map: dict[int, int] | None = None,
        tape: BeatTape | None = None,
        optimize_focal: bool = False,
        focal_scale_out: list[float] | None = None,
    ) -> float:
        """Run global or O(1)-windowed sparse Huber BA on TrackBank and sync poses/tracks."""
        dev = images.device
        solve_views = set(admitted) if window_views is None else (set(window_views) & set(admitted))
        if anchor_view in admitted:
            solve_views.add(anchor_view)
        if len(solve_views) < 2:
            if focal_scale_out is not None:
                focal_scale_out.clear()
                focal_scale_out.append(1.0)
            return 0.0

        active_tids, pts_t, obs_view_ids, v_loc_t, obs_pt_idx_t, obs_px_t = track_bank.get_ba_tensors(solve_views, dev)
        if pts_t is None or len(obs_view_ids) < 8 or v_loc_t is None or obs_pt_idx_t is None or obs_px_t is None:
            if focal_scale_out is not None:
                focal_scale_out.clear()
                focal_scale_out.append(1.0)
            return 0.0

        solve_sorted = sorted(solve_views)
        poses_sub = {vid: poses_w2c[vid].detach().to(dev) for vid in solve_sorted}
        k_stack = torch.stack(
            [
                images.get_K(vid, "full", dev) if hasattr(images, "get_K") else images.items[vid].K(1.0, dev)
                for vid in solve_sorted
            ],
            dim=0,
        )
        fx_tab = k_stack[:, 0, 0]
        fy_tab = k_stack[:, 1, 1]
        cx_tab = k_stack[:, 0, 2]
        cy_tab = k_stack[:, 1, 2]

        obs_uv_norm = torch.stack(
            (
                (obs_px_t[:, 0] - cx_tab[v_loc_t]) / fx_tab[v_loc_t],
                (obs_px_t[:, 1] - cy_tab[v_loc_t]) / fy_tab[v_loc_t],
            ),
            dim=-1,
        )

        f_scale_local: list[float] = []
        poses_ref, pts_ref, med_reproj = sparse_bundle_adjustment(
            poses_sub,
            pts_t,
            obs_view_ids,
            obs_pt_idx_t,
            obs_uv_norm,
            anchor_view=anchor_view,
            scale_ref_view=scale_ref_view,
            frozen_views=frozen_views,
            steps=steps,
            optimize_focal=optimize_focal,
            focal_scale_out=f_scale_local,
        )
        f_scale = float(f_scale_local[0]) if f_scale_local else 1.0
        if focal_scale_out is not None:
            focal_scale_out.clear()
            focal_scale_out.append(f_scale)

        with torch.no_grad():
            for vid, T_r in poses_ref.items():
                poses_w2c[vid] = T_r.detach()
                if field is not None:
                    slot = local_slot_map[vid] if local_slot_map is not None else vid
                    field.set_view_pose_w2c(slot, T_r, admitted=True)
            if tape is not None:
                for ti in range(len(tape)):
                    rec = tape.read_index(ti)
                    if rec is not None and rec["view_idx"] in poses_ref:
                        tape.edit(ti, pose_w2c=poses_ref[rec["view_idx"]])

            T_stack = torch.stack([poses_ref[vid] for vid in solve_sorted], dim=0).to(dev)
            T_obs = T_stack[v_loc_t]
            X_obs = pts_ref[obs_pt_idx_t]
            pc_obs = torch.bmm(T_obs[:, :3, :3], X_obs.unsqueeze(-1)).squeeze(-1) + T_obs[:, :3, 3]
            z_obs = pc_obs[:, 2]
            zok_obs = z_obs > 0.05
            uv_p = f_scale * (pc_obs[:, :2] / z_obs.clamp_min(0.05).unsqueeze(-1))
            err_obs = torch.where(zok_obs, (uv_p - obs_uv_norm).norm(dim=-1), torch.ones_like(z_obs))

            tr_zok_cnt = torch.zeros(len(active_tids), dtype=torch.long, device=dev)
            tr_zok_cnt.scatter_add_(0, obs_pt_idx_t, zok_obs.long())
            inlier_obs_cnt = torch.zeros(len(active_tids), dtype=torch.long, device=dev)
            inlier_obs_cnt.scatter_add_(0, obs_pt_idx_t, (zok_obs & (err_obs <= 0.05)).long())
            tot_cnt = torch.zeros(len(active_tids), dtype=torch.long, device=dev)
            tot_cnt.scatter_add_(0, obs_pt_idx_t, torch.ones_like(obs_pt_idx_t))

            keep_mask = (
                (tr_zok_cnt >= 2)
                & (inlier_obs_cnt >= (tot_cnt // 2 + 1))
                & (pts_ref.norm(dim=-1) <= max_rad)
            )
            keep_cpu = keep_mask.cpu().tolist()
            keep_tids = [tid for tid, ok in zip(active_tids, keep_cpu) if ok]
            drop_tids = {tid for tid, ok in zip(active_tids, keep_cpu) if not ok}
            if keep_tids:
                track_bank.update_xyz_batch(keep_tids, pts_ref[keep_mask])
            if drop_tids and (len(track_bank) - len(drop_tids)) >= 6:
                track_bank.remove_batch(drop_tids)

        return med_reproj

    def _quick_witnessed_warmup(
        self,
        field: JSTPLatentGaussianField,
        images,
        view_ids: list[int],
        *,
        steps: int = 20,
        use_half: bool = True,
        anchor_slot: int | None = None,
        local_slot_map: dict[int, int] | None = None,
        profile: AutoComputeProfile | None = None,
    ) -> None:
        """Joint batched optimization over active views at coarse resolution (keeps focal locked)."""
        if not view_ids:
            return
        dev = images.device
        cam_pose_params = [field.cam_rotvec, field.cam_trans]
        other_cam = []
        if field.use_exposure:
            other_cam.extend([field.exp_gain, field.exp_bias])
        gauss_params = field.gaussian_parameters()
        use_fused = profile.use_fused_adam if profile is not None else (dev.type == "cuda")
        opt = make_adam(
            [
                {"params": gauss_params, "lr": 0.008},
                {"params": cam_pose_params, "lr": 0.002},
                *([{"params": other_cam, "lr": 0.004}] if other_cam else []),
            ],
            use_fused=use_fused,
        )
        all_opt_params = gauss_params + cam_pose_params + other_cam
        b_target = profile.warmup_cam_batch if (profile is not None and _gsplat_available(dev)) else 1
        b = max(1, min(b_target, len(view_ids)))
        eff_steps = max(4, math.ceil(steps * 1.2 / b)) if b > 1 else steps
        scale = "half" if use_half else "quarter"
        K_base = field.view_K(images.width, images.height).detach()
        v_cnt = len(view_ids)

        for s in range(eff_steps):
            batch_vids = [view_ids[(s * b + k) % v_cnt] for k in range(b)]
            batch_slots = [local_slot_map[v] if local_slot_map is not None else v for v in batch_vids]
            tgt_b = images.sample_rgb_batch(batch_vids, scale, dev)
            th, tw = tgt_b.shape[1], tgt_b.shape[2]
            sx = float(tw) / float(images.width)
            sy = float(th) / float(images.height)
            K_s = torch.diag(torch.tensor([sx, sy, 1.0], device=dev)) @ K_base

            means, quats, log_scales, op_logits, sh_coeffs, moe_aux, _ = field.effective_attributes()
            T_b = field.view_poses_w2c_batch(batch_slots)
            out_b = render_gaussians_batch(
                means,
                quats,
                log_scales,
                op_logits,
                sh_coeffs,
                T_b,
                K_s,
                tw,
                th,
                sh_degree=field.sh_degree,
                bg_color=tgt_b.mean(dim=(1, 2)),
                tile_size=self.cfg.tile_size,
                depth_chunk=self.cfg.depth_chunk,
                backend=self.cfg.backend,
            )
            pred_b = field.apply_views_exposure(out_b.rgb, batch_slots)
            loss_photo = photometric_loss_batch(pred_b, tgt_b, reduction="mean")
            if field.use_exposure:
                slot_t = torch.as_tensor(batch_slots, device=dev, dtype=torch.long)
                exp_reg = 0.08 * (
                    (field.exp_gain[slot_t] - 1.0).square().mean() + field.exp_bias[slot_t].square().mean()
                )
            else:
                exp_reg = loss_photo.new_zeros(())
            loss = loss_photo + exp_reg + self.cfg.moe_aux_weight * moe_aux
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if anchor_slot is not None:
                if field.cam_rotvec.grad is not None:
                    field.cam_rotvec.grad[anchor_slot].zero_()
                if field.cam_trans.grad is not None:
                    field.cam_trans.grad[anchor_slot].zero_()
            torch.nn.utils.clip_grad_norm_(all_opt_params, 2.0)
            opt.step()

    def _align_subset_internal(
        self,
        images,
        encoded: list[EncodedView],
        all_edges: dict[tuple[int, int], _PairEdge],
        subset_views: list[int],
        *,
        sensory_stats: dict[str, float],
        max_gaussians_local: int = 8000,
        build_field_out: bool = True,
        profile: AutoComputeProfile | None = None,
    ) -> dict:
        """Align a contiguous subset (Local World) of views via confidence-first waves + windowed BA."""
        dev = images.device
        subset_sorted = sorted(subset_views)
        subset_set = set(subset_sorted)
        local_slot_map = {vid: slot for slot, vid in enumerate(subset_sorted)}
        sub_edges = {k: e for k, e in all_edges.items() if k[0] in subset_set and k[1] in subset_set}

        seed_edge, seed_beam, pts3d_raw, ok_tri = self._select_seed_pair(sub_edges, images.width, images.height, dev)
        s0, s1 = seed_edge.i, seed_edge.j
        T0_raw = torch.eye(4, device=dev, dtype=torch.float32)
        T1_raw = seed_beam.T_21.to(dev)
        pts3d_valid = pts3d_raw[ok_tri]

        c0_raw = -(T0_raw[:3, :3].t() @ T0_raw[:3, 3])
        c1_raw = -(T1_raw[:3, :3].t() @ T1_raw[:3, 3])
        cal = SceneScaleCalibration().to(dev)
        center, base_u = cal.fit_from_seed(torch.stack((c0_raw, c1_raw), dim=0), pts3d_valid)

        def _norm_pose(T: Tensor) -> Tensor:
            R = T[:3, :3]
            t = (T[:3, 3] + R @ center) / base_u
            return se3_from_rt(R, t)

        T0_norm = _norm_pose(T0_raw)
        T1_norm = _norm_pose(T1_raw)
        pts3d_norm = (pts3d_valid - center.unsqueeze(0)) / base_u

        ext = float(cal.extent_unit.item()) / base_u
        ext = max(ext, 1.0)
        keep_pts = pts3d_norm.norm(dim=-1) < (10.0 * ext)
        if int(keep_pts.sum().item()) >= 6:
            pts3d_norm = pts3d_norm[keep_pts]
            ok_idx = ok_tri.nonzero(as_tuple=False).squeeze(-1)[keep_pts]
        else:
            ok_idx = ok_tri.nonzero(as_tuple=False).squeeze(-1)

        inlier_idx_full = seed_beam.inlier_mask.to(dev).nonzero(as_tuple=False).squeeze(-1)[ok_idx]
        p0_px = seed_edge.pts_i_px.to(dev)[inlier_idx_full]
        p1_px = seed_edge.pts_j_px.to(dev)[inlier_idx_full]

        track_bank = TrackBank()
        for k_idx in range(len(pts3d_norm)):
            px0 = p0_px[k_idx]
            px1 = p1_px[k_idx]
            if encoded[s0].feat4 is not None:
                f4_s0 = encoded[s0].feat4
                gx = int((px0[0] * f4_s0.size(2) / images.width).clamp(0, f4_s0.size(2) - 1).item())
                gy = int((px0[1] * f4_s0.size(1) / images.height).clamp(0, f4_s0.size(1) - 1).item())
                feat = F.normalize(f4_s0[:, gy, gx].to(dev), dim=0)
            else:
                kpts_s0 = encoded[s0].kpts_xy.to(dev)
                nn_k = int((kpts_s0 - px0.unsqueeze(0)).norm(dim=-1).argmin().item())
                feat = F.normalize(encoded[s0].kpts_feat[nn_k].to(dev, dtype=torch.float32), dim=0)
            track_bank.add_track(_Track(xyz=pts3d_norm[k_idx].detach(), feat=feat.detach(), obs={s0: px0, s1: px1}))

        # Seed initial local field for §3.6 pixel gate
        rgb_s0 = _sample_rgb_at_px(images.items[s0].rgb, p0_px)
        rgb_s1 = _sample_rgb_at_px(images.items[s1].rgb, p1_px)
        seed_colors = 0.5 * (rgb_s0 + rgb_s1)

        gen_cpu = torch.Generator(device="cpu").manual_seed(self.cfg.seed)
        rep = 2 if len(pts3d_norm) > 64 else 4
        init_xyz_list = [pts3d_norm]
        init_col_list = [seed_colors]
        for _ in range(rep - 1):
            jitter = (torch.randn(pts3d_norm.shape, generator=gen_cpu) * (0.04 * ext)).to(dev)
            init_xyz_list.append(pts3d_norm + jitter)
            init_col_list.append(seed_colors)

        n_shell = min(192, max(64, max_gaussians_local // 16))
        shell_xyz = (torch.randn((n_shell, 3), generator=gen_cpu) * (0.75 * ext)).to(dev)
        avg_bg = 0.5 * (images.items[s0].rgb.mean(dim=(0, 1)) + images.items[s1].rgb.mean(dim=(0, 1)))
        shell_col = avg_bg.unsqueeze(0).expand(n_shell, 3)

        all_means = torch.cat((*init_xyz_list, shell_xyz), dim=0)
        all_cols = torch.cat((*init_col_list, shell_col), dim=0)
        n_all = all_means.size(0)
        init_quats = torch.zeros((n_all, 4), device=dev, dtype=torch.float32)
        init_quats[:, 0] = 1.0
        init_scales = estimate_scales_spatial_hash(all_means, ext)
        init_op = torch.cat(
            (
                torch.full((n_all - n_shell, 1), 0.3, device=dev),
                torch.full((n_shell, 1), -1.2, device=dev),
            ),
            dim=0,
        )
        init_sh_dc = _rgb_to_sh_dc(all_cols)

        local_field = JSTPLatentGaussianField(
            means=all_means,
            quats=init_quats,
            log_scales=init_scales,
            opacity_logits=init_op,
            sh_dc=init_sh_dc,
            num_views=len(subset_sorted),
            init_focal=images.items[s0].fx_init,
            sh_degree=self.cfg.sh_degree,
            addr_dim=self.cfg.addr_dim,
            spec_dim=self.cfg.spec_dim,
            omega_rank=self.cfg.omega_rank,
            num_experts=self.cfg.num_experts,
            top_k_experts=self.cfg.top_k_experts,
            use_exposure=self.cfg.use_exposure,
            use_transient_mask=self.cfg.use_transient_mask,
            use_sparse_delta=self.cfg.use_sparse_delta,
            seed=self.cfg.seed,
        ).to(dev)

        poses_w2c: dict[int, Tensor] = {s0: T0_norm, s1: T1_norm}
        local_field.set_view_pose_w2c(local_slot_map[s0], T0_norm, admitted=True)
        local_field.set_view_pose_w2c(local_slot_map[s1], T1_norm, admitted=True)

        tape = BeatTape()
        tape.append(s0, images.items[s0].name, images.items[s0].rgb_quarter, T0_norm, encoded[s0].desc)
        tape.append(s1, images.items[s1].name, images.items[s1].rgb_quarter, T1_norm, encoded[s1].desc)

        admitted = {s0, s1}
        ba_reproj = self._run_sparse_ba(
            poses_w2c,
            images,
            track_bank,
            admitted,
            anchor_view=s0,
            scale_ref_view=s1,
            steps=20,
            max_rad=10.0 * ext,
            field=local_field,
            local_slot_map=local_slot_map,
            tape=tape,
        )
        self._quick_witnessed_warmup(
            local_field,
            images,
            [s0, s1],
            steps=min(28, max(12, self.cfg.verify_steps)),
            use_half=True,
            anchor_slot=local_slot_map[s0],
            local_slot_map=local_slot_map,
            profile=profile,
        )
        for vid in (s0, s1):
            poses_w2c[vid] = local_field.view_pose_w2c(local_slot_map[vid]).detach()

        pending = [i for i in subset_sorted if i not in admitted]
        reserve_events = 0
        loop_closures = 0
        per_view_status = [
            {"view_idx": s0, "name": images.items[s0].name, "status": "admitted_seed", "loss": 0.0, "alpha_cov": 1.0},
            {"view_idx": s1, "name": images.items[s1].name, "status": "admitted_seed", "loss": 0.0, "alpha_cov": 1.0},
        ]

        # Frontier Priority + Wave Incremental Admission + Windowed BA
        wave_limit = self.cfg.wave_admit_size if len(subset_sorted) > 16 else 1
        since_global_ba = 0
        max_rounds = len(subset_sorted) + 2
        for _rnd in range(max_rounds):
            if not pending:
                break

            # Score pending frontier views by connectivity to admitted set
            frontier_scored: list[tuple[float, int]] = []
            for u in pending:
                conn_inl = 0
                conn_cnt = 0
                for a in admitted:
                    key = (a, u) if a < u else (u, a)
                    e = sub_edges.get(key)
                    if e is not None:
                        conn_inl += e.beams[0].inliers
                        conn_cnt += 1
                if conn_cnt > 0 or len(track_bank) >= 6:
                    frontier_scored.append((float(conn_inl + 20 * conn_cnt), u))
            frontier_scored.sort(reverse=True)
            frontier_u = [u for _, u in frontier_scored[: max(1, self.cfg.frontier_max_eval)]]

            ready_candidates = []
            reserved_pool = []

            cand_jobs: list[tuple[int, Tensor]] = []
            cand_u_spans: list[tuple[int, int, int]] = []
            for u in frontier_u:
                cands = self._gather_pnp_candidates(
                    u, admitted, sub_edges, track_bank, encoded, poses_w2c, images, ext=ext
                )
                if not cands:
                    continue
                s_idx = len(cand_jobs)
                for T_c in cands:
                    cand_jobs.append((u, T_c))
                cand_u_spans.append((u, s_idx, len(cand_jobs)))

            if cand_jobs:
                eff_verify_b = profile.verify_cam_batch if profile is not None else 4
                all_ver: list[tuple[Tensor, float, float]] = []
                for c0 in range(0, len(cand_jobs), max(1, eff_verify_b)):
                    all_ver.extend(
                        self._verify_candidate_poses_batch(
                            local_field,
                            images,
                            cand_jobs[c0 : c0 + max(1, eff_verify_b)],
                            steps=self.cfg.verify_steps,
                            profile=profile,
                        )
                    )
            else:
                all_ver = []

            for u, s_idx, e_idx in cand_u_spans:
                verified = [(v_loss, a_cov, T_v) for (T_v, v_loss, a_cov) in all_ver[s_idx:e_idx]]
                verified.sort(key=lambda x: x[0])

                best_loss, best_cov, best_T = verified[0]
                if best_loss > self.cfg.admit_loss_thresh or best_cov < 0.08:
                    continue

                c_best = -(best_T[:3, :3].t() @ best_T[:3, 3])
                second_distinct_loss: float | None = None
                for cand_loss, _, cand_T in verified[1:]:
                    c_cand = -(cand_T[:3, :3].t() @ cand_T[:3, 3])
                    if rotation_angle_deg(cand_T[:3, :3], best_T[:3, :3]) > 8.0 or float(
                        (c_cand - c_best).norm().item()
                    ) > 0.15 * max(ext, 1.0):
                        second_distinct_loss = cand_loss
                        break

                if second_distinct_loss is None:
                    margin = 1.0
                    is_ambiguous = False
                else:
                    diff = second_distinct_loss - best_loss
                    rel_margin = diff / max(best_loss, 0.05)
                    margin = rel_margin
                    is_ambiguous = (rel_margin < 0.08) or (diff < self.cfg.beam_margin_thresh)

                if is_ambiguous:
                    reserve_events += 1
                    reserved_pool.append((best_loss, u, best_T, best_cov, margin, len(verified)))
                else:
                    ready_candidates.append((best_loss, u, best_T, best_cov, margin, len(verified)))

            if ready_candidates:
                ready_candidates.sort(key=lambda x: x[0])
                chosen_wave = ready_candidates[: max(1, wave_limit)]
                status_tag = "admitted"
            elif reserved_pool:
                reserved_pool.sort(key=lambda x: x[0])
                chosen_wave = reserved_pool[:1]
                status_tag = "admitted_from_reserve"
            else:
                break

            brand_new_tracks: list[tuple[_Track, Tensor]] = []
            wave_views: list[int] = []
            px_merge_thresh = max(4.5, 0.022 * float(images.width))
            xyz_merge_thresh = 0.35 * max(ext, 1.0)

            for best_loss, u_pick, T_pick, best_cov, margin, n_beams in chosen_wave:
                poses_w2c[u_pick] = T_pick.detach()
                local_field.set_view_pose_w2c(local_slot_map[u_pick], T_pick, admitted=True)
                admitted.add(u_pick)
                pending.remove(u_pick)
                wave_views.append(u_pick)
                since_global_ba += 1
                tape.append(
                    u_pick,
                    images.items[u_pick].name,
                    images.items[u_pick].rgb_quarter,
                    T_pick,
                    encoded[u_pick].desc,
                )
                per_view_status.append(
                    {
                        "view_idx": u_pick,
                        "name": images.items[u_pick].name,
                        "status": status_tag,
                        "loss": round(best_loss, 4),
                        "alpha_cov": round(best_cov, 4),
                        "beam_margin": round(margin, 4),
                        "beams_tested": n_beams,
                    }
                )

                # Triangulate all consistent edge correspondences & fuse multi-view tracks via TrackBank
                u_xy_enc = encoded[u_pick].kpts_xy.to(dev, dtype=torch.float32)
                u_feat_enc = encoded[u_pick].kpts_feat.to(dev, dtype=torch.float32)
                for a in sorted(admitted):
                    if a == u_pick:
                        continue
                    key = (a, u_pick) if a < u_pick else (u_pick, a)
                    edge = sub_edges.get(key)
                    if edge is None:
                        continue
                    pa_n = (edge.pts_i_norm if edge.i == a else edge.pts_j_norm).to(dev)
                    pu_n = (edge.pts_j_norm if edge.i == a else edge.pts_i_norm).to(dev)
                    pa_px = (edge.pts_i_px if edge.i == a else edge.pts_j_px).to(dev)
                    pu_px = (edge.pts_j_px if edge.i == a else edge.pts_i_px).to(dev)

                    pts_new, ok_new = triangulate_points(
                        pa_n, pu_n, poses_w2c[a].detach(), T_pick, min_parallax_deg=1.5, max_reproj_norm=0.035
                    )
                    ok_new = ok_new & (pts_new.norm(dim=-1) < 8.0 * ext)
                    if not ok_new.any():
                        continue

                    ok_i = ok_new.nonzero(as_tuple=False).squeeze(-1)
                    pts_v = pts_new[ok_i]
                    px_u_v = pu_px[ok_i]
                    px_a_v = pa_px[ok_i]
                    rgb_u_v = _sample_rgb_at_px(images.items[u_pick].rgb, px_u_v)

                    tids_a, pxs_a_bank, xyz_a_bank = track_bank.get_view_obs(a, device=dev)
                    tids_u, pxs_u_bank, xyz_u_bank = track_bank.get_view_obs(u_pick, device=dev)

                    # Precompute batched descriptors & bank correspondences outside Python loop
                    k_new_obs = pts_v.size(0)
                    if encoded[u_pick].feat4 is not None:
                        f4_u = encoded[u_pick].feat4
                        gxs = (px_u_v[:, 0] * f4_u.size(2) / images.width).long().clamp(0, f4_u.size(2) - 1)
                        gys = (px_u_v[:, 1] * f4_u.size(1) / images.height).long().clamp(0, f4_u.size(1) - 1)
                        feats_u_v = F.normalize(f4_u[:, gys, gxs].t().to(dev), dim=-1)
                    else:
                        d_ku = torch.cdist(px_u_v, u_xy_enc)
                        nn_ku_all = d_ku.argmin(dim=-1)
                        feats_u_v = F.normalize(u_feat_enc[nn_ku_all], dim=-1)

                    pts_det = pts_v.detach()
                    best_a_pos = None
                    has_a_list = [False] * k_new_obs
                    if pxs_a_bank is not None and xyz_a_bank is not None and pxs_a_bank.numel() > 0:
                        d_px_a = torch.cdist(px_a_v, pxs_a_bank)
                        d_3d_a = torch.cdist(pts_det, xyz_a_bank)
                        cand_a = (d_px_a < px_merge_thresh) & (d_3d_a < xyz_merge_thresh)
                        has_a_list = cand_a.any(dim=-1).tolist()
                        score_a = torch.where(cand_a, d_px_a, torch.full_like(d_px_a, 1e6))
                        best_a_pos = score_a.argmin(dim=-1).tolist()

                    best_u_pos = None
                    has_u_list = [False] * k_new_obs
                    if pxs_u_bank is not None and xyz_u_bank is not None and pxs_u_bank.numel() > 0:
                        d_px_u = torch.cdist(px_u_v, pxs_u_bank)
                        d_3d_u = torch.cdist(pts_det, xyz_u_bank)
                        cand_u = (d_px_u < px_merge_thresh) & (d_3d_u < xyz_merge_thresh)
                        has_u_list = cand_u.any(dim=-1).tolist()
                        score_u = torch.where(cand_u, d_px_u, torch.full_like(d_px_u, 1e6))
                        best_u_pos = score_u.argmin(dim=-1).tolist()

                    for ti in range(k_new_obs):
                        px_u = px_u_v[ti]
                        px_a = px_a_v[ti]
                        pt_w = pts_det[ti]
                        feat_u = feats_u_v[ti]

                        merged_tid: int | None = None
                        if best_a_pos is not None and has_a_list[ti]:
                            merged_tid = tids_a[best_a_pos[ti]]
                        elif best_u_pos is not None and has_u_list[ti]:
                            cand_tid = tids_u[best_u_pos[ti]]
                            track_bank.add_observation(cand_tid, a, px_a, pt_w=pt_w)
                            merged_tid = cand_tid

                        if merged_tid is not None:
                            track_bank.add_observation(merged_tid, u_pick, px_u, pt_w=pt_w, feat_u=feat_u)
                        else:
                            new_tr = _Track(xyz=pt_w, feat=feat_u.detach(), obs={a: px_a.detach(), u_pick: px_u.detach()})
                            track_bank.add_track(new_tr)
                            brand_new_tracks.append((new_tr, rgb_u_v[ti]))

            # Windowed BA on recent/connected views (O(1) per wave) + periodic Global BA
            if len(admitted) > self.cfg.ba_window_size and since_global_ba < self.cfg.ba_global_interval:
                nbr_pool = list(wave_views)
                for wv in wave_views:
                    for a in admitted:
                        if (min(a, wv), max(a, wv)) in sub_edges and a not in nbr_pool:
                            nbr_pool.append(a)
                adm_sorted = sorted(admitted)
                for a in reversed(adm_sorted):
                    if len(nbr_pool) >= self.cfg.ba_window_size:
                        break
                    if a not in nbr_pool:
                        nbr_pool.append(a)
                win_set = set(nbr_pool[: self.cfg.ba_window_size]) | {s0, s1}
                # Freeze views outside the active wave to act as rigid boundary anchors
                frozen_set = (win_set - set(wave_views)) | {s0}
                ba_reproj = self._run_sparse_ba(
                    poses_w2c,
                    images,
                    track_bank,
                    admitted,
                    anchor_view=s0,
                    scale_ref_view=s1,
                    window_views=win_set,
                    frozen_views=frozen_set,
                    steps=22,
                    max_rad=10.0 * ext,
                    field=local_field,
                    local_slot_map=local_slot_map,
                    tape=tape,
                )
            else:
                since_global_ba = 0
                ba_reproj = self._run_sparse_ba(
                    poses_w2c,
                    images,
                    track_bank,
                    admitted,
                    anchor_view=s0,
                    scale_ref_view=s1,
                    steps=25,
                    max_rad=10.0 * ext,
                    field=local_field,
                    local_slot_map=local_slot_map,
                    tape=tape,
                )

            if brand_new_tracks:
                surviving_ids = {id(t) for t in track_bank.tracks if t is not None}
                surv_new = [(tr.xyz, col) for (tr, col) in brand_new_tracks if id(tr) in surviving_ids]
                if surv_new:
                    cat_xyz = torch.stack([p for p, _ in surv_new], dim=0).to(dev)
                    cat_col = torch.stack([c for _, c in surv_new], dim=0).to(dev)
                    n_new = cat_xyz.size(0)
                    nq = torch.zeros((n_new, 4), device=dev, dtype=torch.float32)
                    nq[:, 0] = 1.0
                    ns = estimate_scales_spatial_hash(cat_xyz, ext)
                    no = torch.full((n_new, 1), 0.1, device=dev, dtype=torch.float32)
                    local_field.add_gaussians(cat_xyz, nq, ns, no, _rgb_to_sh_dc(cat_col), max_gaussians=max_gaussians_local)

            adm_sorted = sorted(admitted)
            active_batch = list(wave_views) + [vid for vid in adm_sorted[-3:] if vid not in wave_views]
            self._quick_witnessed_warmup(
                local_field,
                images,
                active_batch,
                steps=min(14, len(active_batch) * 4),
                use_half=True,
                anchor_slot=local_slot_map[s0],
                local_slot_map=local_slot_map,
                profile=profile,
            )
            for vid in active_batch:
                poses_w2c[vid] = local_field.view_pose_w2c(local_slot_map[vid]).detach()

            # §8.7 Active Lookback Loop Closure on BeatTape
            lead_u = wave_views[0]
            if len(tape) >= 4 and (len(tape) % max(2, self.cfg.loop_closure_interval) == 0):
                loop_cands = tape.query_loop_candidates(encoded[lead_u].desc, poses_w2c[lead_u], min_lag=3, top_k=2)
                if loop_cands:
                    loop_closures += 1
                    ba_reproj = self._run_sparse_ba(
                        poses_w2c,
                        images,
                        track_bank,
                        admitted,
                        anchor_view=s0,
                        scale_ref_view=s1,
                        steps=35,
                        max_rad=10.0 * ext,
                        field=local_field,
                        local_slot_map=local_slot_map,
                        tape=tape,
                    )
                    ba_views = list(dict.fromkeys([*wave_views, *loop_cands, s0]))
                    self._quick_witnessed_warmup(
                        local_field,
                        images,
                        ba_views,
                        steps=16,
                        use_half=True,
                        anchor_slot=local_slot_map[s0],
                        local_slot_map=local_slot_map,
                        profile=profile,
                    )
                    for vid in ba_views:
                        poses_w2c[vid] = local_field.view_pose_w2c(local_slot_map[vid]).detach()

        if len(admitted) >= 3:
            ba_reproj = self._run_sparse_ba(
                poses_w2c,
                images,
                track_bank,
                admitted,
                anchor_view=s0,
                scale_ref_view=s1,
                steps=45,
                max_rad=10.0 * ext,
                field=local_field,
                local_slot_map=local_slot_map,
                tape=tape,
            )
            if build_field_out:
                self._quick_witnessed_warmup(
                    local_field,
                    images,
                    sorted(admitted),
                    steps=min(48, 4 * len(admitted)),
                    use_half=True,
                    anchor_slot=local_slot_map[s0],
                    local_slot_map=local_slot_map,
                    profile=profile,
                )
                for vid in admitted:
                    poses_w2c[vid] = local_field.view_pose_w2c(local_slot_map[vid]).detach()

        for u in pending:
            local_field.view_admitted[local_slot_map[u]] = False
            per_view_status.append(
                {
                    "view_idx": u,
                    "name": images.items[u].name,
                    "status": "rejected_unaligned",
                    "loss": None,
                    "alpha_cov": 0.0,
                }
            )
        per_view_status.sort(key=lambda r: r["view_idx"])

        out = {
            "poses_w2c": poses_w2c,
            "track_bank": track_bank,
            "admitted_views": sorted(admitted),
            "rejected_views": sorted(pending),
            "seed_pair": (s0, s1),
            "ext": ext,
            "cal": cal,
            "reserve_events": reserve_events,
            "loop_closures": loop_closures,
            "ba_reproj": ba_reproj,
            "per_view_status": per_view_status,
            "field": local_field if build_field_out else None,
            "tape": tape if build_field_out else None,
        }
        if not build_field_out:
            del local_field
        return out

    def align_from_precomputed(
        self,
        images,
        encoder: JSTPSensoryEncoder,
        sensory_stats: dict[str, float],
        encoded: list[EncodedView],
        edges: dict[tuple[int, int], _PairEdge],
        *,
        profile: AutoComputeProfile | None = None,
    ) -> tuple[JSTPLatentGaussianField, JSTPSensoryEncoder, SceneScaleCalibration, BeatTape, AlignmentReport]:
        """Align a single Local World from already-encoded views & visual edges."""
        res = self._align_subset_internal(
            images,
            encoded,
            edges,
            list(range(len(images))),
            sensory_stats=sensory_stats,
            max_gaussians_local=self.cfg.max_gaussians,
            build_field_out=True,
            profile=profile,
        )
        report = AlignmentReport(
            admitted_views=res["admitted_views"],
            rejected_views=res["rejected_views"],
            reserve_events=res["reserve_events"],
            loop_closures=res["loop_closures"],
            num_tracks=len(res["track_bank"]),
            seed_pair=res["seed_pair"],
            sensory_stats=sensory_stats,
            per_view_status=res["per_view_status"],
            ba_median_reproj_norm=round(res["ba_reproj"], 5),
            num_local_worlds=1,
        )
        return res["field"], encoder, res["cal"], res["tape"], report

    def align_and_initialize(
        self, images
    ) -> tuple[JSTPLatentGaussianField, JSTPSensoryEncoder, SceneScaleCalibration, BeatTape, AlignmentReport]:
        """Run full zero-COLMAP JSTP alignment on a single Local World."""
        dev = images.device
        v = len(images)
        profile = compute_auto_profile(
            dev,
            cfg=self.cfg,
            num_views=v,
            width=images.width,
            height=images.height,
            has_gsplat=_gsplat_available(dev),
        )
        configure_torch_backends(profile)
        encoder = JSTPSensoryEncoder(feat_dim=self.cfg.feat_dim, ema_decay=self.cfg.jepa_ema).to(dev)
        sensory_stats = encoder.fit_self_supervised(
            images,
            steps=self.cfg.sensory_steps,
            batch_size=self.cfg.sensory_batch,
            lr=self.cfg.sensory_lr,
            warp_max_deg=self.cfg.warp_max_deg,
            seed=self.cfg.seed,
            profile=profile,
        )
        compact = self.cfg.compact_encoded_views or (v > 32)
        encoded = encoder.encode_images(
            images, max_keypoints=min(640, max(256, images.width * 2)), compact=compact, profile=profile
        )
        edges = self._build_sparse_edges(images, encoded, profile=profile)
        return self.align_from_precomputed(images, encoder, sensory_stats, encoded, edges, profile=profile)


def _atomic_torch_save(payload, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _opt_cpu(t: Tensor | None) -> Tensor | None:
    return None if t is None else t.detach().cpu()


def _serialize_encoded_views(encoded: list[EncodedView]) -> list[dict]:
    return [
        {
            "feat4": _opt_cpu(ev.feat4),
            "feat2": _opt_cpu(ev.feat2),
            "scope4": _opt_cpu(ev.scope4),
            "desc": ev.desc.detach().cpu(),
            "kpts_xy": ev.kpts_xy.detach().cpu(),
            "kpts_feat": ev.kpts_feat.detach().cpu(),
            "kpts_scope": ev.kpts_scope.detach().cpu(),
            "kpts_xy_lo": _opt_cpu(ev.kpts_xy_lo),
            "kpts_feat_lo": _opt_cpu(ev.kpts_feat_lo),
            "kpts_scope_lo": _opt_cpu(ev.kpts_scope_lo),
        }
        for ev in encoded
    ]


def _deserialize_encoded_views(items: list[dict], *, dev: torch.device, compact: bool) -> list[EncodedView]:
    map_dev = torch.device("cpu") if compact else dev
    out: list[EncodedView] = []
    for d in items:
        out.append(
            EncodedView(
                feat4=None if d["feat4"] is None else d["feat4"].to(dev),
                feat2=None if d["feat2"] is None else d["feat2"].to(dev),
                scope4=None if d["scope4"] is None else d["scope4"].to(dev),
                desc=d["desc"].to(dev),
                kpts_xy=d["kpts_xy"].to(map_dev),
                kpts_feat=d["kpts_feat"].to(map_dev),
                kpts_scope=d["kpts_scope"].to(map_dev),
                kpts_xy_lo=None if d["kpts_xy_lo"] is None else d["kpts_xy_lo"].to(map_dev),
                kpts_feat_lo=None if d["kpts_feat_lo"] is None else d["kpts_feat_lo"].to(map_dev),
                kpts_scope_lo=None if d["kpts_scope_lo"] is None else d["kpts_scope_lo"].to(map_dev),
            )
        )
    return out


def _serialize_edges(edges: dict[tuple[int, int], _PairEdge]) -> dict[tuple[int, int], dict]:
    return {
        key: {
            "i": e.i,
            "j": e.j,
            "pts_i_px": e.pts_i_px.detach().cpu(),
            "pts_j_px": e.pts_j_px.detach().cpu(),
            "pts_i_norm": e.pts_i_norm.detach().cpu(),
            "pts_j_norm": e.pts_j_norm.detach().cpu(),
            "weights": e.weights.detach().cpu(),
            "beams": [
                {
                    "T_21": b.T_21.detach().cpu(),
                    "inlier_mask": b.inlier_mask.detach().cpu(),
                    "inliers": b.inliers,
                    "score": b.score,
                    "parallax_deg": b.parallax_deg,
                }
                for b in e.beams
            ],
        }
        for key, e in edges.items()
    }


def _deserialize_edges(raw: dict[tuple[int, int], dict], *, store_dev: torch.device) -> dict[tuple[int, int], _PairEdge]:
    out: dict[tuple[int, int], _PairEdge] = {}
    for key, e in raw.items():
        beams = [
            RelativePoseBeam(
                T_21=b["T_21"].to(store_dev),
                inlier_mask=b["inlier_mask"].to(store_dev),
                inliers=int(b["inliers"]),
                score=float(b["score"]),
                parallax_deg=float(b["parallax_deg"]),
            )
            for b in e["beams"]
        ]
        out[key] = _PairEdge(
            i=int(e["i"]),
            j=int(e["j"]),
            pts_i_px=e["pts_i_px"].to(store_dev),
            pts_j_px=e["pts_j_px"].to(store_dev),
            pts_i_norm=e["pts_i_norm"].to(store_dev),
            pts_j_norm=e["pts_j_norm"].to(store_dev),
            weights=e["weights"].to(store_dev),
            beams=beams,
        )
    return out


class HierarchicalWorldAligner:
    """Scalable JSTP aligner supporting thousands of views via Local World decomposition + 7-DoF Sim(3) Pose Graph."""

    def __init__(self, cfg: JSTP3DGSConfig):
        self.cfg = cfg
        self.local_aligner = LocalWorldAligner(cfg)

    def align_and_initialize(
        self,
        images,
        *,
        encoder: JSTPSensoryEncoder | None = None,
        sensory_stats: dict[str, float] | None = None,
        encoded: list[EncodedView] | None = None,
        checkpoint_dir: Path | str | None = None,
    ) -> tuple[JSTPLatentGaussianField, JSTPSensoryEncoder, SceneScaleCalibration, BeatTape, AlignmentReport]:
        dev = images.device
        v = len(images)
        ckpt_root = Path(checkpoint_dir) if checkpoint_dir is not None else None
        compact = self.cfg.compact_encoded_views or (v > 32)
        store_dev = torch.device("cpu") if v > 32 else dev
        image_names = [
            images.get_meta(i).name if hasattr(images, "get_meta") else images.items[i].name
            for i in range(v)
        ]

        edges: dict[tuple[int, int], _PairEdge] | None = None
        stage1_ckpt = (ckpt_root / "stage1_sensory" / "state.pt") if (ckpt_root is not None) else None
        if (
            self.cfg.resume
            and stage1_ckpt is not None
            and stage1_ckpt.is_file()
            and encoder is None
            and encoded is None
        ):
            try:
                s1 = torch.load(stage1_ckpt, map_location="cpu", weights_only=False)
                if (
                    s1.get("num_views") == v
                    and s1.get("resolution") == [images.width, images.height]
                    and s1.get("feat_dim") == self.cfg.feat_dim
                    and s1.get("image_names") == image_names
                ):
                    encoder = JSTPSensoryEncoder(feat_dim=self.cfg.feat_dim, ema_decay=self.cfg.jepa_ema).to(dev)
                    encoder.load_state_dict({k: val.to(dev) for k, val in s1["encoder_state"].items()})
                    sensory_stats = dict(s1["sensory_stats"])
                    encoded = _deserialize_encoded_views(s1["encoded"], dev=dev, compact=compact)
                    edges = _deserialize_edges(s1["edges"], store_dev=store_dev)
                    print(
                        f"[Stage 1/3 Sensory] resumed from {stage1_ckpt.name} "
                        f"({v} views | {len(edges)} pairs)",
                        flush=True,
                    )
            except Exception:
                encoder = None
                encoded = None
                edges = None

        if encoder is None or sensory_stats is None or encoded is None or edges is None:
            t_s1 = perf_counter()
            profile = compute_auto_profile(
                dev,
                cfg=self.cfg,
                num_views=v,
                width=images.width,
                height=images.height,
                has_gsplat=_gsplat_available(dev),
            )
            configure_torch_backends(profile)
            if encoder is None or sensory_stats is None:
                encoder = JSTPSensoryEncoder(feat_dim=self.cfg.feat_dim, ema_decay=self.cfg.jepa_ema).to(dev)
                sensory_stats = encoder.fit_self_supervised(
                    images,
                    steps=self.cfg.sensory_steps,
                    batch_size=self.cfg.sensory_batch,
                    lr=self.cfg.sensory_lr,
                    warp_max_deg=self.cfg.warp_max_deg,
                    seed=self.cfg.seed,
                    profile=profile,
                )

            if encoded is None:
                encoded = encoder.encode_images(
                    images, max_keypoints=min(640, max(256, images.width * 2)), compact=compact, profile=profile
                )

            edges = self.local_aligner._build_sparse_edges(images, encoded, profile=profile)
            dt_s1 = perf_counter() - t_s1
            print(
                f"[Stage 1/3 Sensory] encoded {v} views | matched {len(edges)} pairs ({dt_s1:.1f}s)",
                flush=True,
            )
            if self.cfg.resume and stage1_ckpt is not None:
                _atomic_torch_save(
                    {
                        "num_views": v,
                        "resolution": [images.width, images.height],
                        "feat_dim": self.cfg.feat_dim,
                        "image_names": image_names,
                        "encoder_state": {k: val.detach().cpu() for k, val in encoder.state_dict().items()},
                        "sensory_stats": dict(sensory_stats),
                        "encoded": _serialize_encoded_views(encoded),
                        "edges": _serialize_edges(edges),
                    },
                    stage1_ckpt,
                )
        else:
            profile = compute_auto_profile(
                dev,
                cfg=self.cfg,
                num_views=v,
                width=images.width,
                height=images.height,
                has_gsplat=_gsplat_available(dev),
            )
            configure_torch_backends(profile)

        if v <= self.cfg.local_world_size:
            return self.local_aligner.align_from_precomputed(
                images, encoder, sensory_stats, encoded, edges, profile=profile
            )

        world_subsets = partition_view_graph_into_worlds(
            v, edges, world_size=self.cfg.local_world_size, overlap=self.cfg.local_world_overlap
        )
        if len(world_subsets) <= 1:
            return self.local_aligner.align_from_precomputed(
                images, encoder, sensory_stats, encoded, edges, profile=profile
            )

        world_results: list[dict] = []
        worlds_dir = (ckpt_root / "stage2_alignment" / "worlds") if (ckpt_root is not None) else None
        n_worlds = len(world_subsets)
        for wi, subset in enumerate(world_subsets):
            w_ckpt = (worlds_dir / f"world_{wi:03d}.pt") if worlds_dir is not None else None
            w_res: dict | None = None
            if self.cfg.resume and w_ckpt is not None and w_ckpt.is_file():
                try:
                    wd = torch.load(w_ckpt, map_location="cpu", weights_only=False)
                    if wd.get("subset") == list(subset):
                        tb = TrackBank()
                        for xyz_c, feat_c, obs_c in wd["tracks"]:
                            tb.add_track(
                                _Track(
                                    xyz=xyz_c.to(dev),
                                    feat=feat_c.to(dev),
                                    obs={int(kv): pxc.to(dev) for kv, pxc in obs_c.items()},
                                )
                            )
                        w_res = {
                            "poses_w2c": {int(kv): tv.to(dev) for kv, tv in wd["poses_w2c"].items()},
                            "track_bank": tb,
                            "admitted_views": list(wd["admitted_views"]),
                            "rejected_views": list(wd["rejected_views"]),
                            "seed_pair": tuple(wd["seed_pair"]),
                            "reserve_events": int(wd["reserve_events"]),
                            "loop_closures": int(wd["loop_closures"]),
                            "per_view_status": list(wd["per_view_status"]),
                        }
                        print(
                            f"[Stage 2/3 World {wi + 1}/{n_worlds}] resumed "
                            f"({len(w_res['admitted_views'])}/{len(subset)} views)",
                            flush=True,
                        )
                except Exception:
                    w_res = None

            if w_res is None:
                t_w = perf_counter()
                w_res = self.local_aligner._align_subset_internal(
                    images,
                    encoded,
                    edges,
                    subset,
                    sensory_stats=sensory_stats,
                    max_gaussians_local=min(6000, self.cfg.max_gaussians),
                    build_field_out=False,
                    profile=profile,
                )
                dt_w = perf_counter() - t_w
                print(
                    f"[Stage 2/3 World {wi + 1}/{n_worlds}] aligned "
                    f"{len(w_res['admitted_views'])}/{len(subset)} views | "
                    f"reproj={w_res['ba_reproj']:.4f} ({dt_w:.1f}s)",
                    flush=True,
                )
                if self.cfg.resume and w_ckpt is not None:
                    tb_w: TrackBank = w_res["track_bank"]
                    tracks_ser = [
                        (
                            tr.xyz.detach().cpu(),
                            tr.feat.detach().cpu(),
                            {int(kv): px.detach().cpu() for kv, px in tr.obs.items()},
                        )
                        for tr in tb_w.tracks
                        if tr is not None
                    ]
                    _atomic_torch_save(
                        {
                            "subset": list(subset),
                            "poses_w2c": {int(kv): tv.detach().cpu() for kv, tv in w_res["poses_w2c"].items()},
                            "tracks": tracks_ser,
                            "admitted_views": list(w_res["admitted_views"]),
                            "rejected_views": list(w_res["rejected_views"]),
                            "seed_pair": tuple(w_res["seed_pair"]),
                            "reserve_events": int(w_res["reserve_events"]),
                            "loop_closures": int(w_res["loop_closures"]),
                            "per_view_status": list(w_res["per_view_status"]),
                        },
                        w_ckpt,
                    )
            world_results.append(w_res)

        # Pick largest admitted Local World as anchor_world
        anchor_w = max(range(len(world_results)), key=lambda wi: len(world_results[wi]["admitted_views"]))

        # Build Sim(3) bridge edges via inverted view->worlds index across pairs sharing >= 2 admitted views
        view_to_worlds: dict[int, list[int]] = {}
        for wi, wr in enumerate(world_results):
            for vid in wr["poses_w2c"]:
                view_to_worlds.setdefault(vid, []).append(wi)
        pair_common: dict[tuple[int, int], list[int]] = {}
        for vid in sorted(view_to_worlds):
            w_list = view_to_worlds[vid]
            for ia in range(len(w_list)):
                wa = w_list[ia]
                for ib in range(ia + 1, len(w_list)):
                    pair_common.setdefault((wa, w_list[ib]), []).append(vid)

        bridge_edges: list[tuple[int, int, float, Tensor, Tensor, float]] = []
        for (wa, wb) in sorted(pair_common):
            common_views = pair_common[(wa, wb)]
            if len(common_views) < 2:
                continue
            poses_a = world_results[wa]["poses_w2c"]
            tb_a: TrackBank = world_results[wa]["track_bank"]
            poses_b = world_results[wb]["poses_w2c"]
            tb_b: TrackBank = world_results[wb]["track_bank"]

            # Collect shared 3D tracks matched across overlapping views with tight px + feature check
            pts_b_sh: list[Tensor] = []
            pts_a_sh: list[Tensor] = []
            px_thr = max(1.5, 0.008 * float(images.width))
            for cv in common_views[:8]:
                tids_a, pxs_a, xyz_a = tb_a.get_view_obs(cv, device=dev)
                tids_b, pxs_b, xyz_b = tb_b.get_view_obs(cv, device=dev)
                if not tids_a or not tids_b or pxs_a is None or pxs_b is None or xyz_a is None or xyz_b is None:
                    continue
                dists = torch.cdist(pxs_b, pxs_a)
                md, mi = dists.min(dim=-1)
                feat_a = torch.stack([torch.as_tensor(tb_a.tracks[t].feat, device=dev, dtype=torch.float32) for t in tids_a], dim=0)
                feat_b = torch.stack([torch.as_tensor(tb_b.tracks[t].feat, device=dev, dtype=torch.float32) for t in tids_b], dim=0)
                feat_a = feat_a / feat_a.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                feat_b = feat_b / feat_b.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                cos = (feat_b * feat_a[mi]).sum(dim=-1)
                hit = (md < px_thr) & (cos > 0.80)
                if hit.any():
                    pts_b_sh.append(xyz_b[hit])
                    pts_a_sh.append(xyz_a[mi[hit]])

            st_b = torch.cat(pts_b_sh, dim=0) if pts_b_sh else None
            st_a = torch.cat(pts_a_sh, dim=0) if pts_a_sh else None
            try:
                s_ab, R_ab, t_ab, n_inl = estimate_sim3_from_poses(
                    poses_b, poses_a, shared_tracks_src=st_b, shared_tracks_dst=st_a, seed=self.cfg.seed
                )
                bridge_edges.append((wa, wb, s_ab, R_ab, t_ab, float(n_inl)))
            except ValueError:
                continue

        global_sim3 = optimize_sim3_pose_graph(
            len(world_results), bridge_edges, anchor_world=anchor_w, steps=80, lr=0.03
        )

        # Find worlds connected to anchor_w
        conn_adj: dict[int, set[int]] = {w: set() for w in range(len(world_results))}
        for wa, wb, *_ in bridge_edges:
            conn_adj[wa].add(wb)
            conn_adj[wb].add(wa)
        connected = {anchor_w}
        q_c = [anchor_w]
        while q_c:
            c = q_c.pop(0)
            for nb in conn_adj[c]:
                if nb not in connected:
                    connected.add(nb)
                    q_c.append(nb)

        # Transform connected worlds' poses & tracks into global anchor frame
        pose_candidates: dict[int, list[Tensor]] = {}
        global_tracks = TrackBank()
        total_reserve = 0
        total_loops = 0
        best_status: dict[int, dict] = {}

        for wi in sorted(connected):
            wr = world_results[wi]
            total_reserve += wr["reserve_events"]
            total_loops += wr["loop_closures"]
            sw, Rw, tw = global_sim3[wi]
            for vid, T_loc in wr["poses_w2c"].items():
                T_g = apply_sim3_to_pose_w2c(T_loc, sw, Rw, tw)
                pose_candidates.setdefault(vid, []).append(T_g)
            for rec in wr["per_view_status"]:
                vid = rec["view_idx"]
                if vid not in best_status or (
                    str(rec["status"]).startswith("admitted")
                    and not str(best_status[vid]["status"]).startswith("admitted")
                ):
                    best_status[vid] = rec

            tb_w: TrackBank = wr["track_bank"]
            active_trs = [tr for tr in tb_w.tracks if tr is not None]
            if active_trs:
                xyz_g_all = apply_sim3_to_points(
                    torch.stack([tr.xyz for tr in active_trs], dim=0).to(dev), sw, Rw, tw
                )
                for idx_tr, tr in enumerate(active_trs):
                    global_tracks.add_track(
                        _Track(xyz=xyz_g_all[idx_tr].detach(), feat=tr.feat.detach(), obs=dict(tr.obs))
                    )

        # Fuse overlapping pose candidates per view via SVD rotation averaging + median/mean center
        global_poses: dict[int, Tensor] = {}
        for vid, cand_list in pose_candidates.items():
            if len(cand_list) == 1:
                global_poses[vid] = cand_list[0].detach()
            else:
                R_sum = torch.zeros((3, 3), device=dev, dtype=torch.float32)
                c_list = []
                for Tc in cand_list:
                    R_sum = R_sum + Tc[:3, :3].float()
                    c_list.append(-(Tc[:3, :3].t() @ Tc[:3, 3]).float())
                U, _, Vh = torch.linalg.svd(R_sum)
                det_s = 1.0 if float(torch.linalg.det(U @ Vh).item()) >= 0.0 else -1.0
                D = torch.diag(torch.tensor([1.0, 1.0, det_s], device=dev, dtype=torch.float32))
                R_avg = U @ D @ Vh
                c_avg = torch.stack(c_list, dim=0).mean(dim=0)
                t_avg = -(R_avg @ c_avg)
                global_poses[vid] = se3_from_rt(R_avg, t_avg).detach()

        admitted_sorted = sorted(global_poses.keys())
        admitted_set = set(admitted_sorted)
        anchor_v0, anchor_v1 = world_results[anchor_w]["seed_pair"]

        # Re-normalize canonical global world scale via SceneScaleCalibration
        _, all_xyz_g, _ = global_tracks.all_active(device=dev)
        cam_centers = torch.stack(
            [-(global_poses[vid][:3, :3].t() @ global_poses[vid][:3, 3]) for vid in admitted_sorted], dim=0
        )
        cal = SceneScaleCalibration().to(dev)
        center, base_u = cal.fit_from_seed(cam_centers, all_xyz_g)
        for vid in admitted_sorted:
            Tg = global_poses[vid]
            Rg = Tg[:3, :3]
            tg = (Tg[:3, 3] + Rg @ center) / base_u
            global_poses[vid] = se3_from_rt(Rg, tg)
        for tr in global_tracks.tracks:
            if tr is not None:
                tr.xyz = ((tr.xyz - center) / base_u).detach()

        ext = max(1.0, float(cal.extent_unit.item()) / base_u)
        meta_anc = images.get_meta(anchor_v0) if hasattr(images, "get_meta") else images.items[anchor_v0]
        if len(admitted_sorted) >= 2:
            axes = F.normalize(
                torch.stack([global_poses[vid][:3, 2].float() for vid in admitted_sorted], dim=0),
                dim=-1,
            )
            min_dot = float((axes @ axes.t()).min().item())
        else:
            min_dot = 1.0
        do_focal_ba = (
            getattr(meta_anc, "focal_source", "default") == "default"
            and len(admitted_sorted) >= 12
            and min_dot <= 0.707
        )
        f_scale_box: list[float] = []
        ba_reproj = self.local_aligner._run_sparse_ba(
            global_poses,
            images,
            global_tracks,
            admitted_set,
            anchor_view=anchor_v0,
            scale_ref_view=anchor_v1,
            steps=60 if do_focal_ba else 45,
            max_rad=12.0 * ext,
            optimize_focal=do_focal_ba,
            focal_scale_out=f_scale_box,
        )
        fx_base = float(images.items[anchor_v0].fx_init)
        f_scale = float(f_scale_box[0]) if (do_focal_ba and f_scale_box) else 1.0
        calibrated_focal = fx_base * f_scale
        if do_focal_ba:
            print(
                f"[Stage 2/3 GlobalBA] focal self-calibration: {fx_base:.1f} -> {calibrated_focal:.1f} px "
                f"(scale={f_scale:.4f}, reproj={ba_reproj:.5f})",
                flush=True,
            )

        # Build unified global JSTPLatentGaussianField from refined tracks
        tr_tids_all, tr_xyz_fin, _ = global_tracks.all_active(device=dev)
        if tr_xyz_fin.size(0) == 0:
            tr_xyz_fin = torch.zeros((64, 3), device=dev, dtype=torch.float32)
            tr_active_ids = []
        else:
            # Sub-sample initial track Gaussians if track bank is huge so consolidation ADC controls growth
            n_blk_est = (
                self.cfg.num_spatial_blocks
                if self.cfg.num_spatial_blocks > 0
                else max(1, math.ceil(self.cfg.max_gaussians / max(1, self.cfg.block_max_gaussians)))
            )
            seed_cap = min(131_072, max(16_384, n_blk_est * 16_384))
            max_seed_g = min(
                self.cfg.max_gaussians // 2 if self.cfg.max_gaussians >= 128 else self.cfg.max_gaussians,
                seed_cap,
            )
            if tr_xyz_fin.size(0) > max_seed_g:
                stride_g = max(1, tr_xyz_fin.size(0) // max_seed_g)
                tr_xyz_fin = tr_xyz_fin[::stride_g][:max_seed_g]
                tr_active_ids = tr_tids_all[::stride_g][:max_seed_g]
            else:
                tr_active_ids = tr_tids_all

        # Group color samples by view_id so StreamingImageStore decodes each view at most once
        seed_cols = torch.full((tr_xyz_fin.size(0), 3), 0.5, device=dev, dtype=torch.float32)
        if tr_active_ids:
            by_view: dict[int, list[tuple[int, Tensor]]] = {}
            for out_idx, tid in enumerate(tr_active_ids):
                tr = global_tracks.tracks[tid]
                if tr is not None and tr.obs:
                    v_obs = next(iter(tr.obs.keys()))
                    by_view.setdefault(v_obs, []).append((out_idx, tr.obs[v_obs]))
            for v_obs, reqs in by_view.items():
                img_v = images.items[v_obs].rgb
                pxs = torch.stack([px for _, px in reqs], dim=0).to(dev)
                cols = _sample_rgb_at_px(img_v, pxs)
                out_indices = torch.tensor([oid for oid, _ in reqs], device=dev, dtype=torch.long)
                seed_cols[out_indices] = cols

        gen_cpu = torch.Generator(device="cpu").manual_seed(self.cfg.seed)
        n_shell = min(192, max(64, self.cfg.max_gaussians // 16))
        shell_xyz = (torch.randn((n_shell, 3), generator=gen_cpu) * (0.75 * ext)).to(dev)
        shell_col = seed_cols.mean(dim=0, keepdim=True).expand(n_shell, 3)

        all_means = torch.cat((tr_xyz_fin, shell_xyz), dim=0)
        all_cols = torch.cat((seed_cols, shell_col), dim=0)
        n_all = all_means.size(0)
        init_quats = torch.zeros((n_all, 4), device=dev, dtype=torch.float32)
        init_quats[:, 0] = 1.0
        init_scales = estimate_scales_spatial_hash(all_means, ext)
        init_op = torch.cat(
            (torch.full((n_all - n_shell, 1), 0.3, device=dev), torch.full((n_shell, 1), -1.2, device=dev)),
            dim=0,
        )

        field = JSTPLatentGaussianField(
            means=all_means,
            quats=init_quats,
            log_scales=init_scales,
            opacity_logits=init_op,
            sh_dc=_rgb_to_sh_dc(all_cols),
            num_views=v,
            init_focal=calibrated_focal,
            sh_degree=self.cfg.sh_degree,
            addr_dim=self.cfg.addr_dim,
            spec_dim=self.cfg.spec_dim,
            omega_rank=self.cfg.omega_rank,
            num_experts=self.cfg.num_experts,
            top_k_experts=self.cfg.top_k_experts,
            use_exposure=self.cfg.use_exposure,
            use_transient_mask=self.cfg.use_transient_mask,
            use_sparse_delta=self.cfg.use_sparse_delta,
            seed=self.cfg.seed,
        ).to(dev)

        tape = BeatTape()
        rejected = []
        per_view_status: list[dict] = []
        dummy_rgb = torch.zeros((0, 0, 3), dtype=torch.float32)
        for vid in range(v):
            v_name = images.get_meta(vid).name if hasattr(images, "get_meta") else images.items[vid].name
            if vid in global_poses:
                field.set_view_pose_w2c(vid, global_poses[vid], admitted=True)
                rgb_q = images.items[vid].rgb_quarter if v <= 64 else dummy_rgb
                tape.append(vid, v_name, rgb_q, global_poses[vid], encoded[vid].desc)
                per_view_status.append(
                    best_status.get(
                        vid,
                        {"view_idx": vid, "name": v_name, "status": "admitted", "loss": 0.0, "alpha_cov": 1.0},
                    )
                )
            else:
                field.view_admitted[vid] = False
                rejected.append(vid)
                per_view_status.append(
                    {"view_idx": vid, "name": v_name, "status": "rejected_unaligned", "loss": None, "alpha_cov": 0.0}
                )

        report = AlignmentReport(
            admitted_views=admitted_sorted,
            rejected_views=rejected,
            reserve_events=total_reserve,
            loop_closures=total_loops,
            num_tracks=len(global_tracks),
            seed_pair=(anchor_v0, anchor_v1),
            sensory_stats=sensory_stats,
            per_view_status=per_view_status,
            ba_median_reproj_norm=round(ba_reproj, 5),
            num_local_worlds=len(world_results),
        )
        return field, encoder, cal, tape, report
