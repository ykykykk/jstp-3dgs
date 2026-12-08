"""Stage 1 sparse matching & Stage 2 single-world incremental PnP + local LM BA."""
from __future__ import annotations

import gc
import math
from time import perf_counter
from typing import Callable

import torch
from torch import Tensor
from torch.nn import functional as F

from ..config import JSTP3DGSConfig
from ..core.geometry import (
    RelativePoseBeam,
    estimate_essential_beams,
    estimate_pnp_beams,
    estimate_scales_spatial_hash,
    pixel_to_norm,
    se3_from_rt,
    se3_invert,
    triangulate_points,
)
from ..core.hardware import AutoComputeProfile
from ..core.jstp_priors import SceneScaleCalibration
from .ba_lm import lm_bundle_adjustment, lm_refine_pose_single
from .features import (
    ViewFeatures,
    build_scene_bow_tfidf_sim,
    decompose_essential_from_F,
    estimate_focal_from_fundamental_edges,
    estimate_fundamental_ransac,
    estimate_homography_inlier_ratio,
    estimate_pure_rotation_ransac,
    match_rootsift_pairs_gpu,
)
from .tracks import (
    TrackBank,
    _PairEdge,
    _Track,
    _rgb_to_sh_dc,
    _sample_rgb_at_px,
    _trim_linux_heap,
    clean_sparse_point_cloud,
    export_track_anchors,
    fuse_cross_world_edges,
    retriangulate_tracks,
)


def _K_from_focal(cx: float, cy: float, fx_px: float, device: torch.device) -> Tensor:
    return torch.tensor([[fx_px, 0.0, cx], [0.0, fx_px, cy], [0.0, 0.0, 1.0]], device=device, dtype=torch.float32)


def _focal_for_view(images, vid: int, override_focal_px: float | None, device: torch.device) -> Tensor:
    meta = images.get_meta(vid) if hasattr(images, "get_meta") else images.items[vid]
    if override_focal_px is not None:
        return _K_from_focal(float(meta.cx), float(meta.cy), float(override_focal_px), device)
    return images.get_K(vid, "full", device) if hasattr(images, "get_K") else images.items[vid].K(1.0, device)


def _solve_pnp_with_lm_refine(
    pts3d_t: Tensor | None,
    pts2d_t: Tensor | None,
    wt: Tensor | None,
    Ku: Tensor,
    eff_f: float,
    *,
    pnp_thresh_px: float,
    max_med_reproj_px: float,
    min_pnp_inl: int,
    beam_width: int,
    pnp_iters: int,
    seed: int,
    retry_mode: bool = False,
) -> tuple[str, Tensor, float, int, int] | None:
    """Solve camera pose via multi-beam PnP RANSAC followed by two-pass 6-DoF LM refinement."""
    if pts3d_t is None or pts2d_t is None or wt is None or pts3d_t.size(0) < 6:
        return None
    pnp_thr_norm = pnp_thresh_px / max(20.0, eff_f)
    pts2d_n = pixel_to_norm(pts2d_t, Ku)
    pnp_beams = estimate_pnp_beams(
        pts3d_t, pts2d_n, wt, beam_width=beam_width, iters=pnp_iters, thresh=pnp_thr_norm, min_inliers=min_pnp_inl, seed=seed
    )
    if not pnp_beams:
        return None

    b0 = pnp_beams[0]
    T_ref = lm_refine_pose_single(
        b0.T_w2c, pts3d_t[b0.inlier_mask], pts2d_n[b0.inlier_mask], wt[b0.inlier_mask], huber_delta=0.5 * pnp_thr_norm, max_iters=12
    )
    pc = pts3d_t @ T_ref[:3, :3].t() + T_ref[:3, 3]
    zc = pc[:, 2]
    inl_fin = (zc > 0.05) & ((pc[:, :2] / zc.clamp_min(0.05).unsqueeze(-1) - pts2d_n).norm(dim=-1) < pnp_thr_norm)
    if int(inl_fin.sum().item()) < min_pnp_inl:
        return None

    T_ref = lm_refine_pose_single(
        T_ref, pts3d_t[inl_fin], pts2d_n[inl_fin], wt[inl_fin], huber_delta=0.4 * pnp_thr_norm, max_iters=10
    )
    pc2 = pts3d_t @ T_ref[:3, :3].t() + T_ref[:3, 3]
    zc2 = pc2[:, 2]
    reproj_n2 = (pc2[:, :2] / zc2.clamp_min(0.05).unsqueeze(-1) - pts2d_n).norm(dim=-1)
    inl_fin2 = (zc2 > 0.05) & (reproj_n2 < pnp_thr_norm)
    n_inl2 = int(inl_fin2.sum().item())
    if n_inl2 < min_pnp_inl or (float(n_inl2) / float(max(1, pts3d_t.size(0))) < 0.25 and n_inl2 < 24):
        return None

    med_px = float(reproj_n2[inl_fin2].median().item()) * eff_f
    if med_px > max_med_reproj_px:
        return None
    ambiguous = (not retry_mode) and len(pnp_beams) >= 2 and pnp_beams[1].inliers >= max(min_pnp_inl, int(0.85 * n_inl2))
    return ("reserve" if ambiguous else "ready"), T_ref, med_px, n_inl2, len(pnp_beams)


def _default_build_field(
    cfg: JSTP3DGSConfig,
    *,
    means: Tensor,
    quats: Tensor,
    log_scales: Tensor,
    opacity_logits: Tensor,
    sh_dc: Tensor,
    num_views: int,
    init_focal: float,
    k1: float,
    k2: float,
    poses_w2c: dict[int, Tensor],
    dev: torch.device,
):
    """Build seed ExplicitGaussianField initialized from Stage 2 SfM tracks & poses."""
    from ..field import ExplicitGaussianField

    field = ExplicitGaussianField(
        means=means,
        quats=quats,
        log_scales=log_scales,
        opacity_logits=opacity_logits,
        sh_dc=sh_dc,
        num_views=num_views,
        init_focal=init_focal,
        sh_degree=cfg.sh_degree,
        use_exposure=cfg.use_exposure,
        k1=k1,
        k2=k2,
    ).to(dev)
    for vid in range(num_views):
        if vid in poses_w2c:
            field.set_view_pose_w2c(vid, poses_w2c[vid], admitted=True)
        else:
            field.view_admitted[vid] = False
    return field


class _LocalWorldMixin:
    """Mixin implementing Stage 1 F-verified pair graph + single-world incremental PnP/BA & seed field init."""

    def _build_sparse_edges(
        self,
        images,
        feats: list[ViewFeatures],
        *,
        profile: AutoComputeProfile | None = None,
    ) -> dict[tuple[int, int], _PairEdge]:
        v = len(images)
        dev = images.device
        w, h = images.width, images.height
        store_dev = torch.device("cpu") if v > 32 else dev
        tiny_synth = max(w, h) < 160
        any_patch = any(not vf.is_rootsift for vf in feats)

        descs = F.normalize(torch.stack([vf.global_desc.float().to(dev) for vf in feats], dim=0), dim=-1)
        pairs: set[tuple[int, int]] = set()
        ts_pos: dict[int, int] = {i: i for i in range(v)}

        if v <= 20:
            for i in range(v):
                for j in range(i + 1, v):
                    pairs.add((i, j))
        else:
            metas = [images.get_meta(i) if hasattr(images, "get_meta") else images.items[i] for i in range(v)]
            ts_order = [m.index for m in sorted(metas, key=lambda m: (m.exif_timestamp, m.name))]
            ts_pos = {vid: pos for pos, vid in enumerate(ts_order)}
            for pos, vi in enumerate(ts_order):
                for step in (1, 2, 3, 5, 8, 12):
                    vj = ts_order[(pos + step) % len(ts_order)]
                    if vj != vi:
                        pairs.add((vi, vj) if vi < vj else (vj, vi))

            pos_t = torch.tensor([ts_pos[i] for i in range(v)], device=dev, dtype=torch.long)
            diff_pos = (pos_t.unsqueeze(1) - pos_t.unsqueeze(0)).abs()
            nonlocal_ban = (torch.minimum(diff_pos, int(v) - diff_pos) <= 12) if v > 28 else torch.eye(v, dtype=torch.bool, device=dev)

            sim_bow = build_scene_bow_tfidf_sim([vf.kpts_desc for vf in feats], dev, num_words=1024, seed=self.cfg.seed)
            if sim_bow is not None:
                sim_bow = sim_bow.masked_fill(nonlocal_ban, -1e9)
                k_bow = min(int((sim_bow > -1e8).sum(dim=-1).min().item()), max(16, int(self.cfg.top_k_neighbors)))
                if k_bow > 0:
                    for i, nbrs in enumerate(torch.topk(sim_bow, k=k_bow, dim=-1).indices.tolist()):
                        for j in nbrs:
                            if j != i:
                                pairs.add((i, j) if i < j else (j, i))

            k_glob_req = max(8, int(self.cfg.top_k_neighbors) // 2) if sim_bow is not None else min(v - 1, int(self.cfg.top_k_neighbors))
            descs_t = descs.t()
            for c0 in range(0, v, 512):
                c1 = min(v, c0 + 512)
                sim_c = (descs[c0:c1] @ descs_t).masked_fill(nonlocal_ban[c0:c1], -1e9)
                k_take = min(k_glob_req, int((sim_c > -1e8).sum(dim=-1).min().item()))
                if k_take <= 0:
                    continue
                for local_i, nbrs in enumerate(torch.topk(sim_c, k=k_take, dim=-1).indices.tolist()):
                    i = c0 + local_i
                    for j in nbrs:
                        if j != i:
                            pairs.add((i, j) if i < j else (j, i))

        pair_list = sorted(pairs)
        ratio_thr = 0.88 if any_patch else 0.80
        min_cos = 0.45 if any_patch else 0.50
        matched = match_rootsift_pairs_gpu(
            [vf.kpts_xy for vf in feats],
            [vf.kpts_desc for vf in feats],
            [vf.kpts_score for vf in feats],
            pair_list,
            dev=dev,
            ratio_thresh=ratio_thr,
            min_cos=min_cos,
            max_matches=self.cfg.max_matches_per_pair,
            batch_size=32,
        )

        k_cache = [
            (images.get_K(idx, "full", dev) if hasattr(images, "get_K") else images.items[idx].K(1.0, dev))
            for idx in range(v)
        ]
        f_thresh_px = min(2.0, max(0.9, 0.018 * float(max(w, h)))) if tiny_synth else max(2.0, 0.0028 * float(max(w, h)))
        min_edge_inl = min(self.cfg.min_inliers, 10) if tiny_synth else self.cfg.min_inliers
        edges: dict[tuple[int, int], _PairEdge] = {}

        def _ingest_pairs(batch_pairs: list[tuple[int, int]], match_dict: dict) -> None:
            n_bp = len(batch_pairs)
            log_bp = max(1000, n_bp // 10) if n_bp >= 2000 else 0
            for idx_p, (i, j) in enumerate(batch_pairs):
                if log_bp > 0 and ((idx_p + 1) % log_bp == 0 or (idx_p + 1) == n_bp):
                    print(f"[Stage 1/3 F-RANSAC] {idx_p + 1}/{n_bp} pairs (verified={len(edges)})", flush=True)
                if (i, j) not in match_dict:
                    continue
                idx_i, idx_j, pts_i_d, pts_j_d, w_d = match_dict[(i, j)]
                pts_i_d, pts_j_d, w_d = pts_i_d.to(dev), pts_j_d.to(dev), w_d.to(dev)
                if pts_i_d.size(0) < max(8, min_edge_inl):
                    continue

                F_mat, inl_f, n_inl_f = estimate_fundamental_ransac(
                    pts_i_d, pts_j_d, w_d, iters=self.cfg.ransac_iters, thresh_px=f_thresh_px, min_inliers=min_edge_inl, seed=self.cfg.seed + i * 97 + j
                )
                if F_mat is not None and n_inl_f >= min_edge_inl:
                    pi_in, pj_in, w_in = pts_i_d[inl_f], pts_j_d[inl_f], w_d[inl_f]
                    idx_i_in = idx_i[inl_f.to(idx_i.device)]
                    idx_j_in = idx_j[inl_f.to(idx_j.device)]
                    edges[(i, j)] = _PairEdge(
                        i=i,
                        j=j,
                        pts_i_px=pi_in.to(store_dev),
                        pts_j_px=pj_in.to(store_dev),
                        pts_i_norm=pixel_to_norm(pi_in, k_cache[i]).to(store_dev),
                        pts_j_norm=pixel_to_norm(pj_in, k_cache[j]).to(store_dev),
                        weights=w_in.to(store_dev),
                        beams=[
                            RelativePoseBeam(
                                T_21=torch.eye(4, dtype=torch.float32, device=store_dev),
                                inlier_mask=torch.ones(n_inl_f, dtype=torch.bool, device=store_dev),
                                inliers=n_inl_f,
                                score=float(w_in.sum().item()),
                                parallax_deg=0.0,
                            )
                        ],
                        idx_i=idx_i_in.to(store_dev),
                        idx_j=idx_j_in.to(store_dev),
                        F_mat=F_mat.to(store_dev),
                        num_inliers=n_inl_f,
                        homography_ratio=1.0,
                    )
                elif tiny_synth:
                    pi_n, pj_n = pixel_to_norm(pts_i_d, k_cache[i]), pixel_to_norm(pts_j_d, k_cache[j])
                    e_beams = estimate_essential_beams(
                        pi_n, pj_n, w_d, beam_width=1, iters=max(96, self.cfg.ransac_iters // 2), thresh=0.018, min_inliers=max(10, min_edge_inl), seed=self.cfg.seed + i * 97 + j
                    )
                    if e_beams:
                        b0 = e_beams[0]
                        inl_b = b0.inlier_mask
                        edges[(i, j)] = _PairEdge(
                            i=i,
                            j=j,
                            pts_i_px=pts_i_d[inl_b].to(store_dev),
                            pts_j_px=pts_j_d[inl_b].to(store_dev),
                            pts_i_norm=pi_n[inl_b].to(store_dev),
                            pts_j_norm=pj_n[inl_b].to(store_dev),
                            weights=w_d[inl_b].to(store_dev),
                            beams=[
                                RelativePoseBeam(
                                    T_21=b0.T_21.to(store_dev),
                                    inlier_mask=torch.ones(b0.inliers, dtype=torch.bool, device=store_dev),
                                    inliers=b0.inliers,
                                    score=b0.score,
                                    parallax_deg=b0.parallax_deg,
                                )
                            ],
                            idx_i=idx_i[inl_b.to(idx_i.device)].to(store_dev),
                            idx_j=idx_j[inl_b.to(idx_j.device)].to(store_dev),
                            F_mat=None,
                            num_inliers=b0.inliers,
                            homography_ratio=0.5,
                        )

        _ingest_pairs(pair_list, matched)

        # 2-Hop transitive bridge expansion around strong non-local verified edges
        if v > 20 and edges:
            strong_lists: dict[int, list[tuple[int, int]]] = {}
            nonlocal_bridges: list[tuple[int, int, int]] = []
            for (ei, ej), e in edges.items():
                strong_lists.setdefault(ei, []).append((e.num_inliers, ej))
                strong_lists.setdefault(ej, []).append((e.num_inliers, ei))
                d_ts = abs(ts_pos[ei] - ts_pos[ej])
                if min(d_ts, int(v) - d_ts) > 12 and e.num_inliers >= 35:
                    nonlocal_bridges.append((e.num_inliers, ei, ej))

            strong_top = {u: [nb for _, nb in sorted(lst, reverse=True)[:3]] for u, lst in strong_lists.items()}
            nonlocal_bridges.sort(reverse=True)
            cap_extra = min(2500, 8 * int(v))
            extra_pairs: list[tuple[int, int]] = []
            for _, bi, bj in nonlocal_bridges:
                for ni in [bi] + strong_top.get(bi, []):
                    for nj in [bj] + strong_top.get(bj, []):
                        if ni == nj:
                            continue
                        pair = (ni, nj) if ni < nj else (nj, ni)
                        if pair not in pairs:
                            pairs.add(pair)
                            extra_pairs.append(pair)
                            if len(extra_pairs) >= cap_extra:
                                break
                    if len(extra_pairs) >= cap_extra:
                        break
                if len(extra_pairs) >= cap_extra:
                    break

            if extra_pairs:
                extra_matched = match_rootsift_pairs_gpu(
                    [vf.kpts_xy for vf in feats],
                    [vf.kpts_desc for vf in feats],
                    [vf.kpts_score for vf in feats],
                    extra_pairs,
                    dev=dev,
                    ratio_thresh=ratio_thr,
                    min_cos=min_cos,
                    max_matches=self.cfg.max_matches_per_pair,
                    batch_size=32,
                )
                n_before = len(edges)
                _ingest_pairs(extra_pairs, extra_matched)
                print(
                    f"[Stage 1/3 BridgeExpand] tested={len(extra_pairs)} | added_F_edges={len(edges) - n_before} | total_F_edges={len(edges)}",
                    flush=True,
                )

        # Evaluate homography ratio ONLY on top-50 edges by inlier count (< 0.1 s total)
        for k in sorted(edges.keys(), key=lambda key: edges[key].num_inliers, reverse=True)[:50]:
            e = edges[k]
            if e.F_mat is not None and e.pts_i_px.size(0) >= 12:
                e.homography_ratio = estimate_homography_inlier_ratio(
                    e.pts_i_px.to(dev), e.pts_j_px.to(dev), iters=64, thresh_px=max(2.5, 0.003 * float(max(w, h))), seed=self.cfg.seed + k[0] * 13 + k[1]
                )
        return edges

    def _select_seed_pair(
        self, edges: dict[tuple[int, int], _PairEdge], images, focal_override: float | None, dev: torch.device
    ) -> tuple[_PairEdge, Tensor, Tensor, Tensor]:
        w, h = images.width, images.height
        deg: dict[int, int] = {}
        adj: dict[int, set[int]] = {}
        for e in edges.values():
            w_inl = max(1, e.num_inliers or (e.beams[0].inliers if e.beams else 1))
            deg[e.i] = deg.get(e.i, 0) + w_inl
            deg[e.j] = deg.get(e.j, 0) + w_inl
            adj.setdefault(e.i, set()).add(e.j)
            adj.setdefault(e.j, set()).add(e.i)
        max_deg = max(deg.values(), default=1)
        norm_deg = {k: float(val) / float(max(1, max_deg)) for k, val in deg.items()}

        cand_edges = sorted(
            edges.values(),
            key=lambda e: float(max(1, e.num_inliers)) * max(0.15, 1.2 - float(e.homography_ratio)),
            reverse=True,
        )[:48]
        f_est = focal_override if focal_override is not None else float(_focal_for_view(images, cand_edges[0].i if cand_edges else 0, None, dev)[0, 0].item())
        max_reproj_norm = max(3.0, 0.0045 * float(max(w, h))) / max(50.0, f_est)
        T_eye = torch.eye(4, device=dev, dtype=torch.float32)

        best_tier1, best_tier1_score = None, -1.0
        best_fallback, best_fallback_score = None, -1.0

        for edge in cand_edges:
            pi_px, pj_px = edge.pts_i_px.to(dev), edge.pts_j_px.to(dev)
            Ki, Kj = _focal_for_view(images, edge.i, focal_override, dev), _focal_for_view(images, edge.j, focal_override, dev)
            if edge.F_mat is not None:
                T_rel, _, par_deg = decompose_essential_from_F(edge.F_mat.to(dev), Ki, Kj, pi_px, pj_px)
            else:
                T_rel, par_deg = edge.beams[0].T_21.to(dev), edge.beams[0].parallax_deg
            pts3d, ok = triangulate_points(
                pixel_to_norm(pi_px, Ki), pixel_to_norm(pj_px, Kj), T_eye, T_rel, min_parallax_deg=0.5, max_reproj_norm=max_reproj_norm
            )
            n_tri = int(ok.sum().item())
            if n_tri < 6:
                continue
            med_depth = float(pts3d[ok, 2].median().item())
            if not math.isfinite(med_depth) or med_depth <= 0.05:
                continue

            if edge.F_mat is not None:
                c2 = -(T_rel[:3, :3].t() @ T_rel[:3, 3])
                v1, v2 = pts3d[ok], pts3d[ok] - c2.unsqueeze(0)
                cos_p = ((v1 * v2).sum(-1) / (v1.norm(dim=-1) * v2.norm(dim=-1)).clamp_min(1e-8)).clamp(-1.0, 1.0)
                par_deg = float(torch.acos(cos_p).median().item() * (180.0 / math.pi))

            par_score = min(1.0, max(0.05, par_deg / 14.0)) * (0.65 if par_deg > 45.0 else 1.0)
            depth_penalty = ((12.0 / med_depth) ** 2) if med_depth > 12.0 else 1.0
            pi_ok = pi_px[ok]
            spread_bonus = 0.5 + min(1.5, 4.0 * math.sqrt(max(1e-6, float(pi_ok[:, 0].std().item()) * float(pi_ok[:, 1].std().item()) / max(1.0, float(w * h)))))
            nonplanar_bonus = max(0.3, 1.25 - float(edge.homography_ratio))
            n_common = len(adj.get(edge.i, set()) & adj.get(edge.j, set()))
            centrality = (0.5 + 0.5 * math.sqrt(max(1e-6, norm_deg.get(edge.i, 0.0) * norm_deg.get(edge.j, 0.0)))) * (1.0 + 0.12 * min(6, n_common))
            score = float(n_tri) * par_score * depth_penalty * spread_bonus * nonplanar_bonus * centrality
            pack = (edge, T_rel, pts3d, ok)
            if 5.0 <= par_deg <= 42.0 and float(edge.homography_ratio) < 0.85 and med_depth <= 12.0 and score > best_tier1_score:
                best_tier1_score, best_tier1 = score, pack
            if score > best_fallback_score:
                best_fallback_score, best_fallback = score, pack

        if best_tier1 is not None:
            return best_tier1
        if best_fallback is not None:
            return best_fallback
        raise RuntimeError("WorldGraphAligner could not find any image pair with sufficient parallax & geometric inliers.")

    def _gather_pnp_correspondences(
        self,
        u: int,
        admitted: set[int],
        sub_edges: dict[tuple[int, int], _PairEdge],
        track_bank: TrackBank,
        feats: list[ViewFeatures],
        images,
        dev: torch.device,
        adj_edges: list[tuple[int, _PairEdge]] | None = None,
        edge_kp_cache: dict[tuple[int, int], tuple[list[int], list[int], list[float], list[int], list[int]]] | None = None,
    ) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
        """Gather deduplicated 3D-2D matches for candidate view u via O(1) kp_to_track + spatial/descriptor fallback."""
        seen_tids_best: dict[int, tuple[float, Tensor, Tensor]] = {}
        edge_iter = (
            ((a, e) for a, e in adj_edges if a in admitted)
            if adj_edges is not None
            else (
                (a, e)
                for a in sorted(admitted)
                for e in (sub_edges.get((a, u) if a < u else (u, a)),)
                if e is not None
            )
        )
        for a, edge in edge_iter:
            pa_px = (edge.pts_i_px if edge.i == a else edge.pts_j_px).to(dev)
            pu_px = (edge.pts_j_px if edge.i == a else edge.pts_i_px).to(dev)
            idx_a = edge.idx_i if edge.i == a else edge.idx_j
            idx_u = edge.idx_j if edge.i == a else edge.idx_i

            matched_via_kp = False
            cached_kp = edge_kp_cache.get((edge.i, edge.j)) if edge_kp_cache is not None else None
            if cached_kp is not None or (idx_a is not None and idx_u is not None):
                if cached_kp is not None:
                    c_idx_i, c_idx_j, ew_list, _, _ = cached_kp
                    idx_a_list = c_idx_i if edge.i == a else c_idx_j
                else:
                    idx_a_list = idx_a.tolist()
                    ew_list = edge.weights.tolist()
                for m_i, ka_i in enumerate(idx_a_list):
                    tid = track_bank.kp_to_track.get((a, int(ka_i)))
                    if tid is None:
                        continue
                    tr = track_bank.tracks[tid]
                    if tr is None:
                        continue
                    matched_via_kp = True
                    w_m = float(ew_list[m_i])
                    prev_t = seen_tids_best.get(tid)
                    if prev_t is None or w_m > prev_t[0]:
                        seen_tids_best[tid] = (w_m, tr.xyz, pu_px[m_i])

            if not matched_via_kp or idx_a is None:
                ew = edge.weights.to(dev)
                tids_a, t_pxs_a, t_xyzs_a = track_bank.get_view_obs(a, device=dev)
                if t_pxs_a is not None and t_xyzs_a is not None and t_pxs_a.numel() > 0:
                    md, mi = torch.cdist(pa_px, t_pxs_a).min(dim=-1)
                    hit = md < max(3.5, 0.012 * float(images.width))
                    if hit.any():
                        hit_i = hit.nonzero(as_tuple=False).squeeze(-1)
                        for pos_h, hi in enumerate(hit_i.tolist()):
                            tid = tids_a[int(mi[hi].item())]
                            w_m = float(ew[hi].item())
                            prev_t = seen_tids_best.get(tid)
                            if prev_t is None or w_m > prev_t[0]:
                                seen_tids_best[tid] = (w_m, t_xyzs_a[int(mi[hi].item())], pu_px[hi])

        pts3d_list = [xyz_t.to(dev, dtype=torch.float32) for _, xyz_t, _ in seen_tids_best.values()]
        pts2d_list = [px_t.to(dev, dtype=torch.float32) for _, _, px_t in seen_tids_best.values()]
        w_vals = [w_m for w_m, _, _ in seen_tids_best.values()]

        if len(pts3d_list) < 20 and len(track_bank) >= 8:
            tr_tids, tr_xyz_all, tr_feat_all = track_bank.all_active(device=dev)
            vf_u = feats[u]
            if vf_u.kpts_desc.size(0) >= 8 and tr_feat_all.size(0) >= 8 and tr_feat_all.size(1) == vf_u.kpts_desc.size(1):
                u_feat = F.normalize(vf_u.kpts_desc.to(dev, dtype=torch.float32), dim=-1)
                u_xy = vf_u.kpts_xy.to(dev, dtype=torch.float32)
                tr_feat_n = F.normalize(tr_feat_all.float(), dim=-1)
                if tr_feat_n.size(0) > 6000:
                    stride = max(1, tr_feat_n.size(0) // 6000)
                    tr_tids_sub, tr_xyz_sub, tr_feat_sub = tr_tids[::stride], tr_xyz_all[::stride], tr_feat_n[::stride]
                else:
                    tr_tids_sub, tr_xyz_sub, tr_feat_sub = tr_tids, tr_xyz_all, tr_feat_n
                sim = u_feat @ tr_feat_sub.t()
                top2_u = torch.topk(sim, k=2, dim=1)
                best_tr, c1, c2 = top2_u.indices[:, 0], top2_u.values[:, 0], top2_u.values[:, 1]
                best_kp = sim.argmax(dim=0)
                kp_ids = torch.arange(u_feat.size(0), device=dev)
                d1_sq = (2.0 - 2.0 * c1.clamp(-1.0, 1.0)).clamp_min(1e-7)
                d2_sq = (2.0 - 2.0 * c2.clamp(-1.0, 1.0)).clamp_min(1e-7)
                good = (best_kp[best_tr] == kp_ids) & (d1_sq < (0.80 ** 2) * d2_sq) & (c1 > 0.62)
                for ki in good.nonzero(as_tuple=False).squeeze(-1).tolist():
                    t_loc = int(best_tr[ki].item())
                    if tr_tids_sub[t_loc] not in seen_tids_best:
                        pts3d_list.append(tr_xyz_sub[t_loc])
                        pts2d_list.append(u_xy[ki])
                        w_vals.append(float(c1[ki].item()))

        if not pts3d_list:
            return None, None, None
        return torch.stack(pts3d_list, dim=0), torch.stack(pts2d_list, dim=0), torch.tensor(w_vals, device=dev, dtype=torch.float32)

    def _run_sparse_ba(
        self,
        poses_w2c: dict[int, Tensor],
        images,
        track_bank: TrackBank,
        admitted: set[int],
        *,
        anchor_view: int,
        scale_ref_view: int | None,
        focal_override: float | None = None,
        window_views: set[int] | None = None,
        frozen_views: set[int] | None = None,
        max_iters: int = 16,
        huber_delta_px: float = 3.0,
        loss_type: str = "huber",
        max_rad: float = 12.0,
        max_filter_px: float = 4.0,
        optimize_focal: bool = False,
        optimize_distortion: bool = False,
        init_k1: float = 0.0,
        init_k2: float = 0.0,
        focal_log_bounds: tuple[float, float] = (-0.65, 0.55),
        focal_scale_out: list[float] | None = None,
        distortion_out: list[float] | None = None,
    ) -> float:
        dev = images.device
        solve_views = set(admitted) if window_views is None else (set(window_views) & set(admitted))
        if anchor_view in admitted:
            solve_views.add(anchor_view)
        if len(solve_views) < 2:
            if focal_scale_out is not None:
                focal_scale_out[:] = [1.0]
            if distortion_out is not None:
                distortion_out[:] = [float(init_k1), float(init_k2)]
            return 0.0

        active_tids, pts_t, obs_view_ids, v_loc_t, obs_pt_idx_t, obs_px_t = track_bank.get_ba_tensors(solve_views, dev)
        if pts_t is None or len(obs_view_ids) < 8 or v_loc_t is None or obs_pt_idx_t is None or obs_px_t is None:
            if focal_scale_out is not None:
                focal_scale_out[:] = [1.0]
            if distortion_out is not None:
                distortion_out[:] = [float(init_k1), float(init_k2)]
            return 0.0

        solve_sorted = sorted(solve_views)
        poses_sub = {vid: poses_w2c[vid].detach().to(dev) for vid in solve_sorted}
        k_stack = torch.stack([_focal_for_view(images, vid, focal_override, dev) for vid in solve_sorted], dim=0)
        fx_tab, fy_tab, cx_tab, cy_tab = k_stack[:, 0, 0], k_stack[:, 1, 1], k_stack[:, 0, 2], k_stack[:, 1, 2]
        obs_uv_norm = torch.stack(
            ((obs_px_t[:, 0] - cx_tab[v_loc_t]) / fx_tab[v_loc_t], (obs_px_t[:, 1] - cy_tab[v_loc_t]) / fy_tab[v_loc_t]),
            dim=-1,
        )
        delta_norm = float(huber_delta_px) / float(fx_tab.mean().clamp_min(20.0).item())

        f_scale_local: list[float] = []
        dist_local: list[float] = []
        poses_ref, pts_ref, med_reproj = lm_bundle_adjustment(
            poses_sub,
            pts_t,
            obs_view_ids,
            obs_pt_idx_t,
            obs_uv_norm,
            anchor_view=anchor_view,
            scale_ref_view=scale_ref_view,
            frozen_views=frozen_views,
            max_iters=max_iters,
            huber_delta=delta_norm,
            loss_type=loss_type,
            optimize_focal=optimize_focal,
            optimize_distortion=optimize_distortion,
            init_k1=init_k1,
            init_k2=init_k2,
            focal_log_bounds=focal_log_bounds,
            focal_scale_out=f_scale_local,
            distortion_out=dist_local,
        )
        f_scale = float(f_scale_local[0]) if f_scale_local else 1.0
        k1 = float(dist_local[0]) if len(dist_local) >= 2 else float(init_k1)
        k2 = float(dist_local[1]) if len(dist_local) >= 2 else float(init_k2)
        if focal_scale_out is not None:
            focal_scale_out[:] = [f_scale]
        if distortion_out is not None:
            distortion_out[:] = [k1, k2]

        with torch.no_grad():
            for vid, T_r in poses_ref.items():
                poses_w2c[vid] = T_r.detach()
            T_stack = torch.stack([poses_ref[vid] for vid in solve_sorted], dim=0).to(dev)
            T_obs = T_stack[v_loc_t]
            pc_obs = torch.bmm(T_obs[:, :3, :3], pts_ref[obs_pt_idx_t].unsqueeze(-1)).squeeze(-1) + T_obs[:, :3, 3]
            z_obs = pc_obs[:, 2]
            zok_obs = z_obs > 0.05
            a_o = pc_obs[:, 0] / z_obs.clamp_min(0.05)
            b_o = pc_obs[:, 1] / z_obs.clamp_min(0.05)
            r2_o = a_o * a_o + b_o * b_o
            uv_p = f_scale * (1.0 + k1 * r2_o + k2 * (r2_o * r2_o)).unsqueeze(-1) * torch.stack((a_o, b_o), dim=-1)
            px_err = torch.where(zok_obs, ((uv_p - obs_uv_norm) * fx_tab[v_loc_t].unsqueeze(-1)).norm(dim=-1), torch.full_like(z_obs, 1e6))

            n_act = len(active_tids)
            tr_zok = torch.zeros(n_act, dtype=torch.long, device=dev).scatter_add_(0, obs_pt_idx_t, zok_obs.long())
            inl_cnt = torch.zeros(n_act, dtype=torch.long, device=dev).scatter_add_(0, obs_pt_idx_t, (zok_obs & (px_err <= max_filter_px)).long())
            tot_cnt = torch.zeros(n_act, dtype=torch.long, device=dev).scatter_add_(0, obs_pt_idx_t, torch.ones_like(obs_pt_idx_t))
            keep_mask = (tr_zok >= 2) & (inl_cnt >= (tot_cnt // 2 + 1)) & (pts_ref.norm(dim=-1) <= max_rad)
            keep_cpu = keep_mask.cpu().tolist()
            keep_tids = [tid for tid, ok in zip(active_tids, keep_cpu) if ok]
            drop_tids = {tid for tid, ok in zip(active_tids, keep_cpu) if not ok}
            if keep_tids:
                track_bank.update_xyz_batch(keep_tids, pts_ref[keep_mask])
            if drop_tids and (len(track_bank) - len(drop_tids)) >= 6:
                track_bank.remove_batch(drop_tids)
        return med_reproj

    def _align_local_world(
        self,
        images,
        feats: list[ViewFeatures],
        all_edges: dict[tuple[int, int], _PairEdge],
        subset_views: list[int],
        *,
        is_final_world: bool,
        focal_override_init: float | None = None,
    ) -> dict:
        """Align one contiguous local world (W=1 or one shard of W>1) via incremental PnP + LM Schur BA."""
        dev = images.device
        w, h = images.width, images.height
        subset_sorted = sorted(subset_views)
        subset_set = set(subset_sorted)
        sub_edges = {k: e for k, e in all_edges.items() if k[0] in subset_set and k[1] in subset_set}
        view_adj: dict[int, list[tuple[int, _PairEdge]]] = {}
        for (ei, ej), edge_ij in sub_edges.items():
            view_adj.setdefault(ei, []).append((ej, edge_ij))
            view_adj.setdefault(ej, []).append((ei, edge_ij))

        inv_w8, inv_h8 = 8.0 / max(1.0, float(w)), 8.0 / max(1.0, float(h))
        edge_kp_cache: dict[tuple[int, int], tuple[list[int], list[int], list[float], list[int], list[int]]] = {}
        for k_e, edge_e in sub_edges.items():
            if edge_e.idx_i is not None and edge_e.idx_j is not None:
                pi_l, pj_l = edge_e.pts_i_px.tolist(), edge_e.pts_j_px.tolist()
                edge_kp_cache[k_e] = (
                    edge_e.idx_i.tolist(),
                    edge_e.idx_j.tolist(),
                    edge_e.weights.tolist(),
                    [min(7, max(0, int(y * inv_h8))) * 8 + min(7, max(0, int(x * inv_w8))) for x, y in pi_l],
                    [min(7, max(0, int(y * inv_h8))) * 8 + min(7, max(0, int(x * inv_w8))) for x, y in pj_l],
                )

        desc_norm_cache: dict[int, Tensor | None] = {}

        def _get_desc_norm(vid: int) -> Tensor | None:
            if vid not in desc_norm_cache:
                d = feats[vid].kpts_desc
                desc_norm_cache[vid] = F.normalize(d.to(dev, dtype=torch.float32), dim=-1) if d.size(0) > 0 else None
            return desc_norm_cache[vid]

        meta0 = images.get_meta(subset_sorted[0]) if hasattr(images, "get_meta") else images.items[subset_sorted[0]]
        use_focal_cal = getattr(meta0, "focal_source", "default") == "default"
        f_sweep_px = float(meta0.fx_init)
        f_cur: float | None = None
        if use_focal_cal and focal_override_init is not None:
            f_sweep_px = f_cur = float(focal_override_init)
        elif use_focal_cal and len(subset_sorted) >= 6:
            f_est, f_cost = estimate_focal_from_fundamental_edges(sub_edges, w, h, dev=dev)
            if 10.0 <= f_est <= 5.0 * float(max(w, h)):
                f_sweep_px = f_cur = float(f_est)
                print(f"[Stage 2/3 FocalSweep] default {meta0.fx_init:.1f} -> {f_sweep_px:.1f} px (cost={f_cost:.4f})", flush=True)

        seed_edge, T1_raw, pts3d_raw, ok_tri = self._select_seed_pair(sub_edges, images, f_cur, dev)
        s0, s1 = seed_edge.i, seed_edge.j
        T0_raw = torch.eye(4, device=dev, dtype=torch.float32)
        pts3d_valid = pts3d_raw[ok_tri]
        c0_raw = -(T0_raw[:3, :3].t() @ T0_raw[:3, 3])
        c1_raw = -(T1_raw[:3, :3].t() @ T1_raw[:3, 3])
        cal = SceneScaleCalibration().to(dev)
        center, base_u = cal.fit_from_seed(torch.stack((c0_raw, c1_raw), dim=0), pts3d_valid)

        def _norm_pose(T: Tensor) -> Tensor:
            return se3_from_rt(T[:3, :3], (T[:3, 3] + T[:3, :3] @ center) / base_u)

        T0_norm, T1_norm = _norm_pose(T0_raw), _norm_pose(T1_raw)
        pts3d_norm = (pts3d_valid - center.unsqueeze(0)) / base_u
        ext = max(1.0, float(cal.extent_unit.item()) / base_u)
        keep_pts = pts3d_norm.norm(dim=-1) < (12.0 * ext)
        ok_idx_all = ok_tri.nonzero(as_tuple=False).squeeze(-1)
        if int(keep_pts.sum().item()) >= 6:
            pts3d_norm, ok_idx = pts3d_norm[keep_pts], ok_idx_all[keep_pts]
        else:
            ok_idx = ok_idx_all

        p0_px, p1_px = seed_edge.pts_i_px.to(dev)[ok_idx], seed_edge.pts_j_px.to(dev)[ok_idx]
        idx0_kp = None if seed_edge.idx_i is None else seed_edge.idx_i.to(dev)[ok_idx].tolist()
        idx1_kp = None if seed_edge.idx_j is None else seed_edge.idx_j.to(dev)[ok_idx].tolist()

        track_bank = TrackBank()
        d_s0 = _get_desc_norm(s0)
        for k_idx in range(len(pts3d_norm)):
            px0, px1 = p0_px[k_idx], p1_px[k_idx]
            k0 = int(idx0_kp[k_idx]) if idx0_kp is not None else -1
            k1 = int(idx1_kp[k_idx]) if idx1_kp is not None else -1
            if d_s0 is not None and k0 >= 0:
                feat = d_s0[k0]
            elif d_s0 is not None:
                nn0 = int((feats[s0].kpts_xy.to(dev) - px0.unsqueeze(0)).norm(dim=-1).argmin().item())
                feat = d_s0[nn0]
            else:
                feat = F.normalize(feats[s0].global_desc.to(dev), dim=0)
            obs_kp = {}
            if k0 >= 0:
                obs_kp[s0] = k0
            if k1 >= 0:
                obs_kp[s1] = k1
            track_bank.add_track(_Track(xyz=pts3d_norm[k_idx].detach(), feat=feat.detach(), obs={s0: px0, s1: px1}, obs_kp=obs_kp))

        poses_w2c: dict[int, Tensor] = {s0: T0_norm, s1: T1_norm}
        admitted = {s0, s1}
        rot_bridge_depth: dict[int, int] = {s0: 0, s1: 0}
        admitted_history: list[tuple[int, Tensor]] = [
            (s0, F.normalize(feats[s0].global_desc.to(dev), dim=0)),
            (s1, F.normalize(feats[s1].global_desc.to(dev), dim=0)),
        ]

        ba_reproj = self._run_sparse_ba(
            poses_w2c, images, track_bank, admitted, anchor_view=s0, scale_ref_view=s1, focal_override=f_cur, max_iters=12, huber_delta_px=max(2.5, 0.004 * float(max(w, h))), max_rad=12.0 * ext, max_filter_px=max(4.5, 0.008 * float(max(w, h)))
        )

        pending = [i for i in subset_sorted if i not in admitted]
        reserve_events = 0
        loop_closures = 0
        m0 = images.get_meta(s0) if hasattr(images, "get_meta") else images.items[s0]
        m1 = images.get_meta(s1) if hasattr(images, "get_meta") else images.items[s1]
        per_view_status = [
            {"view_idx": s0, "name": m0.name, "status": "admitted_seed", "loss": 0.0, "alpha_cov": 1.0},
            {"view_idx": s1, "name": m1.name, "status": "admitted_seed", "loss": 0.0, "alpha_cov": 1.0},
        ]

        tiny_scene = len(subset_sorted) < 20 or max(w, h) < 160
        if max(w, h) < 160:
            pnp_thresh_px, max_med_reproj_px = max(1.1, 0.022 * float(max(w, h))), max(0.9, 0.016 * float(max(w, h)))
        else:
            pnp_thresh_px, max_med_reproj_px = max(3.5, 0.006 * float(max(w, h))), max(4.0, 0.007 * float(max(w, h)))
        min_pnp_inl = 6 if tiny_scene else 12
        px_merge_thresh = max(1.5, 0.003 * float(w))
        tri_max_reproj_px = max(1.5, 0.018 * float(max(w, h))) if max(w, h) < 160 else max(3.0, 0.0045 * float(max(w, h)))

        next_global_ba = 6
        last_global_ba_n = 2

        def _try_admit_view(u: int, *, retry_mode: bool = False):
            pts3d_t, pts2d_t, wt = self._gather_pnp_correspondences(
                u, admitted, sub_edges, track_bank, feats, images, dev, adj_edges=view_adj.get(u, ()), edge_kp_cache=edge_kp_cache
            )
            Ku = _focal_for_view(images, u, f_cur, dev)
            return _solve_pnp_with_lm_refine(
                pts3d_t, pts2d_t, wt, Ku, float(Ku[0, 0].item()), pnp_thresh_px=pnp_thresh_px, max_med_reproj_px=max_med_reproj_px, min_pnp_inl=min_pnp_inl, beam_width=self.cfg.beam_width, pnp_iters=self.cfg.pnp_iters, seed=self.cfg.seed + u * 31, retry_mode=retry_mode
            )

        def _try_essential_chain(u: int) -> tuple[Tensor, float, int, float] | None:
            T_eye = torch.eye(4, device=dev, dtype=torch.float32)
            Ku = _focal_for_view(images, u, f_cur, dev)
            eff_f = float(Ku[0, 0].item())
            pts3d_u, pts2d_u, _ = self._gather_pnp_correspondences(
                u, admitted, sub_edges, track_bank, feats, images, dev, adj_edges=view_adj.get(u, ()), edge_kp_cache=edge_kp_cache
            )
            # Estimate typical inter-camera step so Essential translation scaling never teleports across the scene
            max_step_cap = 1.5 * ext
            if len(admitted) >= 4:
                cam_cs = torch.stack([-(poses_w2c[vid][:3, :3].t() @ poses_w2c[vid][:3, 3]) for vid in admitted], dim=0)
                d_cc = torch.cdist(cam_cs, cam_cs)
                d_cc.fill_diagonal_(1e9)
                nn_step = float(d_cc.min(dim=-1).values.median().item())
                if math.isfinite(nn_step) and nn_step > 1e-4:
                    max_step_cap = max(0.35 * ext, min(2.0 * ext, 6.0 * nn_step))

            best_score, best_pack = -1.0, None
            min_ess_edge = 18 if max(w, h) < 160 else max(45, 2 * min_pnp_inl)
            min_tr_req = max(6, min_pnp_inl // 2)
            min_ess_par = 0.0 if max(w, h) < 160 else 1.5
            for a, edge in view_adj.get(u, ()):
                if a not in admitted or edge.F_mat is None or edge.num_inliers < min_ess_edge:
                    continue
                Ka, Ta = _focal_for_view(images, a, f_cur, dev), poses_w2c[a].detach().to(dev)
                _, _, tr_a_xyz = track_bank.get_view_obs(a, device=dev)
                if tr_a_xyz is None or tr_a_xyz.size(0) < 4:
                    _, tr_a_xyz, _ = track_bank.all_active(device=dev)
                d_world = 2.5 * ext
                if tr_a_xyz is not None and tr_a_xyz.size(0) >= 4:
                    za = (tr_a_xyz @ Ta[:3, :3].t() + Ta[:3, 3])[:, 2]
                    if int((za > 0.05).sum().item()) >= 4:
                        d_world = max(0.4 * ext, min(6.0 * ext, float(za[za > 0.05].median().item())))

                pa_px = (edge.pts_i_px if edge.i == a else edge.pts_j_px).to(dev)
                pu_px = (edge.pts_j_px if edge.i == a else edge.pts_i_px).to(dev)
                F_use = edge.F_mat.to(dev) if edge.i == a else edge.F_mat.to(dev).t()
                T_rel, _, par_deg = decompose_essential_from_F(F_use, Ka, Ku, pa_px, pu_px)
                if par_deg < min_ess_par:
                    continue
                pts_r, ok_r = triangulate_points(
                    pixel_to_norm(pa_px, Ka), pixel_to_norm(pu_px, Ku), T_eye, T_rel, min_parallax_deg=0.5, max_reproj_norm=max_med_reproj_px / max(20.0, eff_f)
                )
                z_ok_r = ok_r & (pts_r[:, 2] > 0.05)
                n_ok = int(z_ok_r.sum().item())
                if n_ok < max(min_pnp_inl, int(0.55 * pa_px.size(0))):
                    continue
                d_rel = float(pts_r[z_ok_r, 2].median().item())
                if d_rel > 0.05:
                    T_rel = T_rel.clone()
                    t_scale = max(0.05, min(20.0, d_world / d_rel))
                    t_vec = T_rel[:3, 3] * t_scale
                    t_norm = float(t_vec.norm().item())
                    if t_norm > max_step_cap:
                        t_vec = t_vec * (max_step_cap / max(1e-6, t_norm))
                    T_rel[:3, 3] = t_vec
                T_prop = T_rel @ Ta
                if len(admitted) >= 12:
                    has_strong_blind_bridge = (
                        edge.num_inliers >= max(50, 2 * min_pnp_inl)
                        and n_ok >= max(24, int(0.60 * pa_px.size(0)))
                        and par_deg >= min_ess_par
                    )
                    if pts3d_u is not None and pts2d_u is not None and pts3d_u.size(0) >= min_tr_req:
                        pc_chk = pts3d_u @ T_prop[:3, :3].t() + T_prop[:3, 3]
                        uv_chk = eff_f * (pc_chk[:, :2] / pc_chk[:, 2].clamp_min(0.05).unsqueeze(-1)) + torch.stack((Ku[0, 2], Ku[1, 2]))
                        if int(((pc_chk[:, 2] > 0.05) & ((uv_chk - pts2d_u).norm(dim=-1) < pnp_thresh_px)).sum().item()) < min_tr_req:
                            continue
                    elif not has_strong_blind_bridge:
                        continue
                    elif pts3d_u is not None and pts2d_u is not None and pts3d_u.size(0) >= 4:
                        pc_chk = pts3d_u @ T_prop[:3, :3].t() + T_prop[:3, 3]
                        uv_chk = eff_f * (pc_chk[:, :2] / pc_chk[:, 2].clamp_min(0.05).unsqueeze(-1)) + torch.stack((Ku[0, 2], Ku[1, 2]))
                        n_chk = int(((pc_chk[:, 2] > 0.05) & ((uv_chk - pts2d_u).norm(dim=-1) < 2.5 * pnp_thresh_px)).sum().item())
                        if n_chk < max(2, pts3d_u.size(0) // 3):
                            continue
                elif pts3d_u is not None and pts2d_u is not None and pts3d_u.size(0) >= min_pnp_inl:
                    pc_chk = pts3d_u @ T_prop[:3, :3].t() + T_prop[:3, 3]
                    uv_chk = eff_f * (pc_chk[:, :2] / pc_chk[:, 2].clamp_min(0.05).unsqueeze(-1)) + torch.stack((Ku[0, 2], Ku[1, 2]))
                    if int(((pc_chk[:, 2] > 0.05) & ((uv_chk - pts2d_u).norm(dim=-1) < pnp_thresh_px)).sum().item()) < max(4, min_pnp_inl // 2):
                        continue
                score_e = float(n_ok) * min(max(0.5, float(par_deg)), 12.0)
                if score_e > best_score:
                    best_score, best_pack = score_e, (T_prop, 1.5, n_ok, score_e)
            return best_pack

        def _try_rotation_chain(u: int) -> tuple[Tensor, float, int, int, float] | None:
            """Bridge 1-2 frame pure-rotation pans (hard-capped depth <= 2 so camera centers never collapse)."""
            Ku = _focal_for_view(images, u, f_cur, dev)
            eff_f = float(Ku[0, 0].item())
            pts3d_u, pts2d_u, wt_u = self._gather_pnp_correspondences(
                u, admitted, sub_edges, track_bank, feats, images, dev, adj_edges=view_adj.get(u, ()), edge_kp_cache=edge_kp_cache
            )
            min_edge_rot = 16 if tiny_scene else 40
            rot_thresh_px = max(3.5, 0.014 * float(max(w, h))) if tiny_scene else max(8.0, 0.012 * float(max(w, h)))
            nbrs_adm = sorted(
                (
                    (edge.num_inliers, a, edge)
                    for a, edge in view_adj.get(u, ())
                    if a in admitted and rot_bridge_depth.get(a, 0) < 2 and edge.num_inliers >= min_edge_rot
                ),
                key=lambda item: item[0],
                reverse=True,
            )
            best_score, best_pack = -1.0, None
            for _, a, edge in nbrs_adm[:6]:
                Ka, Ta = _focal_for_view(images, a, f_cur, dev), poses_w2c[a].detach().to(dev)
                pa_px = (edge.pts_i_px if edge.i == a else edge.pts_j_px).to(dev)
                pu_px = (edge.pts_j_px if edge.i == a else edge.pts_i_px).to(dev)
                min_rot_inl = max(12 if tiny_scene else 28, int(0.45 * pa_px.size(0)))
                R_rel, _, n_rot, med_px_r = estimate_pure_rotation_ransac(
                    pa_px, pu_px, Ka, Ku, edge.weights.to(dev),
                    iters=128, thresh_px=rot_thresh_px, min_inliers=min_rot_inl, seed=self.cfg.seed + u * 53 + a,
                )
                if R_rel is None or n_rot < min_rot_inl:
                    continue
                ang_deg = math.degrees(math.acos(max(-1.0, min(1.0, (float(torch.trace(R_rel).item()) - 1.0) * 0.5))))
                if ang_deg > 48.0:
                    continue
                T_prop = se3_from_rt(R_rel @ Ta[:3, :3], R_rel @ Ta[:3, 3])
                new_depth = rot_bridge_depth.get(a, 0) + 1
                if pts3d_u is not None and pts2d_u is not None and wt_u is not None and pts3d_u.size(0) >= 6:
                    pts2d_n = pixel_to_norm(pts2d_u, Ku)
                    pc0 = pts3d_u @ T_prop[:3, :3].t() + T_prop[:3, 3]
                    uv0 = eff_f * (pc0[:, :2] / pc0[:, 2].clamp_min(0.05).unsqueeze(-1)) + torch.stack((Ku[0, 2], Ku[1, 2]))
                    inl0 = (pc0[:, 2] > 0.05) & ((uv0 - pts2d_u).norm(dim=-1) < 3.0 * pnp_thresh_px)
                    n_inl0 = int(inl0.sum().item())
                    if pts3d_u.size(0) >= 8 and n_inl0 < max(3, int(0.25 * pts3d_u.size(0))):
                        continue
                    if n_inl0 >= 6:
                        T_ref = lm_refine_pose_single(
                            T_prop, pts3d_u[inl0], pts2d_n[inl0], wt_u[inl0],
                            huber_delta=pnp_thresh_px / max(20.0, eff_f), max_iters=10,
                        )
                        dR_chk = T_ref[:3, :3] @ T_prop[:3, :3].t()
                        if math.degrees(math.acos(max(-1.0, min(1.0, (float(torch.trace(dR_chk).item()) - 1.0) * 0.5)))) < 15.0:
                            T_prop = T_ref
                score_r = float(n_rot) / max(1.0, med_px_r)
                if score_r > best_score:
                    best_score, best_pack = score_r, (T_prop, med_px_r, n_rot, new_depth, score_r)
            return best_pack

        def _admit_and_triangulate_wave(wave_items: list[tuple[int, Tensor, str, float, int, int]]) -> list[int]:
            wave_vids: list[int] = []
            for u_pick, T_pick, status_tag, med_px, n_inl, n_beams in wave_items:
                poses_w2c[u_pick] = T_pick.detach()
                admitted.add(u_pick)
                if not status_tag.startswith("admitted_rot_bridge"):
                    rot_bridge_depth[u_pick] = 0
                if u_pick in pending:
                    pending.remove(u_pick)
                wave_vids.append(u_pick)
                admitted_history.append((u_pick, F.normalize(feats[u_pick].global_desc.to(dev), dim=0)))
                mu = images.get_meta(u_pick) if hasattr(images, "get_meta") else images.items[u_pick]
                per_view_status.append(
                    {"view_idx": u_pick, "name": mu.name, "status": status_tag, "loss": round(med_px, 3), "alpha_cov": 1.0, "inliers": n_inl, "beams_tested": n_beams}
                )

                Ku = _focal_for_view(images, u_pick, f_cur, dev)
                tri_reproj_norm = tri_max_reproj_px / max(20.0, float(Ku[0, 0].item()))
                obs_reproj_px = max(8.0, 1.8 * pnp_thresh_px) if status_tag.startswith("admitted_rot_bridge") else max(4.0, pnp_thresh_px)
                is_bridge_view = status_tag.startswith("admitted_essential") or status_tag.startswith("admitted_rot_bridge")
                d_u_norm = _get_desc_norm(u_pick)

                for a, edge in view_adj.get(u_pick, ()):
                    if a == u_pick or a not in admitted:
                        continue
                    Ka = _focal_for_view(images, a, f_cur, dev)
                    pa_px = (edge.pts_i_px if edge.i == a else edge.pts_j_px).to(dev)
                    pu_px = (edge.pts_j_px if edge.i == a else edge.pts_i_px).to(dev)
                    idx_a = edge.idx_i if edge.i == a else edge.idx_j
                    idx_u = edge.idx_j if edge.i == a else edge.idx_i

                    if idx_a is not None and idx_u is not None:
                        idx_a_l, idx_u_l = idx_a.tolist(), idx_u.tolist()
                        cand_binds = []
                        for mi, (ka_i, ku_i) in enumerate(zip(idx_a_l, idx_u_l)):
                            tid_ex = track_bank.kp_to_track.get((a, int(ka_i)))
                            if tid_ex is None:
                                tid_ex = track_bank.kp_to_track.get((u_pick, int(ku_i)))
                            if tid_ex is not None and track_bank.tracks[tid_ex] is not None:
                                cand_binds.append((mi, int(ka_i), int(ku_i), tid_ex, track_bank.tracks[tid_ex].xyz))
                        if cand_binds:
                            xyz_b = torch.stack([c[4] for c in cand_binds], dim=0).to(dev)
                            px_b = pu_px[[c[0] for c in cand_binds]]
                            pc_b = xyz_b @ T_pick[:3, :3].t() + T_pick[:3, 3]
                            uv_b = Ku[0, 0] * (pc_b[:, :2] / pc_b[:, 2].clamp_min(1e-6).unsqueeze(-1)) + torch.stack((Ku[0, 2], Ku[1, 2]))
                            ok_b = ((pc_b[:, 2] > 0.05) & ((uv_b - px_b).norm(dim=-1) <= obs_reproj_px)).cpu().tolist()
                            for pos_b, (mi, ka_i, ku_i, tid_ex, _) in enumerate(cand_binds):
                                if not ok_b[pos_b] or track_bank.tracks[tid_ex] is None:
                                    continue
                                tr = track_bank.tracks[tid_ex]
                                fu = d_u_norm[ku_i] if (d_u_norm is not None and ku_i >= 0) else None
                                if u_pick not in tr.obs:
                                    track_bank.add_observation(tid_ex, u_pick, pu_px[mi], feat_u=fu, kp_idx=ku_i)
                                if a not in tr.obs:
                                    track_bank.add_observation(tid_ex, a, pa_px[mi], kp_idx=ka_i)

                        unbound_mi = [
                            mi
                            for mi, (ka_i, ku_i) in enumerate(zip(idx_a_l, idx_u_l))
                            if not (ka_i >= 0 and (a, ka_i) in track_bank.kp_to_track)
                            and not (ku_i >= 0 and (u_pick, ku_i) in track_bank.kp_to_track)
                        ]
                        if not unbound_mi:
                            continue
                        unb_t = torch.tensor(unbound_mi, device=dev, dtype=torch.long)
                        pa_sub, pu_sub = pa_px[unb_t], pu_px[unb_t]
                        idx_a_sub = [idx_a_l[mi] for mi in unbound_mi]
                        idx_u_sub = [idx_u_l[mi] for mi in unbound_mi]
                    else:
                        pa_sub, pu_sub = pa_px, pu_px
                        idx_a_sub = idx_u_sub = None

                    sparse_endpoint = (
                        is_bridge_view
                        or len(track_bank.view_to_tracks.get(a, ())) < 48
                        or len(track_bank.view_to_tracks.get(u_pick, ())) < 48
                    )
                    tri_min_par = 0.8 if sparse_endpoint else 1.5
                    pts_new, ok_new = triangulate_points(
                        pixel_to_norm(pa_sub, Ka), pixel_to_norm(pu_sub, Ku), poses_w2c[a].detach(), T_pick.detach(), min_parallax_deg=tri_min_par, max_reproj_norm=tri_reproj_norm
                    )
                    ok_new = ok_new & (pts_new.norm(dim=-1) < 12.0 * ext)
                    if not ok_new.any():
                        continue
                    ok_i = ok_new.nonzero(as_tuple=False).squeeze(-1)
                    pts_v, px_u_v, px_a_v = pts_new[ok_i].detach(), pu_sub[ok_i], pa_sub[ok_i]
                    ok_i_l = ok_i.cpu().tolist()
                    idx_a_v = [idx_a_sub[oi] for oi in ok_i_l] if idx_a_sub is not None else [-1] * len(ok_i_l)
                    idx_u_v = [idx_u_sub[oi] for oi in ok_i_l] if idx_u_sub is not None else [-1] * len(ok_i_l)

                    has_a_l, has_u_l = [False] * len(ok_i), [False] * len(ok_i)
                    best_a_pos = best_u_pos = None
                    tids_a: list[int] = []
                    tids_u: list[int] = []
                    if idx_a_sub is None or idx_u_sub is None:
                        tids_a, pxs_a_bank, _ = track_bank.get_view_obs(a, device=dev)
                        tids_u, pxs_u_bank, _ = track_bank.get_view_obs(u_pick, device=dev)
                        if pxs_a_bank is not None and pxs_a_bank.numel() > 0:
                            d_a = torch.cdist(px_a_v, pxs_a_bank)
                            ca = d_a < px_merge_thresh
                            has_a_l = ca.any(dim=-1).tolist()
                            best_a_pos = torch.where(ca, d_a, torch.full_like(d_a, 1e6)).argmin(dim=-1).tolist()
                        if pxs_u_bank is not None and pxs_u_bank.numel() > 0:
                            d_u = torch.cdist(px_u_v, pxs_u_bank)
                            cu = d_u < px_merge_thresh
                            has_u_l = cu.any(dim=-1).tolist()
                            best_u_pos = torch.where(cu, d_u, torch.full_like(d_u, 1e6)).argmin(dim=-1).tolist()

                    for ti in range(len(ok_i)):
                        ka_i, ku_i = int(idx_a_v[ti]), int(idx_u_v[ti])
                        if ka_i >= 0 and (a, ka_i) in track_bank.kp_to_track:
                            track_bank.add_observation(track_bank.kp_to_track[(a, ka_i)], u_pick, px_u_v[ti], pt_w=pts_v[ti], kp_idx=ku_i)
                            continue
                        if ku_i >= 0 and (u_pick, ku_i) in track_bank.kp_to_track:
                            track_bank.add_observation(track_bank.kp_to_track[(u_pick, ku_i)], a, px_a_v[ti], pt_w=pts_v[ti], kp_idx=ka_i)
                            continue
                        merged_tid = None
                        if best_a_pos is not None and has_a_l[ti]:
                            merged_tid = tids_a[best_a_pos[ti]]
                        elif best_u_pos is not None and has_u_l[ti]:
                            merged_tid = tids_u[best_u_pos[ti]]
                            track_bank.add_observation(merged_tid, a, px_a_v[ti], pt_w=pts_v[ti], kp_idx=ka_i)
                        if d_u_norm is not None and ku_i >= 0:
                            feat_u = d_u_norm[ku_i]
                        elif d_u_norm is not None:
                            nn_su = int((feats[u_pick].kpts_xy.to(dev) - px_u_v[ti].unsqueeze(0)).norm(dim=-1).argmin().item())
                            feat_u = d_u_norm[nn_su]
                        else:
                            feat_u = F.normalize(feats[u_pick].global_desc.to(dev), dim=0)
                        if merged_tid is not None:
                            track_bank.add_observation(merged_tid, u_pick, px_u_v[ti], pt_w=pts_v[ti], feat_u=feat_u, kp_idx=ku_i)
                        else:
                            obs_kp = {}
                            if ka_i >= 0:
                                obs_kp[a] = ka_i
                            if ku_i >= 0:
                                obs_kp[u_pick] = ku_i
                            track_bank.add_track(_Track(xyz=pts_v[ti].detach(), feat=feat_u.detach(), obs={a: px_a_v[ti].detach(), u_pick: px_u_v[ti].detach()}, obs_kp=obs_kp))
            return wave_vids

        def _view_span_deg() -> float:
            if len(admitted) < 2:
                return 0.0
            axes = F.normalize(torch.stack([poses_w2c[vid][:3, 2].float() for vid in admitted], dim=0), dim=-1)
            return math.degrees(math.acos(float((axes @ axes.t()).min().clamp(-1.0, 1.0).item())))

        for _rnd in range(len(subset_sorted) + 4):
            if not pending:
                break
            frontier_scored: list[tuple[float, int]] = []
            for u in pending:
                tids_u_c: set[int] = set()
                conn_inl = 0
                grid_cells: set[int] = set()
                for a, e in view_adj.get(u, ()):
                    if a not in admitted:
                        continue
                    conn_inl += e.num_inliers
                    cached_kp = edge_kp_cache.get((e.i, e.j))
                    if cached_kp is not None:
                        idx_i_l, idx_j_l, _, grid_i, grid_j = cached_kp
                        idx_al, grid_u = (idx_i_l, grid_j) if e.i == a else (idx_j_l, grid_i)
                        for pos_k, ka in enumerate(idx_al):
                            tid = track_bank.kp_to_track.get((a, ka))
                            if tid is not None and tid not in tids_u_c:
                                tids_u_c.add(tid)
                                grid_cells.add(grid_u[pos_k])
                if tids_u_c or conn_inl > 0 or len(track_bank) >= 8:
                    frontier_scored.append((float(len(tids_u_c)) * (0.5 + 0.5 * float(len(grid_cells)) / 16.0) + 0.05 * float(conn_inl), u))
            frontier_scored.sort(reverse=True)
            frontier_u = [u for _, u in frontier_scored[: max(8, self.cfg.frontier_max_eval)]]

            ready_cands, reserved_cands = [], []
            for u in frontier_u:
                res_u = _try_admit_view(u, retry_mode=False)
                if res_u is None:
                    continue
                tag, T_u, med_px, n_inl, n_beams = res_u
                score_u = float(n_inl) / max(0.35, med_px)
                if tag == "reserve":
                    reserve_events += 1
                    reserved_cands.append((score_u, u, T_u, "admitted_from_reserve", n_inl, n_beams))
                else:
                    ready_cands.append((score_u, u, T_u, "admitted", n_inl, n_beams))

            cur_wave_lim = 1 if (len(admitted) < 12 or len(subset_sorted) <= 16) else (3 if len(admitted) < 24 else max(1, self.cfg.wave_admit_size))
            chosen_wave = []
            if ready_cands:
                ready_cands.sort(reverse=True)
                for score_u, u_p, T_p, st, ni, nb in ready_cands[:cur_wave_lim]:
                    chosen_wave.append((u_p, T_p, st, float(ni) / max(1e-6, score_u), ni, nb))
            elif reserved_cands:
                reserved_cands.sort(reverse=True)
                score_u, u_p, T_p, st, ni, nb = reserved_cands[0]
                chosen_wave.append((u_p, T_p, st, float(ni) / max(1e-6, score_u), ni, nb))
            else:
                # Rank fallback candidates by strongest F-edge connection to admitted views
                fb_scored = []
                for u_c in pending:
                    max_e = max((e.num_inliers for a, e in view_adj.get(u_c, ()) if a in admitted), default=0)
                    if max_e > 0:
                        fb_scored.append((max_e, u_c))
                fb_scored.sort(reverse=True)
                fb_cands = [u_c for _, u_c in fb_scored[:16]] or frontier_u[:8]

                ess_picked = None
                best_ess_score = -1.0
                for u in fb_cands:
                    ec = _try_essential_chain(u)
                    if ec is not None and ec[3] > best_ess_score:
                        best_ess_score = ec[3]
                        ess_picked = (u, ec[0], "admitted_essential", ec[1], ec[2], 1)
                if ess_picked is None:
                    best_rot_score = -1.0
                    best_rot_depth = 1
                    for u in fb_cands:
                        rc = _try_rotation_chain(u)
                        if rc is not None and rc[4] > best_rot_score:
                            best_rot_score = rc[4]
                            best_rot_depth = rc[3]
                            ess_picked = (u, rc[0], "admitted_rot_bridge", rc[1], rc[2], 1)
                    if ess_picked is not None:
                        rot_bridge_depth[ess_picked[0]] = best_rot_depth
                if ess_picked is None:
                    break
                chosen_wave.append(ess_picked)

            wave_views = _admit_and_triangulate_wave(chosen_wave)
            if not wave_views:
                break

            do_global = len(admitted) >= next_global_ba or len(admitted) == len(subset_sorted)
            if (
                (not do_global)
                and len(admitted_history) >= 16
                and (len(admitted) - last_global_ba_n) >= max(16, self.cfg.ba_global_interval)
                and (len(admitted_history) % max(2, self.cfg.loop_closure_interval) == 0)
            ):
                lag = max(10, len(admitted_history) // 6)
                q_desc = F.normalize(feats[wave_views[0]].global_desc.to(dev), dim=0)
                hist_descs = torch.stack([d for _, d in admitted_history[:-lag]], dim=0)
                if float((hist_descs @ q_desc).max().item()) > 0.72:
                    loop_closures += 1
                    do_global = True

            if do_global:
                if len(admitted) >= 32:
                    n_im, _ = fuse_cross_world_edges(
                        track_bank, sub_edges, {}, poses_w2c,
                        lambda vid: _focal_for_view(images, vid, f_cur, dev),
                        max_reproj_px=max(8.0, 0.009 * float(max(w, h))),
                        device=dev,
                    )
                    if n_im > 0:
                        loop_closures += 1
                do_f_ba = use_focal_cal and len(admitted) >= 10 and _view_span_deg() >= 18.0
                f_sc_box: list[float] = []
                ba_reproj = self._run_sparse_ba(
                    poses_w2c, images, track_bank, admitted, anchor_view=s0, scale_ref_view=s1, focal_override=f_cur, max_iters=12, huber_delta_px=max(2.5, 0.004 * float(max(w, h))), loss_type="cauchy" if len(admitted) < 32 else "huber", max_rad=12.0 * ext, max_filter_px=max(4.5, 0.007 * float(max(w, h))), optimize_focal=do_f_ba, focal_scale_out=f_sc_box
                )
                if do_f_ba and f_sc_box and f_cur is not None:
                    f_cur = max(0.45 * float(w), min(2.0 * float(w), f_cur * float(f_sc_box[0])))
                retriangulate_tracks(track_bank, poses_w2c, lambda vid: _focal_for_view(images, vid, f_cur, dev), min_parallax_deg=1.0, max_reproj_px=max(4.0, 0.006 * float(max(w, h))), max_rad=12.0 * ext, device=dev)
                next_global_ba = len(admitted) + max(8, min(self.cfg.ba_global_interval, int(0.45 * len(admitted))))
                last_global_ba_n = len(admitted)
            else:
                nbr_pool = list(wave_views)
                co_scores = []
                for a in admitted:
                    if a in wave_views:
                        continue
                    shared = sum(sub_edges[(min(a, wv), max(a, wv))].num_inliers for wv in wave_views if (min(a, wv), max(a, wv)) in sub_edges)
                    if shared > 0:
                        co_scores.append((shared, a))
                co_scores.sort(reverse=True)
                nbr_pool.extend(a for _, a in co_scores[: max(4, self.cfg.ba_window_size - len(nbr_pool))])
                win_set = set(nbr_pool[: self.cfg.ba_window_size])
                if len(win_set) >= 2:
                    frozen_win = (win_set - set(nbr_pool[: min(len(win_set), len(wave_views) + 6)])) | {s0}
                    if len(frozen_win) < len(win_set):
                        ba_reproj = self._run_sparse_ba(
                            poses_w2c, images, track_bank, admitted, anchor_view=s0, scale_ref_view=s1, focal_override=f_cur, window_views=win_set, frozen_views=frozen_win, max_iters=10, huber_delta_px=max(3.0, 0.004 * float(max(w, h))), max_rad=12.0 * ext, max_filter_px=max(4.5, 0.007 * float(max(w, h)))
                        )

        if pending:
            retry_wave = []
            for u in list(pending):
                res_r = _try_admit_view(u, retry_mode=True)
                if res_r is not None:
                    retry_wave.append((u, res_r[1], "admitted_retry", res_r[2], res_r[3], res_r[4]))
                else:
                    ec = _try_essential_chain(u)
                    if ec is not None:
                        retry_wave.append((u, ec[0], "admitted_essential_retry", ec[1], ec[2], 1))
            if retry_wave:
                _admit_and_triangulate_wave(retry_wave)

        calibrated_focal = f_cur if f_cur is not None else float(meta0.fx_init)
        k1_cal, k2_cal = 0.0, 0.0
        if len(admitted) >= 3:
            if is_final_world:
                n_lm, n_lo = fuse_cross_world_edges(
                    track_bank, sub_edges, {}, poses_w2c,
                    lambda vid: _focal_for_view(images, vid, f_cur, dev),
                    max_reproj_px=max(8.0, 0.009 * float(max(w, h))),
                    device=dev,
                )
                if n_lm > 0 or n_lo > 0:
                    loop_closures += n_lm
                    print(f"[Stage 2/3 LoopTrackFuse1] merges={n_lm} | obs_added={n_lo} | tracks={len(track_bank)}", flush=True)
            do_f_final = use_focal_cal and len(admitted) >= 8 and _view_span_deg() >= 18.0
            f_sc_p1: list[float] = []
            ba_reproj = self._run_sparse_ba(
                poses_w2c, images, track_bank, admitted, anchor_view=s0, scale_ref_view=s1, focal_override=f_cur, max_iters=20 if is_final_world else 14, huber_delta_px=max(2.0, 0.003 * float(max(w, h))), loss_type="cauchy", max_rad=12.0 * ext, max_filter_px=max(3.5, 0.005 * float(max(w, h))), optimize_focal=do_f_final, focal_scale_out=f_sc_p1
            )
            if do_f_final and f_sc_p1 and f_cur is not None:
                f_cur = max(0.45 * float(w), min(2.0 * float(w), f_cur * float(f_sc_p1[0])))
                calibrated_focal = f_cur

            if is_final_world:
                n_lm2, n_lo2 = fuse_cross_world_edges(
                    track_bank, sub_edges, {}, poses_w2c,
                    lambda vid: _focal_for_view(images, vid, f_cur, dev),
                    max_reproj_px=max(4.0, 0.005 * float(max(w, h))),
                    device=dev,
                )
                if n_lm2 > 0 or n_lo2 > 0:
                    loop_closures += n_lm2
                    print(f"[Stage 2/3 LoopTrackFuse2] merges={n_lm2} | obs_added={n_lo2} | tracks={len(track_bank)}", flush=True)
                for edge in [e for (ei, ej), e in sub_edges.items() if ei in admitted and ej in admitted]:
                    a, u_e = edge.i, edge.j
                    Ka, Ku = _focal_for_view(images, a, f_cur, dev), _focal_for_view(images, u_e, f_cur, dev)
                    pa_px, pu_px = edge.pts_i_px.to(dev), edge.pts_j_px.to(dev)
                    if edge.idx_i is not None and edge.idx_j is not None:
                        ia_raw, iu_raw = edge.idx_i.tolist(), edge.idx_j.tolist()
                        unb_e = [mi for mi, (ka_i, ku_i) in enumerate(zip(ia_raw, iu_raw)) if not (ka_i >= 0 and (a, ka_i) in track_bank.kp_to_track) and not (ku_i >= 0 and (u_e, ku_i) in track_bank.kp_to_track)]
                        if not unb_e:
                            continue
                        unb_et = torch.tensor(unb_e, device=dev, dtype=torch.long)
                        pa_sub, pu_sub = pa_px[unb_et], pu_px[unb_et]
                        ia_sub, iu_sub = [ia_raw[mi] for mi in unb_e], [iu_raw[mi] for mi in unb_e]
                    else:
                        pa_sub, pu_sub, ia_sub, iu_sub = pa_px, pu_px, None, None
                    pts_n, ok_n = triangulate_points(
                        pixel_to_norm(pa_sub, Ka), pixel_to_norm(pu_sub, Ku), poses_w2c[a].detach(), poses_w2c[u_e].detach(), min_parallax_deg=1.5, max_reproj_norm=tri_max_reproj_px / max(20.0, calibrated_focal)
                    )
                    ok_n = ok_n & (pts_n.norm(dim=-1) < 12.0 * ext)
                    if not ok_n.any():
                        continue
                    ok_i_l = ok_n.nonzero(as_tuple=False).squeeze(-1).cpu().tolist()
                    d_ue = _get_desc_norm(u_e)
                    for oi in ok_i_l:
                        ka_i = int(ia_sub[oi]) if ia_sub is not None else -1
                        ku_i = int(iu_sub[oi]) if iu_sub is not None else -1
                        if (ka_i >= 0 and (a, ka_i) in track_bank.kp_to_track) or (ku_i >= 0 and (u_e, ku_i) in track_bank.kp_to_track):
                            continue
                        fu = d_ue[ku_i] if (d_ue is not None and ku_i >= 0) else F.normalize(feats[u_e].global_desc.to(dev), dim=0)
                        obs_kp = {}
                        if ka_i >= 0:
                            obs_kp[a] = ka_i
                        if ku_i >= 0:
                            obs_kp[u_e] = ku_i
                        track_bank.add_track(_Track(xyz=pts_n[oi].detach(), feat=fu.detach(), obs={a: pa_sub[oi].detach(), u_e: pu_sub[oi].detach()}, obs_kp=obs_kp))

            retriangulate_tracks(track_bank, poses_w2c, lambda vid: _focal_for_view(images, vid, f_cur, dev), min_parallax_deg=1.0, max_reproj_px=max(2.8, 0.004 * float(max(w, h))), max_rad=12.0 * ext, device=dev)

            f_before = f_cur if f_cur is not None else calibrated_focal
            f_sc_p2: list[float] = []
            dist_p2: list[float] = []
            ba_reproj = self._run_sparse_ba(
                poses_w2c, images, track_bank, admitted, anchor_view=s0, scale_ref_view=s1, focal_override=f_cur, max_iters=30 if is_final_world else 18, huber_delta_px=max(1.2, 0.002 * float(max(w, h))), loss_type="huber", max_rad=12.0 * ext, max_filter_px=max(3.0, 0.004 * float(max(w, h))), optimize_focal=do_f_final, optimize_distortion=(self.cfg.optimize_distortion and is_final_world), focal_scale_out=f_sc_p2, distortion_out=dist_p2
            )
            if do_f_final and f_sc_p2 and f_cur is not None:
                f_cur = max(0.45 * float(w), min(2.0 * float(w), f_before * max(1e-4, float(f_sc_p2[0]))))
                calibrated_focal = f_cur
                ba_reproj_px = ba_reproj * f_before
                ba_reproj = ba_reproj_px / max(10.0, calibrated_focal)
            else:
                ba_reproj_px = ba_reproj * calibrated_focal
            if len(dist_p2) >= 2:
                k1_cal, k2_cal = float(dist_p2[0]), float(dist_p2[1])
        else:
            ba_reproj_px = ba_reproj * calibrated_focal

        for u in pending:
            mu = images.get_meta(u) if hasattr(images, "get_meta") else images.items[u]
            per_view_status.append({"view_idx": u, "name": mu.name, "status": "rejected_unaligned", "loss": None, "alpha_cov": 0.0})
        per_view_status.sort(key=lambda r: r["view_idx"])

        return {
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
            "ba_reproj_px": ba_reproj_px,
            "calibrated_focal_px": calibrated_focal,
            "focal_sweep_px": f_sweep_px,
            "calibrated_k1": k1_cal,
            "calibrated_k2": k2_cal,
            "per_view_status": per_view_status,
        }

    def _build_seed_field(
        self,
        images,
        track_bank: TrackBank,
        poses_w2c: dict[int, Tensor],
        admitted_sorted: list[int],
        *,
        ext: float,
        calibrated_focal: float,
        k1: float,
        k2: float,
        dev: torch.device,
        field_builder: Callable | None = None,
    ):
        v = len(images)
        self.last_track_anchors = export_track_anchors(track_bank, admitted_sorted, max_per_view=256)

        tr_tids_all = [tid for tid, tr in enumerate(track_bank.tracks) if tr is not None]
        if not tr_tids_all:
            tr_xyz_fin = torch.zeros((64, 3), device=dev, dtype=torch.float32)
            tr_active_ids: list[int] = []
        else:
            n_blk_est = self.cfg.num_spatial_blocks if self.cfg.num_spatial_blocks > 0 else max(1, math.ceil(self.cfg.max_gaussians / max(1, self.cfg.block_max_gaussians)))
            seed_cap = min(262_144, max(180_000, n_blk_est * 48_000))
            max_seed_g = min(self.cfg.max_gaussians // 2 if self.cfg.max_gaussians >= 128 else self.cfg.max_gaussians, seed_cap)
            if len(tr_tids_all) > max_seed_g:
                stride_g = max(1, len(tr_tids_all) // max_seed_g)
                tr_active_ids = tr_tids_all[::stride_g][:max_seed_g]
            else:
                tr_active_ids = tr_tids_all
            tr_xyz_fin = torch.stack([track_bank.tracks[tid].xyz for tid in tr_active_ids], dim=0).to(dev, dtype=torch.float32)

        seed_cols = torch.full((tr_xyz_fin.size(0), 3), 0.5, device=dev, dtype=torch.float32)
        if tr_active_ids:
            by_view: dict[int, list[tuple[int, Tensor]]] = {}
            for out_idx, tid in enumerate(tr_active_ids):
                tr = track_bank.tracks[tid]
                if tr is not None and tr.obs:
                    v_obs = next(iter(tr.obs.keys()))
                    by_view.setdefault(v_obs, []).append((out_idx, tr.obs[v_obs]))
            for idx_cv, (v_obs, reqs) in enumerate(by_view.items()):
                img_v = images.get_rgb(v_obs, "full", dev)
                cols = _sample_rgb_at_px(img_v, torch.stack([px for _, px in reqs], dim=0).to(dev))
                seed_cols[torch.tensor([oid for oid, _ in reqs], device=dev, dtype=torch.long)] = cols
                if v >= 256 and hasattr(images, "clear_ram_cache") and (idx_cv + 1) % 64 == 0:
                    images.clear_ram_cache()
            if v >= 256 and hasattr(images, "clear_ram_cache"):
                images.clear_ram_cache()
                gc.collect()
                _trim_linux_heap()

        gen_cpu = torch.Generator(device="cpu").manual_seed(self.cfg.seed)
        xyz_parts, col_parts = [tr_xyz_fin], [seed_cols]
        if tr_xyz_fin.size(0) < 96:
            for _ in range(2):
                xyz_parts.append(tr_xyz_fin + (torch.randn(tr_xyz_fin.shape, generator=gen_cpu) * (0.03 * ext)).to(dev))
                col_parts.append(seed_cols)
        real_means = torch.cat(xyz_parts, dim=0)
        real_cols = torch.cat(col_parts, dim=0)
        if real_means.size(0) >= 256:
            clean_m = clean_sparse_point_cloud(real_means, poses_w2c, ext=ext, min_keep_frac=0.88)
            n_drop_s2 = int((~clean_m).sum().item())
            if n_drop_s2 > 0 and int(clean_m.sum().item()) >= 64:
                real_means = real_means[clean_m]
                real_cols = real_cols[clean_m]
                print(
                    f"[Stage 2/3 OutlierClean] pruned {n_drop_s2:,} flying/isolated SfM outliers ({real_means.size(0):,} clean landmarks kept)",
                    flush=True,
                )
        n_real = real_means.size(0)
        real_scales = estimate_scales_spatial_hash(real_means, ext)

        # Camera-proximity initial scale guard: prevent near-lens grass/wall seeds from creating 100k-px Step-0 walls
        cam_cs_list = [
            -(poses_w2c[vid][:3, :3].detach().float().t() @ poses_w2c[vid][:3, 3].detach().float())
            for vid in admitted_sorted
            if vid in poses_w2c
        ]
        if cam_cs_list:
            cam_cs_all = torch.stack(cam_cs_list, dim=0).to(dev)
            cam_center = cam_cs_all.mean(dim=0)
            cam_rad_max = float((cam_cs_all - cam_center.unsqueeze(0)).norm(dim=-1).max().item())
            cam_sub = cam_cs_all[:: max(1, cam_cs_all.size(0) // 256)][:256]
            d_min_cam = torch.empty(n_real, device=dev, dtype=torch.float32)
            for s0 in range(0, n_real, 16384):
                s1 = min(n_real, s0 + 16384)
                d_min_cam[s0:s1] = torch.cdist(real_means[s0:s1].float(), cam_sub).min(dim=-1).values
            hi_c = 0.20 * max(ext, 1e-3) if n_real < 512 else 0.10 * max(ext, 1e-3)
            near_cap = torch.log((0.15 * d_min_cam).clamp(min=0.002 * max(ext, 1e-3), max=hi_c)).unsqueeze(-1)
            real_scales = torch.minimum(real_scales, near_cap)
        else:
            cam_center = real_means.mean(dim=0) if n_real > 0 else torch.zeros(3, device=dev, dtype=torch.float32)
            cam_rad_max = ext

        # Deterministic far-field Fibonacci sky dome ONLY for small non-MVS scenes;
        # photogrammetry PatchMatch MVS scenes keep 100% pure surface geometry (zero 2000m artificial dome blobs!)
        use_sky_dome = (not bool(getattr(self.cfg, "patchmatch_mvs", True))) or (n_real < 512)
        if use_sky_dome:
            n_shell = min(256, max(32, self.cfg.max_gaussians // 32))
            idx_s = torch.arange(n_shell, device=dev, dtype=torch.float32) + 0.5
            phi_s = torch.acos((1.0 - 2.0 * idx_s / float(n_shell)).clamp(-1.0, 1.0))
            theta_s = idx_s * (math.pi * (1.0 + math.sqrt(5.0)))
            unit_sphere = torch.stack((torch.sin(phi_s) * torch.cos(theta_s), torch.cos(phi_s), torch.sin(phi_s) * torch.sin(theta_s)), dim=-1)
            r_dome = max(2.5 * ext, 1.5 * cam_rad_max) if n_real < 512 else max(5.5 * ext, 2.2 * cam_rad_max)
            shell_means = cam_center.unsqueeze(0) + unit_sphere * float(r_dome)
            s_dome = min(0.80 * max(ext, 1e-3), max(0.08 * max(ext, 1e-3), float(r_dome) * 1.4 / math.sqrt(float(n_shell))))
            shell_scales = torch.full((n_shell, 3), math.log(s_dome), device=dev, dtype=torch.float32)
            sky_col = seed_cols.mean(dim=0)
            if admitted_sorted and n_real >= 512:
                top_cols = []
                for sv in admitted_sorted[:: max(1, len(admitted_sorted) // 12)][:12]:
                    im_q = images.get_rgb(sv, "quarter", dev)
                    top_cols.append(im_q[: max(1, im_q.size(0) // 5)].mean(dim=(0, 1)))
                if top_cols:
                    sky_col = torch.stack(top_cols, dim=0).mean(dim=0)
            shell_cols = sky_col.view(1, 3).expand(n_shell, 3)

            all_means = torch.cat((real_means, shell_means), dim=0)
            all_cols = torch.cat((real_cols, shell_cols), dim=0)
            init_scales = torch.cat((real_scales, shell_scales), dim=0)
            n_all = all_means.size(0)
            init_quats = torch.zeros((n_all, 4), device=dev, dtype=torch.float32)
            init_quats[:, 0] = 1.0
            real_op_val = 0.3 if n_real < 512 else -0.8
            init_op = torch.cat((torch.full((n_real, 1), real_op_val, device=dev), torch.full((n_shell, 1), -1.6, device=dev)), dim=0)
        else:
            all_means = real_means
            all_cols = real_cols
            init_scales = real_scales
            n_all = all_means.size(0)
            init_quats = torch.zeros((n_all, 4), device=dev, dtype=torch.float32)
            init_quats[:, 0] = 1.0
            init_op = torch.full((n_all, 1), -0.4, device=dev, dtype=torch.float32)

        builder = field_builder or _default_build_field
        return builder(
            self.cfg,
            means=all_means,
            quats=init_quats,
            log_scales=init_scales,
            opacity_logits=init_op,
            sh_dc=_rgb_to_sh_dc(all_cols),
            num_views=v,
            init_focal=calibrated_focal,
            k1=k1,
            k2=k2,
            poses_w2c=poses_w2c,
            dev=dev,
        )
