"""Scalable JSTP pose-free aligner: TrackBank, Windowed/Global 2nd-Order LM BA & HierarchicalWorldAligner."""
import gc
import math
import os
from pathlib import Path
from time import perf_counter

import torch
from torch import Tensor
from torch.nn import functional as F

from ..config import JSTP3DGSConfig
from ..geometry import (
    RelativePoseBeam,
    estimate_essential_beams,
    estimate_pnp_beams,
    optimize_sim3_pose_graph,
    pixel_to_norm,
    rotation_angle_deg,
    se3_from_rt,
    se3_invert,
    triangulate_points,
)
from ..hardware import AutoComputeProfile, compute_auto_profile, configure_torch_backends
from ..latent_field import JSTPLatentGaussianField
from ..renderer import _gsplat_available
from ..sensory import EncodedView, JSTPSensoryEncoder, match_pairs_batch_gpu
from ..spatial import (
    apply_sim3_to_points,
    apply_sim3_to_pose_w2c,
    estimate_scales_spatial_hash,
    estimate_sim3_from_poses,
)
from ..v9_primitives import BeatTape, SceneScaleCalibration
from .ba_lm import lm_bundle_adjustment, lm_refine_pose_single
from .matching import (
    build_scene_bow_tfidf_sim,
    decompose_essential_from_F,
    estimate_focal_from_fundamental_edges,
    estimate_fundamental_ransac,
    estimate_homography_inlier_ratio,
    extract_rootsift_keypoints_batch,
    match_rootsift_pairs_gpu,
)
from .tracks import (
    AlignmentReport,
    TrackBank,
    _PairEdge,
    _Track,
    _rgb_to_sh_dc,
    _sample_rgb_at_px,
    _trim_linux_heap,
    fuse_cross_world_edges,
    merge_cross_world_tracks,
    retriangulate_tracks,
)


def _K_from_focal(cx: float, cy: float, fx_px: float, device: torch.device) -> Tensor:
    return torch.tensor(
        [[fx_px, 0.0, cx], [0.0, fx_px, cy], [0.0, 0.0, 1.0]],
        device=device,
        dtype=torch.float32,
    )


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
        pts3d_t,
        pts2d_n,
        wt,
        beam_width=beam_width,
        iters=pnp_iters,
        thresh=pnp_thr_norm,
        min_inliers=min_pnp_inl,
        seed=seed,
    )
    if not pnp_beams:
        return None

    b0 = pnp_beams[0]
    T_ref = lm_refine_pose_single(
        b0.T_w2c,
        pts3d_t[b0.inlier_mask],
        pts2d_n[b0.inlier_mask],
        wt[b0.inlier_mask],
        huber_delta=0.5 * pnp_thr_norm,
        max_iters=12,
    )
    pc = pts3d_t @ T_ref[:3, :3].t() + T_ref[:3, 3]
    zc = pc[:, 2]
    reproj_n = (pc[:, :2] / zc.clamp_min(0.05).unsqueeze(-1) - pts2d_n).norm(dim=-1)
    inl_fin = (zc > 0.05) & (reproj_n < pnp_thr_norm)
    n_inl = int(inl_fin.sum().item())
    if n_inl < min_pnp_inl:
        return None

    T_ref = lm_refine_pose_single(
        T_ref,
        pts3d_t[inl_fin],
        pts2d_n[inl_fin],
        wt[inl_fin],
        huber_delta=0.4 * pnp_thr_norm,
        max_iters=10,
    )
    pc2 = pts3d_t @ T_ref[:3, :3].t() + T_ref[:3, 3]
    zc2 = pc2[:, 2]
    reproj_n2 = (pc2[:, :2] / zc2.clamp_min(0.05).unsqueeze(-1) - pts2d_n).norm(dim=-1)
    inl_fin2 = (zc2 > 0.05) & (reproj_n2 < pnp_thr_norm)
    n_inl2 = int(inl_fin2.sum().item())
    inl_frac = float(n_inl2) / float(max(1, pts3d_t.size(0)))
    if n_inl2 < min_pnp_inl or (inl_frac < 0.25 and n_inl2 < 24):
        return None

    med_px = float(reproj_n2[inl_fin2].median().item()) * eff_f
    if med_px > max_med_reproj_px:
        return None
    ambiguous = (
        not retry_mode
        and len(pnp_beams) >= 2
        and pnp_beams[1].inliers >= max(min_pnp_inl, int(0.85 * n_inl2))
    )
    return ("reserve" if ambiguous else "ready"), T_ref, med_px, n_inl2, len(pnp_beams)


class LocalWorldAligner:
    """JSTP native pose-free geometric SfM + 2nd-order LM Schur BA (zero COLMAP, zero 3D GT)."""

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
        w, h = images.width, images.height
        keep_cpu = v > 32
        store_dev = torch.device("cpu") if keep_cpu else dev

        # Build fused L2-normalized visual retrieval descriptors (JSTP global desc + RootSIFT global desc)
        desc_parts: list[Tensor] = []
        for ev in encoded:
            if ev.sift_global is not None:
                d_cat = torch.cat((ev.desc.float().to(dev), ev.sift_global.float().to(dev)), dim=0)
                desc_parts.append(F.normalize(d_cat, dim=0))
            else:
                desc_parts.append(F.normalize(ev.desc.float().to(dev), dim=0))
        descs = torch.stack(desc_parts, dim=0)  # [V, D_tot]

        pairs: set[tuple[int, int]] = set()
        use_sift = all(ev.sift_xy is not None and ev.sift_desc is not None and ev.sift_score is not None for ev in encoded)
        ts_pos: dict[int, int] = {i: i for i in range(v)}
        if v <= 20:
            for i in range(v):
                for j in range(i + 1, v):
                    pairs.add((i, j))
        else:
            # 1. Multi-stride ring neighbors in filename / EXIF timestamp order
            metas = [images.get_meta(i) if hasattr(images, "get_meta") else images.items[i] for i in range(v)]
            ts_order = [m.index for m in sorted(metas, key=lambda m: (m.exif_timestamp, m.name))]
            ts_pos = {vid: pos for pos, vid in enumerate(ts_order)}
            for pos in range(len(ts_order)):
                vi = ts_order[pos]
                for step in (1, 2, 3, 5, 8, 12):
                    vj = ts_order[(pos + step) % len(ts_order)]
                    if vj != vi:
                        a, b = (vi, vj) if vi < vj else (vj, vi)
                        pairs.add((a, b))

            pos_t = torch.tensor([ts_pos[i] for i in range(v)], device=dev, dtype=torch.long)
            diff_pos = (pos_t.unsqueeze(1) - pos_t.unsqueeze(0)).abs()
            ring_dist = torch.minimum(diff_pos, int(v) - diff_pos)
            nonlocal_ban = (ring_dist <= 12) if v > 28 else torch.eye(v, dtype=torch.bool, device=dev)

            # 2a. Scene-adaptive GPU BoW TF-IDF non-local loop/cross-arc retrieval
            sim_bow = (
                build_scene_bow_tfidf_sim([ev.sift_desc for ev in encoded], dev, num_words=1024, seed=self.cfg.seed)
                if use_sift
                else None
            )
            if sim_bow is not None:
                sim_bow = sim_bow.masked_fill(nonlocal_ban, -1e9)
                valid_bow = int((sim_bow > -1e8).sum(dim=-1).min().item())
                k_bow = min(valid_bow, max(16, int(self.cfg.top_k_neighbors)))
                if k_bow > 0:
                    top_bow = torch.topk(sim_bow, k=k_bow, dim=-1).indices.tolist()
                    for i, nbrs in enumerate(top_bow):
                        for j in nbrs:
                            if j != i:
                                a, b = (i, j) if i < j else (j, i)
                                pairs.add((a, b))

            # 2b. Compact global descriptor non-local retrieval supplement
            k_glob_req = max(8, int(self.cfg.top_k_neighbors) // 2) if sim_bow is not None else min(v - 1, int(self.cfg.top_k_neighbors))
            chunk = 512
            descs_t = descs.t()
            for c0 in range(0, v, chunk):
                c1 = min(v, c0 + chunk)
                sim_c = descs[c0:c1] @ descs_t
                sim_c = sim_c.masked_fill(nonlocal_ban[c0:c1], -1e9)
                valid_g = int((sim_c > -1e8).sum(dim=-1).min().item())
                k_take = min(k_glob_req, valid_g)
                if k_take <= 0:
                    continue
                top_mat = torch.topk(sim_c, k=k_take, dim=-1).indices.tolist()
                for local_i, nbrs in enumerate(top_mat):
                    i = c0 + local_i
                    for j in nbrs:
                        if j != i:
                            a, b = (i, j) if i < j else (j, i)
                            pairs.add((a, b))

        pair_list = sorted(pairs)
        sift_matched: dict[tuple[int, int], tuple[Tensor, Tensor, Tensor, Tensor, Tensor]] = {}
        if use_sift:
            sift_matched = match_rootsift_pairs_gpu(
                [ev.sift_xy for ev in encoded],
                [ev.sift_desc for ev in encoded],
                [ev.sift_score for ev in encoded],
                pair_list,
                dev=dev,
                ratio_thresh=0.80,
                max_matches=self.cfg.max_matches_per_pair,
                batch_size=32,
            )

        # Fallback for tiny synthetic images when RootSIFT finds very few matches on flat/Gaussian blobs
        fallback_pairs: list[tuple[int, int]] = []
        tiny_synth = max(w, h) < 160
        if not use_sift:
            fallback_pairs = pair_list
        elif tiny_synth:
            fallback_pairs = [p for p in pair_list if (p not in sift_matched) or sift_matched[p][2].size(0) < 12]

        jstp_matched: dict[tuple[int, int], tuple[Tensor, Tensor, Tensor]] = {}
        if fallback_pairs:
            match_bs = profile.pair_match_batch if profile is not None else 128
            jstp_matched = match_pairs_batch_gpu(
                encoded,
                fallback_pairs,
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

        f_thresh_px = min(2.0, max(0.9, 0.018 * float(max(w, h)))) if tiny_synth else max(2.0, 0.0028 * float(max(w, h)))
        min_edge_inl = min(self.cfg.min_inliers, 10) if tiny_synth else self.cfg.min_inliers

        edges: dict[tuple[int, int], _PairEdge] = {}

        def _ingest_verified_pairs(
            batch_pairs: list[tuple[int, int]],
            sift_dict: dict[tuple[int, int], tuple[Tensor, Tensor, Tensor, Tensor, Tensor]],
            jstp_dict: dict[tuple[int, int], tuple[Tensor, Tensor, Tensor]],
        ) -> None:
            n_bp = len(batch_pairs)
            log_bp = max(1000, n_bp // 10) if n_bp >= 2000 else 0
            for idx_p, (i, j) in enumerate(batch_pairs):
                if log_bp > 0 and ((idx_p + 1) % log_bp == 0 or (idx_p + 1) == n_bp):
                    print(f"[Stage 1/3 F-RANSAC] {idx_p + 1}/{n_bp} pairs (verified={len(edges)})", flush=True)
                idx_i: Tensor | None = None
                idx_j: Tensor | None = None
                used_sift_pair = False
                if (i, j) in sift_dict and (not tiny_synth or sift_dict[(i, j)][2].size(0) >= 12):
                    idx_i, idx_j, pts_i_d, pts_j_d, w_d = sift_dict[(i, j)]
                    used_sift_pair = True
                elif (i, j) in jstp_dict:
                    pts_i_d, pts_j_d, w_d = jstp_dict[(i, j)]
                else:
                    continue

                pts_i_d = pts_i_d.to(dev)
                pts_j_d = pts_j_d.to(dev)
                w_d = w_d.to(dev)
                if pts_i_d.size(0) < max(8, min_edge_inl):
                    continue

                F_mat, inl_f, n_inl_f = estimate_fundamental_ransac(
                    pts_i_d,
                    pts_j_d,
                    w_d,
                    iters=self.cfg.ransac_iters,
                    thresh_px=f_thresh_px,
                    min_inliers=min_edge_inl,
                    seed=self.cfg.seed + i * 97 + j,
                )

                # Retain normalized-Essential fallback only when F-RANSAC fell slightly below threshold on tiny synthetic scenes
                if F_mat is not None and n_inl_f >= min_edge_inl:
                    pi_in = pts_i_d[inl_f]
                    pj_in = pts_j_d[inl_f]
                    w_in = w_d[inl_f]
                    idx_i_in = idx_i[inl_f.to(idx_i.device)] if (used_sift_pair and idx_i is not None) else None
                    idx_j_in = idx_j[inl_f.to(idx_j.device)] if (used_sift_pair and idx_j is not None) else None
                    pi_n = pixel_to_norm(pi_in, k_cache[i])
                    pj_n = pixel_to_norm(pj_in, k_cache[j])
                    beams = [
                        RelativePoseBeam(
                            T_21=torch.eye(4, dtype=torch.float32, device=store_dev),
                            inlier_mask=torch.ones(n_inl_f, dtype=torch.bool, device=store_dev),
                            inliers=n_inl_f,
                            score=float(w_in.sum().item()),
                            parallax_deg=0.0,
                        )
                    ]
                    edges[(i, j)] = _PairEdge(
                        i=i,
                        j=j,
                        pts_i_px=pi_in.to(store_dev),
                        pts_j_px=pj_in.to(store_dev),
                        pts_i_norm=pi_n.to(store_dev),
                        pts_j_norm=pj_n.to(store_dev),
                        weights=w_in.to(store_dev),
                        beams=beams,
                        idx_i=None if idx_i_in is None else idx_i_in.to(store_dev),
                        idx_j=None if idx_j_in is None else idx_j_in.to(store_dev),
                        F_mat=F_mat.to(store_dev),
                        num_inliers=n_inl_f,
                        homography_ratio=1.0,
                    )
                elif tiny_synth:
                    pi_n = pixel_to_norm(pts_i_d, k_cache[i])
                    pj_n = pixel_to_norm(pts_j_d, k_cache[j])
                    e_beams = estimate_essential_beams(
                        pi_n,
                        pj_n,
                        w_d,
                        beam_width=1,
                        iters=max(96, self.cfg.ransac_iters // 2),
                        thresh=0.018,
                        min_inliers=max(10, min_edge_inl),
                        seed=self.cfg.seed + i * 97 + j,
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
                            idx_i=None if (not used_sift_pair or idx_i is None) else idx_i[inl_b].to(store_dev),
                            idx_j=None if (not used_sift_pair or idx_j is None) else idx_j[inl_b].to(store_dev),
                            F_mat=None,
                            num_inliers=b0.inliers,
                            homography_ratio=0.5,
                        )

        _ingest_verified_pairs(pair_list, sift_matched, jstp_matched)

        # 2-Hop transitive bridge expansion around strong non-local verified edges
        if use_sift and v > 20 and edges:
            strong_lists: dict[int, list[tuple[int, int]]] = {}
            nonlocal_bridges: list[tuple[int, int, int]] = []
            for (ei, ej), e in edges.items():
                strong_lists.setdefault(ei, []).append((e.num_inliers, ej))
                strong_lists.setdefault(ej, []).append((e.num_inliers, ei))
                d_ts = abs(ts_pos[ei] - ts_pos[ej])
                if min(d_ts, int(v) - d_ts) > 12 and e.num_inliers >= 35:
                    nonlocal_bridges.append((e.num_inliers, ei, ej))

            strong_top = {
                u: [nb for _, nb in sorted(lst, reverse=True)[:3]]
                for u, lst in strong_lists.items()
            }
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
                extra_sift = match_rootsift_pairs_gpu(
                    [ev.sift_xy for ev in encoded],
                    [ev.sift_desc for ev in encoded],
                    [ev.sift_score for ev in encoded],
                    extra_pairs,
                    dev=dev,
                    ratio_thresh=0.80,
                    max_matches=self.cfg.max_matches_per_pair,
                    batch_size=32,
                )
                n_before = len(edges)
                _ingest_verified_pairs(extra_pairs, extra_sift, {})
                print(
                    f"[Stage 1/3 BridgeExpand] tested={len(extra_pairs)} | added_F_edges={len(edges) - n_before} | total_F_edges={len(edges)}",
                    flush=True,
                )

        # Evaluate homography ratio ONLY on top-50 edges by inlier count (< 0.1 s total)
        top_keys = sorted(edges.keys(), key=lambda k: edges[k].num_inliers, reverse=True)[:50]
        for k in top_keys:
            e = edges[k]
            if e.F_mat is not None and e.pts_i_px.size(0) >= 12:
                e.homography_ratio = estimate_homography_inlier_ratio(
                    e.pts_i_px.to(dev),
                    e.pts_j_px.to(dev),
                    iters=64,
                    thresh_px=max(2.5, 0.003 * float(max(w, h))),
                    seed=self.cfg.seed + k[0] * 13 + k[1],
                )
        return edges

    def _select_seed_pair(
        self,
        edges: dict[tuple[int, int], _PairEdge],
        images,
        focal_override: float | None,
        dev: torch.device,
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
        norm_deg = {k: float(v) / float(max(1, max_deg)) for k, v in deg.items()}

        cand_edges = sorted(
            edges.values(),
            key=lambda e: float(max(1, e.num_inliers)) * max(0.15, 1.2 - float(e.homography_ratio)),
            reverse=True,
        )[:48]

        f_est = focal_override if focal_override is not None else float(_focal_for_view(images, cand_edges[0].i if cand_edges else 0, None, dev)[0, 0].item())
        max_reproj_px = max(3.0, 0.0045 * float(max(w, h)))
        max_reproj_norm = max_reproj_px / max(50.0, f_est)
        T_eye = torch.eye(4, device=dev, dtype=torch.float32)

        best_tier1_score = -1.0
        best_tier1_pack = None
        best_fallback_score = -1.0
        best_fallback_pack = None

        for edge in cand_edges:
            pi_px = edge.pts_i_px.to(dev)
            pj_px = edge.pts_j_px.to(dev)
            Ki = _focal_for_view(images, edge.i, focal_override, dev)
            Kj = _focal_for_view(images, edge.j, focal_override, dev)
            pi_n = pixel_to_norm(pi_px, Ki)
            pj_n = pixel_to_norm(pj_px, Kj)

            if edge.F_mat is not None:
                T_rel, _, par_deg = decompose_essential_from_F(edge.F_mat.to(dev), Ki, Kj, pi_px, pj_px)
            else:
                T_rel = edge.beams[0].T_21.to(dev)
                par_deg = edge.beams[0].parallax_deg

            pts3d, ok = triangulate_points(
                pi_n,
                pj_n,
                T_eye,
                T_rel,
                min_parallax_deg=0.5,
                max_reproj_norm=max_reproj_norm,
            )
            n_tri = int(ok.sum().item())
            if n_tri < 6:
                continue
            med_depth = float(pts3d[ok, 2].median().item())
            if not math.isfinite(med_depth) or med_depth <= 0.05:
                continue

            if edge.F_mat is not None and n_tri >= 6:
                c2 = -(T_rel[:3, :3].t() @ T_rel[:3, 3])
                v1 = pts3d[ok]
                v2 = pts3d[ok] - c2.unsqueeze(0)
                cos_p = ((v1 * v2).sum(-1) / (v1.norm(dim=-1) * v2.norm(dim=-1)).clamp_min(1e-8)).clamp(-1.0, 1.0)
                par_deg = float(torch.acos(cos_p).median().item() * (180.0 / math.pi))

            par_score = min(1.0, max(0.05, par_deg / 14.0))
            if par_deg > 45.0:
                par_score *= 0.65
            depth_penalty = ((12.0 / med_depth) ** 2) if med_depth > 12.0 else 1.0

            pi_ok = pi_px[ok]
            span_x = float(pi_ok[:, 0].std().item()) / max(1.0, float(w))
            span_y = float(pi_ok[:, 1].std().item()) / max(1.0, float(h))
            spread_bonus = 0.5 + min(1.5, 4.0 * math.sqrt(max(1e-6, span_x * span_y)))
            nonplanar_bonus = max(0.3, 1.25 - float(edge.homography_ratio))
            n_common = len(adj.get(edge.i, set()) & adj.get(edge.j, set()))
            centrality_bonus = (
                0.5 + 0.5 * math.sqrt(max(1e-6, norm_deg.get(edge.i, 0.0) * norm_deg.get(edge.j, 0.0)))
            ) * (1.0 + 0.12 * min(6, n_common))

            score = float(n_tri) * par_score * depth_penalty * spread_bonus * nonplanar_bonus * centrality_bonus
            pack = (edge, T_rel, pts3d, ok)
            if 5.0 <= par_deg <= 42.0 and float(edge.homography_ratio) < 0.85 and med_depth <= 12.0:
                if score > best_tier1_score:
                    best_tier1_score = score
                    best_tier1_pack = pack
            if score > best_fallback_score:
                best_fallback_score = score
                best_fallback_pack = pack

        if best_tier1_pack is not None:
            return best_tier1_pack
        if best_fallback_pack is not None:
            return best_fallback_pack
        raise RuntimeError(
            "LocalWorldAligner could not find any image pair with sufficient parallax & geometric inliers."
        )

    def _gather_pnp_correspondences(
        self,
        u: int,
        admitted: set[int],
        sub_edges: dict[tuple[int, int], _PairEdge],
        track_bank: TrackBank,
        encoded: list[EncodedView],
        images,
        dev: torch.device,
        adj_edges: list[tuple[int, _PairEdge]] | None = None,
        edge_kp_cache: dict[tuple[int, int], tuple[list[int], list[int], list[float], list[int], list[int]]] | None = None,
    ) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
        """Gather deduplicated 3D-2D matches for candidate view u via O(1) kp_to_track + spatial fallback."""
        seen_pairs: dict[tuple[int, int], tuple[float, Tensor, Tensor, int]] = {}
        seen_tids_best: dict[int, tuple[float, Tensor, Tensor, int]] = {}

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
            idx_a = (edge.idx_i if edge.i == a else edge.idx_j)
            idx_u = (edge.idx_j if edge.i == a else edge.idx_i)

            matched_via_kp = False
            cached_kp = edge_kp_cache.get((edge.i, edge.j)) if edge_kp_cache is not None else None
            if cached_kp is not None or (idx_a is not None and idx_u is not None):
                if cached_kp is not None:
                    c_idx_i, c_idx_j, ew_list, _, _ = cached_kp
                    idx_a_list, idx_u_list = (c_idx_i, c_idx_j) if edge.i == a else (c_idx_j, c_idx_i)
                else:
                    idx_a_list = idx_a.tolist()
                    idx_u_list = idx_u.tolist()
                    ew_list = edge.weights.tolist()
                for m_i in range(len(idx_a_list)):
                    tid = track_bank.kp_to_track.get((a, int(idx_a_list[m_i])))
                    if tid is None:
                        continue
                    tr = track_bank.tracks[tid]
                    if tr is None:
                        continue
                    matched_via_kp = True
                    ku = int(idx_u_list[m_i])
                    w_m = float(ew_list[m_i])
                    prev = seen_pairs.get((tid, ku))
                    if prev is None or w_m > prev[0]:
                        seen_pairs[(tid, ku)] = (w_m, tr.xyz, pu_px[m_i], ku)
                    prev_t = seen_tids_best.get(tid)
                    if prev_t is None or w_m > prev_t[0]:
                        seen_tids_best[tid] = (w_m, tr.xyz, pu_px[m_i], ku)

            if not matched_via_kp or idx_a is None:
                ew = edge.weights.to(dev)
                tids_a, t_pxs_a, t_xyzs_a = track_bank.get_view_obs(a, device=dev)
                if t_pxs_a is not None and t_xyzs_a is not None and t_pxs_a.numel() > 0:
                    dists = torch.cdist(pa_px, t_pxs_a)
                    md, mi = dists.min(dim=-1)
                    hit = md < max(3.5, 0.012 * float(images.width))
                    if hit.any():
                        hit_i = hit.nonzero(as_tuple=False).squeeze(-1)
                        ew_l = ew[hit_i].tolist()
                        mi_l = mi[hit_i].tolist()
                        for pos_h, hi in enumerate(hit_i.tolist()):
                            tid = tids_a[mi_l[pos_h]]
                            w_m = float(ew_l[pos_h])
                            ku = int(idx_u[hi].item()) if idx_u is not None else -1
                            prev_t = seen_tids_best.get(tid)
                            if prev_t is None or w_m > prev_t[0]:
                                seen_tids_best[tid] = (w_m, t_xyzs_a[mi_l[pos_h]], pu_px[hi], ku)

        pts3d_list: list[Tensor] = []
        pts2d_list: list[Tensor] = []
        w_vals: list[float] = []
        tid_list: list[int] = []
        ku_list: list[int] = []

        for tid, (w_m, xyz_t, px_t, ku) in seen_tids_best.items():
            pts3d_list.append(xyz_t.to(dev, dtype=torch.float32))
            pts2d_list.append(px_t.to(dev, dtype=torch.float32))
            w_vals.append(float(w_m))
            tid_list.append(tid)
            ku_list.append(ku)

        # Direct RootSIFT / feature track matching when edge links give fewer than 20 matches
        if len(pts3d_list) < 20 and len(track_bank) >= 8:
            tr_tids, tr_xyz_all, tr_feat_all = track_bank.all_active(device=dev)
            ev_u = encoded[u]
            use_rs = ev_u.sift_desc is not None and ev_u.sift_xy is not None and tr_feat_all.size(1) == ev_u.sift_desc.size(1)
            u_feat = F.normalize((ev_u.sift_desc if use_rs else ev_u.kpts_feat).to(dev, dtype=torch.float32), dim=-1)
            u_xy = (ev_u.sift_xy if use_rs else ev_u.kpts_xy).to(dev, dtype=torch.float32)
            if u_feat.size(0) >= 8 and tr_feat_all.size(0) >= 8 and tr_feat_all.size(1) == u_feat.size(1):
                tr_feat_n = F.normalize(tr_feat_all.float(), dim=-1)
                # Cap track bank chunk if huge to stay fast
                if tr_feat_n.size(0) > 6000:
                    stride = max(1, tr_feat_n.size(0) // 6000)
                    tr_tids_sub = tr_tids[::stride]
                    tr_xyz_sub = tr_xyz_all[::stride]
                    tr_feat_sub = tr_feat_n[::stride]
                else:
                    tr_tids_sub, tr_xyz_sub, tr_feat_sub = tr_tids, tr_xyz_all, tr_feat_n
                sim = u_feat @ tr_feat_sub.t()
                top2_u = torch.topk(sim, k=2, dim=1)
                best_tr = top2_u.indices[:, 0]
                c1 = top2_u.values[:, 0]
                c2 = top2_u.values[:, 1]
                best_kp = sim.argmax(dim=0)
                kp_ids = torch.arange(u_feat.size(0), device=dev)
                d1_sq = (2.0 - 2.0 * c1.clamp(-1.0, 1.0)).clamp_min(1e-7)
                d2_sq = (2.0 - 2.0 * c2.clamp(-1.0, 1.0)).clamp_min(1e-7)
                good = (best_kp[best_tr] == kp_ids) & (d1_sq < (0.80 ** 2) * d2_sq) & (c1 > 0.62)
                for ki in good.nonzero(as_tuple=False).squeeze(-1).tolist():
                    t_loc = int(best_tr[ki].item())
                    tid = tr_tids_sub[t_loc]
                    if tid not in seen_tids_best:
                        pts3d_list.append(tr_xyz_sub[t_loc])
                        pts2d_list.append(u_xy[ki])
                        w_vals.append(float(c1[ki].item()))
                        tid_list.append(tid)
                        ku_list.append(ki if use_rs else -1)

        if not pts3d_list:
            return None, None, None, None, None
        return (
            torch.stack(pts3d_list, dim=0),
            torch.stack(pts2d_list, dim=0),
            torch.tensor(w_vals, device=dev, dtype=torch.float32),
            torch.tensor(tid_list, device=dev, dtype=torch.long),
            torch.tensor(ku_list, device=dev, dtype=torch.long),
        )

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
        field: JSTPLatentGaussianField | None = None,
        local_slot_map: dict[int, int] | None = None,
        tape: BeatTape | None = None,
        optimize_focal: bool = False,
        optimize_distortion: bool = False,
        focal_scale_out: list[float] | None = None,
    ) -> float:
        """Run 2nd-order float64 LM + Schur-complement BA on TrackBank & sync poses/tracks."""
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
        k_stack = torch.stack([_focal_for_view(images, vid, focal_override, dev) for vid in solve_sorted], dim=0)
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
        mean_f = float(fx_tab.mean().clamp_min(20.0).item())
        delta_norm = float(huber_delta_px) / mean_f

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
            focal_scale_out=f_scale_local,
            distortion_out=dist_local,
        )
        f_scale = float(f_scale_local[0]) if f_scale_local else 1.0
        k1 = float(dist_local[0]) if len(dist_local) >= 2 else 0.0
        k2 = float(dist_local[1]) if len(dist_local) >= 2 else 0.0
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
            a_o = pc_obs[:, 0] / z_obs.clamp_min(0.05)
            b_o = pc_obs[:, 1] / z_obs.clamp_min(0.05)
            r2_o = a_o * a_o + b_o * b_o
            d_o = 1.0 + k1 * r2_o + k2 * (r2_o * r2_o)
            uv_p = f_scale * d_o.unsqueeze(-1) * torch.stack((a_o, b_o), dim=-1)
            px_err = ((uv_p - obs_uv_norm) * fx_tab[v_loc_t].unsqueeze(-1)).norm(dim=-1)
            px_err = torch.where(zok_obs, px_err, torch.full_like(px_err, 1e6))

            tr_zok_cnt = torch.zeros(len(active_tids), dtype=torch.long, device=dev)
            tr_zok_cnt.scatter_add_(0, obs_pt_idx_t, zok_obs.long())
            inlier_obs_cnt = torch.zeros(len(active_tids), dtype=torch.long, device=dev)
            inlier_obs_cnt.scatter_add_(0, obs_pt_idx_t, (zok_obs & (px_err <= max_filter_px)).long())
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
        focal_override_init: float | None = None,
    ) -> dict:
        """Align a single world via geometric SfM, focal self-calibration & 2nd-order LM Schur BA."""
        dev = images.device
        w, h = images.width, images.height
        subset_sorted = sorted(subset_views)
        subset_set = set(subset_sorted)
        local_slot_map = {vid: slot for slot, vid in enumerate(subset_sorted)}
        sub_edges = {k: e for k, e in all_edges.items() if k[0] in subset_set and k[1] in subset_set}
        view_adj: dict[int, list[tuple[int, _PairEdge]]] = {}
        for (ei, ej), edge_ij in sub_edges.items():
            view_adj.setdefault(ei, []).append((ej, edge_ij))
            view_adj.setdefault(ej, []).append((ei, edge_ij))
        edge_kp_cache: dict[tuple[int, int], tuple[list[int], list[int], list[float], list[int], list[int]]] = {}
        inv_w8 = 8.0 / max(1.0, float(w))
        inv_h8 = 8.0 / max(1.0, float(h))
        for k_e, edge_e in sub_edges.items():
            if edge_e.idx_i is not None and edge_e.idx_j is not None:
                idx_i_l = edge_e.idx_i.tolist()
                idx_j_l = edge_e.idx_j.tolist()
                ew_l = edge_e.weights.tolist()
                pi_l = edge_e.pts_i_px.tolist()
                pj_l = edge_e.pts_j_px.tolist()
                grid_i = [min(7, max(0, int(y * inv_h8))) * 8 + min(7, max(0, int(x * inv_w8))) for x, y in pi_l]
                grid_j = [min(7, max(0, int(y * inv_h8))) * 8 + min(7, max(0, int(x * inv_w8))) for x, y in pj_l]
                edge_kp_cache[k_e] = (idx_i_l, idx_j_l, ew_l, grid_i, grid_j)
        sift_desc_norm_cache: dict[int, Tensor | None] = {}

        def _get_sift_desc_norm(vid: int) -> Tensor | None:
            if vid not in sift_desc_norm_cache:
                ev_v = encoded[vid]
                if ev_v.sift_desc is not None and ev_v.sift_desc.size(0) > 0:
                    sift_desc_norm_cache[vid] = F.normalize(ev_v.sift_desc.to(dev, dtype=torch.float32), dim=-1)
                else:
                    sift_desc_norm_cache[vid] = None
            return sift_desc_norm_cache[vid]

        meta0 = images.get_meta(subset_sorted[0]) if hasattr(images, "get_meta") else images.items[subset_sorted[0]]
        focal_source = getattr(meta0, "focal_source", "default")
        use_focal_cal = focal_source == "default"
        f_sweep_px = float(meta0.fx_init)
        f_cur: float | None = None

        if use_focal_cal and focal_override_init is not None:
            f_sweep_px = float(focal_override_init)
            f_cur = float(focal_override_init)
        elif use_focal_cal and len(subset_sorted) >= 6:
            f_est, f_cost = estimate_focal_from_fundamental_edges(sub_edges, w, h, dev=dev)
            if 10.0 <= f_est <= 5.0 * float(max(w, h)):
                f_sweep_px = f_est
                f_cur = f_est
                print(
                    f"[Stage 2/3 FocalSweep] default {meta0.fx_init:.1f} -> {f_sweep_px:.1f} px (cost={f_cost:.4f})",
                    flush=True,
                )
        elif not use_focal_cal:
            f_cur = None

        seed_edge, T1_raw, pts3d_raw, ok_tri = self._select_seed_pair(sub_edges, images, f_cur, dev)
        s0, s1 = seed_edge.i, seed_edge.j
        T0_raw = torch.eye(4, device=dev, dtype=torch.float32)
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

        ext = max(1.0, float(cal.extent_unit.item()) / base_u)
        keep_pts = pts3d_norm.norm(dim=-1) < (12.0 * ext)
        if int(keep_pts.sum().item()) >= 6:
            pts3d_norm = pts3d_norm[keep_pts]
            ok_idx = ok_tri.nonzero(as_tuple=False).squeeze(-1)[keep_pts]
        else:
            ok_idx = ok_tri.nonzero(as_tuple=False).squeeze(-1)

        p0_px = seed_edge.pts_i_px.to(dev)[ok_idx]
        p1_px = seed_edge.pts_j_px.to(dev)[ok_idx]
        idx0_kp = None if seed_edge.idx_i is None else seed_edge.idx_i.to(dev)[ok_idx].tolist()
        idx1_kp = None if seed_edge.idx_j is None else seed_edge.idx_j.to(dev)[ok_idx].tolist()

        track_bank = TrackBank()
        ev_s0 = encoded[s0]
        use_sift_s0 = ev_s0.sift_desc is not None and ev_s0.sift_desc.size(0) > 0
        for k_idx in range(len(pts3d_norm)):
            px0 = p0_px[k_idx]
            px1 = p1_px[k_idx]
            k0 = int(idx0_kp[k_idx]) if idx0_kp is not None else -1
            k1 = int(idx1_kp[k_idx]) if idx1_kp is not None else -1
            if use_sift_s0 and k0 >= 0:
                feat = F.normalize(ev_s0.sift_desc[k0].to(dev, dtype=torch.float32), dim=0)
            elif use_sift_s0 and ev_s0.sift_xy is not None:
                nn_s0 = int((ev_s0.sift_xy.to(dev) - px0.unsqueeze(0)).norm(dim=-1).argmin().item())
                feat = F.normalize(ev_s0.sift_desc[nn_s0].to(dev, dtype=torch.float32), dim=0)
            elif ev_s0.feat4 is not None:
                f4_s0 = ev_s0.feat4
                gx = int((px0[0] * f4_s0.size(2) / w).clamp(0, f4_s0.size(2) - 1).item())
                gy = int((px0[1] * f4_s0.size(1) / h).clamp(0, f4_s0.size(1) - 1).item())
                feat = F.normalize(f4_s0[:, gy, gx].to(dev), dim=0)
            else:
                kpts_s0 = ev_s0.kpts_xy.to(dev)
                nn_k = int((kpts_s0 - px0.unsqueeze(0)).norm(dim=-1).argmin().item())
                feat = F.normalize(ev_s0.kpts_feat[nn_k].to(dev, dtype=torch.float32), dim=0)
            obs_kp = {}
            if k0 >= 0:
                obs_kp[s0] = k0
            if k1 >= 0:
                obs_kp[s1] = k1
            track_bank.add_track(
                _Track(xyz=pts3d_norm[k_idx].detach(), feat=feat.detach(), obs={s0: px0, s1: px1}, obs_kp=obs_kp)
            )

        poses_w2c: dict[int, Tensor] = {s0: T0_norm, s1: T1_norm}
        admitted = {s0, s1}
        tape = BeatTape()
        dummy_rgb = torch.zeros((0, 0, 3), dtype=torch.float32)
        tape.append(s0, meta0.name, images.items[s0].rgb_quarter if len(subset_sorted) <= 64 else dummy_rgb, T0_norm, encoded[s0].desc)
        m1 = images.get_meta(s1) if hasattr(images, "get_meta") else images.items[s1]
        tape.append(s1, m1.name, images.items[s1].rgb_quarter if len(subset_sorted) <= 64 else dummy_rgb, T1_norm, encoded[s1].desc)

        ba_reproj = self._run_sparse_ba(
            poses_w2c,
            images,
            track_bank,
            admitted,
            anchor_view=s0,
            scale_ref_view=s1,
            focal_override=f_cur,
            max_iters=12,
            huber_delta_px=max(2.5, 0.004 * float(max(w, h))),
            max_rad=12.0 * ext,
            max_filter_px=max(4.5, 0.008 * float(max(w, h))),
            tape=tape,
        )

        pending = [i for i in subset_sorted if i not in admitted]
        reserve_events = 0
        loop_closures = 0
        per_view_status = [
            {"view_idx": s0, "name": meta0.name, "status": "admitted_seed", "loss": 0.0, "alpha_cov": 1.0},
            {"view_idx": s1, "name": m1.name, "status": "admitted_seed", "loss": 0.0, "alpha_cov": 1.0},
        ]

        tiny_scene = len(subset_sorted) < 20 or max(w, h) < 160
        if max(w, h) < 160:
            pnp_thresh_px = max(1.1, 0.022 * float(max(w, h)))
            max_med_reproj_px = max(0.9, 0.016 * float(max(w, h)))
        else:
            pnp_thresh_px = max(3.5, 0.006 * float(max(w, h)))
            max_med_reproj_px = max(4.0, 0.007 * float(max(w, h)))
        min_pnp_inl = 6 if tiny_scene else 12
        px_merge_thresh = max(1.5, 0.003 * float(w))
        tri_max_reproj_px = max(1.5, 0.018 * float(max(w, h))) if max(w, h) < 160 else max(3.0, 0.0045 * float(max(w, h)))

        next_global_ba = 6
        last_global_ba_n = 2
        max_rounds = len(subset_sorted) + 4

        def _try_admit_view(u: int, *, retry_mode: bool = False) -> tuple[str, Tensor, float, int, int] | None:
            pts3d_t, pts2d_t, wt, _, _ = self._gather_pnp_correspondences(
                u, admitted, sub_edges, track_bank, encoded, images, dev, adj_edges=view_adj.get(u, ()), edge_kp_cache=edge_kp_cache
            )
            eff_f = f_cur if f_cur is not None else float(_focal_for_view(images, u, None, dev)[0, 0].item())
            Ku = _focal_for_view(images, u, f_cur, dev)
            return _solve_pnp_with_lm_refine(
                pts3d_t,
                pts2d_t,
                wt,
                Ku,
                eff_f,
                pnp_thresh_px=pnp_thresh_px,
                max_med_reproj_px=max_med_reproj_px,
                min_pnp_inl=min_pnp_inl,
                beam_width=self.cfg.beam_width,
                pnp_iters=self.cfg.pnp_iters,
                seed=self.cfg.seed + u * 31,
                retry_mode=retry_mode,
            )

        def _try_essential_chain(u: int) -> tuple[Tensor, float, int] | None:
            T_eye = torch.eye(4, device=dev, dtype=torch.float32)
            Ku = _focal_for_view(images, u, f_cur, dev)
            eff_f = float(Ku[0, 0].item())
            pts3d_u, pts2d_u, _, _, _ = self._gather_pnp_correspondences(
                u, admitted, sub_edges, track_bank, encoded, images, dev, adj_edges=view_adj.get(u, ()), edge_kp_cache=edge_kp_cache
            )
            best_score = -1.0
            best_pack = None
            min_ess_edge = 18 if max(w, h) < 160 else max(45, 2 * min_pnp_inl)
            min_tr_req = max(6, min_pnp_inl // 2)
            for a in sorted(admitted):
                key = (a, u) if a < u else (u, a)
                edge = sub_edges.get(key)
                if edge is None or edge.F_mat is None or edge.num_inliers < min_ess_edge:
                    continue
                Ka = _focal_for_view(images, a, f_cur, dev)
                Ta = poses_w2c[a].detach().to(dev)
                _, _, tr_a_xyz = track_bank.get_view_obs(a, device=dev)
                if tr_a_xyz is None or tr_a_xyz.size(0) < 4:
                    _, tr_a_xyz, _ = track_bank.all_active(device=dev)
                d_world = 3.0 * ext
                if tr_a_xyz is not None and tr_a_xyz.size(0) >= 4:
                    pc_a = tr_a_xyz @ Ta[:3, :3].t() + Ta[:3, 3]
                    za = pc_a[:, 2]
                    if int((za > 0.05).sum().item()) >= 4:
                        d_world = float(za[za > 0.05].median().item())

                pa_px = (edge.pts_i_px if edge.i == a else edge.pts_j_px).to(dev)
                pu_px = (edge.pts_j_px if edge.i == a else edge.pts_i_px).to(dev)
                if edge.F_mat is not None:
                    F_use = edge.F_mat.to(dev) if edge.i == a else edge.F_mat.to(dev).t()
                    T_rel, _, par_deg = decompose_essential_from_F(F_use, Ka, Ku, pa_px, pu_px)
                else:
                    T_rel = edge.beams[0].T_21.to(dev) if edge.i == a else se3_invert(edge.beams[0].T_21.to(dev))
                    par_deg = float(edge.beams[0].parallax_deg)
                if max(w, h) >= 160 and par_deg < 3.0:
                    continue

                pa_n = pixel_to_norm(pa_px, Ka)
                pu_n = pixel_to_norm(pu_px, Ku)
                pts_r, ok_r = triangulate_points(
                    pa_n, pu_n, T_eye, T_rel, min_parallax_deg=0.5, max_reproj_norm=max_med_reproj_px / max(20.0, eff_f)
                )
                z_ok_r = ok_r & (pts_r[:, 2] > 0.05)
                n_ok = int(z_ok_r.sum().item())
                if n_ok < max(min_pnp_inl, int(0.50 * pa_px.size(0))):
                    continue
                d_rel = float(pts_r[z_ok_r, 2].median().item())
                if d_rel > 0.05:
                    rel_scale = max(0.05, min(20.0, d_world / d_rel))
                    T_rel = T_rel.clone()
                    T_rel[:3, 3] = T_rel[:3, 3] * rel_scale
                T_prop = T_rel @ Ta
                # Unconditionally verify 3D track consistency on established worlds (prevents scale/orientation leaps)
                if len(admitted) >= 12:
                    if pts3d_u is None or pts2d_u is None or pts3d_u.size(0) < min_tr_req:
                        continue
                    pc_chk = pts3d_u @ T_prop[:3, :3].t() + T_prop[:3, 3]
                    zc_chk = pc_chk[:, 2]
                    uv_chk = eff_f * (pc_chk[:, :2] / zc_chk.clamp_min(0.05).unsqueeze(-1)) + torch.stack((Ku[0, 2], Ku[1, 2]))
                    n_tr_ok = int(((zc_chk > 0.05) & ((uv_chk - pts2d_u).norm(dim=-1) < pnp_thresh_px)).sum().item())
                    if n_tr_ok < min_tr_req:
                        continue
                elif pts3d_u is not None and pts2d_u is not None and pts3d_u.size(0) >= min_pnp_inl:
                    pc_chk = pts3d_u @ T_prop[:3, :3].t() + T_prop[:3, 3]
                    zc_chk = pc_chk[:, 2]
                    uv_chk = eff_f * (pc_chk[:, :2] / zc_chk.clamp_min(0.05).unsqueeze(-1)) + torch.stack((Ku[0, 2], Ku[1, 2]))
                    n_tr_ok = int(((zc_chk > 0.05) & ((uv_chk - pts2d_u).norm(dim=-1) < pnp_thresh_px)).sum().item())
                    if n_tr_ok < max(4, min_pnp_inl // 2):
                        continue
                if float(n_ok) > best_score:
                    best_score = float(n_ok)
                    best_pack = (T_prop, 1.5, n_ok)
            return best_pack

        def _admit_and_triangulate_wave(wave_items: list[tuple[int, Tensor, str, float, int, int]]) -> list[int]:
            wave_vids: list[int] = []
            for u_pick, T_pick, status_tag, med_px, n_inl, n_beams in wave_items:
                poses_w2c[u_pick] = T_pick.detach()
                admitted.add(u_pick)
                if u_pick in pending:
                    pending.remove(u_pick)
                wave_vids.append(u_pick)
                mu = images.get_meta(u_pick) if hasattr(images, "get_meta") else images.items[u_pick]
                tape.append(
                    u_pick,
                    mu.name,
                    images.items[u_pick].rgb_quarter if len(subset_sorted) <= 64 else dummy_rgb,
                    T_pick,
                    encoded[u_pick].desc,
                )
                per_view_status.append(
                    {
                        "view_idx": u_pick,
                        "name": mu.name,
                        "status": status_tag,
                        "loss": round(med_px, 3),
                        "alpha_cov": 1.0,
                        "inliers": n_inl,
                        "beams_tested": n_beams,
                    }
                )

                # Bind existing tracks & triangulate new 3D tracks along all verified edges (a, u_pick)
                Ku = _focal_for_view(images, u_pick, f_cur, dev)
                eff_f = float(Ku[0, 0].item())
                tri_reproj_norm = tri_max_reproj_px / max(20.0, eff_f)
                obs_reproj_px = max(4.0, pnp_thresh_px)

                ev_u = encoded[u_pick]
                sift_u_norm = _get_sift_desc_norm(u_pick)

                for a, edge in view_adj.get(u_pick, ()):
                    if a == u_pick or a not in admitted:
                        continue

                    Ka = _focal_for_view(images, a, f_cur, dev)
                    pa_px = (edge.pts_i_px if edge.i == a else edge.pts_j_px).to(dev)
                    pu_px = (edge.pts_j_px if edge.i == a else edge.pts_i_px).to(dev)
                    idx_a = edge.idx_i if edge.i == a else edge.idx_j
                    idx_u = edge.idx_j if edge.i == a else edge.idx_i

                    # Vectorized reprojection verification before binding existing tracks (zero per-point .item() syncs)
                    if idx_a is not None and idx_u is not None:
                        idx_a_l = idx_a.tolist()
                        idx_u_l = idx_u.tolist()
                        cand_binds: list[tuple[int, int, int, int, Tensor]] = []
                        for mi in range(len(idx_a_l)):
                            ka_i = int(idx_a_l[mi])
                            ku_i = int(idx_u_l[mi])
                            tid_existing = track_bank.kp_to_track.get((a, ka_i))
                            if tid_existing is None:
                                tid_existing = track_bank.kp_to_track.get((u_pick, ku_i))
                            if tid_existing is not None:
                                tr = track_bank.tracks[tid_existing]
                                if tr is not None:
                                    cand_binds.append((mi, ka_i, ku_i, tid_existing, tr.xyz))
                        if cand_binds:
                            xyz_b = torch.stack([c[4] for c in cand_binds], dim=0).to(dev)
                            px_b = pu_px[[c[0] for c in cand_binds]]
                            pc_b = xyz_b @ T_pick[:3, :3].t() + T_pick[:3, 3]
                            z_b = pc_b[:, 2]
                            uv_b = Ku[0, 0] * (pc_b[:, :2] / z_b.clamp_min(1e-6).unsqueeze(-1)) + torch.stack((Ku[0, 2], Ku[1, 2]))
                            ok_b = ((z_b > 0.05) & ((uv_b - px_b).norm(dim=-1) <= obs_reproj_px)).cpu().tolist()
                            for pos_b, (mi, ka_i, ku_i, tid_existing, _) in enumerate(cand_binds):
                                if not ok_b[pos_b]:
                                    continue
                                tr = track_bank.tracks[tid_existing]
                                if tr is None:
                                    continue
                                fu = sift_u_norm[ku_i] if (sift_u_norm is not None and ku_i >= 0) else None
                                if u_pick not in tr.obs:
                                    track_bank.add_observation(
                                        tid_existing, u_pick, pu_px[mi], feat_u=fu, kp_idx=ku_i
                                    )
                                if a not in tr.obs:
                                    track_bank.add_observation(tid_existing, a, pa_px[mi], kp_idx=ka_i)

                    # Skip already-bound keypoints before triangulation & cdist deduplication
                    if idx_a is not None and idx_u is not None:
                        unbound_mi = [
                            mi
                            for mi, (ka_i, ku_i) in enumerate(zip(idx_a_l, idx_u_l))
                            if not (ka_i >= 0 and (a, ka_i) in track_bank.kp_to_track)
                            and not (ku_i >= 0 and (u_pick, ku_i) in track_bank.kp_to_track)
                        ]
                        if not unbound_mi:
                            continue
                        unb_idx_t = torch.tensor(unbound_mi, device=dev, dtype=torch.long)
                        pa_sub = pa_px[unb_idx_t]
                        pu_sub = pu_px[unb_idx_t]
                        idx_a_sub = [idx_a_l[mi] for mi in unbound_mi]
                        idx_u_sub = [idx_u_l[mi] for mi in unbound_mi]
                    else:
                        pa_sub, pu_sub = pa_px, pu_px
                        idx_a_sub = idx_u_sub = None

                    # Triangulate candidate correspondences between a and u_pick
                    pa_n = pixel_to_norm(pa_sub, Ka)
                    pu_n = pixel_to_norm(pu_sub, Ku)
                    pts_new, ok_new = triangulate_points(
                        pa_n,
                        pu_n,
                        poses_w2c[a].detach(),
                        T_pick.detach(),
                        min_parallax_deg=1.5,
                        max_reproj_norm=tri_reproj_norm,
                    )
                    ok_new = ok_new & (pts_new.norm(dim=-1) < 12.0 * ext)
                    if not ok_new.any():
                        continue

                    ok_i = ok_new.nonzero(as_tuple=False).squeeze(-1)
                    pts_v = pts_new[ok_i].detach()
                    px_u_v = pu_sub[ok_i]
                    px_a_v = pa_sub[ok_i]
                    ok_i_list = ok_i.cpu().tolist()
                    idx_a_v = [idx_a_sub[oi] for oi in ok_i_list] if idx_a_sub is not None else [-1] * len(ok_i_list)
                    idx_u_v = [idx_u_sub[oi] for oi in ok_i_list] if idx_u_sub is not None else [-1] * len(ok_i_list)

                    has_a_list = [False] * len(ok_i)
                    has_u_list = [False] * len(ok_i)
                    best_a_pos = None
                    best_u_pos = None
                    tids_a: list[int] = []
                    tids_u: list[int] = []
                    if idx_a_sub is None or idx_u_sub is None:
                        tids_a, pxs_a_bank, _ = track_bank.get_view_obs(a, device=dev)
                        tids_u, pxs_u_bank, _ = track_bank.get_view_obs(u_pick, device=dev)

                        if pxs_a_bank is not None and pxs_a_bank.numel() > 0:
                            d_px_a = torch.cdist(px_a_v, pxs_a_bank)
                            cand_a = d_px_a < px_merge_thresh
                            has_a_list = cand_a.any(dim=-1).tolist()
                            best_a_pos = torch.where(cand_a, d_px_a, torch.full_like(d_px_a, 1e6)).argmin(dim=-1).tolist()

                        if pxs_u_bank is not None and pxs_u_bank.numel() > 0:
                            d_px_u = torch.cdist(px_u_v, pxs_u_bank)
                            cand_u = d_px_u < px_merge_thresh
                            has_u_list = cand_u.any(dim=-1).tolist()
                            best_u_pos = torch.where(cand_u, d_px_u, torch.full_like(d_px_u, 1e6)).argmin(dim=-1).tolist()

                    for ti in range(len(ok_i)):
                        ka_i = int(idx_a_v[ti])
                        ku_i = int(idx_u_v[ti])
                        if ka_i >= 0 and (a, ka_i) in track_bank.kp_to_track:
                            tid_e = track_bank.kp_to_track[(a, ka_i)]
                            track_bank.add_observation(tid_e, u_pick, px_u_v[ti], pt_w=pts_v[ti], kp_idx=ku_i)
                            continue
                        if ku_i >= 0 and (u_pick, ku_i) in track_bank.kp_to_track:
                            tid_e = track_bank.kp_to_track[(u_pick, ku_i)]
                            track_bank.add_observation(tid_e, a, px_a_v[ti], pt_w=pts_v[ti], kp_idx=ka_i)
                            continue

                        merged_tid: int | None = None
                        if best_a_pos is not None and has_a_list[ti]:
                            merged_tid = tids_a[best_a_pos[ti]]
                        elif best_u_pos is not None and has_u_list[ti]:
                            cand_tid = tids_u[best_u_pos[ti]]
                            track_bank.add_observation(cand_tid, a, px_a_v[ti], pt_w=pts_v[ti], kp_idx=ka_i)
                            merged_tid = cand_tid

                        if sift_u_norm is not None and ku_i >= 0:
                            feat_u = sift_u_norm[ku_i]
                        elif sift_u_norm is not None and ev_u.sift_xy is not None:
                            nn_su = int((ev_u.sift_xy.to(dev) - px_u_v[ti].unsqueeze(0)).norm(dim=-1).argmin().item())
                            feat_u = sift_u_norm[nn_su]
                        elif encoded[u_pick].feat4 is not None:
                            f4_u = encoded[u_pick].feat4
                            gx_p = int((px_u_v[ti, 0] * f4_u.size(2) / w).clamp(0, f4_u.size(2) - 1).item())
                            gy_p = int((px_u_v[ti, 1] * f4_u.size(1) / h).clamp(0, f4_u.size(1) - 1).item())
                            feat_u = F.normalize(f4_u[:, gy_p, gx_p].to(dev), dim=0)
                        else:
                            kpts_u = ev_u.kpts_xy.to(dev)
                            nn_ku = int((kpts_u - px_u_v[ti].unsqueeze(0)).norm(dim=-1).argmin().item())
                            feat_u = F.normalize(ev_u.kpts_feat[nn_ku].to(dev, dtype=torch.float32), dim=0)

                        if merged_tid is not None:
                            track_bank.add_observation(
                                merged_tid, u_pick, px_u_v[ti], pt_w=pts_v[ti], feat_u=feat_u, kp_idx=ku_i
                            )
                        else:
                            obs_kp = {}
                            if ka_i >= 0:
                                obs_kp[a] = ka_i
                            if ku_i >= 0:
                                obs_kp[u_pick] = ku_i
                            track_bank.add_track(
                                _Track(
                                    xyz=pts_v[ti].detach(),
                                    feat=feat_u.detach(),
                                    obs={a: px_a_v[ti].detach(), u_pick: px_u_v[ti].detach()},
                                    obs_kp=obs_kp,
                                )
                            )
            return wave_vids

        def _view_span_deg() -> float:
            if len(admitted) < 2:
                return 0.0
            axes = F.normalize(
                torch.stack([poses_w2c[vid][:3, 2].float() for vid in admitted], dim=0),
                dim=-1,
            )
            min_dot = float((axes @ axes.t()).min().clamp(-1.0, 1.0).item())
            return math.degrees(math.acos(min_dot))

        # Incremental wave registration loop
        for _rnd in range(max_rounds):
            if not pending:
                break

            # Score pending frontier views by number of already-triangulated 3D tracks + spatial grid coverage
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
                        idx_al = idx_i_l if e.i == a else idx_j_l
                        grid_u = grid_j if e.i == a else grid_i
                        for pos_k, ka in enumerate(idx_al):
                            tid = track_bank.kp_to_track.get((a, ka))
                            if tid is not None and tid not in tids_u_c:
                                tids_u_c.add(tid)
                                grid_cells.add(grid_u[pos_k])
                    else:
                        idx_a = e.idx_i if e.i == a else e.idx_j
                        pu_px = e.pts_j_px if e.i == a else e.pts_i_px
                        if idx_a is not None:
                            idx_al = idx_a.tolist()
                            pu_xy_l = pu_px.tolist()
                            for pos_k, ka in enumerate(idx_al):
                                tid = track_bank.kp_to_track.get((a, int(ka)))
                                if tid is not None and tid not in tids_u_c:
                                    tids_u_c.add(tid)
                                    px_k, py_k = pu_xy_l[pos_k]
                                    gx = int(min(7, max(0, float(px_k) * inv_w8)))
                                    gy = int(min(7, max(0, float(py_k) * inv_h8)))
                                    grid_cells.add(gy * 8 + gx)
                if tids_u_c or conn_inl > 0 or len(track_bank) >= 8:
                    nb_score = float(len(tids_u_c)) * (0.5 + 0.5 * float(len(grid_cells)) / 16.0) + 0.05 * float(conn_inl)
                    frontier_scored.append((nb_score, u))

            frontier_scored.sort(reverse=True)
            frontier_u = [u for _, u in frontier_scored[: max(8, self.cfg.frontier_max_eval)]]

            ready_cands: list[tuple[float, int, Tensor, str, int, int]] = []
            reserved_cands: list[tuple[float, int, Tensor, str, int, int]] = []
            for u in frontier_u:
                res_u = _try_admit_view(u, retry_mode=False)
                if res_u is None:
                    continue
                tag, T_u, med_px, n_inl, n_beams = res_u
                score_u = float(n_inl) / max(0.35, med_px)
                if tag == "reserve":
                    reserve_events += 1
                    reserved_cands.append((score_u, u, T_u, "admitted_from_reserve", n_inl, n_beams))
                    if len(ready_cands) == 0:
                        pass
                else:
                    ready_cands.append((score_u, u, T_u, "admitted", n_inl, n_beams))

            # Progressive wave size: 1 view until 12 locked, 3 until 24 locked, then wave_admit_size
            cur_wave_lim = (
                1
                if (len(admitted) < 12 or len(subset_sorted) <= 16)
                else (3 if len(admitted) < 24 else max(1, self.cfg.wave_admit_size))
            )
            chosen_wave: list[tuple[int, Tensor, str, float, int, int]] = []
            if ready_cands:
                ready_cands.sort(reverse=True)
                for score_u, u_p, T_p, st, ni, nb in ready_cands[:cur_wave_lim]:
                    med_p = float(ni) / max(1e-6, score_u)
                    chosen_wave.append((u_p, T_p, st, med_p, ni, nb))
            elif reserved_cands:
                reserved_cands.sort(reverse=True)
                score_u, u_p, T_p, st, ni, nb = reserved_cands[0]
                med_p = float(ni) / max(1e-6, score_u)
                chosen_wave.append((u_p, T_p, st, med_p, ni, nb))
            else:
                # Try Essential-chained fallback on highest-connectivity pending view
                ess_picked = None
                for u in frontier_u[:4]:
                    ec = _try_essential_chain(u)
                    if ec is not None:
                        T_p, med_p, ni = ec
                        ess_picked = (u, T_p, "admitted_essential", med_p, ni, 1)
                        break
                if ess_picked is None:
                    break
                chosen_wave.append(ess_picked)

            wave_views = _admit_and_triangulate_wave(chosen_wave)
            if not wave_views:
                break

            # Run local windowed LM BA on wave + top-16 co-visible admitted views
            do_global = len(admitted) >= next_global_ba or len(admitted) == len(subset_sorted)
            lead_u = wave_views[0]
            if (
                (not do_global)
                and len(tape) >= 16
                and (len(admitted) - last_global_ba_n) >= max(16, self.cfg.ba_global_interval)
                and (len(tape) % max(2, self.cfg.loop_closure_interval) == 0)
            ):
                if tape.query_loop_candidates(
                    encoded[lead_u].desc, poses_w2c[lead_u], min_lag=max(10, len(tape) // 6), top_k=2
                ):
                    loop_closures += 1
                    do_global = True

            if do_global:
                do_f_ba = use_focal_cal and len(admitted) >= 10 and _view_span_deg() >= 25.0
                f_sc_box: list[float] = []
                ba_reproj = self._run_sparse_ba(
                    poses_w2c,
                    images,
                    track_bank,
                    admitted,
                    anchor_view=s0,
                    scale_ref_view=s1,
                    focal_override=f_cur,
                    max_iters=15,
                    huber_delta_px=max(2.5, 0.004 * float(max(w, h))),
                    loss_type="cauchy" if len(admitted) < 32 else "huber",
                    max_rad=12.0 * ext,
                    max_filter_px=max(4.5, 0.007 * float(max(w, h))),
                    tape=tape,
                    optimize_focal=do_f_ba,
                    focal_scale_out=f_sc_box,
                )
                if do_f_ba and f_sc_box and f_cur is not None:
                    f_cur = max(0.45 * float(w), min(2.0 * float(w), f_cur * float(f_sc_box[0])))
                retriangulate_tracks(
                    track_bank,
                    poses_w2c,
                    lambda vid: _focal_for_view(images, vid, f_cur, dev),
                    min_parallax_deg=1.0,
                    max_reproj_px=max(4.0, 0.006 * float(max(w, h))),
                    max_rad=12.0 * ext,
                    device=dev,
                )
                step_grow = max(4, min(self.cfg.ba_global_interval, int(0.35 * len(admitted))))
                next_global_ba = len(admitted) + step_grow
                last_global_ba_n = len(admitted)
            else:
                nbr_pool = list(wave_views)
                co_scores: list[tuple[int, int]] = []
                for a in admitted:
                    if a in wave_views:
                        continue
                    shared = 0
                    for wv in wave_views:
                        e = sub_edges.get((min(a, wv), max(a, wv)))
                        if e is not None:
                            shared += e.num_inliers
                    if shared > 0:
                        co_scores.append((shared, a))
                co_scores.sort(reverse=True)
                for _, a in co_scores[: max(4, self.cfg.ba_window_size - len(nbr_pool))]:
                    nbr_pool.append(a)
                win_set = set(nbr_pool[: self.cfg.ba_window_size])
                if len(win_set) >= 2:
                    free_local_cnt = min(len(win_set), len(wave_views) + 6)
                    unfrozen = set(nbr_pool[:free_local_cnt])
                    frozen_win = (win_set - unfrozen) | {s0}
                    if len(frozen_win) < len(win_set):
                        ba_reproj = self._run_sparse_ba(
                            poses_w2c,
                            images,
                            track_bank,
                            admitted,
                            anchor_view=s0,
                            scale_ref_view=s1,
                            focal_override=f_cur,
                            window_views=win_set,
                            frozen_views=frozen_win,
                            max_iters=10,
                            huber_delta_px=max(3.0, 0.004 * float(max(w, h))),
                            max_rad=12.0 * ext,
                            max_filter_px=max(4.5, 0.007 * float(max(w, h))),
                            tape=tape,
                        )

        # Retry any views that failed early before full 3D structure existed
        if pending:
            retry_wave: list[tuple[int, Tensor, str, float, int, int]] = []
            for u in list(pending):
                res_r = _try_admit_view(u, retry_mode=True)
                if res_r is not None:
                    _, T_u, med_px, n_inl, n_beams = res_r
                    retry_wave.append((u, T_u, "admitted_retry", med_px, n_inl, n_beams))
                else:
                    ec = _try_essential_chain(u)
                    if ec is not None:
                        T_p, med_p, ni = ec
                        retry_wave.append((u, T_p, "admitted_essential_retry", med_p, ni, 1))
            if retry_wave:
                _admit_and_triangulate_wave(retry_wave)

        # Final 2-Stage Polishing Global LM BA + Full Edge Re-Triangulation
        calibrated_focal = f_cur if f_cur is not None else float(meta0.fx_init)
        if len(admitted) >= 3:
            do_f_final = use_focal_cal and len(admitted) >= 8 and _view_span_deg() >= 20.0
            f_sc_p1: list[float] = []
            ba_reproj = self._run_sparse_ba(
                poses_w2c,
                images,
                track_bank,
                admitted,
                anchor_view=s0,
                scale_ref_view=s1,
                focal_override=f_cur,
                max_iters=20 if build_field_out else 14,
                huber_delta_px=max(2.0, 0.003 * float(max(w, h))),
                loss_type="cauchy",
                max_rad=12.0 * ext,
                max_filter_px=max(3.5, 0.005 * float(max(w, h))),
                tape=tape,
                optimize_focal=do_f_final,
                focal_scale_out=f_sc_p1,
            )
            if do_f_final and f_sc_p1 and f_cur is not None:
                f_cur = max(0.45 * float(w), min(2.0 * float(w), f_cur * float(f_sc_p1[0])))
                calibrated_focal = f_cur

            # Full edge densification + strict track filtering before Pass 2
            if build_field_out:
                adm_edges = [e for (ei, ej), e in sub_edges.items() if ei in admitted and ej in admitted]
                for edge in adm_edges:
                    a, u_e = edge.i, edge.j
                    Ka = _focal_for_view(images, a, f_cur, dev)
                    Ku = _focal_for_view(images, u_e, f_cur, dev)
                    pa_px = edge.pts_i_px.to(dev)
                    pu_px = edge.pts_j_px.to(dev)
                    if edge.idx_i is not None and edge.idx_j is not None:
                        ia_raw = edge.idx_i.tolist()
                        iu_raw = edge.idx_j.tolist()
                        unb_e = [
                            mi
                            for mi, (ka_i, ku_i) in enumerate(zip(ia_raw, iu_raw))
                            if not (ka_i >= 0 and (a, ka_i) in track_bank.kp_to_track)
                            and not (ku_i >= 0 and (u_e, ku_i) in track_bank.kp_to_track)
                        ]
                        if not unb_e:
                            continue
                        unb_et = torch.tensor(unb_e, device=dev, dtype=torch.long)
                        pa_sub = pa_px[unb_et]
                        pu_sub = pu_px[unb_et]
                        ia_sub = [ia_raw[mi] for mi in unb_e]
                        iu_sub = [iu_raw[mi] for mi in unb_e]
                    else:
                        pa_sub, pu_sub = pa_px, pu_px
                        ia_sub = iu_sub = None
                    pts_n, ok_n = triangulate_points(
                        pixel_to_norm(pa_sub, Ka),
                        pixel_to_norm(pu_sub, Ku),
                        poses_w2c[a].detach(),
                        poses_w2c[u_e].detach(),
                        min_parallax_deg=1.5,
                        max_reproj_norm=tri_max_reproj_px / max(20.0, calibrated_focal),
                    )
                    ok_n = ok_n & (pts_n.norm(dim=-1) < 12.0 * ext)
                    if not ok_n.any():
                        continue
                    ok_i = ok_n.nonzero(as_tuple=False).squeeze(-1)
                    ok_i_l = ok_i.cpu().tolist()
                    idx_a_l = [ia_sub[oi] for oi in ok_i_l] if ia_sub is not None else [-1] * len(ok_i_l)
                    idx_u_l = [iu_sub[oi] for oi in ok_i_l] if iu_sub is not None else [-1] * len(ok_i_l)
                    ev_u = encoded[u_e]
                    sift_ue_norm = _get_sift_desc_norm(u_e)
                    for ti in range(len(ok_i_l)):
                        oi = ok_i_l[ti]
                        ka_i = int(idx_a_l[ti])
                        ku_i = int(idx_u_l[ti])
                        if (ka_i >= 0 and (a, ka_i) in track_bank.kp_to_track) or (
                            ku_i >= 0 and (u_e, ku_i) in track_bank.kp_to_track
                        ):
                            continue
                        pt_w = pts_n[oi].detach()
                        if sift_ue_norm is not None and ku_i >= 0:
                            fu = sift_ue_norm[ku_i]
                        elif sift_ue_norm is not None and ev_u.sift_xy is not None:
                            nn_su = int((ev_u.sift_xy.to(dev) - pu_sub[oi].unsqueeze(0)).norm(dim=-1).argmin().item())
                            fu = sift_ue_norm[nn_su]
                        else:
                            fu = F.normalize(ev_u.desc.to(dev, dtype=torch.float32), dim=0)
                        obs_kp = {}
                        if ka_i >= 0:
                            obs_kp[a] = ka_i
                        if ku_i >= 0:
                            obs_kp[u_e] = ku_i
                        track_bank.add_track(
                            _Track(
                                xyz=pt_w,
                                feat=fu.detach(),
                                obs={a: pa_sub[oi].detach(), u_e: pu_sub[oi].detach()},
                                obs_kp=obs_kp,
                            )
                        )

            retriangulate_tracks(
                track_bank,
                poses_w2c,
                lambda vid: _focal_for_view(images, vid, f_cur, dev),
                min_parallax_deg=1.0,
                max_reproj_px=max(2.8, 0.004 * float(max(w, h))),
                max_rad=12.0 * ext,
                device=dev,
            )

            f_before = f_cur if f_cur is not None else calibrated_focal
            f_sc_p2: list[float] = []
            ba_reproj = self._run_sparse_ba(
                poses_w2c,
                images,
                track_bank,
                admitted,
                anchor_view=s0,
                scale_ref_view=s1,
                focal_override=f_cur,
                max_iters=30 if build_field_out else 18,
                huber_delta_px=max(1.2, 0.002 * float(max(w, h))),
                loss_type="huber",
                max_rad=12.0 * ext,
                max_filter_px=max(3.0, 0.004 * float(max(w, h))),
                tape=tape,
                optimize_focal=do_f_final,
                optimize_distortion=self.cfg.optimize_distortion,
                focal_scale_out=f_sc_p2,
            )
            if do_f_final and f_sc_p2 and f_cur is not None:
                f_sc2 = max(1e-4, float(f_sc_p2[0]))
                f_cur = max(0.45 * float(w), min(2.0 * float(w), f_before * f_sc2))
                calibrated_focal = f_cur
                ba_reproj_px = ba_reproj * f_before
                ba_reproj = ba_reproj_px / max(10.0, calibrated_focal)
            else:
                ba_reproj_px = ba_reproj * calibrated_focal
        else:
            ba_reproj_px = ba_reproj * calibrated_focal

        # Build canonical scale-calibrated Gaussian field ONLY when requested
        local_field: JSTPLatentGaussianField | None = None
        if build_field_out:
            tr_tids_all, tr_xyz_fin, _ = track_bank.all_active(device=dev)
            if tr_xyz_fin.size(0) == 0:
                tr_xyz_fin = pts3d_norm
                tr_active_ids = []
            else:
                cap_g = max(64, int(max_gaussians_local // 2 if max_gaussians_local >= 128 else max_gaussians_local))
                if tr_xyz_fin.size(0) > cap_g:
                    stride = max(1, tr_xyz_fin.size(0) // cap_g)
                    tr_xyz_fin = tr_xyz_fin[::stride][:cap_g]
                    tr_active_ids = tr_tids_all[::stride][:cap_g]
                else:
                    tr_active_ids = tr_tids_all

            seed_cols = torch.full((tr_xyz_fin.size(0), 3), 0.5, device=dev, dtype=torch.float32)
            if tr_active_ids:
                by_view: dict[int, list[tuple[int, Tensor]]] = {}
                for out_idx, tid in enumerate(tr_active_ids):
                    tr = track_bank.tracks[tid]
                    if tr is not None and tr.obs:
                        v_obs = next(iter(tr.obs.keys()))
                        by_view.setdefault(v_obs, []).append((out_idx, tr.obs[v_obs]))
                for v_obs, reqs in by_view.items():
                    img_v = images.get_rgb(v_obs, "full", dev)
                    pxs = torch.stack([px for _, px in reqs], dim=0).to(dev)
                    cols = _sample_rgb_at_px(img_v, pxs)
                    out_indices = torch.tensor([oid for oid, _ in reqs], device=dev, dtype=torch.long)
                    seed_cols[out_indices] = cols

            gen_cpu = torch.Generator(device="cpu").manual_seed(self.cfg.seed)
            xyz_parts = [tr_xyz_fin]
            col_parts = [seed_cols]
            if tr_xyz_fin.size(0) < 96:
                for _ in range(2):
                    xyz_parts.append(tr_xyz_fin + (torch.randn(tr_xyz_fin.shape, generator=gen_cpu) * (0.03 * ext)).to(dev))
                    col_parts.append(seed_cols)
            n_shell = min(192, max(32, max_gaussians_local // 32))
            shell_xyz = (torch.randn((n_shell, 3), generator=gen_cpu) * (0.85 * ext)).to(dev)
            shell_col = seed_cols.mean(dim=0, keepdim=True).expand(n_shell, 3)
            xyz_parts.append(shell_xyz)
            col_parts.append(shell_col)

            all_means = torch.cat(xyz_parts, dim=0)
            all_cols = torch.cat(col_parts, dim=0)
            n_all = all_means.size(0)
            init_quats = torch.zeros((n_all, 4), device=dev, dtype=torch.float32)
            init_quats[:, 0] = 1.0
            init_scales = estimate_scales_spatial_hash(all_means, ext)
            init_op = torch.cat(
                (torch.full((n_all - n_shell, 1), 0.3, device=dev), torch.full((n_shell, 1), -1.2, device=dev)),
                dim=0,
            )

            local_field = JSTPLatentGaussianField(
                means=all_means,
                quats=init_quats,
                log_scales=init_scales,
                opacity_logits=init_op,
                sh_dc=_rgb_to_sh_dc(all_cols),
                num_views=len(subset_sorted),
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
            for vid in admitted:
                local_field.set_view_pose_w2c(local_slot_map[vid], poses_w2c[vid], admitted=True)
            for u in pending:
                local_field.view_admitted[local_slot_map[u]] = False

        for u in pending:
            mu = images.get_meta(u) if hasattr(images, "get_meta") else images.items[u]
            per_view_status.append(
                {
                    "view_idx": u,
                    "name": mu.name,
                    "status": "rejected_unaligned",
                    "loss": None,
                    "alpha_cov": 0.0,
                }
            )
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
            "per_view_status": per_view_status,
            "field": local_field if build_field_out else None,
            "tape": tape if build_field_out else None,
        }

    def align_from_precomputed(
        self,
        images,
        encoder: JSTPSensoryEncoder,
        sensory_stats: dict[str, float],
        encoded: list[EncodedView],
        edges: dict[tuple[int, int], _PairEdge],
        *,
        profile: AutoComputeProfile | None = None,
        stage1_seconds: float = 0.0,
    ) -> tuple[JSTPLatentGaussianField, JSTPSensoryEncoder, SceneScaleCalibration, BeatTape, AlignmentReport]:
        """Align a single Local World from already-encoded views & visual edges."""
        t_s2 = perf_counter()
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
        dt_s2 = perf_counter() - t_s2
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
            ba_median_reproj_px=round(res["ba_reproj_px"], 3),
            stage1_seconds=round(stage1_seconds, 2),
            stage2_seconds=round(dt_s2, 2),
            calibrated_focal_px=round(res["calibrated_focal_px"], 2),
            focal_sweep_px=round(res["focal_sweep_px"], 2),
        )
        return res["field"], encoder, res["cal"], res["tape"], report

    def align_and_initialize(
        self, images
    ) -> tuple[JSTPLatentGaussianField, JSTPSensoryEncoder, SceneScaleCalibration, BeatTape, AlignmentReport]:
        """Run full zero-COLMAP Stage 1 + Stage 2 JSTP alignment on a single world."""
        dev = images.device
        v = len(images)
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
            images, max_keypoints=min(512, max(192, images.width)), compact=compact, profile=profile
        )
        # Extract GPU multi-scale DoG + sub-pixel 128-D RootSIFT keypoints per image
        sift_res = extract_rootsift_keypoints_batch(
            images,
            max_keypoints=self.cfg.rootsift_max_kpts,
            max_side=1600,
            contrast_thresh=0.002 if max(images.width, images.height) < 160 else (0.006 if max(images.width, images.height) < 256 else 0.015),
            device=dev,
        )
        for vi, (s_xy, s_desc, s_sc, s_glob) in enumerate(sift_res):
            encoded[vi].sift_xy = s_xy
            encoded[vi].sift_desc = s_desc
            encoded[vi].sift_score = s_sc
            encoded[vi].sift_global = s_glob
        edges = self._build_sparse_edges(images, encoded, profile=profile)
        dt_s1 = perf_counter() - t_s1
        return self.align_from_precomputed(
            images, encoder, sensory_stats, encoded, edges, profile=profile, stage1_seconds=dt_s1
        )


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
            "sift_xy": _opt_cpu(ev.sift_xy),
            "sift_desc": _opt_cpu(ev.sift_desc),
            "sift_score": _opt_cpu(ev.sift_score),
            "sift_global": _opt_cpu(ev.sift_global),
        }
        for ev in encoded
    ]


def _deserialize_encoded_views(
    items: list[dict], *, dev: torch.device, compact: bool, consume: bool = False
) -> list[EncodedView]:
    map_dev = torch.device("cpu") if compact else dev
    out: list[EncodedView] = []
    for idx in range(len(items)):
        d = items[idx]
        if consume:
            items[idx] = {}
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
                sift_xy=None if d.get("sift_xy") is None else d["sift_xy"].to(map_dev),
                sift_desc=None if d.get("sift_desc") is None else d["sift_desc"].to(map_dev),
                sift_score=None if d.get("sift_score") is None else d["sift_score"].to(map_dev),
                sift_global=None if d.get("sift_global") is None else d["sift_global"].to(dev),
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
            "idx_i": _opt_cpu(e.idx_i),
            "idx_j": _opt_cpu(e.idx_j),
            "F_mat": _opt_cpu(e.F_mat),
            "num_inliers": e.num_inliers,
            "homography_ratio": e.homography_ratio,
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


def _deserialize_edges(
    raw: dict[tuple[int, int], dict], *, store_dev: torch.device, consume: bool = False
) -> dict[tuple[int, int], _PairEdge]:
    out: dict[tuple[int, int], _PairEdge] = {}
    for key in list(raw.keys()):
        e = raw.pop(key) if consume else raw[key]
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
            idx_i=None if e.get("idx_i") is None else e["idx_i"].to(store_dev),
            idx_j=None if e.get("idx_j") is None else e["idx_j"].to(store_dev),
            F_mat=None if e.get("F_mat") is None else e["F_mat"].to(store_dev),
            num_inliers=int(e.get("num_inliers", beams[0].inliers if beams else 0)),
            homography_ratio=float(e.get("homography_ratio", 1.0)),
        )
    return out


def _load_world_track_bank(
    w_ckpt: Path,
    storage_dev: torch.device,
    *,
    only_views: set[int] | None = None,
    feat_dtype: torch.dtype | None = None,
) -> TrackBank:
    """Load one world's TrackBank with contiguous tensor packing and optional view filtering."""
    wd = torch.load(w_ckpt, map_location="cpu", weights_only=False)
    raw_tracks = wd.pop("tracks", [])
    del wd

    xyz_list: list[Tensor] = []
    feat_list: list[Tensor] = []
    px_flat: list[Tensor] = []
    obs_meta: list[tuple[list[tuple[int, int]], dict[int, int]]] = []

    for entry in raw_tracks:
        if len(entry) == 4:
            xyz_c, feat_c, obs_c, obs_kp_c = entry
        else:
            xyz_c, feat_c, obs_c = entry
            obs_kp_c = {}
        if only_views is not None:
            view_pairs: list[tuple[int, int]] = []
            kp_f: dict[int, int] = {}
            for kv, pxc in obs_c.items():
                ikv = int(kv)
                if ikv in only_views:
                    view_pairs.append((ikv, len(px_flat)))
                    px_flat.append(pxc)
                    kp_v = obs_kp_c.get(kv, obs_kp_c.get(ikv))
                    if kp_v is not None and int(kp_v) >= 0:
                        kp_f[ikv] = int(kp_v)
            if not view_pairs:
                continue
        else:
            if not obs_c:
                continue
            view_pairs = []
            for kv, pxc in obs_c.items():
                ikv = int(kv)
                view_pairs.append((ikv, len(px_flat)))
                px_flat.append(pxc)
            kp_f = {int(kv): int(kpv) for kv, kpv in obs_kp_c.items() if int(kpv) >= 0}
        xyz_list.append(xyz_c)
        feat_list.append(feat_c)
        obs_meta.append((view_pairs, kp_f))

    raw_tracks.clear()
    del raw_tracks

    tb = TrackBank()
    if not xyz_list:
        return tb

    xyz_buf = torch.stack(xyz_list, dim=0).to(device=storage_dev, dtype=torch.float32).contiguous()
    del xyz_list
    same_feat = all(f.shape == feat_list[0].shape for f in feat_list)
    if same_feat:
        f_dt = feat_dtype or feat_list[0].dtype
        feat_buf = torch.stack(feat_list, dim=0).to(device=storage_dev, dtype=f_dt).contiguous()
        feat_items: list[Tensor] | None = None
    else:
        feat_buf = None
        feat_items = [
            f.to(device=storage_dev, dtype=(feat_dtype or f.dtype)).detach()
            for f in feat_list
        ]
    del feat_list
    obs_buf = (
        torch.stack(px_flat, dim=0).to(device=storage_dev, dtype=torch.float32).contiguous()
        if px_flat
        else torch.empty((0, 2), device=storage_dev, dtype=torch.float32)
    )
    del px_flat

    for idx_t, (view_pairs, kp_f) in enumerate(obs_meta):
        obs_d = {ikv: obs_buf[pos] for ikv, pos in view_pairs}
        feat_t = feat_buf[idx_t] if feat_buf is not None else feat_items[idx_t]
        tb.add_track(_Track(xyz=xyz_buf[idx_t], feat=feat_t, obs=obs_d, obs_kp=kp_f))

    obs_meta.clear()
    del obs_meta
    return tb


class HierarchicalWorldAligner:
    """Scalable JSTP aligner supporting single global world (<= 256 views) or Local Worlds + Sim(3) stitching."""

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
        from .tracks import partition_view_graph_into_worlds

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
        dt_s1 = 0.0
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
                    raw_enc = s1.pop("encoded")
                    raw_edges = s1.pop("edges")
                    del s1
                    s1 = None
                    encoded = _deserialize_encoded_views(raw_enc, dev=dev, compact=compact, consume=True)
                    del raw_enc
                    edges = _deserialize_edges(raw_edges, store_dev=store_dev, consume=True)
                    del raw_edges
                    gc.collect()
                    _trim_linux_heap()
                    print(
                        f"[Stage 1/3 Sensory] resumed from {stage1_ckpt.name} ({v} views | {len(edges)} pairs)",
                        flush=True,
                    )
                else:
                    del s1
                    s1 = None
            except Exception:
                s1 = None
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
                    images, max_keypoints=min(512, max(192, images.width)), compact=compact, profile=profile
                )

            if any(ev.sift_xy is None for ev in encoded):
                sift_res = extract_rootsift_keypoints_batch(
                    images,
                    max_keypoints=self.cfg.rootsift_max_kpts,
                    max_side=1600,
                    contrast_thresh=0.002 if max(images.width, images.height) < 160 else (0.006 if max(images.width, images.height) < 256 else 0.009),
                    device=dev,
                )
                for vi, (s_xy, s_desc, s_sc, s_glob) in enumerate(sift_res):
                    encoded[vi].sift_xy = s_xy
                    encoded[vi].sift_desc = s_desc
                    encoded[vi].sift_score = s_sc
                    encoded[vi].sift_global = s_glob

            if v >= 256 and hasattr(images, "clear_ram_cache"):
                images.clear_ram_cache()
                gc.collect()

            edges = self.local_aligner._build_sparse_edges(images, encoded, profile=profile)
            dt_s1 = perf_counter() - t_s1
            n_kpts_avg = sum(int(ev.sift_xy.size(0)) for ev in encoded if ev.sift_xy is not None) // max(1, v)
            print(
                f"[Stage 1/3 Sensory+RootSIFT] {v} views | avg {n_kpts_avg} kpts | matched {len(edges)} F-pairs ({dt_s1:.1f}s)",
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
                images, encoder, sensory_stats, encoded, edges, profile=profile, stage1_seconds=dt_s1
            )

        if v >= 256 and hasattr(images, "clear_ram_cache"):
            images.clear_ram_cache()
            gc.collect()

        world_subsets = partition_view_graph_into_worlds(
            v, edges, world_size=self.cfg.local_world_size, overlap=self.cfg.local_world_overlap
        )
        if len(world_subsets) <= 1:
            return self.local_aligner.align_from_precomputed(
                images, encoder, sensory_stats, encoded, edges, profile=profile, stage1_seconds=dt_s1
            )

        t_s2 = perf_counter()
        meta0_g = images.get_meta(0) if hasattr(images, "get_meta") else images.items[0]
        shared_f_init: float | None = None
        if getattr(meta0_g, "focal_source", "default") == "default" and v >= 6:
            f_est_g, f_cost_g = estimate_focal_from_fundamental_edges(edges, images.width, images.height, dev=dev)
            if 10.0 <= f_est_g <= 5.0 * float(max(images.width, images.height)):
                shared_f_init = float(f_est_g)
                print(
                    f"[Stage 2/3 GlobalFocalSweep] default {meta0_g.fx_init:.1f} -> {shared_f_init:.1f} px (cost={f_cost_g:.4f})",
                    flush=True,
                )

        world_results: list[dict] = []
        worlds_dir = (ckpt_root / "stage2_alignment" / "worlds") if (ckpt_root is not None) else None
        use_ooc_worlds = bool(v >= 256 and self.cfg.resume and worlds_dir is not None)
        n_worlds = len(world_subsets)
        for wi, subset in enumerate(world_subsets):
            w_ckpt = (worlds_dir / f"world_{wi:03d}.pt") if worlds_dir is not None else None
            w_res: dict | None = None
            if self.cfg.resume and w_ckpt is not None and w_ckpt.is_file():
                try:
                    wd = torch.load(w_ckpt, map_location="cpu", weights_only=False)
                    if wd.get("subset") == list(subset):
                        if use_ooc_worlds:
                            wd.pop("tracks", None)
                            tb = None
                        else:
                            tb = TrackBank()
                            for entry in wd["tracks"]:
                                if len(entry) == 4:
                                    xyz_c, feat_c, obs_c, obs_kp_c = entry
                                else:
                                    xyz_c, feat_c, obs_c = entry
                                    obs_kp_c = {}
                                tb.add_track(
                                    _Track(
                                        xyz=xyz_c.to(dev),
                                        feat=feat_c.to(dev),
                                        obs={int(kv): pxc.to(dev) for kv, pxc in obs_c.items()},
                                        obs_kp={int(kv): int(kpv) for kv, kpv in obs_kp_c.items()},
                                    )
                                )
                        w_res = {
                            "poses_w2c": {int(kv): tv.to(dev) for kv, tv in wd["poses_w2c"].items()},
                            "track_bank": tb,
                            "ckpt_path": w_ckpt,
                            "admitted_views": list(wd["admitted_views"]),
                            "rejected_views": list(wd["rejected_views"]),
                            "seed_pair": tuple(wd["seed_pair"]),
                            "reserve_events": int(wd["reserve_events"]),
                            "loop_closures": int(wd["loop_closures"]),
                            "per_view_status": list(wd["per_view_status"]),
                            "focal_sweep_px": float(wd.get("focal_sweep_px", meta0_g.fx_init)),
                            "calibrated_focal_px": float(wd.get("calibrated_focal_px", meta0_g.fx_init)),
                        }
                        del wd
                        if use_ooc_worlds and (wi + 1) % 4 == 0:
                            gc.collect()
                            _trim_linux_heap()
                        print(
                            f"[Stage 2/3 World {wi + 1}/{n_worlds}] resumed ({len(w_res['admitted_views'])}/{len(subset)} views)",
                            flush=True,
                        )
                    else:
                        del wd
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
                    focal_override_init=shared_f_init,
                )
                dt_w = perf_counter() - t_w
                print(
                    f"[Stage 2/3 World {wi + 1}/{n_worlds}] aligned "
                    f"{len(w_res['admitted_views'])}/{len(subset)} views | "
                    f"reproj={w_res['ba_reproj']:.4f} | f={w_res['calibrated_focal_px']:.1f}px ({dt_w:.1f}s)",
                    flush=True,
                )
                if self.cfg.resume and w_ckpt is not None:
                    tb_w: TrackBank = w_res["track_bank"]
                    tracks_ser = [
                        (
                            tr.xyz.detach().cpu(),
                            tr.feat.detach().cpu(),
                            {int(kv): px.detach().cpu() for kv, px in tr.obs.items()},
                            dict(tr.obs_kp),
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
                            "focal_sweep_px": float(w_res.get("focal_sweep_px", meta0_g.fx_init)),
                            "calibrated_focal_px": float(w_res.get("calibrated_focal_px", meta0_g.fx_init)),
                        },
                        w_ckpt,
                    )
                    del tracks_ser
                    if use_ooc_worlds:
                        tb_w.tracks.clear()
                        tb_w.view_to_tracks.clear()
                        tb_w.kp_to_track.clear()
                        tb_w._view_obs_cache.clear()
                        tb_w._all_active_cache = None
                        w_res["track_bank"] = None
                        w_res["ckpt_path"] = w_ckpt
                        gc.collect()
                        _trim_linux_heap()
            world_results.append(w_res)

        stage1_offloaded = False
        if use_ooc_worlds and stage1_ckpt is not None and stage1_ckpt.is_file():
            edges.clear()
            cpu_empty_xy = torch.empty((0, 2), device=torch.device("cpu"), dtype=torch.float32)
            cpu_empty_feat = torch.empty((0, 0), device=torch.device("cpu"), dtype=torch.float32)
            cpu_empty_sc = torch.empty((0,), device=torch.device("cpu"), dtype=torch.float32)
            for ev in encoded:
                ev.feat4 = None
                ev.feat2 = None
                ev.scope4 = None
                ev.kpts_xy = cpu_empty_xy
                ev.kpts_feat = cpu_empty_feat
                ev.kpts_scope = cpu_empty_sc
                ev.kpts_xy_lo = None
                ev.kpts_feat_lo = None
                ev.kpts_scope_lo = None
                ev.sift_xy = None
                ev.sift_desc = None
                ev.sift_score = None
                ev.sift_global = None
            stage1_offloaded = True
            gc.collect()
            _trim_linux_heap()

        anchor_w = max(range(len(world_results)), key=lambda wi: len(world_results[wi]["admitted_views"]))
        meta_anc = images.get_meta(world_results[anchor_w]["seed_pair"][0]) if hasattr(images, "get_meta") else images.items[world_results[anchor_w]["seed_pair"][0]]
        f_base_world = float(world_results[anchor_w].get("calibrated_focal_px", meta_anc.fx_init))
        use_f_override = f_base_world if getattr(meta_anc, "focal_source", "default") == "default" else None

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

        ov_banks: dict[int, TrackBank] = {}
        if use_ooc_worlds:
            needed_ov_views: dict[int, set[int]] = {}
            for (wa, wb), common_views in pair_common.items():
                if len(common_views) < 2:
                    continue
                cv16 = common_views[:16]
                needed_ov_views.setdefault(wa, set()).update(cv16)
                needed_ov_views.setdefault(wb, set()).update(cv16)
            for wi, vset in needed_ov_views.items():
                ov_banks[wi] = _load_world_track_bank(
                    world_results[wi]["ckpt_path"],
                    torch.device("cpu"),
                    only_views=vset,
                    feat_dtype=torch.float16,
                )

        bridge_edges: list[tuple[int, int, float, Tensor, Tensor, float]] = []
        for (wa, wb) in sorted(pair_common):
            common_views = pair_common[(wa, wb)]
            if len(common_views) < 2:
                continue
            poses_a = world_results[wa]["poses_w2c"]
            tb_a: TrackBank = ov_banks[wa] if use_ooc_worlds else world_results[wa]["track_bank"]
            poses_b = world_results[wb]["poses_w2c"]
            tb_b: TrackBank = ov_banks[wb] if use_ooc_worlds else world_results[wb]["track_bank"]

            pts_b_sh: list[Tensor] = []
            pts_a_sh: list[Tensor] = []
            px_thr = max(1.5, 0.006 * float(images.width))
            for cv in common_views[:16]:
                tids_a, pxs_a, xyz_a = tb_a.get_view_obs(cv, device=dev)
                tids_b, pxs_b, xyz_b = tb_b.get_view_obs(cv, device=dev)
                if not tids_a or not tids_b or pxs_a is None or pxs_b is None or xyz_a is None or xyz_b is None:
                    continue
                pos_a_by_kp = {
                    int(tb_a.tracks[t].obs_kp[cv]): slot_a
                    for slot_a, t in enumerate(tids_a)
                    if tb_a.tracks[t] is not None and int(tb_a.tracks[t].obs_kp.get(cv, -1)) >= 0
                }
                exact_a_idx: list[int] = []
                exact_b_idx: list[int] = []
                matched_b_slots: set[int] = set()
                for slot_b, tb_id in enumerate(tids_b):
                    tr_b = tb_b.tracks[tb_id]
                    if tr_b is None:
                        continue
                    kp_b = int(tr_b.obs_kp.get(cv, -1))
                    if kp_b >= 0 and kp_b in pos_a_by_kp:
                        exact_b_idx.append(slot_b)
                        exact_a_idx.append(pos_a_by_kp[kp_b])
                        matched_b_slots.add(slot_b)
                if exact_a_idx:
                    pts_b_sh.append(xyz_b[torch.tensor(exact_b_idx, device=dev, dtype=torch.long)])
                    pts_a_sh.append(xyz_a[torch.tensor(exact_a_idx, device=dev, dtype=torch.long)])

                dists = torch.cdist(pxs_b, pxs_a)
                md, mi = dists.min(dim=-1)
                feat_a = F.normalize(torch.stack([tb_a.tracks[t].feat.to(dev, dtype=torch.float32) for t in tids_a], dim=0), dim=-1)
                feat_b = F.normalize(torch.stack([tb_b.tracks[t].feat.to(dev, dtype=torch.float32) for t in tids_b], dim=0), dim=-1)
                cos = (feat_b * feat_a[mi]).sum(dim=-1)
                hit = (md < px_thr) & (cos > 0.72)
                if matched_b_slots:
                    unmatched_b = torch.ones(len(tids_b), dtype=torch.bool, device=dev)
                    unmatched_b[torch.tensor(sorted(matched_b_slots), device=dev, dtype=torch.long)] = False
                    hit = hit & unmatched_b
                if hit.any():
                    pts_b_sh.append(xyz_b[hit])
                    pts_a_sh.append(xyz_a[mi[hit]])

            st_b = torch.cat(pts_b_sh, dim=0) if pts_b_sh else None
            st_a = torch.cat(pts_a_sh, dim=0) if pts_a_sh else None
            try:
                s_ab, R_ab, t_ab, n_inl = estimate_sim3_from_poses(
                    poses_b, poses_a, shared_tracks_src=st_b, shared_tracks_dst=st_a, seed=self.cfg.seed
                )
                print(
                    f"[Stage 2/3 Sim3Bridge] worlds=({wa},{wb}) | common={len(common_views)} | "
                    f"shared_pts={0 if st_b is None else int(st_b.size(0))} | inliers={n_inl}",
                    flush=True,
                )
                bridge_edges.append((wa, wb, s_ab, R_ab, t_ab, float(n_inl)))
            except ValueError:
                continue

        if ov_banks:
            ov_banks.clear()
            gc.collect()
            _trim_linux_heap()

        global_sim3 = optimize_sim3_pose_graph(
            len(world_results), bridge_edges, anchor_world=anchor_w, steps=100, lr=0.03
        )

        conn_adj: dict[int, set[int]] = {w_i: set() for w_i in range(len(world_results))}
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

        pose_candidates: dict[int, list[Tensor]] = {}
        total_reserve = 0
        total_loops = 0
        best_status: dict[int, dict] = {}
        conn_list = sorted(connected)

        for wi in conn_list:
            wr = world_results[wi]
            total_reserve += wr["reserve_events"]
            total_loops += wr["loop_closures"]
            sw, Rw, tw = global_sim3[wi]
            for vid, T_loc in wr["poses_w2c"].items():
                pose_candidates.setdefault(vid, []).append(apply_sim3_to_pose_w2c(T_loc, sw, Rw, tw))
            for rec in wr["per_view_status"]:
                vid = rec["view_idx"]
                if vid not in best_status or (
                    str(rec["status"]).startswith("admitted")
                    and not str(best_status[vid]["status"]).startswith("admitted")
                ):
                    best_status[vid] = rec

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

        # Merge tracks across stitched worlds & retriangulate cleanly in global coordinates!
        num_local_worlds = len(world_results)
        focal_sweep_px_anc = float(world_results[anchor_w].get("focal_sweep_px", meta_anc.fx_init))
        tr_store_dev = torch.device("cpu") if v >= 256 else dev
        tr_feat_dtype = torch.float16 if v >= 256 else None
        if use_ooc_worlds:
            world_ckpts = [wr["ckpt_path"] for wr in world_results]
            world_results.clear()
            gc.collect()
            _trim_linux_heap()
            global_tracks = merge_cross_world_tracks(
                None,
                global_sim3,
                conn_list,
                global_poses,
                lambda vid: _focal_for_view(images, vid, use_f_override, dev),
                px_thresh=max(2.5, 0.004 * float(images.width)),
                max_rad=50.0,
                retri_reproj_px=max(8.0, 0.010 * float(images.width)),
                device=dev,
                world_track_loader=lambda wi: _load_world_track_bank(
                    world_ckpts[wi], tr_store_dev, feat_dtype=tr_feat_dtype
                ),
                consume_inputs=True,
                track_storage_device=tr_store_dev,
                feat_dtype=tr_feat_dtype,
            )
        else:
            global_tracks = merge_cross_world_tracks(
                [wr["track_bank"] for wr in world_results],
                global_sim3,
                conn_list,
                global_poses,
                lambda vid: _focal_for_view(images, vid, use_f_override, dev),
                px_thresh=max(2.5, 0.004 * float(images.width)),
                max_rad=50.0,
                retri_reproj_px=max(8.0, 0.010 * float(images.width)),
                device=dev,
                consume_inputs=(v >= 256),
                track_storage_device=tr_store_dev,
                feat_dtype=tr_feat_dtype,
            )
            world_results.clear()
            gc.collect()
            _trim_linux_heap()

        if stage1_offloaded and stage1_ckpt is not None and stage1_ckpt.is_file():
            missing_views = [u for u in range(v) if u not in admitted_set]
            s1_re = torch.load(stage1_ckpt, map_location="cpu", weights_only=False)
            raw_edges = s1_re.pop("edges")
            if missing_views:
                raw_enc_re = s1_re.pop("encoded")
                sub_raw_enc = [raw_enc_re[u] for u in missing_views]
                del raw_enc_re
                restored_enc = _deserialize_encoded_views(sub_raw_enc, dev=dev, compact=compact, consume=True)
                del sub_raw_enc
                for u_m, ev_m in zip(missing_views, restored_enc):
                    encoded[u_m] = ev_m
            del s1_re
            gc.collect()
            _trim_linux_heap()
            edges = _deserialize_edges(raw_edges, store_dev=store_dev, consume=True)
            del raw_edges
            gc.collect()
            _trim_linux_heap()

        n_em, n_eo = fuse_cross_world_edges(
            global_tracks,
            edges,
            view_to_worlds,
            global_poses,
            lambda vid: _focal_for_view(images, vid, use_f_override, dev),
            max_reproj_px=max(12.0, 0.012 * float(images.width)),
            device=dev,
        )
        print(
            f"[Stage 2/3 CrossWorldMerge] worlds={len(conn_list)} | tracks={len(global_tracks)} | edge_merges={n_em} | edge_obs={n_eo}",
            flush=True,
        )

        # Canonical scale calibration on stitched global world
        tids_norm = [tid for tid, tr in enumerate(global_tracks.tracks) if tr is not None]
        all_xyz_g = (
            torch.stack([global_tracks.tracks[t].xyz for t in tids_norm], dim=0).to(dev, dtype=torch.float32)
            if tids_norm
            else torch.zeros((0, 3), device=dev, dtype=torch.float32)
        )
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
        if tids_norm:
            global_tracks.update_xyz_batch(tids_norm, ((all_xyz_g - center) / base_u).detach())
        del all_xyz_g, tids_norm
        global_tracks._view_obs_cache.clear()
        global_tracks._all_active_cache = None
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        ext = max(1.0, float(cal.extent_unit.item()) / base_u)
        if len(admitted_sorted) >= 2:
            axes = F.normalize(torch.stack([global_poses[vid][:3, 2].float() for vid in admitted_sorted], dim=0), dim=-1)
            min_dot = float((axes @ axes.t()).min().clamp(-1.0, 1.0).item())
        else:
            min_dot = 1.0
        do_focal_ba = getattr(meta_anc, "focal_source", "default") == "default" and len(admitted_sorted) >= 12 and min_dot <= 0.707

        f_scale_box: list[float] = []
        t_ba1 = perf_counter()
        f_before_ba1 = use_f_override if use_f_override is not None else float(meta_anc.fx_init)
        ba_reproj = self.local_aligner._run_sparse_ba(
            global_poses,
            images,
            global_tracks,
            admitted_set,
            anchor_view=anchor_v0,
            scale_ref_view=anchor_v1,
            focal_override=use_f_override,
            max_iters=20,
            huber_delta_px=max(2.0, 0.003 * float(images.width)),
            loss_type="cauchy",
            max_rad=12.0 * ext,
            max_filter_px=max(3.5, 0.005 * float(images.width)),
            optimize_focal=do_focal_ba,
            focal_scale_out=f_scale_box,
        )
        calibrated_focal = f_base_world if use_f_override is not None else float(meta_anc.fx_init)
        if do_focal_ba and f_scale_box:
            calibrated_focal = max(0.45 * float(images.width), min(2.0 * float(images.width), calibrated_focal * float(f_scale_box[0])))
            if use_f_override is not None:
                use_f_override = calibrated_focal
        print(
            f"[Stage 2/3 GlobalBA1] views={len(admitted_set)} | reproj_px={ba_reproj * f_before_ba1:.2f} | "
            f"f={calibrated_focal:.1f}px ({perf_counter() - t_ba1:.1f}s)",
            flush=True,
        )

        n_em2, n_eo2 = fuse_cross_world_edges(
            global_tracks,
            edges,
            view_to_worlds,
            global_poses,
            lambda vid: _focal_for_view(images, vid, use_f_override, dev),
            max_reproj_px=max(4.5, 0.005 * float(images.width)),
            device=dev,
        )
        if n_em2 > 0 or n_eo2 > 0:
            print(
                f"[Stage 2/3 CrossWorldMergePostBA] tracks={len(global_tracks)} | edge_merges={n_em2} | edge_obs={n_eo2}",
                flush=True,
            )

        # Global Post-Stitch PnP recovery pass over remaining unadmitted views
        if len(admitted_set) < v:
            global_adj: dict[int, list[tuple[int, _PairEdge]]] = {}
            for (ei, ej), edge_ij in edges.items():
                if ei not in admitted_set:
                    global_adj.setdefault(ei, []).append((ej, edge_ij))
                if ej not in admitted_set:
                    global_adj.setdefault(ej, []).append((ei, edge_ij))
            max_wh = max(images.width, images.height)
            if max_wh < 160:
                rec_pnp_px = max(1.1, 0.022 * float(max_wh))
                rec_med_px = max(0.9, 0.016 * float(max_wh))
                rec_min_inl = 6
            else:
                rec_pnp_px = max(3.5, 0.006 * float(max_wh))
                rec_med_px = max(4.0, 0.007 * float(max_wh))
                rec_min_inl = 12
            tri_rec_px = max(1.5, 0.018 * float(max_wh)) if max_wh < 160 else max(3.0, 0.0045 * float(max_wh))
            n_rec_tot = 0
            for _ in range(2):
                newly_rec: list[int] = []
                for u_rec in [u for u in range(v) if u not in admitted_set]:
                    pts3d_r, pts2d_r, wt_r, _, _ = self.local_aligner._gather_pnp_correspondences(
                        u_rec, admitted_set, edges, global_tracks, encoded, images, dev, adj_edges=global_adj.get(u_rec, ())
                    )
                    Ku_r = _focal_for_view(images, u_rec, use_f_override, dev)
                    eff_fr = float(Ku_r[0, 0].item())
                    pnp_res = _solve_pnp_with_lm_refine(
                        pts3d_r,
                        pts2d_r,
                        wt_r,
                        Ku_r,
                        eff_fr,
                        pnp_thresh_px=rec_pnp_px,
                        max_med_reproj_px=rec_med_px,
                        min_pnp_inl=rec_min_inl,
                        beam_width=self.cfg.beam_width,
                        pnp_iters=self.cfg.pnp_iters,
                        seed=self.cfg.seed + u_rec * 31,
                        retry_mode=True,
                    )
                    if pnp_res is None:
                        continue
                    _, T_u, med_px_u, n_inl_u, n_beams_u = pnp_res
                    global_poses[u_rec] = T_u.detach()
                    admitted_set.add(u_rec)
                    newly_rec.append(u_rec)
                    mu_rec = images.get_meta(u_rec) if hasattr(images, "get_meta") else images.items[u_rec]
                    best_status[u_rec] = {
                        "view_idx": u_rec,
                        "name": mu_rec.name,
                        "status": "admitted_global_recovery",
                        "loss": round(med_px_u, 3),
                        "alpha_cov": 1.0,
                        "inliers": n_inl_u,
                        "beams_tested": n_beams_u,
                    }
                    # Bind & triangulate observations with admitted neighbors
                    sift_u_desc = (
                        F.normalize(encoded[u_rec].sift_desc.to(dev, dtype=torch.float32), dim=-1)
                        if encoded[u_rec].sift_desc is not None and encoded[u_rec].sift_desc.size(0) > 0
                        else None
                    )
                    for a_rec, edge_au in global_adj.get(u_rec, ()):
                        if a_rec not in admitted_set or a_rec == u_rec:
                            continue
                        Ka_r = _focal_for_view(images, a_rec, use_f_override, dev)
                        pa_r = (edge_au.pts_i_px if edge_au.i == a_rec else edge_au.pts_j_px).to(dev)
                        pu_r = (edge_au.pts_j_px if edge_au.i == a_rec else edge_au.pts_i_px).to(dev)
                        pts_tri, ok_tri = triangulate_points(
                            pixel_to_norm(pa_r, Ka_r),
                            pixel_to_norm(pu_r, Ku_r),
                            global_poses[a_rec].detach(),
                            global_poses[u_rec].detach(),
                            min_parallax_deg=1.5,
                            max_reproj_norm=tri_rec_px / max(20.0, eff_fr),
                        )
                        ok_tri = ok_tri & (pts_tri.norm(dim=-1) < 12.0 * ext)
                        if not ok_tri.any():
                            continue
                        idx_a_r = edge_au.idx_i if edge_au.i == a_rec else edge_au.idx_j
                        idx_u_r = edge_au.idx_j if edge_au.i == a_rec else edge_au.idx_i
                        idx_a_l = idx_a_r.tolist() if idx_a_r is not None else None
                        idx_u_l = idx_u_r.tolist() if idx_u_r is not None else None
                        for mi in ok_tri.nonzero(as_tuple=False).squeeze(-1).tolist():
                            ka_i = int(idx_a_l[mi]) if idx_a_l is not None else -1
                            ku_i = int(idx_u_l[mi]) if idx_u_l is not None else -1
                            tid_ex = global_tracks.kp_to_track.get((a_rec, ka_i)) if ka_i >= 0 else None
                            if tid_ex is not None and global_tracks.tracks[tid_ex] is not None:
                                fu = sift_u_desc[ku_i] if (sift_u_desc is not None and ku_i >= 0) else None
                                global_tracks.add_observation(tid_ex, u_rec, pu_r[mi], feat_u=fu, kp_idx=ku_i)
                            else:
                                feat_t = sift_u_desc[ku_i] if (sift_u_desc is not None and ku_i >= 0) else F.normalize(encoded[u_rec].desc.to(dev), dim=0)
                                obs_kp_n = {}
                                if ka_i >= 0:
                                    obs_kp_n[a_rec] = ka_i
                                if ku_i >= 0:
                                    obs_kp_n[u_rec] = ku_i
                                global_tracks.add_track(
                                    _Track(
                                        xyz=pts_tri[mi].to(tr_store_dev).detach(),
                                        feat=feat_t.to(device=tr_store_dev, dtype=(tr_feat_dtype or feat_t.dtype)).detach(),
                                        obs={
                                            a_rec: pa_r[mi].to(tr_store_dev).detach(),
                                            u_rec: pu_r[mi].to(tr_store_dev).detach(),
                                        },
                                        obs_kp=obs_kp_n,
                                    )
                                )
                n_rec_tot += len(newly_rec)
                if not newly_rec:
                    break
            admitted_sorted = sorted(admitted_set)
            if n_rec_tot > 0:
                print(f"[Stage 2/3 GlobalRecovery] recovered={n_rec_tot}", flush=True)

        if v >= 256:
            edges.clear()
            for ev in encoded:
                ev.sift_xy = None
                ev.sift_desc = None
                ev.sift_score = None
                ev.sift_global = None
                ev.feat4 = None
                ev.feat2 = None
                ev.scope4 = None
                ev.kpts_xy_lo = None
                ev.kpts_feat_lo = None
                ev.kpts_scope_lo = None
            global_tracks._view_obs_cache.clear()
            global_tracks._all_active_cache = None
            gc.collect()
            _trim_linux_heap()
            if dev.type == "cuda":
                torch.cuda.empty_cache()

        retriangulate_tracks(
            global_tracks,
            global_poses,
            lambda vid: _focal_for_view(images, vid, use_f_override, dev),
            min_parallax_deg=0.8,
            max_reproj_px=max(2.8, 0.004 * float(images.width)),
            max_rad=12.0 * ext,
            device=dev,
        )
        global_tracks._view_obs_cache.clear()
        global_tracks._all_active_cache = None
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        f_scale_box2: list[float] = []
        t_ba2 = perf_counter()
        f_before_ba2 = use_f_override if use_f_override is not None else calibrated_focal
        ba_reproj = self.local_aligner._run_sparse_ba(
            global_poses,
            images,
            global_tracks,
            admitted_set,
            anchor_view=anchor_v0,
            scale_ref_view=anchor_v1,
            focal_override=use_f_override,
            max_iters=18,
            huber_delta_px=max(1.2, 0.002 * float(images.width)),
            loss_type="huber",
            max_rad=12.0 * ext,
            max_filter_px=max(3.0, 0.004 * float(images.width)),
            optimize_focal=do_focal_ba,
            optimize_distortion=self.cfg.optimize_distortion,
            focal_scale_out=f_scale_box2,
        )
        if do_focal_ba and f_scale_box2:
            calibrated_focal = max(0.45 * float(images.width), min(2.0 * float(images.width), calibrated_focal * float(f_scale_box2[0])))
        print(
            f"[Stage 2/3 GlobalBA2] views={len(admitted_set)} | reproj_px={ba_reproj * f_before_ba2:.2f} | "
            f"f={calibrated_focal:.1f}px ({perf_counter() - t_ba2:.1f}s)",
            flush=True,
        )

        # Build unified global JSTPLatentGaussianField from refined tracks
        num_global_tracks = len(global_tracks)
        tr_tids_all = [tid for tid, tr in enumerate(global_tracks.tracks) if tr is not None]
        if not tr_tids_all:
            tr_xyz_fin = torch.zeros((64, 3), device=dev, dtype=torch.float32)
            tr_active_ids = []
        else:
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
            if len(tr_tids_all) > max_seed_g:
                stride_g = max(1, len(tr_tids_all) // max_seed_g)
                tr_active_ids = tr_tids_all[::stride_g][:max_seed_g]
            else:
                tr_active_ids = tr_tids_all
            tr_xyz_fin = torch.stack([global_tracks.tracks[tid].xyz for tid in tr_active_ids], dim=0).to(
                dev, dtype=torch.float32
            )

        seed_cols = torch.full((tr_xyz_fin.size(0), 3), 0.5, device=dev, dtype=torch.float32)
        if tr_active_ids:
            by_view: dict[int, list[tuple[int, Tensor]]] = {}
            for out_idx, tid in enumerate(tr_active_ids):
                tr = global_tracks.tracks[tid]
                if tr is not None and tr.obs:
                    v_obs = next(iter(tr.obs.keys()))
                    by_view.setdefault(v_obs, []).append((out_idx, tr.obs[v_obs]))
            for idx_cv, (v_obs, reqs) in enumerate(by_view.items()):
                img_v = images.get_rgb(v_obs, "full", dev)
                pxs = torch.stack([px for _, px in reqs], dim=0).to(dev)
                cols = _sample_rgb_at_px(img_v, pxs)
                out_indices = torch.tensor([oid for oid, _ in reqs], device=dev, dtype=torch.long)
                seed_cols[out_indices] = cols
                if v >= 256 and hasattr(images, "clear_ram_cache") and (idx_cv + 1) % 64 == 0:
                    images.clear_ram_cache()
            if v >= 256 and hasattr(images, "clear_ram_cache"):
                images.clear_ram_cache()
                gc.collect()
                _trim_linux_heap()
        if v >= 256:
            global_tracks.tracks.clear()
            global_tracks.view_to_tracks.clear()
            global_tracks.kp_to_track.clear()
            global_tracks._view_obs_cache.clear()
            global_tracks._all_active_cache = None
            gc.collect()
            _trim_linux_heap()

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

        dt_s2 = perf_counter() - t_s2
        report = AlignmentReport(
            admitted_views=admitted_sorted,
            rejected_views=rejected,
            reserve_events=total_reserve,
            loop_closures=total_loops,
            num_tracks=num_global_tracks,
            seed_pair=(anchor_v0, anchor_v1),
            sensory_stats=sensory_stats,
            per_view_status=per_view_status,
            ba_median_reproj_norm=round(ba_reproj, 5),
            num_local_worlds=num_local_worlds,
            ba_median_reproj_px=round(ba_reproj * calibrated_focal, 3),
            stage1_seconds=round(dt_s1, 2),
            stage2_seconds=round(dt_s2, 2),
            calibrated_focal_px=round(calibrated_focal, 2),
            focal_sweep_px=round(focal_sweep_px_anc, 2),
        )
        return field, encoder, cal, tape, report
