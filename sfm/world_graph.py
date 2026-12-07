"""Unified zero-COLMAP WorldGraphAligner: W=1 single world and W>1 Sim(3) hierarchical worlds in one engine."""
import gc
import math
import os
from pathlib import Path
from time import perf_counter
from typing import Callable

import torch
from torch import Tensor
from torch.nn import functional as F

from ..config import JSTP3DGSConfig
from ..core.geometry import (
    RelativePoseBeam,
    apply_sim3_to_pose_w2c,
    estimate_essential_beams,
    estimate_pnp_beams,
    estimate_scales_spatial_hash,
    estimate_sim3_from_poses,
    optimize_sim3_pose_graph,
    pixel_to_norm,
    se3_from_rt,
    se3_invert,
    triangulate_points,
)
from ..core.hardware import AutoComputeProfile, compute_auto_profile, configure_torch_backends
from ..core.jstp_priors import SceneScaleCalibration
from .ba_lm import lm_bundle_adjustment, lm_refine_pose_single
from .features import (
    ViewFeatures,
    build_scene_bow_tfidf_sim,
    decompose_essential_from_F,
    deserialize_view_features,
    estimate_focal_from_fundamental_edges,
    estimate_fundamental_ransac,
    estimate_homography_inlier_ratio,
    extract_view_features,
    match_rootsift_pairs_gpu,
    serialize_view_features,
)
from .tracks import (
    AlignmentReport,
    TrackBank,
    _PairEdge,
    _Track,
    _rgb_to_sh_dc,
    _sample_rgb_at_px,
    _trim_linux_heap,
    export_track_anchors,
    fuse_cross_world_edges,
    merge_cross_world_tracks,
    partition_view_graph_into_worlds,
    retriangulate_tracks,
)


def _atomic_torch_save(payload, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _opt_cpu(t: Tensor | None) -> Tensor | None:
    return None if t is None else t.detach().cpu()


def _K_from_focal(cx: float, cy: float, fx_px: float, device: torch.device) -> Tensor:
    return torch.tensor([[fx_px, 0.0, cx], [0.0, fx_px, cy], [0.0, 0.0, 1.0]], device=device, dtype=torch.float32)


def _focal_for_view(images, vid: int, override_focal_px: float | None, device: torch.device) -> Tensor:
    meta = images.get_meta(vid) if hasattr(images, "get_meta") else images.items[vid]
    if override_focal_px is not None:
        return _K_from_focal(float(meta.cx), float(meta.cy), float(override_focal_px), device)
    return images.get_K(vid, "full", device) if hasattr(images, "get_K") else images.items[vid].K(1.0, device)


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
        xyz_c, feat_c, obs_c, obs_kp_c = entry if len(entry) == 4 else (*entry, {})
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
                view_pairs.append((int(kv), len(px_flat)))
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
    if all(f.shape == feat_list[0].shape for f in feat_list):
        feat_buf = torch.stack(feat_list, dim=0).to(device=storage_dev, dtype=(feat_dtype or feat_list[0].dtype)).contiguous()
        feat_items = None
    else:
        feat_buf = None
        feat_items = [f.to(device=storage_dev, dtype=(feat_dtype or f.dtype)).detach() for f in feat_list]
    del feat_list
    obs_buf = (
        torch.stack(px_flat, dim=0).to(device=storage_dev, dtype=torch.float32).contiguous()
        if px_flat
        else torch.empty((0, 2), device=storage_dev, dtype=torch.float32)
    )
    del px_flat

    for idx_t, (view_pairs, kp_f) in enumerate(obs_meta):
        tb.add_track(
            _Track(
                xyz=xyz_buf[idx_t],
                feat=feat_buf[idx_t] if feat_buf is not None else feat_items[idx_t],
                obs={ikv: obs_buf[pos] for ikv, pos in view_pairs},
                obs_kp=kp_f,
            )
        )
    obs_meta.clear()
    del obs_meta
    return tb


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
    """Build seed Gaussian field (ExplicitGaussianField default, or §6.6 AnchorLatentGaussianField)."""
    from ..field import AnchorLatentGaussianField, ExplicitGaussianField

    field_type = getattr(cfg, "field_type", "explicit")
    if field_type == "anchor_latent":
        field = AnchorLatentGaussianField(
            means=means,
            quats=quats,
            log_scales=log_scales,
            opacity_logits=opacity_logits,
            sh_dc=sh_dc,
            num_views=num_views,
            init_focal=init_focal,
            sh_degree=cfg.sh_degree,
            k_children=cfg.anchor_children,
            latent_dim=cfg.anchor_latent_dim,
            spec_dim=cfg.anchor_spec_dim,
            omega_rank=cfg.anchor_omega_rank,
            use_exposure=cfg.use_exposure,
            k1=k1,
            k2=k2,
            seed=cfg.seed,
        ).to(dev)
    else:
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


class WorldGraphAligner:
    """Unified zero-COLMAP geometric SfM engine: single world (W=1) or Sim(3)-stitched worlds (W>1)."""

    def __init__(self, cfg: JSTP3DGSConfig):
        self.cfg = cfg
        self.last_track_anchors: dict[int, tuple[Tensor, Tensor]] = {}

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

        def _try_essential_chain(u: int) -> tuple[Tensor, float, int] | None:
            T_eye = torch.eye(4, device=dev, dtype=torch.float32)
            Ku = _focal_for_view(images, u, f_cur, dev)
            eff_f = float(Ku[0, 0].item())
            pts3d_u, pts2d_u, _ = self._gather_pnp_correspondences(
                u, admitted, sub_edges, track_bank, feats, images, dev, adj_edges=view_adj.get(u, ()), edge_kp_cache=edge_kp_cache
            )
            best_score, best_pack = -1.0, None
            min_ess_edge = 18 if max(w, h) < 160 else max(45, 2 * min_pnp_inl)
            min_tr_req = max(6, min_pnp_inl // 2)
            for a, edge in view_adj.get(u, ()):
                if a not in admitted or edge.F_mat is None or edge.num_inliers < min_ess_edge:
                    continue
                Ka, Ta = _focal_for_view(images, a, f_cur, dev), poses_w2c[a].detach().to(dev)
                _, _, tr_a_xyz = track_bank.get_view_obs(a, device=dev)
                if tr_a_xyz is None or tr_a_xyz.size(0) < 4:
                    _, tr_a_xyz, _ = track_bank.all_active(device=dev)
                d_world = 3.0 * ext
                if tr_a_xyz is not None and tr_a_xyz.size(0) >= 4:
                    za = (tr_a_xyz @ Ta[:3, :3].t() + Ta[:3, 3])[:, 2]
                    if int((za > 0.05).sum().item()) >= 4:
                        d_world = float(za[za > 0.05].median().item())

                pa_px = (edge.pts_i_px if edge.i == a else edge.pts_j_px).to(dev)
                pu_px = (edge.pts_j_px if edge.i == a else edge.pts_i_px).to(dev)
                F_use = edge.F_mat.to(dev) if edge.i == a else edge.F_mat.to(dev).t()
                T_rel, _, par_deg = decompose_essential_from_F(F_use, Ka, Ku, pa_px, pu_px)
                if max(w, h) >= 160 and par_deg < 3.0:
                    continue
                pts_r, ok_r = triangulate_points(
                    pixel_to_norm(pa_px, Ka), pixel_to_norm(pu_px, Ku), T_eye, T_rel, min_parallax_deg=0.5, max_reproj_norm=max_med_reproj_px / max(20.0, eff_f)
                )
                z_ok_r = ok_r & (pts_r[:, 2] > 0.05)
                n_ok = int(z_ok_r.sum().item())
                if n_ok < max(min_pnp_inl, int(0.50 * pa_px.size(0))):
                    continue
                d_rel = float(pts_r[z_ok_r, 2].median().item())
                if d_rel > 0.05:
                    T_rel = T_rel.clone()
                    T_rel[:3, 3] = T_rel[:3, 3] * max(0.05, min(20.0, d_world / d_rel))
                T_prop = T_rel @ Ta
                if len(admitted) >= 12:
                    if pts3d_u is None or pts2d_u is None or pts3d_u.size(0) < min_tr_req:
                        continue
                    pc_chk = pts3d_u @ T_prop[:3, :3].t() + T_prop[:3, 3]
                    uv_chk = eff_f * (pc_chk[:, :2] / pc_chk[:, 2].clamp_min(0.05).unsqueeze(-1)) + torch.stack((Ku[0, 2], Ku[1, 2]))
                    if int(((pc_chk[:, 2] > 0.05) & ((uv_chk - pts2d_u).norm(dim=-1) < pnp_thresh_px)).sum().item()) < min_tr_req:
                        continue
                elif pts3d_u is not None and pts2d_u is not None and pts3d_u.size(0) >= min_pnp_inl:
                    pc_chk = pts3d_u @ T_prop[:3, :3].t() + T_prop[:3, 3]
                    uv_chk = eff_f * (pc_chk[:, :2] / pc_chk[:, 2].clamp_min(0.05).unsqueeze(-1)) + torch.stack((Ku[0, 2], Ku[1, 2]))
                    if int(((pc_chk[:, 2] > 0.05) & ((uv_chk - pts2d_u).norm(dim=-1) < pnp_thresh_px)).sum().item()) < max(4, min_pnp_inl // 2):
                        continue
                if float(n_ok) > best_score:
                    best_score, best_pack = float(n_ok), (T_prop, 1.5, n_ok)
            return best_pack

        def _admit_and_triangulate_wave(wave_items: list[tuple[int, Tensor, str, float, int, int]]) -> list[int]:
            wave_vids: list[int] = []
            for u_pick, T_pick, status_tag, med_px, n_inl, n_beams in wave_items:
                poses_w2c[u_pick] = T_pick.detach()
                admitted.add(u_pick)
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
                obs_reproj_px = max(4.0, pnp_thresh_px)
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

                    pts_new, ok_new = triangulate_points(
                        pixel_to_norm(pa_sub, Ka), pixel_to_norm(pu_sub, Ku), poses_w2c[a].detach(), T_pick.detach(), min_parallax_deg=1.5, max_reproj_norm=tri_reproj_norm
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
                ess_picked = None
                for u in frontier_u[:4]:
                    ec = _try_essential_chain(u)
                    if ec is not None:
                        ess_picked = (u, ec[0], "admitted_essential", ec[1], ec[2], 1)
                        break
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
                do_f_ba = use_focal_cal and len(admitted) >= 10 and _view_span_deg() >= 25.0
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
            do_f_final = use_focal_cal and len(admitted) >= 8 and _view_span_deg() >= 20.0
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
            seed_cap = min(262_144, max(80_000, n_blk_est * 32_768))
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

        # Deterministic far-field Fibonacci sky dome strictly outside all cameras (zero near-lens floaters!)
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

    def _expand_spatial_cross_strip_edges(
        self,
        images,
        feats: list[ViewFeatures],
        edges: dict[tuple[int, int], _PairEdge],
        global_poses: dict[int, Tensor],
        admitted_sorted: list[int],
        view_to_worlds: dict[int, list[int]],
        *,
        stage1_ckpt: Path | None,
        stage1_offloaded: bool,
        compact: bool,
        store_dev: torch.device,
        dev: torch.device,
        f_override: float | None,
    ) -> int:
        """GPU spatial cross-strip / cross-world RootSIFT re-matching to close aerial loop gaps."""
        n_adm = len(admitted_sorted)
        if n_adm < 48:
            return 0
        t0 = perf_counter()
        world_sets = {vid: set(w_ids) for vid, w_ids in view_to_worlds.items()}
        C = torch.stack([-(global_poses[vid][:3, :3].float().t() @ global_poses[vid][:3, 3].float()) for vid in admitted_sorted], dim=0).to(dev)
        fwd = F.normalize(torch.stack([global_poses[vid][:3, :3].float().t()[:, 2] for vid in admitted_sorted], dim=0).to(dev), dim=-1)

        # Count existing cross-strip edges per view so starved strips (e.g. edge flight lines) get priority!
        cross_deg: dict[int, int] = {vid: 0 for vid in admitted_sorted}
        for ei, ej in edges.keys():
            if ei in cross_deg and ej in cross_deg:
                if abs(ei - ej) > 25 or (world_sets.get(ei) != world_sets.get(ej)):
                    cross_deg[ei] += 1
                    cross_deg[ej] += 1

        d2_mat = torch.cdist(C, C).square()
        cos_mat = (fwd @ fwd.t()).clamp(-1.0, 1.0)
        idx_t = torch.tensor(admitted_sorted, device=dev, dtype=torch.long)
        order_loc = sorted(range(n_adm), key=lambda li: (cross_deg[admitted_sorted[li]], li))

        k_spatial = 8
        cap_pairs = min(6000, 5 * n_adm)
        cand_set: set[tuple[int, int]] = set()
        cand_pairs: list[tuple[int, int]] = []
        for li in order_loc:
            vi = admitted_sorted[li]
            wi_s = world_sets.get(vi)
            valid_dir = cos_mat[li] > 0.15
            valid_dir[li] = False
            far_t = (idx_t - vi).abs() > 25
            if wi_s is not None:
                diff_w = torch.tensor([world_sets.get(vj) != wi_s for vj in admitted_sorted], device=dev, dtype=torch.bool)
                mask = valid_dir & (far_t | diff_w)
            else:
                mask = valid_dir & far_t
            if not mask.any():
                continue
            cost = torch.where(mask, d2_mat[li] / (cos_mat[li].clamp_min(0.15).square()), torch.full_like(d2_mat[li], 1e30))
            k_take = min(k_spatial * 2, int(mask.sum().item()))
            top_locs = torch.topk(cost, k=k_take, largest=False).indices.tolist()
            added_for_i = 0
            for lj in top_locs:
                vj = admitted_sorted[lj]
                pair = (vi, vj) if vi < vj else (vj, vi)
                if pair in edges or pair in cand_set:
                    continue
                cand_set.add(pair)
                cand_pairs.append(pair)
                added_for_i += 1
                if added_for_i >= k_spatial or len(cand_pairs) >= cap_pairs:
                    break
            if len(cand_pairs) >= cap_pairs:
                break

        del C, fwd, d2_mat, cos_mat, idx_t
        if not cand_pairs:
            return 0

        need_views = sorted({u for p in cand_pairs for u in p})
        vid_to_loc = {u: idx_u for idx_u, u in enumerate(need_views)}
        local_pairs = [(vid_to_loc[i], vid_to_loc[j]) for i, j in cand_pairs]

        if stage1_offloaded and stage1_ckpt is not None and stage1_ckpt.is_file():
            s1_f = torch.load(stage1_ckpt, map_location="cpu", weights_only=False)
            raw_f_all = s1_f.pop("features")
            del s1_f
            sub_feats = deserialize_view_features([raw_f_all[u] for u in need_views], dev=dev, compact=compact, consume=True)
            del raw_f_all
            gc.collect()
            _trim_linux_heap()
        else:
            sub_feats = [feats[u] for u in need_views]

        matched = match_rootsift_pairs_gpu(
            [vf.kpts_xy for vf in sub_feats],
            [vf.kpts_desc for vf in sub_feats],
            [vf.kpts_score for vf in sub_feats],
            local_pairs,
            dev=dev,
            ratio_thresh=0.80,
            min_cos=0.68,
            max_matches=self.cfg.max_matches_per_pair,
            batch_size=32,
        )
        if stage1_offloaded:
            sub_feats.clear()
            del sub_feats
            gc.collect()
            _trim_linux_heap()

        w, h = images.width, images.height
        f_thresh_px = max(2.0, 0.0028 * float(max(w, h)))
        min_edge_inl = self.cfg.min_inliers
        k_map: dict[int, Tensor] = {u: _focal_for_view(images, u, f_override, dev) for u in need_views}
        n_added = 0
        for (i, j), loc_p in zip(cand_pairs, local_pairs):
            if loc_p not in matched:
                continue
            idx_i, idx_j, pts_i_d, pts_j_d, w_d = matched[loc_p]
            pts_i_d, pts_j_d, w_d = pts_i_d.to(dev), pts_j_d.to(dev), w_d.to(dev)
            if pts_i_d.size(0) < max(8, min_edge_inl):
                continue
            F_mat, inl_f, n_inl_f = estimate_fundamental_ransac(
                pts_i_d, pts_j_d, w_d, iters=self.cfg.ransac_iters, thresh_px=f_thresh_px, min_inliers=min_edge_inl, seed=self.cfg.seed + i * 131 + j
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
                    pts_i_norm=pixel_to_norm(pi_in, k_map[i]).to(store_dev),
                    pts_j_norm=pixel_to_norm(pj_in, k_map[j]).to(store_dev),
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
                n_added += 1

        del matched
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        print(
            f"[Stage 2/3 SpatialLoopMatch] tested={len(cand_pairs)} | added_F_edges={n_added} | total_F_edges={len(edges)} ({perf_counter() - t0:.1f}s)",
            flush=True,
        )
        return n_added

    @torch.no_grad()
    def _triangulate_cross_strip_ties(
        self,
        global_tracks: TrackBank,
        edges: dict[tuple[int, int], _PairEdge],
        view_to_worlds: dict[int, list[int]],
        global_poses: dict[int, Tensor],
        K_fn: Callable[[int], Tensor],
        *,
        ext: float,
        max_reproj_px: float,
        max_per_edge: int = 32,
        tr_store_dev: torch.device,
        tr_feat_dtype: torch.dtype | None,
        dev: torch.device,
    ) -> int:
        """Triangulate direct multi-strip 3D tie-tracks from F-verified cross-strip edges not yet in TrackBank."""
        first_tr = next((tr for tr in global_tracks.tracks if tr is not None), None)
        if first_tr is None:
            return 0
        dummy_feat = torch.zeros_like(first_tr.feat, device=tr_store_dev, dtype=(tr_feat_dtype or first_tr.feat.dtype))
        world_sets = {vid: set(w_ids) for vid, w_ids in view_to_worlds.items()}
        k_cache: dict[int, Tensor] = {}
        n_added = 0

        for (i, j) in sorted(edges):
            if i not in global_poses or j not in global_poses:
                continue
            wi_s, wj_s = world_sets.get(i), world_sets.get(j)
            if abs(i - j) <= 25 and (wi_s is not None and wj_s is not None and wi_s == wj_s and len(wi_s) == 1):
                continue
            edge = edges[(i, j)]
            if edge.idx_i is None or edge.idx_j is None or edge.idx_i.numel() == 0:
                continue
            ki_l, kj_l = edge.idx_i.tolist(), edge.idx_j.tolist()
            w_l = edge.weights.tolist()
            free_rows = [
                (w_l[m], m, int(ki_l[m]), int(kj_l[m]))
                for m in range(min(len(ki_l), len(kj_l), len(w_l)))
                if int(ki_l[m]) >= 0
                and int(kj_l[m]) >= 0
                and (i, int(ki_l[m])) not in global_tracks.kp_to_track
                and (j, int(kj_l[m])) not in global_tracks.kp_to_track
            ]
            if not free_rows:
                continue
            free_rows.sort(reverse=True)
            free_rows = free_rows[:max_per_edge]
            sel_m = torch.tensor([r[1] for r in free_rows], dtype=torch.long)
            pi = edge.pts_i_px[sel_m].to(dev, dtype=torch.float32)
            pj = edge.pts_j_px[sel_m].to(dev, dtype=torch.float32)
            Ki = k_cache.setdefault(i, K_fn(i).to(dev, dtype=torch.float32))
            Kj = k_cache.setdefault(j, K_fn(j).to(dev, dtype=torch.float32))
            eff_f = max(20.0, float(Ki[0, 0].item()))
            pts_tri, ok_tri = triangulate_points(
                pixel_to_norm(pi, Ki),
                pixel_to_norm(pj, Kj),
                global_poses[i].to(dev),
                global_poses[j].to(dev),
                min_parallax_deg=1.0,
                max_reproj_norm=float(max_reproj_px) / eff_f,
            )
            ok_tri = ok_tri & torch.isfinite(pts_tri).all(dim=-1) & (pts_tri.norm(dim=-1) < 12.0 * float(ext))
            if not ok_tri.any():
                continue
            for loc_k in ok_tri.nonzero(as_tuple=False).squeeze(-1).tolist():
                _, _, ki_v, kj_v = free_rows[loc_k]
                if (i, ki_v) in global_tracks.kp_to_track or (j, kj_v) in global_tracks.kp_to_track:
                    continue
                global_tracks.add_track(
                    _Track(
                        xyz=pts_tri[loc_k].to(tr_store_dev).detach(),
                        feat=dummy_feat,
                        obs={i: pi[loc_k].to(tr_store_dev).detach(), j: pj[loc_k].to(tr_store_dev).detach()},
                        obs_kp={i: ki_v, j: kj_v},
                    )
                )
                n_added += 1
        return n_added

    @torch.no_grad()
    def _polish_outlier_cameras_pnp(
        self,
        global_poses: dict[int, Tensor],
        global_tracks: TrackBank,
        admitted_sorted: list[int],
        K_fn: Callable[[int], Tensor],
        *,
        anchor_view: int,
        reproj_trigger_px: float = 1.8,
        dev: torch.device,
    ) -> int:
        """Snap any camera stuck in a Cauchy/Huber local minimum (e.g. oblique return strips) via per-camera 6-DoF LM."""
        n_fixed = 0
        for vid in admitted_sorted:
            if vid == anchor_view or vid not in global_poses:
                continue
            tids, pxs, xyzs = global_tracks.get_view_obs(vid, device=dev)
            if pxs is None or xyzs is None or pxs.size(0) < 8:
                continue
            K_v = K_fn(vid).to(dev, dtype=torch.float32)
            eff_f = max(20.0, float(K_v[0, 0].item()))
            T0 = global_poses[vid].to(dev, dtype=torch.float32)
            pc0 = xyzs @ T0[:3, :3].t() + T0[:3, 3]
            z0 = pc0[:, 2]
            uv0 = torch.stack((K_v[0, 0] * (pc0[:, 0] / z0.clamp_min(0.05)) + K_v[0, 2], K_v[1, 1] * (pc0[:, 1] / z0.clamp_min(0.05)) + K_v[1, 2]), dim=-1)
            r0 = float(torch.where(z0 > 0.05, (uv0 - pxs).norm(dim=-1), torch.full_like(z0, 1e4)).median().item())
            if r0 <= float(reproj_trigger_px):
                continue
            uv_n = pixel_to_norm(pxs, K_v)
            T1 = lm_refine_pose_single(T0, xyzs, uv_n, huber_delta=20.0 / eff_f, max_iters=18)
            T2 = lm_refine_pose_single(T1, xyzs, uv_n, huber_delta=3.0 / eff_f, max_iters=18)
            pc2 = xyzs @ T2[:3, :3].t() + T2[:3, 3]
            z2 = pc2[:, 2]
            uv2 = torch.stack((K_v[0, 0] * (pc2[:, 0] / z2.clamp_min(0.05)) + K_v[0, 2], K_v[1, 1] * (pc2[:, 1] / z2.clamp_min(0.05)) + K_v[1, 2]), dim=-1)
            r2 = float(torch.where(z2 > 0.05, (uv2 - pxs).norm(dim=-1), torch.full_like(z2, 1e4)).median().item())
            if math.isfinite(r2) and r2 < 0.85 * r0:
                global_poses[vid] = T2.detach()
                n_fixed += 1
        if n_fixed > 0:
            print(f"[Stage 2/3 OutlierCamPolish] snapped {n_fixed} lagging cameras to sub-pixel track alignment", flush=True)
        return n_fixed

    def align_and_initialize(
        self,
        images,
        *,
        checkpoint_dir: Path | str | None = None,
        field_builder: Callable | None = None,
    ) -> tuple[object, SceneScaleCalibration, AlignmentReport]:
        """Run zero-COLMAP Stage 1 (RootSIFT+BoW+F-RANSAC) + Stage 2 (World Graph PnP+Sim(3)+LM BA)."""
        dev = images.device
        v = len(images)
        ckpt_root = Path(checkpoint_dir) if checkpoint_dir is not None else None
        compact = self.cfg.compact_encoded_views or (v > 32)
        store_dev = torch.device("cpu") if v > 32 else dev
        image_names = [images.get_meta(i).name if hasattr(images, "get_meta") else images.items[i].name for i in range(v)]

        profile = compute_auto_profile(dev, cfg=self.cfg, num_views=v, width=images.width, height=images.height)
        configure_torch_backends(profile)

        # Stage 1: zero-CNN feature extraction & F-verified visual graph (with resume)
        feats: list[ViewFeatures] | None = None
        edges: dict[tuple[int, int], _PairEdge] | None = None
        dt_s1 = 0.0
        stage1_ckpt = (ckpt_root / "stage1_sensory" / "state.pt") if ckpt_root is not None else None
        if self.cfg.resume and stage1_ckpt is not None and stage1_ckpt.is_file():
            try:
                s1 = torch.load(stage1_ckpt, map_location="cpu", weights_only=False)
                if s1.get("num_views") == v and s1.get("resolution") == [images.width, images.height] and s1.get("image_names") == image_names:
                    raw_f, raw_e = s1.pop("features"), s1.pop("edges")
                    del s1
                    feats = deserialize_view_features(raw_f, dev=dev, compact=compact, consume=True)
                    del raw_f
                    edges = _deserialize_edges(raw_e, store_dev=store_dev, consume=True)
                    del raw_e
                    gc.collect()
                    _trim_linux_heap()
                    print(f"[Stage 1/3 Features] resumed from {stage1_ckpt.name} ({v} views | {len(edges)} pairs)", flush=True)
                else:
                    del s1
            except Exception:
                feats = edges = None

        if feats is None or edges is None:
            t_s1 = perf_counter()
            feats = extract_view_features(images, max_keypoints=self.cfg.rootsift_max_kpts, max_side=1600, device=dev)
            if v >= 256 and hasattr(images, "clear_ram_cache"):
                images.clear_ram_cache()
                gc.collect()
            edges = self._build_sparse_edges(images, feats, profile=profile)
            dt_s1 = perf_counter() - t_s1
            n_kpts_avg = sum(int(vf.kpts_xy.size(0)) for vf in feats) // max(1, v)
            print(f"[Stage 1/3 RootSIFT+BoW] {v} views | avg {n_kpts_avg} kpts | matched {len(edges)} F-pairs ({dt_s1:.1f}s)", flush=True)
            if self.cfg.resume and stage1_ckpt is not None:
                _atomic_torch_save(
                    {
                        "num_views": v,
                        "resolution": [images.width, images.height],
                        "image_names": image_names,
                        "features": serialize_view_features(feats),
                        "edges": _serialize_edges(edges),
                    },
                    stage1_ckpt,
                )

        if v >= 256 and hasattr(images, "clear_ram_cache"):
            images.clear_ram_cache()
            gc.collect()

        # Partition view graph into W >= 1 worlds (single world is W=1 special case)
        world_subsets = partition_view_graph_into_worlds(v, edges, world_size=self.cfg.local_world_size, overlap=self.cfg.local_world_overlap)
        t_s2 = perf_counter()

        if len(world_subsets) == 1:
            res = self._align_local_world(images, feats, edges, world_subsets[0], is_final_world=True)
            field = self._build_seed_field(
                images,
                res["track_bank"],
                res["poses_w2c"],
                res["admitted_views"],
                ext=res["ext"],
                calibrated_focal=res["calibrated_focal_px"],
                k1=res["calibrated_k1"],
                k2=res["calibrated_k2"],
                dev=dev,
                field_builder=field_builder,
            )
            dt_s2 = perf_counter() - t_s2
            report = AlignmentReport(
                admitted_views=res["admitted_views"],
                rejected_views=res["rejected_views"],
                reserve_events=res["reserve_events"],
                loop_closures=res["loop_closures"],
                num_tracks=len(res["track_bank"]),
                seed_pair=res["seed_pair"],
                sensory_stats={"avg_kpts": float(sum(vf.kpts_xy.size(0) for vf in feats)) / max(1.0, float(v)), "num_edges": float(len(edges))},
                per_view_status=res["per_view_status"],
                ba_median_reproj_norm=round(res["ba_reproj"], 5),
                num_local_worlds=1,
                ba_median_reproj_px=round(res["ba_reproj_px"], 3),
                stage1_seconds=round(dt_s1, 2),
                stage2_seconds=round(dt_s2, 2),
                calibrated_focal_px=round(res["calibrated_focal_px"], 2),
                focal_sweep_px=round(res["focal_sweep_px"], 2),
                calibrated_k1=round(res["calibrated_k1"], 6),
                calibrated_k2=round(res["calibrated_k2"], 6),
            )
            return field, res["cal"], report

        # Multi-world hierarchical Sim(3) stitching + out-of-core track merge + global LM BA
        meta0_g = images.get_meta(0) if hasattr(images, "get_meta") else images.items[0]
        shared_f_init: float | None = None
        if getattr(meta0_g, "focal_source", "default") == "default" and v >= 6:
            f_est_g, f_cost_g = estimate_focal_from_fundamental_edges(edges, images.width, images.height, dev=dev)
            if 10.0 <= f_est_g <= 5.0 * float(max(images.width, images.height)):
                shared_f_init = float(f_est_g)
                print(f"[Stage 2/3 GlobalFocalSweep] default {meta0_g.fx_init:.1f} -> {shared_f_init:.1f} px (cost={f_cost_g:.4f})", flush=True)

        world_results: list[dict] = []
        worlds_dir = (ckpt_root / "stage2_alignment" / "worlds") if ckpt_root is not None else None
        use_ooc_worlds = bool(v >= 256 and self.cfg.resume and worlds_dir is not None)
        n_worlds = len(world_subsets)

        for wi, subset in enumerate(world_subsets):
            w_ckpt = (worlds_dir / f"world_{wi:03d}.pt") if worlds_dir is not None else None
            w_res: dict | None = None
            if self.cfg.resume and w_ckpt is not None and w_ckpt.is_file():
                try:
                    wd = torch.load(w_ckpt, map_location="cpu", weights_only=False)
                    if wd.get("subset") == list(subset):
                        tb = None if use_ooc_worlds else _load_world_track_bank(w_ckpt, dev)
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
                        print(f"[Stage 2/3 World {wi + 1}/{n_worlds}] resumed ({len(w_res['admitted_views'])}/{len(subset)} views)", flush=True)
                    else:
                        del wd
                except Exception:
                    w_res = None

            if w_res is None:
                t_w = perf_counter()
                w_res = self._align_local_world(images, feats, edges, subset, is_final_world=False, focal_override_init=shared_f_init)
                print(
                    f"[Stage 2/3 World {wi + 1}/{n_worlds}] aligned {len(w_res['admitted_views'])}/{len(subset)} views | "
                    f"reproj={w_res['ba_reproj']:.4f} | f={w_res['calibrated_focal_px']:.1f}px ({perf_counter() - t_w:.1f}s)",
                    flush=True,
                )
                if self.cfg.resume and w_ckpt is not None:
                    tb_w: TrackBank = w_res["track_bank"]
                    tracks_ser = [
                        (tr.xyz.detach().cpu(), tr.feat.detach().cpu(), {int(kv): px.detach().cpu() for kv, px in tr.obs.items()}, dict(tr.obs_kp))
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
                        tb_w.clear()
                        w_res["track_bank"] = None
                        w_res["ckpt_path"] = w_ckpt
                        gc.collect()
                        _trim_linux_heap()
            world_results.append(w_res)

        stage1_offloaded = False
        if use_ooc_worlds and stage1_ckpt is not None and stage1_ckpt.is_file():
            edges.clear()
            empty_xy = torch.empty((0, 2), dtype=torch.float32)
            empty_desc = torch.empty((0, 0), dtype=torch.float32)
            empty_sc = torch.empty((0,), dtype=torch.float32)
            for vf in feats:
                vf.kpts_xy, vf.kpts_desc, vf.kpts_score = empty_xy, empty_desc, empty_sc
            stage1_offloaded = True
            gc.collect()
            _trim_linux_heap()

        f_cal_worlds = [
            float(wr.get("calibrated_focal_px", 0.0))
            for wr in world_results
            if abs(float(wr.get("calibrated_focal_px", 0.0)) - float(wr.get("focal_sweep_px", 0.0))) > 0.5
        ]
        f_med_cal = float(torch.tensor(f_cal_worlds).median().item()) if f_cal_worlds else 0.0
        anchor_w = max(
            range(len(world_results)),
            key=lambda wi: (
                len(world_results[wi]["admitted_views"]),
                -abs(float(world_results[wi].get("calibrated_focal_px", f_med_cal)) - f_med_cal) if f_med_cal > 0.0 else 0.0,
            ),
        )
        meta_anc = images.get_meta(world_results[anchor_w]["seed_pair"][0]) if hasattr(images, "get_meta") else images.items[world_results[anchor_w]["seed_pair"][0]]
        f_base_world = f_med_cal if f_med_cal > 0.0 else float(world_results[anchor_w].get("calibrated_focal_px", meta_anc.fx_init))
        use_f_override = f_base_world if getattr(meta_anc, "focal_source", "default") == "default" else None

        view_to_worlds: dict[int, list[int]] = {}
        for wi, wr in enumerate(world_results):
            for vid in wr["poses_w2c"]:
                view_to_worlds.setdefault(vid, []).append(wi)
        pair_common: dict[tuple[int, int], list[int]] = {}
        for vid in sorted(view_to_worlds):
            w_list = view_to_worlds[vid]
            for ia in range(len(w_list)):
                for ib in range(ia + 1, len(w_list)):
                    pair_common.setdefault((w_list[ia], w_list[ib]), []).append(vid)

        ov_banks: dict[int, TrackBank] = {}
        if use_ooc_worlds:
            needed_ov: dict[int, set[int]] = {}
            for (wa, wb), common_views in pair_common.items():
                if len(common_views) >= 2:
                    needed_ov.setdefault(wa, set()).update(common_views[:16])
                    needed_ov.setdefault(wb, set()).update(common_views[:16])
            for wi, vset in needed_ov.items():
                ov_banks[wi] = _load_world_track_bank(world_results[wi]["ckpt_path"], torch.device("cpu"), only_views=vset, feat_dtype=torch.float16)

        bridge_edges: list[tuple[int, int, float, Tensor, Tensor, float]] = []
        for (wa, wb) in sorted(pair_common):
            common_views = pair_common[(wa, wb)]
            if len(common_views) < 2:
                continue
            tb_a = ov_banks[wa] if use_ooc_worlds else world_results[wa]["track_bank"]
            tb_b = ov_banks[wb] if use_ooc_worlds else world_results[wb]["track_bank"]
            pts_b_sh, pts_a_sh = [], []
            px_thr = max(1.5, 0.006 * float(images.width))
            for cv in common_views[:16]:
                tids_a, pxs_a, xyz_a = tb_a.get_view_obs(cv, device=dev)
                tids_b, pxs_b, xyz_b = tb_b.get_view_obs(cv, device=dev)
                if not tids_a or not tids_b or pxs_a is None or pxs_b is None or xyz_a is None or xyz_b is None:
                    continue
                pos_a_by_kp = {int(tb_a.tracks[t].obs_kp[cv]): sa for sa, t in enumerate(tids_a) if tb_a.tracks[t] is not None and int(tb_a.tracks[t].obs_kp.get(cv, -1)) >= 0}
                exact_a, exact_b, matched_b = [], [], set()
                for sb, tb_id in enumerate(tids_b):
                    tr_b = tb_b.tracks[tb_id]
                    kp_b = int(tr_b.obs_kp.get(cv, -1)) if tr_b is not None else -1
                    if kp_b >= 0 and kp_b in pos_a_by_kp:
                        exact_b.append(sb)
                        exact_a.append(pos_a_by_kp[kp_b])
                        matched_b.add(sb)
                if exact_a:
                    pts_b_sh.append(xyz_b[torch.tensor(exact_b, device=dev, dtype=torch.long)])
                    pts_a_sh.append(xyz_a[torch.tensor(exact_a, device=dev, dtype=torch.long)])
                md, mi = torch.cdist(pxs_b, pxs_a).min(dim=-1)
                feat_a = F.normalize(torch.stack([tb_a.tracks[t].feat.to(dev, dtype=torch.float32) for t in tids_a], dim=0), dim=-1)
                feat_b = F.normalize(torch.stack([tb_b.tracks[t].feat.to(dev, dtype=torch.float32) for t in tids_b], dim=0), dim=-1)
                hit = (md < px_thr) & ((feat_b * feat_a[mi]).sum(dim=-1) > 0.72)
                if matched_b:
                    unm = torch.ones(len(tids_b), dtype=torch.bool, device=dev)
                    unm[torch.tensor(sorted(matched_b), device=dev, dtype=torch.long)] = False
                    hit = hit & unm
                if hit.any():
                    pts_b_sh.append(xyz_b[hit])
                    pts_a_sh.append(xyz_a[mi[hit]])
            st_b = torch.cat(pts_b_sh, dim=0) if pts_b_sh else None
            st_a = torch.cat(pts_a_sh, dim=0) if pts_a_sh else None
            try:
                s_ab, R_ab, t_ab, n_inl = estimate_sim3_from_poses(
                    world_results[wb]["poses_w2c"], world_results[wa]["poses_w2c"], shared_tracks_src=st_b, shared_tracks_dst=st_a, seed=self.cfg.seed
                )
                print(f"[Stage 2/3 Sim3Bridge] worlds=({wa},{wb}) | common={len(common_views)} | shared_pts={0 if st_b is None else int(st_b.size(0))} | inliers={n_inl}", flush=True)
                bridge_edges.append((wa, wb, s_ab, R_ab, t_ab, float(n_inl)))
            except ValueError:
                continue

        if ov_banks:
            ov_banks.clear()
            gc.collect()
            _trim_linux_heap()

        global_sim3 = optimize_sim3_pose_graph(len(world_results), bridge_edges, anchor_world=anchor_w, steps=400, lr=0.04)
        conn_adj: dict[int, set[int]] = {wi: set() for wi in range(len(world_results))}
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
        total_reserve = total_loops = 0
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
                if vid not in best_status or (str(rec["status"]).startswith("admitted") and not str(best_status[vid]["status"]).startswith("admitted")):
                    best_status[vid] = rec

        global_poses: dict[int, Tensor] = {}
        for vid, cand_list in pose_candidates.items():
            if len(cand_list) == 1:
                global_poses[vid] = cand_list[0].detach()
            else:
                R_sum = sum((Tc[:3, :3].float() for Tc in cand_list), torch.zeros((3, 3), device=dev, dtype=torch.float32))
                U, _, Vh = torch.linalg.svd(R_sum)
                det_s = 1.0 if float(torch.linalg.det(U @ Vh).item()) >= 0.0 else -1.0
                R_avg = U @ torch.diag(torch.tensor([1.0, 1.0, det_s], device=dev, dtype=torch.float32)) @ Vh
                c_avg = torch.stack([-(Tc[:3, :3].t() @ Tc[:3, 3]).float() for Tc in cand_list], dim=0).mean(dim=0)
                global_poses[vid] = se3_from_rt(R_avg, -(R_avg @ c_avg)).detach()

        admitted_sorted = sorted(global_poses.keys())
        admitted_set = set(admitted_sorted)
        anchor_v0, anchor_v1 = world_results[anchor_w]["seed_pair"]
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
                None, global_sim3, conn_list, global_poses, lambda vid: _focal_for_view(images, vid, use_f_override, dev), px_thresh=max(2.5, 0.004 * float(images.width)), max_rad=50.0, retri_reproj_px=max(8.0, 0.010 * float(images.width)), device=dev, world_track_loader=lambda wi: _load_world_track_bank(world_ckpts[wi], tr_store_dev, feat_dtype=tr_feat_dtype), consume_inputs=True, track_storage_device=tr_store_dev, feat_dtype=tr_feat_dtype
            )
        else:
            global_tracks = merge_cross_world_tracks(
                [wr["track_bank"] for wr in world_results], global_sim3, conn_list, global_poses, lambda vid: _focal_for_view(images, vid, use_f_override, dev), px_thresh=max(2.5, 0.004 * float(images.width)), max_rad=50.0, retri_reproj_px=max(8.0, 0.010 * float(images.width)), device=dev, consume_inputs=(v >= 256), track_storage_device=tr_store_dev, feat_dtype=tr_feat_dtype
            )
            world_results.clear()
            gc.collect()
            _trim_linux_heap()

        if stage1_offloaded and stage1_ckpt is not None and stage1_ckpt.is_file():
            missing_views = [u for u in range(v) if u not in admitted_set]
            s1_re = torch.load(stage1_ckpt, map_location="cpu", weights_only=False)
            raw_edges = s1_re.pop("edges")
            if missing_views:
                raw_f_re = s1_re.pop("features")
                restored_f = deserialize_view_features([raw_f_re[u] for u in missing_views], dev=dev, compact=compact, consume=True)
                del raw_f_re
                for u_m, vf_m in zip(missing_views, restored_f):
                    feats[u_m] = vf_m
            del s1_re
            gc.collect()
            _trim_linux_heap()
            edges = _deserialize_edges(raw_edges, store_dev=store_dev, consume=True)
            del raw_edges
            gc.collect()
            _trim_linux_heap()

        # Pass 1 (Coarse): accept wide F-verified cross-world matches (up to 6% width) so 3-4 deg Sim(3) seams fuse!
        n_em, n_eo = fuse_cross_world_edges(
            global_tracks, edges, view_to_worlds, global_poses,
            lambda vid: _focal_for_view(images, vid, use_f_override, dev),
            max_reproj_px=max(55.0, 0.060 * float(images.width)),
            device=dev,
        )
        print(f"[Stage 2/3 CrossWorldMerge] worlds={len(conn_list)} | tracks={len(global_tracks)} | edge_merges={n_em} | edge_obs={n_eo}", flush=True)

        # Canonical scale calibration on stitched global world
        tids_norm = [tid for tid, tr in enumerate(global_tracks.tracks) if tr is not None]
        all_xyz_g = torch.stack([global_tracks.tracks[t].xyz for t in tids_norm], dim=0).to(dev, dtype=torch.float32) if tids_norm else torch.zeros((0, 3), device=dev, dtype=torch.float32)
        cam_centers = torch.stack([-(global_poses[vid][:3, :3].t() @ global_poses[vid][:3, 3]) for vid in admitted_sorted], dim=0)
        cal = SceneScaleCalibration().to(dev)
        center, base_u = cal.fit_from_seed(cam_centers, all_xyz_g)
        for vid in admitted_sorted:
            Rg = global_poses[vid][:3, :3]
            global_poses[vid] = se3_from_rt(Rg, (global_poses[vid][:3, 3] + Rg @ center) / base_u)
        if tids_norm:
            global_tracks.update_xyz_batch(tids_norm, ((all_xyz_g - center) / base_u).detach())
        del all_xyz_g, tids_norm
        global_tracks._view_obs_cache.clear()
        global_tracks._all_active_cache = None
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        ext = max(1.0, float(cal.extent_unit.item()) / base_u)
        axes = F.normalize(torch.stack([global_poses[vid][:3, 2].float() for vid in admitted_sorted], dim=0), dim=-1) if len(admitted_sorted) >= 2 else None
        min_dot = float((axes @ axes.t()).min().clamp(-1.0, 1.0).item()) if axes is not None else 1.0
        do_focal_ba = getattr(meta_anc, "focal_source", "default") == "default" and len(admitted_sorted) >= 12 and min_dot <= 0.94

        f_scale_box: list[float] = []
        t_ba1 = perf_counter()
        f_before_ba1 = use_f_override if use_f_override is not None else float(meta_anc.fx_init)
        # GlobalBA1: wide robust Cauchy loop-closure solve (do NOT prematurely prune cross-strip tracks before seam closes!)
        ba_reproj = self._run_sparse_ba(
            global_poses, images, global_tracks, admitted_set, anchor_view=anchor_v0, scale_ref_view=anchor_v1,
            focal_override=use_f_override, max_iters=35, huber_delta_px=max(4.0, 0.005 * float(images.width)),
            loss_type="cauchy", max_rad=12.0 * ext, max_filter_px=max(28.0, 0.030 * float(images.width)),
            optimize_focal=do_focal_ba, focal_scale_out=f_scale_box,
        )
        calibrated_focal = f_base_world if use_f_override is not None else float(meta_anc.fx_init)
        if do_focal_ba and f_scale_box:
            calibrated_focal = max(0.45 * float(images.width), min(2.0 * float(images.width), calibrated_focal * float(f_scale_box[0])))
            if use_f_override is not None:
                use_f_override = calibrated_focal
        print(f"[Stage 2/3 GlobalBA1] views={len(admitted_set)} | reproj_px={ba_reproj * f_before_ba1:.2f} | f={calibrated_focal:.1f}px ({perf_counter() - t_ba1:.1f}s)", flush=True)

        # Pass 2: Spatial cross-strip re-matching + full cross-strip fusion & tie-track triangulation + GlobalBA2
        self._expand_spatial_cross_strip_edges(
            images, feats, edges, global_poses, admitted_sorted, view_to_worlds,
            stage1_ckpt=stage1_ckpt, stage1_offloaded=stage1_offloaded, compact=compact,
            store_dev=store_dev, dev=dev, f_override=use_f_override,
        )
        n_em2, n_eo2 = fuse_cross_world_edges(
            global_tracks, edges, {}, global_poses,
            lambda vid: _focal_for_view(images, vid, use_f_override, dev),
            max_reproj_px=max(24.0, 0.025 * float(images.width)),
            device=dev,
        )
        n_ties = self._triangulate_cross_strip_ties(
            global_tracks, edges, view_to_worlds, global_poses,
            lambda vid: _focal_for_view(images, vid, use_f_override, dev),
            ext=ext, max_reproj_px=max(16.0, 0.018 * float(images.width)),
            max_per_edge=32, tr_store_dev=tr_store_dev, tr_feat_dtype=tr_feat_dtype, dev=dev,
        )
        if n_em2 > 0 or n_eo2 > 0 or n_ties > 0:
            print(f"[Stage 2/3 CrossWorldMergePostBA] tracks={len(global_tracks)} | edge_merges={n_em2} | edge_obs={n_eo2} | cross_ties={n_ties}", flush=True)

        retriangulate_tracks(
            global_tracks, global_poses, lambda vid: _focal_for_view(images, vid, use_f_override, dev),
            min_parallax_deg=0.8, max_reproj_px=max(10.0, 0.010 * float(images.width)), max_rad=12.0 * ext, device=dev,
        )
        global_tracks._view_obs_cache.clear()
        global_tracks._all_active_cache = None

        n_snapped1 = self._polish_outlier_cameras_pnp(
            global_poses, global_tracks, admitted_sorted,
            lambda vid: _focal_for_view(images, vid, use_f_override, dev),
            anchor_view=anchor_v0, reproj_trigger_px=1.8, dev=dev,
        )
        if n_snapped1 > 0:
            global_tracks._view_obs_cache.clear()
        f_scale_box_mid: list[float] = []
        t_ba_mid = perf_counter()
        f_before_bam = use_f_override if use_f_override is not None else calibrated_focal
        ba_reproj = self._run_sparse_ba(
            global_poses, images, global_tracks, admitted_set, anchor_view=anchor_v0, scale_ref_view=anchor_v1,
            focal_override=use_f_override, max_iters=30, huber_delta_px=max(1.5, 0.002 * float(images.width)),
            loss_type="cauchy", max_rad=12.0 * ext, max_filter_px=max(6.0, 0.006 * float(images.width)),
            optimize_focal=do_focal_ba, focal_scale_out=f_scale_box_mid,
        )
        if do_focal_ba and f_scale_box_mid:
            calibrated_focal = max(0.45 * float(images.width), min(2.0 * float(images.width), calibrated_focal * float(f_scale_box_mid[0])))
            if use_f_override is not None:
                use_f_override = calibrated_focal
        print(f"[Stage 2/3 GlobalBA2] views={len(admitted_set)} | reproj_px={ba_reproj * f_before_bam:.2f} | f={calibrated_focal:.1f}px ({perf_counter() - t_ba_mid:.1f}s)", flush=True)

        n_em3, n_eo3 = fuse_cross_world_edges(
            global_tracks, edges, {}, global_poses,
            lambda vid: _focal_for_view(images, vid, use_f_override, dev),
            max_reproj_px=max(4.5, 0.004 * float(images.width)),
            device=dev,
        )
        if n_em3 > 0 or n_eo3 > 0:
            print(f"[Stage 2/3 CrossWorldMergeTight] tracks={len(global_tracks)} | edge_merges={n_em3} | edge_obs={n_eo3}", flush=True)

        # Global Post-Stitch PnP recovery pass over remaining unadmitted views
        if len(admitted_set) < v:
            global_adj: dict[int, list[tuple[int, _PairEdge]]] = {}
            for (ei, ej), edge_ij in edges.items():
                if ei not in admitted_set:
                    global_adj.setdefault(ei, []).append((ej, edge_ij))
                if ej not in admitted_set:
                    global_adj.setdefault(ej, []).append((ei, edge_ij))
            max_wh = max(images.width, images.height)
            rec_pnp_px = max(1.1, 0.022 * float(max_wh)) if max_wh < 160 else max(3.5, 0.006 * float(max_wh))
            rec_med_px = max(0.9, 0.016 * float(max_wh)) if max_wh < 160 else max(4.0, 0.007 * float(max_wh))
            rec_min_inl = 6 if max_wh < 160 else 12
            tri_rec_px = max(1.5, 0.018 * float(max_wh)) if max_wh < 160 else max(3.0, 0.0045 * float(max_wh))
            n_rec_tot = 0
            for _ in range(2):
                newly_rec: list[int] = []
                for u_rec in [u for u in range(v) if u not in admitted_set]:
                    pts3d_r, pts2d_r, wt_r = self._gather_pnp_correspondences(u_rec, admitted_set, edges, global_tracks, feats, images, dev, adj_edges=global_adj.get(u_rec, ()))
                    Ku_r = _focal_for_view(images, u_rec, use_f_override, dev)
                    eff_fr = float(Ku_r[0, 0].item())
                    pnp_res = _solve_pnp_with_lm_refine(
                        pts3d_r, pts2d_r, wt_r, Ku_r, eff_fr, pnp_thresh_px=rec_pnp_px, max_med_reproj_px=rec_med_px, min_pnp_inl=rec_min_inl, beam_width=self.cfg.beam_width, pnp_iters=self.cfg.pnp_iters, seed=self.cfg.seed + u_rec * 31, retry_mode=True
                    )
                    if pnp_res is None:
                        continue
                    _, T_u, med_px_u, n_inl_u, n_beams_u = pnp_res
                    global_poses[u_rec] = T_u.detach()
                    admitted_set.add(u_rec)
                    newly_rec.append(u_rec)
                    mu_rec = images.get_meta(u_rec) if hasattr(images, "get_meta") else images.items[u_rec]
                    best_status[u_rec] = {"view_idx": u_rec, "name": mu_rec.name, "status": "admitted_global_recovery", "loss": round(med_px_u, 3), "alpha_cov": 1.0, "inliers": n_inl_u, "beams_tested": n_beams_u}
                    d_u_rec = F.normalize(feats[u_rec].kpts_desc.to(dev, dtype=torch.float32), dim=-1) if feats[u_rec].kpts_desc.size(0) > 0 else None
                    for a_rec, edge_au in global_adj.get(u_rec, ()):
                        if a_rec not in admitted_set or a_rec == u_rec:
                            continue
                        Ka_r = _focal_for_view(images, a_rec, use_f_override, dev)
                        pa_r = (edge_au.pts_i_px if edge_au.i == a_rec else edge_au.pts_j_px).to(dev)
                        pu_r = (edge_au.pts_j_px if edge_au.i == a_rec else edge_au.pts_i_px).to(dev)
                        pts_tri, ok_tri = triangulate_points(
                            pixel_to_norm(pa_r, Ka_r), pixel_to_norm(pu_r, Ku_r), global_poses[a_rec].detach(), global_poses[u_rec].detach(), min_parallax_deg=1.5, max_reproj_norm=tri_rec_px / max(20.0, eff_fr)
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
                                fu = d_u_rec[ku_i] if (d_u_rec is not None and ku_i >= 0) else None
                                global_tracks.add_observation(tid_ex, u_rec, pu_r[mi], feat_u=fu, kp_idx=ku_i)
                            else:
                                ft = d_u_rec[ku_i] if (d_u_rec is not None and ku_i >= 0) else F.normalize(feats[u_rec].global_desc.to(dev), dim=0)
                                obs_kp_n = {}
                                if ka_i >= 0:
                                    obs_kp_n[a_rec] = ka_i
                                if ku_i >= 0:
                                    obs_kp_n[u_rec] = ku_i
                                global_tracks.add_track(
                                    _Track(
                                        xyz=pts_tri[mi].to(tr_store_dev).detach(),
                                        feat=ft.to(device=tr_store_dev, dtype=(tr_feat_dtype or ft.dtype)).detach(),
                                        obs={a_rec: pa_r[mi].to(tr_store_dev).detach(), u_rec: pu_r[mi].to(tr_store_dev).detach()},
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
            empty_xy = torch.empty((0, 2), dtype=torch.float32)
            empty_desc = torch.empty((0, 0), dtype=torch.float32)
            empty_sc = torch.empty((0,), dtype=torch.float32)
            for vf in feats:
                vf.kpts_xy, vf.kpts_desc, vf.kpts_score = empty_xy, empty_desc, empty_sc
            global_tracks._view_obs_cache.clear()
            global_tracks._all_active_cache = None
            gc.collect()
            _trim_linux_heap()
            if dev.type == "cuda":
                torch.cuda.empty_cache()

        self._polish_outlier_cameras_pnp(
            global_poses, global_tracks, admitted_sorted,
            lambda vid: _focal_for_view(images, vid, use_f_override, dev),
            anchor_view=anchor_v0, reproj_trigger_px=1.5, dev=dev,
        )
        retriangulate_tracks(global_tracks, global_poses, lambda vid: _focal_for_view(images, vid, use_f_override, dev), min_parallax_deg=0.8, max_reproj_px=max(2.8, 0.004 * float(images.width)), max_rad=12.0 * ext, device=dev)
        global_tracks._view_obs_cache.clear()
        global_tracks._all_active_cache = None
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        f_scale_box2: list[float] = []
        dist_box2: list[float] = []
        t_ba2 = perf_counter()
        f_before_ba2 = use_f_override if use_f_override is not None else calibrated_focal
        ba_reproj = self._run_sparse_ba(
            global_poses, images, global_tracks, admitted_set, anchor_view=anchor_v0, scale_ref_view=anchor_v1, focal_override=use_f_override, max_iters=25, huber_delta_px=max(1.0, 0.0012 * float(images.width)), loss_type="huber", max_rad=12.0 * ext, max_filter_px=max(2.5, 0.003 * float(images.width)), optimize_focal=do_focal_ba, optimize_distortion=self.cfg.optimize_distortion, focal_scale_out=f_scale_box2, distortion_out=dist_box2
        )
        if do_focal_ba and f_scale_box2:
            calibrated_focal = max(0.45 * float(images.width), min(2.0 * float(images.width), calibrated_focal * float(f_scale_box2[0])))
        k1_g = float(dist_box2[0]) if len(dist_box2) >= 2 else 0.0
        k2_g = float(dist_box2[1]) if len(dist_box2) >= 2 else 0.0
        print(f"[Stage 2/3 GlobalBA3] views={len(admitted_set)} | reproj_px={ba_reproj * f_before_ba2:.2f} | f={calibrated_focal:.1f}px ({perf_counter() - t_ba2:.1f}s)", flush=True)

        num_global_tracks = len(global_tracks)
        field = self._build_seed_field(
            images, global_tracks, global_poses, admitted_sorted, ext=ext, calibrated_focal=calibrated_focal, k1=k1_g, k2=k2_g, dev=dev, field_builder=field_builder
        )
        if v >= 256:
            global_tracks.clear()
            gc.collect()
            _trim_linux_heap()

        rejected: list[int] = []
        per_view_status: list[dict] = []
        for vid in range(v):
            v_name = images.get_meta(vid).name if hasattr(images, "get_meta") else images.items[vid].name
            if vid in global_poses:
                per_view_status.append(best_status.get(vid, {"view_idx": vid, "name": v_name, "status": "admitted", "loss": 0.0, "alpha_cov": 1.0}))
            else:
                rejected.append(vid)
                per_view_status.append({"view_idx": vid, "name": v_name, "status": "rejected_unaligned", "loss": None, "alpha_cov": 0.0})

        report = AlignmentReport(
            admitted_views=admitted_sorted,
            rejected_views=rejected,
            reserve_events=total_reserve,
            loop_closures=total_loops,
            num_tracks=num_global_tracks,
            seed_pair=(anchor_v0, anchor_v1),
            sensory_stats={"num_worlds": float(num_local_worlds)},
            per_view_status=per_view_status,
            ba_median_reproj_norm=round(ba_reproj, 5),
            num_local_worlds=num_local_worlds,
            ba_median_reproj_px=round(ba_reproj * calibrated_focal, 3),
            stage1_seconds=round(dt_s1, 2),
            stage2_seconds=round(perf_counter() - t_s2, 2),
            calibrated_focal_px=round(calibrated_focal, 2),
            focal_sweep_px=round(focal_sweep_px_anc, 2),
            calibrated_k1=round(k1_g, 6),
            calibrated_k2=round(k2_g, 6),
        )
        return field, cal, report
