"""Stage 2 multi-world Sim(3) graph stitching, cross-strip loop closure, 3-stage Global BA & serialization."""
from __future__ import annotations

import gc
import math
import os
from pathlib import Path
from time import perf_counter
from typing import Callable

import torch
from torch import Tensor
from torch.nn import functional as F

from ..core.geometry import (
    RelativePoseBeam,
    apply_sim3_to_pose_w2c,
    estimate_pnp_beams,
    estimate_sim3_from_poses,
    optimize_sim3_pose_graph,
    pixel_to_norm,
    se3_from_rt,
    triangulate_points,
)
from ..core.jstp_priors import SceneScaleCalibration
from .ba_lm import lm_refine_pose_single
from .features import (
    ViewFeatures,
    deserialize_view_features,
    estimate_focal_from_fundamental_edges,
    estimate_fundamental_ransac,
    match_rootsift_pairs_gpu,
)
from .local_world import _focal_for_view, _solve_pnp_with_lm_refine
from .tracks import (
    AlignmentReport,
    TrackBank,
    _PairEdge,
    _Track,
    _trim_linux_heap,
    fuse_cross_world_edges,
    merge_cross_world_tracks,
    retriangulate_tracks,
)


def _atomic_torch_save(payload, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _opt_cpu(t: Tensor | None) -> Tensor | None:
    return None if t is None else t.detach().cpu()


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


def _pack_track_bank(tb: TrackBank) -> dict[str, Tensor]:
    """Pack a TrackBank into 6 contiguous CPU tensors (50x+ faster torch.save/load than per-track tuples)."""
    xyz_list: list[Tensor] = []
    feat_list: list[Tensor] = []
    obs_ptr: list[int] = [0]
    obs_vid: list[int] = []
    obs_px: list[Tensor] = []
    obs_kp: list[int] = []
    for tr in tb.tracks:
        if tr is None or not tr.obs:
            continue
        xyz_list.append(tr.xyz.detach().to(device="cpu", dtype=torch.float32))
        feat_list.append(tr.feat.detach().to(device="cpu"))
        for kv, px in tr.obs.items():
            ikv = int(kv)
            obs_vid.append(ikv)
            obs_px.append(px.detach().to(device="cpu", dtype=torch.float32))
            obs_kp.append(int(tr.obs_kp.get(ikv, -1)))
        obs_ptr.append(len(obs_vid))

    if not xyz_list:
        return {
            "xyz": torch.empty((0, 3), dtype=torch.float32),
            "feat": torch.empty((0, 0), dtype=torch.float16),
            "obs_ptr": torch.zeros((1,), dtype=torch.int64),
            "obs_vid": torch.empty((0,), dtype=torch.int32),
            "obs_px": torch.empty((0, 2), dtype=torch.float32),
            "obs_kp": torch.empty((0,), dtype=torch.int32),
        }

    xyz_t = torch.stack(xyz_list, dim=0).contiguous()
    if all(f.shape == feat_list[0].shape for f in feat_list):
        f_cat = torch.stack(feat_list, dim=0)
        feat_t = f_cat.to(dtype=torch.float16 if f_cat.is_floating_point() else f_cat.dtype).contiguous()
    else:
        feat_t = torch.empty((len(xyz_list), 0), dtype=torch.float16)
    return {
        "xyz": xyz_t,
        "feat": feat_t,
        "obs_ptr": torch.tensor(obs_ptr, dtype=torch.int64),
        "obs_vid": torch.tensor(obs_vid, dtype=torch.int32),
        "obs_px": torch.stack(obs_px, dim=0).contiguous() if obs_px else torch.empty((0, 2), dtype=torch.float32),
        "obs_kp": torch.tensor(obs_kp, dtype=torch.int32),
    }


def _load_world_track_bank(
    w_ckpt: Path,
    storage_dev: torch.device,
    *,
    only_views: set[int] | None = None,
    feat_dtype: torch.dtype | None = None,
) -> TrackBank:
    """Load one world's TrackBank (supports v2.3 packed tensor format and legacy v2.2 tuple format)."""
    wd = torch.load(w_ckpt, map_location="cpu", weights_only=False)
    packed = wd.pop("tracks_packed", None)
    if packed is not None:
        del wd
        tb = TrackBank()
        xyz_p: Tensor = packed["xyz"]
        n_tr = int(xyz_p.size(0))
        if n_tr == 0:
            return tb
        feat_p: Tensor = packed["feat"]
        ptr_l = packed["obs_ptr"].tolist()
        vid_l = packed["obs_vid"].tolist()
        kp_l = packed["obs_kp"].tolist()
        px_p: Tensor = packed["obs_px"]
        del packed

        f_dt = feat_dtype or feat_p.dtype
        if only_views is None:
            xyz_buf = xyz_p.to(device=storage_dev, dtype=torch.float32).contiguous()
            feat_buf = feat_p.to(device=storage_dev, dtype=f_dt).contiguous()
            obs_buf = px_p.to(device=storage_dev, dtype=torch.float32).contiguous()
            for ti in range(n_tr):
                s0, s1 = ptr_l[ti], ptr_l[ti + 1]
                if s1 <= s0:
                    continue
                obs_d = {vid_l[m]: obs_buf[m] for m in range(s0, s1)}
                kp_d = {vid_l[m]: kp_l[m] for m in range(s0, s1) if kp_l[m] >= 0}
                tb.add_track(_Track(xyz=xyz_buf[ti], feat=feat_buf[ti], obs=obs_d, obs_kp=kp_d))
            return tb

        # Filtered view subset: gather only kept tracks & observations into compact contiguous buffers
        keep_t_idx: list[int] = []
        keep_m_idx: list[int] = []
        obs_meta_p: list[tuple[list[tuple[int, int]], dict[int, int]]] = []
        for ti in range(n_tr):
            s0, s1 = ptr_l[ti], ptr_l[ti + 1]
            vp: list[tuple[int, int]] = []
            kp_d: dict[int, int] = {}
            for m in range(s0, s1):
                vm = vid_l[m]
                if vm in only_views:
                    vp.append((vm, len(keep_m_idx)))
                    keep_m_idx.append(m)
                    if kp_l[m] >= 0:
                        kp_d[vm] = kp_l[m]
            if vp:
                keep_t_idx.append(ti)
                obs_meta_p.append((vp, kp_d))
        if not keep_t_idx:
            return tb
        kt = torch.tensor(keep_t_idx, dtype=torch.long)
        km = torch.tensor(keep_m_idx, dtype=torch.long)
        xyz_buf = xyz_p.index_select(0, kt).to(device=storage_dev, dtype=torch.float32).contiguous()
        feat_buf = feat_p.index_select(0, kt).to(device=storage_dev, dtype=f_dt).contiguous()
        obs_buf = px_p.index_select(0, km).to(device=storage_dev, dtype=torch.float32).contiguous()
        for idx_t, (vp, kp_d) in enumerate(obs_meta_p):
            tb.add_track(
                _Track(
                    xyz=xyz_buf[idx_t],
                    feat=feat_buf[idx_t],
                    obs={ikv: obs_buf[pos] for ikv, pos in vp},
                    obs_kp=kp_d,
                )
            )
        return tb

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


class _GlobalStitchMixin:
    """Mixin implementing multi-world Sim(3) stitching, spatial loop closure & 3-stage Global LM BA."""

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

    def _stitch_multi_world(
        self,
        images,
        feats: list[ViewFeatures],
        edges: dict[tuple[int, int], _PairEdge],
        world_subsets: list[list[int]],
        *,
        ckpt_root: Path | None,
        stage1_ckpt: Path | None,
        compact: bool,
        store_dev: torch.device,
        dev: torch.device,
        dt_s1: float,
        t_s2: float,
        s1_peak_mb: float = 0.0,
        field_builder: Callable | None,
    ) -> tuple[object, SceneScaleCalibration, AlignmentReport]:
        v = len(images)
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
                except Exception as exc:
                    print(f"[Stage 2/3 World {wi + 1}/{n_worlds} Warning] failed to resume {w_ckpt.name}: {exc!r} (recomputing)", flush=True)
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
                    tracks_packed = _pack_track_bank(tb_w)
                    _atomic_torch_save(
                        {
                            "subset": list(subset),
                            "poses_w2c": {int(kv): tv.detach().cpu() for kv, tv in w_res["poses_w2c"].items()},
                            "tracks_packed": tracks_packed,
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
                    del tracks_packed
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

        s2_peak_mb = (
            round(float(torch.cuda.max_memory_allocated(dev)) / (1024.0 * 1024.0), 1)
            if dev.type == "cuda"
            else 0.0
        )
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
            stage1_peak_vram_mb=round(float(s1_peak_mb), 1),
            stage2_peak_vram_mb=s2_peak_mb,
        )
        return field, cal, report
