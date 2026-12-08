"""CCR-SfM: Cheirality-Convex Joint Ray-Consensus Global SfM (zero-incremental, pure-rotation safe).

Replaces brittle incremental PnP + multi-world Sim(3) stitching with a 5-stage pure-PyTorch global solve:
  1. Batched GPU Essential decomposition + calibrated pure-rotation Kabsch fallback (0-deg parallax safe).
  2. Spectral/MST SO(3) initialization + Cauchy-IRLS Lie-algebra Gauss-Newton global rotation averaging.
  3. Vectorized known-rotation multi-view Track Union-Find with GPU ray-angle parallax filtering.
  4. Cheirality-Convex Joint Ray-Consensus (CCR) via analytic 3x3 track Schur elimination & KKT mean-depth
     normalization with inverse-squared-depth (1/z^2) scale-invariant IRLS reweighting.
  5. Optional spatial loop-edge discovery + 2-pass global analytic Schur LM Bundle Adjustment.
"""
from __future__ import annotations

import gc
import heapq
import math
from time import perf_counter
from typing import Callable

import torch
from torch import Tensor
from torch.nn import functional as F

from ..core.geometry import pixel_to_norm, se3_from_rt
from ..core.jstp_priors import SceneScaleCalibration
from .ba_lm import lm_bundle_adjustment, lm_refine_pose_single
from .features import (
    ViewFeatures,
    estimate_focal_from_fundamental_edges,
    estimate_pure_rotation_ransac,
)
from .tracks import TrackBank, _PairEdge, _Track, fuse_cross_world_edges, retriangulate_tracks


def _so3_exp_batch(w: Tensor) -> Tensor:
    """Batched Rodrigues exp([w]_x) supporting float32/float64, w: [..., 3] -> [..., 3, 3]."""
    theta = w.norm(dim=-1, keepdim=True)
    theta2 = theta * theta
    A = torch.where(theta > 1e-6, torch.sin(theta) / theta.clamp_min(1e-12), 1.0 - theta2 / 6.0)
    B = torch.where(theta > 1e-6, (1.0 - torch.cos(theta)) / theta2.clamp_min(1e-12), 0.5 - theta2 / 24.0)
    wx, wy, wz = w[..., 0], w[..., 1], w[..., 2]
    z = torch.zeros_like(wx)
    K = torch.stack(
        (
            torch.stack((z, -wz, wy), dim=-1),
            torch.stack((wz, z, -wx), dim=-1),
            torch.stack((-wy, wx, z), dim=-1),
        ),
        dim=-2,
    )
    I = torch.eye(3, device=w.device, dtype=w.dtype).expand_as(K)
    return I + A.unsqueeze(-1) * K + B.unsqueeze(-1) * (K @ K)


def _so3_log_batch(R: Tensor) -> Tensor:
    """Batched SO(3) log map supporting float32/float64, R: [..., 3, 3] -> [..., 3]."""
    tr = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
    cos_t = ((tr - 1.0) * 0.5).clamp(-1.0 + 1e-7, 1.0 - 1e-7)
    theta = torch.acos(cos_t)
    v = torch.stack(
        (R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]),
        dim=-1,
    ) * 0.5
    sin_t = torch.sin(theta)
    scale = torch.where(theta > 1e-5, theta / sin_t.clamp_min(1e-12), 1.0 + theta * theta / 6.0)
    near_pi = theta > 3.10
    if near_pi.any():
        v_norm = v.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        return torch.where(near_pi.unsqueeze(-1), (v / v_norm) * theta.unsqueeze(-1), v * scale.unsqueeze(-1))
    return v * scale.unsqueeze(-1)


@torch.no_grad()
def batch_extract_pairwise_rotations(
    edges: dict[tuple[int, int], _PairEdge],
    K_fn: Callable[[int], Tensor],
    dev: torch.device,
    *,
    min_inliers: int = 12,
    max_pts_check: int = 48,
    chunk_edges: int = 4096,
    seed: int = 42,
) -> tuple[list[tuple[int, int]], Tensor, Tensor, Tensor, Tensor, int]:
    """Vectorized batched GPU Essential decomposition + pure-rotation Kabsch fallback for all F-edges."""
    f_keys: list[tuple[int, int]] = []
    beam_keys: list[tuple[int, int]] = []
    for key, e in edges.items():
        n_inl = int(e.num_inliers or (e.beams[0].inliers if e.beams else 0))
        if n_inl < min_inliers:
            continue
        if e.F_mat is not None:
            f_keys.append(key)
        elif e.beams:
            beam_keys.append(key)

    out_keys: list[tuple[int, int]] = []
    out_ei: list[int] = []
    out_ej: list[int] = []
    out_R: list[Tensor] = []
    out_w: list[float] = []
    n_rot_fb = 0

    # Direct beam edges (e.g. tiny synthetic scenes without F_mat)
    for key in beam_keys:
        e = edges[key]
        out_keys.append(key)
        out_ei.append(e.i)
        out_ej.append(e.j)
        out_R.append(e.beams[0].T_21[:3, :3].to(dev, dtype=torch.float64))
        out_w.append(float(max(1, e.beams[0].inliers)))

    if f_keys:
        k_cache: dict[int, Tensor] = {}
        W = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], device=dev, dtype=torch.float64)

        def _get_K(vid: int) -> Tensor:
            if vid not in k_cache:
                k_cache[vid] = K_fn(vid).to(dev, dtype=torch.float64)
            return k_cache[vid]

        for c0 in range(0, len(f_keys), chunk_edges):
            c_keys = f_keys[c0 : c0 + chunk_edges]
            Ec = len(c_keys)
            F_l, Ki_l, Kj_l, n_inl_l = [], [], [], []
            p1_l, p2_l, m_l = [], [], []
            for key in c_keys:
                e = edges[key]
                F_l.append(e.F_mat.double())
                Ki_l.append(_get_K(e.i))
                Kj_l.append(_get_K(e.j))
                n_inl_l.append(int(e.num_inliers))
                n_p = int(e.pts_i_px.size(0))
                if n_p > max_pts_check:
                    idx = torch.linspace(0, n_p - 1, max_pts_check).long()
                    p1, p2 = e.pts_i_px[idx], e.pts_j_px[idx]
                    m = torch.ones(max_pts_check, dtype=torch.bool)
                else:
                    p1 = torch.zeros((max_pts_check, 2), dtype=torch.float32)
                    p2 = torch.zeros((max_pts_check, 2), dtype=torch.float32)
                    m = torch.zeros(max_pts_check, dtype=torch.bool)
                    p1[:n_p] = e.pts_i_px
                    p2[:n_p] = e.pts_j_px
                    m[:n_p] = True
                p1_l.append(p1)
                p2_l.append(p2)
                m_l.append(m)

            F_all = torch.stack(F_l, dim=0).to(dev)
            Ki_all = torch.stack(Ki_l, dim=0)
            Kj_all = torch.stack(Kj_l, dim=0)
            E_mat = Kj_all.transpose(-1, -2) @ F_all @ Ki_all
            U, _, Vh = torch.linalg.svd(E_mat)
            neg_u = torch.linalg.det(U) < 0
            neg_v = torch.linalg.det(Vh) < 0
            U[neg_u, :, 2] *= -1.0
            Vh[neg_v, 2, :] *= -1.0

            R1 = U @ W.unsqueeze(0) @ Vh
            R2 = U @ W.t().unsqueeze(0) @ Vh
            t_dir = U[:, :, 2]

            p1_t = torch.stack(p1_l, dim=0).to(dev, dtype=torch.float64)
            p2_t = torch.stack(p2_l, dim=0).to(dev, dtype=torch.float64)
            mask_t = torch.stack(m_l, dim=0).to(dev)

            fx_i = Ki_all[:, 0, 0].unsqueeze(1)
            fy_i = Ki_all[:, 1, 1].unsqueeze(1)
            cx_i = Ki_all[:, 0, 2].unsqueeze(1)
            cy_i = Ki_all[:, 1, 2].unsqueeze(1)
            fx_j = Kj_all[:, 0, 0].unsqueeze(1)
            fy_j = Kj_all[:, 1, 1].unsqueeze(1)
            cx_j = Kj_all[:, 0, 2].unsqueeze(1)
            cy_j = Kj_all[:, 1, 2].unsqueeze(1)

            x1 = torch.stack(((p1_t[..., 0] - cx_i) / fx_i, (p1_t[..., 1] - cy_i) / fy_i, torch.ones_like(p1_t[..., 0])), dim=-1)
            x2 = torch.stack(((p2_t[..., 0] - cx_j) / fx_j, (p2_t[..., 1] - cy_j) / fy_j, torch.ones_like(p2_t[..., 0])), dim=-1)
            x1_n = x1 / x1.norm(dim=-1, keepdim=True)
            x2_n = x2 / x2.norm(dim=-1, keepdim=True)

            best_ok = torch.full((Ec,), -1, device=dev, dtype=torch.long)
            best_R = R1.clone()
            best_par = torch.zeros(Ec, device=dev, dtype=torch.float64)

            for R_c, t_sign in ((R1, 1.0), (R1, -1.0), (R2, 1.0), (R2, -1.0)):
                t_c = (t_sign * t_dir).unsqueeze(1)
                d1 = torch.bmm(x1_n, R_c.transpose(-1, -2))
                a = (d1 * x2_n).sum(dim=-1).clamp(-0.999999, 0.999999)
                b2 = (x2_n * t_c).sum(dim=-1)
                b1 = -(d1 * t_c).sum(dim=-1)
                denom = (1.0 - a * a).clamp_min(1e-10)
                s2 = (b2 + a * b1) / denom
                s1 = (a * b2 + b1) / denom
                ok = mask_t & (s1 > 0.05) & (s2 > 0.05) & (s1 < 250.0) & (s2 < 250.0)
                cnt = ok.sum(dim=-1)
                ang_deg = torch.acos(a.clamp(-1.0, 1.0)) * (180.0 / math.pi)
                ang_m = torch.where(ok, ang_deg, torch.full_like(ang_deg, float("nan")))
                med_par = torch.nanmedian(ang_m, dim=-1).values
                med_par = torch.where(torch.isfinite(med_par), med_par, torch.zeros_like(med_par))

                better = cnt > best_ok
                best_ok = torch.where(better, cnt, best_ok)
                best_R = torch.where(better.view(Ec, 1, 1), R_c, best_R)
                best_par = torch.where(better, med_par, best_par)

            ok_frac = best_ok.double() / mask_t.sum(dim=-1).clamp_min(1).double()
            good_ess = (best_par >= 0.8) & (ok_frac >= 0.48)
            w_chunk = torch.tensor(n_inl_l, device=dev, dtype=torch.float64) * ok_frac

            low_idx = (~good_ess).nonzero(as_tuple=False).squeeze(-1).cpu().tolist()
            for loc_i in low_idx:
                e = edges[c_keys[loc_i]]
                pi, pj = e.pts_i_px.to(dev), e.pts_j_px.to(dev)
                Ki_f, Kj_f = Ki_all[loc_i].float(), Kj_all[loc_i].float()
                R_rot, _, n_rot, _ = estimate_pure_rotation_ransac(
                    pi, pj, Ki_f, Kj_f, e.weights.to(dev),
                    iters=48, thresh_px=8.0, min_inliers=max(min_inliers, int(0.45 * pi.size(0))), seed=seed + c0 + loc_i,
                )
                if R_rot is not None:
                    best_R[loc_i] = R_rot.double()
                    w_chunk[loc_i] = float(n_rot) * 0.7
                    good_ess[loc_i] = True
                    n_rot_fb += 1

            keep_c = good_ess.nonzero(as_tuple=False).squeeze(-1)
            for loc_i in keep_c.cpu().tolist():
                key = c_keys[loc_i]
                e = edges[key]
                out_keys.append(key)
                out_ei.append(e.i)
                out_ej.append(e.j)
                out_R.append(best_R[loc_i])
                out_w.append(float(w_chunk[loc_i].item()))

    if not out_keys:
        return [], torch.empty(0, device=dev, dtype=torch.long), torch.empty(0, device=dev, dtype=torch.long), torch.empty((0, 3, 3), device=dev, dtype=torch.float64), torch.empty(0, device=dev, dtype=torch.float64), 0

    return (
        out_keys,
        torch.tensor(out_ei, device=dev, dtype=torch.long),
        torch.tensor(out_ej, device=dev, dtype=torch.long),
        torch.stack(out_R, dim=0),
        torch.tensor(out_w, device=dev, dtype=torch.float64),
        n_rot_fb,
    )


def _largest_connected_component(num_views: int, ei: list[int], ej: list[int]) -> list[int]:
    adj: dict[int, list[int]] = {}
    for a, b in zip(ei, ej):
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    seen: set[int] = set()
    best: list[int] = []
    for v in range(num_views):
        if v in seen or v not in adj:
            continue
        comp = []
        q = [v]
        seen.add(v)
        while q:
            u = q.pop()
            comp.append(u)
            for nb in adj.get(u, ()):
                if nb not in seen:
                    seen.add(nb)
                    q.append(nb)
        if len(comp) > len(best):
            best = comp
    return sorted(best)


@torch.no_grad()
def global_rotation_averaging(
    num_views: int,
    edge_i: Tensor,
    edge_j: Tensor,
    R_ji: Tensor,
    edge_w: Tensor,
    dev: torch.device,
) -> tuple[Tensor, Tensor]:
    """Spectral/MST-selected SO(3) initialization + Cauchy-IRLS Lie-algebra Gauss-Newton averaging."""
    V = num_views
    E = int(edge_i.numel())
    # Use float64 up to 512 views, float32 for huge graphs (>512 views) to keep solve < 50ms & VRAM < 150MB
    s_dtype = torch.float64 if V <= 512 else torch.float32
    R_ji_s = R_ji.to(dev, dtype=s_dtype)
    ew_s = edge_w.to(dev, dtype=s_dtype)
    ei_c, ej_c, ew_c = edge_i.cpu().tolist(), edge_j.cpu().tolist(), ew_s.cpu().tolist()

    # Candidate A: Maximum-Weight Spanning Tree (O(E log V), scales to any V, immune to weak cuts)
    adj: dict[int, list[tuple[float, int, Tensor]]] = {v: [] for v in range(V)}
    Rji_cpu = R_ji_s.cpu()
    for idx in range(E):
        i, j, wv = ei_c[idx], ej_c[idx], ew_c[idx]
        adj[i].append((wv, j, Rji_cpu[idx]))
        adj[j].append((wv, i, Rji_cpu[idx].t()))
    R_mst = torch.eye(3, dtype=s_dtype).unsqueeze(0).repeat(V, 1, 1)
    vis = {0}
    heap = [(-wv, 0, nb, Rij) for wv, nb, Rij in adj[0]]
    heapq.heapify(heap)
    while heap and len(vis) < V:
        _, u, nb, R_nb_u = heapq.heappop(heap)
        if nb in vis:
            continue
        vis.add(nb)
        R_mst[nb] = R_nb_u @ R_mst[u]
        for wv2, nb2, R2 in adj[nb]:
            if nb2 not in vis:
                heapq.heappush(heap, (-wv2, nb, nb2, R2))
    R_mst = R_mst.to(dev)

    def _med_err(Rc: Tensor) -> float:
        R_e = Rc[edge_j] @ Rc[edge_i].transpose(-1, -2) @ R_ji_s.transpose(-1, -2)
        return float(_so3_log_batch(R_e).norm(dim=-1).median().item())

    # Candidate B: Spectral SO(3) synchronization (exact eigh for V<=512; sparse power iteration for V>512)
    deg = torch.zeros(V, device=dev, dtype=s_dtype)
    deg.scatter_add_(0, edge_i, ew_s)
    deg.scatter_add_(0, edge_j, ew_s)
    inv_sqrt_d = torch.where(deg > 0, deg.clamp_min(1e-12).rsqrt(), torch.zeros_like(deg))
    w_norm = ew_s * inv_sqrt_d[edge_i] * inv_sqrt_d[edge_j]

    r_idx = (edge_j.unsqueeze(-1) * 3 + torch.arange(3, device=dev)).unsqueeze(-1).expand(E, 3, 3)
    c_idx = (edge_i.unsqueeze(-1) * 3 + torch.arange(3, device=dev)).unsqueeze(-2).expand(E, 3, 3)

    if V <= 512:
        M = torch.zeros((3 * V, 3 * V), device=dev, dtype=s_dtype)
        M.diagonal().fill_(1.0)
        M.index_put_((r_idx.reshape(-1), c_idx.reshape(-1)), (w_norm.view(E, 1, 1) * R_ji_s).reshape(-1), accumulate=True)
        M.index_put_((c_idx.reshape(-1), r_idx.reshape(-1)), (w_norm.view(E, 1, 1) * R_ji_s.transpose(-1, -2)).reshape(-1), accumulate=True)
        _, eigvecs = torch.linalg.eigh(M)
        Y = eigvecs[:, -3:].reshape(V, 3, 3) * inv_sqrt_d.view(V, 1, 1).clamp_min(1e-6)
        del M
    else:
        # Matrix-free normalized block power iteration starting from degree-weighted MST (converges in < 0.05s!)
        Y_blk = R_mst * deg.clamp_min(1e-6).sqrt().view(V, 1, 1)
        for _ in range(25):
            Z = Y_blk.clone()
            Z.index_add_(0, edge_j, w_norm.view(E, 1, 1) * (R_ji_s @ Y_blk[edge_i]))
            Z.index_add_(0, edge_i, w_norm.view(E, 1, 1) * (R_ji_s.transpose(-1, -2) @ Y_blk[edge_j]))
            Q_orth, _ = torch.linalg.qr(Z.reshape(3 * V, 3))
            Y_blk = Q_orth.reshape(V, 3, 3)
        Y = Y_blk * inv_sqrt_d.view(V, 1, 1).clamp_min(1e-6)

    if float(torch.linalg.det(Y).median().item()) < 0.0:
        Y = -Y
    U, _, Vh = torch.linalg.svd(Y)
    det_s = torch.sign(torch.linalg.det(U @ Vh))
    det_s = torch.where(det_s == 0, torch.ones_like(det_s), det_s)
    D = torch.eye(3, device=dev, dtype=s_dtype).unsqueeze(0).repeat(V, 1, 1)
    D[:, 2, 2] = det_s
    R_spec = U @ D @ Vh
    R_spec = R_spec @ R_spec[0].t().unsqueeze(0)

    R = R_spec if _med_err(R_spec) <= _med_err(R_mst) else R_mst

    # Cauchy-IRLS Lie-algebra Gauss-Newton (R_ji * dw_i - dw_j = +r_vec)
    sigmas_deg = (20.0, 15.0, 10.0, 8.0, 5.0, 4.0, 3.0, 2.0, 1.5, 1.0, 0.8, 0.6, 0.6)
    for sigma_deg in sigmas_deg:
        sigma = math.radians(sigma_deg)
        R_err = R[edge_j] @ R[edge_i].transpose(-1, -2) @ R_ji_s.transpose(-1, -2)
        r_vec = _so3_log_batch(R_err)
        r_norm = r_vec.norm(dim=-1)
        w_irls = ew_s / (1.0 + (r_norm / sigma).square())

        H = torch.zeros((3 * V, 3 * V), device=dev, dtype=s_dtype)
        b = torch.zeros((3 * V,), device=dev, dtype=s_dtype)
        w_sum_i = torch.zeros(V, device=dev, dtype=s_dtype).scatter_add_(0, edge_i, w_irls)
        w_sum_j = torch.zeros(V, device=dev, dtype=s_dtype).scatter_add_(0, edge_j, w_irls)
        H.diagonal().add_((w_sum_i + w_sum_j + 1e-5).unsqueeze(-1).expand(V, 3).reshape(-1))

        off_ji = -w_irls.view(E, 1, 1) * R_ji_s
        H.index_put_((r_idx.reshape(-1), c_idx.reshape(-1)), off_ji.reshape(-1), accumulate=True)
        H.index_put_((c_idx.reshape(-1), r_idx.reshape(-1)), off_ji.transpose(-1, -2).reshape(-1), accumulate=True)

        bi = w_irls.unsqueeze(-1) * (R_ji_s.transpose(-1, -2) @ r_vec.unsqueeze(-1)).squeeze(-1)
        bj = -(w_irls.unsqueeze(-1) * r_vec)
        b.reshape(V, 3).index_add_(0, edge_i, bi)
        b.reshape(V, 3).index_add_(0, edge_j, bj)

        dw_free = torch.linalg.solve(H[3:, 3:], b[3:])
        dw = torch.cat((torch.zeros(3, device=dev, dtype=s_dtype), dw_free), dim=0).reshape(V, 3)
        R = _so3_exp_batch(dw) @ R

    R_err = R[edge_j] @ R[edge_i].transpose(-1, -2) @ R_ji_s.transpose(-1, -2)
    err_deg = _so3_log_batch(R_err).norm(dim=-1) * (180.0 / math.pi)
    return R.float(), err_deg.float()


@torch.no_grad()
def build_global_tracks_fast(
    num_views: int,
    edges: dict[tuple[int, int], _PairEdge],
    valid_edge_keys: list[tuple[int, int]],
    R_w2c: Tensor,
    K_stack: Tensor,
    dev: torch.device,
    *,
    min_par_deg_2view: float = 1.5,
    min_par_deg_3view: float = 0.6,
    max_obs_per_track: int = 16,
    max_tracks: int = 120_000,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Fast Union-Find global track graph + GPU-vectorized known-rotation parallax filter.

    Returns (obs_v, obs_k, obs_px, obs_d, obs_kp) for all surviving multi-view tracks.
    """
    node_id: dict[tuple[int, int], int] = {}
    node_v: list[int] = []
    node_kp: list[int] = []
    node_x: list[float] = []
    node_y: list[float] = []
    parent: list[int] = []

    def get_node(v: int, kp: int, x: float, y: float) -> int:
        key = (v, kp)
        nid = node_id.get(key)
        if nid is None:
            nid = len(parent)
            node_id[key] = nid
            node_v.append(v)
            node_kp.append(kp)
            node_x.append(x)
            node_y.append(y)
            parent.append(nid)
        return nid

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for key in valid_edge_keys:
        e = edges[key]
        if e.idx_i is None or e.idx_j is None:
            continue
        vi, vj = e.i, e.j
        for ka, kb, pa, pb in zip(e.idx_i.tolist(), e.idx_j.tolist(), e.pts_i_px.tolist(), e.pts_j_px.tolist()):
            if ka < 0 or kb < 0:
                continue
            na = get_node(vi, int(ka), float(pa[0]), float(pa[1]))
            nb = get_node(vj, int(kb), float(pb[0]), float(pb[1]))
            ra, rb = find(na), find(nb)
            if ra != rb:
                if ra < rb:
                    parent[rb] = ra
                else:
                    parent[ra] = rb

    groups: dict[int, list[int]] = {}
    for nid in range(len(parent)):
        groups.setdefault(find(nid), []).append(nid)

    # Filter conflicting tracks (same view twice) & subsample long tracks on CPU (pure list ops, fast!)
    cand_tracks: list[list[int]] = []
    for nids in groups.values():
        m = len(nids)
        if m < 2:
            continue
        seen_v: set[int] = set()
        conflict = False
        for nid in nids:
            vv = node_v[nid]
            if vv in seen_v:
                conflict = True
                break
            seen_v.add(vv)
        if conflict:
            continue
        if m > max_obs_per_track:
            nids.sort(key=lambda nid: node_v[nid])
            step = m / float(max_obs_per_track)
            nids = [nids[int(k * step)] for k in range(max_obs_per_track)]
        cand_tracks.append(nids)

    if not cand_tracks:
        empty_l = torch.empty(0, dtype=torch.long)
        return empty_l, empty_l, torch.empty((0, 2)), torch.empty((0, 3)), empty_l

    # Prefer longer multi-view tracks when capping huge scenes (e.g. >120k tracks on 1,678-view aerials)
    if len(cand_tracks) > max_tracks:
        cand_tracks.sort(key=len, reverse=True)
        cand_tracks = cand_tracks[:max_tracks]

    M_cand = len(cand_tracks)
    # Vectorized GPU ray computation + exact pairwise max-angle filter across ALL M_cand tracks in < 50ms!
    pad_v = torch.zeros((M_cand, max_obs_per_track), dtype=torch.long)
    pad_kp = torch.full((M_cand, max_obs_per_track), -1, dtype=torch.long)
    pad_px = torch.zeros((M_cand, max_obs_per_track, 2), dtype=torch.float32)
    pad_m = torch.zeros((M_cand, max_obs_per_track), dtype=torch.bool)
    deg_t = torch.empty(M_cand, dtype=torch.long)

    for ti, nids in enumerate(cand_tracks):
        ln = len(nids)
        deg_t[ti] = ln
        for j, nid in enumerate(nids):
            pad_v[ti, j] = node_v[nid]
            pad_kp[ti, j] = node_kp[nid]
            pad_px[ti, j, 0] = node_x[nid]
            pad_px[ti, j, 1] = node_y[nid]
            pad_m[ti, j] = True

    R_g = R_w2c.to(dev, dtype=torch.float32)
    K_g = K_stack.to(dev, dtype=torch.float32)
    cos_2v = math.cos(math.radians(min_par_deg_2view))
    cos_3v = math.cos(math.radians(min_par_deg_3view))

    keep_track = torch.zeros(M_cand, dtype=torch.bool)
    rays_all = torch.empty((M_cand, max_obs_per_track, 3), dtype=torch.float32)
    chunk_t = 16384
    for t0 in range(0, M_cand, chunk_t):
        t1 = min(M_cand, t0 + chunk_t)
        vc = pad_v[t0:t1].to(dev)
        pxc = pad_px[t0:t1].to(dev)
        mc = pad_m[t0:t1].to(dev)
        dc = deg_t[t0:t1].to(dev)

        fx = K_g[vc, 0, 0]
        fy = K_g[vc, 1, 1]
        cx = K_g[vc, 0, 2]
        cy = K_g[vc, 1, 2]
        rc = torch.stack(((pxc[..., 0] - cx) / fx, (pxc[..., 1] - cy) / fy, torch.ones_like(fx)), dim=-1)
        rc = rc / rc.norm(dim=-1, keepdim=True)
        # World rays: d_w = R_w2c^T @ rc
        rw = torch.einsum("bmji,bmj->bmi", R_g[vc], rc)
        rays_all[t0:t1] = rw.cpu()

        # Pairwise dot matrix [B, L, L], mask invalid slots to +2.0 so min ignores them
        dots = torch.bmm(rw, rw.transpose(-1, -2))
        pair_ok = mc.unsqueeze(2) & mc.unsqueeze(1)
        dots = torch.where(pair_ok, dots, torch.full_like(dots, 2.0))
        min_dot = dots.amin(dim=(1, 2))
        thr = torch.where(dc >= 3, torch.full_like(min_dot, cos_3v), torch.full_like(min_dot, cos_2v))
        keep_track[t0:t1] = (min_dot <= thr).cpu()

    kept_idx = keep_track.nonzero(as_tuple=False).squeeze(-1)
    if kept_idx.numel() == 0:
        empty_l = torch.empty(0, dtype=torch.long)
        return empty_l, empty_l, torch.empty((0, 2)), torch.empty((0, 3)), empty_l

    kv = pad_v[kept_idx]
    kkp = pad_kp[kept_idx]
    kpx = pad_px[kept_idx]
    kd = rays_all[kept_idx]
    km = pad_m[kept_idx]
    new_tid = torch.arange(kept_idx.numel(), dtype=torch.long).unsqueeze(1).expand_as(kv)

    return kv[km], new_tid[km], kpx[km], kd[km], kkp[km]


@torch.no_grad()
def solve_ccr_positions(
    num_views: int,
    num_tracks: int,
    obs_v: Tensor,
    obs_k: Tensor,
    obs_d: Tensor,
    dev: torch.device,
    *,
    num_iters: int = 16,
    z_min: float = 0.10,
    lam_cheir: float = 4.0,
    eps_reg: float = 1e-5,
) -> tuple[Tensor, Tensor]:
    """Cheirality-Convex Joint Ray-Consensus (CCR) via Analytic Track Schur Elimination.

    Solves simultaneously for ALL camera centers c [V,3] and ALL 3D points X [M,3] without pairwise t_ij:
      min  1/2 sum w_ik ||(I - d d^T)(X_k - c_i)||^2 + lam/2 sum w_ik a_ik (d^T(X_k - c_i) - z_min)^2
      s.t. mean_depth = 1.0, c_0 = 0
    using multi-view degree boost + inverse-squared-depth (1/z^2) scale-invariant IRLS reweighting.
    """
    V, M = num_views, num_tracks
    E = int(obs_v.numel())
    s_dtype = torch.float64 if V <= 450 else torch.float32
    v_t = obs_v.to(dev)
    k_t = obs_k.to(dev)
    d_t = obs_d.to(dev, dtype=s_dtype)
    eye3 = torch.eye(3, device=dev, dtype=s_dtype)

    ddT = d_t.unsqueeze(-1) * d_t.unsqueeze(-2)
    P_ik = eye3.unsqueeze(0) - ddT

    order = torch.argsort(k_t)
    v_s, k_s, d_s, ddT_s, P_s = v_t[order], k_t[order], d_t[order], ddT[order], P_ik[order]

    counts_k = torch.bincount(k_s, minlength=M)
    deg_obs = counts_k[k_s].to(s_dtype)
    deg_boost = torch.where(deg_obs >= 3, (deg_obs / 2.0).clamp(max=4.0), torch.full_like(deg_obs, 0.5))

    ptr_k = torch.zeros(M + 1, device=dev, dtype=torch.long)
    ptr_k[1:] = torch.cumsum(counts_k, dim=0)
    ptr_k_cpu = ptr_k.cpu().tolist()

    w_s = deg_boost.clone()
    alpha_s = torch.full((E,), 1.0 / float(max(1, E)), device=dev, dtype=s_dtype)
    active_s = torch.zeros(E, device=dev, dtype=s_dtype)

    c = torch.zeros((V, 3), device=dev, dtype=s_dtype)
    X = torch.zeros((M, 3), device=dev, dtype=s_dtype)
    # Keep dense Schur chunk B_blk <= ~80 MB VRAM at any V (even V=1,678!)
    bytes_per_elem = 8 if s_dtype == torch.float64 else 4
    chunk_tracks = max(128, min(4096, int((80 * 1024 * 1024) // max(1, V * 9 * bytes_per_elem))))
    reg_eff = max(float(eps_reg), 1e-4 if s_dtype == torch.float32 else 1e-5)

    for it in range(num_iters):
        w_ch = lam_cheir * w_s * active_s
        Q_s = w_s.view(E, 1, 1) * P_s + w_ch.view(E, 1, 1) * ddT_s
        q0_s = (w_ch * z_min).unsqueeze(-1) * d_s
        q1_s = alpha_s.unsqueeze(-1) * d_s

        A = torch.zeros((M, 3, 3), device=dev, dtype=s_dtype).index_add_(0, k_s, Q_s)
        A += reg_eff * eye3.unsqueeze(0)
        A_inv = torch.linalg.inv(A)

        b0 = torch.zeros((M, 3), device=dev, dtype=s_dtype).index_add_(0, k_s, q0_s)
        b1 = torch.zeros((M, 3), device=dev, dtype=s_dtype).index_add_(0, k_s, q1_s)

        D_c = torch.zeros((V, 3, 3), device=dev, dtype=s_dtype).index_add_(0, v_s, Q_s)
        D_c += reg_eff * eye3.unsqueeze(0)
        q0_c = torch.zeros((V, 3), device=dev, dtype=s_dtype).index_add_(0, v_s, q0_s)
        q1_c = torch.zeros((V, 3), device=dev, dtype=s_dtype).index_add_(0, v_s, q1_s)

        H = torch.zeros((3 * V, 3 * V), device=dev, dtype=s_dtype)
        # Vectorized diagonal block scatter
        vi_ar = torch.arange(V, device=dev)
        r_diag = (vi_ar.unsqueeze(-1) * 3 + torch.arange(3, device=dev)).unsqueeze(-1).expand(V, 3, 3)
        c_diag = (vi_ar.unsqueeze(-1) * 3 + torch.arange(3, device=dev)).unsqueeze(-2).expand(V, 3, 3)
        H[r_diag, c_diag] = D_c

        Ainv_b0 = torch.bmm(A_inv, b0.unsqueeze(-1)).squeeze(-1)
        Ainv_b1 = torch.bmm(A_inv, b1.unsqueeze(-1)).squeeze(-1)
        BAinv_b0 = torch.zeros((V, 3), device=dev, dtype=s_dtype).index_add_(
            0, v_s, torch.bmm(Q_s, Ainv_b0[k_s].unsqueeze(-1)).squeeze(-1)
        )
        BAinv_b1 = torch.zeros((V, 3), device=dev, dtype=s_dtype).index_add_(
            0, v_s, torch.bmm(Q_s, Ainv_b1[k_s].unsqueeze(-1)).squeeze(-1)
        )

        for k0 in range(0, M, chunk_tracks):
            k1 = min(M, k0 + chunk_tracks)
            e0, e1 = ptr_k_cpu[k0], ptr_k_cpu[k1]
            if e1 <= e0:
                continue
            nc = k1 - k0
            vc, kc, Qc = v_s[e0:e1], k_s[e0:e1] - k0, Q_s[e0:e1]
            B_blk = torch.zeros((V, 3, nc, 3), device=dev, dtype=s_dtype)
            B_blk[vc, :, kc, :] = Qc
            B_mat = B_blk.reshape(3 * V, nc, 3)
            BA_inv_mat = torch.einsum("vkm,kmn->vkn", B_mat, A_inv[k0:k1]).reshape(3 * V, 3 * nc)
            H -= BA_inv_mat @ B_mat.reshape(3 * V, 3 * nc).t()

        v_kkt = (q1_c - BAinv_b1).reshape(3 * V)
        s_mu = -float((b1 * Ainv_b1).sum().item())
        r_c = (BAinv_b0 - q0_c).reshape(3 * V)
        r_mu = float((b1 * Ainv_b0).sum().item()) - 1.0

        n_free = 3 * (V - 1)
        KKT = torch.zeros((n_free + 1, n_free + 1), device=dev, dtype=s_dtype)
        KKT[:n_free, :n_free] = H[3:, 3:]
        KKT[:n_free, n_free] = v_kkt[3:]
        KKT[n_free, :n_free] = v_kkt[3:]
        KKT[n_free, n_free] = s_mu
        rhs = torch.empty((n_free + 1,), device=dev, dtype=s_dtype)
        rhs[:n_free] = r_c[3:]
        rhs[n_free] = r_mu

        sol = torch.linalg.solve(KKT, rhs)
        c = torch.cat((torch.zeros(3, device=dev, dtype=s_dtype), sol[:n_free]), dim=0).reshape(V, 3)
        mu = float(sol[n_free].item())

        Qc_sum = torch.zeros((M, 3), device=dev, dtype=s_dtype).index_add_(
            0, k_s, torch.bmm(Q_s, c[v_s].unsqueeze(-1)).squeeze(-1)
        )
        X = torch.bmm(A_inv, (Qc_sum + b0 + mu * b1).unsqueeze(-1)).squeeze(-1)

        diff = X[k_s] - c[v_s]
        depth = (diff * d_s).sum(dim=-1)
        perp = (diff - depth.unsqueeze(-1) * d_s).norm(dim=-1)
        active_s = (depth < z_min).to(s_dtype)
        ang_err = perp / depth.clamp_min(0.20)
        if it >= 1:
            delta_ang = 0.25 if it < 5 else (0.08 if it < 9 else (0.025 if it < 13 else 0.010))
            w_rob = 1.0 / (1.0 + (ang_err / delta_ang).square())
            w_s = deg_boost * w_rob / depth.clamp(0.20, 15.0).square()
            alpha_s = w_rob / w_rob.sum().clamp_min(1e-12)

    return c.float(), X.float()


def align_global_ccr(
    aligner,
    images,
    feats: list[ViewFeatures],
    edges: dict[tuple[int, int], _PairEdge],
    *,
    dev: torch.device,
    store_dev: torch.device,
    spatial_loop_expand: bool = True,
) -> dict:
    """Run full CCR-SfM global alignment + optional spatial loop closure + 2-pass Schur LM BA.

    Returns the exact dict contract consumed by `WorldGraphAligner._build_seed_field`.
    """
    from .local_world import _focal_for_view

    t0 = perf_counter()
    V = len(images)
    w, h = images.width, images.height
    meta0 = images.get_meta(0) if hasattr(images, "get_meta") else images.items[0]
    use_focal_cal = getattr(meta0, "focal_source", "default") == "default"
    f_sweep_px = float(meta0.fx_init)
    f_cur: float | None = None
    if use_focal_cal and V >= 6:
        f_est, f_cost = estimate_focal_from_fundamental_edges(edges, w, h, dev=dev)
        if 10.0 <= f_est <= 5.0 * float(max(w, h)):
            f_sweep_px = f_cur = float(f_est)
            print(f"[Stage 2/3 CCR FocalSweep] default {meta0.fx_init:.1f} -> {f_sweep_px:.1f} px (cost={f_cost:.4f})", flush=True)

    min_edge_inl = min(aligner.cfg.min_inliers, 10) if max(w, h) < 160 else aligner.cfg.min_inliers
    K_fn = lambda vid: _focal_for_view(images, vid, f_cur, dev)

    # Step 1: Batched GPU pairwise rotations (Essential + pure-rotation fallback)
    t_s1 = perf_counter()
    key_list, edge_i, edge_j, R_ji, edge_w, n_rot_fb = batch_extract_pairwise_rotations(
        edges, K_fn, dev, min_inliers=min_edge_inl, seed=aligner.cfg.seed
    )
    if not key_list:
        raise RuntimeError("CCR-SfM: no valid pairwise geometric edges found.")

    # Restrict to largest connected component so disconnected views cannot make H singular
    cc_views = _largest_connected_component(V, edge_i.cpu().tolist(), edge_j.cpu().tolist())
    if len(cc_views) < 2:
        raise RuntimeError("CCR-SfM: view graph has fewer than 2 connected views.")
    cc_set = set(cc_views)
    g2l = {gv: lv for lv, gv in enumerate(cc_views)}
    Vc = len(cc_views)
    cc_edge_idx = [idx for idx, (ei_v, ej_v) in enumerate(zip(edge_i.cpu().tolist(), edge_j.cpu().tolist())) if ei_v in cc_set and ej_v in cc_set]
    cc_idx_t = torch.tensor(cc_edge_idx, device=dev, dtype=torch.long)
    cc_keys = [key_list[idx] for idx in cc_edge_idx]
    ei_loc = torch.tensor([g2l[int(edge_i[idx].item())] for idx in cc_edge_idx], device=dev, dtype=torch.long)
    ej_loc = torch.tensor([g2l[int(edge_j[idx].item())] for idx in cc_edge_idx], device=dev, dtype=torch.long)
    R_ji_cc = R_ji[cc_idx_t]
    ew_cc = edge_w[cc_idx_t]
    print(
        f"[Stage 2/3 CCR Step 1/5] pairwise R_ij={len(cc_keys)}/{len(edges)} (cc={Vc}/{V}, pure_rot={n_rot_fb}) ({perf_counter() - t_s1:.1f}s)",
        flush=True,
    )

    # Step 2: Global SO(3) rotation averaging
    t_s2 = perf_counter()
    R_global_loc, rot_err_deg = global_rotation_averaging(Vc, ei_loc, ej_loc, R_ji_cc, ew_cc, dev)
    rot_thresh_deg = 8.0 if max(w, h) < 160 else 6.0
    valid_rot_mask = (rot_err_deg < rot_thresh_deg).cpu().tolist()
    valid_keys = [k for k, ok in zip(cc_keys, valid_rot_mask) if ok]
    if len(valid_keys) < max(1, Vc - 1):
        valid_keys = list(cc_keys)
    print(
        f"[Stage 2/3 CCR Step 2/5] Global SO(3): med={float(rot_err_deg.median()):.3f} deg | "
        f"p90={float(rot_err_deg.quantile(0.90)):.3f} deg | kept={len(valid_keys)}/{len(cc_keys)} ({perf_counter() - t_s2:.2f}s)",
        flush=True,
    )

    # Remap edges into local [0..Vc-1] indices for vectorized track build & CCR solve
    K_stack_loc = torch.stack([K_fn(gv) for gv in cc_views], dim=0)
    # Build local-index view of valid edges cleanly
    loc_edges: dict[tuple[int, int], _PairEdge] = {}
    for k in valid_keys:
        e = edges[k]
        li, lj = g2l[e.i], g2l[e.j]
        loc_edges[(li, lj)] = _PairEdge(
            i=li, j=lj, pts_i_px=e.pts_i_px, pts_j_px=e.pts_j_px,
            pts_i_norm=e.pts_i_norm, pts_j_norm=e.pts_j_norm, weights=e.weights,
            beams=e.beams, idx_i=e.idx_i, idx_j=e.idx_j, F_mat=e.F_mat,
            num_inliers=e.num_inliers, homography_ratio=e.homography_ratio,
        )

    # Step 3: Global Track Union-Find + GPU ray-angle filter
    t_s3 = perf_counter()
    min_par_2v = 0.8 if max(w, h) < 160 else 1.5
    obs_v, obs_k, obs_px, obs_d, obs_kp = build_global_tracks_fast(
        Vc, loc_edges, list(loc_edges.keys()), R_global_loc, K_stack_loc, dev,
        min_par_deg_2view=min_par_2v, min_par_deg_3view=0.6, max_obs_per_track=16,
    )
    if obs_k.numel() == 0:
        raise RuntimeError("CCR-SfM: track union-find produced 0 valid tracks.")
    M = int(obs_k.max().item()) + 1
    # Ensure every local view in CCR has >= 1 track observation (drop zero-obs views cleanly)
    v_obs_cnt = torch.bincount(obs_v, minlength=Vc)
    active_loc = (v_obs_cnt >= 2).nonzero(as_tuple=False).squeeze(-1).tolist()
    if len(active_loc) < Vc:
        l2a = {lv: av for av, lv in enumerate(active_loc)}
        keep_o = v_obs_cnt[obs_v] >= 2
        obs_v = torch.tensor([l2a[int(x)] for x in obs_v[keep_o].tolist()], dtype=torch.long)
        obs_k_raw = obs_k[keep_o]
        uniq_k, obs_k = torch.unique(obs_k_raw, return_inverse=True)
        obs_px, obs_d, obs_kp = obs_px[keep_o], obs_d[keep_o], obs_kp[keep_o]
        cc_views = [cc_views[lv] for lv in active_loc]
        R_global_loc = R_global_loc[active_loc]
        K_stack_loc = K_stack_loc[active_loc]
        Vc = len(cc_views)
        M = int(uniq_k.numel())
    print(
        f"[Stage 2/3 CCR Step 3/5] Global Tracks: views={Vc}/{V} | tracks={M} | obs={obs_v.numel()} ({perf_counter() - t_s3:.2f}s)",
        flush=True,
    )

    # Step 4: Cheirality-Convex Joint Ray-Consensus (CCR)
    t_s4 = perf_counter()
    c_init, X_init = solve_ccr_positions(Vc, M, obs_v, obs_k, obs_d, dev, num_iters=16)
    t_init = -torch.bmm(R_global_loc, c_init.unsqueeze(-1)).squeeze(-1)

    obs_v_g, obs_k_g, obs_px_g = obs_v.to(dev), obs_k.to(dev), obs_px.to(dev)
    pc0 = torch.bmm(R_global_loc[obs_v_g], X_init[obs_k_g].unsqueeze(-1)).squeeze(-1) + t_init[obs_v_g]
    z0 = pc0[:, 2]
    fx_o = K_stack_loc[obs_v_g, 0, 0]
    fy_o = K_stack_loc[obs_v_g, 1, 1]
    cx_o = K_stack_loc[obs_v_g, 0, 2]
    cy_o = K_stack_loc[obs_v_g, 1, 2]
    uv0 = torch.stack((fx_o * pc0[:, 0] / z0.clamp_min(0.05) + cx_o, fy_o * pc0[:, 1] / z0.clamp_min(0.05) + cy_o), dim=-1)
    reproj0 = (uv0 - obs_px_g).norm(dim=-1)
    pos0 = z0 > 0.05
    med_px0 = float(reproj0[pos0].median().item()) if pos0.any() else 999.0
    print(
        f"[Stage 2/3 CCR Step 4/5] Convex Ray-Consensus (zero BA): pos_depth={100.0 * float(pos0.float().mean()):.2f}% | "
        f"med_reproj={med_px0:.2f} px ({perf_counter() - t_s4:.2f}s)",
        flush=True,
    )

    # Map back to global view IDs & build canonical TrackBank
    poses_w2c: dict[int, Tensor] = {cc_views[lv]: se3_from_rt(R_global_loc[lv], t_init[lv]).detach() for lv in range(Vc)}
    admitted_set = set(cc_views)

    # Canonical scale normalization before BA so huber/extent/max_rad are unit-consistent
    cam_cs = c_init.detach()
    good_pts_m = (X_init.norm(dim=-1) < 50.0) & torch.isfinite(X_init).all(dim=-1)
    cal = SceneScaleCalibration().to(dev)
    center, base_u = cal.fit_from_seed(cam_cs, X_init[good_pts_m] if good_pts_m.any() else X_init)
    for gv in cc_views:
        Rg = poses_w2c[gv][:3, :3]
        poses_w2c[gv] = se3_from_rt(Rg, (poses_w2c[gv][:3, 3] + Rg @ center) / base_u).detach()
    X_norm = ((X_init - center.unsqueeze(0)) / base_u).detach()
    ext = max(1.0, float(cal.extent_unit.item()) / base_u)

    # Populate TrackBank with surviving positive-depth observations (< 120 px so corner bridges enter Pass 1 Cauchy BA!)
    init_px_cap = max(25.0, 0.12 * float(max(w, h)))
    good_obs = pos0 & (reproj0 < init_px_cap)
    cnt_k = torch.zeros(M, device=dev, dtype=torch.long).scatter_add_(0, obs_k_g, good_obs.long())
    keep_tr_mask = (cnt_k >= 2) & (X_norm.norm(dim=-1) < 12.0 * ext) & torch.isfinite(X_norm).all(dim=-1)
    obs_keep = good_obs & keep_tr_mask[obs_k_g]

    tr_store_dev = torch.device("cpu") if V >= 256 else dev
    tr_feat_dtype = torch.float16 if V >= 256 else torch.float32
    f_dim = int(feats[cc_views[0]].kpts_desc.size(1)) if feats and feats[cc_views[0]].kpts_desc.numel() > 0 else 128
    dummy_feat = torch.zeros(f_dim, device=tr_store_dev, dtype=tr_feat_dtype)

    track_bank = TrackBank()
    v_keep_l = obs_v[obs_keep.cpu()].tolist()
    k_keep_l = obs_k[obs_keep.cpu()].tolist()
    kp_keep_l = obs_kp[obs_keep.cpu()].tolist()
    px_keep_buf = obs_px[obs_keep.cpu()].to(tr_store_dev).contiguous()
    X_keep_buf = X_norm.to(tr_store_dev).contiguous()

    by_k: dict[int, list[int]] = {}
    for pos_i, kv in enumerate(k_keep_l):
        by_k.setdefault(kv, []).append(pos_i)
    for kv, pos_list in by_k.items():
        if len(pos_list) < 2:
            continue
        obs_d_map: dict[int, Tensor] = {}
        obs_kp_map: dict[int, int] = {}
        for pos_i in pos_list:
            gv = cc_views[v_keep_l[pos_i]]
            obs_d_map[gv] = px_keep_buf[pos_i]
            kpi = kp_keep_l[pos_i]
            if kpi >= 0:
                obs_kp_map[gv] = kpi
        if len(obs_d_map) >= 2:
            track_bank.add_track(_Track(xyz=X_keep_buf[kv], feat=dummy_feat, obs=obs_d_map, obs_kp=obs_kp_map))

    # Pick anchor & scale reference views with highest track support & clean baseline
    anchor_v0 = max(cc_views, key=lambda gv: len(track_bank.view_to_tracks.get(gv, ())))
    c_anc0 = -(poses_w2c[anchor_v0][:3, :3].t() @ poses_w2c[anchor_v0][:3, 3])
    scale_ref_v = max(
        (gv for gv in cc_views if gv != anchor_v0),
        key=lambda gv: min(float((-(poses_w2c[gv][:3, :3].t() @ poses_w2c[gv][:3, 3]) - c_anc0).norm().item()), 1.5 * ext)
        * math.sqrt(float(max(1, len(track_bank.view_to_tracks.get(gv, ()))))),
    )

    axes = F.normalize(torch.stack([poses_w2c[gv][:3, 2].float() for gv in cc_views], dim=0), dim=-1)
    min_dot_span = float((axes @ axes.t()).min().clamp(-1.0, 1.0).item()) if len(cc_views) >= 2 else 1.0
    do_dist_ba = bool(aligner.cfg.optimize_distortion) and len(cc_views) >= 8 and max(w, h) >= 256
    do_focal_ba_wide = use_focal_cal and len(cc_views) >= 8 and min_dot_span <= 0.94
    # Nominal EXIF focal lengths (e.g. 35/36mm) often deviate 1-4% from true calibrated sensor optics;
    # when multi-angle parallax is strong (min_dot_span <= 0.85), jointly refine f within +/-8% alongside (k1, k2).
    do_focal_ba_exif = (not use_focal_cal) and do_dist_ba and len(cc_views) >= 16 and min_dot_span <= 0.85 and max(w, h) >= 512
    do_focal_ba = do_focal_ba_wide or do_focal_ba_exif
    focal_bounds = (-0.65, 0.55) if do_focal_ba_wide else (-0.08, 0.08)
    if do_focal_ba and f_cur is None:
        f_cur = float(meta0.fx_init)

    # Step 5: 2-Pass Global LM Schur BA (+ focal/k1/k2 self-calibration + spatial cross-strip loop closure!)
    t_s5 = perf_counter()
    f_sc1: list[float] = []
    dist1: list[float] = []
    f_before1 = f_cur if f_cur is not None else float(meta0.fx_init)
    ba_reproj = aligner._run_sparse_ba(
        poses_w2c, images, track_bank, admitted_set,
        anchor_view=anchor_v0, scale_ref_view=scale_ref_v, focal_override=f_cur,
        max_iters=28, huber_delta_px=max(2.5, 0.0025 * float(max(w, h))),
        loss_type="cauchy", max_rad=12.0 * ext, max_filter_px=max(10.0, 0.008 * float(max(w, h))),
        optimize_focal=do_focal_ba, optimize_distortion=do_dist_ba,
        focal_log_bounds=focal_bounds,
        focal_scale_out=f_sc1, distortion_out=dist1,
    )
    if do_focal_ba and f_sc1 and f_cur is not None:
        f_cur = max(0.45 * float(w), min(2.0 * float(w), f_cur * float(f_sc1[0])))
    k1_cal = float(dist1[0]) if (do_dist_ba and len(dist1) >= 2) else 0.0
    k2_cal = float(dist1[1]) if (do_dist_ba and len(dist1) >= 2) else 0.0
    print(
        f"[Stage 2/3 CCR GlobalBA1] views={len(admitted_set)} | tracks={len(track_bank)} | "
        f"reproj_px={ba_reproj * f_before1:.2f} | f={(f_cur or meta0.fx_init):.1f}px | "
        f"k1={k1_cal:.5f} k2={k2_cal:.5f} ({perf_counter() - t_s5:.1f}s)",
        flush=True,
    )

    loop_closures = 0
    if spatial_loop_expand and len(admitted_set) >= 48 and feats:
        admitted_sorted_tmp = sorted(admitted_set)
        n_sp = aligner._expand_spatial_cross_strip_edges(
            images, feats, edges, poses_w2c, admitted_sorted_tmp, {},
            stage1_ckpt=None, stage1_offloaded=False, compact=(V > 32),
            store_dev=store_dev, dev=dev, f_override=f_cur,
        )
        n_em, n_eo = fuse_cross_world_edges(
            track_bank, edges, {}, poses_w2c,
            lambda vid: _focal_for_view(images, vid, f_cur, dev),
            max_reproj_px=max(12.0, 0.015 * float(max(w, h))),
            device=dev,
        )
        n_ties = 0
        if len(track_bank) < min(100_000, max(45_000, 200 * V)):
            n_ties = aligner._triangulate_cross_strip_ties(
                track_bank, edges, {}, poses_w2c,
                lambda vid: _focal_for_view(images, vid, f_cur, dev),
                ext=ext, max_reproj_px=max(10.0, 0.012 * float(max(w, h))),
                max_per_edge=16, tr_store_dev=tr_store_dev, tr_feat_dtype=tr_feat_dtype, dev=dev,
            )
        loop_closures += n_sp + n_em
        if n_em > 0 or n_eo > 0 or n_ties > 0:
            print(f"[Stage 2/3 CCR LoopFuse] edges=+{n_sp} | merges={n_em} | obs={n_eo} | ties={n_ties} | tracks={len(track_bank)}", flush=True)

    # Polish any lagging cameras + retriangulate tracks (distortion-aware!) before final tight Huber BA
    aligner._polish_outlier_cameras_pnp(
        poses_w2c, track_bank, sorted(admitted_set),
        lambda vid: _focal_for_view(images, vid, f_cur, dev),
        anchor_view=anchor_v0, reproj_trigger_px=max(2.0, 0.0012 * float(max(w, h))), dev=dev,
    )
    retriangulate_tracks(
        track_bank, poses_w2c, lambda vid: _focal_for_view(images, vid, f_cur, dev),
        min_parallax_deg=0.8, max_reproj_px=max(3.5, 0.0030 * float(max(w, h))), max_rad=12.0 * ext,
        device=dev, k1=k1_cal, k2=k2_cal,
    )

    # Prune poorly-supported / high-reproj / spatial-outlier views (resolution-scale-invariant!)
    adm_list_pr = sorted(admitted_set)
    tr_cnts_pr = [len(track_bank.view_to_tracks.get(gv, ())) for gv in adm_list_pr]
    med_tr_pr = float(torch.tensor(tr_cnts_pr, dtype=torch.float32).median().item()) if tr_cnts_pr else 0.0
    if max(w, h) < 160:
        min_tr_keep = 4
    elif len(adm_list_pr) >= 24:
        min_tr_keep = max(6, min(28, int(0.12 * med_tr_pr)))
    else:
        min_tr_keep = 6
    reproj_prune_px = max(6.0, 0.0025 * float(max(w, h)))
    spatial_reproj_px = max(4.0, 0.0015 * float(max(w, h)))
    cam_cs_pr = torch.stack([-(poses_w2c[gv][:3, :3].to(dev).t() @ poses_w2c[gv][:3, 3].to(dev)) for gv in adm_list_pr], dim=0)
    cam_med_pr = cam_cs_pr.median(dim=0).values
    cam_dists_pr = (cam_cs_pr - cam_med_pr.unsqueeze(0)).norm(dim=-1)
    cam_rad_pr = max(1e-4, float(cam_dists_pr.median().item()))
    dist_by_gv = {gv: float(cam_dists_pr[idx].item()) for idx, gv in enumerate(adm_list_pr)}
    if len(adm_list_pr) >= 8:
        dmat_pr = torch.cdist(cam_cs_pr, cam_cs_pr)
        dmat_pr.fill_diagonal_(1e9)
        nn_dists_pr = dmat_pr.min(dim=-1).values
        med_nn_pr = max(1e-4, float(nn_dists_pr.median().item()))
        nn_by_gv = {gv: float(nn_dists_pr[idx].item()) for idx, gv in enumerate(adm_list_pr)}
    else:
        med_nn_pr = cam_rad_pr
        nn_by_gv = {gv: 0.0 for gv in adm_list_pr}

    bad_views: list[int] = []
    has_dist_pr = abs(k1_cal) > 1e-9 or abs(k2_cal) > 1e-9
    for gv in adm_list_pr:
        if gv == anchor_v0 or gv == scale_ref_v:
            continue
        tids_v, pxs_v, xyzs_v = track_bank.get_view_obs(gv, device=dev)
        if not tids_v or pxs_v is None or xyzs_v is None or len(tids_v) < min_tr_keep:
            bad_views.append(gv)
            continue
        Kv = _focal_for_view(images, gv, f_cur, dev)
        Tv = poses_w2c[gv].to(dev)
        pcv = xyzs_v @ Tv[:3, :3].t() + Tv[:3, 3]
        zv = pcv[:, 2]
        abv = pcv[:, :2] / zv.clamp_min(0.05).unsqueeze(-1)
        if has_dist_pr:
            r2v = (abv * abv).sum(dim=-1, keepdim=True)
            abv = abv * (1.0 + k1_cal * r2v + k2_cal * (r2v * r2v))
        uvv = torch.stack((Kv[0, 0] * abv[:, 0] + Kv[0, 2], Kv[1, 1] * abv[:, 1] + Kv[1, 2]), dim=-1)
        med_v = float(torch.where(zv > 0.05, (uvv - pxs_v).norm(dim=-1), torch.full_like(zv, 1e4)).median().item())
        far_outlier = (len(adm_list_pr) >= 24) and (dist_by_gv[gv] > 4.2 * cam_rad_pr) and (len(tids_v) < 40 or med_v > spatial_reproj_px)
        jump_outlier = (len(adm_list_pr) >= 24) and (nn_by_gv[gv] > 4.0 * med_nn_pr) and (len(tids_v) < max(36, int(0.35 * med_tr_pr)))
        if med_v > reproj_prune_px or far_outlier or jump_outlier:
            bad_views.append(gv)
    if bad_views and len(admitted_set) - len(bad_views) >= 2:
        for bv in bad_views:
            admitted_set.discard(bv)
            poses_w2c.pop(bv, None)
        print(f"[Stage 2/3 CCR PruneWeak] dropped {len(bad_views)} poorly-supported views: {bad_views[:12]}", flush=True)

    f_before2 = f_cur if f_cur is not None else float(meta0.fx_init)
    f_sc2: list[float] = []
    dist2: list[float] = []
    t_ba2 = perf_counter()
    ba_reproj = aligner._run_sparse_ba(
        poses_w2c, images, track_bank, admitted_set,
        anchor_view=anchor_v0, scale_ref_view=scale_ref_v, focal_override=f_cur,
        max_iters=36, huber_delta_px=max(1.2, 0.0005 * float(max(w, h))),
        loss_type="huber", max_rad=12.0 * ext, max_filter_px=max(3.0, 0.0018 * float(max(w, h))),
        optimize_focal=do_focal_ba, optimize_distortion=do_dist_ba,
        init_k1=k1_cal, init_k2=k2_cal,
        focal_log_bounds=focal_bounds,
        focal_scale_out=f_sc2, distortion_out=dist2,
    )
    calibrated_focal = f_before2
    if do_focal_ba and f_sc2 and f_cur is not None:
        calibrated_focal = max(0.45 * float(w), min(2.0 * float(w), f_before2 * max(1e-4, float(f_sc2[0]))))
        f_cur = calibrated_focal
    ba_reproj_px = ba_reproj * f_before2
    k1_cal = float(dist2[0]) if (do_dist_ba and len(dist2) >= 2) else k1_cal
    k2_cal = float(dist2[1]) if (do_dist_ba and len(dist2) >= 2) else k2_cal

    # Tight post-distortion retriangulation + 14-iter polish when residual still above subpixel gate
    if len(admitted_set) >= 16 and ba_reproj_px > max(1.2, 0.00025 * float(max(w, h))):
        retriangulate_tracks(
            track_bank, poses_w2c, lambda vid: _focal_for_view(images, vid, f_cur, dev),
            min_parallax_deg=0.8, max_reproj_px=max(3.0, 0.0015 * float(max(w, h))), max_rad=12.0 * ext,
            device=dev, k1=k1_cal, k2=k2_cal,
        )
        f_before3 = calibrated_focal
        f_sc3: list[float] = []
        dist3: list[float] = []
        ba_reproj = aligner._run_sparse_ba(
            poses_w2c, images, track_bank, admitted_set,
            anchor_view=anchor_v0, scale_ref_view=scale_ref_v, focal_override=f_cur,
            max_iters=16, huber_delta_px=max(1.0, 0.00035 * float(max(w, h))),
            loss_type="huber", max_rad=12.0 * ext, max_filter_px=max(2.5, 0.0012 * float(max(w, h))),
            optimize_focal=do_focal_ba, optimize_distortion=do_dist_ba,
            init_k1=k1_cal, init_k2=k2_cal,
            focal_log_bounds=focal_bounds,
            focal_scale_out=f_sc3, distortion_out=dist3,
        )
        if do_focal_ba and f_sc3 and f_cur is not None:
            calibrated_focal = max(0.45 * float(w), min(2.0 * float(w), f_before3 * max(1e-4, float(f_sc3[0]))))
            f_cur = calibrated_focal
        ba_reproj_px = ba_reproj * f_before3
        k1_cal = float(dist3[0]) if (do_dist_ba and len(dist3) >= 2) else k1_cal
        k2_cal = float(dist3[1]) if (do_dist_ba and len(dist3) >= 2) else k2_cal

    ba_reproj = ba_reproj_px / max(10.0, calibrated_focal)
    print(
        f"[Stage 2/3 CCR GlobalBA2] views={len(admitted_set)}/{V} | tracks={len(track_bank)} | "
        f"reproj_px={ba_reproj_px:.3f} | f={calibrated_focal:.2f}px | "
        f"k1={k1_cal:.5f} k2={k2_cal:.5f} ({perf_counter() - t_ba2:.1f}s | total={perf_counter() - t0:.1f}s)",
        flush=True,
    )

    admitted_sorted = sorted(admitted_set)
    rejected_sorted = [vi for vi in range(V) if vi not in admitted_set]
    per_view_status = []
    for vi in range(V):
        mv = images.get_meta(vi) if hasattr(images, "get_meta") else images.items[vi]
        if vi in admitted_set:
            per_view_status.append({"view_idx": vi, "name": mv.name, "status": "admitted_ccr", "loss": round(ba_reproj_px, 3), "alpha_cov": 1.0})
        else:
            per_view_status.append({"view_idx": vi, "name": mv.name, "status": "rejected_unaligned", "loss": None, "alpha_cov": 0.0})

    return {
        "poses_w2c": poses_w2c,
        "track_bank": track_bank,
        "admitted_views": admitted_sorted,
        "rejected_views": rejected_sorted,
        "seed_pair": (anchor_v0, scale_ref_v),
        "ext": ext,
        "cal": cal,
        "reserve_events": 0,
        "loop_closures": loop_closures,
        "ba_reproj": ba_reproj,
        "ba_reproj_px": ba_reproj_px,
        "calibrated_focal_px": calibrated_focal,
        "focal_sweep_px": f_sweep_px,
        "calibrated_k1": k1_cal,
        "calibrated_k2": k2_cal,
        "per_view_status": per_view_status,
    }
