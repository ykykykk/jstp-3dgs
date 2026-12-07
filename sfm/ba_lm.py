"""Pure-PyTorch float64 2nd-order Levenberg-Marquardt + exact chunked 3x3 Schur-complement Bundle Adjustment."""
import math

import torch
from torch import Tensor

from ..core.geometry import rodrigues_to_mat, se3_exp, se3_from_rt, se3_log, skew


def lm_compute_analytical_jacobians(
    R_obs: Tensor,
    t_obs: Tensor,
    X_obs: Tensor,
    obs_uv: Tensor,
    f_scale: Tensor,
    k1: Tensor,
    k2: Tensor,
    *,
    optimize_focal: bool = False,
    optimize_distortion: bool = False,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor | None, Tensor]:
    """Compute exact analytical projection residuals and Jacobians in float64.

    Camera perturbation convention (left SE(3) update `T_new = exp(dxi) @ T_old`):
      dxi = [d_omega (3), d_rho (3)], dp = [-skew(p), I_3] @ dxi.
    Projection model:
      a = x/z, b = y/z, r2 = a^2 + b^2, d = 1 + k1*r2 + k2*r2^2
      uv_pred = f_scale * d * [a, b], residual r = uv_pred - obs_uv.
    """
    p_cam = torch.bmm(R_obs, X_obs.unsqueeze(-1)).squeeze(-1) + t_obs  # [M, 3]
    z = p_cam[:, 2]
    z_safe = torch.where(z.abs() < 1e-6, torch.full_like(z, 1e-6), z)
    inv_z = 1.0 / z_safe
    a = p_cam[:, 0] * inv_z
    b = p_cam[:, 1] * inv_z
    r2 = a * a + b * b
    d_rad = 1.0 + k1 * r2 + k2 * (r2 * r2)

    ab = torch.stack((a, b), dim=-1)  # [M, 2]
    uv_pred = f_scale * d_rad.unsqueeze(-1) * ab
    res = uv_pred - obs_uv

    c_r = 2.0 * (k1 + 2.0 * k2 * r2)
    fd = f_scale * d_rad
    fc_ab = f_scale * c_r * a * b
    j_d_row0 = torch.stack((fd + f_scale * c_r * a * a, fc_ab), dim=-1)  # [M, 2]
    j_d_row1 = torch.stack((fc_ab, fd + f_scale * c_r * b * b), dim=-1)  # [M, 2]
    J_d = torch.stack((j_d_row0, j_d_row1), dim=-2)  # [M, 2, 2]

    zero_v = torch.zeros_like(inv_z)
    J_ab = inv_z.view(-1, 1, 1) * torch.stack(
        (
            torch.stack((torch.ones_like(inv_z), zero_v, -a), dim=-1),
            torch.stack((zero_v, torch.ones_like(inv_z), -b), dim=-1),
        ),
        dim=-2,
    )  # [M, 2, 3]
    J_proj = torch.bmm(J_d, J_ab)  # [M, 2, 3]

    # dp / d[omega, rho] = [-skew(p), I_3]
    eye3 = torch.eye(3, device=p_cam.device, dtype=torch.float64).unsqueeze(0).expand(p_cam.size(0), 3, 3)
    G_se3 = torch.cat((-skew(p_cam), eye3), dim=-1)  # [M, 3, 6]
    J_c = torch.bmm(J_proj, G_se3)  # [M, 2, 6]
    J_p = torch.bmm(J_proj, R_obs)  # [M, 2, 3]

    intr_cols: list[Tensor] = []
    if optimize_focal:
        # d(uv_pred)/d(alpha) where f_scale = exp(alpha)
        intr_cols.append(uv_pred)
    if optimize_distortion:
        fab = f_scale * ab
        intr_cols.append(fab * r2.unsqueeze(-1))
        intr_cols.append(fab * (r2 * r2).unsqueeze(-1))
    J_intr = torch.stack(intr_cols, dim=-1) if intr_cols else None  # [M, 2, N_intr]
    return res, J_c, J_p, z, J_intr, uv_pred


def _robust_weights_and_obj(
    res: Tensor, z: Tensor, *, delta: float, loss_type: str
) -> tuple[Tensor, Tensor, Tensor]:
    """Return (IRLS weights [M], scalar total cost, valid_depth_mask [M])."""
    valid = (z > 0.05) & torch.isfinite(res).all(dim=-1)
    r_safe = torch.where(valid.unsqueeze(-1), res, torch.zeros_like(res))
    err2 = (r_safe * r_safe).sum(dim=-1)
    err = torch.sqrt(err2 + 1e-18)
    d = max(1e-7, float(delta))
    d2 = d * d
    if loss_type == "cauchy":
        w = 1.0 / (1.0 + err2 / d2)
        rho = 0.5 * d2 * torch.log1p(err2 / d2)
    else:
        quad = err <= d
        w = torch.where(quad, torch.ones_like(err), d / err.clamp_min(1e-12))
        rho = torch.where(quad, 0.5 * err2, d * (err - 0.5 * d))
    w = torch.where(valid, w, torch.zeros_like(w))
    rho = torch.where(valid, rho, torch.zeros_like(rho))
    return w, rho.sum(), valid


@torch.no_grad()
def lm_refine_pose_single(
    T_init: Tensor,
    pts3d: Tensor,
    pts2d_norm: Tensor,
    weights: Tensor | None = None,
    *,
    huber_delta: float = 0.005,
    max_iters: int = 12,
    k1: float = 0.0,
    k2: float = 0.0,
) -> Tensor:
    """Fast 6x6 float64 Levenberg-Marquardt single-camera pose refinement (< 1 ms)."""
    if pts3d.size(0) < 4:
        return T_init
    dev = pts3d.device
    X = pts3d.to(dev, dtype=torch.float64)
    uv = pts2d_norm.to(dev, dtype=torch.float64)
    prior_w = (
        torch.ones(X.size(0), device=dev, dtype=torch.float64)
        if weights is None
        else weights.to(dev, dtype=torch.float64).clamp_min(1e-4)
    )

    T = T_init.detach().to(dev, dtype=torch.float64)
    one = T.new_ones(())
    k1_t = T.new_full((), float(k1))
    k2_t = T.new_full((), float(k2))

    def _eval(T_cur: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        R = T_cur[:3, :3].unsqueeze(0).expand(X.size(0), 3, 3)
        t = T_cur[:3, 3].unsqueeze(0).expand(X.size(0), 3)
        res, J_c, _, z, _, _ = lm_compute_analytical_jacobians(R, t, X, uv, one, k1_t, k2_t)
        w_rob, _, valid = _robust_weights_and_obj(res, z, delta=huber_delta, loss_type="huber")
        w_eff = torch.where(valid, prior_w * w_rob, torch.zeros_like(w_rob))
        err2 = (res * res).sum(dim=-1)
        err = torch.sqrt(err2 + 1e-18)
        d = max(1e-7, float(huber_delta))
        rho = torch.where(err <= d, 0.5 * err2, d * (err - 0.5 * d))
        rho = torch.where(valid, prior_w * rho, torch.zeros_like(rho))
        return res, J_c, w_eff, rho.sum()

    res, J_c, w_eff, obj_cur = _eval(T)
    if not torch.isfinite(obj_cur):
        return T_init

    lam = 1e-3
    for _ in range(max(1, max_iters)):
        Jw = J_c * w_eff.view(-1, 1, 1)
        H = torch.einsum("mai,maj->ij", Jw, J_c)
        g = -(Jw * res.unsqueeze(-1)).sum(dim=(0, 1))
        diag_h = torch.diagonal(H).clamp_min(1e-6)
        H_d = H + torch.diag(lam * diag_h + 1e-6)
        try:
            dxi = torch.linalg.solve(H_d, g)
        except RuntimeError:
            dxi = torch.linalg.lstsq(H_d, g.unsqueeze(-1)).solution.squeeze(-1)
        if not torch.isfinite(dxi).all() or float(dxi.abs().max().item()) < 1e-7:
            break
        step_clamp = dxi.clamp(-0.5, 0.5)
        T_try = se3_exp(step_clamp) @ T
        res_t, J_t, w_t, obj_try = _eval(T_try)
        if torch.isfinite(obj_try) and obj_try < obj_cur:
            rel_imp = float(((obj_cur - obj_try) / obj_cur.clamp_min(1e-12)).item())
            T = T_try
            res, J_c, w_eff, obj_cur = res_t, J_t, w_t, obj_try
            lam = max(1e-6, lam * 0.3)
            if rel_imp < 1e-6:
                break
        else:
            lam = min(1e6, lam * 5.0)
    return T.float().detach()


@torch.no_grad()
def _solve_schur_spd(
    S: Tensor,
    g_s: Tensor,
    c_free: int,
    dofs6: Tensor | None,
    *,
    pcg_thresh: int = 2400,
    max_pcg_iters: int = 600,
) -> Tensor:
    """Solve reduced SPD camera+intrinsics system S dc = g_s via 6x6 block-Jacobi PCG or Cholesky."""
    k_cam = int(S.size(0))
    if k_cam > pcg_thresh and c_free > 0 and dofs6 is not None:
        dev = S.device
        eye6 = torch.eye(6, device=dev, dtype=torch.float64)
        S_blk = S[dofs6[:, :, None], dofs6[:, None, :]]  # [c_free, 6, 6]
        try:
            M_cam_inv = torch.linalg.inv(S_blk + 1e-10 * eye6.unsqueeze(0))
        except RuntimeError:
            M_cam_inv = None
        if M_cam_inv is not None and bool(torch.isfinite(M_cam_inv).all().item()):
            off_cam = 6 * c_free
            has_intr = k_cam > off_cam
            M_intr_inv = 1.0 / torch.diagonal(S)[off_cam:].clamp_min(1e-8) if has_intr else None

            def _apply_M(v: Tensor) -> Tensor:
                out = torch.empty_like(v)
                out[:off_cam] = torch.bmm(M_cam_inv, v[:off_cam].view(c_free, 6, 1)).reshape(-1)
                if has_intr and M_intr_inv is not None:
                    out[off_cam:] = v[off_cam:] * M_intr_inv
                return out

            g_norm = float(g_s.norm().item())
            if g_norm <= 1e-15:
                return torch.zeros_like(g_s)
            x = torch.zeros_like(g_s)
            r = g_s.clone()
            z = _apply_M(r)
            p = z.clone()
            rz = (r * z).sum()
            tol_r = 1e-6 * g_norm
            for _ in range(max(10, int(max_pcg_iters))):
                Ap = S @ p
                pAp = (p * Ap).sum()
                pAp_v = float(pAp.item())
                if not math.isfinite(pAp_v) or pAp_v <= 1e-18:
                    break
                alpha_cg = rz / pAp
                x = x + alpha_cg * p
                r = r - alpha_cg * Ap
                if float(r.norm().item()) <= tol_r:
                    break
                z = _apply_M(r)
                rz_new = (r * z).sum()
                if abs(float(rz.item())) <= 1e-30:
                    break
                beta = rz_new / rz
                p = z + beta * p
                rz = rz_new

            if bool(torch.isfinite(x).all().item()):
                rel_res = float((S @ x - g_s).norm().item()) / max(1e-15, g_norm)
                if rel_res <= 1e-3:
                    return x

    L, info = torch.linalg.cholesky_ex(S)
    if int(info.item()) == 0:
        return torch.cholesky_solve(g_s.unsqueeze(-1), L).squeeze(-1)
    try:
        return torch.linalg.solve(S, g_s)
    except RuntimeError:
        return torch.linalg.lstsq(S, g_s.unsqueeze(-1)).solution.squeeze(-1)


@torch.no_grad()
def lm_bundle_adjustment(
    poses_w2c: dict[int, Tensor],
    pts3d: Tensor,
    obs_view_ids: list[int],
    obs_pt_idx: Tensor,
    obs_uv_norm: Tensor,
    *,
    anchor_view: int,
    scale_ref_view: int | None = None,
    frozen_views: set[int] | None = None,
    max_iters: int = 20,
    huber_delta: float = 0.005,
    loss_type: str = "huber",
    optimize_focal: bool = False,
    optimize_distortion: bool = False,
    init_k1: float = 0.0,
    init_k2: float = 0.0,
    focal_log_bounds: tuple[float, float] = (-0.65, 0.55),
    focal_scale_out: list[float] | None = None,
    distortion_out: list[float] | None = None,
    chunk_points: int = 1024,
) -> tuple[dict[int, Tensor], Tensor, float]:
    """Pure-PyTorch float64 2nd-order Levenberg-Marquardt + exact chunked 3x3 Schur-complement sparse BA."""
    if len(poses_w2c) < 2 or pts3d.size(0) < 4 or len(obs_view_ids) < 8:
        if focal_scale_out is not None:
            focal_scale_out.clear()
            focal_scale_out.append(1.0)
        if distortion_out is not None:
            distortion_out.clear()
            distortion_out.extend([float(init_k1), float(init_k2)])
        return dict(poses_w2c), pts3d.detach().clone(), 0.0

    dev = pts3d.device
    vids = sorted(poses_w2c.keys())
    vid_to_local = {vid: idx for idx, vid in enumerate(vids)}
    anchor_local = vid_to_local.get(anchor_view, 0)
    frozen_locals = {anchor_local}
    if frozen_views:
        for fv in frozen_views:
            if fv in vid_to_local:
                frozen_locals.add(vid_to_local[fv])

    free_locals = [i for i in range(len(vids)) if i not in frozen_locals]
    c_free = len(free_locals)
    if c_free == 0 and (not optimize_focal) and (not optimize_distortion):
        if focal_scale_out is not None:
            focal_scale_out.clear()
            focal_scale_out.append(1.0)
        if distortion_out is not None:
            distortion_out.clear()
            distortion_out.extend([float(init_k1), float(init_k2)])
        return dict(poses_w2c), pts3d.detach().clone(), 0.0

    local_to_free = [-1] * len(vids)
    for f_slot, v_loc in enumerate(free_locals):
        local_to_free[v_loc] = f_slot

    ref_local = (
        vid_to_local[scale_ref_view]
        if (scale_ref_view is not None and scale_ref_view in vid_to_local and vid_to_local[scale_ref_view] != anchor_local)
        else None
    )
    ref_free_slot = local_to_free[ref_local] if ref_local is not None else -1

    # Reorder 3D points by minimum observing camera index for strong block-sparse chunk locality,
    # then sort all observations by remapped point index ONCE for contiguous Schur slices.
    p_cnt = pts3d.size(0)
    obs_v_local_raw = torch.tensor([vid_to_local[v] for v in obs_view_ids], device=dev, dtype=torch.long)
    obs_p_orig = obs_pt_idx.to(dev, dtype=torch.long)
    pt_min_cam = torch.full((p_cnt,), len(vids), device=dev, dtype=torch.long)
    if hasattr(pt_min_cam, "scatter_reduce_"):
        pt_min_cam.scatter_reduce_(0, obs_p_orig, obs_v_local_raw, reduce="amin", include_self=True)
    else:
        for oi in range(obs_p_orig.numel()):
            pi_o = int(obs_p_orig[oi].item())
            vc_o = int(obs_v_local_raw[oi].item())
            if vc_o < int(pt_min_cam[pi_o].item()):
                pt_min_cam[pi_o] = vc_o
    pt_perm = torch.argsort(pt_min_cam, stable=True)
    pt_inv_perm = torch.empty_like(pt_perm)
    pt_inv_perm[pt_perm] = torch.arange(p_cnt, device=dev, dtype=torch.long)
    obs_p_idx_raw = pt_inv_perm[obs_p_orig]
    obs_uv_raw = obs_uv_norm.to(dev, dtype=torch.float64)

    order = torch.argsort(obs_p_idx_raw)
    obs_v_local = obs_v_local_raw[order]
    obs_p_idx = obs_p_idx_raw[order]
    obs_uv = obs_uv_raw[order]

    m_cnt = obs_p_idx.size(0)
    local_to_free_t = torch.tensor(local_to_free, device=dev, dtype=torch.long)
    obs_c_free = local_to_free_t[obs_v_local]  # [M], -1 if frozen

    n_intr = (1 if optimize_focal else 0) + (2 if optimize_distortion else 0)
    k_cam = 6 * c_free + n_intr
    ar6 = torch.arange(6, device=dev, dtype=torch.long) if c_free > 0 else None
    dofs6 = (
        torch.arange(c_free, device=dev, dtype=torch.long).unsqueeze(1) * 6 + ar6.unsqueeze(0)
        if (c_free > 0 and ar6 is not None)
        else None
    )
    intr_dofs = torch.arange(6 * c_free, k_cam, device=dev, dtype=torch.long) if n_intr > 0 else None
    if c_free > 64:
        eff_chunk_pts = max(256, min(max(chunk_points, 2048), 1_500_000 // max(1, k_cam)))
    else:
        eff_chunk_pts = max(256, min(chunk_points, 262_144 // max(1, k_cam)))
    chunk_meta: list[tuple] = []
    if k_cam > 0:
        pt_edges = list(range(0, p_cnt, eff_chunk_pts))
        if pt_edges[-1] != p_cnt:
            pt_edges.append(p_cnt)
        bounds_t = torch.tensor(pt_edges, device=dev, dtype=torch.long)
        m_splits = torch.searchsorted(obs_p_idx, bounds_t).cpu().tolist()
        has_free_obs = bool((obs_c_free >= 0).any().item()) if c_free > 0 else False
        for idx_c in range(len(pt_edges) - 1):
            p0, p1 = pt_edges[idx_c], pt_edges[idx_c + 1]
            m0, m1 = int(m_splits[idx_c]), int(m_splits[idx_c + 1])
            if m1 <= m0:
                continue
            pb = p1 - p0
            p_loc_m = obs_p_idx[m0:m1] - p0
            c_act = 0
            f_idx_glob: Tensor | None = None
            flat_idx: Tensor | None = None
            cam_dofs: Tensor | None = None
            if has_free_obs and ar6 is not None:
                c_loc_chunk = obs_c_free[m0:m1]
                f_loc = (c_loc_chunk >= 0).nonzero(as_tuple=False).squeeze(-1)
                if f_loc.numel() > 0:
                    uniq_cams, inv_cam = torch.unique(c_loc_chunk.index_select(0, f_loc), sorted=True, return_inverse=True)
                    c_act = int(uniq_cams.numel())
                    f_idx_glob = f_loc + m0
                    flat_idx = inv_cam * pb + p_loc_m.index_select(0, f_loc)
                    cam_dofs = (uniq_cams.unsqueeze(1) * 6 + ar6.unsqueeze(0)).reshape(-1)
            if cam_dofs is not None and intr_dofs is not None:
                act_dofs = torch.cat((cam_dofs, intr_dofs), dim=0)
            elif cam_dofs is not None:
                act_dofs = cam_dofs
            elif intr_dofs is not None:
                act_dofs = intr_dofs
            else:
                continue
            k_act = int(act_dofs.numel())
            is_full = (k_act == k_cam) and (c_free == 0 or c_act == c_free)
            chunk_meta.append((p0, p1, m0, m1, pb, p_loc_m, c_act, f_idx_glob, flat_idx, act_dofs, k_act, is_full))

    T_cur = torch.stack([poses_w2c[vid].detach().to(dev, dtype=torch.float64) for vid in vids], dim=0)
    X_cur = pts3d.detach().to(dev, dtype=torch.float64)[pt_perm].clone()
    alpha = torch.zeros((), device=dev, dtype=torch.float64)
    k1 = torch.tensor(float(init_k1), device=dev, dtype=torch.float64)
    k2 = torch.tensor(float(init_k2), device=dev, dtype=torch.float64)
    f_lo, f_hi = float(focal_log_bounds[0]), float(focal_log_bounds[1])

    c_anc0 = -(T_cur[anchor_local, :3, :3].t() @ T_cur[anchor_local, :3, 3])
    if ref_free_slot >= 0 and ref_local is not None:
        c_ref0 = -(T_cur[ref_local, :3, :3].t() @ T_cur[ref_local, :3, 3])
        d0 = (c_ref0 - c_anc0).norm().clamp_min(1e-4)
        w_scale_g = max(1.0, 2.0 * float(m_cnt) / float(max(1, c_free)))
    else:
        d0 = None
        w_scale_g = 0.0

    def _eval_state(T_s: Tensor, X_s: Tensor, a_s: Tensor, k1_s: Tensor, k2_s: Tensor, *, need_jac: bool):
        f_sc = torch.exp(a_s.clamp(f_lo, f_hi)) if optimize_focal else a_s.new_ones(())
        R_obs = T_s[obs_v_local, :3, :3]
        t_obs = T_s[obs_v_local, :3, 3]
        X_obs = X_s[obs_p_idx]
        if need_jac:
            res, J_c, J_p, z, J_intr, _ = lm_compute_analytical_jacobians(
                R_obs,
                t_obs,
                X_obs,
                obs_uv,
                f_sc,
                k1_s,
                k2_s,
                optimize_focal=optimize_focal,
                optimize_distortion=optimize_distortion,
            )
        else:
            p_cam = torch.bmm(R_obs, X_obs.unsqueeze(-1)).squeeze(-1) + t_obs
            z = p_cam[:, 2]
            z_safe = torch.where(z.abs() < 1e-6, torch.full_like(z, 1e-6), z)
            a = p_cam[:, 0] / z_safe
            b = p_cam[:, 1] / z_safe
            r2 = a * a + b * b
            d_r = 1.0 + k1_s * r2 + k2_s * (r2 * r2)
            uv_p = f_sc * d_r.unsqueeze(-1) * torch.stack((a, b), dim=-1)
            res = uv_p - obs_uv
            J_c = J_p = J_intr = None

        w_m, obj, valid = _robust_weights_and_obj(res, z, delta=huber_delta, loss_type=loss_type)
        if optimize_focal:
            obj = obj + 0.5 * 1e-7 * (a_s * a_s)
        if optimize_distortion:
            obj = obj + 0.5 * 1e-5 * (k1_s * k1_s + k2_s * k2_s)
        if ref_free_slot >= 0 and ref_local is not None and d0 is not None:
            c_ref = -(T_s[ref_local, :3, :3].t() @ T_s[ref_local, :3, 3])
            e_sc = (c_ref - c_anc0).norm() - d0
            obj = obj + 0.5 * w_scale_g * (e_sc * e_sc)
        return obj, res, J_c, J_p, J_intr, w_m, valid

    obj_cur, res, J_c, J_p, J_intr, w_m, _ = _eval_state(T_cur, X_cur, alpha, k1, k2, need_jac=True)
    if not torch.isfinite(obj_cur):
        if focal_scale_out is not None:
            focal_scale_out.clear()
            focal_scale_out.append(1.0)
        if distortion_out is not None:
            distortion_out.clear()
            distortion_out.extend([float(init_k1), float(init_k2)])
        return dict(poses_w2c), pts3d.detach().clone(), 1.0

    lam = 1e-3
    free_mask = obs_c_free >= 0
    free_idx = free_mask.nonzero(as_tuple=False).squeeze(-1)
    c_free_obs = obs_c_free[free_idx]
    free_t_all = torch.tensor(free_locals, device=dev, dtype=torch.long) if c_free > 0 else None
    n_accepted = 0
    rel_stop_tol = 5e-5 if c_free >= 256 else 1e-7
    step_stop_tol = 1e-3 if c_free >= 256 else 1e-4

    for _it in range(max(1, max_iters)):
        Jp_w = J_p * w_m.view(-1, 1, 1)
        H_pp_obs = torch.bmm(Jp_w.transpose(1, 2), J_p)  # [M, 3, 3]
        gp_obs = -(Jp_w * res.unsqueeze(-1)).sum(dim=1)  # [M, 3]

        H_pp = torch.zeros((p_cnt, 3, 3), device=dev, dtype=torch.float64)
        g_p = torch.zeros((p_cnt, 3), device=dev, dtype=torch.float64)
        H_pp.index_add_(0, obs_p_idx, H_pp_obs)
        g_p.index_add_(0, obs_p_idx, gp_obs)
        del Jp_w, H_pp_obs, gp_obs

        pp_diag = torch.diagonal(H_pp, dim1=-2, dim2=-1).clamp_min(1e-6)
        V_damped = H_pp + torch.diag_embed(lam * pp_diag + 1e-6)
        # Exact analytical float64 3x3 cofactor inverse (zero batched cuBLAS LU overhead)
        a00, a01, a02 = V_damped[:, 0, 0], V_damped[:, 0, 1], V_damped[:, 0, 2]
        a10, a11, a12 = V_damped[:, 1, 0], V_damped[:, 1, 1], V_damped[:, 1, 2]
        a20, a21, a22 = V_damped[:, 2, 0], V_damped[:, 2, 1], V_damped[:, 2, 2]
        c00 = a11 * a22 - a12 * a21
        c01 = a02 * a21 - a01 * a22
        c02 = a01 * a12 - a02 * a11
        c10 = a12 * a20 - a10 * a22
        c11 = a00 * a22 - a02 * a20
        c12 = a02 * a10 - a00 * a12
        c20 = a10 * a21 - a11 * a20
        c21 = a01 * a20 - a00 * a21
        c22 = a00 * a11 - a01 * a10
        det_v = a00 * c00 + a01 * c10 + a02 * c20
        good_p = det_v.abs() > 1e-12
        inv_det = torch.where(good_p, 1.0 / torch.where(good_p, det_v, torch.ones_like(det_v)), torch.zeros_like(det_v))
        V_inv = torch.stack(
            (
                torch.stack((c00, c01, c02), dim=-1),
                torch.stack((c10, c11, c12), dim=-1),
                torch.stack((c20, c21, c22), dim=-1),
            ),
            dim=-2,
        ) * inv_det.view(-1, 1, 1)

        if k_cam == 0:
            dp = torch.bmm(V_inv, g_p.unsqueeze(-1)).squeeze(-1)
            if not torch.isfinite(dp).all() or float(dp.abs().max().item()) < 1e-6:
                break
            X_try = X_cur + dp
            obj_try, *_ = _eval_state(T_cur, X_try, alpha, k1, k2, need_jac=False)
            if torch.isfinite(obj_try) and obj_try < obj_cur:
                rel_imp = float(((obj_cur - obj_try) / obj_cur.clamp_min(1e-12)).item())
                X_cur = X_try
                obj_cur = obj_try
                lam = max(1e-6, lam * 0.3)
                if rel_imp < 1e-6:
                    break
                obj_cur, res, J_c, J_p, J_intr, w_m, _ = _eval_state(T_cur, X_cur, alpha, k1, k2, need_jac=True)
            else:
                lam = min(1e8, lam * 5.0)
            continue

        U = torch.zeros((k_cam, k_cam), device=dev, dtype=torch.float64)
        g_c = torch.zeros(k_cam, device=dev, dtype=torch.float64)

        if free_idx.numel() > 0:
            Jc_f = J_c[free_idx]
            w_f = w_m[free_idx]
            res_f = res[free_idx]
            Jcw_f = Jc_f * w_f.view(-1, 1, 1)
            H_cc_obs = torch.bmm(Jcw_f.transpose(1, 2), Jc_f)  # [Mf, 6, 6]
            gc_obs = -(Jcw_f * res_f.unsqueeze(-1)).sum(dim=1)  # [Mf, 6]

            U_cam_diag = torch.zeros((c_free, 6, 6), device=dev, dtype=torch.float64)
            gc_cam = torch.zeros((c_free, 6), device=dev, dtype=torch.float64)
            U_cam_diag.index_add_(0, c_free_obs, H_cc_obs)
            gc_cam.index_add_(0, c_free_obs, gc_obs)

            if dofs6 is not None:
                U[dofs6[:, :, None], dofs6[:, None, :]] = U_cam_diag
            g_c[: 6 * c_free] = gc_cam.reshape(-1)
            del Jc_f, w_f, res_f, H_cc_obs, gc_obs, U_cam_diag, gc_cam

        if n_intr > 0 and J_intr is not None:
            Ji_w = J_intr * w_m.view(-1, 1, 1)
            H_ii = torch.einsum("mai,maj->ij", Ji_w, J_intr)
            g_i = -(Ji_w * res.unsqueeze(-1)).sum(dim=(0, 1))
            off_i = 6 * c_free
            U[off_i:, off_i:] = H_ii
            g_c[off_i:] = g_i
            if free_idx.numel() > 0:
                H_ci_obs = torch.bmm(Jcw_f.transpose(1, 2), J_intr[free_idx])  # [Mf, 6, N_intr]
                H_ci = torch.zeros((c_free, 6, n_intr), device=dev, dtype=torch.float64)
                H_ci.index_add_(0, c_free_obs, H_ci_obs)
                H_ci_mat = H_ci.reshape(6 * c_free, n_intr)
                U[:off_i, off_i:] = H_ci_mat
                U[off_i:, :off_i] = H_ci_mat.t()
                del H_ci_obs, H_ci, H_ci_mat
            del Ji_w, H_ii, g_i

            intr_off = off_i
            if optimize_focal:
                w_reg_f = 1e-7
                U[intr_off, intr_off] += w_reg_f
                g_c[intr_off] -= w_reg_f * alpha
                intr_off += 1
            if optimize_distortion:
                w_reg_d = 1e-5
                U[intr_off, intr_off] += w_reg_d
                g_c[intr_off] -= w_reg_d * k1
                U[intr_off + 1, intr_off + 1] += w_reg_d
                g_c[intr_off + 1] -= w_reg_d * k2

        if free_idx.numel() > 0:
            del Jcw_f

        if ref_free_slot >= 0 and ref_local is not None and d0 is not None:
            R_ref = T_cur[ref_local, :3, :3]
            c_ref = -(R_ref.t() @ T_cur[ref_local, :3, 3])
            diff_c = c_ref - c_anc0
            dist_c = diff_c.norm().clamp_min(1e-8)
            u_dir = diff_c / dist_c
            e_sc = dist_c - d0
            j_rho = -(R_ref @ u_dir)
            tr_start = 6 * ref_free_slot + 3
            U[tr_start : tr_start + 3, tr_start : tr_start + 3] += w_scale_g * torch.outer(j_rho, j_rho)
            g_c[tr_start : tr_start + 3] -= w_scale_g * e_sc * j_rho

        u_diag = torch.diagonal(U).clamp_min(1e-6)
        U.diagonal().add_(lam * u_diag + 1e-6)
        S = U
        del U, u_diag
        g_s = g_c
        del g_c

        if n_intr > 0 and J_intr is not None:
            W_ip_all = torch.bmm(J_intr.transpose(1, 2) * w_m.view(-1, 1, 1), J_p)
        else:
            W_ip_all = None

        for p0, p1, m0, m1, pb, p_loc_m, c_act, f_idx_glob, flat_idx, act_dofs, k_act, is_full in chunk_meta:
            parts_W: list[Tensor] = []

            if c_act > 0 and f_idx_glob is not None and flat_idx is not None:
                W_cam_flat = torch.zeros((c_act * pb, 6, 3), device=dev, dtype=torch.float64)
                Jc_sub = J_c.index_select(0, f_idx_glob)
                Jp_sub = J_p.index_select(0, f_idx_glob)
                wm_sub = w_m.index_select(0, f_idx_glob)
                W_sub = torch.bmm(Jc_sub.transpose(1, 2) * wm_sub.view(-1, 1, 1), Jp_sub)
                W_cam_flat.index_add_(0, flat_idx, W_sub)
                W_cam_mat = (
                    W_cam_flat.view(c_act, pb, 6, 3)
                    .permute(0, 2, 1, 3)
                    .reshape(6 * c_act, 3 * pb)
                )
                parts_W.append(W_cam_mat)

            if n_intr > 0 and W_ip_all is not None:
                W_intr_p = torch.zeros((pb, n_intr, 3), device=dev, dtype=torch.float64)
                W_intr_p.index_add_(0, p_loc_m, W_ip_all[m0:m1])
                W_intr_mat = W_intr_p.permute(1, 0, 2).reshape(n_intr, 3 * pb)
                parts_W.append(W_intr_mat)

            W_mat = parts_W[0] if len(parts_W) == 1 else torch.cat(parts_W, dim=0)
            WV_inv = torch.bmm(W_mat.view(k_act, pb, 3).transpose(0, 1), V_inv[p0:p1])
            WV_inv_flat = WV_inv.transpose(0, 1).reshape(k_act, 3 * pb)
            dS_loc = WV_inv_flat @ W_mat.t()
            dg_loc = WV_inv_flat @ g_p[p0:p1].reshape(3 * pb)
            if is_full:
                S.sub_(dS_loc)
                g_s.sub_(dg_loc)
            else:
                flat_s = (act_dofs.unsqueeze(1) * k_cam + act_dofs.unsqueeze(0)).reshape(-1)
                S.view(-1).index_add_(0, flat_s, (-dS_loc).reshape(-1))
                g_s.index_add_(0, act_dofs, -dg_loc)

        # In-place tiled symmetrization avoids allocating a 2nd O(k_cam^2) float64 copy at 1,600+ views
        if k_cam <= 2400:
            S = 0.5 * (S + S.t())
        else:
            for r0 in range(0, k_cam, 1024):
                r1 = min(k_cam, r0 + 1024)
                for c0 in range(r0, k_cam, 1024):
                    c1 = min(k_cam, c0 + 1024)
                    if r0 == c0:
                        blk = S[r0:r1, c0:c1]
                        S[r0:r1, c0:c1] = 0.5 * (blk + blk.t())
                    else:
                        sym = 0.5 * (S[r0:r1, c0:c1] + S[c0:c1, r0:r1].t())
                        S[r0:r1, c0:c1] = sym
                        S[c0:c1, r0:r1] = sym.t()
        dc = _solve_schur_spd(S, g_s, c_free, dofs6)
        del S, g_s

        if not torch.isfinite(dc).all():
            lam = min(1e8, lam * 5.0)
            continue

        rhs_p = g_p.clone()
        if c_free > 0 and free_idx.numel() > 0:
            W_cp_free = torch.bmm(J_c[free_idx].transpose(1, 2) * w_m[free_idx].view(-1, 1, 1), J_p[free_idx])
            dc_cam = dc[: 6 * c_free].view(c_free, 6)
            dc_obs = dc_cam[c_free_obs]
            wt_dc_cam = torch.bmm(dc_obs.unsqueeze(1), W_cp_free).squeeze(1)
            rhs_p.index_add_(0, obs_p_idx[free_idx], -wt_dc_cam)
            del W_cp_free, dc_obs, wt_dc_cam
        if n_intr > 0 and W_ip_all is not None:
            dc_intr = dc[6 * c_free :]
            wt_dc_intr = torch.einsum("n,mni->mi", dc_intr, W_ip_all)
            rhs_p.index_add_(0, obs_p_idx, -wt_dc_intr)
            del wt_dc_intr

        dp = torch.bmm(V_inv, rhs_p.unsqueeze(-1)).squeeze(-1)
        del V_inv, rhs_p, W_ip_all
        if not torch.isfinite(dp).all():
            lam = min(1e8, lam * 5.0)
            continue

        max_step = max(float(dc.abs().max().item()), float(dp.abs().max().item()))
        if max_step < 1e-7:
            break

        T_try = T_cur.clone()
        if c_free > 0 and free_t_all is not None:
            dc_cam_step = dc[: 6 * c_free].view(c_free, 6).clamp(-0.6, 0.6)
            T_try[free_t_all] = torch.bmm(se3_exp(dc_cam_step), T_cur[free_t_all])

        X_try = X_cur + dp.clamp(-5.0, 5.0)
        a_try, k1_try, k2_try = alpha, k1, k2
        intr_cur = 6 * c_free
        if optimize_focal:
            a_try = (alpha + dc[intr_cur].clamp(-0.25, 0.25)).clamp(f_lo, f_hi)
            intr_cur += 1
        if optimize_distortion:
            k1_try = (k1 + dc[intr_cur].clamp(-0.2, 0.2)).clamp(-0.5, 0.5)
            k2_try = (k2 + dc[intr_cur + 1].clamp(-0.2, 0.2)).clamp(-0.5, 0.5)

        obj_try, *_ = _eval_state(T_try, X_try, a_try, k1_try, k2_try, need_jac=False)
        if torch.isfinite(obj_try) and obj_try < obj_cur:
            rel_imp = float(((obj_cur - obj_try) / obj_cur.clamp_min(1e-12)).item())
            T_cur, X_cur, alpha, k1, k2 = T_try, X_try, a_try, k1_try, k2_try
            lam = max(1e-6, lam * 0.3)
            n_accepted += 1
            if (rel_imp < rel_stop_tol and (c_free < 256 or n_accepted >= 5) and max_step < step_stop_tol):
                obj_cur = obj_try
                break
            obj_cur, res, J_c, J_p, J_intr, w_m, _ = _eval_state(T_cur, X_cur, alpha, k1, k2, need_jac=True)
        else:
            lam = min(1e8, lam * 5.0)
            if lam >= 1e7:
                break

    f_final = torch.exp(alpha.clamp(f_lo, f_hi)) if optimize_focal else alpha.new_ones(())
    R_fin = T_cur[obs_v_local, :3, :3]
    t_fin = T_cur[obs_v_local, :3, 3]
    p_fin = torch.bmm(R_fin, X_cur[obs_p_idx].unsqueeze(-1)).squeeze(-1) + t_fin
    z_ok = p_fin[:, 2] > 0.05
    if z_ok.any():
        a_f = p_fin[z_ok, 0] / p_fin[z_ok, 2]
        b_f = p_fin[z_ok, 1] / p_fin[z_ok, 2]
        r2_f = a_f * a_f + b_f * b_f
        d_f = 1.0 + k1 * r2_f + k2 * (r2_f * r2_f)
        uv_f = f_final * d_f.unsqueeze(-1) * torch.stack((a_f, b_f), dim=-1)
        med_reproj = float((uv_f - obs_uv[z_ok]).norm(dim=-1).median().item())
    else:
        med_reproj = 1.0

    if focal_scale_out is not None:
        focal_scale_out.clear()
        focal_scale_out.append(float(f_final.item()) if optimize_focal else 1.0)
    if distortion_out is not None:
        distortion_out.clear()
        distortion_out.extend([float(k1.item()), float(k2.item())])

    poses_out = dict(poses_w2c)
    for i, vid in enumerate(vids):
        if i in frozen_locals:
            poses_out[vid] = poses_w2c[vid].detach().to(dev, dtype=torch.float32).clone()
        else:
            poses_out[vid] = se3_from_rt(T_cur[i, :3, :3].float(), T_cur[i, :3, 3].float()).detach()
    return poses_out, X_cur[pt_inv_perm].float().detach(), med_reproj
