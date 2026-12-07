"""Pure-PyTorch differentiable SE(3)/SO(3), Brown-Conrady distortion, Essential/PnP RANSAC, Sim(3), and spatial hash."""
from dataclasses import dataclass
import heapq
import math

import torch
from torch import Tensor


def skew(v: Tensor) -> Tensor:
    """Convert [..., 3] vectors into [..., 3, 3] skew-symmetric matrices."""
    x, y, z = v[..., 0], v[..., 1], v[..., 2]
    o = torch.zeros_like(x)
    return torch.stack(
        (
            torch.stack((o, -z, y), dim=-1),
            torch.stack((z, o, -x), dim=-1),
            torch.stack((-y, x, o), dim=-1),
        ),
        dim=-2,
    )


def rodrigues_to_mat(rotvec: Tensor) -> Tensor:
    """Convert axis-angle rotvec [..., 3] to SO(3) rotation matrices [..., 3, 3] (TF32-immune float64)."""
    orig_dtype = rotvec.dtype
    rv = rotvec.double()
    sq = (rv * rv).sum(dim=-1, keepdim=True)
    theta = torch.sqrt(sq + 1e-16)
    small = sq < 1e-4

    a = torch.where(small, 1.0 - sq / 6.0 + (sq * sq) / 120.0, torch.sin(theta) / theta).unsqueeze(-1)
    b = torch.where(
        small, 0.5 - sq / 24.0 + (sq * sq) / 720.0, (1.0 - torch.cos(theta)) / sq.clamp_min(1e-12)
    ).unsqueeze(-1)

    K = skew(rv)
    eye = torch.eye(3, device=rv.device, dtype=torch.float64)
    while eye.ndim < K.ndim:
        eye = eye.unsqueeze(0)
    return (eye + a * K + b * (K @ K)).to(orig_dtype)


def mat_to_rodrigues(R: Tensor) -> Tensor:
    """Convert SO(3) rotation matrices [..., 3, 3] to axis-angle rotvec [..., 3] (singularity-free float64 Shepperd)."""
    orig_dtype = R.dtype
    orig_shape = R.shape[:-2]
    Rf = R.reshape(-1, 3, 3).double()
    m00, m01, m02 = Rf[:, 0, 0], Rf[:, 0, 1], Rf[:, 0, 2]
    m10, m11, m12 = Rf[:, 1, 0], Rf[:, 1, 1], Rf[:, 1, 2]
    m20, m21, m22 = Rf[:, 2, 0], Rf[:, 2, 1], Rf[:, 2, 2]
    # Exact Shepperd quaternion extraction in float64 (machine-precision across [0, pi] with ZERO near-pi corruption!)
    cands = torch.stack(
        (
            torch.stack((1.0 + m00 + m11 + m22, m21 - m12, m02 - m20, m10 - m01), dim=-1),
            torch.stack((m21 - m12, 1.0 + m00 - m11 - m22, m01 + m10, m02 + m20), dim=-1),
            torch.stack((m02 - m20, m01 + m10, 1.0 - m00 + m11 - m22, m12 + m21), dim=-1),
            torch.stack((m10 - m01, m02 + m20, m12 + m21, 1.0 - m00 - m11 + m22), dim=-1),
        ),
        dim=-2,
    )
    best = torch.stack((m00 + m11 + m22, m00, m11, m22), dim=-1).argmax(dim=-1)
    q = cands[torch.arange(Rf.size(0), device=Rf.device), best]
    q = q / torch.sqrt((q * q).sum(dim=-1, keepdim=True).clamp_min(1e-24))
    # Enforce w >= 0 so theta = 2 * atan2(||v||, w) lies cleanly in [0, pi]
    sign = torch.where(q[:, :1] < 0.0, -1.0, 1.0)
    q = q * sign
    qw = q[:, 0]
    qv = q[:, 1:4]
    v_norm = torch.sqrt((qv * qv).sum(dim=-1).clamp_min(0.0))
    theta = 2.0 * torch.atan2(v_norm, qw.clamp_min(0.0))
    scale = torch.where(v_norm < 1e-7, 2.0 / qw.clamp_min(1e-7), theta / v_norm.clamp_min(1e-12))
    rot_out = qv * scale.unsqueeze(-1)
    return rot_out.reshape(*orig_shape, 3).to(orig_dtype)


def se3_exp(xi: Tensor) -> Tensor:
    """Exponential map se(3) -> SE(3): xi=[rotvec(3), rho(3)] -> [..., 4, 4] (TF32-immune float64)."""
    orig_dtype = xi.dtype
    xi64 = xi.double()
    rotvec = xi64[..., :3]
    rho = xi64[..., 3:6]
    R = rodrigues_to_mat(rotvec)
    sq = (rotvec * rotvec).sum(dim=-1, keepdim=True)
    theta = torch.sqrt(sq + 1e-16)
    small = sq < 1e-4

    b = torch.where(
        small, 0.5 - sq / 24.0 + (sq * sq) / 720.0, (1.0 - torch.cos(theta)) / sq.clamp_min(1e-12)
    ).unsqueeze(-1)
    c = torch.where(
        small, (1.0 / 6.0) - sq / 120.0 + (sq * sq) / 5040.0, (theta - torch.sin(theta)) / (theta * sq).clamp_min(1e-12)
    ).unsqueeze(-1)

    K = skew(rotvec)
    eye = torch.eye(3, device=xi64.device, dtype=torch.float64)
    while eye.ndim < K.ndim:
        eye = eye.unsqueeze(0)
    V = eye + b * K + c * (K @ K)
    t = (V @ rho.unsqueeze(-1)).squeeze(-1)

    top = torch.cat((R, t.unsqueeze(-1)), dim=-1)
    bot = torch.zeros_like(top[..., :1, :])
    bot = torch.cat((bot[..., :3], torch.ones_like(bot[..., 3:4])), dim=-1)
    return torch.cat((top, bot), dim=-2).to(orig_dtype)


def se3_log(T: Tensor) -> Tensor:
    """Logarithm map SE(3) -> se(3): [..., 4, 4] -> [..., 6] ([rotvec, rho]) (TF32-immune float64)."""
    orig_dtype = T.dtype
    T64 = T.double()
    R = T64[..., :3, :3]
    t = T64[..., :3, 3]
    rotvec = mat_to_rodrigues(R)
    sq = (rotvec * rotvec).sum(dim=-1, keepdim=True)
    theta = torch.sqrt(sq + 1e-16)
    small = sq < 1e-4

    half_t = 0.5 * theta
    cot_half = torch.cos(half_t) / torch.sin(half_t).clamp_min(1e-8)
    d = torch.where(
        small,
        (1.0 / 12.0) + sq / 720.0 + (sq * sq) / 30240.0,
        (1.0 - half_t * cot_half) / sq.clamp_min(1e-12),
    ).unsqueeze(-1)

    K = skew(rotvec)
    eye = torch.eye(3, device=T64.device, dtype=torch.float64)
    while eye.ndim < K.ndim:
        eye = eye.unsqueeze(0)
    V_inv = eye - 0.5 * K + d * (K @ K)
    rho = (V_inv @ t.unsqueeze(-1)).squeeze(-1)
    return torch.cat((rotvec, rho), dim=-1).to(orig_dtype)


def se3_from_rt(R: Tensor, t: Tensor) -> Tensor:
    """Build [..., 4, 4] SE(3) matrix from rotation R [..., 3, 3] and translation t [..., 3]."""
    top = torch.cat((R, t.unsqueeze(-1)), dim=-1)
    bot = torch.cat(
        (
            torch.zeros((*R.shape[:-2], 1, 3), device=R.device, dtype=R.dtype),
            torch.ones((*R.shape[:-2], 1, 1), device=R.device, dtype=R.dtype),
        ),
        dim=-1,
    )
    return torch.cat((top, bot), dim=-2)


def se3_invert(T: Tensor) -> Tensor:
    """Invert rigid SE(3) matrix [..., 4, 4] cleanly in float64 (TF32-immune)."""
    R = T[..., :3, :3].double()
    t = T[..., :3, 3].double()
    Rt = R.transpose(-1, -2)
    t_inv = -(Rt @ t.unsqueeze(-1)).squeeze(-1)
    return se3_from_rt(Rt, t_inv).to(dtype=T.dtype)


def quat_to_rotmat(q: Tensor) -> Tensor:
    """Convert [w, x, y, z] quaternions [..., 4] to rotation matrices [..., 3, 3]."""
    qn = q / torch.sqrt((q * q).sum(dim=-1, keepdim=True) + 1e-12)
    w, x, y, z = qn[..., 0], qn[..., 1], qn[..., 2], qn[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return torch.stack(
        (
            torch.stack((1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)), dim=-1),
            torch.stack((2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)), dim=-1),
            torch.stack((2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)), dim=-1),
        ),
        dim=-2,
    )


def rotmat_to_quat(R: Tensor) -> Tensor:
    """Convert SO(3) rotation matrices [..., 3, 3] to [w, x, y, z] unit quaternions."""
    orig_shape = R.shape[:-2]
    Rf = R.reshape(-1, 3, 3)
    m00, m01, m02 = Rf[:, 0, 0], Rf[:, 0, 1], Rf[:, 0, 2]
    m10, m11, m12 = Rf[:, 1, 0], Rf[:, 1, 1], Rf[:, 1, 2]
    m20, m21, m22 = Rf[:, 2, 0], Rf[:, 2, 1], Rf[:, 2, 2]
    cands = torch.stack(
        (
            torch.stack((1.0 + m00 + m11 + m22, m21 - m12, m02 - m20, m10 - m01), dim=-1),
            torch.stack((m21 - m12, 1.0 + m00 - m11 - m22, m01 + m10, m02 + m20), dim=-1),
            torch.stack((m02 - m20, m01 + m10, 1.0 - m00 + m11 - m22, m12 + m21), dim=-1),
            torch.stack((m10 - m01, m02 + m20, m12 + m21, 1.0 - m00 - m11 + m22), dim=-1),
        ),
        dim=-2,
    )
    best = torch.stack((m00 + m11 + m22, m00, m11, m22), dim=-1).argmax(dim=-1)
    q = cands[torch.arange(Rf.size(0), device=R.device), best]
    q = q / torch.sqrt((q * q).sum(dim=-1, keepdim=True) + 1e-12)
    q = q * ((q[:, :1] < 0).float() * (-2.0) + 1.0)
    return q.reshape(*orig_shape, 4)


def rotation_angle_deg(R1: Tensor, R2: Tensor) -> float:
    """Geodesic angle in degrees between two 3x3 rotation matrices (TF32-immune float64)."""
    rel = R1.double() @ R2.double().transpose(-1, -2)
    tr = rel[..., 0, 0] + rel[..., 1, 1] + rel[..., 2, 2]
    cos_t = ((tr - 1.0) * 0.5).clamp(-1.0, 1.0)
    return float(torch.acos(cos_t).item() * (180.0 / math.pi))


def apply_radial_distortion(xy_norm: Tensor, k1: float | Tensor = 0.0, k2: float | Tensor = 0.0) -> Tensor:
    """Apply Brown-Conrady radial distortion: xy_d = (1 + k1*r^2 + k2*r^4) * xy_norm."""
    if (isinstance(k1, (int, float)) and abs(k1) < 1e-12) and (isinstance(k2, (int, float)) and abs(k2) < 1e-12):
        return xy_norm
    r2 = (xy_norm * xy_norm).sum(dim=-1, keepdim=True)
    d = 1.0 + k1 * r2 + k2 * (r2 * r2)
    return xy_norm * d


def undistort_norm_points(
    xy_dist: Tensor, k1: float = 0.0, k2: float = 0.0, *, iters: int = 6
) -> Tensor:
    """Invert Brown-Conrady radial distortion on normalized coordinates via fixed-point Newton iteration."""
    if abs(float(k1)) < 1e-10 and abs(float(k2)) < 1e-10:
        return xy_dist
    orig_dtype = xy_dist.dtype
    xd = xy_dist.double()
    xu = xd.clone()
    k1_f, k2_f = float(k1), float(k2)
    for _ in range(max(1, iters)):
        r2 = (xu * xu).sum(dim=-1, keepdim=True)
        d = (1.0 + k1_f * r2 + k2_f * r2 * r2).clamp_min(0.2)
        xu = xd / d
    return xu.to(orig_dtype)


def project_points(
    pts3d: Tensor, T_w2c: Tensor, K: Tensor, *, k1: float = 0.0, k2: float = 0.0
) -> tuple[Tensor, Tensor]:
    """Project [N, 3] world points into pixels [N, 2] and depths [N], with optional radial distortion."""
    pc = pts3d @ T_w2c[:3, :3].t() + T_w2c[:3, 3]
    z = pc[:, 2]
    z_safe = torch.where(z.abs() < 1e-6, torch.full_like(z, 1e-6), z)
    xy_n = apply_radial_distortion(pc[:, :2] / z_safe.unsqueeze(-1), k1=k1, k2=k2)
    u = K[0, 0] * xy_n[:, 0] + K[0, 2]
    v = K[1, 1] * xy_n[:, 1] + K[1, 2]
    return torch.stack((u, v), dim=-1), z


def pixel_to_norm(uv: Tensor, K: Tensor, *, k1: float = 0.0, k2: float = 0.0) -> Tensor:
    """Convert pixel coords [N, 2] to undistorted normalized camera plane [N, 2]."""
    xy_d = torch.stack(((uv[:, 0] - K[0, 2]) / K[0, 0], (uv[:, 1] - K[1, 2]) / K[1, 1]), dim=-1)
    return undistort_norm_points(xy_d, k1=k1, k2=k2)


def sampson_error(pts1_norm: Tensor, pts2_norm: Tensor, E: Tensor) -> Tensor:
    """Squared Sampson epipolar error [N] (or [B, N] if E is [B, 3, 3])."""
    n = pts1_norm.size(0)
    ones = torch.ones((n, 1), device=pts1_norm.device, dtype=pts1_norm.dtype)
    x1 = torch.cat((pts1_norm, ones), dim=-1)
    x2 = torch.cat((pts2_norm, ones), dim=-1)
    if E.ndim == 2:
        Ex1 = x1 @ E.t()
        Etx2 = x2 @ E
        num = (x2 * Ex1).sum(dim=-1)
        denom = Ex1[:, 0].square() + Ex1[:, 1].square() + Etx2[:, 0].square() + Etx2[:, 1].square() + 1e-12
        return num.square() / denom
    Ex1 = torch.einsum("bij,nj->bni", E, x1)
    Etx2 = torch.einsum("bji,nj->bni", E, x2)
    num = (Ex1 * x2.unsqueeze(0)).sum(dim=-1)
    denom = Ex1[..., 0].square() + Ex1[..., 1].square() + Etx2[..., 0].square() + Etx2[..., 1].square() + 1e-12
    return num.square() / denom


def _hartley_normalize(pts: Tensor) -> tuple[Tensor, Tensor]:
    mean = pts.mean(dim=-2, keepdim=True)
    shifted = pts - mean
    rms = torch.sqrt(shifted.square().sum(dim=-1).mean(dim=-1, keepdim=True) + 1e-10)
    s = math.sqrt(2.0) / rms
    normed = shifted * s.unsqueeze(-1)
    if pts.ndim == 2:
        sv = float(s.item())
        mx, my = float(mean[0, 0].item()), float(mean[0, 1].item())
        T = torch.tensor([[sv, 0.0, -sv * mx], [0.0, sv, -sv * my], [0.0, 0.0, 1.0]], device=pts.device, dtype=pts.dtype)
        return normed, T
    T = torch.zeros((pts.size(0), 3, 3), device=pts.device, dtype=pts.dtype)
    sv = s.squeeze(-1)
    T[:, 0, 0] = sv
    T[:, 1, 1] = sv
    T[:, 2, 2] = 1.0
    T[:, 0, 2] = -sv * mean[:, 0, 0]
    T[:, 1, 2] = -sv * mean[:, 0, 1]
    return normed, T


def triangulate_points(
    pts1_norm: Tensor,
    pts2_norm: Tensor,
    T1_w2c: Tensor,
    T2_w2c: Tensor,
    *,
    min_parallax_deg: float = 1.0,
    max_reproj_norm: float = 0.05,
) -> tuple[Tensor, Tensor]:
    """Vectorized DLT triangulation in float64 (TF32-immune) returning (pts3d [N, 3] fp32, valid [N])."""
    n = pts1_norm.size(0)
    if n == 0:
        return torch.zeros((0, 3), device=pts1_norm.device), torch.zeros(0, dtype=torch.bool, device=pts1_norm.device)

    P1 = T1_w2c[:3, :4].double()
    P2 = T2_w2c[:3, :4].double()
    p1_64 = pts1_norm.double()
    p2_64 = pts2_norm.double()
    A = torch.stack(
        (
            p1_64[:, 0:1] * P1[2:3, :] - P1[0:1, :],
            p1_64[:, 1:2] * P1[2:3, :] - P1[1:2, :],
            p2_64[:, 0:1] * P2[2:3, :] - P2[0:1, :],
            p2_64[:, 1:2] * P2[2:3, :] - P2[1:2, :],
        ),
        dim=1,
    )
    if A.is_cuda and n > 512:
        Xh = torch.cat([torch.linalg.svd(A[s0 : s0 + 512])[2][:, -1, :] for s0 in range(0, n, 512)], dim=0)
    else:
        Xh = torch.linalg.svd(A)[2][:, -1, :]
    w = torch.where(Xh[:, 3:4].abs() < 1e-10, torch.full_like(Xh[:, 3:4], 1e-10), Xh[:, 3:4])
    pts3d = Xh[:, :3] / w

    p1c = pts3d @ P1[:3, :3].t() + P1[:3, 3]
    p2c = pts3d @ P2[:3, :3].t() + P2[:3, 3]
    z1, z2 = p1c[:, 2], p2c[:, 2]
    ok_depth = (z1 > 0.05) & (z2 > 0.05) & torch.isfinite(pts3d).all(dim=-1)
    reproj1 = (p1c[:, :2] / z1.clamp_min(1e-8).unsqueeze(-1) - p1_64).norm(dim=-1)
    reproj2 = (p2c[:, :2] / z2.clamp_min(1e-8).unsqueeze(-1) - p2_64).norm(dim=-1)
    ok_reproj = (reproj1 < max_reproj_norm) & (reproj2 < max_reproj_norm)

    c1 = -(P1[:3, :3].t() @ P1[:3, 3])
    c2 = -(P2[:3, :3].t() @ P2[:3, 3])
    v1, v2 = pts3d - c1.unsqueeze(0), pts3d - c2.unsqueeze(0)
    cos_p = ((v1 * v2).sum(dim=-1) / (v1.norm(dim=-1) * v2.norm(dim=-1)).clamp_min(1e-10)).clamp(-1.0, 1.0)
    ok_par = cos_p <= math.cos(math.radians(min_parallax_deg))
    return pts3d.float(), ok_depth & ok_reproj & ok_par


def _decompose_essential_cheirality(E: Tensor, pts1_norm: Tensor, pts2_norm: Tensor) -> tuple[Tensor, Tensor, int]:
    U, _, Vh = torch.linalg.svd(E.float())
    if torch.linalg.det(U) < 0:
        U = torch.cat((U[:, :2], -U[:, 2:3]), dim=1)
    if torch.linalg.det(Vh) < 0:
        Vh = torch.cat((Vh[:2, :], -Vh[2:3, :]), dim=0)
    W = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], device=E.device, dtype=torch.float32)
    R1, R2 = U @ W @ Vh, U @ W.t() @ Vh
    t_u = U[:, 2] / U[:, 2].norm().clamp_min(1e-8)

    T_eye = torch.eye(4, device=E.device, dtype=torch.float32)
    best_cnt, best_R, best_t = -1, R1, t_u
    sub = slice(None, min(96, len(pts1_norm)))
    p1s, p2s = pts1_norm[sub], pts2_norm[sub]
    for R_cand in (R1, R2):
        for t_cand in (t_u, -t_u):
            T2 = se3_from_rt(R_cand, t_cand)
            pts3d, ok = triangulate_points(p1s, p2s, T_eye, T2, min_parallax_deg=0.05, max_reproj_norm=0.25)
            p2c = pts3d @ T2[:3, :3].t() + T2[:3, 3]
            pos = int(((pts3d[:, 2] > 0.02) & (p2c[:, 2] > 0.02)).sum().item()) + int(ok.sum().item())
            if pos > best_cnt:
                best_cnt, best_R, best_t = pos, R_cand, t_cand
    return best_R, best_t, best_cnt


def _refine_essential_pose(
    R_init: Tensor, t_init: Tensor, pts1_in: Tensor, pts2_in: Tensor, weights_in: Tensor, steps: int = 24
) -> tuple[Tensor, Tensor]:
    if len(pts1_in) < 8:
        return R_init, t_init
    rot = mat_to_rodrigues(R_init.detach()).clone().requires_grad_(True)
    t_vec = t_init.detach().clone().requires_grad_(True)
    opt = torch.optim.Adam([rot, t_vec], lr=0.03)
    w = weights_in.detach()
    for _ in range(steps):
        opt.zero_grad()
        R = rodrigues_to_mat(rot)
        tu = t_vec / torch.sqrt((t_vec * t_vec).sum() + 1e-12)
        err = sampson_error(pts1_in, pts2_in, skew(tu) @ R)
        (w * torch.sqrt(err + 1e-8)).mean().backward()
        opt.step()
    with torch.no_grad():
        return rodrigues_to_mat(rot).detach(), (t_vec / torch.sqrt((t_vec * t_vec).sum() + 1e-12)).detach()


@dataclass
class RelativePoseBeam:
    T_21: Tensor
    inlier_mask: Tensor
    inliers: int
    score: float
    parallax_deg: float


def estimate_essential_beams(
    pts1_norm: Tensor,
    pts2_norm: Tensor,
    weights: Tensor | None = None,
    *,
    beam_width: int = 3,
    iters: int = 192,
    thresh: float = 0.015,
    min_inliers: int = 10,
    seed: int = 42,
) -> list[RelativePoseBeam]:
    """Extract up to beam_width distinct relative pose modes via batched 8-pt RANSAC + Sampson refinement."""
    n, dev = pts1_norm.size(0), pts1_norm.device
    if n < max(8, min_inliers):
        return []
    w = torch.ones(n, device=dev, dtype=torch.float32) if weights is None else weights.float().clamp_min(1e-4)
    gen = torch.Generator(device=dev).manual_seed(seed)
    beams: list[RelativePoseBeam] = []
    avail = torch.ones(n, dtype=torch.bool, device=dev)
    thresh_sq = thresh * thresh

    for _ in range(max(1, beam_width)):
        avail_idx = avail.nonzero(as_tuple=False).squeeze(-1)
        if len(avail_idx) < max(8, min_inliers):
            break
        p_sub = w[avail_idx] / w[avail_idx].sum()
        idx = avail_idx[torch.multinomial(p_sub.expand(iters, -1), 8, replacement=False, generator=gen)]
        p1_h, T1_h = _hartley_normalize(pts1_norm[idx])
        p2_h, T2_h = _hartley_normalize(pts2_norm[idx])
        x1, y1, x2, y2 = p1_h[..., 0], p1_h[..., 1], p2_h[..., 0], p2_h[..., 1]
        A64 = torch.stack((x2 * x1, x2 * y1, x2, y2 * x1, y2 * y1, y2, x1, y1, torch.ones_like(x1)), dim=-1).double()
        _, eigvecs = torch.linalg.eigh(A64.transpose(-1, -2) @ A64)
        E_raw = T2_h.transpose(-1, -2) @ eigvecs[:, :, 0].float().reshape(iters, 3, 3) @ T1_h
        U, _, Vh_e = torch.linalg.svd(E_raw)
        E_cands = U @ torch.diag(torch.tensor([1.0, 1.0, 0.0], device=dev)).unsqueeze(0) @ Vh_e

        errs = sampson_error(pts1_norm, pts2_norm, E_cands)
        scores = ((errs < thresh_sq).float() * w.unsqueeze(0)).sum(dim=-1) - 0.01 * errs.clamp(max=thresh_sq).mean(dim=-1)
        E_best = E_cands[int(scores.argmax().item())]
        inl_mask = sampson_error(pts1_norm, pts2_norm, E_best) < thresh_sq
        if int(inl_mask.sum().item()) < min_inliers:
            break

        R_b, t_b, _ = _decompose_essential_cheirality(E_best, pts1_norm[inl_mask], pts2_norm[inl_mask])
        R_ref, t_ref = _refine_essential_pose(R_b, t_b, pts1_norm[inl_mask], pts2_norm[inl_mask], w[inl_mask])
        T_21 = se3_from_rt(R_ref, t_ref)
        inl_ref = sampson_error(pts1_norm, pts2_norm, skew(t_ref) @ R_ref) < thresh_sq
        n_ref = int(inl_ref.sum().item())
        if n_ref < min_inliers:
            avail[inl_mask] = False
            continue

        pts3d, ok_tri = triangulate_points(
            pts1_norm[inl_ref], pts2_norm[inl_ref], torch.eye(4, device=dev), T_21, min_parallax_deg=0.1, max_reproj_norm=0.1
        )
        if int(ok_tri.sum().item()) >= 4:
            pv = pts3d[ok_tri]
            v2 = pv + (R_ref.t() @ t_ref).unsqueeze(0)
            cos_p = ((pv * v2).sum(-1) / (pv.norm(dim=-1) * v2.norm(dim=-1)).clamp_min(1e-8)).clamp(-1.0, 1.0)
            parallax_deg = float(torch.acos(cos_p).median().item() * (180.0 / math.pi))
        else:
            parallax_deg = 0.0

        distinct = all(
            not (
                rotation_angle_deg(R_ref, prev.T_21[:3, :3]) < 12.0
                and math.degrees(math.acos(float((t_ref * prev.T_21[:3, 3]).sum().clamp(-1.0, 1.0).item()))) < 25.0
            )
            for prev in beams
        )
        if distinct:
            beams.append(
                RelativePoseBeam(
                    T_21=T_21,
                    inlier_mask=inl_ref,
                    inliers=n_ref,
                    score=float((inl_ref.float() * w).sum().item()),
                    parallax_deg=parallax_deg,
                )
            )
        avail[inl_ref] = False
    return beams


@dataclass
class PnPPoseBeam:
    T_w2c: Tensor
    inlier_mask: Tensor
    inliers: int
    score: float
    median_reproj: float


def estimate_pnp_beams(
    pts3d: Tensor,
    pts2d_norm: Tensor,
    weights: Tensor | None = None,
    *,
    beam_width: int = 3,
    iters: int = 192,
    thresh: float = 0.025,
    min_inliers: int = 8,
    seed: int = 42,
) -> list[PnPPoseBeam]:
    """Batched 6-pt DLT PnP RANSAC with 2nd-order float64 LM refinement."""
    from ..sfm.ba_lm import lm_refine_pose_single

    n, dev = pts3d.size(0), pts3d.device
    if n < max(6, min_inliers):
        return []
    w = torch.ones(n, device=dev, dtype=torch.float32) if weights is None else weights.float().clamp_min(1e-4)
    gen = torch.Generator(device=dev).manual_seed(seed)

    center = pts3d.mean(dim=0, keepdim=True)
    pts_c = pts3d - center
    scale3d = float(pts_c.norm(dim=-1).mean().clamp_min(1e-3).item())
    pts_n = pts_c / scale3d

    beams: list[PnPPoseBeam] = []
    avail = torch.ones(n, dtype=torch.bool, device=dev)

    for _ in range(max(1, beam_width)):
        avail_idx = avail.nonzero(as_tuple=False).squeeze(-1)
        if len(avail_idx) < max(6, min_inliers):
            break
        p_sub = w[avail_idx] / w[avail_idx].sum()
        idx = avail_idx[torch.multinomial(p_sub.expand(iters, -1), 6, replacement=False, generator=gen)]
        X, uv = pts_n[idx], pts2d_norm[idx]
        x, y, z, u, v = X[..., 0], X[..., 1], X[..., 2], uv[..., 0], uv[..., 1]
        ones, zeros = torch.ones_like(x), torch.zeros_like(x)
        A64 = torch.cat(
            (
                torch.stack((x, y, z, ones, zeros, zeros, zeros, zeros, -u * x, -u * y, -u * z, -u), dim=-1),
                torch.stack((zeros, zeros, zeros, zeros, x, y, z, ones, -v * x, -v * y, -v * z, -v), dim=-1),
            ),
            dim=1,
        ).double()
        _, eigvecs = torch.linalg.eigh(A64.transpose(-1, -2) @ A64)
        P_n = eigvecs[:, :, 0].reshape(iters, 3, 4)
        M, p4 = P_n[:, :3, :3], P_n[:, :3, 3]
        neg = (torch.linalg.det(M) < 0).double().view(-1, 1, 1) * (-2.0) + 1.0
        M, p4 = M * neg, p4 * neg.squeeze(-1)
        U, S, Vh_r = torch.linalg.svd(M)
        R_cand = U @ Vh_r
        det_fix = torch.linalg.det(R_cand) < 0
        if det_fix.any():
            U_fixed = U.clone()
            U_fixed[det_fix, :, 2] *= -1.0
            R_cand = U_fixed @ Vh_r
        t_cand = (p4 / S.mean(dim=-1).clamp_min(1e-8).unsqueeze(-1)) * scale3d - (R_cand @ center.double().squeeze(0))

        pc = torch.einsum("bij,nj->bni", R_cand, pts3d.double()) + t_cand.unsqueeze(1)
        zc = pc[..., 2]
        reproj = (pc[..., :2] / zc.clamp_min(0.05).unsqueeze(-1) - pts2d_norm.double().unsqueeze(0)).norm(dim=-1)
        inl = (zc > 0.05) & (reproj < thresh)
        scores = (inl.float() * w.unsqueeze(0)).sum(dim=-1) - 0.05 * reproj.float().clamp(max=thresh).mean(dim=-1)
        best_b = int(scores.argmax().item())
        inl_mask = inl[best_b]
        if int(inl_mask.sum().item()) < min_inliers:
            break

        T_best = se3_from_rt(R_cand[best_b].float(), t_cand[best_b].float())
        T_ref = lm_refine_pose_single(T_best, pts3d[inl_mask], pts2d_norm[inl_mask], w[inl_mask], huber_delta=0.01, max_iters=12)
        pc_r = pts3d.double() @ T_ref[:3, :3].double().t() + T_ref[:3, 3].double()
        zc_r = pc_r[:, 2]
        reproj_r = (pc_r[:, :2] / zc_r.clamp_min(0.05).unsqueeze(-1) - pts2d_norm.double()).norm(dim=-1)
        inl_r = (zc_r > 0.05) & (reproj_r < thresh)
        n_r = int(inl_r.sum().item())
        if n_r < min_inliers:
            avail[inl_mask] = False
            continue

        c_new = -(T_ref[:3, :3].double().t() @ T_ref[:3, 3].double())
        distinct = all(
            not (
                rotation_angle_deg(T_ref[:3, :3], prev.T_w2c[:3, :3]) < 10.0
                and float((c_new + prev.T_w2c[:3, :3].double().t() @ prev.T_w2c[:3, 3].double()).norm().item()) / max(scale3d, 1e-3) < 0.15
            )
            for prev in beams
        )
        if distinct:
            beams.append(
                PnPPoseBeam(
                    T_w2c=T_ref,
                    inlier_mask=inl_r,
                    inliers=n_r,
                    score=float((inl_r.float() * w).sum().item()),
                    median_reproj=float(reproj_r[inl_r].median().item()),
                )
            )
        avail[inl_r] = False
        if len(beams) == 1 and n_r >= max(48, int(0.60 * n)):
            break
    return beams


@torch.no_grad()
def estimate_sim3_umeyama(src_pts: Tensor, dst_pts: Tensor, *, with_scale: bool = True) -> tuple[float, Tensor, Tensor]:
    """Closed-form Umeyama 7-DoF Sim(3) fitting dst ~= scale * R @ src + t."""
    if src_pts.size(0) < 3 or dst_pts.size(0) != src_pts.size(0):
        raise ValueError(f"Need >=3 matched point pairs for Umeyama Sim(3), got {src_pts.shape} vs {dst_pts.shape}")
    src, dst, dev = src_pts.float(), dst_pts.float(), src_pts.device
    mu_s, mu_d = src.mean(dim=0), dst.mean(dim=0)
    sc, dc = src - mu_s, dst - mu_d
    var_s = float((sc * sc).sum(dim=-1).mean().clamp_min(1e-10).item())
    U, S, Vh = torch.linalg.svd((dc.t() @ sc) / float(src.size(0)))
    det_sign = 1.0 if float(torch.linalg.det(U @ Vh).item()) >= 0.0 else -1.0
    D = torch.diag(torch.tensor([1.0, 1.0, det_sign], device=dev, dtype=torch.float32))
    R = U @ D @ Vh
    scale = max(1e-4, float((D.diagonal() * S).sum().item()) / var_s) if with_scale else 1.0
    t = mu_d - scale * (R @ mu_s)
    return scale, R.detach(), t.detach()


@torch.no_grad()
def apply_sim3_to_points(pts: Tensor, scale: float, R_sim: Tensor, t_sim: Tensor) -> Tensor:
    return float(scale) * (pts.float() @ R_sim.to(device=pts.device, dtype=torch.float32).t()) + t_sim.to(device=pts.device, dtype=torch.float32)


@torch.no_grad()
def apply_sim3_to_pose_w2c(T_w2c: Tensor, scale: float, R_sim: Tensor, t_sim: Tensor) -> Tensor:
    dev = T_w2c.device
    R_dst = T_w2c[:3, :3].float() @ R_sim.to(device=dev, dtype=torch.float32).t()
    t_dst = float(scale) * T_w2c[:3, 3].float() - (R_dst @ t_sim.to(device=dev, dtype=torch.float32))
    return se3_from_rt(R_dst, t_dst)


@torch.no_grad()
def _two_cam_sim3(common: list[int], poses_src: dict[int, Tensor], poses_dst: dict[int, Tensor], dev: torch.device) -> tuple[float, Tensor, Tensor]:
    ps = torch.stack([-(poses_src[v][:3, :3].t() @ poses_src[v][:3, 3]).to(dev, dtype=torch.float32) for v in common], dim=0)
    pd = torch.stack([-(poses_dst[v][:3, :3].t() @ poses_dst[v][:3, 3]).to(dev, dtype=torch.float32) for v in common], dim=0)
    scale = max(1e-4, float((pd[1] - pd[0]).norm().clamp_min(1e-5).item()) / float((ps[1] - ps[0]).norm().clamp_min(1e-5).item()))
    R_sum = sum((poses_dst[v][:3, :3].to(dev, dtype=torch.float32).t() @ poses_src[v][:3, :3].to(dev, dtype=torch.float32)) for v in common)
    U, _, Vh = torch.linalg.svd(R_sum)
    det_sign = 1.0 if float(torch.linalg.det(U @ Vh).item()) >= 0.0 else -1.0
    R_sim = U @ torch.diag(torch.tensor([1.0, 1.0, det_sign], device=dev)) @ Vh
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
            s, R, t = _two_cam_sim3(common, poses_src, poses_dst, dev)
            return s, R, t, 2
        if n_cam < 2:
            raise ValueError("Need at least 2 shared views to estimate Sim(3) bridge")
        pts_s, pts_d = torch.stack(c_src_list, dim=0), torch.stack(c_dst_list, dim=0)
    else:
        pts_s = torch.cat(([torch.stack(c_src_list, dim=0)] if c_src_list else []) + [shared_tracks_src.to(dev, dtype=torch.float32)], dim=0)
        pts_d = torch.cat(([torch.stack(c_dst_list, dim=0)] if c_dst_list else []) + [shared_tracks_dst.to(dev, dtype=torch.float32)], dim=0)

    s_cam_ref: float | None = None
    seed_sim3: tuple[float, Tensor, Tensor] | None = None
    if n_cam >= 2:
        c_s_t, c_d_t = torch.stack(c_src_list, dim=0), torch.stack(c_dst_list, dim=0)
        ratios = [
            float((c_d_t[j] - c_d_t[i]).norm().item()) / float((c_s_t[j] - c_s_t[i]).norm().item())
            for i in range(n_cam)
            for j in range(i + 1, n_cam)
            if float((c_s_t[j] - c_s_t[i]).norm().item()) > 1e-4 and float((c_d_t[j] - c_d_t[i]).norm().item()) > 1e-4
        ]
        if ratios:
            s_cam_ref = float(torch.tensor(ratios, dtype=torch.float32).median().item())
        seed_sim3 = _two_cam_sim3(common, poses_src, poses_dst, dev) if n_cam == 2 else estimate_sim3_umeyama(c_s_t, c_d_t)

    def _scale_ok(sc: float) -> bool:
        return True if s_cam_ref is None else (0.4 * s_cam_ref <= sc <= 2.5 * s_cam_ref)

    m = pts_s.size(0)
    if m == 3:
        s, R, t = estimate_sim3_umeyama(pts_s, pts_d)
        if seed_sim3 is not None and not _scale_ok(s):
            return seed_sim3[0], seed_sim3[1], seed_sim3[2], n_cam
        return s, R, t, 3

    thresh = max(1e-2, 0.08 * float((pts_d - pts_d.mean(dim=0)).norm(dim=-1).median().clamp_min(1e-2).item()))
    gen = torch.Generator(device="cpu").manual_seed(seed)

    def _eval(s_c: float, R_c: Tensor, t_c: Tensor) -> tuple[float, Tensor] | None:
        err = (apply_sim3_to_points(pts_s, s_c, R_c, t_c) - pts_d).norm(dim=-1)
        inl = err < thresh
        cam_inl = int(inl[:n_cam].sum().item()) if n_cam > 0 else 0
        if (n_cam >= 2 and cam_inl < min(2, n_cam)) or int(inl.sum().item()) < 3:
            return None
        score = float(inl.sum().item()) + 4.0 * float(cam_inl) - 0.05 * float(err.clamp(max=thresh).mean().item()) / max(thresh, 1e-4)
        return score, inl

    best_inl = torch.zeros(m, dtype=torch.bool, device=dev)
    best_score = seed_score = -1e18
    if seed_sim3 is not None:
        ev = _eval(*seed_sim3)
        if ev is not None:
            seed_score, best_inl = ev
            best_score = seed_score

    beat_seed = seed_sim3 is None
    for _ in range(max(1, ransac_iters)):
        idx = torch.randperm(m, generator=gen)[:3].to(dev)
        sc_c, R_c, t_c = estimate_sim3_umeyama(pts_s[idx], pts_d[idx])
        if not _scale_ok(sc_c):
            continue
        ev = _eval(sc_c, R_c, t_c)
        if ev is not None and ev[0] > best_score:
            best_score, best_inl = ev
            if seed_sim3 is None or best_score > seed_score:
                beat_seed = True

    if seed_sim3 is not None and not beat_seed:
        return seed_sim3[0], seed_sim3[1], seed_sim3[2], max(n_cam, int(best_inl.sum().item()))
    if int(best_inl.sum().item()) >= 3:
        s, R, t = estimate_sim3_umeyama(pts_s[best_inl], pts_d[best_inl])
        n_inl = int(best_inl.sum().item())
    else:
        s, R, t = estimate_sim3_umeyama(pts_s, pts_d)
        n_inl = m
    if seed_sim3 is not None and not _scale_ok(s):
        return seed_sim3[0], seed_sim3[1], seed_sim3[2], max(n_cam, int(best_inl.sum().item()))
    return s, R, t, n_inl


def optimize_sim3_pose_graph(
    num_worlds: int,
    edges: list[tuple[int, int, float, Tensor, Tensor, float]],
    *,
    anchor_world: int = 0,
    steps: int = 80,
    lr: float = 0.03,
) -> list[tuple[float, Tensor, Tensor]]:
    """Global 7-DoF Sim(3) pose-graph loop closure across overlapping local worlds."""
    dev = edges[0][3].device if edges else torch.device("cpu")
    eye3, zero3 = torch.eye(3, device=dev), torch.zeros(3, device=dev)
    if num_worlds <= 1 or not edges:
        return [(1.0, eye3.clone(), zero3.clone()) for _ in range(num_worlds)]

    adj: dict[int, list[tuple[int, float, Tensor, Tensor, float]]] = {w: [] for w in range(num_worlds)}
    for a, b, s_ab, R_ab, t_ab, weight in edges:
        Ra, ta, sa = R_ab.detach().to(dev, dtype=torch.float32), t_ab.detach().to(dev, dtype=torch.float32), max(1e-4, float(s_ab))
        adj[a].append((b, sa, Ra, ta, float(weight)))
        s_inv, R_inv = 1.0 / sa, Ra.t()
        adj[b].append((a, s_inv, R_inv, -s_inv * (R_inv @ ta), float(weight)))
    for w in adj:
        adj[w].sort(key=lambda item: item[4], reverse=True)

    init_T: dict[int, tuple[float, Tensor, Tensor]] = {anchor_world: (1.0, eye3.clone(), zero3.clone())}
    pq: list[tuple[float, int, int, int, float, Tensor, Tensor]] = []
    seq = 0
    for nbr, s_cn, R_cn, t_cn, w_cn in adj[anchor_world]:
        seq += 1
        heapq.heappush(pq, (-w_cn, seq, anchor_world, nbr, s_cn, R_cn, t_cn))
    while pq:
        _, _, cur, nbr, s_cn, R_cn, t_cn = heapq.heappop(pq)
        if nbr in init_T:
            continue
        s_c, R_c, t_c = init_T[cur]
        init_T[nbr] = (max(1e-4, s_c * s_cn), R_c @ R_cn, s_c * (R_c @ t_cn) + t_c)
        for nxt, s_nx, R_nx, t_nx, w_nx in adj[nbr]:
            if nxt not in init_T:
                seq += 1
                heapq.heappush(pq, (-w_nx, seq, nbr, nxt, s_nx, R_nx, t_nx))
    for w in range(num_worlds):
        init_T.setdefault(w, (1.0, eye3.clone(), zero3.clone()))
    if len(edges) <= num_worlds - 1 and num_worlds == 2:
        return [init_T[w] for w in range(num_worlds)]

    ls_p = torch.tensor([math.log(max(1e-4, init_T[w][0])) for w in range(num_worlds)], device=dev).requires_grad_(True)
    rot_p = mat_to_rodrigues(torch.stack([init_T[w][1] for w in range(num_worlds)], dim=0)).detach().requires_grad_(True)
    t_p = torch.stack([init_T[w][2] for w in range(num_worlds)], dim=0).detach().requires_grad_(True)
    anc_mask = torch.zeros(num_worlds, device=dev, dtype=torch.bool)
    anc_mask[anchor_world] = True
    z_s, z_3 = torch.zeros_like(ls_p), torch.zeros_like(rot_p)

    e_a = torch.tensor([a for a, *_ in edges], device=dev, dtype=torch.long)
    e_b = torch.tensor([b for _, b, *_ in edges], device=dev, dtype=torch.long)
    e_l = torch.tensor([math.log(max(1e-4, float(s))) for _, _, s, _, _, _ in edges], device=dev)
    e_R = torch.stack([R.detach().to(dev, dtype=torch.float32) for _, _, _, R, _, _ in edges], dim=0)
    e_t = torch.stack([t.detach().to(dev, dtype=torch.float32) for _, _, _, _, t, _ in edges], dim=0)
    e_w = torch.tensor([max(0.1, float(wt)) for *_, wt in edges], device=dev)
    e_ts = e_t.norm(dim=-1).clamp_min(1.0).unsqueeze(-1)

    opt = torch.optim.Adam([ls_p, rot_p, t_p], lr=lr)
    n_st = max(1, int(steps))
    for st in range(n_st):
        if n_st >= 20:
            cos_f = 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * float(st) / float(n_st - 1)))
            opt.param_groups[0]["lr"] = float(lr) * cos_f
        opt.zero_grad(set_to_none=True)
        ls_e = torch.where(anc_mask, z_s, ls_p)
        R_all = rodrigues_to_mat(torch.where(anc_mask.unsqueeze(-1), z_3, rot_p))
        t_e = torch.where(anc_mask.unsqueeze(-1), z_3, t_p)
        Ra_t = R_all[e_a].transpose(-1, -2)
        err_r = (torch.bmm(Ra_t, R_all[e_b]) - e_R).square().sum(dim=(-2, -1))
        err_s = (ls_e[e_b] - ls_e[e_a] - e_l).square()
        sa = torch.exp(ls_e[e_a].clamp(-6.0, 6.0)).unsqueeze(-1)
        t_pred = torch.bmm(Ra_t, (t_e[e_b] - t_e[e_a]).unsqueeze(-1)).squeeze(-1) / sa
        err_t = ((t_pred - e_t) / e_ts).square().sum(dim=-1)
        (e_w * (0.05 * torch.log1p((err_r + err_s + err_t) / 0.05))).mean().backward()
        torch.nn.utils.clip_grad_norm_([ls_p, rot_p, t_p], 2.0)
        opt.step()

    with torch.no_grad():
        scales = torch.exp(torch.where(anc_mask, z_s, ls_p).clamp(-6.0, 6.0)).cpu().tolist()
        R_fin = rodrigues_to_mat(torch.where(anc_mask.unsqueeze(-1), z_3, rot_p)).detach()
        t_fin = torch.where(anc_mask.unsqueeze(-1), z_3, t_p).detach()
        return [
            (1.0, eye3.clone(), zero3.clone()) if w == anchor_world else (float(scales[w]), R_fin[w].clone(), t_fin[w].clone())
            for w in range(num_worlds)
        ]


def _linear_voxel_key(pts: Tensor, p_min: Tensor, span: float, grid_res: int) -> Tensor:
    h = max(span / float(max(2, grid_res)), 1e-6)
    coords = torch.floor((pts - p_min.unsqueeze(0)) / h).to(torch.int64).clamp(0, grid_res + 1)
    stride = int(grid_res) + 4
    return coords[:, 0] + coords[:, 1] * stride + coords[:, 2] * (stride * stride)


@torch.no_grad()
def estimate_scales_spatial_hash(pts: Tensor, extent: float, *, k: int = 3) -> Tensor:
    """Estimate O(N log N) isotropic initial log-scales [N, 3] using robust quantile-bounded shifted grids."""
    n, dev = pts.size(0), pts.device
    ext = max(float(extent), 1e-3)
    if n == 0:
        return torch.zeros((0, 3), device=dev, dtype=torch.float32)
    if n < 4:
        return torch.full((n, 3), math.log(max(0.03 * ext, 1e-3)), device=dev, dtype=torch.float32)
    pts_f = pts.float()
    k_eff = min(k, n - 1)
    if n <= 1024:
        nn_d = (torch.cdist(pts_f, pts_f) + torch.eye(n, device=dev) * 1e6).topk(k_eff, dim=-1, largest=False).values.mean(dim=-1)
    else:
        pts_sub = pts_f[:: max(1, n // 65_536)][:65_536] if n > 65_536 else pts_f
        p_lo = torch.quantile(pts_sub, 0.01, dim=0)
        span_xyz = (torch.quantile(pts_sub, 0.99, dim=0) - p_lo).clamp_min(1e-3)
        res_f = int(max(16, min(192, round((float(n) ** (1.0 / 3.0)) * 1.35))))
        best_k_d = torch.full((n, k_eff), 1e9, device=dev, dtype=torch.float32)
        offs = torch.tensor([o for o in range(-8, 9) if o != 0], device=dev, dtype=torch.long)
        for grid_res, shift in ((res_f, 0.0), (res_f, 0.5), (max(8, res_f // 2), 0.25)):
            cell_xyz = (span_xyz / float(max(2, grid_res))).unsqueeze(0)
            coords = torch.floor((pts_f - p_lo.unsqueeze(0)) / cell_xyz + shift).to(torch.int64).clamp(0, grid_res + 1)
            st = int(grid_res) + 4
            key = coords[:, 0] + coords[:, 1] * st + coords[:, 2] * (st * st)
            order = torch.argsort(key)
            pts_s = pts_f[order]
            cur_k_s = torch.empty((n, k_eff), device=dev, dtype=torch.float32)
            for s0 in range(0, n, 65536):
                s1 = min(n, s0 + 65536)
                nbr = torch.arange(s0, s1, device=dev, dtype=torch.long).unsqueeze(1) + offs.unsqueeze(0)
                invalid = (nbr < 0) | (nbr >= n)
                d_w = (pts_s[s0:s1].unsqueeze(1) - pts_s[nbr.clamp(0, n - 1)]).norm(dim=-1)
                cur_k_s[s0:s1] = d_w.masked_fill(invalid | (d_w <= 1e-9), 1e9).topk(k_eff, dim=-1, largest=False).values
            cur_orig = torch.empty_like(cur_k_s)
            cur_orig[order] = cur_k_s
            best_k_d = torch.cat((best_k_d, cur_orig), dim=-1).topk(k_eff, dim=-1, largest=False).values
        n_samp = min(128, n)
        samp = pts_f[:: max(1, n // n_samp)][:n_samp]
        for s0 in range(0, n, 32768):
            s1 = min(n, s0 + 32768)
            d_fb = torch.cdist(pts_f[s0:s1], samp)
            d_fb = d_fb.masked_fill(d_fb <= 1e-9, 1e9)
            k_fb = d_fb.topk(min(k_eff, samp.size(0)), dim=-1, largest=False).values
            best_k_d[s0:s1] = torch.cat((best_k_d[s0:s1], k_fb), dim=-1).topk(k_eff, dim=-1, largest=False).values
        nn_d = best_k_d.clamp(max=1e4).mean(dim=-1)
    mult = 0.65 if n < 512 else 0.50
    hi_mult = 0.20 if n < 512 else 0.10
    s = (mult * nn_d).clamp(0.002 * ext, hi_mult * ext)
    return torch.log(s).unsqueeze(-1).expand(-1, 3).contiguous()


@torch.no_grad()
def assign_neighbor_indices_hash(query_pts: Tensor, ref_pts: Tensor) -> Tensor:
    """Find O((N_q + N_r) log N_r) nearest neighbor index in ref_pts for every point in query_pts."""
    n_q, n_r, dev = query_pts.size(0), ref_pts.size(0), query_pts.device
    if n_q == 0 or n_r == 0:
        return torch.zeros(n_q, device=dev, dtype=torch.long)
    q_f, r_f = query_pts.float(), ref_pts.float()
    if n_q * n_r <= 4_000_000:
        return torch.cdist(q_f, r_f).argmin(dim=-1)

    r_samp = r_f[:: max(1, n_r // 65_536)][:65_536] if n_r > 65_536 else r_f
    r_lo = torch.quantile(r_samp, 0.01, dim=0)
    span_xyz = (torch.quantile(r_samp, 0.99, dim=0) - r_lo).clamp_min(1e-3)
    res_f = int(max(16, min(192, round((float(n_r) ** (1.0 / 3.0)) * 1.35))))

    def _skey(pts: Tensor, res: int, shift: float) -> Tensor:
        coords = torch.floor((pts - r_lo.unsqueeze(0)) / (span_xyz / float(max(2, res))).unsqueeze(0) + shift).to(torch.int64).clamp(0, res + 1)
        st = int(res) + 4
        return coords[:, 0] + coords[:, 1] * st + coords[:, 2] * (st * st)

    best_idx = torch.zeros(n_q, device=dev, dtype=torch.long)
    best_d2 = torch.full((n_q,), float("inf"), device=dev, dtype=torch.float32)
    offs = torch.arange(-6, 18, device=dev, dtype=torch.long)
    for res, shift in ((res_f, 0.0), (res_f, 0.5), (max(8, res_f // 2), 0.25)):
        k_r = _skey(r_f, res, shift)
        order_r = torch.argsort(k_r)
        pos = torch.searchsorted(k_r[order_r], _skey(q_f, res, shift))
        for s0 in range(0, n_q, 65536):
            s1 = min(n_q, s0 + 65536)
            cand_r = order_r[(pos[s0:s1].unsqueeze(1) + offs.unsqueeze(0)).clamp(0, n_r - 1)]
            d2 = (q_f[s0:s1].unsqueeze(1) - r_f[cand_r]).square().sum(dim=-1)
            loc_d2, loc_a = d2.min(dim=-1)
            imp = loc_d2 < best_d2[s0:s1]
            best_d2[s0:s1] = torch.where(imp, loc_d2, best_d2[s0:s1])
            best_idx[s0:s1] = torch.where(imp, cand_r.gather(1, loc_a.unsqueeze(1)).squeeze(1), best_idx[s0:s1])

    fb_ids = torch.arange(0, n_r, max(1, n_r // 512), device=dev, dtype=torch.long)[:512]
    r_fb = r_f[fb_ids]
    for s0 in range(0, n_q, 8192):
        s1 = min(n_q, s0 + 8192)
        d2 = (q_f[s0:s1].unsqueeze(1) - r_fb.unsqueeze(0)).square().sum(dim=-1)
        loc_d2, loc_a = d2.min(dim=-1)
        imp = loc_d2 < best_d2[s0:s1]
        best_d2[s0:s1] = torch.where(imp, loc_d2, best_d2[s0:s1])
        best_idx[s0:s1] = torch.where(imp, fb_ids[loc_a], best_idx[s0:s1])
    return best_idx


@dataclass
class SpatialBlock:
    block_id: int
    interior_min: Tensor
    interior_max: Tensor
    halo_min: Tensor
    halo_max: Tensor
    view_ids: list[int]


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
        inf_min, inf_max = torch.full((3,), -1e9), torch.full((3,), 1e9)
        return [SpatialBlock(0, inf_min, inf_max, inf_min, inf_max, all_vids)]

    pts = pts3d.detach().cpu().float()
    pts_q = pts[:: max(1, pts.size(0) // 65_536)][:65_536] if pts.size(0) > 65_536 else pts
    q_low_glob = torch.quantile(pts_q, 0.02, dim=0)
    q_high_glob = torch.quantile(pts_q, 0.98, dim=0)
    scene_rad = float((q_high_glob - q_low_glob).clamp_min(0.25).norm().item())
    leaves: list[tuple[list[float], list[float], list[float], list[float], Tensor]] = []

    def _choose_cut(col: Tensor, frac: float, lo_b: float, hi_b: float) -> float | None:
        n_c = int(col.numel())
        if n_c < 2:
            return None
        c_min, c_max = float(col.min().item()), float(col.max().item())
        if (c_max - c_min) <= 1e-6:
            return None
        for cand in (float(torch.quantile(col, frac).item()), float(col.mean().item()), 0.5 * (c_min + c_max)):
            if (lo_b + 1e-6) < cand < (hi_b - 1e-6) and 0 < int((col < cand).sum().item()) < n_c:
                return cand
        above = col[col > (c_min + 1e-7)]
        if above.numel() > 0:
            cand = 0.5 * (c_min + float(above.min().item()))
            if (lo_b + 1e-6) < cand < (hi_b - 1e-6) and 0 < int((col < cand).sum().item()) < n_c:
                return cand
        return None

    def _split(k: int, p_node: Tensor, imin: list[float], imax: list[float], hmin: list[float], hmax: list[float], ax_sp: list[int]) -> None:
        if k <= 1:
            leaves.append((imin, imax, hmin, hmax, p_node))
            return
        k_l = k // 2
        frac = float(k_l) / float(k)
        if p_node.size(0) >= 4:
            q05, q95 = torch.quantile(p_node, 0.05, dim=0), torch.quantile(p_node, 0.95, dim=0)
            spans = (q95 - q05).clamp_min(0.0).tolist()
        elif p_node.size(0) >= 2:
            q05, q95 = p_node.min(dim=0).values, p_node.max(dim=0).values
            spans = (q95 - q05).clamp_min(0.0).tolist()
        else:
            q05, q95 = q_low_glob, q_high_glob
            spans = [max(0.0, (float(q_high_glob[a]) if imax[a] > 1e8 else imax[a]) - (float(q_low_glob[a]) if imin[a] < -1e8 else imin[a])) for a in range(3)]

        chosen_ax, chosen_cut = None, None
        for ax in sorted(range(3), key=lambda a: float(spans[a]) / (1.0 + 0.5 * float(ax_sp[a])), reverse=True):
            cut = _choose_cut(p_node[:, ax], frac, imin[ax], imax[ax])
            if cut is not None:
                chosen_ax, chosen_cut = ax, cut
                break
        if chosen_ax is None or chosen_cut is None:
            best_sp = -1.0
            for ax in range(3):
                lo_f = float(q_low_glob[ax]) if imin[ax] < -1e8 else imin[ax]
                hi_f = float(q_high_glob[ax]) if imax[ax] > 1e8 else imax[ax]
                if (hi_f - lo_f) > 2e-5 and (hi_f - lo_f) / (1.0 + 0.5 * ax_sp[ax]) > best_sp:
                    best_sp = (hi_f - lo_f) / (1.0 + 0.5 * ax_sp[ax])
                    chosen_ax, chosen_cut = ax, 0.5 * (lo_f + hi_f)
            if chosen_ax is None or chosen_cut is None:
                chosen_ax = 0
                chosen_cut = 0.5 * ((-1.0 if imin[0] < -1e8 else imin[0]) + (1.0 if imax[0] > 1e8 else imax[0]))

        ref_lo = float(q05[chosen_ax]) if imin[chosen_ax] < -1e8 else imin[chosen_ax]
        ref_hi = float(q95[chosen_ax]) if imax[chosen_ax] > 1e8 else imax[chosen_ax]
        pad = float(halo_ratio) * min(max(0.05, chosen_cut - ref_lo), max(0.05, ref_hi - chosen_cut))

        imin_l, imax_l, hmin_l, hmax_l = list(imin), list(imax), list(hmin), list(hmax)
        imax_l[chosen_ax], hmax_l[chosen_ax] = chosen_cut, min(hmax[chosen_ax], chosen_cut + pad)
        imin_r, imax_r, hmin_r, hmax_r = list(imin), list(imax), list(hmin), list(hmax)
        imin_r[chosen_ax], hmin_r[chosen_ax] = chosen_cut, max(hmin[chosen_ax], chosen_cut - pad)

        m_l = p_node[:, chosen_ax] < chosen_cut if p_node.numel() > 0 else torch.zeros(0, dtype=torch.bool)
        sp_next = list(ax_sp)
        sp_next[chosen_ax] += 1
        _split(k_l, p_node[m_l], imin_l, imax_l, hmin_l, hmax_l, sp_next)
        _split(k - k_l, p_node[~m_l], imin_r, imax_r, hmin_r, hmax_r, sp_next)

    _split(int(num_blocks), pts_q, [-1e9] * 3, [1e9] * 3, [-1e9] * 3, [1e9] * 3, [0, 0, 0])

    R_all = torch.stack([poses_w2c[v][:3, :3].detach().cpu().float() for v in all_vids], dim=0) if all_vids else torch.zeros((0, 3, 3))
    t_all = torch.stack([poses_w2c[v][:3, 3].detach().cpu().float() for v in all_vids], dim=0) if all_vids else torch.zeros((0, 3))
    cam_centers = -torch.einsum("vij,vi->vj", R_all, t_all) if all_vids else torch.zeros((0, 3))
    cam_fwds = R_all[:, 2, :] if all_vids else torch.zeros((0, 3))
    use_frustum = (K is not None) and (image_size is not None) and bool(all_vids)
    if use_frustum and K is not None and image_size is not None:
        Kc = K.detach().cpu().float()
        fx, fy, cx, cy = float(Kc[0, 0]), float(Kc[1, 1]), float(Kc[0, 2]), float(Kc[1, 2])
        img_w, img_h = float(image_size[0]), float(image_size[1])
    else:
        fx = fy = cx = cy = img_w = img_h = 0.0

    blocks: list[SpatialBlock] = []
    for bid, (imin_l, imax_l, hmin_l, hmax_l, pts_leaf) in enumerate(leaves):
        int_min, int_max = torch.tensor(imin_l, dtype=torch.float32), torch.tensor(imax_l, dtype=torch.float32)
        hal_min, hal_max = torch.tensor(hmin_l, dtype=torch.float32), torch.tensor(hmax_l, dtype=torch.float32)
        ref_min = torch.where(hal_min < -1e8, q_low_glob, hal_min)
        ref_max = torch.where(hal_max > 1e8, q_high_glob, hal_max)
        if not all_vids:
            assigned: list[int] = []
        else:
            clamped = torch.max(torch.min(cam_centers, ref_max.unsqueeze(0)), ref_min.unsqueeze(0))
            dist_box = (cam_centers - clamped).norm(dim=-1)
            k_min = min(len(all_vids), max(1, min_views_per_block))
            if use_frustum:
                probe = pts_leaf if pts_leaf.size(0) > 0 else pts_q[((pts_q >= hal_min.view(1, 3)) & (pts_q <= hal_max.view(1, 3))).all(dim=-1)]
                if probe.size(0) > 2048:
                    probe = probe[:: max(1, probe.size(0) // 2048)][:2048]
                if probe.size(0) > 0:
                    pc = torch.einsum("vij,pj->vpi", R_all, probe) + t_all.unsqueeze(1)
                    z = pc[..., 2]
                    u = fx * (pc[..., 0] / z.clamp_min(1e-5)) + cx
                    v = fy * (pc[..., 1] / z.clamp_min(1e-5)) + cy
                    vis_frac = ((z > 0.05) & (u >= 0.0) & (u < img_w) & (v >= 0.0) & (v < img_h)).float().mean(dim=1)
                    picked = (vis_frac >= float(min_vis_frac)).nonzero(as_tuple=False).squeeze(-1).tolist()
                    if len(picked) < k_min:
                        vv, dv = vis_frac.tolist(), dist_box.tolist()
                        picked = sorted(range(len(all_vids)), key=lambda i: (vv[i] > 0.0, vv[i], -dv[i]), reverse=True)[:k_min]
                else:
                    picked = torch.topk(dist_box, k=k_min, largest=False).indices.tolist()
            else:
                box_c = 0.5 * (ref_min + ref_max)
                box_sp = float((ref_max - ref_min).norm().clamp_min(0.5).item())
                to_b = box_c.unsqueeze(0) - cam_centers
                in_f = ((to_b / to_b.norm(dim=-1, keepdim=True).clamp_min(1e-6)) * cam_fwds).sum(dim=-1) > 0.15
                picked = ((dist_box <= max(2.2 * box_sp, 0.9 * scene_rad)) & (in_f | (dist_box <= box_sp))).nonzero(as_tuple=False).squeeze(-1).tolist()
                if len(picked) < k_min:
                    picked = torch.topk(dist_box, k=k_min, largest=False).indices.tolist()
            assigned = sorted({all_vids[pi] for pi in picked})
        blocks.append(SpatialBlock(bid, int_min, int_max, hal_min, hal_max, assigned))
    return blocks
