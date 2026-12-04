"""Pure-PyTorch differentiable SE(3)/SO(3), multi-mode Essential/PnP RANSAC, and rigid flow."""
from dataclasses import dataclass
import math

import torch
from torch import Tensor
from torch.nn import functional as F

from .hardware import make_adam


def skew(v: Tensor) -> Tensor:
    """Convert [..., 3] vectors into [..., 3, 3] skew-symmetric matrices."""
    x, y, z = v[..., 0], v[..., 1], v[..., 2]
    o = torch.zeros_like(x)
    row0 = torch.stack((o, -z, y), dim=-1)
    row1 = torch.stack((z, o, -x), dim=-1)
    row2 = torch.stack((-y, x, o), dim=-1)
    return torch.stack((row0, row1, row2), dim=-2)


def rodrigues_to_mat(rotvec: Tensor) -> Tensor:
    """Convert axis-angle rotvec [..., 3] to SO(3) rotation matrices [..., 3, 3] (Taylor-safe near 0)."""
    sq = (rotvec * rotvec).sum(dim=-1, keepdim=True)  # [..., 1]
    theta = torch.sqrt(sq + 1e-16)
    small = sq < 1e-4

    # Taylor expansions avoid 0/0 at theta=0 while preserving exact smooth gradients
    a_exact = torch.sin(theta) / theta
    a_taylor = 1.0 - sq / 6.0 + (sq * sq) / 120.0
    a = torch.where(small, a_taylor, a_exact).unsqueeze(-1)

    b_exact = (1.0 - torch.cos(theta)) / sq.clamp_min(1e-12)
    b_taylor = 0.5 - sq / 24.0 + (sq * sq) / 720.0
    b = torch.where(small, b_taylor, b_exact).unsqueeze(-1)

    K = skew(rotvec)
    eye = torch.eye(3, device=rotvec.device, dtype=rotvec.dtype)
    while eye.ndim < K.ndim:
        eye = eye.unsqueeze(0)
    return eye + a * K + b * (K @ K)


def mat_to_rodrigues(R: Tensor) -> Tensor:
    """Convert SO(3) rotation matrices [..., 3, 3] to axis-angle rotvec [..., 3]."""
    orig_shape = R.shape[:-2]
    Rf = R.reshape(-1, 3, 3)
    tr = Rf[:, 0, 0] + Rf[:, 1, 1] + Rf[:, 2, 2]
    cos_t = ((tr - 1.0) * 0.5).clamp(-1.0 + 1e-7, 1.0 - 1e-7)
    theta = torch.acos(cos_t)  # [B]
    vee = 0.5 * torch.stack(
        (Rf[:, 2, 1] - Rf[:, 1, 2], Rf[:, 0, 2] - Rf[:, 2, 0], Rf[:, 1, 0] - Rf[:, 0, 1]),
        dim=-1,
    )

    sq = theta * theta
    small = theta < 1e-3
    scale_small = 1.0 + sq / 6.0 + (7.0 / 360.0) * sq * sq
    scale_mid = theta / torch.sin(theta).clamp_min(1e-8)
    rot_mid = vee * torch.where(small, scale_small, scale_mid).unsqueeze(-1)

    # Near pi: vee -> 0, recover axis from diagonal of (R + I)/2
    near_pi = tr < -0.999
    if near_pi.any():
        diag = torch.diagonal(Rf, dim1=-2, dim2=-1)  # [B, 3]
        idx_max = diag.argmax(dim=-1)
        axes = []
        for b in range(Rf.size(0)):
            if near_pi[b]:
                k = int(idx_max[b].item())
                col = Rf[b, :, k].clone()
                col[k] = col[k] + 1.0
                axis = col / torch.sqrt((col * col).sum() + 1e-12)
                if (axis * vee[b]).sum() < 0:
                    axis = -axis
                axes.append(axis * theta[b])
            else:
                axes.append(rot_mid[b])
        rot_out = torch.stack(axes, dim=0)
    else:
        rot_out = rot_mid
    return rot_out.reshape(*orig_shape, 3)


def se3_exp(xi: Tensor) -> Tensor:
    """Exponential map se(3) -> SE(3): xi=[rotvec(3), rho(3)] -> [..., 4, 4]."""
    rotvec = xi[..., :3]
    rho = xi[..., 3:6]
    R = rodrigues_to_mat(rotvec)
    sq = (rotvec * rotvec).sum(dim=-1, keepdim=True)
    theta = torch.sqrt(sq + 1e-16)
    small = sq < 1e-4

    b_exact = (1.0 - torch.cos(theta)) / sq.clamp_min(1e-12)
    b_taylor = 0.5 - sq / 24.0 + (sq * sq) / 720.0
    b = torch.where(small, b_taylor, b_exact).unsqueeze(-1)

    c_exact = (theta - torch.sin(theta)) / (theta * sq).clamp_min(1e-12)
    c_taylor = (1.0 / 6.0) - sq / 120.0 + (sq * sq) / 5040.0
    c = torch.where(small, c_taylor, c_exact).unsqueeze(-1)

    K = skew(rotvec)
    eye = torch.eye(3, device=xi.device, dtype=xi.dtype)
    while eye.ndim < K.ndim:
        eye = eye.unsqueeze(0)
    V = eye + b * K + c * (K @ K)
    t = (V @ rho.unsqueeze(-1)).squeeze(-1)

    top = torch.cat((R, t.unsqueeze(-1)), dim=-1)  # [..., 3, 4]
    bot = torch.zeros_like(top[..., :1, :])
    bot = torch.cat((bot[..., :3], torch.ones_like(bot[..., 3:4])), dim=-1)
    return torch.cat((top, bot), dim=-2)


def se3_log(T: Tensor) -> Tensor:
    """Logarithm map SE(3) -> se(3): [..., 4, 4] -> [..., 6] ([rotvec, rho])."""
    R = T[..., :3, :3]
    t = T[..., :3, 3]
    rotvec = mat_to_rodrigues(R)
    sq = (rotvec * rotvec).sum(dim=-1, keepdim=True)
    theta = torch.sqrt(sq + 1e-16)
    small = sq < 1e-4

    half_t = 0.5 * theta
    cot_half = torch.cos(half_t) / torch.sin(half_t).clamp_min(1e-8)
    d_exact = (1.0 - half_t * cot_half) / sq.clamp_min(1e-12)
    d_taylor = (1.0 / 12.0) + sq / 720.0 + (sq * sq) / 30240.0
    d = torch.where(small, d_taylor, d_exact).unsqueeze(-1)

    K = skew(rotvec)
    eye = torch.eye(3, device=T.device, dtype=T.dtype)
    while eye.ndim < K.ndim:
        eye = eye.unsqueeze(0)
    V_inv = eye - 0.5 * K + d * (K @ K)
    rho = (V_inv @ t.unsqueeze(-1)).squeeze(-1)
    return torch.cat((rotvec, rho), dim=-1)


def se3_from_rt(R: Tensor, t: Tensor) -> Tensor:
    """Build [..., 4, 4] SE(3) matrix from rotation R [..., 3, 3] and translation t [..., 3]."""
    top = torch.cat((R, t.unsqueeze(-1)), dim=-1)
    bot_zero = torch.zeros((*R.shape[:-2], 1, 3), device=R.device, dtype=R.dtype)
    bot_one = torch.ones((*R.shape[:-2], 1, 1), device=R.device, dtype=R.dtype)
    bot = torch.cat((bot_zero, bot_one), dim=-1)
    return torch.cat((top, bot), dim=-2)


def se3_invert(T: Tensor) -> Tensor:
    """Invert rigid SE(3) matrix [..., 4, 4]."""
    R = T[..., :3, :3]
    t = T[..., :3, 3]
    Rt = R.transpose(-1, -2)
    t_inv = -(Rt @ t.unsqueeze(-1)).squeeze(-1)
    return se3_from_rt(Rt, t_inv)


def quat_to_rotmat(q: Tensor) -> Tensor:
    """Convert [w, x, y, z] quaternions [..., 4] to rotation matrices [..., 3, 3]."""
    qn = q / torch.sqrt((q * q).sum(dim=-1, keepdim=True) + 1e-12)
    w, x, y, z = qn[..., 0], qn[..., 1], qn[..., 2], qn[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z

    r00 = 1.0 - 2.0 * (yy + zz)
    r01 = 2.0 * (xy - wz)
    r02 = 2.0 * (xz + wy)
    r10 = 2.0 * (xy + wz)
    r11 = 1.0 - 2.0 * (xx + zz)
    r12 = 2.0 * (yz - wx)
    r20 = 2.0 * (xz - wy)
    r21 = 2.0 * (yz + wx)
    r22 = 1.0 - 2.0 * (xx + yy)

    row0 = torch.stack((r00, r01, r02), dim=-1)
    row1 = torch.stack((r10, r11, r12), dim=-1)
    row2 = torch.stack((r20, r21, r22), dim=-1)
    return torch.stack((row0, row1, row2), dim=-2)


def rotmat_to_quat(R: Tensor) -> Tensor:
    """Convert SO(3) rotation matrices [..., 3, 3] to [w, x, y, z] unit quaternions."""
    orig_shape = R.shape[:-2]
    Rf = R.reshape(-1, 3, 3)
    m00, m01, m02 = Rf[:, 0, 0], Rf[:, 0, 1], Rf[:, 0, 2]
    m10, m11, m12 = Rf[:, 1, 0], Rf[:, 1, 1], Rf[:, 1, 2]
    m20, m21, m22 = Rf[:, 2, 0], Rf[:, 2, 1], Rf[:, 2, 2]

    q0 = torch.stack((1.0 + m00 + m11 + m22, m21 - m12, m02 - m20, m10 - m01), dim=-1)
    q1 = torch.stack((m21 - m12, 1.0 + m00 - m11 - m22, m01 + m10, m02 + m20), dim=-1)
    q2 = torch.stack((m02 - m20, m01 + m10, 1.0 - m00 + m11 - m22, m12 + m21), dim=-1)
    q3 = torch.stack((m10 - m01, m02 + m20, m12 + m21, 1.0 - m00 - m11 + m22), dim=-1)

    cands = torch.stack((q0, q1, q2, q3), dim=-2)  # [B, 4, 4]
    diag = torch.stack((m00 + m11 + m22, m00, m11, m22), dim=-1)
    best = diag.argmax(dim=-1)
    q = cands[torch.arange(Rf.size(0), device=R.device), best]
    q = q / torch.sqrt((q * q).sum(dim=-1, keepdim=True) + 1e-12)
    flip = (q[:, :1] < 0).float() * (-2.0) + 1.0
    q = q * flip
    return q.reshape(*orig_shape, 4)


def rotation_angle_deg(R1: Tensor, R2: Tensor) -> float:
    """Geodesic angle in degrees between two 3x3 rotation matrices."""
    rel = R1.float() @ R2.float().transpose(-1, -2)
    tr = rel[..., 0, 0] + rel[..., 1, 1] + rel[..., 2, 2]
    cos_t = ((tr - 1.0) * 0.5).clamp(-1.0, 1.0)
    return float(torch.acos(cos_t).item() * (180.0 / math.pi))


def project_points(pts3d: Tensor, T_w2c: Tensor, K: Tensor) -> tuple[Tensor, Tensor]:
    """Project [N, 3] world points into pixels [N, 2] and depths [N]."""
    R = T_w2c[:3, :3]
    t = T_w2c[:3, 3]
    pc = pts3d @ R.t() + t
    z = pc[:, 2]
    z_safe = torch.where(z.abs() < 1e-6, torch.full_like(z, 1e-6), z)
    u = K[0, 0] * (pc[:, 0] / z_safe) + K[0, 2]
    v = K[1, 1] * (pc[:, 1] / z_safe) + K[1, 2]
    return torch.stack((u, v), dim=-1), z


def pixel_to_norm(uv: Tensor, K: Tensor) -> Tensor:
    """Convert pixel coords [N, 2] to normalized camera plane [N, 2]."""
    xn = (uv[:, 0] - K[0, 2]) / K[0, 0]
    yn = (uv[:, 1] - K[1, 2]) / K[1, 1]
    return torch.stack((xn, yn), dim=-1)


def sampson_error(pts1_norm: Tensor, pts2_norm: Tensor, E: Tensor) -> Tensor:
    """Squared Sampson epipolar error [N] (or [B, N] if E is [B, 3, 3])."""
    n = pts1_norm.size(0)
    ones = torch.ones((n, 1), device=pts1_norm.device, dtype=pts1_norm.dtype)
    x1 = torch.cat((pts1_norm, ones), dim=-1)  # [N, 3]
    x2 = torch.cat((pts2_norm, ones), dim=-1)  # [N, 3]
    if E.ndim == 2:
        Ex1 = x1 @ E.t()      # [N, 3]
        Etx2 = x2 @ E         # [N, 3]
        num = (x2 * Ex1).sum(dim=-1)
        denom = Ex1[:, 0].square() + Ex1[:, 1].square() + Etx2[:, 0].square() + Etx2[:, 1].square() + 1e-12
        return num.square() / denom
    # Batched E: [B, 3, 3]
    Ex1 = torch.einsum("bij,nj->bni", E, x1)
    Etx2 = torch.einsum("bji,nj->bni", E, x2)
    num = (Ex1 * x2.unsqueeze(0)).sum(dim=-1)
    denom = Ex1[..., 0].square() + Ex1[..., 1].square() + Etx2[..., 0].square() + Etx2[..., 1].square() + 1e-12
    return num.square() / denom


def _hartley_normalize(pts: Tensor) -> tuple[Tensor, Tensor]:
    """Normalize [N, 2] points (or [B, K, 2]) to zero mean and sqrt(2) RMS distance."""
    mean = pts.mean(dim=-2, keepdim=True)
    shifted = pts - mean
    rms = torch.sqrt(shifted.square().sum(dim=-1).mean(dim=-1, keepdim=True) + 1e-10)
    s = math.sqrt(2.0) / rms  # [..., 1]
    normed = shifted * s.unsqueeze(-1)
    if pts.ndim == 2:
        sv = float(s.item())
        mx, my = float(mean[0, 0].item()), float(mean[0, 1].item())
        T = torch.tensor([[sv, 0.0, -sv * mx], [0.0, sv, -sv * my], [0.0, 0.0, 1.0]], device=pts.device, dtype=pts.dtype)
        return normed, T
    bsz = pts.size(0)
    T = torch.zeros((bsz, 3, 3), device=pts.device, dtype=pts.dtype)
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
    """Vectorized DLT triangulation returning (pts3d [N, 3], valid_mask [N])."""
    n = pts1_norm.size(0)
    if n == 0:
        return torch.zeros((0, 3), device=pts1_norm.device), torch.zeros(0, dtype=torch.bool, device=pts1_norm.device)

    P1 = T1_w2c[:3, :4].float()
    P2 = T2_w2c[:3, :4].float()
    x1, y1 = pts1_norm[:, 0:1].float(), pts1_norm[:, 1:2].float()
    x2, y2 = pts2_norm[:, 0:1].float(), pts2_norm[:, 1:2].float()

    r0 = x1 * P1[2:3, :] - P1[0:1, :]
    r1 = y1 * P1[2:3, :] - P1[1:2, :]
    r2 = x2 * P2[2:3, :] - P2[0:1, :]
    r3 = y2 * P2[2:3, :] - P2[1:2, :]
    A = torch.stack((r0, r1, r2, r3), dim=1)  # [N, 4, 4]
    _, _, Vh = torch.linalg.svd(A)
    Xh = Vh[:, -1, :]
    w = torch.where(Xh[:, 3:4].abs() < 1e-8, torch.full_like(Xh[:, 3:4], 1e-8), Xh[:, 3:4])
    pts3d = Xh[:, :3] / w

    p1c = pts3d @ P1[:3, :3].t() + P1[:3, 3]
    p2c = pts3d @ P2[:3, :3].t() + P2[:3, 3]
    z1 = p1c[:, 2]
    z2 = p2c[:, 2]
    ok_depth = (z1 > 0.05) & (z2 > 0.05) & torch.isfinite(pts3d).all(dim=-1)

    uv1 = p1c[:, :2] / z1.clamp_min(1e-6).unsqueeze(-1)
    uv2 = p2c[:, :2] / z2.clamp_min(1e-6).unsqueeze(-1)
    reproj1 = (uv1 - pts1_norm).norm(dim=-1)
    reproj2 = (uv2 - pts2_norm).norm(dim=-1)
    ok_reproj = (reproj1 < max_reproj_norm) & (reproj2 < max_reproj_norm)

    c1 = -(P1[:3, :3].t() @ P1[:3, 3])
    c2 = -(P2[:3, :3].t() @ P2[:3, 3])
    v1 = pts3d - c1.unsqueeze(0)
    v2 = pts3d - c2.unsqueeze(0)
    cos_p = ((v1 * v2).sum(dim=-1) / (v1.norm(dim=-1) * v2.norm(dim=-1)).clamp_min(1e-8)).clamp(-1.0, 1.0)
    cos_max = math.cos(math.radians(min_parallax_deg))
    ok_par = cos_p <= cos_max

    return pts3d, ok_depth & ok_reproj & ok_par


def _decompose_essential_cheirality(E: Tensor, pts1_norm: Tensor, pts2_norm: Tensor) -> tuple[Tensor, Tensor, int]:
    """Recover (R, t_unit) of camera 2 relative to camera 1 via 4-way cheirality test."""
    U, _, Vh = torch.linalg.svd(E.float())
    if torch.linalg.det(U) < 0:
        U = torch.cat((U[:, :2], -U[:, 2:3]), dim=1)
    if torch.linalg.det(Vh) < 0:
        Vh = torch.cat((Vh[:2, :], -Vh[2:3, :]), dim=0)

    W = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], device=E.device, dtype=torch.float32)
    R1 = U @ W @ Vh
    R2 = U @ W.t() @ Vh
    t_u = U[:, 2]
    t_u = t_u / t_u.norm().clamp_min(1e-8)

    T_eye = torch.eye(4, device=E.device, dtype=torch.float32)
    best_cnt = -1
    best_R = R1
    best_t = t_u
    sub = slice(None, min(96, len(pts1_norm)))
    p1s, p2s = pts1_norm[sub], pts2_norm[sub]
    for R_cand in (R1, R2):
        for t_cand in (t_u, -t_u):
            T2 = se3_from_rt(R_cand, t_cand)
            pts3d, ok = triangulate_points(p1s, p2s, T_eye, T2, min_parallax_deg=0.05, max_reproj_norm=0.25)
            # Also count raw positive depths without tight reproj threshold in case of noisy init
            P2 = T2[:3, :4]
            p1c = pts3d
            p2c = pts3d @ P2[:3, :3].t() + P2[:3, 3]
            pos = int(((p1c[:, 2] > 0.02) & (p2c[:, 2] > 0.02)).sum().item()) + int(ok.sum().item())
            if pos > best_cnt:
                best_cnt = pos
                best_R = R_cand
                best_t = t_cand
    return best_R, best_t, best_cnt


def _refine_essential_pose(
    R_init: Tensor, t_init: Tensor, pts1_in: Tensor, pts2_in: Tensor, weights_in: Tensor, steps: int = 24
) -> tuple[Tensor, Tensor]:
    """Differentiable Sampson refinement on inliers for relative (R, unit t)."""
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
        E = skew(tu) @ R
        err = sampson_error(pts1_in, pts2_in, E)
        # Huber-like soft loss
        loss = (w * torch.sqrt(err + 1e-8)).mean()
        loss.backward()
        opt.step()
    with torch.no_grad():
        R_out = rodrigues_to_mat(rot)
        t_out = t_vec / torch.sqrt((t_vec * t_vec).sum() + 1e-12)
    return R_out.detach(), t_out.detach()


@dataclass
class RelativePoseBeam:
    T_21: Tensor         # [4, 4] transform from cam1 to cam2 (unit translation)
    inlier_mask: Tensor  # [N] bool over input matches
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
    n = pts1_norm.size(0)
    dev = pts1_norm.device
    if n < max(8, min_inliers):
        return []
    w = torch.ones(n, device=dev, dtype=torch.float32) if weights is None else weights.float().clamp_min(1e-4)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    beams: list[RelativePoseBeam] = []
    avail = torch.ones(n, dtype=torch.bool, device=dev)
    thresh_sq = thresh * thresh

    for _ in range(max(1, beam_width)):
        avail_idx = avail.nonzero(as_tuple=False).squeeze(-1)
        if len(avail_idx) < max(8, min_inliers):
            break

        # Sample batched 8-tuples weighted by match quality
        p_sub = w[avail_idx]
        p_sub = p_sub / p_sub.sum()
        if dev.type == "cuda":
            samples_local = torch.multinomial(p_sub.expand(iters, -1), 8, replacement=False)
            idx = avail_idx[samples_local]  # [B, 8]
        else:
            p_cpu = p_sub.cpu()
            samples_local = torch.multinomial(p_cpu.expand(iters, -1), 8, replacement=False, generator=gen)
            idx = avail_idx[samples_local.to(dev)]  # [B, 8]

        p1 = pts1_norm[idx]  # [B, 8, 2]
        p2 = pts2_norm[idx]
        p1_h, T1_h = _hartley_normalize(p1)
        p2_h, T2_h = _hartley_normalize(p2)

        x1, y1 = p1_h[..., 0], p1_h[..., 1]
        x2, y2 = p2_h[..., 0], p2_h[..., 1]
        ones = torch.ones_like(x1)
        A = torch.stack((x2 * x1, x2 * y1, x2, y2 * x1, y2 * y1, y2, x1, y1, ones), dim=-1)  # [B, 8, 9]
        A64 = A.double()
        _, eigvecs = torch.linalg.eigh(A64.transpose(-1, -2) @ A64)
        F_h = eigvecs[:, :, 0].float().reshape(iters, 3, 3)
        E_raw = T2_h.transpose(-1, -2) @ F_h @ T1_h

        U, _, Vh_e = torch.linalg.svd(E_raw)
        diag_e = torch.diag(torch.tensor([1.0, 1.0, 0.0], device=dev, dtype=torch.float32)).unsqueeze(0)
        E_cands = U @ diag_e @ Vh_e  # [B, 3, 3]

        errs = sampson_error(pts1_norm, pts2_norm, E_cands)  # [B, N]
        inl = errs < thresh_sq
        scores = (inl.float() * w.unsqueeze(0)).sum(dim=-1) - 0.01 * errs.clamp(max=thresh_sq).mean(dim=-1)
        best_b = int(scores.argmax().item())
        E_best = E_cands[best_b]
        inl_mask = sampson_error(pts1_norm, pts2_norm, E_best) < thresh_sq
        n_inl = int(inl_mask.sum().item())
        if n_inl < min_inliers:
            break

        R_best, t_best, _ = _decompose_essential_cheirality(E_best, pts1_norm[inl_mask], pts2_norm[inl_mask])
        R_ref, t_ref = _refine_essential_pose(R_best, t_best, pts1_norm[inl_mask], pts2_norm[inl_mask], w[inl_mask])
        T_21 = se3_from_rt(R_ref, t_ref)

        # Recompute tight inliers and median parallax after refinement
        E_ref = skew(t_ref) @ R_ref
        inl_ref = sampson_error(pts1_norm, pts2_norm, E_ref) < thresh_sq
        n_ref = int(inl_ref.sum().item())
        if n_ref < min_inliers:
            avail[inl_mask] = False
            continue

        T_eye = torch.eye(4, device=dev, dtype=torch.float32)
        pts3d, ok_tri = triangulate_points(
            pts1_norm[inl_ref], pts2_norm[inl_ref], T_eye, T_21, min_parallax_deg=0.1, max_reproj_norm=0.1
        )
        if int(ok_tri.sum().item()) >= 4:
            pts_v = pts3d[ok_tri]
            c2 = -(R_ref.t() @ t_ref)
            v1 = pts_v
            v2 = pts_v - c2.unsqueeze(0)
            cos_p = ((v1 * v2).sum(-1) / (v1.norm(dim=-1) * v2.norm(dim=-1)).clamp_min(1e-8)).clamp(-1.0, 1.0)
            parallax_deg = float(torch.acos(cos_p).median().item() * (180.0 / math.pi))
        else:
            parallax_deg = 0.0

        # Ensure mode is genuinely distinct from previously stored beams
        distinct = True
        for prev in beams:
            r_diff = rotation_angle_deg(R_ref, prev.T_21[:3, :3])
            t_cos = float((t_ref * prev.T_21[:3, 3]).sum().clamp(-1.0, 1.0).item())
            t_diff = math.degrees(math.acos(t_cos))
            if r_diff < 12.0 and t_diff < 25.0:
                distinct = False
                break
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


def _refine_pnp_pose(T_init: Tensor, pts3d: Tensor, pts2d_norm: Tensor, weights: Tensor, steps: int = 28) -> Tensor:
    """Nonlinear se(3) Huber reprojection refinement on PnP inliers."""
    if len(pts3d) < 4:
        return T_init
    xi = se3_log(T_init.detach()).clone().requires_grad_(True)
    opt = torch.optim.Adam([xi], lr=0.025)
    for _ in range(steps):
        opt.zero_grad()
        T = se3_exp(xi)
        pc = pts3d @ T[:3, :3].t() + T[:3, 3]
        z = pc[:, 2].clamp_min(0.05)
        uv = pc[:, :2] / z.unsqueeze(-1)
        err = (uv - pts2d_norm).norm(dim=-1)
        # Huber with delta=0.02
        huber = torch.where(err < 0.02, 0.5 * err * err / 0.02, err - 0.01)
        loss = (weights * huber).mean()
        loss.backward()
        opt.step()
    return se3_exp(xi.detach()).detach()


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
    """Batched 6-pt DLT PnP RANSAC returning up to beam_width distinct world-to-camera pose beams."""
    n = pts3d.size(0)
    dev = pts3d.device
    if n < max(6, min_inliers):
        return []
    w = torch.ones(n, device=dev, dtype=torch.float32) if weights is None else weights.float().clamp_min(1e-4)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    # Center and isotropically scale 3D points for DLT numerical stability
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

        p_sub = w[avail_idx]
        p_sub = p_sub / p_sub.sum()
        if dev.type == "cuda":
            samples_local = torch.multinomial(p_sub.expand(iters, -1), 6, replacement=False)
            idx = avail_idx[samples_local]  # [B, 6]
        else:
            samples_local = torch.multinomial(p_sub.cpu().expand(iters, -1), 6, replacement=False, generator=gen)
            idx = avail_idx[samples_local.to(dev)]  # [B, 6]

        X = pts_n[idx]        # [B, 6, 3]
        uv = pts2d_norm[idx]  # [B, 6, 2]
        x, y, z = X[..., 0], X[..., 1], X[..., 2]
        u, v = uv[..., 0], uv[..., 1]
        ones = torch.ones_like(x)
        zeros = torch.zeros_like(x)

        row_u = torch.stack((x, y, z, ones, zeros, zeros, zeros, zeros, -u * x, -u * y, -u * z, -u), dim=-1)
        row_v = torch.stack((zeros, zeros, zeros, zeros, x, y, z, ones, -v * x, -v * y, -v * z, -v), dim=-1)
        A = torch.cat((row_u, row_v), dim=1)  # [B, 12, 12]
        A64 = A.double()
        _, eigvecs = torch.linalg.eigh(A64.transpose(-1, -2) @ A64)
        P_n = eigvecs[:, :, 0].float().reshape(iters, 3, 4)

        M = P_n[:, :3, :3]
        p4 = P_n[:, :3, 3]
        neg_det = (torch.linalg.det(M) < 0).float().view(-1, 1, 1) * (-2.0) + 1.0
        M = M * neg_det
        p4 = p4 * neg_det.squeeze(-1)

        U, S, Vh_r = torch.linalg.svd(M)
        R_cand = U @ Vh_r
        det_fix = (torch.linalg.det(R_cand) < 0).float()
        if det_fix.any():
            U_fixed = U.clone()
            U_fixed[det_fix > 0, :, 2] *= -1.0
            R_cand = U_fixed @ Vh_r
        sc = S.mean(dim=-1).clamp_min(1e-6)
        t_n = p4 / sc.unsqueeze(-1)
        # Undo 3D centering & scaling: X_cam = R * ((X - c)/s) + t_n => X_cam = R/s * X + (t_n - R*c/s)
        t_cand = t_n * scale3d - (R_cand @ center.squeeze(0))

        # Vectorized evaluation across all B hypotheses and N points
        pc = torch.einsum("bij,nj->bni", R_cand, pts3d) + t_cand.unsqueeze(1)
        zc = pc[..., 2]
        uv_pred = pc[..., :2] / zc.clamp_min(0.05).unsqueeze(-1)
        reproj = (uv_pred - pts2d_norm.unsqueeze(0)).norm(dim=-1)
        inl = (zc > 0.05) & (reproj < thresh)
        scores = (inl.float() * w.unsqueeze(0)).sum(dim=-1) - 0.05 * reproj.clamp(max=thresh).mean(dim=-1)

        best_b = int(scores.argmax().item())
        T_best = se3_from_rt(R_cand[best_b], t_cand[best_b])
        inl_mask = inl[best_b]
        if int(inl_mask.sum().item()) < min_inliers:
            break

        T_ref = _refine_pnp_pose(T_best, pts3d[inl_mask], pts2d_norm[inl_mask], w[inl_mask])
        pc_r = pts3d @ T_ref[:3, :3].t() + T_ref[:3, 3]
        zc_r = pc_r[:, 2]
        reproj_r = (pc_r[:, :2] / zc_r.clamp_min(0.05).unsqueeze(-1) - pts2d_norm).norm(dim=-1)
        inl_r = (zc_r > 0.05) & (reproj_r < thresh)
        n_r = int(inl_r.sum().item())
        if n_r < min_inliers:
            avail[inl_mask] = False
            continue

        c_new = -(T_ref[:3, :3].t() @ T_ref[:3, 3])
        distinct = True
        for prev in beams:
            r_diff = rotation_angle_deg(T_ref[:3, :3], prev.T_w2c[:3, :3])
            c_prev = -(prev.T_w2c[:3, :3].t() @ prev.T_w2c[:3, 3])
            t_rel = float((c_new - c_prev).norm().item()) / max(scale3d, 1e-3)
            if r_diff < 10.0 and t_rel < 0.15:
                distinct = False
                break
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

    return beams


def sparse_bundle_adjustment(
    poses_w2c: dict[int, Tensor],
    pts3d: Tensor,
    obs_view_ids: list[int],
    obs_pt_idx: Tensor,
    obs_uv_norm: Tensor,
    *,
    anchor_view: int,
    scale_ref_view: int | None = None,
    frozen_views: set[int] | None = None,
    steps: int = 30,
    lr_pose: float = 0.015,
    lr_pts: float = 0.02,
    huber_delta: float = 0.015,
    optimize_focal: bool = False,
    lr_focal: float = 0.012,
    focal_log_bounds: tuple[float, float] = (-0.55, 0.40),
    focal_scale_out: list[float] | None = None,
) -> tuple[dict[int, Tensor], Tensor, float]:
    """Pure-PyTorch sparse geometric Bundle Adjustment (Huber reprojection on SE(3) poses, 3D points, and optional focal scale)."""
    if len(poses_w2c) < 2 or pts3d.size(0) < 4 or len(obs_view_ids) < 8:
        if focal_scale_out is not None:
            focal_scale_out.clear()
            focal_scale_out.append(1.0)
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
    ref_local = (
        vid_to_local[scale_ref_view]
        if (scale_ref_view is not None and scale_ref_view in vid_to_local and vid_to_local[scale_ref_view] != anchor_local)
        else None
    )

    obs_v_local = torch.tensor([vid_to_local[v] for v in obs_view_ids], device=dev, dtype=torch.long)
    obs_p_idx = obs_pt_idx.to(dev, dtype=torch.long)
    obs_uv = obs_uv_norm.to(dev, dtype=torch.float32)

    v_cnt = len(vids)
    if len(frozen_locals) >= v_cnt:
        if focal_scale_out is not None:
            focal_scale_out.clear()
            focal_scale_out.append(1.0)
        return dict(poses_w2c), pts3d.detach().clone(), 0.0

    T_init = torch.stack([poses_w2c[vid].detach().to(dev, dtype=torch.float32) for vid in vids], dim=0)
    xi_init = se3_log(T_init).detach()
    frozen_mask = torch.zeros((v_cnt, 1), device=dev, dtype=torch.bool)
    for fi in frozen_locals:
        frozen_mask[fi, 0] = True

    xi_param = xi_init.clone().requires_grad_(True)
    pts_param = pts3d.detach().to(dev, dtype=torch.float32).clone().requires_grad_(True)
    all_opt_params = [xi_param, pts_param]
    d_log_f = torch.zeros(1, device=dev, dtype=torch.float32, requires_grad=optimize_focal)
    if optimize_focal:
        all_opt_params.append(d_log_f)

    with torch.no_grad():
        T_anc0 = T_init[anchor_local]
        c_anc0 = -(T_anc0[:3, :3].t() @ T_anc0[:3, 3])
        if ref_local is not None:
            T_ref0 = T_init[ref_local]
            c_ref0 = -(T_ref0[:3, :3].t() @ T_ref0[:3, 3])
            d0 = (c_ref0 - c_anc0).norm().clamp_min(1e-4)
        else:
            d0 = None

    f_lo, f_hi = float(focal_log_bounds[0]), float(focal_log_bounds[1])

    def _eval_ba_loss() -> tuple[Tensor, Tensor, Tensor]:
        xi_eff = torch.where(frozen_mask, xi_init, xi_param)
        T_all = se3_exp(xi_eff)
        T_obs = T_all[obs_v_local]  # [M, 4, 4]
        X_obs = pts_param[obs_p_idx]  # [M, 3]
        p_cam = torch.bmm(T_obs[:, :3, :3], X_obs.unsqueeze(-1)).squeeze(-1) + T_obs[:, :3, 3]
        z_raw = p_cam[:, 2]
        z_safe = z_raw.clamp_min(0.05)
        if optimize_focal:
            f_scale = torch.exp(d_log_f.clamp(f_lo, f_hi))
            uv_pred = f_scale * (p_cam[:, :2] / z_safe.unsqueeze(-1))
        else:
            uv_pred = p_cam[:, :2] / z_safe.unsqueeze(-1)
        err = uv_pred - obs_uv
        loss_reproj = F.huber_loss(err, torch.zeros_like(err), delta=huber_delta)
        loss_depth = 0.1 * F.relu(0.05 - z_raw).mean()
        loss_total = loss_reproj + loss_depth
        if optimize_focal:
            loss_total = loss_total + 2e-4 * d_log_f.square().mean()
        if ref_local is not None and d0 is not None:
            T_ref = T_all[ref_local]
            c_ref = -(T_ref[:3, :3].t() @ T_ref[:3, 3])
            loss_total = loss_total + 0.05 * ((c_ref - c_anc0).norm() - d0).square()
        return loss_total, p_cam, xi_eff

    opt_groups = [
        {"params": [xi_param], "lr": lr_pose},
        {"params": [pts_param], "lr": lr_pts},
    ]
    if optimize_focal:
        opt_groups.append({"params": [d_log_f], "lr": lr_focal})
    opt = make_adam(
        opt_groups,
        use_fused=(dev.type == "cuda"),
    )

    with torch.no_grad():
        init_loss, _, xi_eff0 = _eval_ba_loss()
        fin0 = torch.isfinite(init_loss)
        best_loss_t = torch.where(fin0, init_loss.detach(), init_loss.new_full((), float("inf")))
        best_xi = xi_eff0.detach().clone()
        best_pts = pts_param.detach().clone()
        best_dlf = d_log_f.detach().clone()

    for _ in range(max(1, steps)):
        opt.zero_grad(set_to_none=True)
        loss, _, xi_eff = _eval_ba_loss()
        with torch.no_grad():
            fin = torch.isfinite(loss)
            improved = fin & (loss.detach() < best_loss_t)
            best_loss_t = torch.where(improved, loss.detach(), best_loss_t)
            best_xi = torch.where(improved.view(1, 1), xi_eff.detach(), best_xi)
            best_pts = torch.where(improved.view(1, 1), pts_param.detach(), best_pts)
            best_dlf = torch.where(improved.view(1), d_log_f.detach(), best_dlf)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(all_opt_params, 2.0)
        opt.step()

    with torch.no_grad():
        final_loss, _, xi_eff_fin = _eval_ba_loss()
        use_final = torch.isfinite(final_loss) & (final_loss.detach() <= best_loss_t)
        best_xi = torch.where(use_final.view(1, 1), xi_eff_fin.detach(), best_xi)
        best_pts = torch.where(use_final.view(1, 1), pts_param.detach(), best_pts)
        best_dlf = torch.where(use_final.view(1), d_log_f.detach(), best_dlf)
        T_best = se3_exp(best_xi)
        T_obs_b = T_best[obs_v_local]
        X_obs_b = best_pts[obs_p_idx]
        p_cam_eval = torch.bmm(T_obs_b[:, :3, :3], X_obs_b.unsqueeze(-1)).squeeze(-1) + T_obs_b[:, :3, 3]
        best_f_scale = torch.exp(best_dlf.clamp(f_lo, f_hi)) if optimize_focal else best_dlf.new_ones(1)

        z_ok = p_cam_eval[:, 2] > 0.05
        if z_ok.any():
            uv_eval = best_f_scale * (p_cam_eval[z_ok, :2] / p_cam_eval[z_ok, 2:3])
            reproj = (uv_eval - obs_uv[z_ok]).norm(dim=-1)
            med_reproj = float(reproj.median().item())
        else:
            med_reproj = 1.0

        if focal_scale_out is not None:
            focal_scale_out.clear()
            focal_scale_out.append(float(best_f_scale.item()) if optimize_focal else 1.0)

    T_final = se3_exp(best_xi).detach()
    poses_out = dict(poses_w2c)
    for i, vid in enumerate(vids):
        if i in frozen_locals:
            poses_out[vid] = poses_w2c[vid].detach().to(dev, dtype=torch.float32).clone()
        else:
            poses_out[vid] = T_final[i].clone()
    return poses_out, best_pts.detach(), med_reproj


def optimize_sim3_pose_graph(
    num_worlds: int,
    edges: list[tuple[int, int, float, Tensor, Tensor, float]],
    *,
    anchor_world: int = 0,
    steps: int = 80,
    lr: float = 0.03,
) -> list[tuple[float, Tensor, Tensor]]:
    """Global 7-DoF Sim(3) pose-graph loop closure across overlapping local worlds.

    Each edge `(a, b, s_ab, R_ab, t_ab, weight)` encodes X_a = s_ab * R_ab @ X_b + t_ab.
    Returns global transform `(scale_w, R_w, t_w)` per world mapping X_global = scale_w * R_w @ X_w + t_w.
    """
    dev = edges[0][3].device if edges else torch.device("cpu")
    eye3 = torch.eye(3, device=dev, dtype=torch.float32)
    zero3 = torch.zeros(3, device=dev, dtype=torch.float32)

    if num_worlds <= 1 or not edges:
        return [(1.0, eye3.clone(), zero3.clone()) for _ in range(num_worlds)]

    # Build adjacency graph (directed a<-b forward and inverse b<-a) and initialize via BFS spanning tree
    adj: dict[int, list[tuple[int, float, Tensor, Tensor, float]]] = {w: [] for w in range(num_worlds)}
    for a, b, s_ab, R_ab, t_ab, weight in edges:
        Ra = R_ab.detach().to(dev, dtype=torch.float32)
        ta = t_ab.detach().to(dev, dtype=torch.float32)
        sa = max(1e-4, float(s_ab))
        # Forward: when at a (X_g = T_a(X_a)) -> b has X_a = T_ab(X_b)
        adj[a].append((b, sa, Ra, ta, float(weight)))
        # Inverse: when at b -> a has X_b = T_ab^{-1}(X_a)
        s_inv = 1.0 / sa
        R_inv = Ra.t()
        t_inv = -s_inv * (R_inv @ ta)
        adj[b].append((a, s_inv, R_inv, t_inv, float(weight)))

    for w in adj:
        adj[w].sort(key=lambda item: item[4], reverse=True)

    init_T: dict[int, tuple[float, Tensor, Tensor]] = {anchor_world: (1.0, eye3.clone(), zero3.clone())}
    queue = [anchor_world]
    while queue:
        cur = queue.pop(0)
        s_c, R_c, t_c = init_T[cur]
        for nbr, s_cn, R_cn, t_cn, _ in adj[cur]:
            if nbr in init_T:
                continue
            s_n = max(1e-4, s_c * s_cn)
            R_n = R_c @ R_cn
            t_n = s_c * (R_c @ t_cn) + t_c
            init_T[nbr] = (s_n, R_n, t_n)
            queue.append(nbr)

    for w in range(num_worlds):
        if w not in init_T:
            init_T[w] = (1.0, eye3.clone(), zero3.clone())

    if len(edges) <= num_worlds - 1 and num_worlds == 2:
        return [init_T[w] for w in range(num_worlds)]

    R_init_stack = torch.stack([init_T[w][1] for w in range(num_worlds)], dim=0)
    t_init_stack = torch.stack([init_T[w][2] for w in range(num_worlds)], dim=0)
    ls_init = torch.tensor(
        [math.log(max(1e-4, init_T[w][0])) for w in range(num_worlds)],
        device=dev,
        dtype=torch.float32,
    )
    rot_init = mat_to_rodrigues(R_init_stack).detach()
    t_init = t_init_stack.detach()

    anchor_mask = torch.zeros(num_worlds, device=dev, dtype=torch.bool)
    anchor_mask[anchor_world] = True
    anchor_zero_s = torch.zeros_like(ls_init)
    anchor_zero_3 = torch.zeros_like(rot_init)

    log_s_param = ls_init.clone().requires_grad_(True)
    rot_param = rot_init.clone().requires_grad_(True)
    t_param = t_init.clone().requires_grad_(True)
    opt_params = [log_s_param, rot_param, t_param]

    e_a = torch.tensor([a for a, *_ in edges], device=dev, dtype=torch.long)
    e_b = torch.tensor([b for _, b, *_ in edges], device=dev, dtype=torch.long)
    e_l_ab = torch.tensor(
        [math.log(max(1e-4, float(s_ab))) for _, _, s_ab, _, _, _ in edges],
        device=dev,
        dtype=torch.float32,
    )
    e_R_ab = torch.stack([R_ab.detach().to(dev, dtype=torch.float32) for _, _, _, R_ab, _, _ in edges], dim=0)
    e_t_ab = torch.stack([t_ab.detach().to(dev, dtype=torch.float32) for _, _, _, _, t_ab, _ in edges], dim=0)
    e_w = torch.tensor([max(0.1, float(weight)) for *_, weight in edges], device=dev, dtype=torch.float32)
    e_t_scale = e_t_ab.norm(dim=-1).clamp_min(1.0).unsqueeze(-1)

    opt = torch.optim.Adam(opt_params, lr=lr)
    for _ in range(max(1, steps)):
        opt.zero_grad(set_to_none=True)
        ls_eff = torch.where(anchor_mask, anchor_zero_s, log_s_param)
        rot_eff = torch.where(anchor_mask.unsqueeze(-1), anchor_zero_3, rot_param)
        t_eff = torch.where(anchor_mask.unsqueeze(-1), anchor_zero_3, t_param)

        R_all = rodrigues_to_mat(rot_eff)
        Ra = R_all[e_a]
        Rb = R_all[e_b]
        Ra_t = Ra.transpose(-1, -2)
        R_pred = torch.bmm(Ra_t, Rb)

        sa = torch.exp(ls_eff[e_a].clamp(-6.0, 6.0)).unsqueeze(-1)
        t_diff = (t_eff[e_b] - t_eff[e_a]).unsqueeze(-1)
        t_pred = torch.bmm(Ra_t, t_diff).squeeze(-1) / sa
        ls_pred = ls_eff[e_b] - ls_eff[e_a]

        err_r = (R_pred - e_R_ab).square().sum(dim=(-2, -1))
        err_s = (ls_pred - e_l_ab).square()
        err_t = ((t_pred - e_t_ab) / e_t_scale).square().sum(dim=-1)
        e_tot = err_r + err_s + err_t
        loss = (e_w * F.huber_loss(e_tot, torch.zeros_like(e_tot), reduction="none", delta=0.1)).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(opt_params, 2.0)
        opt.step()

    with torch.no_grad():
        ls_fin = torch.where(anchor_mask, anchor_zero_s, log_s_param)
        rot_fin = torch.where(anchor_mask.unsqueeze(-1), anchor_zero_3, rot_param)
        t_fin = torch.where(anchor_mask.unsqueeze(-1), anchor_zero_3, t_param)
        scales_fin = torch.exp(ls_fin.clamp(-6.0, 6.0)).cpu().tolist()
        R_fin = rodrigues_to_mat(rot_fin).detach()
        out: list[tuple[float, Tensor, Tensor]] = []
        for w in range(num_worlds):
            if w == anchor_world:
                out.append((1.0, eye3.clone(), zero3.clone()))
            else:
                out.append((float(scales_fin[w]), R_fin[w].clone(), t_fin[w].detach().clone()))
    return out


@torch.no_grad()
def rigid_pose_flow_correlation(
    render_rgb: Tensor,
    target_rgb: Tensor,
    depth: Tensor,
    alpha: Tensor,
    K: Tensor,
) -> tuple[float, float]:
    """Estimate fraction of photometric residual explained by an infinitesimal 6-DoF rigid camera motion."""
    mask = (alpha > 0.3) & (depth > 0.05) & torch.isfinite(depth)
    if int(mask.sum().item()) < 64:
        return 0.0, 0.0

    # Spatial derivatives of rendered image: [H, W, 3]
    ix = torch.zeros_like(render_rgb)
    iy = torch.zeros_like(render_rgb)
    ix[:, 1:-1] = 0.5 * (render_rgb[:, 2:] - render_rgb[:, :-2])
    iy[1:-1, :] = 0.5 * (render_rgb[2:, :] - render_rgb[:-2, :])
    res = target_rgb - render_rgb  # [H, W, 3]

    ys_all, xs_all = mask.nonzero(as_tuple=True)
    # Focus on gradient-bearing pixels so flat regions don't dilute rigid-flow correlation
    grad_mag = ix[ys_all, xs_all].abs().mean(dim=-1) + iy[ys_all, xs_all].abs().mean(dim=-1)
    keep = (grad_mag >= grad_mag.median()) & (grad_mag > 1e-4)
    if int(keep.sum().item()) >= 64:
        ys, xs = ys_all[keep], xs_all[keep]
    else:
        ys, xs = ys_all, xs_all

    # Sample up to 2048 pixels for fast 6x6 Gauss-Newton check
    if len(ys) > 2048:
        step = max(1, len(ys) // 2048)
        ys, xs = ys[::step], xs[::step]

    z = depth[ys, xs].clamp_min(0.05)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    xn = (xs.float() - cx) / fx
    yn = (ys.float() - cy) / fy

    # Camera-frame interaction matrix d(u,v)/d(xi_cam) for dxi = [wx, wy, wz, vx, vy, vz]
    du_dxi = torch.stack(
        (
            -fx * xn * yn,
            fx * (1.0 + xn * xn),
            -fx * yn,
            fx / z,
            torch.zeros_like(z),
            -fx * xn / z,
        ),
        dim=-1,
    )  # [P, 6]
    dv_dxi = torch.stack(
        (
            -fy * (1.0 + yn * yn),
            fy * xn * yn,
            fy * xn,
            torch.zeros_like(z),
            fy / z,
            -fy * yn / z,
        ),
        dim=-1,
    )  # [P, 6]

    gx = ix[ys, xs]  # [P, 3]
    gy = iy[ys, xs]  # [P, 3]
    r_p = res[ys, xs].reshape(-1)  # [3P]
    # J_color = gx * du_dxi + gy * dv_dxi -> [P, 3, 6] -> [3P, 6]
    J = (gx.unsqueeze(-1) * du_dxi.unsqueeze(1) + gy.unsqueeze(-1) * dv_dxi.unsqueeze(1)).reshape(-1, 6)
    r_norm_sq = float(r_p.square().sum().item())
    if r_norm_sq < 1e-8:
        return 0.0, 0.0

    JtJ = J.t() @ J + 1e-4 * torch.eye(6, device=J.device, dtype=J.dtype)
    Jtr = J.t() @ r_p
    dxi = torch.linalg.solve(JtJ, Jtr)
    pred = J @ dxi
    explained = float(pred.square().sum().item())
    r2 = max(0.0, min(1.0, explained / (r_norm_sq + 1e-8)))
    return r2, float(dxi.norm().item())
