"""Camera pose loading, upright scene-frame estimation, and SE(3) orbit/loop trajectory utilities."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch


_SQRT2 = math.sqrt(2.0)


def _normalize(v: np.ndarray, fallback: tuple[float, float, float] = (0.0, 1.0, 0.0)) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-12 or not np.isfinite(n):
        arr = np.array(fallback, dtype=np.float64)
        return arr / max(1e-12, float(np.linalg.norm(arr)))
    return (v / n).astype(np.float64)


def _rotmat_to_wxyz(R: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to unit quaternion [w, x, y, z]."""
    m00, m01, m02 = float(R[0, 0]), float(R[0, 1]), float(R[0, 2])
    m10, m11, m12 = float(R[1, 0]), float(R[1, 1]), float(R[1, 2])
    m20, m21, m22 = float(R[2, 0]), float(R[2, 1]), float(R[2, 2])
    tr = m00 + m11 + m22
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (m21 - m12) / s
        y = (m02 - m20) / s
        z = (m10 - m01) / s
    elif m00 > m11 and m00 > m22:
        s = math.sqrt(max(1e-12, 1.0 + m00 - m11 - m22)) * 2.0
        w = (m21 - m12) / s
        x = 0.25 * s
        y = (m01 + m10) / s
        z = (m02 + m20) / s
    elif m11 > m22:
        s = math.sqrt(max(1e-12, 1.0 + m11 - m00 - m22)) * 2.0
        w = (m02 - m20) / s
        x = (m01 + m10) / s
        y = 0.25 * s
        z = (m12 + m21) / s
    else:
        s = math.sqrt(max(1e-12, 1.0 + m22 - m00 - m11)) * 2.0
        w = (m10 - m01) / s
        x = (m02 + m20) / s
        y = (m12 + m21) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    return q / max(1e-12, float(np.linalg.norm(q)))


def _wxyz_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Convert unit quaternion [w, x, y, z] to 3x3 rotation matrix."""
    qn = q / max(1e-12, float(np.linalg.norm(q)))
    w, x, y, z = float(qn[0]), float(qn[1]), float(qn[2]), float(qn[3])
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _slerp_wxyz(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    qa = q0 / max(1e-12, float(np.linalg.norm(q0)))
    qb = q1 / max(1e-12, float(np.linalg.norm(q1)))
    dot = float(np.dot(qa, qb))
    if dot < 0.0:
        qb = -qb
        dot = -dot
    if dot > 0.9995:
        out = qa + t * (qb - qa)
        return out / max(1e-12, float(np.linalg.norm(out)))
    dot = min(1.0, max(-1.0, dot))
    theta0 = math.acos(dot)
    theta = theta0 * t
    sin0 = math.sin(theta0)
    s1 = math.sin(theta) / sin0
    s0 = math.cos(theta) - dot * s1
    out = s0 * qa + s1 * qb
    return out / max(1e-12, float(np.linalg.norm(out)))


def _orthogonalize_rotmat(R_in: np.ndarray) -> np.ndarray:
    """Project a 3x3 matrix to SO(3) via torch.linalg.svd (avoids Windows MKL/Torch OpenMP conflict)."""
    t_r = torch.from_numpy(np.asarray(R_in, dtype=np.float64))
    u, _, vh = torch.linalg.svd(t_r)
    R_t = u @ vh
    if float(torch.linalg.det(R_t).item()) < 0.0:
        u[:, 2] *= -1.0
        R_t = u @ vh
    return R_t.numpy()


def _det3x3(R_in: np.ndarray) -> float:
    return float(torch.linalg.det(torch.from_numpy(np.asarray(R_in, dtype=np.float64))).item())


def load_transforms_json(path: str | Path) -> dict:
    """Load OpenCV c2w camera poses and intrinsics exported by save_transforms_json."""
    tf_path = Path(path)
    obj = json.loads(tf_path.read_text(encoding="utf-8"))
    w = int(obj.get("w", 1200))
    h = int(obj.get("h", 800))
    fl_x = float(obj.get("fl_x", max(w, h) * 0.9))
    fl_y = float(obj.get("fl_y", fl_x))
    cx = float(obj.get("cx", 0.5 * w))
    cy = float(obj.get("cy", 0.5 * h))

    frames = []
    c2w_list: list[np.ndarray] = []
    for idx, fr in enumerate(obj.get("frames", [])):
        mat = np.asarray(fr["transform_matrix"], dtype=np.float64)
        if mat.shape != (4, 4):
            continue
        R = _orthogonalize_rotmat(mat[:3, :3])
        mat_orth = np.eye(4, dtype=np.float64)
        mat_orth[:3, :3] = R
        mat_orth[:3, 3] = mat[:3, 3]
        c2w_list.append(mat_orth)
        frames.append(
            {
                "file_path": str(fr.get("file_path", f"view_{idx:04d}")),
                "view_index": int(fr.get("view_index", idx)),
                "c2w": mat_orth,
            }
        )

    K = np.array([[fl_x, 0.0, cx], [0.0, fl_y, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    return {
        "w": w,
        "h": h,
        "fl_x": fl_x,
        "fl_y": fl_y,
        "cx": cx,
        "cy": cy,
        "K": K,
        "frames": frames,
        "c2w_list": c2w_list,
    }


def make_opencv_lookat_c2w(pos: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    """Build right-handed OpenCV camera-to-world 4x4 (+X right, +Y down, +Z forward)."""
    pos_f = np.asarray(pos, dtype=np.float64).reshape(3)
    tgt_f = np.asarray(target, dtype=np.float64).reshape(3)
    z_cam = _normalize(tgt_f - pos_f, fallback=(0.0, 0.0, 1.0))

    up_n = _normalize(np.asarray(up, dtype=np.float64).reshape(3), fallback=(0.0, -1.0, 0.0))
    if abs(float(np.dot(z_cam, up_n))) > 0.99:
        up_n = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(z_cam[0]) < 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float64)

    x_cam = _normalize(np.cross(z_cam, up_n), fallback=(1.0, 0.0, 0.0))
    y_cam = _normalize(np.cross(z_cam, x_cam), fallback=(0.0, 1.0, 0.0))
    R = np.stack((x_cam, y_cam, z_cam), axis=1)
    if _det3x3(R) < 0.0:
        x_cam = -x_cam
        R = np.stack((x_cam, y_cam, z_cam), axis=1)

    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, :3] = R
    c2w[:3, 3] = pos_f
    return c2w


def compute_scene_frame(means_np: np.ndarray, c2w_list: list[np.ndarray] | None) -> dict:
    """Estimate upright world direction, look-at scene center, and initial view pose."""
    pts = np.asarray(means_np, dtype=np.float64).reshape(-1, 3)
    if len(pts) > 0:
        p10 = np.percentile(pts, 10, axis=0)
        p90 = np.percentile(pts, 90, axis=0)
        pt_med = np.median(pts, axis=0)
    else:
        p10 = np.full(3, -1.0, dtype=np.float64)
        p90 = np.full(3, 1.0, dtype=np.float64)
        pt_med = np.zeros(3, dtype=np.float64)

    if c2w_list:
        mats = np.stack(c2w_list, axis=0)
        cam_pos = mats[:, :3, 3]
        cam_dir = mats[:, :3, 2]
        # OpenCV camera +Y points DOWN, so handheld world up is -mean(R[:, 1]).
        # For aerial nadir/oblique drone flights where cameras look down from a flight plane,
        # -mean(R[:, 1]) cancels across flight/oblique directions; detect the flight-plane normal instead!
        up_cam_y_raw = -mats[:, :3, 1].mean(axis=0)
        coh_y = float(np.linalg.norm(up_cam_y_raw))
        neg_fwd_raw = -cam_dir.mean(axis=0)
        coh_z = float(np.linalg.norm(neg_fwd_raw))
        is_aerial = False
        up = _normalize(up_cam_y_raw, fallback=(0.0, -1.0, 0.0))

        if len(mats) >= 6 and coh_y < 0.72 and coh_z > 0.60:
            neg_fwd_u = neg_fwd_raw / max(1e-12, coh_z)
            c_centered = cam_pos - cam_pos.mean(axis=0, keepdims=True)
            _, s_vals, vh_c = torch.linalg.svd(torch.from_numpy(c_centered), full_matrices=False)
            sv = s_vals.numpy()
            if len(sv) >= 3 and sv[1] > 1e-8 and (sv[2] / sv[1]) < 0.20:
                n_plane = _normalize(vh_c[2].numpy(), fallback=tuple(neg_fwd_u.tolist()))
                if abs(float(np.dot(n_plane, neg_fwd_u))) > 0.65:
                    # Orient normal from terrain toward cameras (sky-up)
                    ref_vec = (cam_pos.mean(axis=0) - pt_med) if len(pts) >= 10 else neg_fwd_u
                    if float(np.dot(n_plane, ref_vec)) < 0.0:
                        n_plane = -n_plane
                    up = n_plane
                    is_aerial = True
            if not is_aerial:
                ref_vec = (cam_pos.mean(axis=0) - pt_med) if len(pts) >= 10 else neg_fwd_u
                up = neg_fwd_u if float(np.dot(neg_fwd_u, ref_vec)) >= 0.0 else -neg_fwd_u
                is_aerial = True

        A = np.eye(3, dtype=np.float64) * (1e-2 * float(len(mats)))
        b = pt_med * (1e-2 * float(len(mats)))
        for p_i, d_i in zip(cam_pos, cam_dir):
            d_u = _normalize(d_i, fallback=(0.0, 0.0, 1.0))
            P_i = np.eye(3, dtype=np.float64) - np.outer(d_u, d_u)
            A += P_i
            b += np.sum(P_i * p_i[None, :], axis=1)
        try:
            ray_center = torch.linalg.solve(torch.from_numpy(A), torch.from_numpy(b)).numpy()
        except Exception:
            ray_center = pt_med

        in_front = float(np.mean(np.sum((ray_center[None, :] - cam_pos) * cam_dir, axis=1)))
        if len(pts) >= 10:
            center = np.clip(ray_center, p10, p90) if (np.all(np.isfinite(ray_center)) and in_front > 0.0) else pt_med
        else:
            center = ray_center if (np.all(np.isfinite(ray_center)) and in_front > 0.0) else pt_med
        init_c2w = mats[0]
        init_pos = init_c2w[:3, 3].copy()
        return {
            "up": up,
            "center": center,
            "init_pos": init_pos,
            "init_look_at": center.copy(),
            "init_c2w": init_c2w,
            "is_aerial": is_aerial,
        }

    up = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    center = pt_med
    med_dist = float(np.median(np.linalg.norm(pts - center[None, :], axis=1))) if len(pts) > 0 else 1.0
    radius = max(1.0, 2.5 * med_dist)
    init_pos = center + np.array([0.0, 0.0, -radius], dtype=np.float64)
    init_c2w = make_opencv_lookat_c2w(init_pos, center, up)
    return {
        "up": up,
        "center": center,
        "init_pos": init_pos,
        "init_look_at": center.copy(),
        "init_c2w": init_c2w,
    }


def _orthonormal_plane_basis(up: np.ndarray, ref_vec: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Build right-handed horizontal plane basis (e1, e2) orthogonal to unit `up`."""
    u = _normalize(up, fallback=(0.0, -1.0, 0.0))
    if ref_vec is not None:
        proj = ref_vec - float(np.dot(ref_vec, u)) * u
        if float(np.linalg.norm(proj)) > 1e-4:
            e1 = _normalize(proj)
            e2 = _normalize(np.cross(u, e1))
            return e1, e2
    fallback = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(u[0]) < 0.9 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
    e1 = _normalize(np.cross(fallback, u))
    e2 = _normalize(np.cross(u, e1))
    return e1, e2


def fit_orbit_trajectory(
    c2w_list: list[np.ndarray] | None,
    means_np: np.ndarray,
    num_frames: int = 240,
) -> list[np.ndarray]:
    """Fit a smooth 360-degree elliptical orbit around the scene center based on training cameras."""
    n_f = max(1, int(num_frames))
    frame = compute_scene_frame(means_np, c2w_list)
    up = frame["up"]
    center = frame["center"]

    if c2w_list:
        cam_pos = np.stack([m[:3, 3] for m in c2w_list], axis=0)
        rel = cam_pos - center[None, :]
        e1, e2 = _orthonormal_plane_basis(up, rel[0])
        u_c = np.sum(rel * e1[None, :], axis=1)
        v_c = np.sum(rel * e2[None, :], axis=1)
        h_c = np.sum(rel * up[None, :], axis=1)
        r_horiz = np.hypot(u_c, v_c)
        r_med = max(0.3, float(np.median(r_horiz)))
        rx = float(np.clip(max(0.3, float(np.median(np.abs(u_c))) * _SQRT2), 0.5 * r_med, 1.5 * r_med))
        rz = float(np.clip(max(0.3, float(np.median(np.abs(v_c))) * _SQRT2), 0.5 * r_med, 1.5 * r_med))
        h_mean = float(np.median(h_c))
        h_amp = 0.08 * r_med
    else:
        e1, e2 = _orthonormal_plane_basis(up, None)
        pts = np.asarray(means_np, dtype=np.float64).reshape(-1, 3)
        med_dist = float(np.median(np.linalg.norm(pts - center[None, :], axis=1))) if len(pts) > 0 else 1.0
        r_med = max(1.0, 2.5 * med_dist)
        rx = r_med
        rz = r_med
        h_mean = 0.15 * r_med
        h_amp = 0.08 * r_med

    poses: list[np.ndarray] = []
    for i in range(n_f):
        theta = (2.0 * math.pi * float(i)) / float(n_f)
        pos = (
            center
            + (rx * math.cos(theta)) * e1
            + (rz * math.sin(theta)) * e2
            + (h_mean + h_amp * math.sin(2.0 * theta)) * up
        )
        poses.append(make_opencv_lookat_c2w(pos, center, up))
    return poses


def interpolate_camera_loop(
    c2w_list: list[np.ndarray],
    num_frames: int = 240,
    means_np: np.ndarray | None = None,
) -> list[np.ndarray]:
    """Interpolate a smooth closed SE(3) loop through calibrated training camera poses."""
    n_f = max(1, int(num_frames))
    if not c2w_list or len(c2w_list) <= 1:
        pts = means_np if means_np is not None else np.zeros((1, 3), dtype=np.float64)
        return fit_orbit_trajectory(c2w_list, pts, num_frames=n_f)

    mats = [np.asarray(m, dtype=np.float64) for m in c2w_list]
    pts_fallback = means_np if means_np is not None else np.zeros((1, 3), dtype=np.float64)
    frame = compute_scene_frame(pts_fallback, mats)
    center = frame["center"]
    up = frame["up"]
    pos_all = np.stack([m[:3, 3] for m in mats], axis=0)
    e1, e2 = _orthonormal_plane_basis(up, pos_all[0] - center)
    rel = pos_all - center[None, :]
    ang = np.arctan2(np.sum(rel * e2[None, :], axis=1), np.sum(rel * e1[None, :], axis=1))
    ang_sorted = np.sort(ang)
    max_gap = float(np.max(np.diff(np.concatenate((ang_sorted, [ang_sorted[0] + 2.0 * math.pi])))))
    if (2.0 * math.pi - max_gap) > math.pi:
        order = np.argsort(ang, kind="stable")
        mats = [mats[int(idx)] for idx in order]

    m_ctrl = len(mats)
    p_ctrl = np.stack([m[:3, 3] for m in mats], axis=0)
    q_ctrl = np.stack([_rotmat_to_wxyz(m[:3, :3]) for m in mats], axis=0)
    for i in range(1, m_ctrl):
        if float(np.dot(q_ctrl[i - 1], q_ctrl[i])) < 0.0:
            q_ctrl[i] = -q_ctrl[i]

    poses: list[np.ndarray] = []
    for k in range(n_f):
        u_glob = (float(k) / float(n_f)) * float(m_ctrl)
        i1 = int(math.floor(u_glob)) % m_ctrl
        t = u_glob - math.floor(u_glob)
        i0 = (i1 - 1) % m_ctrl
        i2 = (i1 + 1) % m_ctrl
        i3 = (i1 + 2) % m_ctrl

        t2 = t * t
        t3 = t2 * t
        pos = 0.5 * (
            (2.0 * p_ctrl[i1])
            + (-p_ctrl[i0] + p_ctrl[i2]) * t
            + (2.0 * p_ctrl[i0] - 5.0 * p_ctrl[i1] + 4.0 * p_ctrl[i2] - p_ctrl[i3]) * t2
            + (-p_ctrl[i0] + 3.0 * p_ctrl[i1] - 3.0 * p_ctrl[i2] + p_ctrl[i3]) * t3
        )
        q_out = _slerp_wxyz(q_ctrl[i1], q_ctrl[i2], t)
        R_orth = _orthogonalize_rotmat(_wxyz_to_rotmat(q_out))
        mat_out = np.eye(4, dtype=np.float64)
        mat_out[:3, :3] = R_orth
        mat_out[:3, 3] = pos
        poses.append(mat_out)
    return poses
