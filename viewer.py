"""Cloud interactive 3DGS viewer (viser + nerfview), orbit video renderer, and VRAM safety guard."""
import atexit
from datetime import datetime
import gc
import inspect
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import socket
import subprocess
import threading
import time
from typing import Any
import urllib.request

import numpy as np
from PIL import Image
import torch
from torch import Tensor

from .field.ply_io import inspect_compressed_ply_header, load_any_ply, _read_ply_header
from .train.renderer import render_gaussians


_CLOUDFLARED_LINUX_URLS = {
    "x86_64": "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64",
    "amd64": "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64",
    "aarch64": "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-arm64",
    "arm64": "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-arm64",
}

_SQRT2 = math.sqrt(2.0)

_BG_MAP = {
    "black": (0.0, 0.0, 0.0),
    "white": (1.0, 1.0, 1.0),
    "gray": (0.2, 0.2, 0.22),
}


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
        # OpenCV camera +Y points DOWN, so world up is -mean(R[:, 1])
        up = _normalize(-mats[:, :3, 1].mean(axis=0), fallback=(0.0, -1.0, 0.0))
        cam_pos = mats[:, :3, 3]
        cam_dir = mats[:, :3, 2]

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
    # Sort azimuthally when cameras loop around scene so shuffled/unordered sequences trace cleanly
    ang_sorted = np.sort(ang)
    max_gap = float(np.max(np.diff(np.concatenate((ang_sorted, [ang_sorted[0] + 2.0 * math.pi])))))
    if (2.0 * math.pi - max_gap) > math.pi:
        order = np.argsort(ang, kind="stable")
        mats = [mats[int(idx)] for idx in order]

    m_ctrl = len(mats)
    p_ctrl = np.stack([m[:3, 3] for m in mats], axis=0)
    q_ctrl = np.stack([_rotmat_to_wxyz(m[:3, :3]) for m in mats], axis=0)
    # Align hemisphere between adjacent quaternions around the loop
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

        # Catmull-Rom position interpolation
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


def _infer_ply_vertex_count(path: Path) -> int | None:
    try:
        meta = inspect_compressed_ply_header(path)
        if meta["is_compressed"]:
            return int(meta["num_vertices"])
        n, _, _ = _read_ply_header(path)
        return int(n)
    except Exception:
        return None


def check_viewer_vram_guard(
    ply_path: str | Path,
    device: torch.device,
    *,
    max_splats: int = 0,
    total_splats: int | None = None,
    multiplier: float = 2.5,
) -> dict:
    """Abort safely before allocating GPU memory when free VRAM cannot safely hold 2.5x PLY size."""
    p = Path(ply_path)
    if device.type != "cuda":
        return {"checked": False, "device": str(device)}

    cuda_idx = device.index if device.index is not None else torch.cuda.current_device()
    free_bytes, total_bytes = torch.cuda.mem_get_info(cuda_idx)
    ply_bytes = int(p.stat().st_size)
    tot_n = total_splats if total_splats is not None else _infer_ply_vertex_count(p)
    eff_bytes = float(ply_bytes)
    if max_splats > 0 and tot_n is not None and tot_n > 0 and max_splats < tot_n:
        eff_bytes = float(ply_bytes) * (float(max_splats) / float(tot_n))

    required_bytes = int(eff_bytes * float(multiplier))
    free_gb = free_bytes / (1024.0 ** 3)
    ply_gb = ply_bytes / (1024.0 ** 3)
    req_gb = required_bytes / (1024.0 ** 3)

    if free_bytes < required_bytes:
        msg = (
            f"VRAM safety guard blocked viewer/renderer load for {p.name}: "
            f"free CUDA memory {free_gb:.2f} GB < required {multiplier:.1f}x working set "
            f"{req_gb:.2f} GB (PLY={ply_gb:.2f} GB, total GPU={total_bytes / (1024.0 ** 3):.2f} GB). "
        )
        if tot_n and tot_n > 0 and ply_bytes > 0:
            safe_ratio = max(0.05, float(free_bytes) / (float(ply_bytes) * float(multiplier) * 1.1))
            suggest_n = max(10_000, int(tot_n * safe_ratio))
            msg += f"Wait for active training to finish OR retry with --max-splats {suggest_n}."
        else:
            msg += "Wait for active training to finish OR pass --max-splats to subsample."
        raise RuntimeError(msg)

    return {
        "checked": True,
        "free_mb": round(free_bytes / (1024.0 * 1024.0), 2),
        "required_mb": round(required_bytes / (1024.0 * 1024.0), 2),
        "ply_mb": round(ply_bytes / (1024.0 * 1024.0), 2),
    }


def _ply_sh_coeffs_from_dict(ply_data: dict) -> Tensor:
    sh_dc = ply_data["sh_dc"]
    if sh_dc.dim() == 2:
        sh_dc = sh_dc.unsqueeze(1)
    sh_rest = ply_data["sh_rest"]
    if sh_rest.numel() > 0:
        if sh_rest.dim() == 2:
            sh_rest = sh_rest.view(ply_data["means"].size(0), -1, 3)
        return torch.cat((sh_dc, sh_rest), dim=1)
    return sh_dc


def _sh_degree_from_coeffs(k_total: int) -> int:
    if k_total >= 16:
        return 3
    if k_total >= 9:
        return 2
    if k_total >= 4:
        return 1
    return 0


def _prepare_resident_splats(ply_path: str | Path, device: torch.device, max_splats: int = 0) -> dict:
    """Guard VRAM, load PLY once on CPU, optionally opacity-subsample, and pin contiguous scene tensors."""
    p = Path(ply_path)
    tot_n = _infer_ply_vertex_count(p)
    vram_info = check_viewer_vram_guard(p, device, max_splats=max_splats, total_splats=tot_n)

    data = load_any_ply(p, device=None)
    n_raw = int(data["means"].size(0))
    if max_splats > 0 and n_raw > max_splats:
        op_scores = torch.sigmoid(data["opacity_logits"].reshape(-1))
        top_idx = torch.topk(op_scores, k=int(max_splats), largest=True, sorted=False).indices
        data = {
            k: (v[top_idx] if isinstance(v, Tensor) and v.size(0) == n_raw else v)
            for k, v in data.items()
        }

    stride_m = max(1, int(data["means"].size(0)) // 200_000)
    means_cpu = data.pop("means")
    means_np = means_cpu[::stride_m].detach().cpu().numpy().astype(np.float64)
    means_g = means_cpu.float().contiguous().to(device)
    del means_cpu

    quats_raw = data.pop("quats").float()
    quats_g = (quats_raw / torch.sqrt((quats_raw * quats_raw).sum(dim=-1, keepdim=True) + 1e-12)).contiguous().to(device)
    del quats_raw

    log_scales_g = data.pop("log_scales").float().contiguous().to(device)
    opacity_logits_g = data.pop("opacity_logits").float().contiguous().to(device)

    sh_dc = data.pop("sh_dc")
    if sh_dc.dim() == 2:
        sh_dc = sh_dc.unsqueeze(1)
    sh_rest = data.pop("sh_rest")
    if sh_rest.numel() > 0:
        if sh_rest.dim() == 2:
            sh_rest = sh_rest.view(int(means_g.size(0)), -1, 3)
        sh_coeffs = torch.cat((sh_dc.to(device=device, dtype=torch.float32), sh_rest.to(device=device, dtype=torch.float32)), dim=1).contiguous()
    else:
        sh_coeffs = sh_dc.to(device=device, dtype=torch.float32).contiguous()
    del sh_dc, sh_rest, data
    gc.collect()

    # Auto-detect 2DGS thin surfels vs 3DGS ellipsoids (checks sibling report.json first, then physical flatness s_z/min(s_x,s_y))
    detected_mode = "3dgs"
    rep_p = Path(ply_path).parent / "report.json"
    if rep_p.is_file():
        try:
            rep_d = json.loads(rep_p.read_text(encoding="utf-8"))
            sm_rep = str((rep_d.get("config") or {}).get("surface_mode", "")).lower()
            if sm_rep in ("2dgs", "3dgs"):
                detected_mode = sm_rep
        except Exception:
            pass
    if detected_mode != "2dgs" and log_scales_g.size(0) > 0:
        with torch.no_grad():
            step_s = max(1, int(log_scales_g.size(0)) // 16384)
            ls_sub = log_scales_g[::step_s]
            ratio_z = torch.exp((ls_sub[:, 2] - torch.minimum(ls_sub[:, 0], ls_sub[:, 1])).clamp(-12.0, 6.0))
            if float(ratio_z.median().item()) < 0.08:
                detected_mode = "2dgs"

    return {
        "means": means_g,
        "quats": quats_g,
        "log_scales": log_scales_g,
        "opacity_logits": opacity_logits_g,
        "sh_coeffs": sh_coeffs,
        "means_np": means_np,
        "num_gaussians": int(means_g.size(0)),
        "total_ply_gaussians": int(n_raw),
        "max_sh_degree": _sh_degree_from_coeffs(int(sh_coeffs.size(1))),
        "surface_mode": detected_mode,
        "device": device,
        "vram_guard": vram_info,
    }


_TURBO_STOPS = np.array(
    [
        [0.18995, 0.07176, 0.23217],
        [0.15836, 0.73517, 0.92356],
        [0.47750, 0.94625, 0.50620],
        [0.98574, 0.72805, 0.22060],
        [0.88103, 0.25120, 0.03695],
        [0.47960, 0.01583, 0.01055],
    ],
    dtype=np.float32,
)


def _colorize_depth(depth_hw: np.ndarray, alpha_hw: np.ndarray) -> np.ndarray:
    valid = (alpha_hw > 0.05) & np.isfinite(depth_hw)
    if not np.any(valid):
        return np.zeros((depth_hw.shape[0], depth_hw.shape[1], 3), dtype=np.uint8)
    d_eff = np.where(valid, depth_hw / np.maximum(alpha_hw, 1e-4), 0.0)
    vals = d_eff[valid]
    lo = float(np.percentile(vals, 2.0))
    hi = float(np.percentile(vals, 98.0))
    span = max(1e-5, hi - lo)
    t = np.clip((d_eff - lo) / span, 0.0, 1.0).astype(np.float32)

    scaled = t * float(len(_TURBO_STOPS) - 1)
    idx0 = np.clip(np.floor(scaled).astype(np.int32), 0, len(_TURBO_STOPS) - 2)
    frac = (scaled - idx0)[..., None]
    rgb = _TURBO_STOPS[idx0] * (1.0 - frac) + _TURBO_STOPS[idx0 + 1] * frac
    rgb[~valid] = np.array([0.08, 0.08, 0.09], dtype=np.float32)
    return np.clip(np.rint(rgb * 255.0), 0.0, 255.0).astype(np.uint8)


def _render_single_frame(
    scene: dict,
    c2w: np.ndarray,
    K_np: np.ndarray,
    width: int,
    height: int,
    *,
    render_mode: str = "RGB",
    sh_degree: int = 3,
    bg_rgb: tuple[float, float, float] = (0.0, 0.0, 0.0),
    backend: str = "auto",
    surface_mode: str | None = None,
) -> np.ndarray:
    """Render one view into [H, W, 3] uint8 under torch.inference_mode()."""
    dev = scene["device"]
    c2w_64 = np.eye(4, dtype=np.float64)
    c2w_arr = np.asarray(c2w, dtype=np.float64)
    c2w_64[: c2w_arr.shape[0], : c2w_arr.shape[1]] = c2w_arr
    T_w2c = torch.linalg.inv(torch.from_numpy(c2w_64)).to(device=dev, dtype=torch.float32)
    K_t = torch.from_numpy(np.asarray(K_np, dtype=np.float32)).to(device=dev)
    bg_t = torch.tensor(bg_rgb, device=dev, dtype=torch.float32)
    eff_sh = min(int(sh_degree), int(scene["max_sh_degree"]))
    eff_surf = str(surface_mode or scene.get("surface_mode", "3dgs")).lower()

    with torch.inference_mode():
        out = render_gaussians(
            scene["means"],
            scene["quats"],
            scene["log_scales"],
            scene["opacity_logits"],
            scene["sh_coeffs"],
            T_w2c,
            K_t,
            int(width),
            int(height),
            sh_degree=max(0, eff_sh),
            bg_color=bg_t,
            need_depth=(render_mode.upper() == "DEPTH"),
            backend=backend,
            surface_mode=eff_surf,
            packed=(eff_surf != "2dgs"),
            antialiased=True,
        )
        mode_u = render_mode.upper()
        if mode_u == "DEPTH":
            d_np = out.depth.detach().cpu().numpy()
            a_np = out.alpha.detach().cpu().numpy()
            return _colorize_depth(d_np, a_np)
        if mode_u == "ALPHA":
            a_np = out.alpha.clamp(0.0, 1.0).detach().cpu().numpy()
            u8 = np.clip(np.rint(a_np * 255.0), 0.0, 255.0).astype(np.uint8)
            return np.repeat(u8[..., None], 3, axis=-1)
        rgb_np = out.rgb.clamp(0.0, 1.0).detach().cpu().numpy()
        return np.clip(np.rint(rgb_np * 255.0), 0.0, 255.0).astype(np.uint8)


def _find_ffmpeg_exe() -> str | None:
    sys_ff = shutil.which("ffmpeg")
    if sys_ff:
        return sys_ff
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).is_file():
            return str(exe)
    except Exception:
        pass
    return None


def render_orbit_video(
    ply_path: str | Path,
    transforms_path: str | Path | None,
    out_mp4: str | Path,
    *,
    width: int = 1200,
    height: int = 800,
    fps: int = 30,
    frames: int = 240,
    path_mode: str = "orbit",
    device: str = "auto",
    backend: str = "auto",
    sh_degree: int = -1,
    bg: str = "black",
) -> dict:
    """Render a smooth 360-degree orbit or SE(3) loop inspection MP4 directly on cloud/target device."""
    t0 = time.perf_counter()
    if device == "cpu":
        dev = torch.device("cpu")
    elif device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested for render-orbit but torch.cuda.is_available() is False")
        dev = torch.device("cuda")
    else:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    w_even = max(16, int(width) - (int(width) % 2))
    h_even = max(16, int(height) - (int(height) % 2))
    n_frames = max(1, int(frames))
    fps_i = max(1, int(fps))

    scene = _prepare_resident_splats(ply_path, dev, max_splats=0)
    tf_info = load_transforms_json(transforms_path) if (transforms_path and Path(transforms_path).is_file()) else None
    c2w_list = tf_info["c2w_list"] if tf_info else None

    if path_mode == "camera_loop" and c2w_list and len(c2w_list) >= 2:
        traj = interpolate_camera_loop(c2w_list, num_frames=n_frames, means_np=scene["means_np"])
    else:
        traj = fit_orbit_trajectory(c2w_list, scene["means_np"], num_frames=n_frames)

    if tf_info:
        sx = float(w_even) / float(max(1, tf_info["w"]))
        sy = float(h_even) / float(max(1, tf_info["h"]))
        K_out = np.array(
            [
                [tf_info["fl_x"] * sx, 0.0, tf_info["cx"] * sx],
                [0.0, tf_info["fl_y"] * sy, tf_info["cy"] * sy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
    else:
        fl = 0.9 * float(max(w_even, h_even))
        K_out = np.array([[fl, 0.0, 0.5 * w_even], [0.0, fl, 0.5 * h_even], [0.0, 0.0, 1.0]], dtype=np.float64)

    eff_sh = scene["max_sh_degree"] if sh_degree < 0 else min(int(sh_degree), scene["max_sh_degree"])
    bg_rgb = _BG_MAP.get(bg.lower(), (0.0, 0.0, 0.0))

    out_path = Path(out_mp4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_exe = _find_ffmpeg_exe()

    if ffmpeg_exe:
        ff_cmd = [
            ffmpeg_exe,
            "-y",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-pix_fmt", "rgb24",
            "-s", f"{w_even}x{h_even}",
            "-r", str(fps_i),
            "-i", "-",
            "-an",
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-crf", "20",
            "-movflags", "+faststart",
            str(out_path),
        ]
        proc = subprocess.Popen(
            ff_cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        assert proc.stdin is not None
        try:
            for idx, c2w in enumerate(traj):
                frame_u8 = _render_single_frame(
                    scene,
                    c2w,
                    K_out,
                    w_even,
                    h_even,
                    render_mode="RGB",
                    sh_degree=eff_sh,
                    bg_rgb=bg_rgb,
                    backend=backend,
                )
                proc.stdin.write(np.ascontiguousarray(frame_u8).tobytes())
                if (idx + 1) % 30 == 0 or (idx + 1) == n_frames:
                    print(f"[Orbit] frame {idx + 1}/{n_frames}", flush=True)
        finally:
            proc.stdin.close()
        stderr_bytes = proc.stderr.read() if proc.stderr is not None else b""
        ret = proc.wait()
        if ret != 0:
            err_tail = stderr_bytes.decode("utf-8", errors="replace")[-600:]
            raise RuntimeError(f"ffmpeg exited with code {ret}: {err_tail}")
    else:
        try:
            import imageio.v2 as imageio
        except Exception as exc:
            raise RuntimeError("Neither ffmpeg nor imageio is available to encode orbit.mp4") from exc
        with imageio.get_writer(str(out_path), fps=fps_i, codec="libx264", quality=8) as writer:
            for idx, c2w in enumerate(traj):
                frame_u8 = _render_single_frame(
                    scene,
                    c2w,
                    K_out,
                    w_even,
                    h_even,
                    render_mode="RGB",
                    sh_degree=eff_sh,
                    bg_rgb=bg_rgb,
                    backend=backend,
                )
                writer.append_data(frame_u8)
                if (idx + 1) % 30 == 0 or (idx + 1) == n_frames:
                    print(f"[Orbit] frame {idx + 1}/{n_frames}", flush=True)

    elapsed_s = round(time.perf_counter() - t0, 2)
    size_mb = round(out_path.stat().st_size / (1024.0 * 1024.0), 3)
    return {
        "out_mp4": str(out_path.resolve()),
        "width": w_even,
        "height": h_even,
        "fps": fps_i,
        "frames": n_frames,
        "path_mode": path_mode,
        "size_mb": size_mb,
        "elapsed_s": elapsed_s,
    }


def _ensure_cloudflared_binary() -> str:
    in_path = shutil.which("cloudflared")
    if in_path:
        return in_path
    tmp_bin = Path("/tmp/cloudflared")
    if tmp_bin.is_file() and os.access(tmp_bin, os.X_OK):
        return str(tmp_bin)
    if platform.system().lower() != "linux":
        raise RuntimeError("cloudflared auto-download is supported on Linux; please install cloudflared in PATH")
    arch = platform.machine().lower()
    url = _CLOUDFLARED_LINUX_URLS.get(arch)
    if not url:
        raise RuntimeError(f"No preconfigured cloudflared binary URL for Linux arch={arch!r}")
    print(f"[Viewer] Downloading official cloudflared binary -> {tmp_bin} ...", flush=True)
    urllib.request.urlretrieve(url, str(tmp_bin))
    tmp_bin.chmod(0o755)
    return str(tmp_bin)


def _is_interactive_colab_notebook() -> bool:
    try:
        from IPython import get_ipython

        ip = get_ipython()
        return (ip is not None) and hasattr(ip, "kernel")
    except Exception:
        return False


def _start_share_tunnel(port: int, share: str, url_out_file: Path) -> tuple[str, subprocess.Popen | None]:
    mode = share.lower()
    if mode == "none":
        url = f"http://127.0.0.1:{port}"
        url_out_file.write_text(url + "\n", encoding="utf-8")
        return url, None

    if mode in ("colab", "auto"):
        if mode == "colab" or _is_interactive_colab_notebook():
            try:
                from google.colab import output as colab_output

                proxy_url = colab_output.eval_js(f"google.colab.kernel.proxyPort({port})")
                if proxy_url:
                    url = str(proxy_url).strip()
                    url_out_file.write_text(url + "\n", encoding="utf-8")
                    return url, None
            except Exception as exc:
                if mode == "colab":
                    raise RuntimeError(f"Colab proxyPort share requested but failed: {exc}") from exc

    cf_bin = _ensure_cloudflared_binary()
    proc = subprocess.Popen(
        [cf_bin, "tunnel", "--url", f"http://127.0.0.1:{port}", "--no-autoupdate"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    atexit.register(lambda p=proc: p.terminate() if p.poll() is None else None)

    found_url: list[str] = []
    recent_lines: list[str] = []
    ready_ev = threading.Event()

    def _reader() -> None:
        assert proc.stdout is not None
        pat = re.compile(r"https://[A-Za-z0-9-]+\.trycloudflare\.com")
        for line in proc.stdout:
            recent_lines.append(line.rstrip())
            if len(recent_lines) > 40:
                recent_lines.pop(0)
            m = pat.search(line)
            if m and not found_url:
                found_url.append(m.group(0))
                ready_ev.set()

    t = threading.Thread(target=_reader, daemon=True)
    t.start()
    ready_ev.wait(timeout=30.0)
    if not found_url:
        tail = "\n".join(recent_lines[-12:])
        if proc.poll() is not None:
            raise RuntimeError(f"cloudflared exited early (code={proc.returncode}):\n{tail}")
        raise RuntimeError(f"Timed out waiting for trycloudflare.com URL:\n{tail}")

    url = found_url[0]
    url_out_file.write_text(url + "\n", encoding="utf-8")
    return url, proc


def _extract_render_wh(second_arg: Any) -> tuple[int, int]:
    if isinstance(second_arg, (tuple, list)) and len(second_arg) >= 2:
        return max(16, int(second_arg[0])), max(16, int(second_arg[1]))
    if getattr(second_arg, "preview_render", False):
        w = int(getattr(second_arg, "render_width", 1280))
        h = int(getattr(second_arg, "render_height", 720))
    else:
        w = int(getattr(second_arg, "viewer_width", 1280))
        h = int(getattr(second_arg, "viewer_height", 720))
    return max(16, w), max(16, h)


def _apply_client_pose(client: Any, c2w: np.ndarray, look_dist: float) -> None:
    R = c2w[:3, :3]
    pos = c2w[:3, 3]
    look_at = pos + float(look_dist) * R[:, 2]
    wxyz = _rotmat_to_wxyz(R)
    up_vec = -R[:, 1]

    def _set() -> None:
        client.camera.position = pos
        client.camera.wxyz = wxyz
        client.camera.look_at = look_at
        if hasattr(client.camera, "up_direction"):
            client.camera.up_direction = up_vec

    if hasattr(client, "atomic"):
        with client.atomic():
            _set()
    else:
        _set()


def _pick_available_port(host: str, preferred_port: int, max_tries: int = 32) -> int:
    """Return `preferred_port` if bindable, otherwise step upward to the first free port."""
    bind_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    base = max(1, int(preferred_port))
    for offset in range(max(1, int(max_tries))):
        cand = base + offset
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((bind_host, cand))
                return cand
            except OSError:
                continue
    return base


def launch_cloud_viewer(
    ply_path: str | Path,
    *,
    transforms_path: str | Path | None = None,
    port: int = 8080,
    share: str = "auto",
    device: str = "cuda",
    max_splats: int = 0,
    idle_timeout: int = 1800,
    host: str = "0.0.0.0",
) -> None:
    """Launch an interactive GPU-rendered 3DGS viewer (viser + nerfview) with zero local PLY download."""
    try:
        import viser
        import nerfview
    except ImportError as exc:
        raise RuntimeError(
            "Interactive cloud viewer requires `viser` and `nerfview`. Install with: pip install -q viser nerfview splines"
        ) from exc

    if device == "cpu":
        dev = torch.device("cpu")
    elif device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested for viewer but torch.cuda.is_available() is False")
        dev = torch.device("cuda")
    else:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    p_ply = Path(ply_path).resolve()
    scene = _prepare_resident_splats(p_ply, dev, max_splats=int(max_splats))
    tf_info = load_transforms_json(transforms_path) if (transforms_path and Path(transforms_path).is_file()) else None
    c2w_list = tf_info["c2w_list"] if tf_info else None
    frame_info = compute_scene_frame(scene["means_np"], c2w_list)

    up_vec = frame_info["up"]
    scene_center = frame_info["center"]
    init_c2w = frame_info["init_c2w"]
    init_look_dist = max(0.5, float(np.linalg.norm(scene_center - init_c2w[:3, 3])))

    actual_port = _pick_available_port(host, int(port))
    if actual_port != int(port):
        print(f"[Viewer] Port {int(port)} already in use; switched to available port {actual_port}.", flush=True)

    server = viser.ViserServer(host=host, port=actual_port)
    server.scene.set_up_direction(tuple(float(v) for v in up_vec))

    state: dict[str, Any] = {
        "last_activity": time.monotonic(),
        "last_c2w": init_c2w.copy(),
        "last_wh": (tf_info["w"], tf_info["h"]) if tf_info else (1200, 800),
        "view_idx": 0,
        "frustum_handles": [],
    }

    with server.gui.add_folder("JSTP 3DGS Viewer"):
        mode_dd = server.gui.add_dropdown("Render Mode", options=("RGB", "Depth", "Alpha"), initial_value="RGB")
        surf_dd = server.gui.add_dropdown(
            "Surface Mode",
            options=("2dgs", "3dgs"),
            initial_value=str(scene.get("surface_mode", "3dgs")),
        )
        res_slider = server.gui.add_slider("Resolution Scale", min=0.25, max=1.0, step=0.05, initial_value=1.0)
        sh_slider = server.gui.add_slider(
            "SH Degree",
            min=0,
            max=max(0, int(scene["max_sh_degree"])),
            step=1,
            initial_value=int(scene["max_sh_degree"]),
        )
        bg_dd = server.gui.add_dropdown("Background", options=("Black", "White", "Gray"), initial_value="Black")

        frames = tf_info["frames"] if tf_info else []
        if frames:
            view_options = [f"{i:03d}: {fr['file_path']}" for i, fr in enumerate(frames)]
            view_dd = server.gui.add_dropdown("Train View", options=tuple(view_options), initial_value=view_options[0])
            btn_prev = server.gui.add_button("Prev View")
            btn_next = server.gui.add_button("Next View")
            btn_reset = server.gui.add_button("Reset Camera")
            chk_frustums = server.gui.add_checkbox("Show Camera Frustums", initial_value=False)

            def _jump_to_view(v_idx: int) -> None:
                v_i = int(v_idx) % len(frames)
                state["view_idx"] = v_i
                state["last_activity"] = time.monotonic()
                c2w_v = frames[v_i]["c2w"]
                dist_v = max(0.5, float(np.linalg.norm(scene_center - c2w_v[:3, 3])))
                for cl in server.get_clients().values():
                    _apply_client_pose(cl, c2w_v, dist_v)

            @view_dd.on_update
            def _(_ev: Any) -> None:
                try:
                    idx = int(str(view_dd.value).split(":", 1)[0])
                    _jump_to_view(idx)
                except Exception:
                    pass

            @btn_prev.on_click
            def _(_ev: Any) -> None:
                nxt = (state["view_idx"] - 1) % len(frames)
                view_dd.value = view_options[nxt]
                _jump_to_view(nxt)

            @btn_next.on_click
            def _(_ev: Any) -> None:
                nxt = (state["view_idx"] + 1) % len(frames)
                view_dd.value = view_options[nxt]
                _jump_to_view(nxt)

            @btn_reset.on_click
            def _(_ev: Any) -> None:
                view_dd.value = view_options[0]
                _jump_to_view(0)

            @chk_frustums.on_update
            def _(_ev: Any) -> None:
                state["last_activity"] = time.monotonic()
                for hdl in state["frustum_handles"]:
                    try:
                        hdl.remove()
                    except Exception:
                        pass
                state["frustum_handles"].clear()
                if chk_frustums.value and tf_info:
                    fov_y = 2.0 * math.atan(0.5 * float(tf_info["h"]) / max(1e-6, float(tf_info["fl_y"])))
                    aspect = float(tf_info["w"]) / float(max(1, tf_info["h"]))
                    fr_scale = max(0.05, 0.04 * init_look_dist)
                    for i, fr in enumerate(frames):
                        R_f = fr["c2w"][:3, :3]
                        p_f = fr["c2w"][:3, 3]
                        hdl = server.scene.add_camera_frustum(
                            f"/train_cams/view_{i:04d}",
                            fov=fov_y,
                            aspect=aspect,
                            scale=fr_scale,
                            wxyz=_rotmat_to_wxyz(R_f),
                            position=p_f,
                        )
                        state["frustum_handles"].append(hdl)

        btn_shot = server.gui.add_button("Save HD Screenshot")
        status_md = server.gui.add_markdown(
            f"**Splats**: `{scene['num_gaussians']:,}` (`SH{scene['max_sh_degree']}`)  \n"
            f"**Device**: `{dev}`"
        )

        @btn_shot.on_click
        def _(_ev: Any) -> None:
            state["last_activity"] = time.monotonic()
            clients = list(server.get_clients().values())
            c2w_shot = state["last_c2w"]
            if clients:
                cam = clients[0].camera
                c2w_shot = np.eye(4, dtype=np.float64)
                c2w_shot[:3, :3] = _wxyz_to_rotmat(np.asarray(cam.wxyz, dtype=np.float64))
                c2w_shot[:3, 3] = np.asarray(cam.position, dtype=np.float64)
            w_s, h_s = state["last_wh"]
            w_hd = max(640, min(1600, int(w_s)))
            h_hd = max(480, min(1200, int(h_s)))
            if tf_info:
                sx = float(w_hd) / float(max(1, tf_info["w"]))
                sy = float(h_hd) / float(max(1, tf_info["h"]))
                K_hd = np.array(
                    [
                        [tf_info["fl_x"] * sx, 0.0, tf_info["cx"] * sx],
                        [0.0, tf_info["fl_y"] * sy, tf_info["cy"] * sy],
                        [0.0, 0.0, 1.0],
                    ],
                    dtype=np.float64,
                )
            else:
                fl = 0.9 * float(max(w_hd, h_hd))
                K_hd = np.array([[fl, 0.0, 0.5 * w_hd], [0.0, fl, 0.5 * h_hd], [0.0, 0.0, 1.0]], dtype=np.float64)
            img = _render_single_frame(
                scene,
                c2w_shot,
                K_hd,
                w_hd,
                h_hd,
                render_mode=str(mode_dd.value),
                sh_degree=int(sh_slider.value),
                bg_rgb=_BG_MAP.get(str(bg_dd.value).lower(), (0.0, 0.0, 0.0)),
                surface_mode=str(surf_dd.value),
            )
            shot_dir = p_ply.parent / "viewer_screenshots"
            shot_dir.mkdir(parents=True, exist_ok=True)
            shot_path = shot_dir / f"shot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            Image.fromarray(img).save(shot_path)
            status_md.content = f"**Saved screenshot**: `{shot_path.name}` (`{w_hd}x{h_hd}`)"
            print(f"[Viewer] Saved HD screenshot -> {shot_path}", flush=True)

    @server.on_client_connect
    def _(client: Any) -> None:
        state["last_activity"] = time.monotonic()
        _apply_client_pose(client, init_c2w, init_look_dist)

    def render_fn(camera_state: Any, render_state_or_wh: Any) -> np.ndarray:
        state["last_activity"] = time.monotonic()
        w_raw, h_raw = _extract_render_wh(render_state_or_wh)
        state["last_wh"] = (w_raw, h_raw)
        scale = float(res_slider.value)
        w_eff = max(16, int(round(w_raw * scale)))
        h_eff = max(16, int(round(h_raw * scale)))

        c2w_cam = np.asarray(camera_state.c2w, dtype=np.float64)
        state["last_c2w"] = c2w_cam.copy()
        K_cam = np.asarray(camera_state.get_K((w_eff, h_eff)), dtype=np.float64)
        return _render_single_frame(
            scene,
            c2w_cam,
            K_cam,
            w_eff,
            h_eff,
            render_mode=str(mode_dd.value),
            sh_degree=int(sh_slider.value),
            bg_rgb=_BG_MAP.get(str(bg_dd.value).lower(), (0.0, 0.0, 0.0)),
            surface_mode=str(surf_dd.value),
        )

    viewer_params = inspect.signature(nerfview.Viewer.__init__).parameters
    viewer_kwargs: dict[str, Any] = {"server": server, "render_fn": render_fn}
    if "mode" in viewer_params:
        viewer_kwargs["mode"] = "rendering"
    _viewer = nerfview.Viewer(**viewer_kwargs)

    url_out = p_ply.parent / "viewer_url.txt"
    tunnel_proc: subprocess.Popen | None = None
    try:
        public_url, tunnel_proc = _start_share_tunnel(actual_port, share, url_out)
        print("=" * 72, flush=True)
        print(f"[Cloud Viewer LIVE] {public_url}", flush=True)
        print(f"[Cloud Viewer] PLY: {p_ply} ({scene['num_gaussians']:,} splats)", flush=True)
        print(f"[Cloud Viewer] URL written to: {url_out}", flush=True)
        print(f"[Cloud Viewer] Idle timeout: {int(idle_timeout)}s", flush=True)
        print("=" * 72, flush=True)

        timeout_s = max(0, int(idle_timeout))
        while True:
            time.sleep(5.0)
            if timeout_s > 0 and (time.monotonic() - state["last_activity"]) >= timeout_s:
                print(f"[Cloud Viewer] Idle timeout ({timeout_s}s) reached; shutting down cleanly.", flush=True)
                break
    except KeyboardInterrupt:
        print("[Cloud Viewer] Interrupted by user; shutting down cleanly.", flush=True)
    finally:
        if tunnel_proc is not None and tunnel_proc.poll() is None:
            tunnel_proc.terminate()
            try:
                tunnel_proc.wait(timeout=5.0)
            except Exception:
                tunnel_proc.kill()
        if hasattr(server, "stop"):
            try:
                server.stop()
            except Exception:
                pass
