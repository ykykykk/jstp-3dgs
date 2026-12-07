"""Multi-scale, multi-ArUco automatic metric scale, gravity-up (+Z/+Y), origin & Wigner-D SH rotation calibration."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import threading
from typing import Any, Literal

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from .camera_paths import load_transforms_json


# Zero-config default multi-scale ID ranges for DICT_4X4_250 (size in meters)
DEFAULT_ID_SIZE_RANGES: tuple[tuple[int, int, float], ...] = (
    (0, 49, 0.10),
    (50, 99, 0.20),
    (100, 149, 0.50),
    (150, 199, 1.00),
    (200, 249, 2.00),
)

_ARUCO_DICT_NAMES: dict[str, str] = {
    "DICT_4X4_50": "DICT_4X4_50",
    "DICT_4X4_100": "DICT_4X4_100",
    "DICT_4X4_250": "DICT_4X4_250",
    "DICT_4X4_1000": "DICT_4X4_1000",
    "DICT_5X5_50": "DICT_5X5_50",
    "DICT_5X5_100": "DICT_5X5_100",
    "DICT_5X5_250": "DICT_5X5_250",
    "DICT_5X5_1000": "DICT_5X5_1000",
    "DICT_6X6_250": "DICT_6X6_250",
    "DICT_APRILTAG_36h11": "DICT_APRILTAG_36h11",
}

_PAPER_SIZES_MM: dict[str, tuple[float, float]] = {
    "a4": (210.0, 297.0),
    "a3": (297.0, 420.0),
}

# Exact Inria 3DGS / gsplat real spherical harmonic basis constants (matching train/renderer_torch.py)
_SH_C0 = 0.28209479177387814
_SH_C1 = 0.4886025119029199
_SH_C2 = (
    1.0925484305920792,
    -1.0925484305920792,
    0.31539156525252005,
    -1.0925484305920792,
    0.5462742152960396,
)
_SH_C3 = (
    -0.5900435899266435,
    2.890611442640554,
    -0.4570457994644658,
    0.3731763325901154,
    -0.4570457994644658,
    1.445305721320277,
    -0.5900435899266435,
)


def _require_cv2_aruco():
    try:
        import cv2
    except ImportError as exc:
        raise ImportError(
            "ArUco calibration requires OpenCV contrib. Install with: "
            "pip install 'opencv-contrib-python-headless>=4.7'"
        ) from exc
    if not hasattr(cv2, "aruco"):
        raise ImportError(
            "Installed OpenCV build lacks cv2.aruco. Install 'opencv-contrib-python-headless>=4.7'."
        )
    return cv2


def _get_aruco_dictionary(cv2, dict_name: str):
    key = _ARUCO_DICT_NAMES.get(str(dict_name).strip(), str(dict_name).strip())
    if not hasattr(cv2.aruco, key):
        raise ValueError(f"Unsupported ArUco dictionary {dict_name!r}; supported: {sorted(_ARUCO_DICT_NAMES)}")
    return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, key))


def default_marker_size_m(marker_id: int) -> float:
    """Resolve zero-config default physical marker side length (meters) from marker ID range."""
    mid = int(marker_id)
    for lo, hi, sz in DEFAULT_ID_SIZE_RANGES:
        if lo <= mid <= hi:
            return float(sz)
    return 0.20


@dataclass(frozen=True)
class MarkerSpec:
    marker_id: int
    size_m: float
    plane: Literal["ground", "wall", "any"] = "ground"


@dataclass
class ArucoMarkerConfig:
    dict_name: str = "DICT_4X4_250"
    uniform_size_m: float | None = None
    origin_id: int | None = None
    markers: dict[int, MarkerSpec] | None = None

    def spec_for(self, marker_id: int) -> MarkerSpec:
        mid = int(marker_id)
        if self.markers and mid in self.markers:
            return self.markers[mid]
        if self.uniform_size_m is not None and self.uniform_size_m > 0.0:
            return MarkerSpec(marker_id=mid, size_m=float(self.uniform_size_m), plane="ground")
        return MarkerSpec(marker_id=mid, size_m=default_marker_size_m(mid), plane="ground")


def load_aruco_config(
    *,
    config_path: str | Path | None = None,
    dict_name: str | None = None,
    uniform_size_m: float | None = None,
    origin_id: int | None = None,
) -> ArucoMarkerConfig:
    """Load optional markers.json config and merge CLI overrides."""
    d_name = "DICT_4X4_250"
    orig_id = origin_id
    markers_map: dict[int, MarkerSpec] = {}
    if config_path is not None:
        raw = json.loads(Path(config_path).read_text(encoding="utf-8"))
        d_name = str(raw.get("dict", d_name))
        if orig_id is None and raw.get("origin_id") is not None:
            orig_id = int(raw["origin_id"])
        for k, v in (raw.get("markers") or {}).items():
            mid = int(k)
            if isinstance(v, (int, float)):
                markers_map[mid] = MarkerSpec(marker_id=mid, size_m=float(v), plane="ground")
            else:
                plane_v = str(v.get("plane", "ground")).lower()
                if plane_v not in ("ground", "wall", "any"):
                    plane_v = "ground"
                markers_map[mid] = MarkerSpec(
                    marker_id=mid,
                    size_m=float(v["size_m"]),
                    plane=plane_v,  # type: ignore[arg-type]
                )
    if dict_name:
        d_name = str(dict_name)
    return ArucoMarkerConfig(
        dict_name=d_name,
        uniform_size_m=(float(uniform_size_m) if (uniform_size_m is not None and float(uniform_size_m) > 0.0) else None),
        origin_id=orig_id,
        markers=markers_map or None,
    )


# ---------------------------------------------------------------------------
# Exact Wigner-D Real Spherical Harmonic Rotation Matrices (Degree 1 / 2 / 3)
# ---------------------------------------------------------------------------

def _eval_sh_basis_band(band: int, dirs: np.ndarray) -> np.ndarray:
    """Evaluate exact 3DGS/gsplat real SH basis functions for band l in {1, 2, 3} at unit vectors [Q, 3]."""
    x, y, z = dirs[:, 0], dirs[:, 1], dirs[:, 2]
    if band == 1:
        return np.stack((- _SH_C1 * y, _SH_C1 * z, -_SH_C1 * x), axis=1)
    if band == 2:
        xx, yy, zz = x * x, y * y, z * z
        return np.stack(
            (
                _SH_C2[0] * x * y,
                _SH_C2[1] * y * z,
                _SH_C2[2] * (2.0 * zz - xx - yy),
                _SH_C2[3] * x * z,
                _SH_C2[4] * (xx - yy),
            ),
            axis=1,
        )
    if band == 3:
        xx, yy, zz = x * x, y * y, z * z
        return np.stack(
            (
                _SH_C3[0] * y * (3.0 * xx - yy),
                _SH_C3[1] * x * y * z,
                _SH_C3[2] * y * (4.0 * zz - xx - yy),
                _SH_C3[3] * z * (2.0 * zz - 3.0 * xx - 3.0 * yy),
                _SH_C3[4] * x * (4.0 * zz - xx - yy),
                _SH_C3[5] * z * (xx - yy),
                _SH_C3[6] * x * (xx - 3.0 * yy),
            ),
            axis=1,
        )
    raise ValueError(f"Unsupported SH band l={band}; expected 1, 2, or 3")


def _fibonacci_sphere_dirs(n: int = 36) -> np.ndarray:
    idx = np.arange(n, dtype=np.float64) + 0.5
    phi = np.arccos(np.clip(1.0 - 2.0 * idx / float(n), -1.0, 1.0))
    theta = idx * (math.pi * (1.0 + math.sqrt(5.0)))
    return np.stack((np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)), axis=1)


_SH_SAMPLE_DIRS = _fibonacci_sphere_dirs(36)
_SH_BASIS_PINV: dict[int, np.ndarray] = {
    band: np.linalg.pinv(_eval_sh_basis_band(band, _SH_SAMPLE_DIRS))
    for band in (1, 2, 3)
}


def compute_sh_rotation_matrices(R: np.ndarray, max_degree: int = 3) -> dict[int, np.ndarray]:
    """Compute exact orthogonal Wigner-D matrices M_l(R) for l=1..max_degree in 3DGS/gsplat basis.

    For world rotation d' = R @ d, transformed SH coefficients c' = M_l(R) @ c satisfy
    sum_i c'_i Y_i(R d) == sum_j c_j Y_j(d) to float64 machine precision (~1e-15).
    """
    R64 = np.asarray(R, dtype=np.float64).reshape(3, 3)
    dirs_rot = _SH_SAMPLE_DIRS @ R64.T
    out: dict[int, np.ndarray] = {}
    for band in range(1, min(3, int(max_degree)) + 1):
        B = _eval_sh_basis_band(band, dirs_rot)
        # Solve A @ M^T = B => M = (pinv(A) @ B)^T
        M = (_SH_BASIS_PINV[band] @ B).T
        out[band] = np.ascontiguousarray(M, dtype=np.float64)
    return out


def rotate_sh_rest_array(sh_rest: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Rotate 3DGS sh_rest array [N, K, 3] (K in {3, 8, 15}) by 3x3 rotation matrix R."""
    if sh_rest.ndim != 3 or sh_rest.shape[0] == 0 or sh_rest.shape[1] == 0:
        return sh_rest.copy()
    k = int(sh_rest.shape[1])
    max_deg = 3 if k >= 15 else (2 if k >= 8 else (1 if k >= 3 else 0))
    if max_deg == 0:
        return sh_rest.copy()
    mats = compute_sh_rotation_matrices(R, max_degree=max_deg)
    out = np.array(sh_rest, dtype=np.float32, copy=True)
    if k >= 3:
        M1 = mats[1].astype(np.float32)
        out[:, 0:3, :] = np.einsum("ij,njc->nic", M1, sh_rest[:, 0:3, :])
    if k >= 8:
        M2 = mats[2].astype(np.float32)
        out[:, 3:8, :] = np.einsum("ij,njc->nic", M2, sh_rest[:, 3:8, :])
    if k >= 15:
        M3 = mats[3].astype(np.float32)
        out[:, 8:15, :] = np.einsum("ij,njc->nic", M3, sh_rest[:, 8:15, :])
    return out


# ---------------------------------------------------------------------------
# Printable Multi-Scale ArUco Sheet Generator (Exact 300 DPI PDF & PNG)
# ---------------------------------------------------------------------------

def _draw_aruco_marker_rgb(cv2, aruco_dict, marker_id: int, size_px: int) -> Image.Image:
    s_px = max(32, int(round(size_px)))
    img_gray = cv2.aruco.generateImageMarker(aruco_dict, int(marker_id), s_px)
    return Image.fromarray(img_gray, mode="L").convert("RGB")


def generate_aruco_sheet(
    out_path: str | Path,
    *,
    ids: list[int] | None = None,
    dict_name: str = "DICT_4X4_250",
    paper: Literal["a4", "a3"] = "a4",
    nested: bool = False,
    uniform_size_m: float | None = None,
    dpi: int = 300,
) -> dict[str, Any]:
    """Generate a physically exact 300-DPI printable ArUco sheet (PNG + PDF) with a 100mm verification ruler."""
    cv2 = _require_cv2_aruco()
    aruco_dict = _get_aruco_dictionary(cv2, dict_name)
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    paper_k = str(paper).lower()
    if paper_k not in _PAPER_SIZES_MM:
        raise ValueError(f"Unsupported paper {paper!r}; choose 'a4' or 'a3'")
    pw_mm, ph_mm = _PAPER_SIZES_MM[paper_k]
    px_per_mm = float(dpi) / 25.4
    pw_px = int(round(pw_mm * px_per_mm))
    ph_px = int(round(ph_mm * px_per_mm))

    canvas = Image.new("RGB", (pw_px, ph_px), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    margin_mm = 15.0
    ruler_band_mm = 26.0
    header_mm = 14.0
    usable_w_mm = pw_mm - 2.0 * margin_mm
    usable_h_mm = ph_mm - 2.0 * margin_mm - ruler_band_mm - header_mm

    placed: list[dict[str, Any]] = []
    if nested:
        use_ids = list(ids) if ids else [50, 0, 1]
        if len(use_ids) == 1:
            use_ids = [use_ids[0], (use_ids[0] + 1) % 50, (use_ids[0] + 2) % 50]
        main_id = int(use_ids[0])
        sub_ids = [int(x) for x in use_ids[1:5]]
        main_mm = min(160.0 if paper_k == "a4" else 220.0, usable_w_mm - 16.0, usable_h_mm * 0.65)
        if uniform_size_m is not None and uniform_size_m > 0.0:
            main_mm = min(float(uniform_size_m) * 1000.0, usable_w_mm - 16.0, usable_h_mm * 0.65)
        sub_mm = min(50.0 if paper_k == "a4" else 70.0, (usable_w_mm - 12.0 * (len(sub_ids) - 1)) / max(1, len(sub_ids)), usable_h_mm - main_mm - 22.0)
        sub_mm = max(30.0, round(sub_mm / 5.0) * 5.0)
        main_mm = round(main_mm / 5.0) * 5.0

        # Place main marker top-center with generous quiet zone
        m_px = int(round(main_mm * px_per_mm))
        mx0 = (pw_px - m_px) // 2
        my0 = int(round((margin_mm + header_mm + 4.0) * px_per_mm))
        canvas.paste(_draw_aruco_marker_rgb(cv2, aruco_dict, main_id, m_px), (mx0, my0))
        draw.text((mx0, my0 + m_px + 8), f"ID {main_id} | {main_mm:.1f} mm ({main_mm / 1000.0:.4f} m)", fill=(30, 30, 30))
        placed.append({"id": main_id, "size_m": round(main_mm / 1000.0, 5), "size_mm": main_mm, "plane": "ground"})

        # Place smaller close-range markers along the lower row
        s_px = int(round(sub_mm * px_per_mm))
        gap_mm = 16.0
        total_sub_w = len(sub_ids) * sub_mm + max(0, len(sub_ids) - 1) * gap_mm
        sx_start_mm = 0.5 * (pw_mm - total_sub_w)
        sy0 = my0 + m_px + int(round(18.0 * px_per_mm))
        for k, sid in enumerate(sub_ids):
            sx0 = int(round((sx_start_mm + k * (sub_mm + gap_mm)) * px_per_mm))
            canvas.paste(_draw_aruco_marker_rgb(cv2, aruco_dict, sid, s_px), (sx0, sy0))
            draw.text((sx0, sy0 + s_px + 8), f"ID {sid} | {sub_mm:.1f} mm", fill=(30, 30, 30))
            placed.append({"id": sid, "size_m": round(sub_mm / 1000.0, 5), "size_mm": sub_mm, "plane": "ground"})
    else:
        use_ids = list(ids) if ids else [50]
        specs_mm = []
        for mid in use_ids:
            sz_m = float(uniform_size_m) if (uniform_size_m is not None and uniform_size_m > 0.0) else default_marker_size_m(int(mid))
            sz_mm = sz_m * 1000.0
            if sz_mm > usable_w_mm or sz_mm > usable_h_mm:
                raise ValueError(
                    f"Marker ID {mid} ({sz_mm:.0f} mm) exceeds printable {paper_k.upper()} area "
                    f"({usable_w_mm:.0f}x{usable_h_mm:.0f} mm). Use --paper a3, --nested, or --size-m."
                )
            specs_mm.append((int(mid), sz_mm))

        # Simple shelf packing with guaranteed quiet zone
        cur_x = margin_mm
        cur_y = margin_mm + header_mm + 4.0
        row_h = 0.0
        pad_mm = 14.0
        for mid, sz_mm in specs_mm:
            if cur_x + sz_mm > pw_mm - margin_mm + 1e-6:
                cur_x = margin_mm
                cur_y += row_h + pad_mm
                row_h = 0.0
            if cur_y + sz_mm > ph_mm - margin_mm - ruler_band_mm + 1e-6:
                raise ValueError(
                    f"Too many markers to fit on one {paper_k.upper()} page. Split IDs across sheets or use --paper a3."
                )
            m_px = int(round(sz_mm * px_per_mm))
            x0 = int(round(cur_x * px_per_mm))
            y0 = int(round(cur_y * px_per_mm))
            canvas.paste(_draw_aruco_marker_rgb(cv2, aruco_dict, mid, m_px), (x0, y0))
            draw.text((x0, y0 + m_px + 8), f"ID {mid} | {sz_mm:.1f} mm ({sz_mm / 1000.0:.4f} m)", fill=(30, 30, 30))
            placed.append({"id": mid, "size_m": round(sz_mm / 1000.0, 5), "size_mm": sz_mm, "plane": "ground"})
            cur_x += sz_mm + pad_mm
            row_h = max(row_h, sz_mm)

    # Header & 100.0 mm physical calibration verification ruler
    draw.text(
        (int(round(margin_mm * px_per_mm)), int(round((margin_mm - 2.0) * px_per_mm))),
        f"JSTP-3DGS ArUco Metric Sheet | {dict_name} | {paper_k.upper()} @ {dpi} DPI | PRINT AT 100% ACTUAL SIZE (NO FIT-TO-PAGE)",
        fill=(20, 20, 20),
    )

    ruler_len_mm = 100.0
    rx0 = int(round(margin_mm * px_per_mm))
    ry_base = ph_px - int(round((margin_mm + 8.0) * px_per_mm))
    rx1 = rx0 + int(round(ruler_len_mm * px_per_mm))
    draw.line([(rx0, ry_base), (rx1, ry_base)], fill=(0, 0, 0), width=4)
    for mm_tick in range(0, 101, 5):
        tx = rx0 + int(round(float(mm_tick) * px_per_mm))
        tick_h = int(round((6.0 if mm_tick % 10 == 0 else 3.5) * px_per_mm))
        draw.line([(tx, ry_base), (tx, ry_base - tick_h)], fill=(0, 0, 0), width=(3 if mm_tick % 10 == 0 else 2))
        if mm_tick % 20 == 0:
            draw.text((tx - 8, ry_base + 6), f"{mm_tick}mm", fill=(0, 0, 0))
    draw.text(
        (rx1 + int(round(6.0 * px_per_mm)), ry_base - int(round(4.0 * px_per_mm))),
        "<- Verify exact 100.0 mm with physical ruler",
        fill=(20, 20, 20),
    )

    # Save requested output + companion format (both PNG & PDF) + ready-to-use markers.json
    suf = out_p.suffix.lower()
    if suf == ".pdf":
        pdf_p = out_p
        png_p = out_p.with_suffix(".png")
    else:
        png_p = out_p if suf == ".png" else out_p.with_suffix(".png")
        pdf_p = png_p.with_suffix(".pdf")

    canvas.save(png_p, format="PNG", dpi=(dpi, dpi))
    canvas.save(pdf_p, format="PDF", resolution=float(dpi))

    cfg_sidecar = png_p.with_name(png_p.stem + "_markers.json")
    cfg_payload = {
        "dict": dict_name,
        "origin_id": placed[0]["id"] if placed else None,
        "markers": {str(m["id"]): {"size_m": m["size_m"], "plane": m["plane"]} for m in placed},
    }
    cfg_sidecar.write_text(json.dumps(cfg_payload, indent=2), encoding="utf-8")

    return {
        "status": "ok",
        "dict": dict_name,
        "paper": paper_k,
        "dpi": dpi,
        "image_size_px": [pw_px, ph_px],
        "markers": placed,
        "outputs": {
            "png": str(png_p),
            "pdf": str(pdf_p),
            "markers_config_json": str(cfg_sidecar),
        },
    }


# ---------------------------------------------------------------------------
# Brown-Conrady Corner Undistortion & Multi-View Robust Triangulation
# ---------------------------------------------------------------------------

def undistort_pixels_radial(
    pts_px: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    k1: float,
    k2: float,
) -> np.ndarray:
    """Invert Brown-Conrady radial distortion (k1, k2) on pixel coordinates [N, 2] via Newton iteration."""
    pts = np.asarray(pts_px, dtype=np.float64).reshape(-1, 2)
    if abs(float(k1)) + abs(float(k2)) <= 1e-9 or len(pts) == 0:
        return pts.copy()
    xd = (pts[:, 0] - float(cx)) / max(1e-6, float(fx))
    yd = (pts[:, 1] - float(cy)) / max(1e-6, float(fy))
    xu, yu = xd.copy(), yd.copy()
    for _ in range(10):
        r2 = xu * xu + yu * yu
        scale = 1.0 + float(k1) * r2 + float(k2) * (r2 * r2)
        xu = xd / np.where(np.abs(scale) > 1e-4, scale, 1.0)
        yu = yd / np.where(np.abs(scale) > 1e-4, scale, 1.0)
    u = xu * float(fx) + float(cx)
    v = yu * float(fy) + float(cy)
    return np.stack((u, v), axis=1)


def _dlt_triangulate(P_list: list[np.ndarray], uv_norm: list[np.ndarray]) -> np.ndarray | None:
    """Linear homogeneous DLT triangulation from normalized camera projection matrices [3, 4] and coords [2]."""
    rows = []
    for P, (xn, yn) in zip(P_list, uv_norm):
        rows.append(xn * P[2] - P[0])
        rows.append(yn * P[2] - P[1])
    A = np.stack(rows, axis=0)
    _, _, vt = np.linalg.svd(A)
    Xh = vt[-1]
    if abs(float(Xh[3])) < 1e-12 or not np.all(np.isfinite(Xh)):
        return None
    return (Xh[:3] / Xh[3]).astype(np.float64)


def _reproj_errors_px(
    X: np.ndarray,
    w2c_list: list[np.ndarray],
    uv_px_list: list[np.ndarray],
    fx: float,
    fy: float,
    cx: float,
    cy: float,
) -> tuple[np.ndarray, np.ndarray]:
    errs = np.full(len(w2c_list), 1e9, dtype=np.float64)
    depths = np.zeros(len(w2c_list), dtype=np.float64)
    for i, (T, uv) in enumerate(zip(w2c_list, uv_px_list)):
        pc = T[:3, :3] @ X + T[:3, 3]
        depths[i] = float(pc[2])
        if pc[2] <= 1e-4:
            continue
        u = fx * (pc[0] / pc[2]) + cx
        v = fy * (pc[1] / pc[2]) + cy
        errs[i] = math.hypot(u - float(uv[0]), v - float(uv[1]))
    return errs, depths


def _refine_point_lm(
    X_init: np.ndarray,
    w2c_list: list[np.ndarray],
    uv_px_list: list[np.ndarray],
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    max_iters: int = 12,
) -> np.ndarray:
    """Float64 Levenberg-Marquardt nonlinear reprojection refinement for a single 3D point."""
    X = np.asarray(X_init, dtype=np.float64).copy()
    lam = 1e-4

    def _cost(Xp: np.ndarray) -> float:
        e, d = _reproj_errors_px(Xp, w2c_list, uv_px_list, fx, fy, cx, cy)
        if np.any(d <= 1e-4):
            return 1e30
        return 0.5 * float(np.sum(e * e))

    cur_c = _cost(X)
    for _ in range(max_iters):
        H = np.zeros((3, 3), dtype=np.float64)
        g = np.zeros(3, dtype=np.float64)
        for T, uv in zip(w2c_list, uv_px_list):
            R, t = T[:3, :3], T[:3, 3]
            pc = R @ X + t
            z = float(pc[2])
            if z <= 1e-4:
                continue
            inv_z = 1.0 / z
            inv_z2 = inv_z * inv_z
            r_u = fx * pc[0] * inv_z + cx - float(uv[0])
            r_v = fy * pc[1] * inv_z + cy - float(uv[1])
            J_proj = np.array(
                [
                    [fx * inv_z, 0.0, -fx * pc[0] * inv_z2],
                    [0.0, fy * inv_z, -fy * pc[1] * inv_z2],
                ],
                dtype=np.float64,
            )
            J = J_proj @ R  # [2, 3]
            H += J.T @ J
            g -= J.T @ np.array([r_u, r_v], dtype=np.float64)
        diag = np.maximum(1e-6, np.diag(H))
        try:
            dx = np.linalg.solve(H + np.diag(lam * diag + 1e-8), g)
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(dx)):
            break
        X_try = X + dx
        c_try = _cost(X_try)
        if c_try < cur_c:
            rel = (cur_c - c_try) / max(1e-12, cur_c)
            X = X_try
            cur_c = c_try
            lam = max(1e-7, lam * 0.3)
            if rel < 1e-9 or float(np.linalg.norm(dx)) < 1e-9:
                break
        else:
            lam = min(1e6, lam * 5.0)
    return X


def triangulate_corner_multiview(
    w2c_list: list[np.ndarray],
    uv_px_list: list[np.ndarray],
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    *,
    min_views: int = 2,
    min_parallax_deg: float = 4.0,
    max_reproj_px: float = 2.5,
) -> tuple[np.ndarray | None, float, int, float]:
    """Robustly triangulate a 3D corner from >=2 calibrated views (RANSAC pair init -> DLT -> LM refine)."""
    m = len(w2c_list)
    if m < min_views:
        return None, 1e9, 0, 0.0

    uv_norm = [np.array([(float(u[0]) - cx) / fx, (float(u[1]) - cy) / fy], dtype=np.float64) for u in uv_px_list]
    P_list = [T[:3, :4] for T in w2c_list]
    rays_w = []
    for T, un in zip(w2c_list, uv_norm):
        d_c = np.array([un[0], un[1], 1.0], dtype=np.float64)
        d_w = T[:3, :3].T @ d_c
        rays_w.append(d_w / max(1e-12, float(np.linalg.norm(d_w))))

    # Compute maximum pairwise ray parallax angle
    max_par = 0.0
    best_pairs: list[tuple[float, int, int]] = []
    for i in range(m):
        for j in range(i + 1, m):
            cos_a = float(np.clip(np.dot(rays_w[i], rays_w[j]), -1.0, 1.0))
            ang = math.degrees(math.acos(cos_a))
            if ang > max_par:
                max_par = ang
            if ang >= min_parallax_deg:
                best_pairs.append((ang, i, j))
    if max_par < min_parallax_deg or not best_pairs:
        return None, 1e9, 0, max_par

    # Initialize from best-consensus high-parallax pairs (immune to single-view misdetections)
    best_pairs.sort(reverse=True)
    cand_X: np.ndarray | None = None
    best_score = (-1, 1e18)
    for _, i, j in best_pairs[: min(24, len(best_pairs))]:
        X_ij = _dlt_triangulate([P_list[i], P_list[j]], [uv_norm[i], uv_norm[j]])
        if X_ij is None:
            continue
        errs, deps = _reproj_errors_px(X_ij, w2c_list, uv_px_list, fx, fy, cx, cy)
        inl = (deps > 1e-4) & (errs <= max(4.0, 2.0 * max_reproj_px))
        n_inl = int(np.sum(inl))
        if n_inl < min_views:
            continue
        med_e = float(np.median(errs[inl]))
        sc = (n_inl, -med_e)
        if sc > best_score:
            best_score = sc
            cand_X = X_ij

    if cand_X is None:
        cand_X = _dlt_triangulate(P_list, uv_norm)
    if cand_X is None:
        return None, 1e9, 0, max_par

    # Two-stage inlier pruning + DLT + LM refinement
    for tol in (max(4.0, 2.0 * max_reproj_px), float(max_reproj_px)):
        errs, deps = _reproj_errors_px(cand_X, w2c_list, uv_px_list, fx, fy, cx, cy)
        inl_idx = [idx for idx in range(m) if deps[idx] > 1e-4 and errs[idx] <= tol]
        if len(inl_idx) < min_views:
            return None, float(np.median(errs)), len(inl_idx), max_par
        X_dlt = _dlt_triangulate([P_list[k] for k in inl_idx], [uv_norm[k] for k in inl_idx])
        if X_dlt is not None:
            cand_X = X_dlt
        cand_X = _refine_point_lm(
            cand_X,
            [w2c_list[k] for k in inl_idx],
            [uv_px_list[k] for k in inl_idx],
            fx, fy, cx, cy,
        )

    errs_f, deps_f = _reproj_errors_px(cand_X, w2c_list, uv_px_list, fx, fy, cx, cy)
    inl_f = [idx for idx in range(m) if deps_f[idx] > 1e-4 and errs_f[idx] <= max_reproj_px]
    if len(inl_f) < min_views:
        return None, float(np.median(errs_f)), len(inl_f), max_par

    # Re-check parallax strictly among surviving inliers
    inl_par = 0.0
    for a_i in range(len(inl_f)):
        for b_i in range(a_i + 1, len(inl_f)):
            ca = float(np.clip(np.dot(rays_w[inl_f[a_i]], rays_w[inl_f[b_i]]), -1.0, 1.0))
            inl_par = max(inl_par, math.degrees(math.acos(ca)))
    if inl_par < min_parallax_deg:
        return None, float(np.median(errs_f[inl_f])), len(inl_f), inl_par

    return cand_X, float(np.median(errs_f[inl_f])), len(inl_f), inl_par


# ---------------------------------------------------------------------------
# Multi-Scale, Multi-Marker Global Sim(3) & Ground Plane Solver
# ---------------------------------------------------------------------------

def _resolve_image_path(images_dir: Path, file_path: str) -> Path | None:
    cand = images_dir / file_path
    if cand.is_file():
        return cand
    cand_name = images_dir / Path(file_path).name
    if cand_name.is_file():
        return cand_name
    return None


def detect_aruco_observations(
    images_dir: str | Path,
    transforms_info: dict,
    *,
    dict_name: str = "DICT_4X4_250",
    min_side_px: float = 18.0,
    k1: float = 0.0,
    k2: float = 0.0,
    save_debug_grid: Path | None = None,
    max_workers: int | None = None,
) -> tuple[dict[int, list[dict[str, Any]]], dict[str, Any]]:
    """Detect ArUco markers across all calibrated frames (multi-threaded) with EXIF, cornerSubPix & undistortion."""
    cv2 = _require_cv2_aruco()
    # Validate dictionary upfront on main thread
    _get_aruco_dictionary(cv2, dict_name)

    img_root = Path(images_dir)
    w_tf, h_tf = float(transforms_info["w"]), float(transforms_info["h"])
    fx, fy = float(transforms_info["fl_x"]), float(transforms_info["fl_y"])
    cx, cy = float(transforms_info["cx"]), float(transforms_info["cy"])
    subpix_crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)

    tls = threading.local()

    def _get_thread_detector():
        det = getattr(tls, "detector", None)
        if det is None:
            ad = _get_aruco_dictionary(cv2, dict_name)
            p = cv2.aruco.DetectorParameters()
            if hasattr(cv2.aruco, "CORNER_REFINE_SUBPIX"):
                p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
            det = cv2.aruco.ArucoDetector(ad, p)
            tls.detector = det
        return det

    def _process_frame(item: tuple[int, dict]) -> tuple[int, bool, int, int, list[tuple[int, dict[str, Any]]], list[tuple[int, np.ndarray]], Path | None]:
        fi, fr = item
        fp = _resolve_image_path(img_root, fr["file_path"])
        if fp is None:
            return fi, False, 0, 0, [], [], None
        with Image.open(fp) as raw_im:
            im = ImageOps.exif_transpose(raw_im).convert("RGB")
            rgb_np = np.asarray(im, dtype=np.uint8)
        h_orig, w_orig = rgb_np.shape[:2]
        gray = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2GRAY)

        corners_list, ids_arr, _ = _get_thread_detector().detectMarkers(gray)
        if ids_arr is None or len(ids_arr) == 0:
            return fi, True, 0, 0, [], [], fp

        sx = w_tf / max(1.0, float(w_orig))
        sy = h_tf / max(1.0, float(h_orig))
        w2c = np.linalg.inv(np.asarray(fr["c2w"], dtype=np.float64))
        c2w = np.asarray(fr["c2w"], dtype=np.float64)
        obs_out: list[tuple[int, dict[str, Any]]] = []
        frame_kept: list[tuple[int, np.ndarray]] = []
        raw_dets = 0
        n_drop_small = 0

        for c_raw, mid_raw in zip(corners_list, np.asarray(ids_arr).reshape(-1).tolist()):
            raw_dets += 1
            mid = int(mid_raw)
            pts = np.asarray(c_raw, dtype=np.float32).reshape(4, 2)
            win_r = 5 if min(w_orig, h_orig) >= 400 else 3
            try:
                pts_ref = cv2.cornerSubPix(gray, pts.reshape(4, 1, 2).copy(), (win_r, win_r), (-1, -1), subpix_crit).reshape(4, 2)
            except Exception:
                pts_ref = pts

            pts_tf = np.stack((pts_ref[:, 0] * sx, pts_ref[:, 1] * sy), axis=1).astype(np.float64)
            edges_px = [
                float(np.linalg.norm(pts_tf[(k + 1) % 4] - pts_tf[k]))
                for k in range(4)
            ]
            if min(edges_px) < float(min_side_px):
                n_drop_small += 1
                continue

            pts_u = undistort_pixels_radial(pts_tf, fx, fy, cx, cy, k1, k2)
            obs_out.append(
                (
                    mid,
                    {
                        "frame_idx": fi,
                        "view_index": int(fr.get("view_index", fi)),
                        "file_path": fr["file_path"],
                        "w2c": w2c,
                        "c2w": c2w,
                        "corners_px": pts_u,
                        "min_edge_px": min(edges_px),
                    },
                )
            )
            frame_kept.append((mid, pts_ref))
        return fi, True, raw_dets, n_drop_small, obs_out, frame_kept, fp

    indexed_frames = list(enumerate(transforms_info["frames"]))
    n_workers = min(8, max(1, int(max_workers or (os.cpu_count() or 2))))
    if n_workers > 1 and len(indexed_frames) > 4:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            frame_results = list(pool.map(_process_frame, indexed_frames))
    else:
        frame_results = [_process_frame(it) for it in indexed_frames]

    obs_by_marker: dict[int, list[dict[str, Any]]] = {}
    frames_scanned = 0
    frames_with_hits = 0
    total_raw_dets = 0
    dropped_small = 0
    debug_candidates: list[tuple[Path, list[tuple[int, np.ndarray]]]] = []

    for _fi, scanned, raw_dets, n_drop_small, obs_out, frame_kept, fp in frame_results:
        if not scanned:
            continue
        frames_scanned += 1
        total_raw_dets += raw_dets
        dropped_small += n_drop_small
        for mid, rec in obs_out:
            obs_by_marker.setdefault(mid, []).append(rec)
        if frame_kept:
            frames_with_hits += 1
            if save_debug_grid is not None and fp is not None and len(debug_candidates) < 6:
                debug_candidates.append((fp, frame_kept))

    if save_debug_grid is not None and debug_candidates:
        debug_tiles: list[Image.Image] = []
        for fp, frame_kept in debug_candidates:
            with Image.open(fp) as raw_im:
                vis = np.asarray(ImageOps.exif_transpose(raw_im).convert("RGB"), dtype=np.uint8).copy()
            h_orig, w_orig = vis.shape[:2]
            for mid, pts_r in frame_kept:
                poly = np.rint(pts_r).astype(np.int32).reshape(-1, 1, 2)
                cv2.polylines(vis, [poly], True, (0, 255, 80), max(2, min(w_orig, h_orig) // 250))
                c_pt = tuple(np.rint(pts_r[0]).astype(int))
                cv2.circle(vis, c_pt, max(4, min(w_orig, h_orig) // 160), (255, 50, 50), -1)
                cv2.putText(
                    vis,
                    f"ID {mid}",
                    (int(pts_r[:, 0].mean()), int(pts_r[:, 1].mean())),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    max(0.6, min(w_orig, h_orig) / 900.0),
                    (255, 230, 0),
                    max(2, min(w_orig, h_orig) // 350),
                )
            tile_w = 480
            tile_h = max(120, int(round(tile_w * float(h_orig) / max(1.0, float(w_orig)))))
            debug_tiles.append(Image.fromarray(vis).resize((tile_w, tile_h), Image.Resampling.BILINEAR))
        cols = min(3, len(debug_tiles))
        rows = (len(debug_tiles) + cols - 1) // cols
        tw, th = debug_tiles[0].size
        grid = Image.new("RGB", (cols * tw, rows * th), (18, 20, 24))
        for idx, tile in enumerate(debug_tiles):
            grid.paste(tile, ((idx % cols) * tw, (idx // cols) * th))
        save_debug_grid.parent.mkdir(parents=True, exist_ok=True)
        grid.save(save_debug_grid)

    summary = {
        "frames_scanned": frames_scanned,
        "frames_with_detections": frames_with_hits,
        "raw_detections": total_raw_dets,
        "dropped_small_px": dropped_small,
        "unique_marker_ids": sorted(obs_by_marker.keys()),
    }
    return obs_by_marker, summary


def solve_aruco_sim3_from_observations(
    obs_by_marker: dict[int, list[dict[str, Any]]],
    *,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    marker_cfg: ArucoMarkerConfig,
    up_axis: Literal["z", "y"] = "z",
    min_views: int = 2,
    min_parallax_deg: float = 4.0,
    max_reproj_px: float = 2.5,
    max_square_ratio: float = 1.06,
    max_planarity_frac: float = 0.02,
    outlier_scale_rel_tol: float = 0.04,
    ground_normal_angle_deg: float = 12.0,
) -> dict[str, Any]:
    """Triangulate multi-scale ArUco markers and solve robust Sim(3) (metric scale, gravity-up, origin, yaw)."""
    per_marker: list[dict[str, Any]] = []
    valid_markers: list[dict[str, Any]] = []

    for mid in sorted(obs_by_marker.keys()):
        obs_list = obs_by_marker[mid]
        spec = marker_cfg.spec_for(mid)
        if len(obs_list) < min_views:
            per_marker.append({"id": mid, "size_m": spec.size_m, "plane": spec.plane, "status": "rejected_few_views", "num_views": len(obs_list)})
            continue

        w2cs = [o["w2c"] for o in obs_list]
        cam_centers = np.stack([o["c2w"][:3, 3] for o in obs_list], axis=0)
        corners_3d = np.zeros((4, 3), dtype=np.float64)
        reprojs = []
        inl_cnts = []
        pars = []
        ok_all = True
        for k in range(4):
            uvs_k = [o["corners_px"][k] for o in obs_list]
            Xk, r_px, n_inl, par_deg = triangulate_corner_multiview(
                w2cs, uvs_k, fx, fy, cx, cy,
                min_views=min_views, min_parallax_deg=min_parallax_deg, max_reproj_px=max_reproj_px,
            )
            if Xk is None:
                ok_all = False
                break
            corners_3d[k] = Xk
            reprojs.append(r_px)
            inl_cnts.append(n_inl)
            pars.append(par_deg)

        if not ok_all:
            per_marker.append(
                {
                    "id": mid,
                    "size_m": spec.size_m,
                    "plane": spec.plane,
                    "status": "rejected_triangulation",
                    "num_views": len(obs_list),
                }
            )
            continue

        # Single-marker geometric self-checks: squareness, diagonal ratio, coplanarity
        c0, c1, c2, c3 = corners_3d[0], corners_3d[1], corners_3d[2], corners_3d[3]
        edges_sfm = np.array(
            [
                np.linalg.norm(c1 - c0),
                np.linalg.norm(c2 - c1),
                np.linalg.norm(c3 - c2),
                np.linalg.norm(c0 - c3),
            ],
            dtype=np.float64,
        )
        diags_sfm = np.array([np.linalg.norm(c2 - c0), np.linalg.norm(c3 - c1)], dtype=np.float64)
        e_min, e_max = float(edges_sfm.min()), float(edges_sfm.max())
        d_min, d_max = float(diags_sfm.min()), float(diags_sfm.max())
        if e_min < 1e-8 or d_min < 1e-8:
            per_marker.append({"id": mid, "size_m": spec.size_m, "plane": spec.plane, "status": "rejected_geometry_degenerate"})
            continue

        edge_ratio = e_max / e_min
        diag_ratio = d_max / d_min
        e_med = float(np.median(edges_sfm))

        # Exact front-face outward normal from OpenCV clockwise corners: (c3 - c0) x (c1 - c0)
        n_a = np.cross(c3 - c0, c1 - c0)
        n_b = np.cross(c1 - c2, c3 - c2)
        n_raw = n_a + n_b
        n_norm = float(np.linalg.norm(n_raw))
        if n_norm < 1e-12:
            per_marker.append({"id": mid, "size_m": spec.size_m, "plane": spec.plane, "status": "rejected_geometry_collinear"})
            continue
        normal = n_raw / n_norm

        center = corners_3d.mean(axis=0)
        planarity_err = float(np.max(np.abs((corners_3d - center[None, :]) @ normal))) / e_med

        # Verify front-face normal faces observing cameras
        to_cams = cam_centers - center[None, :]
        to_cams /= np.maximum(1e-8, np.linalg.norm(to_cams, axis=1, keepdims=True))
        cam_dot = float(np.mean(to_cams @ normal))

        if edge_ratio > max_square_ratio or diag_ratio > max_square_ratio or planarity_err > max_planarity_frac or cam_dot <= 0.0:
            reasons = []
            if edge_ratio > max_square_ratio:
                reasons.append(f"edge_ratio={edge_ratio:.3f}>{max_square_ratio}")
            if diag_ratio > max_square_ratio:
                reasons.append(f"diag_ratio={diag_ratio:.3f}>{max_square_ratio}")
            if planarity_err > max_planarity_frac:
                reasons.append(f"planarity={planarity_err:.4f}>{max_planarity_frac}")
            if cam_dot <= 0.0:
                reasons.append(f"backfacing_cam_dot={cam_dot:.3f}")
            per_marker.append(
                {
                    "id": mid,
                    "size_m": spec.size_m,
                    "plane": spec.plane,
                    "status": "rejected_geometry",
                    "reason": ", ".join(reasons),
                    "num_views": int(min(inl_cnts)),
                }
            )
            continue

        # 6-segment robust edge length (4 sides + 2 diagonals / sqrt(2))
        six_segs = np.concatenate((edges_sfm, diags_sfm / math.sqrt(2.0)))
        edge_sfm_robust = float(np.median(six_segs))
        scale_m = float(spec.size_m) / edge_sfm_robust
        reproj_med = float(np.mean(reprojs))
        n_views_eff = int(min(inl_cnts))
        q_square = 1.0 / max(1.0, edge_ratio * diag_ratio)
        weight = (math.sqrt(float(n_views_eff)) * float(spec.size_m) * q_square) / (max(0.25, reproj_med) ** 2)

        rec = {
            "id": mid,
            "size_m": float(spec.size_m),
            "plane": spec.plane,
            "status": "valid",
            "num_views": n_views_eff,
            "reproj_px": round(reproj_med, 4),
            "max_parallax_deg": round(float(min(pars)), 2),
            "edge_ratio": round(edge_ratio, 4),
            "diag_ratio": round(diag_ratio, 4),
            "planarity_frac": round(planarity_err, 5),
            "edge_sfm": edge_sfm_robust,
            "scale_m_per_sfm": scale_m,
            "weight": weight,
            "center_sfm": center,
            "normal_sfm": normal,
            "corners_sfm": corners_3d,
            "x_dir_sfm": (c1 - c0) / max(1e-12, float(np.linalg.norm(c1 - c0))),
        }
        valid_markers.append(rec)
        per_marker.append(rec)

    if not valid_markers:
        raise RuntimeError(
            "No valid 3D ArUco markers survived multi-view triangulation & geometric verification. "
            f"Summary: {[ {k: m.get(k) for k in ('id', 'status', 'reason', 'num_views')} for m in per_marker ]}"
        )

    # 1. Multi-scale robust weighted global scale s* with MAD / relative outlier rejection
    scales_all = np.array([m["scale_m_per_sfm"] for m in valid_markers], dtype=np.float64)
    weights_all = np.array([m["weight"] for m in valid_markers], dtype=np.float64)

    # Weighted median initialization
    order_s = np.argsort(scales_all)
    cum_w = np.cumsum(weights_all[order_s])
    s_med = float(scales_all[order_s[int(np.searchsorted(cum_w, 0.5 * cum_w[-1]))]])

    scale_inliers: list[dict[str, Any]] = []
    scale_outliers: list[int] = []
    if len(valid_markers) >= 3:
        rel_dev = np.abs(scales_all - s_med) / max(1e-12, s_med)
        mad_rel = float(np.median(rel_dev))
        thresh = max(float(outlier_scale_rel_tol), 3.0 * 1.4826 * mad_rel)
        for m_rec, rd in zip(valid_markers, rel_dev):
            if float(rd) <= thresh:
                scale_inliers.append(m_rec)
            else:
                m_rec["status"] = "rejected_scale_outlier"
                m_rec["reason"] = f"scale_rel_dev={rd * 100.0:.2f}% > {thresh * 100.0:.2f}% (possible wrong marker size)"
                scale_outliers.append(int(m_rec["id"]))
        if not scale_inliers:
            scale_inliers = list(valid_markers)
    else:
        scale_inliers = list(valid_markers)

    # IRLS Huber-weighted scale refinement across surviving markers
    s_in = np.array([m["scale_m_per_sfm"] for m in scale_inliers], dtype=np.float64)
    w_in = np.array([m["weight"] for m in scale_inliers], dtype=np.float64)
    s_star = float(np.sum(w_in * s_in) / max(1e-12, np.sum(w_in)))
    if len(s_in) >= 2:
        for _ in range(6):
            r = np.abs(s_in - s_star) / max(1e-12, s_star)
            delta = 0.01
            huber_w = np.where(r <= delta, 1.0, delta / np.maximum(r, 1e-12))
            w_eff = w_in * huber_w
            s_star = float(np.sum(w_eff * s_in) / max(1e-12, np.sum(w_eff)))

    scale_cv_pct = float(np.std(s_in) / max(1e-12, np.mean(s_in)) * 100.0) if len(s_in) >= 2 else 0.0

    # 2. Multi-marker ground plane fitting (excludes wall/tilted markers automatically!)
    ground_cands = [m for m in scale_inliers if m["plane"] == "ground"]
    if not ground_cands:
        ground_cands = [m for m in scale_inliers if m["plane"] == "any"] or list(scale_inliers)

    # Reject tilted / accidentally unlabelled wall markers deviating > ground_normal_angle_deg from consensus normal
    if len(ground_cands) >= 2:
        # Pick consensus normal via highest weighted angular support
        best_support = -1.0
        n_seed = ground_cands[0]["normal_sfm"]
        cos_gate = math.cos(math.radians(float(ground_normal_angle_deg)))
        for cand in ground_cands:
            nc = cand["normal_sfm"]
            sup = sum(m["weight"] for m in ground_cands if float(np.dot(m["normal_sfm"], nc)) >= cos_gate)
            if sup > best_support:
                best_support = sup
                n_seed = nc
        n_avg = np.zeros(3, dtype=np.float64)
        ground_inliers = []
        for m in ground_cands:
            ang_deg = math.degrees(math.acos(float(np.clip(np.dot(m["normal_sfm"], n_seed), -1.0, 1.0))))
            if ang_deg <= float(ground_normal_angle_deg):
                ground_inliers.append(m)
                n_avg += m["weight"] * m["normal_sfm"]
            else:
                m["ground_plane_used"] = False
                m["ground_plane_note"] = f"excluded_from_ground_normal (tilt={ang_deg:.1f}deg > {ground_normal_angle_deg}deg)"
        n_avg /= max(1e-12, float(np.linalg.norm(n_avg)))
    else:
        ground_inliers = list(ground_cands)
        n_avg = ground_inliers[0]["normal_sfm"].copy()

    for m in ground_inliers:
        m["ground_plane_used"] = True

    # Fit large-baseline weighted SVD plane across all 4*M ground corners when span > 1.5 * max_size
    ground_fit_mode = "single_marker_normal"
    up_sfm = n_avg.copy()
    if len(ground_inliers) >= 2:
        g_centers = np.stack([m["center_sfm"] for m in ground_inliers], axis=0)
        d_span = float(np.max(np.linalg.norm(g_centers[:, None, :] - g_centers[None, :, :], axis=-1)))
        max_sz_sfm = max(m["edge_sfm"] for m in ground_inliers)
        if d_span > 1.5 * max_sz_sfm:
            pts_list = []
            w_pts = []
            for m in ground_inliers:
                pts_list.append(m["corners_sfm"])
                w_pts.extend([m["weight"]] * 4)
            P_all = np.concatenate(pts_list, axis=0)  # [4M, 3]
            W_all = np.asarray(w_pts, dtype=np.float64)
            W_all /= max(1e-12, float(np.sum(W_all)))
            p_mean = np.sum(P_all * W_all[:, None], axis=0)
            P_c = (P_all - p_mean[None, :]) * np.sqrt(W_all)[:, None]
            _, _, vt = np.linalg.svd(P_c, full_matrices=False)
            u_svd = vt[-1]
            # Lock sign strictly to marker front-face normal n_avg (NEVER upside down!)
            if float(np.dot(u_svd, n_avg)) < 0.0:
                u_svd = -u_svd
            up_sfm = u_svd / max(1e-12, float(np.linalg.norm(u_svd)))
            ground_fit_mode = "multi_marker_svd_plane"
        else:
            ground_fit_mode = "multi_marker_weighted_normal"

    # 3. Reproducible origin & horizontal +X axis from origin marker
    origin_marker = None
    if marker_cfg.origin_id is not None:
        for m in ground_inliers:
            if int(m["id"]) == int(marker_cfg.origin_id):
                origin_marker = m
                break
    if origin_marker is None:
        # Largest physical ground marker (tie-break smallest ID)
        origin_marker = max(ground_inliers, key=lambda m: (m["size_m"], -int(m["id"])))

    # Ground plane height offset from weighted mean of ground marker corners
    g_pts_all = np.concatenate([m["corners_sfm"] for m in ground_inliers], axis=0)
    g_w_all = np.array([m["weight"] for m in ground_inliers for _ in range(4)], dtype=np.float64)
    g_w_all /= max(1e-12, float(np.sum(g_w_all)))
    ground_d = float(np.sum((g_pts_all @ up_sfm) * g_w_all))
    c_orig = origin_marker["center_sfm"]
    origin_sfm = c_orig + (ground_d - float(np.dot(c_orig, up_sfm))) * up_sfm

    x_proj = origin_marker["x_dir_sfm"] - float(np.dot(origin_marker["x_dir_sfm"], up_sfm)) * up_sfm
    if float(np.linalg.norm(x_proj)) < 1e-6:
        fb = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(up_sfm[0]) < 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
        x_proj = fb - float(np.dot(fb, up_sfm)) * up_sfm
    x_axis = x_proj / max(1e-12, float(np.linalg.norm(x_proj)))

    if up_axis == "y":
        y_axis = up_sfm
        z_axis = np.cross(x_axis, y_axis)
        z_axis /= max(1e-12, float(np.linalg.norm(z_axis)))
        R = np.stack((x_axis, y_axis, z_axis), axis=0)
    else:
        z_axis = up_sfm
        y_axis = np.cross(z_axis, x_axis)
        y_axis /= max(1e-12, float(np.linalg.norm(y_axis)))
        R = np.stack((x_axis, y_axis, z_axis), axis=0)

    # Guarantee strict SO(3) det = +1
    u_r, _, vt_r = np.linalg.svd(R)
    R = u_r @ vt_r
    if float(np.linalg.det(R)) < 0.0:
        u_r[:, 2] *= -1.0
        R = u_r @ vt_r

    t = -s_star * (R @ origin_sfm)
    S = np.eye(4, dtype=np.float64)
    S[:3, :3] = s_star * R
    S[:3, 3] = t
    S_inv = np.linalg.inv(S)

    # Serialize JSON-clean marker summaries
    markers_report = []
    for m in per_marker:
        rec_out = {
            k: (v.tolist() if isinstance(v, np.ndarray) else v)
            for k, v in m.items()
            if k not in ("x_dir_sfm", "corners_sfm")
        }
        if "corners_sfm" in m:
            rec_out["corners_sfm"] = np.asarray(m["corners_sfm"]).round(6).tolist()
        markers_report.append(rec_out)

    return {
        "status": "ok",
        "dict": marker_cfg.dict_name,
        "up_axis": up_axis,
        "metric_scale": float(s_star),
        "scale_cv_pct": round(scale_cv_pct, 4),
        "num_valid_markers": len(scale_inliers),
        "num_ground_markers": len(ground_inliers),
        "scale_outlier_ids": scale_outliers,
        "ground_fit_mode": ground_fit_mode,
        "origin_marker_id": int(origin_marker["id"]),
        "origin_sfm": origin_sfm.tolist(),
        "up_sfm": up_sfm.tolist(),
        "rotation_matrix": R.tolist(),
        "translation_m": t.tolist(),
        "sfm_to_metric": S.tolist(),
        "metric_to_sfm": S_inv.tolist(),
        "markers": markers_report,
    }


def calibrate_scene_from_aruco(
    images_dir: str | Path,
    transforms_path: str | Path,
    out_dir: str | Path,
    *,
    ply_path: str | Path | None = None,
    config_path: str | Path | None = None,
    dict_name: str | None = None,
    uniform_size_m: float | None = None,
    origin_id: int | None = None,
    up_axis: Literal["z", "y"] = "z",
    min_side_px: float = 18.0,
    min_views: int = 2,
    min_parallax_deg: float = 4.0,
    max_reproj_px: float = 2.5,
    apply_transform: bool = True,
) -> dict[str, Any]:
    """End-to-end multi-scale ArUco calibration: detect -> triangulate -> solve Sim(3) -> transform PLY & transforms."""
    from ..field.ply_io import transform_standard_ply_sim3, transform_transforms_json_sim3

    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    tf_p = Path(transforms_path)
    tf_raw = json.loads(tf_p.read_text(encoding="utf-8"))
    tf_info = load_transforms_json(tf_p)

    # Raw images on disk have original lens distortion (use undistorted_from_k1/k2 if 2DGS pre-undistorted them)
    k1_u = float(tf_raw.get("undistorted_from_k1", tf_raw.get("k1", 0.0)) or 0.0)
    k2_u = float(tf_raw.get("undistorted_from_k2", tf_raw.get("k2", 0.0)) or 0.0)

    marker_cfg = load_aruco_config(
        config_path=config_path,
        dict_name=dict_name,
        uniform_size_m=uniform_size_m,
        origin_id=origin_id,
    )

    debug_grid_p = out_p / "aruco_debug_grid.png"
    obs_by_marker, det_summary = detect_aruco_observations(
        images_dir,
        tf_info,
        dict_name=marker_cfg.dict_name,
        min_side_px=min_side_px,
        k1=k1_u,
        k2=k2_u,
        save_debug_grid=debug_grid_p,
    )

    res = solve_aruco_sim3_from_observations(
        obs_by_marker,
        fx=float(tf_info["fl_x"]),
        fy=float(tf_info["fl_y"]),
        cx=float(tf_info["cx"]),
        cy=float(tf_info["cy"]),
        marker_cfg=marker_cfg,
        up_axis=up_axis,
        min_views=min_views,
        min_parallax_deg=min_parallax_deg,
        max_reproj_px=max_reproj_px,
    )
    res["detection_summary"] = det_summary
    outputs: dict[str, str] = {}
    if debug_grid_p.is_file():
        outputs["aruco_debug_grid_png"] = str(debug_grid_p)

    S = np.asarray(res["sfm_to_metric"], dtype=np.float64)
    if apply_transform:
        tf_metric_p = out_p / "transforms_metric.json"
        transform_transforms_json_sim3(tf_p, tf_metric_p, S)
        outputs["transforms_metric_json"] = str(tf_metric_p)
        if ply_path is not None and Path(ply_path).is_file():
            ply_metric_p = out_p / "scene_metric.ply"
            ply_stats = transform_standard_ply_sim3(ply_path, ply_metric_p, S)
            outputs["scene_metric_ply"] = str(ply_metric_p)
            res["ply_transform"] = ply_stats

    calib_json_p = out_p / "aruco_calibration.json"
    outputs["aruco_calibration_json"] = str(calib_json_p)
    res["outputs"] = outputs
    calib_json_p.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    return res
