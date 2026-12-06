"""Strictly offline camera pose & focal evaluation against reference COLMAP sparse/0 (eval-only)."""
from dataclasses import dataclass
import io
import json
import math
from pathlib import Path, PurePosixPath
import struct
import urllib.request
import zipfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

_COLMAP_CAMERA_MODELS: dict[int, tuple[str, int]] = {
    0: ("SIMPLE_PINHOLE", 3),
    1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5),
    4: ("OPENCV", 8),
    5: ("OPENCV_FISHEYE", 8),
    6: ("FULL_OPENCV", 12),
    7: ("FOV", 5),
    8: ("SIMPLE_RADIAL_FISHEYE", 4),
    9: ("RADIAL_FISHEYE", 5),
    10: ("THIN_PRISM_FISHEYE", 12),
}

_MODEL_NAME_TO_ID = {v[0]: k for k, v in _COLMAP_CAMERA_MODELS.items()}

_SCENE_ZIP_URLS: dict[str, str] = {
    "garden": "https://storage.googleapis.com/gresearch/refraw360/360_v2.zip",
    "bicycle": "https://storage.googleapis.com/gresearch/refraw360/360_v2.zip",
    "bonsai": "https://storage.googleapis.com/gresearch/refraw360/360_v2.zip",
    "counter": "https://storage.googleapis.com/gresearch/refraw360/360_v2.zip",
    "kitchen": "https://storage.googleapis.com/gresearch/refraw360/360_v2.zip",
    "room": "https://storage.googleapis.com/gresearch/refraw360/360_v2.zip",
    "stump": "https://storage.googleapis.com/gresearch/refraw360/360_v2.zip",
    "flowers": "https://storage.googleapis.com/gresearch/refraw360/360_extra_scenes.zip",
    "treehill": "https://storage.googleapis.com/gresearch/refraw360/360_extra_scenes.zip",
}


@dataclass(frozen=True)
class ColmapCamera:
    camera_id: int
    model: str
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    k1: float
    k2: float
    params: tuple[float, ...]


@dataclass(frozen=True)
class ColmapImage:
    image_id: int
    camera_id: int
    name: str
    R_w2c: np.ndarray  # [3, 3] float64
    t_w2c: np.ndarray  # [3] float64
    R_c2w: np.ndarray  # [3, 3] float64
    C_world: np.ndarray  # [3] float64


def _extract_intrinsics_and_dist(model: str, params: tuple[float, ...]) -> tuple[float, float, float, float, float, float]:
    if model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "SIMPLE_RADIAL_FISHEYE"):
        fx = fy = float(params[0])
        cx, cy = float(params[1]), float(params[2])
        k1 = float(params[3]) if len(params) >= 4 else 0.0
        k2 = 0.0
    elif model in ("RADIAL", "RADIAL_FISHEYE"):
        fx = fy = float(params[0])
        cx, cy = float(params[1]), float(params[2])
        k1 = float(params[3]) if len(params) >= 4 else 0.0
        k2 = float(params[4]) if len(params) >= 5 else 0.0
    elif model == "FOV":
        fx, fy, cx, cy = float(params[0]), float(params[1]), float(params[2]), float(params[3])
        k1 = float(params[4]) if len(params) >= 5 else 0.0
        k2 = 0.0
    else:
        fx, fy, cx, cy = float(params[0]), float(params[1]), float(params[2]), float(params[3])
        k1 = float(params[4]) if len(params) >= 5 else 0.0
        k2 = float(params[5]) if len(params) >= 6 else 0.0
    return fx, fy, cx, cy, k1, k2


def _qvec_to_rotmat(qw: float, qx: float, qy: float, qz: float) -> np.ndarray:
    n = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    qw, qx, qy, qz = qw / n, qx / n, qy / n, qz / n
    yy, zz = qy * qy, qz * qz
    xx = qx * qx
    wx, wy, wz = qw * qx, qw * qy, qw * qz
    xy, xz, yz = qx * qy, qx * qz, qy * qz
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )


def _rotmat_to_qvec(R: np.ndarray) -> tuple[float, float, float, float]:
    tr = float(np.trace(R))
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        qw = 0.25 * s
        qx = (R[2, 1] - R[1, 2]) / s
        qy = (R[0, 2] - R[2, 0]) / s
        qz = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        qw = (R[2, 1] - R[1, 2]) / s
        qx = 0.25 * s
        qy = (R[0, 1] + R[1, 0]) / s
        qz = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        qw = (R[0, 2] - R[2, 0]) / s
        qx = (R[0, 1] + R[1, 0]) / s
        qy = 0.25 * s
        qz = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        qw = (R[1, 0] - R[0, 1]) / s
        qx = (R[0, 2] + R[2, 0]) / s
        qy = (R[1, 2] + R[2, 1]) / s
        qz = 0.25 * s
    n = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if n < 1e-12:
        return 1.0, 0.0, 0.0, 0.0
    return qw / n, qx / n, qy / n, qz / n


def read_colmap_cameras_bin(path: str | Path) -> dict[int, ColmapCamera]:
    cams: dict[int, ColmapCamera] = {}
    with open(path, "rb") as f:
        (num_cams,) = struct.unpack("<Q", f.read(8))
        for _ in range(num_cams):
            cam_id, model_id, width, height = struct.unpack("<IiQQ", f.read(24))
            model_name, num_params = _COLMAP_CAMERA_MODELS[int(model_id)]
            params = struct.unpack(f"<{num_params}d", f.read(8 * num_params))
            fx, fy, cx, cy, k1, k2 = _extract_intrinsics_and_dist(model_name, params)
            cams[int(cam_id)] = ColmapCamera(
                camera_id=int(cam_id),
                model=model_name,
                width=int(width),
                height=int(height),
                fx=fx,
                fy=fy,
                cx=cx,
                cy=cy,
                k1=k1,
                k2=k2,
                params=tuple(float(p) for p in params),
            )
    return cams


def read_colmap_cameras_txt(path: str | Path) -> dict[int, ColmapCamera]:
    cams: dict[int, ColmapCamera] = {}
    with open(path, encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            elems = line.split()
            cam_id = int(elems[0])
            model_name = elems[1]
            width = int(elems[2])
            height = int(elems[3])
            params = tuple(float(x) for x in elems[4:])
            fx, fy, cx, cy, k1, k2 = _extract_intrinsics_and_dist(model_name, params)
            cams[cam_id] = ColmapCamera(
                camera_id=cam_id,
                model=model_name,
                width=width,
                height=height,
                fx=fx,
                fy=fy,
                cx=cx,
                cy=cy,
                k1=k1,
                k2=k2,
                params=params,
            )
    return cams


def read_colmap_images_bin(path: str | Path) -> dict[int, ColmapImage]:
    imgs: dict[int, ColmapImage] = {}
    with open(path, "rb") as f:
        (num_imgs,) = struct.unpack("<Q", f.read(8))
        for _ in range(num_imgs):
            props = struct.unpack("<I7dI", f.read(64))
            img_id = int(props[0])
            qw, qx, qy, qz = props[1], props[2], props[3], props[4]
            t_w2c = np.array([props[5], props[6], props[7]], dtype=np.float64)
            cam_id = int(props[8])
            name_bytes = bytearray()
            while True:
                ch = f.read(1)
                if not ch or ch == b"\x00":
                    break
                name_bytes.extend(ch)
            name = name_bytes.decode("utf-8", errors="replace")
            (num_pts2d,) = struct.unpack("<Q", f.read(8))
            if num_pts2d > 0:
                f.seek(24 * int(num_pts2d), io.SEEK_CUR)
            R_w2c = _qvec_to_rotmat(qw, qx, qy, qz)
            R_c2w = R_w2c.T
            C_world = -(R_c2w @ t_w2c)
            imgs[img_id] = ColmapImage(
                image_id=img_id,
                camera_id=cam_id,
                name=name,
                R_w2c=R_w2c,
                t_w2c=t_w2c,
                R_c2w=R_c2w,
                C_world=C_world,
            )
    return imgs


def read_colmap_images_txt(path: str | Path) -> dict[int, ColmapImage]:
    imgs: dict[int, ColmapImage] = {}
    with open(path, encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if ln.strip() and not ln.strip().startswith("#")]
    for i in range(0, len(lines), 2):
        elems = lines[i].split()
        img_id = int(elems[0])
        qw, qx, qy, qz = float(elems[1]), float(elems[2]), float(elems[3]), float(elems[4])
        t_w2c = np.array([float(elems[5]), float(elems[6]), float(elems[7])], dtype=np.float64)
        cam_id = int(elems[8])
        name = " ".join(elems[9:])
        R_w2c = _qvec_to_rotmat(qw, qx, qy, qz)
        R_c2w = R_w2c.T
        C_world = -(R_c2w @ t_w2c)
        imgs[img_id] = ColmapImage(
            image_id=img_id,
            camera_id=cam_id,
            name=name,
            R_w2c=R_w2c,
            t_w2c=t_w2c,
            R_c2w=R_c2w,
            C_world=C_world,
        )
    return imgs


def load_colmap_sparse(sparse_dir: str | Path) -> tuple[dict[int, ColmapCamera], dict[int, ColmapImage]]:
    sdir = Path(sparse_dir)
    if (sdir / "cameras.bin").is_file() and (sdir / "images.bin").is_file():
        return read_colmap_cameras_bin(sdir / "cameras.bin"), read_colmap_images_bin(sdir / "images.bin")
    if (sdir / "cameras.txt").is_file() and (sdir / "images.txt").is_file():
        return read_colmap_cameras_txt(sdir / "cameras.txt"), read_colmap_images_txt(sdir / "images.txt")
    raise FileNotFoundError(f"Expected cameras.bin+images.bin or .txt under {sdir}")


def _write_colmap_sparse_bin(
    out_dir: str | Path,
    cameras: list[ColmapCamera],
    images: list[ColmapImage],
) -> None:
    """Helper used in tests to write valid binary COLMAP cameras.bin & images.bin."""
    odir = Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)
    with open(odir / "cameras.bin", "wb") as fc:
        fc.write(struct.pack("<Q", len(cameras)))
        for c in cameras:
            mid = _MODEL_NAME_TO_ID[c.model]
            fc.write(struct.pack("<IiQQ", c.camera_id, mid, c.width, c.height))
            fc.write(struct.pack(f"<{len(c.params)}d", *c.params))
    with open(odir / "images.bin", "wb") as fi:
        fi.write(struct.pack("<Q", len(images)))
        for im in images:
            qw, qx, qy, qz = _rotmat_to_qvec(im.R_w2c)
            tx, ty, tz = float(im.t_w2c[0]), float(im.t_w2c[1]), float(im.t_w2c[2])
            fi.write(struct.pack("<I7dI", im.image_id, qw, qx, qy, qz, tx, ty, tz, im.camera_id))
            fi.write(im.name.encode("utf-8") + b"\x00")
            fi.write(struct.pack("<Q", 0))


def _umeyama_sim3_np(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Closed-form float64 7-DoF Sim(3): dst ≈ scale * (R @ src.T).T + t."""
    n = src.shape[0]
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    ds = src - mu_s
    dd = dst - mu_d
    var_s = float(np.mean(np.sum(ds * ds, axis=1)))
    if var_s < 1e-14 or n < 2:
        return 1.0, np.eye(3, dtype=np.float64), mu_d - mu_s
    cov = (dd.T @ ds) / float(n)
    U, S, Vt = np.linalg.svd(cov)
    det_sign = 1.0 if np.linalg.det(U @ Vt) >= 0.0 else -1.0
    D = np.diag([1.0, 1.0, det_sign])
    R = U @ D @ Vt
    scale = max(1e-8, float(np.sum(S * np.diag(D)) / var_s))
    t = mu_d - scale * (R @ mu_s)
    return scale, R, t


def _align_sim3_robust(
    c_pred: np.ndarray,
    c_ref: np.ndarray,
    *,
    iters: int = 256,
    seed: int = 42,
) -> tuple[float, np.ndarray, np.ndarray, float]:
    """Robust 3-point RANSAC + inlier Umeyama refinement against outlier camera drift."""
    s_all, R_all, t_all = _umeyama_sim3_np(c_pred, c_ref)
    pred_all = s_all * (c_pred @ R_all.T) + t_all
    all_rmse = float(np.sqrt(np.mean(np.sum((pred_all - c_ref) ** 2, axis=1))))

    n = c_pred.shape[0]
    if n < 6:
        return s_all, R_all, t_all, all_rmse

    ref_rad = max(1e-6, float(np.median(np.linalg.norm(c_ref - c_ref.mean(axis=0), axis=1))))
    thresh = max(1e-6, 0.04 * ref_rad)
    rng = np.random.default_rng(seed)

    best_score = -1e18
    best_model = (s_all, R_all, t_all)
    # Seed candidates with full fit + deterministic RANSAC triples
    triples = [rng.choice(n, size=3, replace=False) for _ in range(iters)]
    cands: list[tuple[float, np.ndarray, np.ndarray]] = [(s_all, R_all, t_all)]
    for tri in triples:
        cands.append(_umeyama_sim3_np(c_pred[tri], c_ref[tri]))

    for sc, Rc, tc in cands:
        pred = sc * (c_pred @ Rc.T) + tc
        errs = np.linalg.norm(pred - c_ref, axis=1)
        inl_cnt = int(np.sum(errs < thresh))
        huber = float(np.sum(np.minimum(errs, thresh)))
        score = float(inl_cnt) * thresh - 0.2 * huber
        if score > best_score:
            best_score = score
            best_model = (sc, Rc, tc)

    sc, Rc, tc = best_model
    pred = sc * (c_pred @ Rc.T) + tc
    errs = np.linalg.norm(pred - c_ref, axis=1)
    med_e = float(np.median(errs))
    inl_mask = errs <= max(1e-6, 3.0 * med_e)
    if int(np.sum(inl_mask)) >= 3:
        s_ref, R_ref, t_ref = _umeyama_sim3_np(c_pred[inl_mask], c_ref[inl_mask])
        pred_inl = s_ref * (c_pred @ R_ref.T) + t_ref
        # Accept robust refinement if it improves median translation error
        if float(np.median(np.linalg.norm(pred_inl - c_ref, axis=1))) <= med_e + 1e-9:
            return s_ref, R_ref, t_ref, all_rmse
    return sc, Rc, tc, all_rmse


def _geodesic_deg(R_a: np.ndarray, R_b: np.ndarray) -> float:
    tr = float(np.trace(R_a.T @ R_b))
    c = max(-1.0, min(1.0, 0.5 * (tr - 1.0)))
    return math.degrees(math.acos(c))


def _pairwise_rra_rta(
    R_w2c_pred: np.ndarray,
    C_pred: np.ndarray,
    R_w2c_ref: np.ndarray,
    C_ref: np.ndarray,
    ref_radius: float,
    max_pairs: int = 20_000,
    seed: int = 42,
) -> tuple[float, float, float, float, float, float, int]:
    """Compute pairwise Relative Rotation Accuracy & Relative Translation Accuracy at 1/3/5 deg."""
    n = R_w2c_pred.shape[0]
    if n < 2:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0

    ii, jj = np.triu_indices(n, k=1)
    m = len(ii)
    if m > max_pairs:
        rng = np.random.default_rng(seed)
        sel = rng.choice(m, size=max_pairs, replace=False)
        ii, jj = ii[sel], jj[sel]

    # Pairwise relative rotations: R_rel = R_w2c[j] @ R_w2c[i]^T
    Rp_rel = np.einsum("kij,klj->kil", R_w2c_pred[jj], R_w2c_pred[ii])
    Rr_rel = np.einsum("kij,klj->kil", R_w2c_ref[jj], R_w2c_ref[ii])
    dR = np.einsum("kji,kjl->kil", Rr_rel, Rp_rel)
    traces = np.trace(dR, axis1=1, axis2=2)
    cos_r = np.clip(0.5 * (traces - 1.0), -1.0, 1.0)
    r_err = np.degrees(np.arccos(cos_r))

    # Pairwise relative translation unit ray in cam_i frame: u_ij = normalize(R_w2c[i] @ (C_j - C_i))
    dv_ref = C_ref[jj] - C_ref[ii]
    base_len = np.linalg.norm(dv_ref, axis=1)
    valid_t = base_len > max(1e-8, 0.05 * ref_radius)
    if np.any(valid_t):
        vi, vj = ii[valid_t], jj[valid_t]
        vp = np.einsum("kij,kj->ki", R_w2c_pred[vi], C_pred[vj] - C_pred[vi])
        vr = np.einsum("kij,kj->ki", R_w2c_ref[vi], C_ref[vj] - C_ref[vi])
        vp_n = np.linalg.norm(vp, axis=1, keepdims=True)
        vr_n = np.linalg.norm(vr, axis=1, keepdims=True)
        good = (vp_n[:, 0] > 1e-10) & (vr_n[:, 0] > 1e-10)
        if np.any(good):
            dots = np.sum((vp[good] / vp_n[good]) * (vr[good] / vr_n[good]), axis=1)
            t_err = np.degrees(np.arccos(np.clip(dots, -1.0, 1.0)))
        else:
            t_err = np.array([], dtype=np.float64)
    else:
        t_err = np.array([], dtype=np.float64)

    def _acc(arr: np.ndarray, deg: float) -> float:
        return round(100.0 * float(np.mean(arr <= deg)), 2) if arr.size > 0 else 0.0

    return (
        _acc(r_err, 1.0),
        _acc(r_err, 3.0),
        _acc(r_err, 5.0),
        _acc(t_err, 1.0),
        _acc(t_err, 3.0),
        _acc(t_err, 5.0),
        int(len(ii)),
    )


def _color_for_err(deg: float) -> tuple[int, int, int]:
    if deg <= 1.0:
        return (34, 150, 72)      # green
    if deg <= 5.0:
        return (217, 130, 18)     # amber
    return (210, 45, 45)          # red


def save_pose_comparison_png(
    out_path: str | Path,
    c_ref_aligned: np.ndarray,
    c_pred_aligned: np.ndarray,
    R_ref_c2w: np.ndarray,
    R_pred_c2w_aligned: np.ndarray,
    rot_errs: np.ndarray,
    view_indices: list[int],
    summary: dict,
    *,
    segment_size: int = 48,
) -> Path:
    """Render a clean pure-PIL 3-panel trajectory + error comparison chart."""
    w_img, h_img = 1800, 920
    header_h = 130
    panel_w = 600
    panel_h = h_img - header_h
    img = Image.new("RGB", (w_img, h_img), (250, 251, 253))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()

    # PCA frame on reference camera centers so top-down & side views show clear loop shape
    c_mean = c_ref_aligned.mean(axis=0)
    cr = c_ref_aligned - c_mean
    cp = c_pred_aligned - c_mean
    _, _, vt = np.linalg.svd(cr if cr.shape[0] >= 3 else np.vstack([cr, np.eye(3)]), full_matrices=False)
    cr_pca = cr @ vt.T
    cp_pca = cp @ vt.T

    # Isometric 3D projection matrix for top-right subpanel
    yaw, pitch = math.radians(35.0), math.radians(28.0)
    R_iso = np.array(
        [
            [math.cos(yaw), -math.sin(yaw), 0.0],
            [math.sin(yaw) * math.sin(pitch), math.cos(yaw) * math.sin(pitch), math.cos(pitch)],
        ],
        dtype=np.float64,
    )

    # Header banner
    draw.rectangle([0, 0, w_img, header_h], fill=(24, 30, 42))
    m_line1 = (
        f"JSTP-3DGS Offline Pose Evaluation (Eval-Only vs COLMAP sparse/0) | "
        f"Matched: {summary['num_matched']}/{summary['num_ref_total']} | "
        f"Rot med/P90/max: {summary['rot_err_deg_median']:.2f} / {summary['rot_err_deg_p90']:.2f} / {summary['rot_err_deg_max']:.2f} deg"
    )
    m_line2 = (
        f"RRA@1/3/5: {summary['rra_1deg']:.1f}% / {summary['rra_3deg']:.1f}% / {summary['rra_5deg']:.1f}% | "
        f"RTA@1/3/5: {summary['rta_1deg']:.1f}% / {summary['rta_3deg']:.1f}% / {summary['rta_5deg']:.1f}% | "
        f"ATE med/P90: {summary['ate_pct_median']:.2f}% / {summary['ate_pct_p90']:.2f}% radius"
    )
    m_line3 = (
        f"Focal: pred={summary['pred_fx_px']:.1f}px vs ref={summary['ref_fx_at_pred_w']:.1f}px "
        f"(err={summary['focal_rel_err_pct']:+.2f}%, model={summary['ref_camera_model']}, k1={summary['ref_k1']:.4f}) | "
        f"Legend: BLUE=Ref COLMAP | GREEN<=1deg | AMBER<=5deg | RED>5deg"
    )
    draw.text((24, 18), m_line1, fill=(245, 248, 255), font=font)
    draw.text((24, 48), m_line2, fill=(185, 225, 255), font=font)
    draw.text((24, 78), m_line3, fill=(215, 222, 232), font=font)

    def _draw_2d_proj_panel(
        px0: int,
        py0: int,
        pw: int,
        ph: int,
        pts_ref_2d: np.ndarray,
        pts_pred_2d: np.ndarray,
        dir_ref_2d: np.ndarray,
        title: str,
    ) -> None:
        draw.rectangle([px0 + 10, py0 + 10, px0 + pw - 10, py0 + ph - 10], outline=(210, 215, 225), fill=(255, 255, 255))
        draw.text((px0 + 24, py0 + 18), title, fill=(35, 42, 54), font=font)
        # Robust bounding box based on reference + clipped pred outliers (within 3x ref span) so one outlier doesn't crush the plot
        r_min, r_max = pts_ref_2d.min(axis=0), pts_ref_2d.max(axis=0)
        r_span = np.maximum(r_max - r_min, 1e-4)
        p_clamped = np.clip(pts_pred_2d, r_min - 0.5 * r_span, r_max + 0.5 * r_span)
        both = np.vstack([pts_ref_2d, p_clamped])
        bmin, bmax = both.min(axis=0), both.max(axis=0)
        pad_px = 48
        uw, uh = max(10, pw - 20 - 2 * pad_px), max(10, ph - 45 - 2 * pad_px)
        span = np.maximum(bmax - bmin, 1e-6)
        sc = min(uw / span[0], uh / span[1])
        cx_box = px0 + pw * 0.5
        cy_box = py0 + 25 + ph * 0.5
        mid = 0.5 * (bmin + bmax)

        def _map(xy: np.ndarray) -> list[tuple[float, float]]:
            sx = cx_box + (xy[:, 0] - mid[0]) * sc
            sy = cy_box - (xy[:, 1] - mid[1]) * sc
            return [(float(x), float(y)) for x, y in zip(sx, sy)]

        ref_px = _map(pts_ref_2d)
        pred_px = _map(pts_pred_2d)

        # Error connectors
        for (rx, ry), (px, py), deg in zip(ref_px, pred_px, rot_errs):
            if 0 <= px <= w_img and header_h <= py <= h_img:
                draw.line([(rx, ry), (px, py)], fill=(230, 180, 180) if deg > 5.0 else (210, 220, 232), width=1)

        # Reference polyline + ticks
        if len(ref_px) >= 2:
            draw.line(ref_px, fill=(38, 102, 208), width=2)
        stride_t = max(1, len(ref_px) // 24)
        for idx in range(0, len(ref_px), stride_t):
            rx, ry = ref_px[idx]
            dx, dy = dir_ref_2d[idx, 0], -dir_ref_2d[idx, 1]
            dn = max(1e-6, math.hypot(dx, dy))
            draw.line([(rx, ry), (rx + 12.0 * dx / dn, ry + 12.0 * dy / dn)], fill=(38, 102, 208), width=1)

        # Predicted points colored by rotation error
        for (px, py), deg in zip(pred_px, rot_errs):
            col = _color_for_err(float(deg))
            r_pt = 3 if deg <= 5.0 else 4
            draw.ellipse([px - r_pt, py - r_pt, px + r_pt, py + r_pt], fill=col)

    # Panel 1: Top-Down (PC1 vs PC2)
    fwd_ref_world = R_ref_c2w[:, :, 2]
    fwd_ref_pca = fwd_ref_world @ vt.T
    _draw_2d_proj_panel(
        0, header_h, panel_w, panel_h,
        cr_pca[:, :2], cp_pca[:, :2], fwd_ref_pca[:, :2],
        "Top-Down Trajectory (PCA PC1 vs PC2)",
    )

    # Panel 2: Side Elevation (PC1 vs PC3)
    _draw_2d_proj_panel(
        panel_w, header_h, panel_w, panel_h,
        cr_pca[:, [0, 2]], cp_pca[:, [0, 2]], fwd_ref_pca[:, [0, 2]],
        "Side Elevation (PCA PC1 vs PC3)",
    )

    # Panel 3 top half: Isometric 3D view
    top_h = int(panel_h * 0.56)
    bot_h = panel_h - top_h
    cr_iso = cr_pca @ R_iso.T
    cp_iso = cp_pca @ R_iso.T
    fwd_iso = fwd_ref_pca @ R_iso.T
    _draw_2d_proj_panel(
        2 * panel_w, header_h, panel_w, top_h,
        cr_iso, cp_iso, fwd_iso,
        "3D Isometric Trajectory Overview",
    )

    # Panel 3 bottom half: Per-view rotation error bar/sparkline ordered by view_index
    bx0, by0, bw, bh = 2 * panel_w + 10, header_h + top_h + 6, panel_w - 20, bot_h - 16
    draw.rectangle([bx0, by0, bx0 + bw, by0 + bh], outline=(210, 215, 225), fill=(255, 255, 255))
    draw.text((bx0 + 14, by0 + 8), f"Per-View Rotation Error (deg) | dashed = {segment_size}-view seams", fill=(35, 42, 54), font=font)
    gx0, gy0, gw, gh = bx0 + 38, by0 + 30, bw - 56, bh - 52
    y_cap = max(5.0, min(30.0, float(np.percentile(rot_errs, 95) * 1.25) if rot_errs.size > 0 else 10.0))
    draw.line([(gx0, gy0), (gx0, gy0 + gh), (gx0 + gw, gy0 + gh)], fill=(120, 128, 140), width=1)
    for ref_deg in (1.0, 5.0):
        if ref_deg <= y_cap:
            yy = gy0 + gh - (ref_deg / y_cap) * gh
            draw.line([(gx0, yy), (gx0 + gw, yy)], fill=(180, 215, 185) if ref_deg == 1.0 else (235, 200, 160), width=1)
            draw.text((bx0 + 6, yy - 5), f"{ref_deg:.0f}d", fill=(100, 108, 120), font=font)

    order = np.argsort(np.array(view_indices))
    n_ord = len(order)
    max_vid = max([1] + view_indices)
    if segment_size > 0:
        for s_v in range(segment_size, max_vid + 1, segment_size):
            xx = gx0 + (float(s_v) / float(max(1, max_vid))) * gw
            draw.line([(xx, gy0), (xx, gy0 + gh)], fill=(205, 210, 220), width=1)

    for oi in order:
        vid = view_indices[oi]
        deg = float(rot_errs[oi])
        xx = gx0 + (float(vid) / float(max(1, max_vid))) * gw
        yy = gy0 + gh - min(1.0, deg / y_cap) * gh
        col = _color_for_err(deg)
        draw.line([(xx, gy0 + gh), (xx, yy)], fill=col, width=max(1, int(gw // max(1, n_ord))))

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_p)
    return out_p


def eval_poses(
    pred_transforms_path: str | Path,
    ref_colmap_dir: str | Path,
    *,
    out_json: str | Path | None = None,
    out_plot: str | Path | None = None,
    segment_size: int = 48,
) -> dict:
    """Compare predicted transforms.json against reference COLMAP sparse/0 and write report + plot."""
    t_path = Path(pred_transforms_path)
    tf = json.loads(t_path.read_text(encoding="utf-8"))
    cams_ref, imgs_ref = load_colmap_sparse(ref_colmap_dir)

    by_name: dict[str, ColmapImage] = {}
    by_lower: dict[str, ColmapImage] = {}
    for im in imgs_ref.values():
        b = Path(im.name).name
        by_name[b] = im
        by_lower[b.lower()] = im

    matched_rows = []
    unmatched = []
    for idx, fr in enumerate(tf.get("frames", [])):
        if not fr.get("admitted", True):
            continue
        bname = Path(str(fr.get("file_path", ""))).name
        ref_im = by_name.get(bname) or by_lower.get(bname.lower())
        if ref_im is None:
            unmatched.append(bname)
            continue
        c2w_pred = np.asarray(fr["transform_matrix"], dtype=np.float64)
        R_c2w_p = c2w_pred[:3, :3]
        C_p = c2w_pred[:3, 3]
        R_w2c_p = R_c2w_p.T
        matched_rows.append(
            {
                "view_index": int(fr.get("view_index", idx)),
                "name": bname,
                "C_pred": C_p,
                "R_c2w_pred": R_c2w_p,
                "R_w2c_pred": R_w2c_p,
                "ref_im": ref_im,
                "ref_cam": cams_ref[ref_im.camera_id],
            }
        )

    if len(matched_rows) < 2:
        raise ValueError(f"Too few matched views ({len(matched_rows)}) between {t_path} and {ref_colmap_dir}")

    C_pred = np.stack([r["C_pred"] for r in matched_rows], axis=0)
    R_c2w_pred = np.stack([r["R_c2w_pred"] for r in matched_rows], axis=0)
    R_w2c_pred = np.stack([r["R_w2c_pred"] for r in matched_rows], axis=0)
    C_ref = np.stack([r["ref_im"].C_world for r in matched_rows], axis=0)
    R_c2w_ref = np.stack([r["ref_im"].R_c2w for r in matched_rows], axis=0)
    R_w2c_ref = np.stack([r["ref_im"].R_w2c for r in matched_rows], axis=0)

    scale, R_sim, t_sim, all_pts_rmse = _align_sim3_robust(C_pred, C_ref)
    C_pred_al = scale * (C_pred @ R_sim.T) + t_sim
    R_c2w_al = np.einsum("ij,njk->nik", R_sim, R_c2w_pred)

    ref_radius = max(1e-8, float(np.median(np.linalg.norm(C_ref - C_ref.mean(axis=0), axis=1))))
    ate_abs = np.linalg.norm(C_pred_al - C_ref, axis=1)
    ate_pct = 100.0 * (ate_abs / ref_radius)
    rot_errs = np.array([_geodesic_deg(R_c2w_ref[i], R_c2w_al[i]) for i in range(len(matched_rows))], dtype=np.float64)

    rra1, rra3, rra5, rta1, rta3, rta5, n_pairs = _pairwise_rra_rta(
        R_w2c_pred, C_pred, R_w2c_ref, C_ref, ref_radius
    )

    pred_w = float(tf.get("w", matched_rows[0]["ref_cam"].width))
    pred_fx = float(tf.get("fl_x", 0.0))
    pred_fx_over_w = pred_fx / max(1.0, pred_w)
    ref_fx_over_ws = [r["ref_cam"].fx / max(1.0, float(r["ref_cam"].width)) for r in matched_rows]
    ref_fx_over_w = float(np.median(np.array(ref_fx_over_ws, dtype=np.float64)))
    ref_fx_at_pred_w = ref_fx_over_w * pred_w
    focal_rel_err_pct = 100.0 * (pred_fx_over_w - ref_fx_over_w) / max(1e-8, ref_fx_over_w)
    ref_cam0 = matched_rows[0]["ref_cam"]

    # Segment breakdown (by view_index bins of segment_size, matching Local World windows)
    vids = [r["view_index"] for r in matched_rows]
    seg_bins: dict[int, list[int]] = {}
    for local_i, vid in enumerate(vids):
        seg_id = vid // max(1, segment_size)
        seg_bins.setdefault(seg_id, []).append(local_i)

    seg_rows = []
    for seg_id in sorted(seg_bins):
        idxs = seg_bins[seg_id]
        r_seg = rot_errs[idxs]
        a_seg = ate_pct[idxs]
        v_seg = [vids[i] for i in idxs]
        seg_rows.append(
            {
                "segment_idx": seg_id,
                "view_range": [min(v_seg), max(v_seg)],
                "count": len(idxs),
                "rot_err_median_deg": round(float(np.median(r_seg)), 3),
                "rot_err_p90_deg": round(float(np.percentile(r_seg, 90)), 3),
                "ate_pct_median": round(float(np.median(a_seg)), 3),
            }
        )

    per_view = []
    for i, row in enumerate(matched_rows):
        per_view.append(
            {
                "view_index": row["view_index"],
                "name": row["name"],
                "rot_err_deg": round(float(rot_errs[i]), 3),
                "ate_pct_radius": round(float(ate_pct[i]), 3),
                "ate_abs": round(float(ate_abs[i]), 5),
            }
        )
    worst_top15 = sorted(per_view, key=lambda x: x["rot_err_deg"], reverse=True)[:15]

    summary = {
        "pred_transforms": str(t_path),
        "ref_colmap_dir": str(Path(ref_colmap_dir)),
        "num_ref_total": len(imgs_ref),
        "num_matched": len(matched_rows),
        "num_unmatched_pred": len(unmatched),
        "sim3_scale": round(scale, 6),
        "ref_trajectory_radius": round(ref_radius, 5),
        "rot_err_deg_median": round(float(np.median(rot_errs)), 3),
        "rot_err_deg_mean": round(float(np.mean(rot_errs)), 3),
        "rot_err_deg_p90": round(float(np.percentile(rot_errs, 90)), 3),
        "rot_err_deg_max": round(float(np.max(rot_errs)), 3),
        "abs_rot_acc_1deg": round(100.0 * float(np.mean(rot_errs <= 1.0)), 2),
        "abs_rot_acc_3deg": round(100.0 * float(np.mean(rot_errs <= 3.0)), 2),
        "abs_rot_acc_5deg": round(100.0 * float(np.mean(rot_errs <= 5.0)), 2),
        "rra_1deg": rra1,
        "rra_3deg": rra3,
        "rra_5deg": rra5,
        "rta_1deg": rta1,
        "rta_3deg": rta3,
        "rta_5deg": rta5,
        "pairs_evaluated": n_pairs,
        "ate_pct_median": round(float(np.median(ate_pct)), 3),
        "ate_pct_mean": round(float(np.mean(ate_pct)), 3),
        "ate_pct_p90": round(float(np.percentile(ate_pct, 90)), 3),
        "ate_pct_max": round(float(np.max(ate_pct)), 3),
        "ate_abs_rmse": round(float(np.sqrt(np.mean(ate_abs ** 2))), 5),
        "ate_unweighted_umeyama_rmse": round(all_pts_rmse, 5),
        "pred_fx_px": round(pred_fx, 2),
        "ref_fx_at_pred_w": round(ref_fx_at_pred_w, 2),
        "pred_fx_over_w": round(pred_fx_over_w, 5),
        "ref_fx_over_w": round(ref_fx_over_w, 5),
        "focal_rel_err_pct": round(focal_rel_err_pct, 2),
        "abs_focal_rel_err_pct": round(abs(focal_rel_err_pct), 2),
        "ref_camera_model": ref_cam0.model,
        "ref_k1": round(ref_cam0.k1, 5),
        "ref_k2": round(ref_cam0.k2, 5),
        "segment_breakdown": seg_rows,
        "worst_top15_views": worst_top15,
        "per_view": per_view,
    }

    json_p = Path(out_json) if out_json is not None else (t_path.parent / "pose_eval.json")
    plot_p = Path(out_plot) if out_plot is not None else (t_path.parent / "pose_comparison.png")
    json_p.parent.mkdir(parents=True, exist_ok=True)
    save_pose_comparison_png(
        plot_p,
        C_ref,
        C_pred_al,
        R_c2w_ref,
        R_c2w_al,
        rot_errs,
        vids,
        summary,
        segment_size=segment_size,
    )
    summary["outputs"] = {"pose_eval_json": str(json_p), "pose_comparison_png": str(plot_p)}
    json_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


class _HTTPRangeFile(io.RawIOBase):
    """Seekable HTTP Range reader with aligned chunk cache for fast remote Zip extraction."""

    def __init__(self, url: str, chunk_bytes: int = 262_144):
        super().__init__()
        self.url = url
        self.chunk_bytes = chunk_bytes
        self.pos = 0
        self._cache: dict[int, bytes] = {}
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=20) as resp:
            clen = resp.headers.get("Content-Length")
            if clen is None:
                raise RuntimeError(f"Server did not return Content-Length for {url}")
            self.size = int(clen)

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        self.pos = max(0, min(self.size, self.pos))
        return self.pos

    def _get_chunk(self, chunk_idx: int) -> bytes:
        cached = self._cache.get(chunk_idx)
        if cached is not None:
            return cached
        start = chunk_idx * self.chunk_bytes
        end = min(self.size - 1, start + self.chunk_bytes - 1)
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end}"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = resp.read()
        if len(self._cache) > 64:
            self._cache.pop(next(iter(self._cache)))
        self._cache[chunk_idx] = data
        return data

    def read(self, size: int = -1) -> bytes:
        if self.pos >= self.size:
            return b""
        n = (self.size - self.pos) if (size is None or size < 0) else min(size, self.size - self.pos)
        out = bytearray()
        while len(out) < n and self.pos < self.size:
            c_idx = self.pos // self.chunk_bytes
            off = self.pos % self.chunk_bytes
            chunk = self._get_chunk(c_idx)
            take = min(n - len(out), len(chunk) - off)
            if take <= 0:
                break
            out.extend(chunk[off : off + take])
            self.pos += take
        return bytes(out)

    def readinto(self, b) -> int:
        data = self.read(len(b))
        k = len(data)
        b[:k] = data
        return k


def fetch_mipnerf360_ref_colmap(scene: str, out_sparse_dir: str | Path) -> list[Path]:
    """Fetch ONLY eval-only sparse/0/{cameras,images}.{bin,txt} via HTTP Range (never images or training data)."""
    sc = scene.strip().lower()
    if sc not in _SCENE_ZIP_URLS:
        raise ValueError(f"Unknown scene {scene!r}; expected one of {tuple(_SCENE_ZIP_URLS)}")
    url = _SCENE_ZIP_URLS[sc]
    out_dir = Path(out_sparse_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = {"cameras.bin", "images.bin", "cameras.txt", "images.txt"}
    saved: list[Path] = []
    rf = _HTTPRangeFile(url)
    with zipfile.ZipFile(rf, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            parts = PurePosixPath(info.filename.replace("\\", "/").lstrip("/")).parts
            if len(parts) >= 4 and parts[-4].lower() == sc and parts[-3].lower() == "sparse" and parts[-2] == "0":
                fname = parts[-1]
                if fname in targets:
                    dst = out_dir / fname
                    with zf.open(info, "r") as src, open(dst, "wb") as fout:
                        fout.write(src.read())
                    saved.append(dst)
    if not saved:
        raise FileNotFoundError(f"No sparse/0 camera files found for scene {scene!r} in {url}")
    return saved
