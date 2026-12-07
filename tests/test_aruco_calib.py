"""Closed-loop mathematical tests for multi-scale ArUco metric calibration, Wigner-D SH rotation & streaming Sim(3) PLY."""
from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image
import torch

from ..core.aruco_calib import (
    ArucoMarkerConfig,
    MarkerSpec,
    calibrate_scene_from_aruco,
    compute_sh_rotation_matrices,
    generate_aruco_sheet,
    solve_aruco_sim3_from_observations,
)
from ..core.camera_paths import load_transforms_json, make_opencv_lookat_c2w
from ..core.geometry import rodrigues_to_mat
from ..field.ply_io import (
    inspect_ply_header_stats,
    load_standard_ply,
    save_standard_ply,
    save_transforms_json,
    transform_standard_ply_sim3,
    transform_transforms_json_sim3,
)
from ..train.renderer import psnr_from_rgb, render_gaussians


def _make_marker_world_corners(center: np.ndarray, ex: np.ndarray, ey: np.ndarray, size_m: float) -> np.ndarray:
    """Return OpenCV clockwise 3D corners [c0(TL), c1(TR), c2(BR), c3(BL)] with front normal = ex x ey."""
    h = 0.5 * float(size_m)
    return np.stack(
        (
            center - h * ex + h * ey,
            center + h * ex + h * ey,
            center + h * ex - h * ey,
            center - h * ex - h * ey,
        ),
        axis=0,
    ).astype(np.float64)


def _build_synthetic_multiscale_scene(
    td_p: Path,
    *,
    sfm_scale_inv: float,
    sfm_rotvec: np.ndarray,
    sfm_trans: np.ndarray,
    noise_sigma: float = 1.5,
) -> tuple[Path, Path, dict]:
    """Render 12 synthetic perspective frames containing 3 multi-scale ground markers + 1 vertical wall marker."""
    import cv2

    w, h = 1280, 960
    fx = fy = 1050.0
    cx, cy = 640.0, 480.0
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_250)

    def _xy_axes(yaw_deg: float) -> tuple[np.ndarray, np.ndarray]:
        a = math.radians(yaw_deg)
        return np.array([math.cos(a), math.sin(a), 0.0]), np.array([-math.sin(a), math.cos(a), 0.0])

    # 3 ground markers (0.10m, 0.20m, 0.50m) + 1 vertical wall marker (0.20m facing -Y)
    ex10, ey10 = _xy_axes(18.0)
    ex50, ey50 = _xy_axes(0.0)
    ex100, ey100 = _xy_axes(-25.0)
    markers_gt = [
        {"id": 10, "size_m": 0.10, "plane": "ground", "corners_w": _make_marker_world_corners(np.array([-0.42, -0.22, 0.0]), ex10, ey10, 0.10)},
        {"id": 50, "size_m": 0.20, "plane": "ground", "corners_w": _make_marker_world_corners(np.array([0.0, 0.0, 0.0]), ex50, ey50, 0.20)},
        {"id": 100, "size_m": 0.50, "plane": "ground", "corners_w": _make_marker_world_corners(np.array([0.82, 0.48, 0.0]), ex100, ey100, 0.50)},
        {
            "id": 60,
            "size_m": 0.20,
            "plane": "wall",
            # Facing -Y: ex = +X, ey = +Z => ex x ey = (1,0,0) x (0,0,1) = (0,-1,0)
            "corners_w": _make_marker_world_corners(
                np.array([0.12, 1.10, 0.42]),
                np.array([1.0, 0.0, 0.0]),
                np.array([0.0, 0.0, 1.0]),
                0.20,
            ),
        },
    ]

    # Pre-render marker textures with generous white quiet zone (margin = 0.25 * size on each side)
    tex_by_id: dict[int, tuple[np.ndarray, float]] = {}
    pad_frac = 0.25
    tex_inner = 200
    tex_pad = int(round(tex_inner * pad_frac))
    tex_tot = tex_inner + 2 * tex_pad
    for m in markers_gt:
        patch = np.full((tex_tot, tex_tot), 245, dtype=np.uint8)
        m_img = cv2.aruco.generateImageMarker(aruco_dict, m["id"], tex_inner)
        patch[tex_pad : tex_pad + tex_inner, tex_pad : tex_pad + tex_inner] = m_img
        tex_by_id[m["id"]] = (patch, pad_frac)

    # Metric -> SfM arbitrary Sim(3) transform: p_sfm = s_inv * (R_sfm @ p_w) + t_sfm
    R_sfm = rodrigues_to_mat(torch.tensor(sfm_rotvec, dtype=torch.float64)).numpy()
    s_inv = float(sfm_scale_inv)
    t_sfm = np.asarray(sfm_trans, dtype=np.float64)

    img_dir = td_p / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(123)

    # 12 cameras looking at scene center from elevated arc on -Y side (seeing all 3 ground markers + front of wall marker!)
    up_w = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    tgt_w = np.array([0.18, 0.28, 0.08], dtype=np.float64)
    poses_w2c_sfm: list[torch.Tensor] = []
    names: list[str] = []

    for ci in range(12):
        az = math.radians(-140.0 + 100.0 * (ci / 11.0))
        rad = 1.95 + 0.15 * math.sin(ci * 1.1)
        elev_z = 1.15 + 0.35 * (ci % 3)
        cam_w = np.array([0.18 + rad * math.cos(az), 0.15 + rad * math.sin(az), elev_z], dtype=np.float64)
        c2w_w = make_opencv_lookat_c2w(cam_w, tgt_w, up_w)
        w2c_w = np.linalg.inv(c2w_w)

        # Render synthetic perspective image in true metric space (pixels depend only on relative pose!)
        bg = np.full((h, w), 140, dtype=np.uint8)
        # Draw markers sorted farthest-to-nearest
        order_m = sorted(markers_gt, key=lambda m: -float(np.linalg.norm(m["corners_w"].mean(axis=0) - cam_w)))
        for m in order_m:
            patch, pf = tex_by_id[m["id"]]
            cw = m["corners_w"]
            center_m = cw.mean(axis=0)
            # Expand 3D corners by quiet-zone factor (1 + 2*pf)
            cw_exp = center_m[None, :] + (1.0 + 2.0 * pf) * (cw - center_m[None, :])
            pc = cw_exp @ w2c_w[:3, :3].T + w2c_w[:3, 3][None, :]
            if np.any(pc[:, 2] <= 0.1):
                continue
            uv_dst = np.stack((fx * pc[:, 0] / pc[:, 2] + cx, fy * pc[:, 1] / pc[:, 2] + cy), axis=1).astype(np.float32)
            ts = float(patch.shape[0] - 1)
            uv_src = np.array([[0.0, 0.0], [ts, 0.0], [ts, ts], [0.0, ts]], dtype=np.float32)
            H_mat = cv2.getPerspectiveTransform(uv_src, uv_dst)
            warped = cv2.warpPerspective(patch, H_mat, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)
            mask = cv2.warpPerspective(np.full_like(patch, 255), H_mat, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
            bg = np.where(mask > 128, warped, bg)

        if noise_sigma > 0.0:
            bg = np.clip(bg.astype(np.float32) + rng.normal(0.0, noise_sigma, bg.shape), 0, 255).astype(np.uint8)
        rgb = np.stack((bg, bg, bg), axis=-1)
        fname = f"frame_{ci:03d}.png"
        Image.fromarray(rgb).save(img_dir / fname)
        names.append(fname)

        # Convert camera c2w into arbitrary uncalibrated SfM coordinates
        c2w_sfm = np.eye(4, dtype=np.float64)
        c2w_sfm[:3, :3] = R_sfm @ c2w_w[:3, :3]
        c2w_sfm[:3, 3] = s_inv * (R_sfm @ c2w_w[:3, 3]) + t_sfm
        poses_w2c_sfm.append(torch.tensor(np.linalg.inv(c2w_sfm), dtype=torch.float32))

    tf_p = save_transforms_json(
        td_p / "transforms.json",
        poses_w2c_sfm,
        torch.tensor(K, dtype=torch.float32),
        names,
        [True] * len(names),
        w,
        h,
    )
    gt = {
        "true_scale_sfm_to_metric": 1.0 / s_inv,
        "true_up_sfm": (R_sfm @ up_w),
        "true_origin_sfm": s_inv * (R_sfm @ np.zeros(3)) + t_sfm,
        "markers_gt": markers_gt,
    }
    return img_dir, tf_p, gt


def test_aruco_multiscale_and_outlier_calibration(dev: torch.device) -> None:
    _ = dev
    # Case 1: Large 65-degree tilt + scale=0.37 (true sfm->metric = 2.7027) + wall marker + zero-config ID ranges
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        rot65 = np.array([0.85, -0.62, 0.45], dtype=np.float64)
        rot65 = rot65 / np.linalg.norm(rot65) * math.radians(65.0)
        img_dir, tf_p, gt = _build_synthetic_multiscale_scene(
            td_p,
            sfm_scale_inv=0.37,
            sfm_rotvec=rot65,
            sfm_trans=np.array([3.4, -2.1, 5.7]),
            noise_sigma=1.5,
        )

        # Explicit markers.json marking ID 60 as wall and ID 50 as origin
        cfg_p = td_p / "markers.json"
        cfg_p.write_text(
            json.dumps(
                {
                    "dict": "DICT_4X4_250",
                    "origin_id": 50,
                    "markers": {
                        "10": {"size_m": 0.10, "plane": "ground"},
                        "50": {"size_m": 0.20, "plane": "ground"},
                        "100": {"size_m": 0.50, "plane": "ground"},
                        "60": {"size_m": 0.20, "plane": "wall"},
                    },
                }
            ),
            encoding="utf-8",
        )
        res = calibrate_scene_from_aruco(
            img_dir, tf_p, td_p / "out_cal",
            config_path=cfg_p, up_axis="z", apply_transform=True,
        )
        scale_err = abs(res["metric_scale"] - gt["true_scale_sfm_to_metric"]) / gt["true_scale_sfm_to_metric"]
        assert scale_err < 0.005, f"Multi-scale ArUco scale error too high: {scale_err * 100:.3f}%"
        assert res["num_valid_markers"] == 4, f"Expected all 4 markers valid, got {res['num_valid_markers']}"
        assert res["num_ground_markers"] == 3, f"Wall marker leaked into ground fit: {res['num_ground_markers']}"
        assert res["ground_fit_mode"] == "multi_marker_svd_plane"

        up_est = np.asarray(res["up_sfm"], dtype=np.float64)
        up_err_deg = math.degrees(math.acos(float(np.clip(np.dot(up_est, gt["true_up_sfm"]), -1.0, 1.0))))
        assert up_err_deg < 0.2, f"Ground +Z normal error too high (or upside-down): {up_err_deg:.3f} deg"

        # Verify origin ID 50 maps to (0, 0, 0) within < 2 mm
        S = np.asarray(res["sfm_to_metric"], dtype=np.float64)
        orig_mapped = S[:3, :3] @ gt["true_origin_sfm"] + S[:3, 3]
        orig_err_mm = float(np.linalg.norm(orig_mapped)) * 1000.0
        assert orig_err_mm < 2.0, f"Origin mapping error too high: {orig_err_mm:.2f} mm"
        assert Path(res["outputs"]["aruco_debug_grid_png"]).is_file()
        assert Path(res["outputs"]["transforms_metric_json"]).is_file()

        # Also test ZERO-CONFIG mode (no markers.json: relies on ID ranges + auto wall rejection >12 deg!)
        res_zc = calibrate_scene_from_aruco(
            img_dir, tf_p, td_p / "out_zero_cfg",
            up_axis="z", apply_transform=False,
        )
        zc_scale_err = abs(res_zc["metric_scale"] - gt["true_scale_sfm_to_metric"]) / gt["true_scale_sfm_to_metric"]
        zc_up_err = math.degrees(math.acos(float(np.clip(np.dot(np.asarray(res_zc["up_sfm"]), gt["true_up_sfm"]), -1.0, 1.0))))
        assert zc_scale_err < 0.005 and zc_up_err < 0.2, f"Zero-config failed: scale={zc_scale_err}, up={zc_up_err}"
        assert res_zc["num_ground_markers"] == 3, "Zero-config failed to auto-reject 90-deg vertical wall marker!"

        # Case 2: Outlier scale defense — corrupt marker ID 10 size by 2x (0.20m instead of 0.10m)
        bad_cfg_p = td_p / "markers_outlier.json"
        bad_cfg_p.write_text(
            json.dumps(
                {
                    "dict": "DICT_4X4_250",
                    "origin_id": 50,
                    "markers": {
                        "10": {"size_m": 0.20, "plane": "ground"},  # 2x WRONG size!
                        "50": {"size_m": 0.20, "plane": "ground"},
                        "100": {"size_m": 0.50, "plane": "ground"},
                        "60": {"size_m": 0.20, "plane": "wall"},
                    },
                }
            ),
            encoding="utf-8",
        )
        res_out = calibrate_scene_from_aruco(
            img_dir, tf_p, td_p / "out_outlier",
            config_path=bad_cfg_p, up_axis="z", apply_transform=False,
        )
        assert 10 in res_out["scale_outlier_ids"], f"Failed to flag 2x wrong-size marker ID 10: {res_out['scale_outlier_ids']}"
        out_scale_err = abs(res_out["metric_scale"] - gt["true_scale_sfm_to_metric"]) / gt["true_scale_sfm_to_metric"]
        assert out_scale_err < 0.01, f"Outlier marker corrupted scale: {out_scale_err * 100:.2f}%"

    # Case 3: Completely upside-down 180-degree inverted SfM scene MUST NOT flip +Z downward!
    with tempfile.TemporaryDirectory() as td2:
        td2_p = Path(td2)
        rot180 = np.array([math.pi, 0.0, 0.0], dtype=np.float64)
        img_dir2, tf_p2, gt2 = _build_synthetic_multiscale_scene(
            td2_p,
            sfm_scale_inv=1.85,
            sfm_rotvec=rot180,
            sfm_trans=np.array([-1.2, 4.0, -3.5]),
            noise_sigma=1.0,
        )
        res_inv = calibrate_scene_from_aruco(img_dir2, tf_p2, td2_p / "out_inv", up_axis="z", apply_transform=False)
        inv_up_err = math.degrees(math.acos(float(np.clip(np.dot(np.asarray(res_inv["up_sfm"]), gt2["true_up_sfm"]), -1.0, 1.0))))
        inv_sc_err = abs(res_inv["metric_scale"] - gt2["true_scale_sfm_to_metric"]) / gt2["true_scale_sfm_to_metric"]
        assert inv_up_err < 0.2, f"180-deg inverted scene flipped upside down: up_err={inv_up_err:.2f} deg"
        assert inv_sc_err < 0.005, f"180-deg inverted scene scale err={inv_sc_err * 100:.2f}%"


def test_aruco_wigner_d_sh_rotation_and_streaming_ply(dev: torch.device) -> None:
    torch.manual_seed(77)
    # 1. Exact orthogonality of Wigner-D SH rotation matrices for l=1,2,3
    R_test = rodrigues_to_mat(torch.tensor([1.1, -0.8, 0.65], dtype=torch.float64)).numpy()
    mats = compute_sh_rotation_matrices(R_test, max_degree=3)
    for band, dim in ((1, 3), (2, 5), (3, 7)):
        M = mats[band]
        assert M.shape == (dim, dim)
        orth_err = float(np.max(np.abs(M.T @ M - np.eye(dim))))
        assert orth_err < 1e-13, f"Wigner-D band {band} non-orthogonal: err={orth_err}"

    # 2. End-to-end SH degree-3 rendering invariance under arbitrary large Sim(3) (PSNR > 55 dB!)
    n = 96
    means = torch.randn(n, 3) * 0.6 + torch.tensor([0.0, 0.0, 3.0])
    quats = torch.nn.functional.normalize(torch.randn(n, 4), dim=-1)
    log_scales = torch.full((n, 3), -2.3) + torch.randn(n, 3) * 0.25
    op_logits = torch.randn(n, 1) + 0.8
    sh_dc = torch.randn(n, 1, 3) * 0.5
    sh_rest = torch.randn(n, 15, 3) * 0.35  # Strong view-dependent degree 1+2+3 speculars!

    K = torch.tensor([[110.0, 0.0, 64.0], [0.0, 110.0, 48.0], [0.0, 0.0, 1.0]], dtype=torch.float32)
    w, h = 128, 96
    c2w0 = make_opencv_lookat_c2w(np.array([0.8, -0.5, 0.2]), np.array([0.0, 0.0, 3.0]), np.array([0.0, -1.0, 0.0]))
    T_w2c0 = torch.tensor(np.linalg.inv(c2w0), dtype=torch.float32)

    S = np.eye(4, dtype=np.float64)
    scale_s = 2.73
    S[:3, :3] = scale_s * R_test
    S[:3, 3] = np.array([12.5, -8.3, 4.1], dtype=np.float64)

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        src_ply = save_standard_ply(
            td_p / "src.ply",
            {"means": means, "quats": quats, "log_scales": log_scales, "opacity_logits": op_logits, "sh_dc": sh_dc, "sh_rest": sh_rest},
        )
        src_tf = save_transforms_json(td_p / "src_tf.json", [T_w2c0], K, ["0.png"], [True], w, h)

        dst_ply = td_p / "dst.ply"
        dst_tf = td_p / "dst_tf.json"
        # Use small chunk_size=32 to exercise multi-chunk streaming path
        p_stats = transform_standard_ply_sim3(src_ply, dst_ply, S, chunk_size=32)
        transform_transforms_json_sim3(src_tf, dst_tf, S)

        assert p_stats["num_gaussians"] == n and p_stats["sh_degree_rotated"] == 3 and p_stats["all_finite"]
        assert dst_ply.stat().st_size == src_ply.stat().st_size
        hdr = inspect_ply_header_stats(dst_ply)
        assert hdr["num_gaussians"] == n and hdr["all_finite"] and hdr["sh_rest_bands"] == 15

        # Render BEFORE and AFTER Sim(3) transform with full sh_degree=3
        sh_before = torch.cat((sh_dc, sh_rest), dim=1).to(dev)
        out_before = render_gaussians(
            means.to(dev), quats.to(dev), log_scales.to(dev), op_logits.to(dev), sh_before,
            T_w2c0.to(dev), K.to(dev), w, h, sh_degree=3, surface_mode="3dgs", packed=False,
        )
        loaded_after = load_standard_ply(dst_ply, device=dev)
        tf_after = load_transforms_json(dst_tf)
        T_w2c_after = torch.tensor(np.linalg.inv(tf_after["c2w_list"][0]), device=dev, dtype=torch.float32)
        sh_after = torch.cat((loaded_after["sh_dc"], loaded_after["sh_rest"]), dim=1)
        out_after = render_gaussians(
            loaded_after["means"], loaded_after["quats"], loaded_after["log_scales"], loaded_after["opacity_logits"], sh_after,
            T_w2c_after, K.to(dev), w, h, sh_degree=3, surface_mode="3dgs", packed=False,
        )
        psnr_inv = psnr_from_rgb(out_after.rgb, out_before.rgb)
        max_diff = float((out_after.rgb - out_before.rgb).abs().max().item())
        assert psnr_inv > 55.0 and max_diff < 1e-3, f"SH degree-3 Sim(3) invariance failed: psnr={psnr_inv:.2f} dB, max_diff={max_diff}"

        # Safe in-place streaming overwrite (src == dst)
        S_inv = np.linalg.inv(S)
        st_in = transform_standard_ply_sim3(dst_ply, dst_ply, S_inv, chunk_size=32)
        assert st_in["all_finite"]
        rt = load_standard_ply(dst_ply, device=torch.device("cpu"))
        assert float((rt["means"] - means).abs().max().item()) < 1e-4


def test_aruco_sheet_generation_roundtrip(dev: torch.device) -> None:
    _ = dev
    import cv2

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        # Nested multi-scale A4 sheet (1 large main marker + 2 small close-range markers)
        res = generate_aruco_sheet(
            td_p / "aruco_nested.pdf",
            ids=[50, 0, 1],
            dict_name="DICT_4X4_250",
            paper="a4",
            nested=True,
            dpi=300,
        )
        png_p = Path(res["outputs"]["png"])
        pdf_p = Path(res["outputs"]["pdf"])
        cfg_p = Path(res["outputs"]["markers_config_json"])
        assert png_p.is_file() and pdf_p.is_file() and cfg_p.is_file()

        gray = np.asarray(Image.open(png_p).convert("L"), dtype=np.uint8)
        aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_250)
        detector = cv2.aruco.ArucoDetector(aruco_dict, cv2.aruco.DetectorParameters())
        corners, ids, _ = detector.detectMarkers(gray)
        assert ids is not None and sorted(int(x) for x in ids.reshape(-1)) == [0, 1, 50]

        px_per_mm = 300.0 / 25.4
        expected_mm = {int(m["id"]): float(m["size_mm"]) for m in res["markers"]}
        for c_arr, mid_a in zip(corners, np.asarray(ids).reshape(-1).tolist()):
            mid = int(mid_a)
            pts = c_arr.reshape(4, 2)
            edge_px = float(np.mean([np.linalg.norm(pts[(k + 1) % 4] - pts[k]) for k in range(4)]))
            exp_px = expected_mm[mid] * px_per_mm
            # OpenCV outer corner is at pixel centers of outermost black border (~1 px smaller than full image box)
            assert abs(edge_px - exp_px) < 3.0, f"Sheet marker ID {mid} edge mismatch: got {edge_px:.1f}px vs {exp_px:.1f}px"


TESTS: list[tuple[str, object, bool]] = [
    ("aruco_multiscale_and_outlier_calib", test_aruco_multiscale_and_outlier_calibration, True),
    ("aruco_wigner_d_sh_and_streaming_ply", test_aruco_wigner_d_sh_rotation_and_streaming_ply, True),
    ("aruco_sheet_generation_roundtrip", test_aruco_sheet_generation_roundtrip, True),
]
