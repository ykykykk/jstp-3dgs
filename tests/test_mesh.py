"""Stage 4 tests: multi-view depth consistency filter, +Z Isaac alignment, TSDF mesh extraction & Embree LiDAR verification."""
from pathlib import Path
import tempfile

import numpy as np
import torch

from ..core.camera_paths import make_opencv_lookat_c2w
from ..field.ply_io import save_standard_ply, save_transforms_json
from ..mesh import (
    compute_isaac_alignment_transform,
    extract_isaac_meshes,
    filter_depth_multiview_consistency,
    fuse_and_extract_gpu_surface_nets,
    resolve_metric_scale,
)


def test_multiview_depth_filter_and_isaac_alignment(dev: torch.device) -> None:
    _ = dev
    h, w = 64, 80
    K = np.array([[70.0, 0.0, 40.0], [0.0, 70.0, 32.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    # Plane z = 3.0 viewed from two cameras separated along X
    c2w0 = np.eye(4, dtype=np.float64)
    c2w1 = np.eye(4, dtype=np.float64)
    c2w1[0, 3] = 0.20

    d0 = np.full((h, w), 3.0, dtype=np.float32)
    d1 = np.full((h, w), 3.0, dtype=np.float32)
    # Inject a phantom mid-air floater at z = 1.0 in view 0 ONLY (absent in view 1)
    d0[24:40, 30:50] = 1.0

    d_filt = filter_depth_multiview_consistency(d0, c2w0, K, [d1], [c2w1], rel_tol=0.03, min_agree=1, device="cpu")
    # Phantom floater patch must be completely zeroed out!
    assert float(d_filt[26:38, 32:48].max()) == 0.0, "Phantom mid-air floater survived multi-view depth filter!"
    # True consistent surface outside the floater must survive cleanly
    assert float(d_filt[10, 40]) > 2.9
    if dev.type == "cuda":
        d_filt_gpu = filter_depth_multiview_consistency(d0, c2w0, K, [d1], [c2w1], rel_tol=0.03, min_agree=1, device=dev)
        assert float(np.abs(d_filt_gpu - d_filt).max()) < 1e-5, "GPU vs CPU multi-view depth filter mismatch!"

    # Metric scale calibration: two-point and camera-height modes
    sc_pts, src_pts = resolve_metric_scale(np.zeros((1, 3)), [], scale_points="0,0,0:3,4,0:25.0")
    assert src_pts == "two_points" and abs(sc_pts - 5.0) < 1e-6

    # Isaac Sim +Z upright alignment check: OpenCV cameras with world up = (0, -1, 0) must rotate to (0, 0, +1)
    verts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -2.0, 0.0]], dtype=np.float64)
    up_src = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    c2ws = [make_opencv_lookat_c2w(np.array([np.cos(a) * 3.0, -1.0, np.sin(a) * 3.0]), np.zeros(3), up_src) for a in np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)]
    S = compute_isaac_alignment_transform(verts, c2ws, up_axis="z", metric_scale=2.0)
    R = S[:3, :3] / 2.0
    assert abs(float(np.linalg.det(R)) - 1.0) < 1e-6
    # Up vector (0, -1, 0) must map to (0, 0, +1)
    up_mapped = R @ up_src
    assert float(np.linalg.norm(up_mapped - np.array([0.0, 0.0, 1.0]))) < 1e-5
    # Point at y=-2.0 (highest along up_src) must have higher Z than y=0 points after transform
    v_t = (verts @ S[:3, :3].T) + S[:3, 3][None, :]
    assert float(v_t[3, 2]) > float(v_t[0, 2]) + 3.5
    sc_h, src_h = resolve_metric_scale(verts, c2ws, camera_height_m=10.0)
    assert src_h == "camera_height_m" and 5.0 < sc_h < 15.0


def test_tsdf_isaac_mesh_end_to_end(dev: torch.device) -> None:
    # Build a dense synthetic 2DGS surface patch (curved floor + bump) viewed from 12 cameras
    gx, gy = torch.meshgrid(torch.linspace(-1.2, 1.2, 36), torch.linspace(-1.2, 1.2, 36), indexing="ij")
    gz = 0.25 * torch.exp(-(gx * gx + gy * gy) * 2.0)
    means = torch.stack((gx.reshape(-1), -gz.reshape(-1), gy.reshape(-1)), dim=-1)  # OpenCV Y-down -> bump rises toward -Y
    n = means.size(0)
    # Quaternions with local Z axis pointing roughly upward (-Y in OpenCV) so 2DGS disks lie flat on the surface
    q_flat = torch.tensor([[0.70710678, 0.70710678, 0.0, 0.0]], dtype=torch.float32).expand(n, 4).clone()
    ls = torch.tensor([[np.log(0.06), np.log(0.06), np.log(0.001)]], dtype=torch.float32).expand(n, 3).clone()
    op = torch.full((n, 1), 3.0, dtype=torch.float32)  # solid opacity ~0.95
    sh_dc = torch.zeros((n, 1, 3), dtype=torch.float32)
    sh_rest = torch.zeros((n, 0, 3), dtype=torch.float32)

    up_src = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    poses_w2c = []
    for a in np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False):
        c2w = make_opencv_lookat_c2w(np.array([2.2 * np.cos(a), -1.6, 2.2 * np.sin(a)]), np.array([0.0, -0.1, 0.0]), up_src)
        poses_w2c.append(torch.tensor(np.linalg.inv(c2w), dtype=torch.float32))
    w, h = 128, 96
    K = torch.tensor([[110.0, 0.0, 64.0], [0.0, 110.0, 48.0], [0.0, 0.0, 1.0]], dtype=torch.float32)

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        ply_p = save_standard_ply(
            td_p / "scene.ply",
            {"means": means, "quats": q_flat, "log_scales": ls, "opacity_logits": op, "sh_dc": sh_dc, "sh_rest": sh_rest},
        )
        tf_p = save_transforms_json(
            td_p / "transforms.json",
            poses_w2c,
            K,
            [f"v{i:02d}.png" for i in range(len(poses_w2c))],
            [True] * len(poses_w2c),
            w,
            h,
        )
        rep = extract_isaac_meshes(
            ply_p,
            tf_p,
            td_p / "mesh_out",
            surface_mode="2dgs" if dev.type == "cuda" else "3dgs",
            device=dev.type,
            max_views=12,
            render_max_edge=128,
            alpha_thresh=0.50,
            voxel_size=0.04,
            lidar_target_faces=8000,
            collision_target_faces=2000,
            min_cluster_tris=10,
            up_axis="z",
            metric_scale=1.0,
        )
        assert rep["status"] == "ok"
        assert rep["mesh_lidar"]["triangles"] >= 100
        assert rep["mesh_collision"]["triangles"] >= 50
        assert rep["mesh_collision"]["triangles"] <= rep["mesh_lidar"]["triangles"]
        assert rep["cleanup"]["outward_normal_agreement"] >= 0.70
        assert rep["mesh_lidar"]["is_edge_manifold"]
        assert rep["mesh_collision"]["is_edge_manifold"]
        assert (rep["mesh_lidar"]["lidar_raycast_hit_rate"] or 0.0) >= 0.60
        for key in (
            "mesh_lidar_ply", "mesh_lidar_obj", "mesh_collision_obj", "mesh_collision_glb",
            "scene_isaac_usda", "mesh_lidar_usda", "mesh_collision_usda",
            "sfm_to_isaac_json", "mesh_preview_png",
        ):
            fp = Path(rep["outputs"][key])
            assert fp.is_file() and fp.stat().st_size > 0, f"Missing or empty mesh output {key}"
        usd_txt = Path(rep["outputs"]["scene_isaac_usda"]).read_text(encoding="ascii")
        assert '#usda 1.0' in usd_txt and 'upAxis = "Z"' in usd_txt
        assert 'PhysicsCollisionAPI' in usd_txt and 'PhysicsMeshCollisionAPI' in usd_txt
        coll_usd_txt = Path(rep["outputs"]["mesh_collision_usda"]).read_text(encoding="ascii")
        assert 'def Mesh "PhysXCollisionMesh"' in coll_usd_txt and ',]' not in coll_usd_txt


def test_gpu_surface_nets_watertight_winding_and_islands(dev: torch.device) -> None:
    # Exact analytical sphere of radius R=0.80 centered at origin viewed from 10 surrounding cameras
    R_sph = 0.80
    h, w = 80, 96
    K = np.array([[90.0, 0.0, 48.0], [0.0, 90.0, 40.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    ys, xs = np.meshgrid(np.arange(h, dtype=np.float64) + 0.5, np.arange(w, dtype=np.float64) + 0.5, indexing="ij")
    rays_cam = np.stack(((xs - 48.0) / 90.0, (ys - 40.0) / 90.0, np.ones_like(xs)), axis=-1)

    up_src = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    c2w_list, depths, rgbs = [], [], []
    for k, a in enumerate(np.linspace(0.0, 2.0 * np.pi, 10, endpoint=False)):
        elev = -0.6 if (k % 2 == 0) else 0.6
        eye = np.array([2.2 * np.cos(a), elev, 2.2 * np.sin(a)], dtype=np.float64)
        c2w = make_opencv_lookat_c2w(eye, np.zeros(3), up_src)
        rays_w = rays_cam @ c2w[:3, :3].T
        d_norm = np.linalg.norm(rays_w, axis=-1, keepdims=True)
        rd = rays_w / np.maximum(1e-9, d_norm)
        # Ray-sphere intersection: ||eye + t * rd||^2 = R^2
        b = np.sum(eye[None, None, :] * rd, axis=-1)
        c = float(np.dot(eye, eye) - R_sph * R_sph)
        disc = b * b - c
        hit = disc > 0.0
        t_hit = np.where(hit, -b - np.sqrt(np.maximum(0.0, disc)), 0.0)
        z_cam = np.where(hit & (t_hit > 0.1), t_hit / np.maximum(1e-9, d_norm[..., 0]), 0.0).astype(np.float32)
        c2w_list.append(c2w)
        depths.append(z_cam)
        rgbs.append(np.full((h, w, 3), 180, dtype=np.uint8))

    verts, tris, cols, stats = fuse_and_extract_gpu_surface_nets(
        depths,
        rgbs,
        c2w_list,
        K,
        voxel_size=0.05,
        sdf_trunc=0.18,
        depth_trunc=5.0,
        weight_threshold=1.0,
        device=dev,
        block_res=2,
        taubin_iters=2,
        min_cluster_tris=20,
        min_cluster_frac=0.02,
    )
    assert len(tris) >= 400 and len(verts) >= 200
    assert np.isfinite(verts).all() and np.isfinite(cols).all()
    radii = np.linalg.norm(verts, axis=-1)
    assert float(np.median(np.abs(radii - R_sph))) < 0.035, f"Sphere radius error too high: {np.median(np.abs(radii - R_sph)):.4f}"
    # Guaranteed outward right-hand winding: triangle normal must align with outward radial vector!
    v0, v1, v2 = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    cent = (v0 + v1 + v2) / 3.0
    outward_agree = float(np.mean(np.sum(fn * cent, axis=-1) > 0.0))
    assert outward_agree > 0.95, f"GPU SurfaceNets outward winding failed: agreement={outward_agree:.3f}"


TESTS: list[tuple[str, object, bool]] = [
    ("mesh_multiview_filter_and_isaac_align", test_multiview_depth_filter_and_isaac_alignment, True),
    ("mesh_gpu_surface_nets_watertight_winding", test_gpu_surface_nets_watertight_winding_and_islands, True),
    ("mesh_tsdf_isaac_end_to_end", test_tsdf_isaac_mesh_end_to_end, True),
]
