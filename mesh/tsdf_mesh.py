"""Stage 4: Multi-view consistent 2DGS/3DGS -> Sparse TSDF Mesh Extraction tailored for Isaac Sim PhysX & RTX LiDAR."""
from __future__ import annotations

import gc
import json
import math
from pathlib import Path
from time import perf_counter
from typing import Literal

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch import Tensor

from ..core.camera_paths import compute_scene_frame, load_transforms_json
from ..field.ply_io import PlyMemmapReader, _read_ply_header, load_standard_ply
from ..train.renderer import render_gaussians
from .isaac_usd import export_isaac_usda_scene


def _resolve_dev(device: str) -> torch.device:
    if device == "cpu":
        return torch.device("cpu")
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested for extract-mesh but torch.cuda.is_available() is False")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _rotation_align_a_to_b(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute exact 3x3 SO(3) rotation matrix mapping unit vector a -> unit vector b."""
    u = np.asarray(a, dtype=np.float64)
    u = u / max(1e-12, float(np.linalg.norm(u)))
    v = np.asarray(b, dtype=np.float64)
    v = v / max(1e-12, float(np.linalg.norm(v)))
    c = float(np.clip(np.dot(u, v), -1.0, 1.0))
    if c > 1.0 - 1e-9:
        return np.eye(3, dtype=np.float64)
    if c < -1.0 + 1e-9:
        # 180-degree rotation around any axis orthogonal to u
        ortho = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
        axis = np.cross(u, ortho)
        axis = axis / max(1e-12, float(np.linalg.norm(axis)))
        K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]], dtype=np.float64)
        return np.eye(3, dtype=np.float64) + 2.0 * (K @ K)
    axis = np.cross(u, v)
    s = float(np.linalg.norm(axis))
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + K + (K @ K) * ((1.0 - c) / max(1e-12, s * s))


def resolve_metric_scale(
    verts_sfm: np.ndarray,
    c2w_list: list[np.ndarray],
    *,
    metric_scale: float = 1.0,
    camera_height_m: float = 0.0,
    scale_points: str | None = None,
) -> tuple[float, str]:
    """Resolve real-world meters-per-SfM-unit scale from two 3D points, median camera height, or explicit multiplier."""
    if scale_points:
        parts = [p.strip() for p in str(scale_points).split(":")]
        if len(parts) != 3:
            raise ValueError(f"Expected --scale-points 'x1,y1,z1:x2,y2,z2:dist_m', got {scale_points!r}")
        p1 = np.array([float(v) for v in parts[0].split(",")], dtype=np.float64)
        p2 = np.array([float(v) for v in parts[1].split(",")], dtype=np.float64)
        dist_m = float(parts[2])
        if p1.shape != (3,) or p2.shape != (3,) or dist_m <= 0.0:
            raise ValueError(f"Invalid --scale-points values: {scale_points!r}")
        dist_sfm = float(np.linalg.norm(p2 - p1))
        if dist_sfm < 1e-8:
            raise ValueError("--scale-points p1 and p2 are identical")
        return float(dist_m / dist_sfm), "two_points"

    if float(camera_height_m) > 0.0 and len(c2w_list) > 0 and len(verts_sfm) > 0:
        frame = compute_scene_frame(verts_sfm, c2w_list)
        up_src = np.asarray(frame["up"], dtype=np.float64)
        up_src = up_src / max(1e-12, float(np.linalg.norm(up_src)))
        ground_h = float(np.percentile(verts_sfm @ up_src, 5.0))
        cam_pos = np.stack([m[:3, 3] for m in c2w_list], axis=0)
        cam_h = float(np.median(cam_pos @ up_src) - ground_h)
        if cam_h > 1e-4:
            return float(camera_height_m) / cam_h, "camera_height_m"

    return max(1e-6, float(metric_scale)), "explicit"


def compute_isaac_alignment_transform(
    verts_sfm: np.ndarray,
    c2w_list: list[np.ndarray],
    *,
    up_axis: Literal["z", "y", "none"] = "z",
    metric_scale: float = 1.0,
) -> np.ndarray:
    """Compute rigid+scale 4x4 matrix S (p_isaac = S @ p_sfm) placing scene upright (+Z up, ground p05=0)."""
    sc = max(1e-6, float(metric_scale))
    if up_axis == "none" or len(verts_sfm) == 0:
        S = np.eye(4, dtype=np.float64)
        S[:3, :3] *= sc
        return S

    frame = compute_scene_frame(verts_sfm, c2w_list)
    up_src = np.asarray(frame["up"], dtype=np.float64)
    up_dst = np.array([0.0, 0.0, 1.0], dtype=np.float64) if up_axis == "z" else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    R = _rotation_align_a_to_b(up_src, up_dst)

    pts_rot = (verts_sfm @ R.T) * sc
    med = np.median(pts_rot, axis=0)
    if up_axis == "z":
        ground_z = float(np.percentile(pts_rot[:, 2], 5.0))
        t = np.array([-med[0], -med[1], -ground_z], dtype=np.float64)
    else:
        ground_y = float(np.percentile(pts_rot[:, 1], 5.0))
        t = np.array([-med[0], -ground_y, -med[2]], dtype=np.float64)

    S = np.eye(4, dtype=np.float64)
    S[:3, :3] = R * sc
    S[:3, 3] = t
    return S


def filter_depth_multiview_consistency(
    depth_i: np.ndarray,
    c2w_i: np.ndarray,
    K: np.ndarray,
    neighbor_depths: list[np.ndarray],
    neighbor_c2ws: list[np.ndarray],
    *,
    rel_tol: float = 0.035,
    min_agree: int = 1,
    device: torch.device | str | None = None,
) -> np.ndarray:
    """Zero out depth pixels not geometrically corroborated by nearby views (GPU-accelerated when CUDA available)."""
    h, w = depth_i.shape
    if not neighbor_depths or min_agree <= 0:
        valid0 = np.isfinite(depth_i) & (depth_i > 0.05)
        return np.where(valid0, depth_i, 0.0).astype(np.float32)

    dev = torch.device(device) if device is not None else torch.device("cpu")
    if dev.type == "cuda" and torch.cuda.is_available():
        with torch.no_grad():
            di_t = torch.from_numpy(np.ascontiguousarray(depth_i, dtype=np.float32)).to(dev)
            valid0_t = torch.isfinite(di_t) & (di_t > 0.05)
            if not bool(valid0_t.any().item()):
                return np.zeros_like(depth_i, dtype=np.float32)

            fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
            ys_t, xs_t = torch.nonzero(valid0_t, as_tuple=True)
            z0_t = di_t[ys_t, xs_t]
            xc_t = (xs_t.float() - cx) * (z0_t / fx)
            yc_t = (ys_t.float() - cy) * (z0_t / fy)
            pts_c = torch.stack((xc_t, yc_t, z0_t), dim=1)
            c2w_t = torch.from_numpy(np.asarray(c2w_i, dtype=np.float32)).to(dev)
            pts_w = pts_c @ c2w_t[:3, :3].t() + c2w_t[:3, 3].unsqueeze(0)

            agree_t = torch.zeros(z0_t.size(0), device=dev, dtype=torch.int32)
            tol_f = float(rel_tol)
            for d_n, c2w_n in zip(neighbor_depths, neighbor_c2ws):
                w2c_n = torch.from_numpy(np.linalg.inv(c2w_n).astype(np.float32)).to(dev)
                dn_t = torch.from_numpy(np.ascontiguousarray(d_n, dtype=np.float32)).to(dev)
                pn = pts_w @ w2c_n[:3, :3].t() + w2c_n[:3, 3].unsqueeze(0)
                zn = pn[:, 2]
                in_front = zn > 0.05
                zn_s = torch.where(in_front, zn, torch.ones_like(zn))
                un = torch.round(fx * (pn[:, 0] / zn_s) + cx).to(torch.long)
                vn = torch.round(fy * (pn[:, 1] / zn_s) + cy).to(torch.long)
                in_img = in_front & (un >= 0) & (un < w) & (vn >= 0) & (vn < h)
                if not bool(in_img.any().item()):
                    continue
                idx_v = torch.nonzero(in_img, as_tuple=False).squeeze(-1)
                dn_s = dn_t[vn[idx_v], un[idx_v]]
                zn_v = zn[idx_v]
                ok_n = (dn_s > 0.05) & ((dn_s - zn_v).abs() <= tol_f * zn_v.clamp_min(0.1))
                agree_t[idx_v] += ok_n.to(torch.int32)

            req = min(int(min_agree), len(neighbor_depths))
            keep_t = agree_t >= req
            out_t = torch.zeros((h, w), device=dev, dtype=torch.float32)
            out_t[ys_t[keep_t], xs_t[keep_t]] = z0_t[keep_t]
            return out_t.cpu().numpy()

    valid0 = np.isfinite(depth_i) & (depth_i > 0.05)
    if not np.any(valid0):
        return np.where(valid0, depth_i, 0.0).astype(np.float32)

    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    ys, xs = np.nonzero(valid0)
    z0 = depth_i[ys, xs].astype(np.float64)
    xc = (xs.astype(np.float64) - cx) * z0 / fx
    yc = (ys.astype(np.float64) - cy) * z0 / fy
    pts_c = np.stack((xc, yc, z0), axis=1)
    pts_w = pts_c @ c2w_i[:3, :3].T + c2w_i[:3, 3][None, :]

    agree_cnt = np.zeros(len(z0), dtype=np.int32)
    for d_n, c2w_n in zip(neighbor_depths, neighbor_c2ws):
        w2c_n = np.linalg.inv(c2w_n)
        pn = pts_w @ w2c_n[:3, :3].T + w2c_n[:3, 3][None, :]
        zn = pn[:, 2]
        in_front = zn > 0.05
        zn_s = np.where(in_front, zn, 1.0)
        un_f = np.rint(fx * (pn[:, 0] / zn_s) + cx)
        vn_f = np.rint(fy * (pn[:, 1] / zn_s) + cy)
        in_img = in_front & np.isfinite(un_f) & np.isfinite(vn_f) & (un_f >= 0) & (un_f < w) & (vn_f >= 0) & (vn_f < h)
        if not np.any(in_img):
            continue
        idx_v = np.nonzero(in_img)[0]
        un = un_f[idx_v].astype(np.int32)
        vn = vn_f[idx_v].astype(np.int32)
        dn_sample = d_n[vn, un].astype(np.float64)
        ok_n = (dn_sample > 0.05) & (np.abs(dn_sample - zn[idx_v]) <= float(rel_tol) * np.maximum(zn[idx_v], 0.1))
        agree_cnt[idx_v[ok_n]] += 1

    out = np.zeros_like(depth_i, dtype=np.float32)
    keep = agree_cnt >= min(int(min_agree), len(neighbor_depths))
    out[ys[keep], xs[keep]] = depth_i[ys[keep], xs[keep]]
    return out


def _clean_mesh_for_isaac(
    mesh,
    cam_positions: np.ndarray,
    *,
    min_cluster_tris: int = 200,
    min_cluster_frac: float = 0.004,
    taubin_iters: int = 3,
    skip_cluster_removal: bool = False,
) -> dict:
    """Remove floating islands, degenerate/non-manifold faces, and verify camera-facing outward normals."""
    import open3d as o3d

    n_tri_raw = int(len(mesh.triangles))
    mesh.remove_duplicated_vertices()
    mesh.remove_duplicated_triangles()
    mesh.remove_degenerate_triangles()
    mesh.remove_non_manifold_edges()
    mesh.remove_unreferenced_vertices()

    removed_islands = 0
    if not skip_cluster_removal and len(mesh.triangles) > 0:
        tri_clusters, cluster_n_tris, _ = mesh.cluster_connected_triangles()
        tri_clusters_np = np.asarray(tri_clusters)
        cluster_n_np = np.asarray(cluster_n_tris)
        if len(cluster_n_np) > 1:
            max_c = int(cluster_n_np.max())
            thresh = max(int(min_cluster_tris), int(math.ceil(float(min_cluster_frac) * float(max_c))))
            # Never wipe out the largest component
            keep_cluster = (cluster_n_np >= thresh) | (cluster_n_np == max_c)
            removed_islands = int((~keep_cluster).sum())
            drop_tri = ~keep_cluster[tri_clusters_np]
            if np.any(drop_tri):
                mesh.remove_triangles_by_mask(drop_tri)
                mesh.remove_unreferenced_vertices()

    # Volume-preserving Taubin smoothing (skip when GPU Surface Nets already smoothed vertices on GPU)
    if len(mesh.triangles) > 0:
        if int(taubin_iters) > 0:
            mesh = mesh.filter_smooth_taubin(number_of_iterations=int(taubin_iters))
        mesh.remove_degenerate_triangles()
        mesh.remove_non_manifold_edges()
        mesh.remove_unreferenced_vertices()
    mesh.compute_triangle_normals()
    mesh.compute_vertex_normals()

    # Verify outward camera-facing winding (critical for single-sided RTX LiDAR & PhysX contact normals)
    flipped_winding = False
    outward_agree = 1.0
    if len(mesh.triangles) > 0 and len(cam_positions) > 0:
        verts = np.asarray(mesh.vertices)
        tris = np.asarray(mesh.triangles)
        tri_nrm = np.asarray(mesh.triangle_normals)
        stride = max(1, len(tris) // 8000)
        t_sub = tris[::stride]
        n_sub = tri_nrm[::stride]
        centroids = (verts[t_sub[:, 0]] + verts[t_sub[:, 1]] + verts[t_sub[:, 2]]) / 3.0
        # Vector from each sampled triangle to its nearest training camera
        c_sub = cam_positions[:: max(1, len(cam_positions) // 64)]
        d2 = np.sum((centroids[:, None, :] - c_sub[None, :, :]) ** 2, axis=-1)
        nearest_cam = c_sub[np.argmin(d2, axis=1)]
        to_cam = nearest_cam - centroids
        to_cam = to_cam / np.maximum(1e-8, np.linalg.norm(to_cam, axis=1, keepdims=True))
        dots = np.sum(n_sub * to_cam, axis=1)
        outward_agree = float(np.mean(dots > 0.0))
        if outward_agree < 0.45:
            tris_flip = tris.copy()
            tris_flip[:, [1, 2]] = tris_flip[:, [2, 1]]
            mesh.triangles = o3d.utility.Vector3iVector(tris_flip)
            mesh.compute_triangle_normals()
            mesh.compute_vertex_normals()
            outward_agree = 1.0 - outward_agree
            flipped_winding = True

    return mesh, {
        "raw_triangles": n_tri_raw,
        "clean_triangles": int(len(mesh.triangles)),
        "clean_vertices": int(len(mesh.vertices)),
        "removed_floater_islands": removed_islands,
        "outward_normal_agreement": round(outward_agree, 4),
        "flipped_winding": flipped_winding,
        "is_edge_manifold": bool(mesh.is_edge_manifold()),
    }


def _decimate_mesh_clean(mesh, target_faces: int):
    """Quadric error metric decimation followed by manifold & normal cleanup for PhysX collision."""
    import open3d as o3d

    cur_f = int(len(mesh.triangles))
    if target_faces <= 0 or cur_f <= target_faces:
        out = o3d.geometry.TriangleMesh(mesh)
    else:
        out = mesh.simplify_quadric_decimation(target_number_of_triangles=int(target_faces))
    out.remove_duplicated_vertices()
    out.remove_duplicated_triangles()
    out.remove_degenerate_triangles()
    out.remove_non_manifold_edges()
    out.remove_unreferenced_vertices()
    out.compute_triangle_normals()
    out.compute_vertex_normals()
    return out


def _raycast_mesh_views(
    mesh,
    c2ws: list[np.ndarray],
    K: np.ndarray,
    w: int,
    h: int,
    *,
    ref_depths: list[np.ndarray] | None = None,
) -> tuple[list[np.ndarray], list[np.ndarray], dict]:
    """Headless Embree CPU raycast against extracted mesh (renders shaded + normal views and checks LiDAR fidelity)."""
    import open3d as o3d

    if len(mesh.triangles) == 0 or not c2ws:
        blank = [np.full((h, w, 3), 20, dtype=np.uint8) for _ in c2ws]
        return blank, blank, {"lidar_raycast_hit_rate": 0.0, "lidar_median_rel_depth_err": None}

    t_mesh = o3d.t.geometry.TriangleMesh.from_legacy(mesh)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(t_mesh)

    shaded_imgs: list[np.ndarray] = []
    normal_imgs: list[np.ndarray] = []
    hit_rates: list[float] = []
    depth_maes: list[float] = []

    K_o3d = o3d.core.Tensor(K.astype(np.float64))
    light_dir = np.array([0.35, -0.45, 0.82], dtype=np.float32)
    light_dir /= max(1e-6, float(np.linalg.norm(light_dir)))

    for idx, c2w in enumerate(c2ws):
        w2c = np.linalg.inv(c2w).astype(np.float64)
        rays = scene.create_rays_pinhole(
            intrinsic_matrix=K_o3d,
            extrinsic_matrix=o3d.core.Tensor(w2c),
            width_px=int(w),
            height_px=int(h),
        )
        ans = scene.cast_rays(rays)
        t_hit = ans["t_hit"].numpy()
        p_nrm = ans["primitive_normals"].numpy()
        hit = np.isfinite(t_hit) & (t_hit > 0.01) & (t_hit < 1e5)

        # Ray direction in world space (for camera-facing shading & normal sign consistency)
        ray_d = rays.numpy()[..., 3:6]
        # Orient normals toward camera ray for clean Lambertian shading
        dot_cam = np.sum(p_nrm * (-ray_d), axis=-1, keepdims=True)
        n_vis = np.where(dot_cam >= 0.0, p_nrm, -p_nrm)
        n_norm = np.linalg.norm(n_vis, axis=-1, keepdims=True)
        n_vis = n_vis / np.maximum(1e-6, n_norm)

        # Lambertian + cool sky fill shading (reveals micro-geometry cleanly without hiding bumps behind color)
        ndotl = np.clip(np.sum(n_vis * light_dir[None, None, :], axis=-1), 0.0, 1.0)
        ndotc = np.clip(np.sum(n_vis * (-ray_d), axis=-1), 0.0, 1.0)
        shade = 0.22 + 0.52 * ndotl + 0.26 * ndotc
        sh_rgb = np.zeros((h, w, 3), dtype=np.float32)
        sh_rgb[hit] = np.stack((shade[hit] * 0.94, shade[hit] * 0.96, shade[hit] * 1.00), axis=-1)
        sh_rgb[~hit] = np.array([0.08, 0.09, 0.11], dtype=np.float32)
        shaded_imgs.append((np.clip(sh_rgb, 0.0, 1.0) * 255.0).astype(np.uint8))

        nrm_rgb = np.zeros((h, w, 3), dtype=np.float32)
        nrm_rgb[hit] = 0.5 * n_vis[hit] + 0.5
        nrm_rgb[~hit] = np.array([0.08, 0.09, 0.11], dtype=np.float32)
        normal_imgs.append((np.clip(nrm_rgb, 0.0, 1.0) * 255.0).astype(np.uint8))

        if ref_depths is not None and idx < len(ref_depths):
            rd = ref_depths[idx]
            ref_valid = np.isfinite(rd) & (rd > 0.05)
            if np.any(ref_valid):
                # Raycast hit depth along camera Z axis = t_hit * ray_dir_cam_z
                cam_z_dir = np.sum(ray_d * c2w[:3, 2][None, None, :], axis=-1)
                z_mesh = t_hit * np.maximum(1e-4, cam_z_dir)
                both = ref_valid & hit
                hit_rates.append(float(np.mean(hit[ref_valid])))
                if np.any(both):
                    rel_e = np.abs(z_mesh[both] - rd[both]) / np.maximum(rd[both], 0.1)
                    depth_maes.append(float(np.median(rel_e)))

    metrics = {
        "lidar_raycast_hit_rate": round(sum(hit_rates) / len(hit_rates), 4) if hit_rates else None,
        "lidar_median_rel_depth_err": round(sum(depth_maes) / len(depth_maes), 5) if depth_maes else None,
    }
    return shaded_imgs, normal_imgs, metrics


def _save_mesh_preview_grid(
    out_path: Path,
    rgb_refs: list[np.ndarray],
    lidar_shaded: list[np.ndarray],
    lidar_normals: list[np.ndarray],
    coll_shaded: list[np.ndarray],
) -> Path:
    """Save 4-column visual inspection grid: [2DGS RGB | LiDAR Shaded Mesh | World Normals | PhysX Collision Mesh]."""
    rows = min(3, len(lidar_shaded))
    if rows == 0:
        return out_path
    h, w, _ = lidar_shaded[0].shape
    pad = 8
    header_h = 28
    canvas = Image.new("RGB", (w * 4 + pad * 5, header_h + rows * (h + pad) + pad), (20, 22, 26))
    draw = ImageDraw.Draw(canvas)
    titles = ["Rendered 2DGS RGB", "Isaac LiDAR Mesh (Shaded)", "Outward World Normals", "Isaac PhysX Collision Mesh"]
    for ci, title in enumerate(titles):
        draw.text((pad + ci * (w + pad) + 8, 6), title, fill=(235, 240, 245))

    for ri in range(rows):
        y0 = header_h + ri * (h + pad)
        cols = [rgb_refs[ri], lidar_shaded[ri], lidar_normals[ri], coll_shaded[ri]]
        for ci, img_np in enumerate(cols):
            x0 = pad + ci * (w + pad)
            canvas.paste(Image.fromarray(img_np), (x0, y0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return out_path


def extract_isaac_meshes(
    ply_path: str | Path,
    transforms_path: str | Path,
    out_dir: str | Path,
    *,
    surface_mode: str = "2dgs",
    device: str = "auto",
    backend: str = "auto",
    tsdf_backend: Literal["gpu_surfacenets", "open3d"] = "gpu_surfacenets",
    max_views: int = 200,
    render_max_edge: int = 800,
    alpha_thresh: float = 0.70,
    depth_consistency_neighbors: int = 6,
    depth_consistency_rel_tol: float = 0.045,
    voxel_size: float = 0.0,
    sdf_trunc: float = 0.0,
    depth_trunc: float = 0.0,
    lidar_target_faces: int = 600_000,
    collision_target_faces: int = 120_000,
    min_cluster_tris: int = 200,
    min_cluster_frac: float = 0.004,
    up_axis: Literal["z", "y", "none"] = "z",
    metric_scale: float = 1.0,
    camera_height_m: float = 0.0,
    scale_points: str | None = None,
    aruco_calib_json: str | Path | None = None,
    auto_aruco_images: str | Path | None = None,
    aruco_config: str | Path | None = None,
    aruco_dict: str | None = None,
    aruco_size_m: float | None = None,
    aruco_origin_id: int | None = None,
    export_usd: bool = True,
    collision_approximation: Literal["none", "sdf", "convexDecomposition"] = "none",
) -> dict:
    """Extract clean, floater-free, +Z-up Isaac Sim LiDAR & PhysX Collision meshes from a 2DGS/3DGS scene."""
    import open3d as o3d
    import trimesh

    t0 = perf_counter()
    ply_p = Path(ply_path)
    tf_p = Path(transforms_path)
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    dev = _resolve_dev(device)

    tf_info = load_transforms_json(tf_p)
    all_frames = tf_info["frames"]
    if not all_frames:
        raise ValueError(f"No camera frames found in {tf_p}")

    # Uniformly subsample views across trajectory while preserving dense coverage
    n_tot_v = len(all_frames)
    if n_tot_v > max(1, int(max_views)):
        sel_idx = [int((i * n_tot_v) // int(max_views)) for i in range(int(max_views))]
    else:
        sel_idx = list(range(n_tot_v))
    frames = [all_frames[i] for i in sel_idx]
    c2w_list = [fr["c2w"] for fr in frames]
    cam_pos = np.stack([m[:3, 3] for m in c2w_list], axis=0)

    # Scale resolution & intrinsics cleanly for fast crisp TSDF fusion
    orig_w, orig_h = int(tf_info["w"]), int(tf_info["h"])
    scale_res = min(1.0, float(render_max_edge) / float(max(orig_w, orig_h)))
    rw = max(64, int(round(orig_w * scale_res)) // 2 * 2)
    rh = max(64, int(round(orig_h * scale_res)) // 2 * 2)
    sx, sy = float(rw) / float(orig_w), float(rh) / float(orig_h)
    K_np = tf_info["K"].copy()
    K_np[0, 0] *= sx
    K_np[0, 2] *= sx
    K_np[1, 1] *= sy
    K_np[1, 2] *= sy
    K_t = torch.tensor(K_np, device=dev, dtype=torch.float32)

    # Load PLY directly into GPU memory when VRAM comfortably fits it (12M splats ≈ 2.8 GB on 24GB RTX 3090!)
    n_hdr, _, _ = _read_ply_header(ply_p)
    vram_gb = (float(torch.cuda.get_device_properties(dev).total_memory) / (1024.0 ** 3)) if dev.type == "cuda" else 0.0
    max_in_mem = 12_000_000 if vram_gb >= 20.0 else (6_000_000 if vram_gb >= 12.0 else 3_500_000)
    stream_ply = n_hdr > max_in_mem
    full_tensors: dict[str, Tensor] | None = None
    if not stream_ply:
        ply_d = load_standard_ply(ply_p, device=dev)
        sh_c = torch.cat((ply_d["sh_dc"], ply_d["sh_rest"]), dim=1) if ply_d["sh_rest"].numel() > 0 else ply_d["sh_dc"]
        full_tensors = {
            "means": ply_d["means"],
            "quats": ply_d["quats"],
            "log_scales": ply_d["log_scales"],
            "opacity_logits": ply_d["opacity_logits"],
            "sh_coeffs": sh_c,
        }
        sh_deg = int(round(math.sqrt(max(1, sh_c.size(1)))) - 1)
        del ply_d
    else:
        sh_deg = 3

    # Step 1: Render exact median depth + RGB + alpha for every selected camera view
    print(f"[Stage 4/4 Mesh] rendering {len(frames)} {rw}x{rh} median-depth views ({surface_mode}, stream={stream_ply})...", flush=True)
    rgbs_u8: list[np.ndarray] = []
    depths_raw: list[np.ndarray] = []
    alphas_list: list[np.ndarray] = []
    depth_samples: list[float] = []

    ply_mm: PlyMemmapReader | None = PlyMemmapReader(ply_p) if stream_ply else None
    try:
        with torch.no_grad():
            for vi, c2w in enumerate(c2w_list):
                w2c_t = torch.tensor(np.linalg.inv(c2w), device=dev, dtype=torch.float32)
                if full_tensors is not None:
                    m_v, q_v, ls_v, op_v, sh_v = (
                        full_tensors["means"], full_tensors["quats"], full_tensors["log_scales"],
                        full_tensors["opacity_logits"], full_tensors["sh_coeffs"],
                    )
                else:
                    assert ply_mm is not None
                    sub = ply_mm.frustum_subset(w2c_t, K_t, rw, rh, device=dev, margin=0.25, max_gaussians=2_000_000)
                    if int(sub["means"].size(0)) == 0:
                        rgbs_u8.append(np.zeros((rh, rw, 3), dtype=np.uint8))
                        depths_raw.append(np.zeros((rh, rw), dtype=np.float32))
                        alphas_list.append(np.zeros((rh, rw), dtype=np.float32))
                        continue
                    sh_v = torch.cat((sub["sh_dc"], sub["sh_rest"]), dim=1) if sub["sh_rest"].numel() > 0 else sub["sh_dc"]
                    sh_deg = int(round(math.sqrt(max(1, sh_v.size(1)))) - 1)
                    m_v, q_v, ls_v, op_v = sub["means"], sub["quats"], sub["log_scales"], sub["opacity_logits"]

                out = render_gaussians(
                    m_v, q_v, ls_v, op_v, sh_v, w2c_t, K_t, rw, rh,
                    sh_degree=sh_deg, need_depth=True, backend=backend,
                    surface_mode=surface_mode, packed=True,
                    expected_depth=True, depth_mode="median",
                )
                rgb_np = (out.rgb.detach().clamp(0.0, 1.0).cpu().numpy() * 255.0).astype(np.uint8)
                alp_np = out.alpha.detach().cpu().numpy().astype(np.float32)
                dep_t = out.median_depth if (out.median_depth is not None and surface_mode == "2dgs") else out.depth
                dep_np = dep_t.detach().cpu().numpy().astype(np.float32)
                valid_d = np.isfinite(dep_np) & (dep_np > 0.05) & (alp_np >= float(alpha_thresh))
                dep_clean = np.where(valid_d, dep_np, 0.0).astype(np.float32)
                rgbs_u8.append(rgb_np)
                depths_raw.append(dep_clean)
                alphas_list.append(alp_np)
                if np.any(valid_d):
                    v_vals = dep_clean[valid_d]
                    depth_samples.append(float(np.median(v_vals)))
                if stream_ply:
                    del m_v, q_v, ls_v, op_v, sh_v
                if (vi + 1) % 50 == 0 or (vi + 1) == len(frames):
                    print(f"  rendered {vi + 1}/{len(frames)} depth views ({perf_counter() - t0:.1f}s)", flush=True)
    finally:
        if ply_mm is not None:
            ply_mm.close()

    del full_tensors
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # Auto-calibrate scene scale, depth_trunc, voxel_size, sdf_trunc cleanly from actual camera+depth geometry
    cam_center = np.median(cam_pos, axis=0)
    cam_rad = float(np.median(np.linalg.norm(cam_pos - cam_center[None, :], axis=1))) if len(cam_pos) >= 2 else 1.0
    med_depth = float(np.median(depth_samples)) if depth_samples else max(1.0, cam_rad)
    scene_scale = max(0.5, cam_rad, med_depth)
    eff_depth_trunc = float(depth_trunc) if depth_trunc > 0.0 else max(2.5 * med_depth, 3.2 * cam_rad, 3.0)
    eff_voxel = float(voxel_size) if voxel_size > 0.0 else max(1e-4, scene_scale / 280.0)
    eff_sdf_trunc = float(sdf_trunc) if sdf_trunc > 0.0 else (4.0 * eff_voxel)

    # Step 2: Multi-view depth consistency filtering + Sparse-Hash TSDF Fusion
    trunc_mult = max(2.0, float(eff_sdf_trunc) / max(1e-6, float(eff_voxel)))
    t_fuse = perf_counter()

    # Pairwise camera proximity + viewing-direction alignment (critical for back-and-forth aerial drone surveys!)
    cam_d2 = np.sum((cam_pos[:, None, :] - cam_pos[None, :, :]) ** 2, axis=-1)
    cam_fwd = np.stack([m[:3, 2] for m in c2w_list], axis=0)
    cam_fwd = cam_fwd / np.maximum(1e-8, np.linalg.norm(cam_fwd, axis=1, keepdims=True))
    cos_sim = np.clip(cam_fwd @ cam_fwd.T, -1.0, 1.0)
    # Penalize opposing-direction cameras so neighbors share overlapping ground footprint
    dir_score = np.where(cos_sim > 0.35, cos_sim * cos_sim, 1e-4)
    cam_cost = cam_d2 / dir_score
    np.fill_diagonal(cam_cost, np.inf)
    k_nbr = min(max(0, int(depth_consistency_neighbors)), max(0, len(frames) - 1))

    fused_depths: list[np.ndarray] = []
    kept_px_ratios: list[float] = []
    for vi in range(len(frames)):
        d_cur = depths_raw[vi]
        d_cur = np.where((d_cur > 0.05) & (d_cur <= eff_depth_trunc), d_cur, 0.0).astype(np.float32)
        n_before = int(np.count_nonzero(d_cur > 0.05))
        if k_nbr > 0 and n_before > 0:
            nbr_ids = np.argsort(cam_cost[vi])[:k_nbr].tolist()
            d_filt = filter_depth_multiview_consistency(
                d_cur, c2w_list[vi], K_np,
                [depths_raw[ni] for ni in nbr_ids],
                [c2w_list[ni] for ni in nbr_ids],
                rel_tol=float(depth_consistency_rel_tol),
                min_agree=1,
                device=dev,
            )
            # Safety fallback if views have minimal overlap (e.g. tiny sparse synthetic test)
            if int(np.count_nonzero(d_filt > 0.05)) >= max(64, int(0.05 * n_before)):
                d_cur = d_filt
        n_after = int(np.count_nonzero(d_cur > 0.05))
        if n_before > 0:
            kept_px_ratios.append(float(n_after) / float(n_before))
        fused_depths.append(d_cur)

    w_thresh = 2.0 if len(frames) >= 16 else 1.0
    tsdf_backend_used = str(tsdf_backend)
    mesh_sfm: o3d.geometry.TriangleMesh | None = None
    gpu_sn_stats: dict | None = None

    if tsdf_backend_used == "gpu_surfacenets":
        from .gpu_tsdf import fuse_and_extract_gpu_surface_nets

        print(
            f"[Stage 4/4 TSDF] fusing {len(frames)} views via GPU-Direct-TSDF SurfaceNets | "
            f"voxel={eff_voxel:.5f} | trunc={trunc_mult:.1f}x | depth_trunc={eff_depth_trunc:.2f}...",
            flush=True,
        )
        pre_dec = max(int(lidar_target_faces) * 3 // 2, 950_000) if int(lidar_target_faces) > 0 else 0
        verts_np, tris_np, cols_np, gpu_sn_stats = fuse_and_extract_gpu_surface_nets(
            fused_depths,
            rgbs_u8,
            c2w_list,
            K_np,
            voxel_size=eff_voxel,
            sdf_trunc=eff_sdf_trunc,
            depth_trunc=eff_depth_trunc,
            weight_threshold=w_thresh,
            device=dev,
            block_res=2,
            max_active_voxels=22_000_000,
            taubin_iters=2,
            min_cluster_tris=min_cluster_tris,
            min_cluster_frac=min_cluster_frac,
            pre_decimate_target=pre_dec,
        )
        if len(tris_np) > 0:
            mesh_sfm = o3d.geometry.TriangleMesh()
            mesh_sfm.vertices = o3d.utility.Vector3dVector(verts_np)
            mesh_sfm.triangles = o3d.utility.Vector3iVector(tris_np)
            mesh_sfm.vertex_colors = o3d.utility.Vector3dVector(cols_np)
            if "voxel_size_used" in gpu_sn_stats:
                eff_voxel = float(gpu_sn_stats["voxel_size_used"])
        else:
            print("[Stage 4/4 TSDF] GPU SurfaceNets returned 0 triangles; falling back to Open3D VoxelBlockGrid", flush=True)
            tsdf_backend_used = "open3d"

    if mesh_sfm is None:
        tsdf_backend_used = "open3d"
        print(
            f"[Stage 4/4 TSDF] fusing {len(frames)} views via Open3D VoxelBlockGrid | "
            f"voxel={eff_voxel:.5f} | trunc={trunc_mult:.1f}x | depth_trunc={eff_depth_trunc:.2f}...",
            flush=True,
        )
        vbg = o3d.t.geometry.VoxelBlockGrid(
            attr_names=("tsdf", "weight", "color"),
            attr_dtypes=(o3d.core.float32, o3d.core.float32, o3d.core.float32),
            attr_channels=((1), (1), (3)),
            voxel_size=float(eff_voxel),
            block_resolution=16,
            block_count=50_000,
            device=o3d.core.Device("CPU:0"),
        )
        K_o3d = o3d.core.Tensor(K_np.astype(np.float64))
        for vi, d_cur in enumerate(fused_depths):
            if int(np.count_nonzero(d_cur > 0.05)) < 16:
                continue
            ext_o3d = o3d.core.Tensor(np.linalg.inv(c2w_list[vi]).astype(np.float64))
            depth_t = o3d.t.geometry.Image(o3d.core.Tensor(np.ascontiguousarray(d_cur, dtype=np.float32)))
            color_t = o3d.t.geometry.Image(o3d.core.Tensor(np.ascontiguousarray(rgbs_u8[vi].astype(np.float32) / 255.0)))
            frustum_blocks = vbg.compute_unique_block_coordinates(
                depth_t, K_o3d, ext_o3d, 1.0, float(eff_depth_trunc), float(trunc_mult)
            )
            if frustum_blocks.shape[0] == 0:
                continue
            vbg.integrate(
                frustum_blocks, depth_t, color_t, K_o3d, ext_o3d, 1.0, float(eff_depth_trunc), float(trunc_mult)
            )

        mesh_sfm = vbg.extract_triangle_mesh(weight_threshold=w_thresh).to_legacy()
        if len(mesh_sfm.triangles) == 0 and w_thresh > 0.5:
            mesh_sfm = vbg.extract_triangle_mesh(weight_threshold=0.5).to_legacy()
        del vbg
        gc.collect()

    # Step 3: Floater removal, Taubin micro-ripple smoothing, manifold cleanup & outward camera-facing normal verification
    if tsdf_backend_used == "gpu_surfacenets":
        mesh_sfm, clean_stats = _clean_mesh_for_isaac(
            mesh_sfm,
            cam_pos,
            min_cluster_tris=min_cluster_tris,
            min_cluster_frac=min_cluster_frac,
            taubin_iters=0,
            skip_cluster_removal=True,
        )
        if gpu_sn_stats is not None:
            clean_stats["raw_triangles"] = int(gpu_sn_stats.get("raw_triangles", clean_stats["raw_triangles"]))
            clean_stats["removed_floater_islands"] = int(gpu_sn_stats.get("removed_floater_islands", 0))
    else:
        mesh_sfm, clean_stats = _clean_mesh_for_isaac(
            mesh_sfm, cam_pos, min_cluster_tris=min_cluster_tris, min_cluster_frac=min_cluster_frac
        )
    print(
        f"[Stage 4/4 Clean] raw={clean_stats['raw_triangles']:,} -> clean={clean_stats['clean_triangles']:,} tris | "
        f"removed_islands={clean_stats['removed_floater_islands']} | outward_nrm={clean_stats['outward_normal_agreement']:.3f} ({perf_counter() - t_fuse:.1f}s)",
        flush=True,
    )

    # Build LiDAR-detail mesh & PhysX-collision mesh in SfM frame first (so Embree raycast matches exact camera views!)
    mesh_lidar_sfm = _decimate_mesh_clean(mesh_sfm, lidar_target_faces)
    mesh_coll_sfm = _decimate_mesh_clean(mesh_lidar_sfm, collision_target_faces)

    # Step 4: Headless Embree Raycast verification (actual LiDAR hit rate & depth accuracy + 4-column visual preview!)
    prev_ids = [int((i * len(frames)) // min(3, len(frames))) for i in range(min(3, len(frames)))]
    prev_c2ws = [c2w_list[i] for i in prev_ids]
    prev_rgbs = [rgbs_u8[i] for i in prev_ids]
    prev_deps = [fused_depths[i] for i in prev_ids]

    lidar_sh, lidar_nrm, lidar_ray_stats = _raycast_mesh_views(mesh_lidar_sfm, prev_c2ws, K_np, rw, rh, ref_depths=prev_deps)
    coll_sh, _, coll_ray_stats = _raycast_mesh_views(mesh_coll_sfm, prev_c2ws, K_np, rw, rh, ref_depths=prev_deps)
    preview_p = _save_mesh_preview_grid(out_p / "mesh_preview.png", prev_rgbs, lidar_sh, lidar_nrm, coll_sh)

    # Step 5: Rigid +Z-up Isaac Sim coordinate alignment & multi-format + native USD export
    verts_sfm = np.asarray(mesh_lidar_sfm.vertices)
    tf_raw_meta = json.loads(Path(transforms_path).read_text(encoding="utf-8"))
    aruco_cal_used: dict | None = None
    if aruco_calib_json is not None and Path(aruco_calib_json).is_file():
        aruco_cal_used = json.loads(Path(aruco_calib_json).read_text(encoding="utf-8"))
    elif auto_aruco_images is not None and Path(auto_aruco_images).is_dir():
        from ..core.aruco_calib import calibrate_scene_from_aruco

        aruco_cal_used = calibrate_scene_from_aruco(
            auto_aruco_images,
            transforms_path,
            out_p / "aruco_calib",
            ply_path=None,
            config_path=aruco_config,
            dict_name=aruco_dict,
            uniform_size_m=aruco_size_m,
            origin_id=aruco_origin_id,
            up_axis=("y" if up_axis == "y" else "z"),
            apply_transform=False,
        )

    if aruco_cal_used is not None and "sfm_to_metric" in aruco_cal_used:
        S_isaac = np.asarray(aruco_cal_used["sfm_to_metric"], dtype=np.float64)
        eff_metric_scale = float(aruco_cal_used.get("metric_scale", np.linalg.det(S_isaac[:3, :3]) ** (1.0 / 3.0)))
        scale_source = "aruco_calibration"
    elif (
        "sim3_applied" in tf_raw_meta
        and abs(float(metric_scale) - 1.0) < 1e-6
        and float(camera_height_m) <= 0.0
        and not scale_points
    ):
        # Input transforms.json & PLY are already in calibrated metric coordinates: preserve exact frame!
        S_isaac = np.eye(4, dtype=np.float64)
        eff_metric_scale = 1.0
        scale_source = "already_metric_transforms"
    else:
        eff_metric_scale, scale_source = resolve_metric_scale(
            verts_sfm,
            c2w_list,
            metric_scale=metric_scale,
            camera_height_m=camera_height_m,
            scale_points=scale_points,
        )
        S_isaac = compute_isaac_alignment_transform(verts_sfm, c2w_list, up_axis=up_axis, metric_scale=eff_metric_scale)
    S_inv = np.linalg.inv(S_isaac)

    mesh_lidar = o3d.geometry.TriangleMesh(mesh_lidar_sfm)
    mesh_coll = o3d.geometry.TriangleMesh(mesh_coll_sfm)
    mesh_lidar.transform(S_isaac)
    mesh_coll.transform(S_isaac)
    mesh_lidar.compute_triangle_normals()
    mesh_lidar.compute_vertex_normals()
    mesh_coll.compute_triangle_normals()
    mesh_coll.compute_vertex_normals()

    lidar_ply_p = out_p / "mesh_lidar.ply"
    lidar_obj_p = out_p / "mesh_lidar.obj"
    coll_obj_p = out_p / "mesh_collision.obj"
    coll_glb_p = out_p / "mesh_collision.glb"

    o3d.io.write_triangle_mesh(str(lidar_ply_p), mesh_lidar, write_vertex_normals=True, write_vertex_colors=True)
    o3d.io.write_triangle_mesh(str(lidar_obj_p), mesh_lidar, write_vertex_normals=True, write_vertex_colors=True)
    o3d.io.write_triangle_mesh(str(coll_obj_p), mesh_coll, write_vertex_normals=True, write_vertex_colors=False)

    # Export clean GLB for Isaac Sim / Blender / Web viewers via trimesh
    vc_coll = np.asarray(mesh_coll.vertex_colors)
    tm_coll = trimesh.Trimesh(
        vertices=np.asarray(mesh_coll.vertices),
        faces=np.asarray(mesh_coll.triangles),
        vertex_normals=np.asarray(mesh_coll.vertex_normals),
        vertex_colors=(np.clip(vc_coll * 255.0, 0, 255).astype(np.uint8) if len(vc_coll) == len(mesh_coll.vertices) else None),
        process=False,
    )
    tm_coll.export(str(coll_glb_p))

    usd_outputs: dict[str, str] = {}
    if export_usd:
        t_usd = perf_counter()
        usd_outputs = export_isaac_usda_scene(
            out_p,
            lidar_vertices=np.asarray(mesh_lidar.vertices),
            lidar_triangles=np.asarray(mesh_lidar.triangles),
            lidar_normals=np.asarray(mesh_lidar.vertex_normals),
            lidar_colors=np.asarray(mesh_lidar.vertex_colors),
            collision_vertices=np.asarray(mesh_coll.vertices),
            collision_triangles=np.asarray(mesh_coll.triangles),
            collision_normals=np.asarray(mesh_coll.vertex_normals),
            up_axis=up_axis,
            meters_per_unit=1.0,
            collision_approximation=collision_approximation,
        )
        print(f"[Stage 4/4 USD] exported {Path(usd_outputs['scene_isaac_usda']).name} (approx={collision_approximation}, {perf_counter() - t_usd:.1f}s)", flush=True)

    align_info = {
        "up_axis": up_axis,
        "metric_scale": float(eff_metric_scale),
        "scale_source": scale_source,
        "sfm_to_isaac": S_isaac.tolist(),
        "isaac_to_sfm": S_inv.tolist(),
    }
    align_p = out_p / "sfm_to_isaac.json"
    align_p.write_text(json.dumps(align_info, indent=2), encoding="utf-8")

    v_l = np.asarray(mesh_lidar.vertices)
    bbox_min = v_l.min(axis=0).round(4).tolist() if len(v_l) > 0 else [0.0, 0.0, 0.0]
    bbox_max = v_l.max(axis=0).round(4).tolist() if len(v_l) > 0 else [0.0, 0.0, 0.0]
    elapsed = round(perf_counter() - t0, 2)

    report = {
        "status": "ok",
        "elapsed_s": elapsed,
        "surface_mode": surface_mode,
        "tsdf_backend": tsdf_backend_used,
        "views_fused": len(frames),
        "render_resolution": [rw, rh],
        "voxel_size": round(eff_voxel, 6),
        "sdf_trunc": round(eff_sdf_trunc, 6),
        "depth_trunc": round(eff_depth_trunc, 3),
        "multiview_depth_keep_ratio": round(sum(kept_px_ratios) / len(kept_px_ratios), 4) if kept_px_ratios else 1.0,
        "cleanup": clean_stats,
        "mesh_lidar": {
            "vertices": int(len(mesh_lidar.vertices)),
            "triangles": int(len(mesh_lidar.triangles)),
            "is_edge_manifold": bool(mesh_lidar.is_edge_manifold()),
            "bbox_min": bbox_min,
            "bbox_max": bbox_max,
            **lidar_ray_stats,
        },
        "mesh_collision": {
            "vertices": int(len(mesh_coll.vertices)),
            "triangles": int(len(mesh_coll.triangles)),
            "is_edge_manifold": bool(mesh_coll.is_edge_manifold()),
            **coll_ray_stats,
        },
        "isaac_alignment": {
            "up_axis": up_axis,
            "metric_scale": round(float(eff_metric_scale), 6),
            "scale_source": scale_source,
            "collision_approximation": str(collision_approximation),
        },
        "outputs": {
            "mesh_lidar_ply": str(lidar_ply_p),
            "mesh_lidar_obj": str(lidar_obj_p),
            "mesh_collision_obj": str(coll_obj_p),
            "mesh_collision_glb": str(coll_glb_p),
            **usd_outputs,
            "sfm_to_isaac_json": str(align_p),
            "mesh_preview_png": str(preview_p),
        },
    }
    (out_p / "mesh_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report
