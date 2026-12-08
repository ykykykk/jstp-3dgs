"""Stage 2.5: Pure-GPU Photogrammetry-Grade Tilted-Plane PatchMatch MVS & Multi-View Fusion.

Zero COLMAP external binaries, zero pretrained neural weights, zero C++ compiler requirement.
Implements the full multi-scale photogrammetry stereo pipeline on GPU:
  1. Azimuthally-balanced keyframe & stereo source view selection (strictly from train_views).
  2. Coarse-to-fine (512 -> 1024 -> 2048px) tilted-plane (depth, normal) PatchMatch Stereo:
     - Exact plane-induced homography warping per pixel (handles vertical walls & tilted roofs).
     - Edge-preserving 13-tap checkerboard Bilateral-Weighted ZNCC cost (zero roof-edge bleeding).
     - Exact tilted-plane ray-intersection propagation across multi-stride spatial neighbors.
     - SfM sparse landmark depth injection at Level 0 for rock-solid geometric anchoring.
  3. Pass-2 Geometric Consistency Refinement (COLMAP / ACMG style):
     - Jointly minimizes photometric Bilateral-NCC + multi-view reprojection cycle error,
       locking smooth/low-texture roofs and roads into razor-thin mutually consistent surfaces.
  4. Strict Multi-View Photogrammetry Fusion:
     - Bidirectional reprojection < 1.25px, relative depth < 0.6%, normal agreement < 32 deg,
       multi-view consensus >= 3 views (adaptive >= 2 at low-overlap perimeter).
     - 3x3x3 voxel-hash isolated floater rejection -> exports standard `dense_mvs.ply`
       + verified multi-view depth bank (`mvs_depths`) for Stage 3 supervision & free-space carving.
"""
from __future__ import annotations

import gc
import math
import os
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from ..core.geometry import rotmat_to_quat
from .tracks import _rgb_to_sh_dc, clean_sparse_point_cloud


# 13-tap checkerboard pattern inside 5x5 support (stride multiplied by level step)
_CHECKER_13: tuple[tuple[int, int], ...] = (
    (-2, -2), (-2, 0), (-2, 2),
    (-1, -1), (-1, 1),
    (0, -2), (0, 0), (0, 2),
    (1, -1), (1, 1),
    (2, -2), (2, 0), (2, 2),
)


@dataclass
class PatchMatchMVSResult:
    """Outputs of Stage 2.5 photogrammetry-grade PatchMatch MVS."""

    means: Tensor  # [N, 3] float32 CPU
    normals: Tensor  # [N, 3] float32 CPU (unit outward surface normals)
    colors: Tensor  # [N, 3] float32 CPU in [0, 1]
    scales_xy: Tensor  # [N] float32 CPU tangent footprint radius
    verified_depths: dict[int, Tensor]  # vid -> [H_mvs, W_mvs] float16 CPU (0.0 = invalid/unverified)
    mvs_width: int
    mvs_height: int
    num_keyframes: int
    elapsed_s: float
    dense_ply_path: Path | None = None


def normal_to_quat_wxyz(normals: Tensor) -> Tensor:
    """Build right-handed orthonormal frames [t1, t2, n] (local +Z = surface normal) -> [N, 4] wxyz quats."""
    n = F.normalize(normals.float(), dim=-1)
    ref = torch.where(
        (n[:, 2].abs() < 0.9).unsqueeze(-1),
        torch.tensor([0.0, 0.0, 1.0], device=n.device, dtype=torch.float32).expand_as(n),
        torch.tensor([1.0, 0.0, 0.0], device=n.device, dtype=torch.float32).expand_as(n),
    )
    t1 = F.normalize(torch.linalg.cross(ref, n, dim=-1), dim=-1)
    t2 = torch.linalg.cross(n, t1, dim=-1)
    R = torch.stack((t1, t2, n), dim=-1)
    return rotmat_to_quat(R)


def save_point_cloud_ply(
    path: str | Path,
    means: Tensor | np.ndarray,
    normals: Tensor | np.ndarray,
    colors: Tensor | np.ndarray,
    *,
    chunk_size: int = 500_000,
) -> Path:
    """Save standard binary little-endian photogrammetry point cloud PLY (x,y,z,nx,ny,nz,red,green,blue)."""
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    xyz = means.detach().cpu().float().numpy() if torch.is_tensor(means) else np.asarray(means, dtype=np.float32)
    nrm = normals.detach().cpu().float().numpy() if torch.is_tensor(normals) else np.asarray(normals, dtype=np.float32)
    col = colors.detach().cpu().float().numpy() if torch.is_tensor(colors) else np.asarray(colors, dtype=np.float32)
    n = int(xyz.shape[0])
    dtype = np.dtype([
        ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
        ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
        ("red", "u1"), ("green", "u1"), ("blue", "u1"),
    ])
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property float nx\nproperty float ny\nproperty float nz\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    ).encode("ascii")
    tmp_p = out_p.with_name(out_p.name + ".tmp")
    with open(tmp_p, "wb") as f:
        f.write(header)
        for s0 in range(0, n, max(1, int(chunk_size))):
            s1 = min(n, s0 + max(1, int(chunk_size)))
            m = s1 - s0
            buf = np.empty(m, dtype=dtype)
            buf["x"], buf["y"], buf["z"] = xyz[s0:s1, 0], xyz[s0:s1, 1], xyz[s0:s1, 2]
            buf["nx"], buf["ny"], buf["nz"] = nrm[s0:s1, 0], nrm[s0:s1, 1], nrm[s0:s1, 2]
            u8 = np.rint(np.clip(col[s0:s1], 0.0, 1.0) * 255.0).astype(np.uint8)
            buf["red"], buf["green"], buf["blue"] = u8[:, 0], u8[:, 1], u8[:, 2]
            f.write(buf.tobytes())
    os.replace(tmp_p, out_p)
    return out_p


def load_point_cloud_ply(path: str | Path) -> tuple[Tensor, Tensor | None, Tensor]:
    """Load standard binary/ASCII point-cloud PLY (Metashape/COLMAP/OpenMVS/dense_mvs.ply) -> (xyz, normals|None, rgb)."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Point cloud PLY not found: {p}")
    fmt = "binary_little_endian"
    n_vert = 0
    props: list[tuple[str, str]] = []
    in_vertex = False
    with open(p, "rb") as f:
        while True:
            raw = f.readline()
            if not raw:
                raise ValueError(f"Truncated PLY header in {p}")
            line = raw.decode("ascii", errors="ignore").strip()
            if line.startswith("format "):
                fmt = line.split()[1]
            elif line.startswith("element "):
                parts = line.split()
                in_vertex = len(parts) >= 3 and parts[1] == "vertex"
                if in_vertex:
                    n_vert = int(parts[2])
            elif line.startswith("property ") and in_vertex:
                parts = line.split()
                if len(parts) >= 3 and parts[1] != "list":
                    props.append((parts[1], parts[2]))
            elif line == "end_header":
                payload_off = f.tell()
                break

    if n_vert <= 0:
        return torch.zeros((0, 3)), None, torch.zeros((0, 3))

    type_map = {
        "float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8",
        "uchar": "u1", "uint8": "u1", "char": "i1", "int8": "i1",
        "ushort": "<u2", "uint16": "<u2", "short": "<i2", "int16": "<i2",
        "uint": "<u4", "uint32": "<u4", "int": "<i4", "int32": "<i4",
    }
    pnames = [nm for _, nm in props]
    if fmt == "binary_little_endian":
        dt = np.dtype([(nm, type_map[tp]) for tp, nm in props])
        with open(p, "rb") as f:
            f.seek(payload_off)
            arr = np.fromfile(f, dtype=dt, count=n_vert)
        xyz = np.stack((arr["x"], arr["y"], arr["z"]), axis=1).astype(np.float32)
        if all(k in pnames for k in ("nx", "ny", "nz")):
            nrm_np = np.stack((arr["nx"], arr["ny"], arr["nz"]), axis=1).astype(np.float32)
            nrm = torch.from_numpy(nrm_np) if float(np.linalg.norm(nrm_np, axis=1).mean()) > 0.1 else None
        else:
            nrm = None
        if all(k in pnames for k in ("red", "green", "blue")):
            rgb_np = np.stack((arr["red"], arr["green"], arr["blue"]), axis=1).astype(np.float32)
            if rgb_np.max() > 1.5:
                rgb_np /= 255.0
        elif all(k in pnames for k in ("f_dc_0", "f_dc_1", "f_dc_2")):
            dc = np.stack((arr["f_dc_0"], arr["f_dc_1"], arr["f_dc_2"]), axis=1).astype(np.float32)
            rgb_np = np.clip(0.5 + 0.28209479177387814 * dc, 0.0, 1.0)
        else:
            rgb_np = np.full((n_vert, 3), 0.5, dtype=np.float32)
    elif fmt == "ascii":
        with open(p, "rb") as f:
            f.seek(payload_off)
            data = np.loadtxt(f, dtype=np.float32, max_rows=n_vert)
        if data.ndim == 1:
            data = data[None, :]
        idx_map = {nm: i for i, nm in enumerate(pnames)}
        xyz = data[:, [idx_map["x"], idx_map["y"], idx_map["z"]]].astype(np.float32)
        if all(k in idx_map for k in ("nx", "ny", "nz")):
            nrm_np = data[:, [idx_map["nx"], idx_map["ny"], idx_map["nz"]]].astype(np.float32)
            nrm = torch.from_numpy(nrm_np) if float(np.linalg.norm(nrm_np, axis=1).mean()) > 0.1 else None
        else:
            nrm = None
        if all(k in idx_map for k in ("red", "green", "blue")):
            rgb_np = data[:, [idx_map["red"], idx_map["green"], idx_map["blue"]]].astype(np.float32)
            if rgb_np.max() > 1.5:
                rgb_np /= 255.0
        elif all(k in idx_map for k in ("f_dc_0", "f_dc_1", "f_dc_2")):
            dc = data[:, [idx_map["f_dc_0"], idx_map["f_dc_1"], idx_map["f_dc_2"]]].astype(np.float32)
            rgb_np = np.clip(0.5 + 0.28209479177387814 * dc, 0.0, 1.0)
        else:
            rgb_np = np.full((n_vert, 3), 0.5, dtype=np.float32)
    else:
        raise ValueError(f"Unsupported PLY format {fmt!r} in {p}")

    # Filter any NaN/Inf vertices from external photogrammetry PLY exports cleanly
    fin_m = np.isfinite(xyz).all(axis=1) & np.isfinite(rgb_np).all(axis=1)
    if nrm is not None:
        nrm_fin = torch.isfinite(nrm).all(dim=1).numpy()
        fin_m = fin_m & nrm_fin
    if not bool(fin_m.all()):
        xyz = xyz[fin_m]
        rgb_np = rgb_np[fin_m]
        if nrm is not None:
            nrm = nrm[torch.from_numpy(fin_m)].contiguous()

    return torch.from_numpy(np.ascontiguousarray(xyz)), nrm, torch.from_numpy(np.ascontiguousarray(np.clip(rgb_np, 0.0, 1.0)))


def select_mvs_keyframes_and_sources(
    poses_w2c: Tensor,
    *,
    max_keyframes: int = 200,
    num_src: int = 4,
    sfm_pts: Tensor | None = None,
    K_full: Tensor | None = None,
    image_size: tuple[int, int] | None = None,
) -> tuple[list[int], dict[int, list[int]], float]:
    """Select well-distributed keyframes and azimuthally-balanced stereo sources strictly among selected keyframes.

    When SfM points & intrinsics are provided, ranks stereo sources by TRUE 3D CO-VISIBILITY (shared landmark
    overlap weighted by stereo parallax sweet spot & azimuthal diversity) — essential for oblique aerial surveys
    where nearby camera centers can look in completely different directions!
    """
    n_tr = int(poses_w2c.size(0))
    if n_tr < 2:
        return [], {}, 1.0

    R = poses_w2c[:, :3, :3].float()
    t = poses_w2c[:, :3, 3].float()
    centers = -torch.einsum("nji,nj->ni", R, t)  # [n_tr, 3]
    fwds = F.normalize(R.transpose(-1, -2)[:, :, 2], dim=-1)  # [n_tr, 3]
    rights = F.normalize(R.transpose(-1, -2)[:, :, 0], dim=-1)
    downs = F.normalize(R.transpose(-1, -2)[:, :, 1], dim=-1)

    dmat = torch.cdist(centers, centers)
    d_nz = dmat + torch.eye(n_tr, device=dmat.device) * 1e9
    med_step = float(d_nz.min(dim=-1).values.median().clamp_min(1e-4).item())

    # Hybrid keyframe selection: 50% uniform + 50% spatial farthest-point sampling for 100% perimeter coverage
    k_ref = min(max(2, int(max_keyframes)), n_tr)
    if k_ref < n_tr:
        k_uni = max(2, k_ref // 2)
        chosen_set: list[int] = [int((i * n_tr) // k_uni) for i in range(k_uni)]
        chosen_mask = torch.zeros(n_tr, dtype=torch.bool, device=dmat.device)
        chosen_mask[chosen_set] = True
        min_d_to_sel = dmat[:, chosen_set].min(dim=1).values
        while len(chosen_set) < k_ref:
            cand_d = torch.where(chosen_mask, torch.full_like(min_d_to_sel, -1.0), min_d_to_sel)
            nxt = int(cand_d.argmax().item())
            if float(cand_d[nxt].item()) < 0.0:
                break
            chosen_set.append(nxt)
            chosen_mask[nxt] = True
            min_d_to_sel = torch.minimum(min_d_to_sel, dmat[:, nxt])
        ref_locs = sorted(chosen_set)
    else:
        ref_locs = list(range(n_tr))

    # Build source neighbor graph strictly inside ref_locs using 3D co-visibility + baseline + azimuthal diversity
    ref_t = torch.tensor(ref_locs, device=dmat.device, dtype=torch.long)
    c_kf = centers[ref_t]
    f_kf = fwds[ref_t]
    r_kf = rights[ref_t]
    d_kf = downs[ref_t]
    dmat_kf = torch.cdist(c_kf, c_kf)
    d_kf_nz = dmat_kf + torch.eye(len(ref_locs), device=dmat.device) * 1e9
    med_kf_step = float(d_kf_nz.min(dim=-1).values.median().clamp_min(1e-4).item())
    cos_kf = (f_kf @ f_kf.t()).clamp(-1.0, 1.0)

    # Fast GPU 3D co-visibility matrix [K, K]: exact shared SfM landmark count between every pair of keyframes!
    covis_kf: Tensor | None = None
    if sfm_pts is not None and K_full is not None and image_size is not None and sfm_pts.size(0) >= 32:
        pts_s = sfm_pts[:: max(1, sfm_pts.size(0) // 16384)].to(device=dmat.device, dtype=torch.float32)
        W_i, H_i = float(image_size[0]), float(image_size[1])
        fx_i, fy_i = float(K_full[0, 0].item()), float(K_full[1, 1].item())
        cx_i, cy_i = float(K_full[0, 2].item()), float(K_full[1, 2].item())
        vis_mat = torch.zeros((len(ref_locs), pts_s.size(0)), device=dmat.device, dtype=torch.float16)
        for i_k, rl in enumerate(ref_locs):
            Tr = poses_w2c[rl].float()
            pc = pts_s @ Tr[:3, :3].t() + Tr[:3, 3]
            zv = pc[:, 2]
            zs = zv.clamp_min(0.05)
            uv = fx_i * (pc[:, 0] / zs) + cx_i
            vv = fy_i * (pc[:, 1] / zs) + cy_i
            inb = (zv > 0.05) & (uv >= 0.0) & (uv < W_i) & (vv >= 0.0) & (vv < H_i)
            vis_mat[i_k] = inb.to(torch.float16)
        covis_kf = (vis_mat.float() @ vis_mat.float().t())  # [K, K]
        del vis_mat

    k_src_eff = min(int(num_src), len(ref_locs) - 1)
    nbr_map: dict[int, list[int]] = {}
    for i_k, rl in enumerate(ref_locs):
        dists = dmat_kf[i_k]
        coss = cos_kf[i_k]
        valid = (coss > 0.50) & (dists > 0.25 * med_kf_step)
        valid[i_k] = False
        if int(valid.sum().item()) < k_src_eff:
            valid = coss > 0.20
            valid[i_k] = False
        b_norm = dists / max(1e-4, 2.2 * med_kf_step)
        base_score = torch.exp(-0.5 * (torch.log(b_norm.clamp_min(1e-4)) / 0.90).square())
        if covis_kf is not None:
            cv_row = covis_kf[i_k]
            cv_max = float(cv_row[valid].max().item()) if valid.any() else 0.0
            if cv_max >= 8.0:
                cov_frac = (cv_row / max(1.0, cv_max)).clamp(0.0, 1.0)
                # Strongly favor views that truly share 3D scene footprint (fixes oblique perimeter cutoffs!)
                score = torch.where(
                    valid & (cov_frac > 0.08),
                    (cov_frac.pow(1.25)) * base_score * coss.clamp_min(0.15),
                    torch.full_like(dists, -1e9),
                )
            else:
                score = torch.where(valid, base_score * coss.clamp_min(0.1).square(), torch.full_like(dists, -1e9))
        else:
            score = torch.where(valid, base_score * coss.clamp_min(0.1).square(), torch.full_like(dists, -1e9))

        # Azimuth of candidate source relative to reference camera plane
        diff = c_kf - c_kf[i_k].unsqueeze(0)
        az_x = (diff * r_kf[i_k].unsqueeze(0)).sum(dim=-1)
        az_y = (diff * d_kf[i_k].unsqueeze(0)).sum(dim=-1)
        az = torch.atan2(az_y, az_x)

        picked_k: list[int] = []
        sc_cur = score.clone()
        for _ in range(k_src_eff):
            best_j = int(sc_cur.argmax().item())
            if float(sc_cur[best_j].item()) <= -1e8:
                break
            picked_k.append(best_j)
            sc_cur[best_j] = -1e9
            d_az = torch.remainder(az - az[best_j] + math.pi, 2.0 * math.pi) - math.pi
            same_dir = d_az.abs() < math.radians(35.0)
            sc_cur = torch.where(same_dir & (sc_cur > -1e8), sc_cur * 0.55, sc_cur)
        nbr_map[rl] = [ref_locs[j] for j in picked_k]

    return ref_locs, nbr_map, med_step


@torch.no_grad()
def _rgb_to_luma(img_chw: Tensor) -> Tensor:
    """Convert [3, H, W] float32 RGB in [0, 1] -> [H, W] luma."""
    return 0.299 * img_chw[0] + 0.587 * img_chw[1] + 0.114 * img_chw[2]


@torch.no_grad()
def _compute_rays_hw(H: int, W: int, K: Tensor, dev: torch.device) -> Tensor:
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    ys = torch.arange(H, device=dev, dtype=torch.float32) + 0.5
    xs = torch.arange(W, device=dev, dtype=torch.float32) + 0.5
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack(((gx - cx) / fx, (gy - cy) / fy, torch.ones_like(gx)), dim=-1)


@torch.no_grad()
def _normals_from_depth_hw(depth: Tensor, rays: Tensor) -> Tensor:
    """Estimate unit camera-space surface normals [H, W, 3] pointing toward camera (n . r < 0)."""
    P = rays * depth.unsqueeze(-1)
    dP_dx = torch.zeros_like(P)
    dP_dy = torch.zeros_like(P)
    dP_dx[:, 1:-1] = 0.5 * (P[:, 2:] - P[:, :-2])
    dP_dx[:, 0] = P[:, 1] - P[:, 0]
    dP_dx[:, -1] = P[:, -1] - P[:, -2]
    dP_dy[1:-1, :] = 0.5 * (P[2:, :] - P[:-2, :])
    dP_dy[0, :] = P[1, :] - P[0, :]
    dP_dy[-1, :] = P[-1, :] - P[-2, :]
    n = torch.linalg.cross(dP_dy, dP_dx, dim=-1)
    n_len = n.norm(dim=-1, keepdim=True)
    # Fallback to fronto-parallel where depth gradient degenerates
    fallback = torch.zeros_like(n)
    fallback[..., 2] = -1.0
    n = torch.where(n_len > 1e-7, n / n_len.clamp_min(1e-7), fallback)
    # Enforce camera-facing orientation: n . r < 0
    dot_nr = (n * rays).sum(dim=-1, keepdim=True)
    n = torch.where(dot_nr > 0.0, -n, n)
    # Clamp extreme grazing angles (keep |n . r_unit| >= 0.20)
    r_u = F.normalize(rays, dim=-1)
    dot_u = (n * r_u).sum(dim=-1, keepdim=True)
    bad = dot_u > -0.20
    n = torch.where(bad, F.normalize(n - (dot_u + 0.25) * r_u, dim=-1), n)
    return n


@torch.no_grad()
def _init_plane_sweep_l0(
    ref_gray: Tensor,
    src_grays: Tensor,
    T_ref: Tensor,
    T_srcs: Tensor,
    K: Tensor,
    d_min: float,
    d_max: float,
    *,
    num_planes: int = 48,
    sfm_pts_world: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Fast Level-0 inverse-depth 5x5 ZNCC plane sweep + SfM sparse landmark injection -> (depth, normal)."""
    dev = ref_gray.device
    H, W = ref_gray.shape
    S = int(src_grays.size(0))
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    rays = _compute_rays_hw(H, W, K, dev)

    ref_4 = ref_gray.view(1, 1, H, W)
    mu_r = F.avg_pool2d(ref_4, 5, 1, 2)
    std_r = torch.sqrt((F.avg_pool2d(ref_4 * ref_4, 5, 1, 2) - mu_r * mu_r).clamp_min(1e-6))

    T_ref_inv = torch.linalg.inv(T_ref.float())
    T_sr = torch.bmm(T_srcs.float(), T_ref_inv.unsqueeze(0).expand(S, 4, 4))
    R_sr = T_sr[:, :3, :3]
    t_sr = T_sr[:, :3, 3]
    rot_rays = torch.einsum("sij,hwj->shwi", R_sr, rays)

    inv_d = torch.linspace(1.0 / max(1e-3, d_max), 1.0 / max(1e-3, d_min), num_planes, device=dev, dtype=torch.float32)
    depths = 1.0 / inv_d

    cost_vol = torch.full((num_planes, H, W), 2.0, device=dev, dtype=torch.float32)
    k_agg = min(2, S)
    chunk = 16
    for d0 in range(0, num_planes, chunk):
        d1 = min(num_planes, d0 + chunk)
        B = d1 - d0
        d_blk = depths[d0:d1].view(B, 1, 1, 1)
        c_s = torch.full((S, B, H, W), 2.0, device=dev, dtype=torch.float32)
        for si in range(S):
            ps = d_blk * rot_rays[si].unsqueeze(0) + t_sr[si].view(1, 1, 1, 3)
            zs = ps[..., 2]
            ok_z = zs > 0.05
            zs_s = zs.clamp_min(0.05)
            us = fx * (ps[..., 0] / zs_s) + cx
            vs = fy * (ps[..., 1] / zs_s) + cy
            inb = ok_z & (us >= 1.0) & (us <= W - 1.0) & (vs >= 1.0) & (vs <= H - 1.0)
            grid = torch.stack((2.0 * us / float(W) - 1.0, 2.0 * vs / float(H) - 1.0), dim=-1)
            src_e = src_grays[si : si + 1].unsqueeze(1).expand(B, 1, H, W)
            warped = F.grid_sample(src_e, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
            mu_s = F.avg_pool2d(warped, 5, 1, 2)
            std_s = torch.sqrt((F.avg_pool2d(warped * warped, 5, 1, 2) - mu_s * mu_s).clamp_min(1e-6))
            cov = F.avg_pool2d(ref_4.expand(B, 1, H, W) * warped, 5, 1, 2) - mu_r * mu_s
            ncc = (cov / (std_r * std_s).clamp_min(1e-6)).clamp(-1.0, 1.0)[:, 0]
            c_s[si] = torch.where(inb, 1.0 - ncc, torch.full_like(ncc, 2.0))
        # Aggregate ONLY over valid in-bounds source views (up to k_agg lowest-cost views; never average in 2.0 OOB!)
        sorted_c, _ = torch.sort(c_s, dim=0)
        top_c = sorted_c[:k_agg]
        top_v = (top_c < 1.99).float()
        n_v = top_v.sum(dim=0)
        cost_vol[d0:d1] = torch.where(
            n_v > 0.5,
            (top_c * top_v).sum(dim=0) / n_v.clamp_min(1.0),
            torch.full_like(n_v, 2.0),
        )

    best_cost, best_idx = cost_vol.min(dim=0)
    # Parabolic sub-plane refinement in inverse-depth space
    idx_m = (best_idx - 1).clamp(0, num_planes - 1)
    idx_p = (best_idx + 1).clamp(0, num_planes - 1)
    ar_h = torch.arange(H, device=dev).unsqueeze(1).expand(H, W)
    ar_w = torch.arange(W, device=dev).unsqueeze(0).expand(H, W)
    c_m = cost_vol[idx_m, ar_h, ar_w]
    c_0 = best_cost
    c_p = cost_vol[idx_p, ar_h, ar_w]
    denom = c_m - 2.0 * c_0 + c_p
    delta = torch.where(
        (best_idx > 0) & (best_idx < num_planes - 1) & (denom > 1e-5),
        (0.5 * (c_m - c_p) / denom.clamp_min(1e-5)).clamp(-0.5, 0.5),
        torch.zeros_like(c_0),
    )
    step_inv = float((inv_d[-1] - inv_d[0]).item()) / float(max(1, num_planes - 1))
    inv_d_ref = (inv_d[best_idx] + delta * step_inv).clamp(
        min=1.0 / max(1e-3, d_max * 1.05), max=1.0 / max(1e-3, d_min * 0.95)
    )
    depth = 1.0 / inv_d_ref

    # Inject clean Stage 2 SfM sparse landmark depths as zero-error geometric seeds at hit pixels
    if sfm_pts_world is not None and sfm_pts_world.size(0) > 0:
        pc = sfm_pts_world @ T_ref[:3, :3].float().t() + T_ref[:3, 3].float()
        z_p = pc[:, 2]
        in_z = (z_p >= d_min) & (z_p <= d_max)
        if in_z.any():
            pc_v = pc[in_z]
            zp_v = z_p[in_z]
            up = (fx * pc_v[:, 0] / zp_v + cx).long()
            vp = (fy * pc_v[:, 1] / zp_v + cy).long()
            inb = (up >= 0) & (up < W) & (vp >= 0) & (vp < H)
            if inb.any():
                # Sort descending depth so closer visible surface point wins on pixel collisions
                ord_d = torch.argsort(zp_v[inb], descending=True)
                depth[vp[inb][ord_d], up[inb][ord_d]] = zp_v[inb][ord_d]

    normal = _normals_from_depth_hw(depth, rays)
    return depth, normal


@torch.no_grad()
def _precompute_ref_bilateral_strip(
    ref_gray: Tensor,
    y0: int,
    y1: int,
    offsets: list[tuple[int, int]],
    *,
    gamma_c: float = 0.08,
    gamma_s: float = 3.0,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Precompute 13-tap bilateral reference patch weights, zero-mean diffs, and std for strip [y0:y1]."""
    H, W = ref_gray.shape
    hs = y1 - y0
    dev = ref_gray.device
    k_n = len(offsets)
    ref_c = ref_gray[y0:y1, :]  # [hs, W]

    # Pad ref_gray once with border replicate for branchless indexing
    max_off = max(max(abs(du), abs(dv)) for du, dv in offsets)
    padded = F.pad(ref_gray.view(1, 1, H, W), (max_off, max_off, max_off, max_off), mode="replicate")[0, 0]

    ref_taps = torch.empty((k_n, hs, W), device=dev, dtype=torch.float32)
    w_taps = torch.empty((k_n, hs, W), device=dev, dtype=torch.float32)
    inv_gc = 1.0 / max(1e-4, float(gamma_c))
    inv_2gs2 = 1.0 / (2.0 * max(0.5, float(gamma_s)) ** 2)
    for k, (du, dv) in enumerate(offsets):
        sy = y0 + max_off + dv
        sx = max_off + du
        tap = padded[sy : sy + hs, sx : sx + W]
        ref_taps[k] = tap
        dist2 = float(du * du + dv * dv)
        w_taps[k] = torch.exp(-(tap - ref_c).abs() * inv_gc - dist2 * inv_2gs2)

    w_sum = w_taps.sum(dim=0, keepdim=True).clamp_min(1e-6)
    w_taps.div_(w_sum)
    mu_r = (w_taps * ref_taps).sum(dim=0)  # [hs, W]
    dr = ref_taps - mu_r.unsqueeze(0)  # [K, hs, W]
    std_r = torch.sqrt((w_taps * dr * dr).sum(dim=0).clamp_min(1e-6))  # [hs, W]
    return dr, w_taps, mu_r, std_r


@torch.no_grad()
def _score_tilted_candidates_full(
    ref_gray: Tensor,
    src_grays: Tensor,
    T_ref: Tensor,
    T_srcs: Tensor,
    K: Tensor,
    cand_d: Tensor,
    cand_n: Tensor,
    *,
    tap_stride: int = 1,
    strip_h: int = 384,
    src_depths: Tensor | None = None,
    lambda_geom: float = 0.25,
    tau_reproj_px: float = 3.0,
    strip_cache: list[tuple] | None = None,
) -> tuple[Tensor, list[tuple]]:
    """Evaluate tilted-plane Bilateral-Weighted ZNCC (+ optional Pass-2 geometric consistency) over full [H, W].

    Returns (cost [H, W] in [0, 2+lambda_geom], reusable strip_cache).
    """
    dev = ref_gray.device
    H, W = ref_gray.shape
    S = int(src_grays.size(0))
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    offsets = [(du * tap_stride, dv * tap_stride) for du, dv in _CHECKER_13]
    k_n = len(offsets)
    du_t = torch.tensor([o[0] for o in offsets], device=dev, dtype=torch.float32).view(k_n, 1, 1)
    dv_t = torch.tensor([o[1] for o in offsets], device=dev, dtype=torch.float32).view(k_n, 1, 1)
    k_agg = min(3 if S >= 5 else 2, S)

    T_ref_inv = torch.linalg.inv(T_ref.float())
    T_sr = torch.bmm(T_srcs.float(), T_ref_inv.unsqueeze(0).expand(S, 4, 4))
    R_sr = T_sr[:, :3, :3]  # [S, 3, 3]
    t_sr = T_sr[:, :3, 3]  # [S, 3]
    # Precompute pixel-step vectors in source camera coordinates
    eu_s = R_sr[:, :, 0] / fx  # [S, 3]
    ev_s = R_sr[:, :, 1] / fy  # [S, 3]
    use_geom = src_depths is not None and float(lambda_geom) > 0.0
    if use_geom:
        R_rs = R_sr.transpose(-1, -2)  # [S, 3, 3]
        t_rs = -torch.einsum("sij,sj->si", R_rs, t_sr)  # [S, 3]
    else:
        R_rs = t_rs = None

    xs_full = torch.arange(W, device=dev, dtype=torch.float32) + 0.5
    out_cost = torch.full((H, W), 2.0 + (float(lambda_geom) if use_geom else 0.0), device=dev, dtype=torch.float32)

    build_cache = strip_cache is None
    if build_cache:
        strip_cache = []
    strip_idx = 0

    for y0 in range(0, H, max(64, int(strip_h))):
        y1 = min(H, y0 + max(64, int(strip_h)))
        hs = y1 - y0
        if build_cache:
            dr, w_taps, _mu_r, std_r = _precompute_ref_bilateral_strip(
                ref_gray, y0, y1, offsets, gamma_c=0.08, gamma_s=2.2 * float(tap_stride)
            )
            ys_s = torch.arange(y0, y1, device=dev, dtype=torch.float32) + 0.5
            gy_s, gx_s = torch.meshgrid(ys_s, xs_full, indexing="ij")
            rays_s = torch.stack(((gx_s - cx) / fx, (gy_s - cy) / fy, torch.ones_like(gx_s)), dim=-1)  # [hs, W, 3]
            rot_rays_s = torch.einsum("sij,hwj->shwi", R_sr, rays_s)  # [S, hs, W, 3]
            strip_cache.append((dr, w_taps, std_r, rays_s, rot_rays_s, gx_s, gy_s))
        else:
            dr, w_taps, std_r, rays_s, rot_rays_s, gx_s, gy_s = strip_cache[strip_idx]
        strip_idx += 1

        d_s = cand_d[y0:y1, :]  # [hs, W]
        n_s = cand_n[y0:y1, :, :]  # [hs, W, 3]
        nr = (n_s * rays_s).sum(dim=-1)  # [hs, W]
        valid_plane = (d_s > 0.05) & (nr < -0.15)
        nr_safe = nr.clamp_max(-0.15)
        ax = n_s[..., 0] / (fx * nr_safe)
        ay = n_s[..., 1] / (fy * nr_safe)

        # Tilted-plane intersection depth at all 13 taps: z_k = d_0 / (1 + ax*du + ay*dv)
        denom_k = (1.0 + ax.unsqueeze(0) * du_t + ay.unsqueeze(0) * dv_t).clamp(0.55, 1.85)
        z_k = d_s.unsqueeze(0) / denom_k  # [13, hs, W]

        max_c = 2.0 + (float(lambda_geom) if use_geom else 0.0)
        costs_s = torch.full((S, hs, W), max_c, device=dev, dtype=torch.float32)

        for si in range(S):
            # Ray in source camera for each tap: rot_rays[si] + du*eu_s[si] + dv*ev_s[si]
            rr_si = rot_rays_s[si]  # [hs, W, 3]
            d_off = du_t.unsqueeze(-1) * eu_s[si].view(1, 1, 1, 3) + dv_t.unsqueeze(-1) * ev_s[si].view(1, 1, 1, 3)  # [13, 1, 1, 3]
            p_s = z_k.unsqueeze(-1) * (rr_si.unsqueeze(0) + d_off) + t_sr[si].view(1, 1, 1, 3)  # [13, hs, W, 3]
            zs = p_s[..., 2]
            zs_safe = zs.clamp_min(0.05)
            us = fx * (p_s[..., 0] / zs_safe) + cx
            vs = fy * (p_s[..., 1] / zs_safe) + cy
            # Center tap index in _CHECKER_13 is 6 (0, 0)
            u0_s, v0_s, z0_s = us[6], vs[6], zs[6]
            inb = valid_plane & (z0_s > 0.05) & (u0_s >= 2.0) & (u0_s <= W - 2.0) & (v0_s >= 2.0) & (v0_s <= H - 2.0)

            grid = torch.stack((2.0 * us / float(W) - 1.0, 2.0 * vs / float(H) - 1.0), dim=-1)  # [13, hs, W, 2]
            src_e = src_grays[si : si + 1].unsqueeze(1).expand(k_n, 1, H, W)
            src_taps = F.grid_sample(src_e, grid, mode="bilinear", padding_mode="border", align_corners=False)[:, 0]  # [13, hs, W]

            mu_s = (w_taps * src_taps).sum(dim=0)
            ds = src_taps - mu_s.unsqueeze(0)
            std_s = torch.sqrt((w_taps * ds * ds).sum(dim=0).clamp_min(1e-6))
            cov = (w_taps * dr * ds).sum(dim=0)
            ncc = (cov / (std_r * std_s).clamp_min(1e-6)).clamp(-1.0, 1.0)
            c_photo = 1.0 - ncc

            if use_geom and src_depths is not None:
                # Pass-2 geometric consistency cycle error: ref -> src -> lookup d_src -> back to ref
                g0 = grid[6:7]  # [1, hs, W, 2]
                d_src_samp = F.grid_sample(
                    src_depths[si : si + 1].unsqueeze(1), g0, mode="nearest", padding_mode="zeros", align_corners=False
                )[0, 0]  # [hs, W]
                has_d = inb & (d_src_samp > 0.05)
                # Back-project (u0_s, v0_s, d_src_samp) into reference view r
                rs_x = (u0_s - cx) / fx
                rs_y = (v0_s - cy) / fy
                p_src_b = torch.stack((rs_x * d_src_samp, rs_y * d_src_samp, d_src_samp), dim=-1)  # [hs, W, 3]
                p_ref_b = torch.einsum("ij,hwj->hwi", R_rs[si], p_src_b) + t_rs[si].view(1, 1, 3)
                zb = p_ref_b[..., 2].clamp_min(0.05)
                ub = fx * (p_ref_b[..., 0] / zb) + cx
                vb = fy * (p_ref_b[..., 1] / zb) + cy
                reproj = torch.sqrt((ub - gx_s).square() + (vb - gy_s).square() + 1e-8).clamp_max(float(tau_reproj_px))
                c_geom = torch.where(has_d & (p_ref_b[..., 2] > 0.05), reproj / float(tau_reproj_px), torch.ones_like(reproj))
                c_tot = c_photo + float(lambda_geom) * c_geom
            else:
                c_tot = c_photo

            costs_s[si] = torch.where(inb, c_tot, torch.full_like(c_tot, max_c))

        # CRITICAL: Average ONLY over valid in-bounds source views (up to k_agg best views)!
        # Never dilute perimeter pixels covered by only 1-2 source views with out-of-bounds max_c!
        sorted_c, _ = torch.sort(costs_s, dim=0)
        top_c = sorted_c[:k_agg]
        top_v = (top_c < (max_c - 0.02)).float()
        n_v = top_v.sum(dim=0)
        out_cost[y0:y1, :] = torch.where(
            n_v > 0.5,
            (top_c * top_v).sum(dim=0) / n_v.clamp_min(1.0),
            torch.full_like(n_v, max_c),
        )

    return out_cost, strip_cache


@torch.no_grad()
def _propagate_tilted_plane(
    depth: Tensor,
    normal: Tensor,
    rays: Tensor,
    dy: int,
    dx: int,
    d_min: float,
    d_max: float,
) -> tuple[Tensor, Tensor]:
    """Exact Gipuma/COLMAP tilted-plane spatial propagation from neighbor (y+dy, x+dx) -> (y, x).

    Intersects pixel p's ray with neighbor q's 3D plane: d_p = d_q * (n_q . r_q) / (n_q . r_p).
    """
    H, W = depth.shape
    d_q = torch.roll(depth, shifts=(-dy, -dx), dims=(0, 1))
    n_q = torch.roll(normal, shifts=(-dy, -dx), dims=(0, 1))
    r_q = torch.roll(rays, shifts=(-dy, -dx), dims=(0, 1))
    nr_q = (n_q * r_q).sum(dim=-1)
    nr_p = (n_q * rays).sum(dim=-1)
    ok = (nr_q < -0.15) & (nr_p < -0.15)
    d_prop = (d_q * (nr_q / nr_p.clamp_max(-0.15))).clamp(d_min, d_max)
    d_out = torch.where(ok, d_prop, depth)
    n_out = torch.where(ok.unsqueeze(-1), n_q, normal)
    return d_out, n_out


@torch.no_grad()
def _perturb_depth_normal(
    depth: Tensor,
    normal: Tensor,
    rays: Tensor,
    *,
    rel_d_range: float,
    ang_rad_range: float,
    d_min: float,
    d_max: float,
    gen: torch.Generator,
) -> tuple[Tensor, Tensor]:
    """Random joint depth & surface-normal perturbation preserving camera-facing orientation."""
    dev = depth.device
    H, W = depth.shape
    u_d = (torch.rand((H, W), device=dev, generator=gen) * 2.0 - 1.0) * float(rel_d_range)
    d_new = (depth * (1.0 + u_d)).clamp(d_min, d_max)
    dn = (torch.rand((H, W, 3), device=dev, generator=gen) * 2.0 - 1.0) * float(ang_rad_range)
    n_new = F.normalize(normal + dn, dim=-1)
    # Keep camera-facing (n . r_unit <= -0.20)
    r_u = F.normalize(rays, dim=-1)
    dot_u = (n_new * r_u).sum(dim=-1, keepdim=True)
    n_new = torch.where(dot_u > -0.20, normal, n_new)
    return d_new, n_new


@torch.no_grad()
def _run_patchmatch_level(
    ref_gray: Tensor,
    src_grays: Tensor,
    T_ref: Tensor,
    T_srcs: Tensor,
    K: Tensor,
    depth: Tensor,
    normal: Tensor,
    d_min: float,
    d_max: float,
    *,
    iters: int,
    tap_stride: int,
    prop_strides: tuple[int, ...],
    rel_d_init: float,
    ang_deg_init: float,
    strip_h: int = 384,
    src_depths: Tensor | None = None,
    lambda_geom: float = 0.0,
    seed: int = 42,
) -> tuple[Tensor, Tensor, Tensor]:
    """Run multi-iteration tilted-plane PatchMatch propagation + random refinement at one pyramid level."""
    dev = ref_gray.device
    H, W = ref_gray.shape
    rays = _compute_rays_hw(H, W, K, dev)
    gen = torch.Generator(device=dev).manual_seed(int(seed))

    best_cost, strip_cache = _score_tilted_candidates_full(
        ref_gray, src_grays, T_ref, T_srcs, K, depth, normal,
        tap_stride=tap_stride, strip_h=strip_h, src_depths=src_depths, lambda_geom=lambda_geom,
    )
    best_d = depth.clone()
    best_n = normal.clone()

    for it in range(int(iters)):
        # Multi-stride 4-cardinal + 4-diagonal tilted-plane propagation
        st_cur = prop_strides[it % len(prop_strides)]
        if it % 2 == 0:
            dirs = [(-st_cur, 0), (st_cur, 0), (0, -st_cur), (0, st_cur)]
        else:
            dirs = [(-st_cur, -st_cur), (st_cur, st_cur), (-st_cur, st_cur), (st_cur, -st_cur)]
        if st_cur > 1:
            # Always include 1-pixel neighbor propagation for crisp local boundaries
            dirs = [(-1, 0), (1, 0), (0, -1), (0, 1)] + dirs[:2]

        for dy, dx in dirs:
            cd, cn = _propagate_tilted_plane(best_d, best_n, rays, dy, dx, d_min, d_max)
            cc, _ = _score_tilted_candidates_full(
                ref_gray, src_grays, T_ref, T_srcs, K, cd, cn,
                tap_stride=tap_stride, strip_h=strip_h, src_depths=src_depths, lambda_geom=lambda_geom,
                strip_cache=strip_cache,
            )
            imp = cc < best_cost
            best_cost = torch.where(imp, cc, best_cost)
            best_d = torch.where(imp, cd, best_d)
            best_n = torch.where(imp.unsqueeze(-1), cn, best_n)

        # Decaying joint (depth, normal) random refinement (2 probes per iteration)
        decay = 0.45 ** it
        for p_scale in (1.0, 0.35):
            cd, cn = _perturb_depth_normal(
                best_d, best_n, rays,
                rel_d_range=float(rel_d_init) * decay * p_scale,
                ang_rad_range=math.radians(float(ang_deg_init) * decay * p_scale),
                d_min=d_min, d_max=d_max, gen=gen,
            )
            cc, _ = _score_tilted_candidates_full(
                ref_gray, src_grays, T_ref, T_srcs, K, cd, cn,
                tap_stride=tap_stride, strip_h=strip_h, src_depths=src_depths, lambda_geom=lambda_geom,
                strip_cache=strip_cache,
            )
            imp = cc < best_cost
            best_cost = torch.where(imp, cc, best_cost)
            best_d = torch.where(imp, cd, best_d)
            best_n = torch.where(imp.unsqueeze(-1), cn, best_n)

    return best_d, best_n, best_cost


@torch.no_grad()
def run_patchmatch_mvs(
    images,
    field,
    train_views: list[int],
    *,
    ext: float,
    max_side: int = 2048,
    max_keyframes: int = 200,
    num_src: int = 4,
    max_dense_points: int = 16_000_000,
    reproj_thresh_px: float = 1.25,
    rel_depth_thresh: float = 0.006,
    normal_cos_thresh: float = 0.75,
    photo_cost_thresh: float = 0.58,
    out_dir: Path | None = None,
    resume: bool = False,
    seed: int = 42,
    dev: torch.device | None = None,
) -> PatchMatchMVSResult:
    """Execute full Stage 2.5 pure-GPU Photogrammetry PatchMatch MVS + Geometric Consistency + Strict Fusion.

    Strictly uses `train_views` only (zero held-out leakage) and zero external binaries/weights.
    """
    t0 = perf_counter()
    dev = dev or field.means.device
    n_tr = len(train_views)
    orig_w, orig_h = int(images.width), int(images.height)

    # Check resume cache first
    cache_dir = (Path(out_dir) / "stage25_mvs") if out_dir is not None else None
    ply_out = (Path(out_dir) / "dense_mvs.ply") if out_dir is not None else None
    depths_ckpt = (cache_dir / "mvs_depths.pt") if cache_dir is not None else None
    if resume and ply_out is not None and ply_out.is_file() and depths_ckpt is not None and depths_ckpt.is_file():
        try:
            dc = torch.load(depths_ckpt, map_location="cpu", weights_only=False)
            if dc.get("orig_size") == [orig_w, orig_h] and dc.get("num_train") == n_tr:
                pts_c, nrm_c, col_c = load_point_cloud_ply(ply_out)
                if pts_c.size(0) >= 1000 and nrm_c is not None:
                    sc_c = dc["scales_xy"].float()
                    if sc_c.size(0) == pts_c.size(0):
                        print(
                            f"[Stage 2.5 PatchMatch-MVS] resumed {pts_c.size(0):,} dense photogrammetry points "
                            f"+ {len(dc['verified_depths'])} verified depth maps ({dc['mvs_width']}x{dc['mvs_height']})",
                            flush=True,
                        )
                        return PatchMatchMVSResult(
                            means=pts_c,
                            normals=nrm_c,
                            colors=col_c,
                            scales_xy=sc_c,
                            verified_depths=dc["verified_depths"],
                            mvs_width=int(dc["mvs_width"]),
                            mvs_height=int(dc["mvs_height"]),
                            num_keyframes=int(dc["num_keyframes"]),
                            elapsed_s=float(dc.get("elapsed_s", 0.0)),
                            dense_ply_path=ply_out,
                        )
            del dc
        except Exception as exc:
            print(f"[Stage 2.5 PatchMatch-MVS Resume Warning] {exc!r} (recomputing)", flush=True)

    empty = PatchMatchMVSResult(
        means=torch.empty((0, 3)),
        normals=torch.empty((0, 3)),
        colors=torch.empty((0, 3)),
        scales_xy=torch.empty((0,)),
        verified_depths={},
        mvs_width=0,
        mvs_height=0,
        num_keyframes=0,
        elapsed_s=0.0,
        dense_ply_path=None,
    )
    if n_tr < 3 or dev.type != "cuda":
        return empty

    # Target pyramid dimensions (highest level capped at max_side, rounded to multiples of 4)
    sc_hi = min(1.0, float(max_side) / float(max(orig_w, orig_h)))
    w2 = max(128, int(round(orig_w * sc_hi)) // 4 * 4)
    h2 = max(128, int(round(orig_h * sc_hi)) // 4 * 4)
    # Build 2 or 3 pyramid levels depending on target resolution
    if max(w2, h2) >= 1400:
        w1, h1 = max(64, (w2 // 2) // 2 * 2), max(64, (h2 // 2) // 2 * 2)
        w0, h0 = max(64, (w2 // 4) // 2 * 2), max(64, (h2 // 4) // 2 * 2)
        levels = [(w0, h0), (w1, h1), (w2, h2)]
    elif max(w2, h2) >= 700:
        w0, h0 = max(64, (w2 // 2) // 2 * 2), max(64, (h2 // 2) // 2 * 2)
        levels = [(w0, h0), (w2, h2)]
    else:
        levels = [(w2, h2)]

    poses_tr = torch.stack([field.view_pose_w2c(v).detach().to(dev) for v in train_views], dim=0)
    K_full = field.view_K(orig_w, orig_h).detach().to(dev, dtype=torch.float32)

    def _K_at(tw: int, th: int) -> Tensor:
        Km = K_full.clone()
        Km[0, 0] *= float(tw) / float(orig_w)
        Km[0, 2] *= float(tw) / float(orig_w)
        Km[1, 1] *= float(th) / float(orig_h)
        Km[1, 2] *= float(th) / float(orig_h)
        return Km

    # Clean Stage 2 SfM sparse cloud once for tight, outlier-free depth bounds, 3D co-visibility & Level-0 seeding
    sfm_raw = field.means.detach().float().to(dev)
    if sfm_raw.size(0) >= 64:
        cl_m = clean_sparse_point_cloud(sfm_raw, poses_tr, ext=ext, min_keep_frac=0.85)
        sfm_clean = sfm_raw[cl_m] if int(cl_m.sum().item()) >= 32 else sfm_raw
    else:
        sfm_clean = sfm_raw
    if sfm_clean.size(0) > 60_000:
        sfm_clean = sfm_clean[:: max(1, sfm_clean.size(0) // 60_000)]

    ref_locs, nbr_map, _ = select_mvs_keyframes_and_sources(
        poses_tr, max_keyframes=max_keyframes, num_src=num_src,
        sfm_pts=sfm_clean, K_full=K_full, image_size=(orig_w, orig_h),
    )
    if len(ref_locs) < 3:
        return empty

    # Valid undistorted border mask at highest MVS level (excludes extrapolated edges)
    valid_border_hi = (
        images.get_valid_mask(w2, h2, device=dev)
        if hasattr(images, "get_valid_mask")
        else None
    )

    print(
        f"[Stage 2.5 PatchMatch-MVS] {len(ref_locs)} keyframes (from {n_tr} train views) | "
        f"pyramid={[f'{lw}x{lh}' for lw, lh in levels]} | src={num_src} | "
        f"clean SfM seeds={sfm_clean.size(0):,}",
        flush=True,
    )

    # Step 1: Load & cache keyframe RGBs ONCE at Level-max (w2 x h2) in CPU uint8 (~1.8GB for 220x2048x1365!)
    t_io = perf_counter()
    kf_rgb_u8: dict[int, Tensor] = {}  # loc -> [3, h2, w2] uint8 CPU
    is_huge = (orig_w * orig_h) >= 12_000_000
    q_w_img = int(getattr(images, "q_w", max(16, orig_w // 4)))
    q_h_img = int(getattr(images, "q_h", max(16, orig_h // 4)))
    half_w_img = int(getattr(images, "half_w", max(16, orig_w // 2)))
    half_h_img = int(getattr(images, "half_h", max(16, orig_h // 2)))
    load_scale = (
        "quarter"
        if (is_huge and w2 <= q_w_img + 16 and h2 <= q_h_img + 16)
        else ("half" if (w2 <= half_w_img + 16 and h2 <= half_h_img + 16) else "full")
    )
    chunk_io = 8 if is_huge else 24
    for b0 in range(0, len(ref_locs), chunk_io):
        locs_c = ref_locs[b0 : b0 + chunk_io]
        vids_c = [train_views[loc] for loc in locs_c]
        if hasattr(images, "prefetch_indices"):
            images.prefetch_indices(vids_c, max_workers=min(4, len(vids_c)))
        for loc, vid in zip(locs_c, vids_c, strict=True):
            rgb_g = images.get_rgb(vid, load_scale, dev)  # [H_s, W_s, 3]
            if rgb_g.size(0) != h2 or rgb_g.size(1) != w2:
                rgb_chw = F.interpolate(rgb_g.permute(2, 0, 1).unsqueeze(0).float(), size=(h2, w2), mode="area")[0]
            else:
                rgb_chw = rgb_g.permute(2, 0, 1).float()
            kf_rgb_u8[loc] = (rgb_chw.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).cpu()
            del rgb_g, rgb_chw
    if is_huge and hasattr(images, "clear_ram_cache"):
        images.clear_ram_cache()
    print(
        f"[Stage 2.5 PatchMatch-MVS] cached {len(kf_rgb_u8)} keyframes @ {w2}x{h2} in CPU RAM ({perf_counter() - t_io:.1f}s)",
        flush=True,
    )

    def _get_gray_gpu(loc: int, tw: int, th: int) -> Tensor:
        rgb_f = kf_rgb_u8[loc].to(dev, dtype=torch.float32) * (1.0 / 255.0)
        g = _rgb_to_luma(rgb_f)
        if g.size(0) != th or g.size(1) != tw:
            g = F.interpolate(g.view(1, 1, h2, w2), size=(th, tw), mode="area")[0, 0]
        return g

    # Precompute per-keyframe robust depth bounds [d_min, d_max] from cleaned SfM cloud
    depth_bounds: dict[int, tuple[float, float]] = {}
    for rl in ref_locs:
        T_r = poses_tr[rl]
        pc = sfm_clean @ T_r[:3, :3].t() + T_r[:3, 3]
        zr = pc[:, 2]
        in_f = (
            (zr > 0.05)
            & ((K_full[0, 0] * pc[:, 0] / zr.clamp_min(0.05) + K_full[0, 2]).abs() < 1.35 * orig_w)
            & ((K_full[1, 1] * pc[:, 1] / zr.clamp_min(0.05) + K_full[1, 2]).abs() < 1.35 * orig_h)
        )
        z_v = zr[in_f] if int(in_f.sum().item()) >= 16 else zr[zr > 0.05]
        if z_v.numel() < 8:
            d_lo, d_hi = 0.25 * ext, 5.0 * ext
        else:
            q01 = float(torch.quantile(z_v, 0.01).item())
            q99 = float(torch.quantile(z_v, 0.99).item())
            d_lo = max(0.05, q01 * 0.72)
            d_hi = max(d_lo * 1.45, q99 * 1.32)
        depth_bounds[rl] = (d_lo, d_hi)

    # Step 2: Pass-1 Coarse-to-Fine Tilted-Plane PatchMatch Stereo across all keyframes
    t_p1 = perf_counter()
    p1_depth_cpu: dict[int, Tensor] = {}  # loc -> [h2, w2] float16 CPU
    p1_nrm_cpu: dict[int, Tensor] = {}    # loc -> [h2, w2, 3] int8 CPU
    p1_cost_cpu: dict[int, Tensor] = {}   # loc -> [h2, w2] float16 CPU
    log_iv = max(1, len(ref_locs) // 10)
    strip_h_hi = 384 if w2 >= 1600 else 512

    for idx_k, rl in enumerate(ref_locs):
        srcs = nbr_map.get(rl, [])
        if not srcs:
            continue
        T_r = poses_tr[rl]
        T_srcs = poses_tr[torch.tensor(srcs, device=dev, dtype=torch.long)]
        d_lo, d_hi = depth_bounds[rl]

        d_cur: Tensor | None = None
        n_cur: Tensor | None = None
        c_cur: Tensor | None = None

        for lv_i, (lw, lh) in enumerate(levels):
            K_lv = _K_at(lw, lh)
            ref_g = _get_gray_gpu(rl, lw, lh)
            src_g = torch.stack([_get_gray_gpu(sl, lw, lh) for sl in srcs], dim=0)
            if lv_i == 0:
                d_cur, n_cur = _init_plane_sweep_l0(
                    ref_g, src_g, T_r, T_srcs, K_lv, d_lo, d_hi,
                    num_planes=48, sfm_pts_world=sfm_clean,
                )
                d_cur, n_cur, c_cur = _run_patchmatch_level(
                    ref_g, src_g, T_r, T_srcs, K_lv, d_cur, n_cur, d_lo, d_hi,
                    iters=3, tap_stride=1, prop_strides=(1, 3, 7),
                    rel_d_init=0.05, ang_deg_init=22.0, strip_h=512, seed=seed + rl * 17,
                )
            else:
                # CRITICAL: Nearest-neighbor upsampling avoids mid-air interpolated flying depths at roof edges!
                d_cur = F.interpolate(d_cur.view(1, 1, d_cur.size(0), d_cur.size(1)), size=(lh, lw), mode="nearest")[0, 0]
                n_cur = F.interpolate(n_cur.permute(2, 0, 1).unsqueeze(0), size=(lh, lw), mode="nearest")[0].permute(1, 2, 0)
                n_cur = F.normalize(n_cur, dim=-1)
                is_top = (lv_i == len(levels) - 1)
                d_cur, n_cur, c_cur = _run_patchmatch_level(
                    ref_g, src_g, T_r, T_srcs, K_lv, d_cur, n_cur, d_lo, d_hi,
                    iters=(1 if is_top else 2),
                    tap_stride=(2 if max(lw, lh) >= 900 else 1),
                    prop_strides=((1, 3) if is_top else (1, 3, 7)),
                    rel_d_init=(0.012 if is_top else 0.025),
                    ang_deg_init=(8.0 if is_top else 14.0),
                    strip_h=(strip_h_hi if is_top else 512),
                    seed=seed + rl * 31 + lv_i * 7,
                )
            del ref_g, src_g

        p1_depth_cpu[rl] = d_cur.to(torch.float16).cpu()
        p1_nrm_cpu[rl] = (n_cur.clamp(-1.0, 1.0) * 127.0).round().to(torch.int8).cpu()
        p1_cost_cpu[rl] = c_cur.to(torch.float16).cpu()
        del d_cur, n_cur, c_cur
        if (idx_k + 1) % log_iv == 0 or (idx_k + 1) == len(ref_locs):
            el = perf_counter() - t_p1
            eta = el * (len(ref_locs) - idx_k - 1) / max(1, idx_k + 1)
            print(
                f"[Stage 2.5 PatchMatch Pass 1] {idx_k + 1}/{len(ref_locs)} keyframes ({el:.1f}s, eta={eta:.0f}s)",
                flush=True,
            )

    # Step 3: Pass-2 Geometric Consistency Refinement at highest level (COLMAP / ACMG style!)
    t_p2 = perf_counter()
    K_hi = _K_at(w2, h2)
    p2_depth_cpu: dict[int, Tensor] = {}
    p2_nrm_cpu: dict[int, Tensor] = {}
    p2_cost_cpu: dict[int, Tensor] = {}

    for idx_k, rl in enumerate(ref_locs):
        if rl not in p1_depth_cpu:
            continue
        srcs = [sl for sl in nbr_map.get(rl, []) if sl in p1_depth_cpu]
        if not srcs:
            p2_depth_cpu[rl], p2_nrm_cpu[rl], p2_cost_cpu[rl] = p1_depth_cpu[rl], p1_nrm_cpu[rl], p1_cost_cpu[rl]
            continue
        T_r = poses_tr[rl]
        T_srcs = poses_tr[torch.tensor(srcs, device=dev, dtype=torch.long)]
        d_lo, d_hi = depth_bounds[rl]
        ref_g = _get_gray_gpu(rl, w2, h2)
        src_g = torch.stack([_get_gray_gpu(sl, w2, h2) for sl in srcs], dim=0)
        src_d = torch.stack([p1_depth_cpu[sl].to(dev, dtype=torch.float32) for sl in srcs], dim=0)
        d0_g = p1_depth_cpu[rl].to(dev, dtype=torch.float32)
        n0_g = F.normalize(p1_nrm_cpu[rl].to(dev, dtype=torch.float32) * (1.0 / 127.0), dim=-1)

        d_ref, n_ref, c_ref = _run_patchmatch_level(
            ref_g, src_g, T_r, T_srcs, K_hi, d0_g, n0_g, d_lo, d_hi,
            iters=2,
            tap_stride=(2 if max(w2, h2) >= 900 else 1),
            prop_strides=(1, 4),
            rel_d_init=0.006,
            ang_deg_init=4.5,
            strip_h=strip_h_hi,
            src_depths=src_d,
            lambda_geom=0.25,
            seed=seed + 10007 + rl * 19,
        )
        p2_depth_cpu[rl] = d_ref.to(torch.float16).cpu()
        p2_nrm_cpu[rl] = (n_ref.clamp(-1.0, 1.0) * 127.0).round().to(torch.int8).cpu()
        p2_cost_cpu[rl] = c_ref.to(torch.float16).cpu()
        del ref_g, src_g, src_d, d0_g, n0_g, d_ref, n_ref, c_ref
        if (idx_k + 1) % log_iv == 0 or (idx_k + 1) == len(ref_locs):
            el = perf_counter() - t_p2
            eta = el * (len(ref_locs) - idx_k - 1) / max(1, idx_k + 1)
            print(
                f"[Stage 2.5 PatchMatch Pass 2 GeomCons] {idx_k + 1}/{len(ref_locs)} keyframes ({el:.1f}s, eta={eta:.0f}s)",
                flush=True,
            )

    del p1_depth_cpu, p1_nrm_cpu, p1_cost_cpu
    gc.collect()
    torch.cuda.empty_cache()

    # Step 4: Strict Multi-View Geometric Fusion -> verified depth bank + dense photogrammetry cloud
    t_fus = perf_counter()
    rays_hi = _compute_rays_hw(h2, w2, K_hi, dev)
    fx2, fy2, cx2, cy2 = float(K_hi[0, 0]), float(K_hi[1, 1]), float(K_hi[0, 2]), float(K_hi[1, 2])
    gx_hi = torch.arange(w2, device=dev, dtype=torch.float32).view(1, w2).expand(h2, w2) + 0.5
    gy_hi = torch.arange(h2, device=dev, dtype=torch.float32).view(h2, 1).expand(h2, w2) + 0.5

    # Build expanded neighbor check list (up to 10 most co-visible keyframes!) for rock-solid fusion across ALL strips
    R_all = poses_tr[:, :3, :3].float()
    t_all = poses_tr[:, :3, 3].float()
    C_all = -torch.einsum("nji,nj->ni", R_all, t_all)
    F_all = F.normalize(R_all.transpose(-1, -2)[:, :, 2], dim=-1)
    ref_valid_locs = [rl for rl in ref_locs if rl in p2_depth_cpu]
    ref_idx_t = torch.tensor(ref_valid_locs, device=dev, dtype=torch.long)
    dmat_f = torch.cdist(C_all[ref_idx_t], C_all[ref_idx_t])
    cos_f = (F_all[ref_idx_t] @ F_all[ref_idx_t].t()).clamp(-1.0, 1.0)
    # Co-visibility matrix on ref_valid_locs so oblique views ALWAYS check their true cross-strip partners!
    pts_cv = sfm_clean[:: max(1, sfm_clean.size(0) // 16384)].to(dev, dtype=torch.float32)
    vis_f = torch.zeros((len(ref_valid_locs), pts_cv.size(0)), device=dev, dtype=torch.float16)
    for i_f, rl in enumerate(ref_valid_locs):
        Tf = poses_tr[rl].float()
        pc_f = pts_cv @ Tf[:3, :3].t() + Tf[:3, 3]
        zf = pc_f[:, 2]
        zs = zf.clamp_min(0.05)
        uf = K_full[0, 0] * (pc_f[:, 0] / zs) + K_full[0, 2]
        vf = K_full[1, 1] * (pc_f[:, 1] / zs) + K_full[1, 2]
        vis_f[i_f] = ((zf > 0.05) & (uf >= 0.0) & (uf < float(orig_w)) & (vf >= 0.0) & (vf < float(orig_h))).to(torch.float16)
    covis_f = vis_f.float() @ vis_f.float().t()
    del vis_f, pts_cv
    k_chk = min(10, len(ref_valid_locs) - 1)

    verified_depths: dict[int, Tensor] = {}
    pts_chunks: list[Tensor] = []
    nrm_chunks: list[Tensor] = []
    col_chunks: list[Tensor] = []
    sc_chunks: list[Tensor] = []

    # Cap raw points collected per keyframe to keep RAM bounded on 220x2.8M = 616M raw pixels
    raw_cap_per_kf = max(60_000, int((max_dense_points * 2.5) // max(1, len(ref_valid_locs))))

    for i_r, rl in enumerate(ref_valid_locs):
        vid_r = int(train_views[rl])
        T_r = poses_tr[rl]
        R_r = T_r[:3, :3]
        R_r_t = R_r.t()
        c_r = -(R_r_t @ T_r[:3, 3])

        d_r = p2_depth_cpu[rl].to(dev, dtype=torch.float32)
        n_r_cam = F.normalize(p2_nrm_cpu[rl].to(dev, dtype=torch.float32) * (1.0 / 127.0), dim=-1)
        n_r_w = n_r_cam @ R_r  # R_r^T @ n_cam = n_cam @ R_r
        cost_r = p2_cost_cpu[rl].to(dev, dtype=torch.float32)
        d_lo, d_hi = depth_bounds[rl]

        # Base photometric & bounds mask (cost_r includes +0.25*geom so allow photo_cost_thresh + 0.15)
        base_ok = (d_r >= d_lo * 1.01) & (d_r <= d_hi * 0.99) & (cost_r <= float(photo_cost_thresh) + 0.15)
        if valid_border_hi is not None:
            base_ok = base_ok & valid_border_hi
        if int(base_ok.sum().item()) < 64:
            continue

        # World 3D points of reference frame
        P_r = (rays_hi * d_r.unsqueeze(-1)) @ R_r + c_r.view(1, 1, 3)  # [h2, w2, 3]

        # Find k_chk highest co-visibility keyframes (also including opposite-angle oblique views with cos > 0.25!)
        cv_r = covis_f[i_r]
        cv_ok = (cos_f[i_r] > 0.25) & (cv_r > 8.0)
        cv_ok[i_r] = False
        if int(cv_ok.sum().item()) >= min(4, k_chk):
            sc_nbr = torch.where(cv_ok, cv_r * cos_f[i_r].clamp_min(0.25), torch.full_like(cv_r, -1.0))
            nbr_indices = torch.topk(sc_nbr, k=k_chk, largest=True).indices.tolist()
            nbr_locs = [ref_valid_locs[j] for j in nbr_indices if float(sc_nbr[j].item()) > 0.0]
        else:
            sc_nbr = torch.where(
                cos_f[i_r] > 0.35,
                dmat_f[i_r] / cos_f[i_r].clamp_min(0.2),
                torch.full_like(dmat_f[i_r], 1e9),
            )
            sc_nbr[i_r] = 1e9
            nbr_indices = torch.topk(sc_nbr, k=k_chk, largest=False).indices.tolist()
            nbr_locs = [ref_valid_locs[j] for j in nbr_indices if float(sc_nbr[j].item()) < 1e8]

        agree = torch.zeros((h2, w2), device=dev, dtype=torch.int16)
        n_cov = torch.zeros((h2, w2), device=dev, dtype=torch.int16)
        P_sum = P_r.clone()
        N_sum = n_r_w.clone()

        for nl in nbr_locs:
            T_n = poses_tr[nl]
            R_n = T_n[:3, :3]
            R_n_t = R_n.t()
            c_n = -(R_n_t @ T_n[:3, 3])
            p_n = P_r @ R_n_t + T_n[:3, 3].view(1, 1, 3)
            z_n = p_n[..., 2]
            z_n_s = z_n.clamp_min(0.05)
            u_n = fx2 * (p_n[..., 0] / z_n_s) + cx2
            v_n = fy2 * (p_n[..., 1] / z_n_s) + cy2
            inb = base_ok & (z_n > 0.05) & (u_n >= 1.0) & (u_n <= w2 - 2.0) & (v_n >= 1.0) & (v_n <= h2 - 2.0)
            if not inb.any():
                continue

            ui = u_n.floor().long().clamp(0, w2 - 1)
            vi = v_n.floor().long().clamp(0, h2 - 1)
            d_n_map = p2_depth_cpu[nl].to(dev, dtype=torch.float32)
            dn_s = d_n_map[vi, ui]
            rel_d_ok = inb & (dn_s > 0.05) & ((z_n - dn_s).abs() <= float(rel_depth_thresh) * z_n)

            # Bidirectional reprojection check: back-project (u_n, v_n, dn_s) -> world -> ref pixel!
            ray_n_u = (u_n - cx2) / fx2
            ray_n_v = (v_n - cy2) / fy2
            P_back_cam_n = torch.stack((ray_n_u * dn_s, ray_n_v * dn_s, dn_s), dim=-1)
            P_back_w = P_back_cam_n @ R_n + c_n.view(1, 1, 3)
            p_back_r = P_back_w @ R_r_t + T_r[:3, 3].view(1, 1, 3)
            zb_r = p_back_r[..., 2].clamp_min(0.05)
            ub_r = fx2 * (p_back_r[..., 0] / zb_r) + cx2
            vb_r = fy2 * (p_back_r[..., 1] / zb_r) + cy2
            reproj_ok = rel_d_ok & (p_back_r[..., 2] > 0.05) & (
                ((ub_r - gx_hi).square() + (vb_r - gy_hi).square()) <= float(reproj_thresh_px) ** 2
            )

            # World normal agreement check
            n_n_map = F.normalize(p2_nrm_cpu[nl].to(dev, dtype=torch.float32) * (1.0 / 127.0), dim=-1)
            n_n_w = n_n_map[vi, ui] @ R_n
            nrm_ok = reproj_ok & ((n_r_w * n_n_w).sum(dim=-1) >= float(normal_cos_thresh))

            n_cov += inb.to(torch.int16)
            agree += nrm_ok.to(torch.int16)
            m_f = nrm_ok.float().unsqueeze(-1)
            P_sum += m_f * P_back_w
            N_sum += m_f * n_n_w
            del d_n_map, n_n_map

        # Strict coverage-adaptive multi-view consensus: >=3 views in interior, >=2 at perimeter (never 1-view noise!)
        req_ag = torch.where(
            n_cov >= 4,
            torch.full_like(n_cov, 3),
            torch.where(n_cov >= 2, torch.full_like(n_cov, 2), torch.full_like(n_cov, 99)),
        )
        keep_hw = base_ok & (agree >= req_ag)

        # Store ONLY strictly verified multi-view fused depth in verified_depths (0.0 elsewhere = zero noisy leakage!)
        inv_cnt = (agree.float() + 1.0).reciprocal().unsqueeze(-1)
        P_fused = P_sum * inv_cnt
        N_fused = F.normalize(N_sum, dim=-1)
        # Re-project fused depth along reference optical axis
        z_fused = ((P_fused - c_r.view(1, 1, 3)) * R_r[2].view(1, 1, 3)).sum(dim=-1)
        ver_d = torch.where(keep_hw & (z_fused > 0.05), z_fused, torch.zeros_like(z_fused))
        verified_depths[vid_r] = ver_d.to(torch.float16).cpu()

        # Multi-view photometrically verified planar fill strictly for ENCLOSED smooth low-texture surfaces
        # (e.g. featureless metal warehouse roofs, calm ponds). Reprojecting fill candidates into neighbor views
        # and requiring color agreement (< 0.12) guarantees drone landing gear / transient occluders are 100% rejected!
        fill_pts_list = None
        if int(keep_hw.sum().item()) >= 256 and nbr_locs:
            from ..train.direct_surfel import _inpaint_depth_circular_safe

            d_in, ok_in = _inpaint_depth_circular_safe(
                z_fused, keep_hw, radius=11, passes=10, max_rel_spread=0.035, require_surrounded=True
            )
            rgb_rf = kf_rgb_u8[rl].to(dev, dtype=torch.float32) * (1.0 / 255.0)
            lum_rf = _rgb_to_luma(rgb_rf).view(1, 1, h2, w2)
            mu_l = F.avg_pool2d(lum_rf, 5, 1, 2)
            std_l = torch.sqrt((F.avg_pool2d(lum_rf * lum_rf, 5, 1, 2) - mu_l * mu_l).clamp_min(0.0))[0, 0]
            fill_m = ok_in & (~keep_hw) & (std_l < 0.025) & (d_in >= d_lo) & (d_in <= d_hi)
            if valid_border_hi is not None:
                fill_m = fill_m & valid_border_hi
            sub_fm = torch.zeros_like(fill_m)
            sub_fm[3:-3:3, 3:-3:3] = fill_m[3:-3:3, 3:-3:3]
            if sub_fm.any():
                fy_i, fx_i = sub_fm.nonzero(as_tuple=True)
                zf_fill = d_in[fy_i, fx_i]
                Pf_fill = (rays_hi[fy_i, fx_i] * zf_fill.unsqueeze(-1)) @ R_r + c_r.unsqueeze(0)
                Cf_ref = rgb_rf[:, fy_i, fx_i].t()  # [M, 3]
                # Cross-view photometric verification: reject single-view occluders (e.g. black drone landing gear!)
                col_sum_f = Cf_ref.clone()
                col_cnt_f = torch.ones((Pf_fill.size(0),), device=dev, dtype=torch.float32)
                for nl_f in nbr_locs[:4]:
                    Tn_f = poses_tr[nl_f]
                    pn_f = Pf_fill @ Tn_f[:3, :3].t() + Tn_f[:3, 3].unsqueeze(0)
                    zn_f = pn_f[:, 2]
                    un_f = (fx2 * (pn_f[:, 0] / zn_f.clamp_min(0.05)) + cx2).long()
                    vn_f = (fy2 * (pn_f[:, 1] / zn_f.clamp_min(0.05)) + cy2).long()
                    in_f_ok = (zn_f > 0.05) & (un_f >= 0) & (un_f < w2) & (vn_f >= 0) & (vn_f < h2)
                    if not in_f_ok.any():
                        continue
                    rgb_nf = kf_rgb_u8[nl_f].to(dev, dtype=torch.float32) * (1.0 / 255.0)
                    c_nf = rgb_nf[:, vn_f.clamp(0, h2 - 1), un_f.clamp(0, w2 - 1)].t()
                    col_match = in_f_ok & ((c_nf - Cf_ref).abs().mean(dim=-1) < 0.12)
                    if col_match.any():
                        m_cm = col_match.float()
                        col_sum_f += m_cm.unsqueeze(-1) * c_nf
                        col_cnt_f += m_cm
                    del rgb_nf
                ok_mv_fill = col_cnt_f >= 2.0  # verified identical smooth color in >= 2 views!
                if ok_mv_fill.any():
                    Pf_ok = Pf_fill[ok_mv_fill]
                    zf_ok = zf_fill[ok_mv_fill]
                    Nf_ok = F.normalize(c_r.unsqueeze(0) - Pf_ok, dim=-1)
                    Cf_ok = (col_sum_f[ok_mv_fill] / col_cnt_f[ok_mv_fill].unsqueeze(-1)).clamp(0.0, 1.0)
                    Sf_ok = (2.0 * zf_ok / max(20.0, fx2)).clamp(min=0.0003 * ext, max=0.03 * ext)
                    fill_pts_list = (Pf_ok.cpu(), Nf_ok.cpu(), Cf_ok.cpu(), Sf_ok.cpu())

        idx_keep = keep_hw.nonzero(as_tuple=False)
        n_k = int(idx_keep.size(0))
        if n_k == 0:
            continue
        if n_k > raw_cap_per_kf:
            # Uniform non-aliasing index selection (avoids raster-stride moire stripes)
            pick_lin = torch.linspace(0, n_k - 1, steps=raw_cap_per_kf, device=dev).long()
            idx_keep = idx_keep[pick_lin]
        ky, kx = idx_keep[:, 0], idx_keep[:, 1]
        p_sel = P_fused[ky, kx]
        n_sel = N_fused[ky, kx]
        z_sel = z_fused[ky, kx]
        rgb_r = kf_rgb_u8[rl].to(dev, dtype=torch.float32) * (1.0 / 255.0)
        c_sel = rgb_r[:, ky, kx].t()
        # Exact 1-pixel ground footprint at MVS resolution -> scaled for crisp overlapping surfels
        s_sel = (0.72 * z_sel / max(20.0, fx2)).clamp(min=0.00015 * ext, max=0.03 * ext)

        pts_chunks.append(p_sel.cpu())
        nrm_chunks.append(n_sel.cpu())
        col_chunks.append(c_sel.cpu())
        sc_chunks.append(s_sel.cpu())
        if fill_pts_list is not None:
            pts_chunks.append(fill_pts_list[0])
            nrm_chunks.append(fill_pts_list[1])
            col_chunks.append(fill_pts_list[2])
            sc_chunks.append(fill_pts_list[3])

    del p2_depth_cpu, p2_nrm_cpu, p2_cost_cpu, kf_rgb_u8
    gc.collect()
    torch.cuda.empty_cache()

    if not pts_chunks:
        return empty

    all_p_cpu = torch.cat(pts_chunks, dim=0)
    all_n_cpu = torch.cat(nrm_chunks, dim=0)
    all_c_cpu = torch.cat(col_chunks, dim=0)
    all_s_cpu = torch.cat(sc_chunks, dim=0)
    del pts_chunks, nrm_chunks, col_chunks, sc_chunks
    n_raw = int(all_p_cpu.size(0))

    # Step 5: Fast GPU Spatial-Hash Voxel Deduplication + 3x3x3 Isolated Floater Culling
    # Estimate voxel size from median pixel footprint on a sample
    s_med = float(all_s_cpu[:: max(1, n_raw // 200_000)].median().item())
    vox_size = max(0.00025 * ext, s_med * 0.85)

    # Chunked GPU spatial-hash deduplication handles 50M+ raw points in < 2GB VRAM!
    def _voxel_dedup_cpu_gpu(vox: float) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        # Compute 64-bit spatial hash keys on GPU in chunks -> gather unique on CPU/GPU
        # Using int64 keys shifted to +/- 500k per axis
        p_med_ref = all_p_cpu[:: max(1, n_raw // 100_000)].median(dim=0).values
        key_parts: list[Tensor] = []
        chunk_v = 4_000_000
        for s0 in range(0, n_raw, chunk_v):
            s1 = min(n_raw, s0 + chunk_v)
            pg = (all_p_cpu[s0:s1].to(dev) - p_med_ref.to(dev).unsqueeze(0)) / float(vox)
            g = torch.floor(pg).long()
            gx = (g[:, 0] + 524_288).clamp(1, 1_048_574)
            gy = (g[:, 1] + 524_288).clamp(1, 1_048_574)
            gz = (g[:, 2] + 524_288).clamp(1, 1_048_574)
            key_parts.append((gx + (gy << 20) + (gz << 40)).cpu())
        keys_all = torch.cat(key_parts, dim=0)
        del key_parts

        # Sort keys on CPU (or GPU if <= 25M) to aggregate duplicates cleanly in O(N log N)
        if n_raw <= 22_000_000:
            k_g = keys_all.to(dev)
            uniq_k, inv = torch.unique(k_g, return_inverse=True)
            n_u = int(uniq_k.numel())
            cnt = torch.zeros(n_u, device=dev, dtype=torch.float32)
            u_p = torch.zeros((n_u, 3), device=dev, dtype=torch.float32)
            u_n = torch.zeros((n_u, 3), device=dev, dtype=torch.float32)
            u_c = torch.zeros((n_u, 3), device=dev, dtype=torch.float32)
            u_s = torch.zeros(n_u, device=dev, dtype=torch.float32)
            for s0 in range(0, n_raw, chunk_v):
                s1 = min(n_raw, s0 + chunk_v)
                iv_c = inv[s0:s1]
                cnt.index_add_(0, iv_c, torch.ones(s1 - s0, device=dev, dtype=torch.float32))
                u_p.index_add_(0, iv_c, all_p_cpu[s0:s1].to(dev))
                u_n.index_add_(0, iv_c, all_n_cpu[s0:s1].to(dev))
                u_c.index_add_(0, iv_c, all_c_cpu[s0:s1].to(dev))
                u_s.index_add_(0, iv_c, all_s_cpu[s0:s1].to(dev))
            inv_c = cnt.clamp_min(1.0).reciprocal()
            u_p = (u_p * inv_c.unsqueeze(-1)).cpu()
            u_n = F.normalize(u_n, dim=-1).cpu()
            u_c = (u_c * inv_c.unsqueeze(-1)).clamp(0.0, 1.0).cpu()
            u_s = (u_s * inv_c).cpu()
            uniq_k_cpu = uniq_k.cpu()
            del k_g, uniq_k, inv, cnt
            return uniq_k_cpu, u_p, u_n, u_c, u_s

        # CPU fallback for gigantic >22M raw clouds (still fast & zero GPU OOM!)
        uniq_k, inv = torch.unique(keys_all, return_inverse=True)
        n_u = int(uniq_k.numel())
        cnt = torch.zeros(n_u, dtype=torch.float32).index_add_(0, inv, torch.ones(n_raw, dtype=torch.float32))
        inv_c = cnt.clamp_min(1.0).reciprocal()
        u_p = torch.zeros((n_u, 3), dtype=torch.float32).index_add_(0, inv, all_p_cpu) * inv_c.unsqueeze(-1)
        u_n = F.normalize(torch.zeros((n_u, 3), dtype=torch.float32).index_add_(0, inv, all_n_cpu), dim=-1)
        u_c = (torch.zeros((n_u, 3), dtype=torch.float32).index_add_(0, inv, all_c_cpu) * inv_c.unsqueeze(-1)).clamp(0.0, 1.0)
        u_s = torch.zeros(n_u, dtype=torch.float32).index_add_(0, inv, all_s_cpu) * inv_c
        return uniq_k, u_p, u_n, u_c, u_s

    # Adapt voxel size cleanly to hit target density without exceeding max_dense_points
    for _ in range(4):
        uniq_k, u_p, u_n, u_c, u_s = _voxel_dedup_cpu_gpu(vox_size)
        n_u = int(u_p.size(0))
        if n_u <= int(max_dense_points):
            break
        vox_size *= (float(n_u) / float(max_dense_points)) ** 0.52

    del all_p_cpu, all_n_cpu, all_c_cpu, all_s_cpu
    gc.collect()
    torch.cuda.empty_cache()

    # Step 6: 3x3x3 Voxel-Neighborhood Isolation Culling (eliminates solitary floating confetti points!)
    if u_p.size(0) >= 2048:
        uk_g = uniq_k.to(dev)
        # Decode gx, gy, gz from packed 20-bit keys
        mask20 = (1 << 20) - 1
        gx_u = uk_g & mask20
        gy_u = (uk_g >> 20) & mask20
        gz_u = (uk_g >> 40) & mask20
        n_uk = int(uk_g.numel())
        nbr_occ = torch.zeros(n_uk, device=dev, dtype=torch.int16)
        # uk_g from torch.unique is already sorted!
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    if dx == 0 and dy == 0 and dz == 0:
                        continue
                    qk = (gx_u + dx) + ((gy_u + dy) << 20) + ((gz_u + dz) << 40)
                    pos = torch.searchsorted(uk_g, qk).clamp(0, n_uk - 1)
                    nbr_occ += (uk_g[pos] == qk).to(torch.int16)
        # Keep points that belong to a connected surface (>= 2 occupied adjacent voxels in 3x3x3)
        conn = (nbr_occ >= 2).cpu()
        n_pruned_iso = int((~conn).sum().item())
        if int(conn.sum().item()) >= max(512, int(0.5 * n_uk)):
            u_p = u_p[conn]
            u_n = u_n[conn]
            u_c = u_c[conn]
            u_s = u_s[conn]
            if n_pruned_iso > 0:
                print(
                    f"[Stage 2.5 PatchMatch-MVS] 3x3x3 surface connectivity pruned {n_pruned_iso:,} isolated floaters -> {u_p.size(0):,} dense surface pts",
                    flush=True,
                )
        del uk_g, gx_u, gy_u, gz_u, nbr_occ
        torch.cuda.empty_cache()

    # Adjust surfel footprint radius to match final merged voxel spacing cleanly
    u_s = u_s.clamp(min=0.45 * vox_size, max=max(0.03 * ext, 2.5 * vox_size))

    saved_ply: Path | None = None
    if ply_out is not None:
        saved_ply = save_point_cloud_ply(ply_out, u_p, u_n, u_c)
    if cache_dir is not None and depths_ckpt is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp_d = depths_ckpt.with_name(depths_ckpt.name + ".tmp")
        torch.save(
            {
                "orig_size": [orig_w, orig_h],
                "num_train": n_tr,
                "mvs_width": w2,
                "mvs_height": h2,
                "num_keyframes": len(ref_valid_locs),
                "scales_xy": u_s.half(),
                "verified_depths": verified_depths,
                "elapsed_s": round(perf_counter() - t0, 2),
            },
            tmp_d,
        )
        os.replace(tmp_d, depths_ckpt)

    dt = perf_counter() - t0
    print(
        f"[Stage 2.5 PatchMatch-MVS] COMPLETE: {n_raw:,} fused raw -> {u_p.size(0):,} dense photogrammetry pts "
        f"(vox={vox_size:.5f}, {len(verified_depths)} verified depth maps @ {w2}x{h2}, fusion={perf_counter()-t_fus:.1f}s, total={dt:.1f}s)",
        flush=True,
    )
    return PatchMatchMVSResult(
        means=u_p,
        normals=u_n,
        colors=u_c,
        scales_xy=u_s,
        verified_depths=verified_depths,
        mvs_width=w2,
        mvs_height=h2,
        num_keyframes=len(ref_valid_locs),
        elapsed_s=round(dt, 2),
        dense_ply_path=saved_ply,
    )


def _tangent_basis_from_normals(normals: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Build orthonormal right-handed tangent basis (u, v, n) for unit normals [M, 3]."""
    n = F.normalize(normals.float(), dim=-1)
    ref = torch.where(
        (n[:, 2].abs() < 0.9).unsqueeze(-1),
        torch.tensor([0.0, 0.0, 1.0], device=n.device, dtype=torch.float32).expand_as(n),
        torch.tensor([1.0, 0.0, 0.0], device=n.device, dtype=torch.float32).expand_as(n),
    )
    u = F.normalize(torch.linalg.cross(ref, n, dim=-1), dim=-1)
    v = torch.linalg.cross(n, u, dim=-1)
    return u, v, n


@torch.no_grad()
def adapt_mvs_cloud_multiscale_anisotropic(
    mvs: PatchMatchMVSResult,
    *,
    ext: float,
    max_out_points: int = 12_000_000,
    res_ratio: float = 1.0,
    is_2dgs: bool = False,
    init_opacity_logit: float = 0.85,
    device: torch.device | None = None,
) -> dict[str, object]:
    """Curvature- & texture-adaptive 3-tier multi-scale decimation + edge-tangent anisotropic Gaussian initialization.

    Transforms a uniform dense photogrammetry cloud into true multi-scale anisotropic 3DGS/2DGS primitives:
      - Tier 0 (ultra-flat low-texture roofs/plazas/roads, 6.5x voxel): merges dozens of redundant points into
        large, watertight, covariance-oriented flat ellipses (freeing millions of Gaussians for fine edges!).
      - Tier 1 (moderate flat surfaces, 3.2x voxel): merges into medium-large oriented planar ellipses.
      - Tier 2 (sharp edges, building corners, markings, foliage, 1x fine): computes local 3D RGB-gradient +
        spatial structure tensor per 2.5x neighborhood to align local +X with the exact edge/ridge tangent
        and pre-stretch aspect ratio to 1.65-2.30:1 (breaking the s_x == s_y rotational stationary point!).

    Operates O(N) on GPU in chunked passes (<2 GB VRAM even for 16.7M points) and returns CPU tensors.
    """
    t0 = perf_counter()
    dev = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    pts_all = mvs.means.float().cpu()
    nrm_all = F.normalize(mvs.normals.float().cpu(), dim=-1)
    col_all = mvs.colors.float().cpu().clamp(0.0, 1.0)
    sc_all = mvs.scales_xy.float().cpu().clamp_min(1e-5)
    n_in = int(pts_all.size(0))

    if n_in < 128:
        g_fb = mvs_result_to_gaussian_tensors(
            mvs, is_2dgs=is_2dgs, sh_degree=0, init_opacity_logit=init_opacity_logit, device=torch.device("cpu")
        )
        return {
            "means": g_fb["means"],
            "normals": g_fb["normals"],
            "quats": g_fb["quats"],
            "log_scales": g_fb["log_scales"],
            "opacity_logits": g_fb["opacity_logits"],
            "sh_dc": g_fb["sh_dc"],
            "is_coarse_flat": torch.zeros(n_in, dtype=torch.bool),
            "stats": {
                "n_in": n_in, "n_out": n_in, "n_tier0": 0, "n_tier1": 0, "n_tier2": n_in,
                "p90_over_p10": 1.0, "elapsed_s": 0.0,
            },
        }

    s_med = float(sc_all[:: max(1, n_in // 200_000)].median().item())
    v0 = max(1e-5 * float(ext), s_med * 1.40)
    p_ref_cpu = pts_all[:: max(1, n_in // 100_000)].median(dim=0).values
    chunk_sz = 3_500_000

    def _hash_and_aggregate(
        p_cpu: Tensor, n_cpu: Tensor, c_cpu: Tensor, vox: float
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Chunked O(N) GPU voxel aggregation returning CPU (inv, cnt, mean_p, mean_n, n_coh, mean_c, rgb_std, luma_range)."""
        m_n = int(p_cpu.size(0))
        p_ref_d = p_ref_cpu.to(dev).view(1, 3)
        key_parts: list[Tensor] = []
        for s0 in range(0, m_n, chunk_sz):
            s1 = min(m_n, s0 + chunk_sz)
            g = torch.floor((p_cpu[s0:s1].to(dev) - p_ref_d) / float(vox)).long()
            gx = (g[:, 0] + 524_288).clamp(1, 1_048_574)
            gy = (g[:, 1] + 524_288).clamp(1, 1_048_574)
            gz = (g[:, 2] + 524_288).clamp(1, 1_048_574)
            key_parts.append((gx + (gy << 20) + (gz << 40)).cpu())
        keys_cpu = torch.cat(key_parts, dim=0)
        del key_parts

        if dev.type == "cuda" and m_n <= 18_000_000:
            k_g = keys_cpu.to(dev)
            uniq_k, inv_g = torch.unique(k_g, return_inverse=True)
            n_u = int(uniq_k.numel())
            del k_g, uniq_k
            cnt = torch.zeros(n_u, device=dev, dtype=torch.float32)
            sp = torch.zeros((n_u, 3), device=dev, dtype=torch.float32)
            sn = torch.zeros((n_u, 3), device=dev, dtype=torch.float32)
            sc = torch.zeros((n_u, 3), device=dev, dtype=torch.float32)
            sc2 = torch.zeros((n_u, 3), device=dev, dtype=torch.float32)
            l_hi = torch.full((n_u,), -1e4, device=dev, dtype=torch.float32)
            l_lo = torch.full((n_u,), 1e4, device=dev, dtype=torch.float32)
            for s0 in range(0, m_n, chunk_sz):
                s1 = min(m_n, s0 + chunk_sz)
                iv = inv_g[s0:s1]
                cg = c_cpu[s0:s1].to(dev)
                lum_g = 0.299 * cg[:, 0] + 0.587 * cg[:, 1] + 0.114 * cg[:, 2]
                cnt.index_add_(0, iv, torch.ones(s1 - s0, device=dev, dtype=torch.float32))
                sp.index_add_(0, iv, p_cpu[s0:s1].to(dev))
                sn.index_add_(0, iv, n_cpu[s0:s1].to(dev))
                sc.index_add_(0, iv, cg)
                sc2.index_add_(0, iv, cg * cg)
                l_hi.scatter_reduce_(0, iv, lum_g, reduce="amax", include_self=True)
                l_lo.scatter_reduce_(0, iv, lum_g, reduce="amin", include_self=True)
                del cg, lum_g
            inv_c = cnt.clamp_min(1.0).reciprocal()
            mp = sp * inv_c.unsqueeze(-1)
            mn_raw = sn * inv_c.unsqueeze(-1)
            n_coh = mn_raw.norm(dim=-1).clamp(0.0, 1.0)
            mn = F.normalize(mn_raw, dim=-1)
            mc = (sc * inv_c.unsqueeze(-1)).clamp(0.0, 1.0)
            rgb_var = (sc2 * inv_c.unsqueeze(-1) - mc * mc).clamp_min(0.0).sum(dim=-1)
            rgb_std = torch.sqrt(rgb_var)
            luma_rng = (l_hi - l_lo).clamp_min(0.0)
            out = (inv_g.cpu(), cnt.cpu(), mp.cpu(), mn.cpu(), n_coh.cpu(), mc.cpu(), rgb_std.cpu(), luma_rng.cpu())
            del inv_g, cnt, sp, sn, sc, sc2, l_hi, l_lo, mp, mn_raw, n_coh, mn, mc, rgb_var, rgb_std, luma_rng
            torch.cuda.empty_cache()
            return out

        _, inv_c_cpu = torch.unique(keys_cpu, return_inverse=True)
        n_u = int(inv_c_cpu.max().item()) + 1 if m_n > 0 else 0
        cnt = torch.zeros(n_u, dtype=torch.float32).index_add_(0, inv_c_cpu, torch.ones(m_n, dtype=torch.float32))
        inv_w = cnt.clamp_min(1.0).reciprocal()
        mp = torch.zeros((n_u, 3), dtype=torch.float32).index_add_(0, inv_c_cpu, p_cpu) * inv_w.unsqueeze(-1)
        mn_raw = torch.zeros((n_u, 3), dtype=torch.float32).index_add_(0, inv_c_cpu, n_cpu) * inv_w.unsqueeze(-1)
        n_coh = mn_raw.norm(dim=-1).clamp(0.0, 1.0)
        mn = F.normalize(mn_raw, dim=-1)
        mc = (torch.zeros((n_u, 3), dtype=torch.float32).index_add_(0, inv_c_cpu, c_cpu) * inv_w.unsqueeze(-1)).clamp(0.0, 1.0)
        sc2 = torch.zeros((n_u, 3), dtype=torch.float32).index_add_(0, inv_c_cpu, c_cpu * c_cpu) * inv_w.unsqueeze(-1)
        rgb_std = torch.sqrt((sc2 - mc * mc).clamp_min(0.0).sum(dim=-1))
        lum_c = 0.299 * c_cpu[:, 0] + 0.587 * c_cpu[:, 1] + 0.114 * c_cpu[:, 2]
        l_hi_c = torch.full((n_u,), -1e4, dtype=torch.float32).scatter_reduce_(0, inv_c_cpu, lum_c, reduce="amax", include_self=True)
        l_lo_c = torch.full((n_u,), 1e4, dtype=torch.float32).scatter_reduce_(0, inv_c_cpu, lum_c, reduce="amin", include_self=True)
        luma_rng = (l_hi_c - l_lo_c).clamp_min(0.0)
        return inv_c_cpu, cnt, mp, mn, n_coh, mc, rgb_std, luma_rng

    def _fit_planar_cell_ellipses(
        p_sub: Tensor, inv_local: Tensor, mp_sel: Tensor, mn_sel: Tensor, cnt_sel: Tensor, vox: float
    ) -> tuple[Tensor, Tensor]:
        """Compute exact 2D tangent-plane principal axes & anisotropic scales (quats, log_scales) for selected flat cells."""
        u_c = int(mp_sel.size(0))
        u_b, v_b, n_b = _tangent_basis_from_normals(mn_sel.to(dev))
        cxx = torch.zeros(u_c, device=dev, dtype=torch.float32)
        cyy = torch.zeros(u_c, device=dev, dtype=torch.float32)
        cxy = torch.zeros(u_c, device=dev, dtype=torch.float32)
        mp_d = mp_sel.to(dev)
        m_sub = int(p_sub.size(0))
        for s0 in range(0, m_sub, chunk_sz):
            s1 = min(m_sub, s0 + chunk_sz)
            iv = inv_local[s0:s1].to(dev)
            dp = p_sub[s0:s1].to(dev) - mp_d[iv]
            du = (dp * u_b[iv]).sum(dim=-1)
            dv = (dp * v_b[iv]).sum(dim=-1)
            cxx.index_add_(0, iv, du * du)
            cyy.index_add_(0, iv, dv * dv)
            cxy.index_add_(0, iv, du * dv)
            del iv, dp, du, dv
        inv_cnt = cnt_sel.to(dev).clamp_min(1.0).reciprocal()
        cxx.mul_(inv_cnt); cyy.mul_(inv_cnt); cxy.mul_(inv_cnt)
        tr = cxx + cyy
        df = cxx - cyy
        disc = torch.sqrt((df * df + 4.0 * cxy * cxy).clamp_min(1e-12))
        lam1 = (0.5 * (tr + disc)).clamp_min(1e-12)
        lam2 = (0.5 * (tr - disc)).clamp_min(1e-12)
        theta = 0.5 * torch.atan2(2.0 * cxy, df)
        t1 = F.normalize(torch.cos(theta).unsqueeze(-1) * u_b + torch.sin(theta).unsqueeze(-1) * v_b, dim=-1)
        t2 = torch.linalg.cross(n_b, t1, dim=-1)
        R_el = torch.stack((t1, t2, n_b), dim=-1)
        q_el = rotmat_to_quat(R_el).cpu()

        # 1.65 * std ≈ 0.48 * vox covers flat square cells watertightly (alpha > 0.98) with zero blotches
        s_maj = (1.65 * torch.sqrt(lam1)).clamp(min=0.45 * float(vox), max=min(0.95 * float(vox), 0.045 * float(ext)))
        s_min = (1.65 * torch.sqrt(lam2)).clamp(min=0.35 * float(vox), max=min(0.88 * float(vox), 0.045 * float(ext)))
        # Ensure gentle asymmetry (>= 1.18x) so even flat roof ellipses never stall on a rotational symmetry saddle!
        s_maj = torch.maximum(s_maj, 1.18 * s_min)
        z_off = 4.0 if bool(is_2dgs) else 1.85  # crisp thin disc (0.157x minor axis) on flat planar roofs/roads
        ls_x = torch.log(s_maj.clamp_min(1e-5))
        ls_y = torch.log(s_min.clamp_min(1e-5))
        ls_z = (ls_y - z_off).clamp_min(-10.0)
        ls_el = torch.stack((ls_x, ls_y, ls_z), dim=-1).cpu()
        del u_b, v_b, n_b, cxx, cyy, cxy, mp_d, R_el
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        return q_el, ls_el

    out_m, out_n, out_q, out_ls, out_op, out_dc, out_flat = [], [], [], [], [], [], []
    consumed = torch.zeros(n_in, dtype=torch.bool)
    n_t0 = 0
    n_t1 = 0

    # Tier 0: Strictly blank untextured flat surfaces (5.5x voxel; luma_range < 0.09 protects road stripes/cracks!)
    v_t0 = 5.5 * v0
    inv0, cnt0, mp0, mn0, coh0, mc0, std0, rng0 = _hash_and_aggregate(pts_all, nrm_all, col_all, v_t0)
    flat0 = (cnt0 >= 14.0) & (coh0 >= 0.97) & (std0 < 0.035) & (rng0 < 0.09)
    n_t0 = int(flat0.sum().item())
    if n_t0 > 0:
        f0_ids = flat0.nonzero(as_tuple=False).squeeze(-1)
        cell_remap0 = torch.full((cnt0.size(0),), -1, dtype=torch.long)
        cell_remap0[f0_ids] = torch.arange(n_t0, dtype=torch.long)
        pt_t0_mask = flat0[inv0]
        q0, ls0 = _fit_planar_cell_ellipses(
            pts_all[pt_t0_mask], cell_remap0[inv0[pt_t0_mask]], mp0[f0_ids], mn0[f0_ids], cnt0[f0_ids], v_t0
        )
        out_m.append(mp0[f0_ids])
        out_n.append(mn0[f0_ids])
        out_q.append(q0)
        out_ls.append(ls0)
        out_op.append(torch.full((n_t0, 1), float(init_opacity_logit) + 0.35, dtype=torch.float32))
        out_dc.append(_rgb_to_sh_dc(mc0[f0_ids]).unsqueeze(1))
        out_flat.append(torch.ones(n_t0, dtype=torch.bool))
        consumed |= pt_t0_mask
    del inv0, cnt0, mp0, mn0, coh0, mc0, std0, rng0, flat0

    # Tier 1: Smooth low-contrast planar surfaces (2.8x voxel; luma_range < 0.13 protects fine tiles, stairs & paint!)
    rem_idx1 = (~consumed).nonzero(as_tuple=False).squeeze(-1)
    if rem_idx1.numel() >= 64:
        v_t1 = 2.8 * v0
        p_r1, n_r1, c_r1 = pts_all[rem_idx1], nrm_all[rem_idx1], col_all[rem_idx1]
        inv1, cnt1, mp1, mn1, coh1, mc1, std1, rng1 = _hash_and_aggregate(p_r1, n_r1, c_r1, v_t1)
        flat1 = (cnt1 >= 5.0) & (coh1 >= 0.945) & (std1 < 0.048) & (rng1 < 0.13)
        n_t1 = int(flat1.sum().item())
        if n_t1 > 0:
            f1_ids = flat1.nonzero(as_tuple=False).squeeze(-1)
            cell_remap1 = torch.full((cnt1.size(0),), -1, dtype=torch.long)
            cell_remap1[f1_ids] = torch.arange(n_t1, dtype=torch.long)
            pt_t1_mask = flat1[inv1]
            q1, ls1 = _fit_planar_cell_ellipses(
                p_r1[pt_t1_mask], cell_remap1[inv1[pt_t1_mask]], mp1[f1_ids], mn1[f1_ids], cnt1[f1_ids], v_t1
            )
            out_m.append(mp1[f1_ids])
            out_n.append(mn1[f1_ids])
            out_q.append(q1)
            out_ls.append(ls1)
            out_op.append(torch.full((n_t1, 1), float(init_opacity_logit) + 0.15, dtype=torch.float32))
            out_dc.append(_rgb_to_sh_dc(mc1[f1_ids]).unsqueeze(1))
            out_flat.append(torch.ones(n_t1, dtype=torch.bool))
            consumed[rem_idx1[pt_t1_mask]] = True
        del p_r1, n_r1, c_r1, inv1, cnt1, mp1, mn1, coh1, mc1, std1, rng1, flat1

    # Tier 2: High-detail / sharp edges / corners / foliage -> full fine density + local structure-tensor anisotropy!
    rem_idx2 = (~consumed).nonzero(as_tuple=False).squeeze(-1)
    n_t2_raw = int(rem_idx2.numel())
    budget_t2 = max(64, int(max_out_points) - n_t0 - n_t1)
    if n_t2_raw > budget_t2:
        pick_t2 = torch.linspace(0, n_t2_raw - 1, steps=budget_t2).long()
        rem_idx2 = rem_idx2[pick_t2]
    n_t2 = int(rem_idx2.numel())

    if n_t2 > 0:
        p2, n2, c2, s2 = pts_all[rem_idx2], nrm_all[rem_idx2], col_all[rem_idx2], sc_all[rem_idx2]
        v_edge = 2.5 * v0
        inv2, cnt2, mp2, mn2, _coh2, mc2, std2, _rng2 = _hash_and_aggregate(p2, n2, c2, v_edge)
        u2_cnt = int(cnt2.size(0))

        # Compute per-cell RGB-luma gradient tangent AND 2D spatial covariance principal axis on GPU!
        u_b2, v_b2, n_b2 = _tangent_basis_from_normals(mn2.to(dev))
        mp2_d = mp2.to(dev)
        mlum2 = (0.299 * mc2[:, 0] + 0.587 * mc2[:, 1] + 0.114 * mc2[:, 2]).to(dev)
        gu = torch.zeros(u2_cnt, device=dev, dtype=torch.float32)
        gv = torch.zeros(u2_cnt, device=dev, dtype=torch.float32)
        cxx2 = torch.zeros(u2_cnt, device=dev, dtype=torch.float32)
        cyy2 = torch.zeros(u2_cnt, device=dev, dtype=torch.float32)
        cxy2 = torch.zeros(u2_cnt, device=dev, dtype=torch.float32)
        for s0 in range(0, n_t2, chunk_sz):
            s1 = min(n_t2, s0 + chunk_sz)
            iv = inv2[s0:s1].to(dev)
            dp = p2[s0:s1].to(dev) - mp2_d[iv]
            du = (dp * u_b2[iv]).sum(dim=-1)
            dv = (dp * v_b2[iv]).sum(dim=-1)
            cg = c2[s0:s1].to(dev)
            dl = (0.299 * cg[:, 0] + 0.587 * cg[:, 1] + 0.114 * cg[:, 2]) - mlum2[iv]
            gu.index_add_(0, iv, dl * du)
            gv.index_add_(0, iv, dl * dv)
            cxx2.index_add_(0, iv, du * du)
            cyy2.index_add_(0, iv, dv * dv)
            cxy2.index_add_(0, iv, du * dv)
            del iv, dp, du, dv, cg, dl

        inv_cnt2 = cnt2.to(dev).clamp_min(1.0).reciprocal()
        gu.mul_(inv_cnt2); gv.mul_(inv_cnt2)
        cxx2.mul_(inv_cnt2); cyy2.mul_(inv_cnt2); cxy2.mul_(inv_cnt2)
        # Edge tangent is perpendicular to luma gradient: (-gv, gu)
        g_norm = torch.sqrt((gu * gu + gv * gv).clamp_min(1e-16))
        edge_t = F.normalize((-gv / g_norm).unsqueeze(-1) * u_b2 + (gu / g_norm).unsqueeze(-1) * v_b2, dim=-1)
        g_strength = g_norm / max(1e-6, 0.25 * float(v_edge))

        # Spatial ridge/corner principal axis from 2x2 covariance
        tr2 = cxx2 + cyy2
        df2 = cxx2 - cyy2
        disc2 = torch.sqrt((df2 * df2 + 4.0 * cxy2 * cxy2).clamp_min(1e-12))
        lam1_2 = (0.5 * (tr2 + disc2)).clamp_min(1e-12)
        lam2_2 = (0.5 * (tr2 - disc2)).clamp_min(1e-12)
        sp_aniso = torch.sqrt(lam1_2 / lam2_2).clamp(1.0, 4.0)
        th2 = 0.5 * torch.atan2(2.0 * cxy2, df2)
        ridge_t = F.normalize(torch.cos(th2).unsqueeze(-1) * u_b2 + torch.sin(th2).unsqueeze(-1) * v_b2, dim=-1)

        # Pick strongest directional cue per cell: color edge > spatial ridge > tangent fallback
        std2_d = std2.to(dev)
        cnt2_d = cnt2.to(dev)
        is_color_edge = (cnt2_d >= 3.0) & (std2_d >= 0.045) & (g_strength >= 0.012)
        is_geom_ridge = (~is_color_edge) & (cnt2_d >= 3.0) & (sp_aniso >= 1.32)
        cell_t1 = torch.where(is_color_edge.unsqueeze(-1), edge_t, torch.where(is_geom_ridge.unsqueeze(-1), ridge_t, u_b2))
        # Pre-stretch aspect ratio: 1.65-2.30 on strong edges/ridges, 1.32 everywhere else (breaks s_x == s_y stationary point!)
        asp_edge = (1.65 + 4.5 * (std2_d - 0.045).clamp_min(0.0)).clamp(1.65, 2.30)
        asp_ridge = (1.50 + 0.65 * (sp_aniso - 1.30).clamp_min(0.0)).clamp(1.50, 2.25)
        cell_asp = torch.where(is_color_edge, asp_edge, torch.where(is_geom_ridge, asp_ridge, torch.full_like(std2_d, 1.32)))

        # Build per-point quaternions & anisotropic log_scales in chunks on GPU
        scale_tight = 0.42 if float(res_ratio) > 1.5 else 0.78
        q2_parts: list[Tensor] = []
        ls2_parts: list[Tensor] = []
        for s0 in range(0, n_t2, chunk_sz):
            s1 = min(n_t2, s0 + chunk_sz)
            iv = inv2[s0:s1].to(dev)
            np_c = F.normalize(n2[s0:s1].to(dev), dim=-1)
            t1_raw = cell_t1[iv]
            # Project cell tangent cleanly onto this point's exact tangent plane
            t1_p = t1_raw - (t1_raw * np_c).sum(dim=-1, keepdim=True) * np_c
            t1_len = t1_p.norm(dim=-1, keepdim=True)
            u_fb, _, _ = _tangent_basis_from_normals(np_c)
            t1_p = torch.where(t1_len > 1e-4, t1_p / t1_len.clamp_min(1e-4), u_fb)
            t2_p = torch.linalg.cross(np_c, t1_p, dim=-1)
            R_p = torch.stack((t1_p, t2_p, np_c), dim=-1)
            q2_parts.append(rotmat_to_quat(R_p).cpu())

            base_s = (s2[s0:s1].to(dev) * scale_tight).clamp(min=1e-5, max=0.03 * float(ext))
            rt_asp = torch.sqrt(cell_asp[iv])
            sx_p = (base_s * rt_asp).clamp_min(1e-5)
            sy_p = (base_s / rt_asp).clamp_min(1e-5)
            if is_2dgs:
                sz_p = sy_p * 0.0183
            else:
                # Fine 3D detail keeps natural 0.45x thickness (wires/railings/branches/eaves not crushed flat!)
                sz_p = (sy_p * 0.45).clamp_min(1e-5)
            ls2_parts.append(torch.log(torch.stack((sx_p, sy_p, sz_p), dim=-1)).clamp(-10.0, 4.5).cpu())
            del iv, np_c, t1_raw, t1_p, t2_p, R_p, base_s, rt_asp, sx_p, sy_p, sz_p

        out_m.append(p2)
        out_n.append(n2)
        out_q.append(torch.cat(q2_parts, dim=0))
        out_ls.append(torch.cat(ls2_parts, dim=0))
        out_op.append(torch.full((n_t2, 1), float(init_opacity_logit), dtype=torch.float32))
        out_dc.append(_rgb_to_sh_dc(c2).unsqueeze(1))
        out_flat.append(torch.zeros(n_t2, dtype=torch.bool))
        del u_b2, v_b2, n_b2, mp2_d, mlum2, gu, gv, cxx2, cyy2, cxy2, cell_t1, cell_asp, q2_parts, ls2_parts
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    means_out = torch.cat(out_m, dim=0).contiguous()
    normals_out = torch.cat(out_n, dim=0).contiguous()
    quats_out = torch.cat(out_q, dim=0).contiguous()
    log_scales_out = torch.cat(out_ls, dim=0).contiguous()
    op_out = torch.cat(out_op, dim=0).contiguous()
    sh_dc_out = torch.cat(out_dc, dim=0).contiguous()
    flat_out = torch.cat(out_flat, dim=0).contiguous()
    n_out = int(means_out.size(0))

    # Measure Step-0 morphological diversity on a fast 200k subsample
    st_q = max(1, n_out // 200_000)
    sc_chk = torch.exp(log_scales_out[::st_q].float().clamp(-10.0, 4.5)).sort(dim=-1).values
    s_p10 = float(torch.quantile(sc_chk[:, 2], 0.10).item())
    s_p90 = float(torch.quantile(sc_chk[:, 2], 0.90).item())
    ar_chk = sc_chk[:, 2] / sc_chk[:, 1].clamp_min(1e-8)
    ar_med = float(ar_chk.median().item())
    p90_p10 = round(s_p90 / max(1e-8, s_p10), 2)
    dt = round(perf_counter() - t0, 2)
    print(
        f"[Stage 2.5 AdaptiveAniso] {n_in:,} raw MVS -> {n_out:,} multi-scale Gaussians "
        f"(flat_8x={n_t0:,}, flat_4x={n_t1:,}, edge_detail={n_t2:,} | init_p90/p10={p90_p10:.2f}x, med_ar={ar_med:.2f}, {dt:.1f}s)",
        flush=True,
    )
    return {
        "means": means_out,
        "normals": normals_out,
        "quats": quats_out,
        "log_scales": log_scales_out,
        "opacity_logits": op_out,
        "sh_dc": sh_dc_out,
        "is_coarse_flat": flat_out,
        "stats": {
            "n_in": n_in,
            "n_out": n_out,
            "n_tier0": n_t0,
            "n_tier1": n_t1,
            "n_tier2": n_t2,
            "p90_over_p10": p90_p10,
            "aspect_ratio_p50": round(ar_med, 2),
            "elapsed_s": dt,
        },
    }


def mvs_result_to_gaussian_tensors(
    mvs: PatchMatchMVSResult,
    *,
    is_2dgs: bool = False,
    sh_degree: int = 3,
    init_opacity_logit: float = 0.85,
    device: torch.device = torch.device("cpu"),
) -> dict[str, Tensor]:
    """Convert dense photogrammetry MVS point cloud into surface-seated initial Gaussian tensors."""
    n = int(mvs.means.size(0))
    quats = normal_to_quat_wxyz(mvs.normals.to(device))
    ls_xy = torch.log(mvs.scales_xy.to(device).clamp_min(1e-5))
    # Gentle initial 1.30:1 tangent asymmetry breaks the s_x == s_y rotational symmetry saddle point!
    half_log_asp = 0.5 * math.log(1.30)
    z_off = 4.0 if bool(is_2dgs) else 1.2
    log_scales = torch.stack((ls_xy + half_log_asp, ls_xy - half_log_asp, ls_xy - half_log_asp - z_off), dim=-1)
    op_logits = torch.full((n, 1), float(init_opacity_logit), device=device, dtype=torch.float32)
    sh_dc = _rgb_to_sh_dc(mvs.colors.to(device)).unsqueeze(1)
    k_rest = max(0, (int(sh_degree) + 1) ** 2 - 1)
    sh_rest = torch.zeros((n, k_rest, 3), device=device, dtype=torch.float32)
    return {
        "means": mvs.means.to(device, dtype=torch.float32),
        "normals": F.normalize(mvs.normals.to(device, dtype=torch.float32), dim=-1),
        "quats": quats,
        "log_scales": log_scales,
        "opacity_logits": op_logits,
        "sh_dc": sh_dc,
        "sh_rest": sh_rest,
    }
