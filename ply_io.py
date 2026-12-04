"""Standard 3DGS binary PLY export/import, transforms.json export, and preview comparison grids."""
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import Tensor


def save_standard_ply(path: str | Path, baked: dict[str, Tensor]) -> Path:
    """Save standard binary little-endian 3DGS .ply compatible with SuperSplat / SIBR / Blender."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    means = baked["means"].detach().cpu().float().numpy()
    quats = baked["quats"].detach().cpu().float().numpy()
    scales = baked["log_scales"].detach().cpu().float().numpy()
    opacity = baked["opacity_logits"].detach().cpu().float().numpy().reshape(-1, 1)
    sh_dc = baked["sh_dc"].detach().cpu().float().numpy().reshape(-1, 3)
    sh_rest = baked["sh_rest"].detach().cpu().float().numpy()
    n = means.shape[0]
    normals = np.zeros((n, 3), dtype=np.float32)

    # Standard 3DGS stores f_rest transposed across channels first: [N, 3, K] -> [N, 3*K]
    if sh_rest.size > 0:
        f_rest = sh_rest.transpose(0, 2, 1).reshape(n, -1)
    else:
        f_rest = np.zeros((n, 0), dtype=np.float32)
    n_rest = f_rest.shape[1]

    props = [
        "x", "y", "z",
        "nx", "ny", "nz",
        "f_dc_0", "f_dc_1", "f_dc_2",
        *[f"f_rest_{i}" for i in range(n_rest)],
        "opacity",
        "scale_0", "scale_1", "scale_2",
        "rot_0", "rot_1", "rot_2", "rot_3",
    ]
    dtype = [(p, "<f4") for p in props]
    verts = np.empty(n, dtype=dtype)
    mat = np.concatenate((means, normals, sh_dc, f_rest, opacity, scales, quats), axis=1).astype("<f4")
    for idx, p in enumerate(props):
        verts[p] = mat[:, idx]

    header_lines = [
        "ply",
        "format binary_little_endian 1.0",
        f"element vertex {n}",
        *[f"property float {p}" for p in props],
        "end_header\n",
    ]
    header_bytes = "\n".join(header_lines).encode("ascii")
    with open(out_path, "wb") as f:
        f.write(header_bytes)
        f.write(verts.tobytes())
    return out_path


def _decode_ply_struct_array(
    arr: np.ndarray,
    f_rest_cols: list[str],
    props: list[str],
    *,
    device: torch.device | None = None,
) -> dict:
    """Decode structured numpy PLY vertex array into standard 3DGS tensors."""
    n = int(len(arr))
    n_rest = len(f_rest_cols)
    if n == 0:
        out: dict = {
            "means": torch.zeros((0, 3), dtype=torch.float32),
            "quats": torch.zeros((0, 4), dtype=torch.float32),
            "log_scales": torch.zeros((0, 3), dtype=torch.float32),
            "opacity_logits": torch.zeros((0, 1), dtype=torch.float32),
            "sh_dc": torch.zeros((0, 1, 3), dtype=torch.float32),
            "sh_rest": torch.zeros((0, n_rest // 3, 3), dtype=torch.float32),
        }
    else:
        means = np.stack([arr["x"], arr["y"], arr["z"]], axis=1)
        quats = np.stack([arr["rot_0"], arr["rot_1"], arr["rot_2"], arr["rot_3"]], axis=1)
        scales = np.stack([arr["scale_0"], arr["scale_1"], arr["scale_2"]], axis=1)
        opacity = arr["opacity"][:, None]
        sh_dc = np.stack([arr["f_dc_0"], arr["f_dc_1"], arr["f_dc_2"]], axis=1)[:, None, :]
        if n_rest > 0:
            f_rest_flat = np.stack([arr[c] for c in f_rest_cols], axis=1)
            sh_rest = f_rest_flat.reshape(n, 3, n_rest // 3).transpose(0, 2, 1)
        else:
            sh_rest = np.zeros((n, 0, 3), dtype=np.float32)
        out = {
            "means": torch.from_numpy(np.ascontiguousarray(means)),
            "quats": torch.from_numpy(np.ascontiguousarray(quats)),
            "log_scales": torch.from_numpy(np.ascontiguousarray(scales)),
            "opacity_logits": torch.from_numpy(np.ascontiguousarray(opacity)),
            "sh_dc": torch.from_numpy(np.ascontiguousarray(sh_dc)),
            "sh_rest": torch.from_numpy(np.ascontiguousarray(sh_rest)),
        }
    if device is not None:
        out = {k: v.to(device) for k, v in out.items()}
    out["props"] = props
    return out


def load_standard_ply(path: str | Path, *, device: torch.device | None = None) -> dict:
    """Load standard 3DGS binary little-endian .ply back into tensors."""
    in_path = Path(path)
    with open(in_path, "rb") as f:
        header_lines = []
        while True:
            line = f.readline().decode("ascii")
            header_lines.append(line.strip())
            if line.strip() == "end_header":
                break
        payload = f.read()

    n = 0
    props: list[str] = []
    for line in header_lines:
        if line.startswith("element vertex "):
            n = int(line.split()[-1])
        elif line.startswith("property float "):
            props.append(line.split()[-1])

    dtype = np.dtype([(p, "<f4") for p in props])
    arr = np.frombuffer(payload, dtype=dtype, count=n)
    f_rest_cols = [p for p in props if p.startswith("f_rest_")]
    return _decode_ply_struct_array(arr, f_rest_cols, props, device=device)


def load_ply_frustum_subset(
    path: str | Path,
    T_w2c: Tensor,
    K: Tensor,
    width: int,
    height: int,
    *,
    device: torch.device | None = None,
    margin: float = 0.25,
    chunk_verts: int = 200_000,
    max_gaussians: int = 1_000_000,
) -> dict:
    """Stream a large binary 3DGS .ply in bounded chunks and load only Gaussians visible in one camera frustum."""
    in_path = Path(path)
    n, props, payload_off = _read_ply_header(in_path)
    f_rest_cols = [p for p in props if p.startswith("f_rest_")]
    dtype = np.dtype([(p, "<f4") for p in props])

    if n == 0:
        empty = _decode_ply_struct_array(np.empty(0, dtype=dtype), f_rest_cols, props, device=device)
        empty["total_ply_gaussians"] = 0
        return empty

    T_cpu = T_w2c.detach().cpu().float().numpy()
    R = T_cpu[:3, :3]
    t = T_cpu[:3, 3]
    K_cpu = K.detach().cpu().float().numpy()
    fx, fy = float(K_cpu[0, 0]), float(K_cpu[1, 1])
    cx, cy = float(K_cpu[0, 2]), float(K_cpu[1, 2])
    u_lo = -margin * float(width)
    u_hi = (1.0 + margin) * float(width)
    v_lo = -margin * float(height)
    v_hi = (1.0 + margin) * float(height)

    kept_chunks: list[np.ndarray] = []
    kept_count = 0
    read_count = 0
    step_verts = max(1, int(chunk_verts))

    with open(in_path, "rb") as f:
        f.seek(payload_off)
        while read_count < n:
            take = min(step_verts, n - read_count)
            arr = np.fromfile(f, dtype=dtype, count=take)
            if len(arr) == 0:
                break
            read_count += len(arr)

            xyz = np.stack((arr["x"], arr["y"], arr["z"]), axis=1)
            p_cam = xyz @ R.T + t
            z = p_cam[:, 2]
            z_safe = np.maximum(z, 0.05)
            u = fx * (p_cam[:, 0] / z_safe) + cx
            v = fy * (p_cam[:, 1] / z_safe) + cy
            keep = (z > 0.05) & ((z < 0.8) | ((u >= u_lo) & (u <= u_hi) & (v >= v_lo) & (v <= v_hi)))
            if np.any(keep):
                sub = arr[keep]
                kept_chunks.append(sub)
                kept_count += int(len(sub))
                if max_gaussians > 0 and kept_count > 2 * max_gaussians:
                    merged = np.concatenate(kept_chunks, axis=0)
                    pick = np.linspace(0, len(merged) - 1, num=max_gaussians, dtype=np.int64)
                    kept_chunks = [merged[pick]]
                    kept_count = len(kept_chunks[0])

    if not kept_chunks:
        kept_arr = np.empty(0, dtype=dtype)
    else:
        kept_arr = np.concatenate(kept_chunks, axis=0) if len(kept_chunks) > 1 else kept_chunks[0]
        if max_gaussians > 0 and len(kept_arr) > max_gaussians:
            pick = np.linspace(0, len(kept_arr) - 1, num=max_gaussians, dtype=np.int64)
            kept_arr = kept_arr[pick]

    res = _decode_ply_struct_array(kept_arr, f_rest_cols, props, device=device)
    res["total_ply_gaussians"] = int(n)
    return res


def _read_ply_header(path: Path) -> tuple[int, list[str], int]:
    """Read ASCII PLY header and return (num_vertices, float_props, byte_offset_payload)."""
    with open(path, "rb") as f:
        header_lines: list[str] = []
        while True:
            raw = f.readline()
            if not raw:
                raise ValueError(f"Truncated PLY header in {path}")
            line = raw.decode("ascii").strip()
            header_lines.append(line)
            if line == "end_header":
                break
        payload_off = f.tell()

    n = 0
    props: list[str] = []
    for line in header_lines:
        if line.startswith("element vertex "):
            n = int(line.split()[-1])
        elif line.startswith("property float "):
            props.append(line.split()[-1])
    return n, props, payload_off


def merge_ply_shards(
    shard_paths: list[str | Path],
    out_path: str | Path,
    *,
    chunk_bytes: int = 16 * 1024 * 1024,
) -> tuple[Path, int]:
    """Stream-merge multiple binary 3DGS .ply shard files into one unified .ply using bounded RAM."""
    paths = [Path(p) for p in shard_paths]
    if not paths:
        raise ValueError("merge_ply_shards requires at least one shard path")

    metas = [_read_ply_header(p) for p in paths]
    ref_props: list[str] | None = None
    total_n = 0
    for (n, props, _), p in zip(metas, paths, strict=True):
        if ref_props is None:
            ref_props = props
        elif props != ref_props:
            raise ValueError(f"Shard {p} has mismatched PLY schema: {props} vs {ref_props}")
        total_n += n

    if ref_props is None:
        raise ValueError("No valid PLY properties found in shards")

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    header_lines = [
        "ply",
        "format binary_little_endian 1.0",
        f"element vertex {total_n}",
        *[f"property float {pr}" for pr in ref_props],
        "end_header\n",
    ]
    header_bytes = "\n".join(header_lines).encode("ascii")

    with open(out_p, "wb") as fout:
        fout.write(header_bytes)
        for p, (n, _, off) in zip(paths, metas, strict=True):
            if n == 0:
                continue
            with open(p, "rb") as fin:
                fin.seek(off)
                while True:
                    buf = fin.read(chunk_bytes)
                    if not buf:
                        break
                    fout.write(buf)
    return out_p, total_n


def inspect_ply_header_stats(path: str | Path, *, chunk_verts: int = 200_000) -> dict:
    """Stream a large binary 3DGS .ply in bounded vertex chunks to compute finite/bounds/opacity stats."""
    p = Path(path).resolve()
    n, props, off = _read_ply_header(p)
    f_rest_cols = [c for c in props if c.startswith("f_rest_")]
    dtype = np.dtype([(c, "<f4") for c in props])

    if n == 0:
        return {
            "file": str(p),
            "num_gaussians": 0,
            "sh_rest_bands": len(f_rest_cols) // 3,
            "all_finite": True,
            "bounds_min": [0.0, 0.0, 0.0],
            "bounds_max": [0.0, 0.0, 0.0],
            "mean_opacity": 0.0,
        }

    all_finite = True
    bmin = np.full(3, np.inf, dtype=np.float64)
    bmax = np.full(3, -np.inf, dtype=np.float64)
    op_sum = 0.0
    read_count = 0

    with open(p, "rb") as f:
        f.seek(off)
        while read_count < n:
            take = min(chunk_verts, n - read_count)
            arr = np.fromfile(f, dtype=dtype, count=take)
            if len(arr) == 0:
                break
            read_count += len(arr)
            # Check finiteness on all float columns in chunk
            raw_view = arr.view("<f4").reshape(len(arr), len(props))
            if not np.isfinite(raw_view).all():
                all_finite = False
            xyz = np.stack((arr["x"], arr["y"], arr["z"]), axis=1)
            bmin = np.minimum(bmin, xyz.min(axis=0))
            bmax = np.maximum(bmax, xyz.max(axis=0))
            op_logits = np.clip(arr["opacity"].astype(np.float64), -30.0, 30.0)
            op_sum += float((1.0 / (1.0 + np.exp(-op_logits))).sum())

    return {
        "file": str(p),
        "num_gaussians": int(n),
        "sh_rest_bands": len(f_rest_cols) // 3,
        "all_finite": bool(all_finite),
        "bounds_min": [round(float(x), 4) for x in bmin.tolist()],
        "bounds_max": [round(float(x), 4) for x in bmax.tolist()],
        "mean_opacity": round(op_sum / float(max(1, read_count)), 4),
    }


def save_transforms_json(
    path: str | Path,
    poses_w2c: list[Tensor],
    K: Tensor,
    names: list[str],
    admitted: list[bool],
    width: int,
    height: int,
) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fx = float(K[0, 0].item())
    fy = float(K[1, 1].item())
    cx = float(K[0, 2].item())
    cy = float(K[1, 2].item())

    frames = []
    for idx, (T, name, ok) in enumerate(zip(poses_w2c, names, admitted, strict=True)):
        if not ok:
            continue
        T64 = T.detach().cpu().double()
        U_r, _, Vh_r = torch.linalg.svd(T64[:3, :3])
        R_orth = U_r @ Vh_r
        if float(torch.linalg.det(R_orth).item()) < 0.0:
            U_r = U_r.clone()
            U_r[:, 2] *= -1.0
            R_orth = U_r @ Vh_r
        T_c2w = torch.eye(4, dtype=torch.float64)
        T_c2w[:3, :3] = R_orth.t()
        T_c2w[:3, 3] = -(R_orth.t() @ T64[:3, 3])
        frames.append(
            {
                "file_path": name,
                "view_index": idx,
                "transform_matrix": T_c2w.tolist(),
            }
        )

    obj = {
        "w": width,
        "h": height,
        "fl_x": fx,
        "fl_y": fy,
        "cx": cx,
        "cy": cy,
        "camera_angle_x": 2.0 * float(np.arctan(0.5 * width / max(fx, 1e-6))),
        "frames": frames,
    }
    out_path.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    return out_path


def save_comparison_grid(
    path: str | Path,
    gt_list: list[Tensor],
    pred_list: list[Tensor],
) -> Path:
    """Save vertical stack of [Target | Rendered | 3x AbsError] rows for visual inspection."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for gt, pred in zip(gt_list, pred_list, strict=True):
        g = gt.detach().cpu().clamp(0.0, 1.0)
        p = pred.detach().cpu().clamp(0.0, 1.0)
        err = ((g - p).abs() * 3.0).clamp(0.0, 1.0)
        row = torch.cat((g, p, err), dim=1)
        rows.append(row)
    grid = torch.cat(rows, dim=0)
    u8 = (grid.numpy() * 255.0).round().astype(np.uint8)
    Image.fromarray(u8).save(out_path)
    return out_path
