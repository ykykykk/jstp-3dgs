"""Standard 3DGS binary PLY export/import, PlayCanvas compressed PLY, transforms.json, and comparison grids."""
import gc
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import Tensor


def save_standard_ply(path: str | Path, baked: dict[str, Tensor], *, chunk_size: int = 250_000) -> Path:
    """Save standard binary little-endian 3DGS .ply compatible with SuperSplat / SIBR / Blender (streamed chunks)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    means = baked["means"].detach().cpu().float().numpy()
    quats = baked["quats"].detach().cpu().float().numpy()
    scales = baked["log_scales"].detach().cpu().float().numpy()
    opacity = baked["opacity_logits"].detach().cpu().float().numpy().reshape(-1, 1)
    sh_dc = baked["sh_dc"].detach().cpu().float().numpy().reshape(-1, 3)
    sh_rest = baked["sh_rest"].detach().cpu().float().numpy()
    n = int(means.shape[0])
    n_rest = int(sh_rest.shape[1] * sh_rest.shape[2]) if (sh_rest.ndim >= 2 and sh_rest.size > 0) else 0

    props = [
        "x", "y", "z",
        "nx", "ny", "nz",
        "f_dc_0", "f_dc_1", "f_dc_2",
        *[f"f_rest_{i}" for i in range(n_rest)],
        "opacity",
        "scale_0", "scale_1", "scale_2",
        "rot_0", "rot_1", "rot_2", "rot_3",
    ]
    header_lines = [
        "ply",
        "format binary_little_endian 1.0",
        f"element vertex {n}",
        *[f"property float {p}" for p in props],
        "end_header\n",
    ]
    header_bytes = "\n".join(header_lines).encode("ascii")
    step_c = max(1, int(chunk_size))
    with open(out_path, "wb") as f:
        f.write(header_bytes)
        for s0 in range(0, n, step_c):
            s1 = min(n, s0 + step_c)
            m = s1 - s0
            normals_c = np.zeros((m, 3), dtype=np.float32)
            # Standard 3DGS stores f_rest transposed across channels first: [M, 3, K] -> [M, 3*K]
            if n_rest > 0:
                f_rest_c = sh_rest[s0:s1].transpose(0, 2, 1).reshape(m, n_rest)
            else:
                f_rest_c = np.zeros((m, 0), dtype=np.float32)
            mat_c = np.concatenate(
                (means[s0:s1], normals_c, sh_dc[s0:s1], f_rest_c, opacity[s0:s1], scales[s0:s1], quats[s0:s1]),
                axis=1,
            ).astype("<f4", copy=False)
            f.write(np.ascontiguousarray(mat_c, dtype="<f4").tobytes())
    return out_path


def _close_memmap(arr: np.ndarray | None) -> None:
    if arr is None:
        return
    mm = getattr(arr, "_mmap", None)
    if mm is not None:
        try:
            mm.close()
        except Exception:
            pass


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
        means = np.stack([arr["x"], arr["y"], arr["z"]], axis=1).astype(np.float32, copy=False)
        quats = np.stack([arr["rot_0"], arr["rot_1"], arr["rot_2"], arr["rot_3"]], axis=1).astype(np.float32, copy=False)
        scales = np.stack([arr["scale_0"], arr["scale_1"], arr["scale_2"]], axis=1).astype(np.float32, copy=False)
        opacity = np.array(arr["opacity"][:, None], dtype=np.float32, copy=True)
        sh_dc = np.stack([arr["f_dc_0"], arr["f_dc_1"], arr["f_dc_2"]], axis=1)[:, None, :].astype(np.float32, copy=False)
        if n_rest > 0:
            f_rest_flat = np.stack([arr[c] for c in f_rest_cols], axis=1)
            sh_rest = np.ascontiguousarray(f_rest_flat.reshape(n, 3, n_rest // 3).transpose(0, 2, 1), dtype=np.float32)
            del f_rest_flat
        else:
            sh_rest = np.zeros((n, 0, 3), dtype=np.float32)
        out = {
            "means": torch.from_numpy(np.ascontiguousarray(means, dtype=np.float32)),
            "quats": torch.from_numpy(np.ascontiguousarray(quats, dtype=np.float32)),
            "log_scales": torch.from_numpy(np.ascontiguousarray(scales, dtype=np.float32)),
            "opacity_logits": torch.from_numpy(np.ascontiguousarray(opacity, dtype=np.float32)),
            "sh_dc": torch.from_numpy(np.ascontiguousarray(sh_dc, dtype=np.float32)),
            "sh_rest": torch.from_numpy(sh_rest),
        }
    if device is not None:
        out = {k: v.to(device) for k, v in out.items()}
    out["props"] = props
    return out


def load_standard_ply(path: str | Path, *, device: torch.device | None = None) -> dict:
    """Load standard 3DGS binary little-endian .ply via zero-copy memmap into tensors."""
    in_path = Path(path)
    n, props, payload_off = _read_ply_header(in_path)
    dtype = np.dtype([(p, "<f4") for p in props])
    f_rest_cols = [p for p in props if p.startswith("f_rest_")]
    if n == 0:
        return _decode_ply_struct_array(np.empty(0, dtype=dtype), f_rest_cols, props, device=device)

    arr = np.memmap(in_path, dtype=dtype, mode="r", offset=payload_off, shape=(n,))
    try:
        return _decode_ply_struct_array(arr, f_rest_cols, props, device=device)
    finally:
        _close_memmap(arr)
        del arr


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
    *,
    k1: float = 0.0,
    k2: float = 0.0,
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
        "k1": float(k1),
        "k2": float(k2),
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


_SH_C0 = 0.28209479177387814
_SQRT2 = float(np.sqrt(2.0))


def _part1by2_u32(v: np.ndarray) -> np.ndarray:
    """Dilate lowest 10 bits of each uint32 element into 30-bit Morton offsets (bit 3k)."""
    x = v.astype(np.uint32) & np.uint32(0x3FF)
    x = (x | (x << 16)) & np.uint32(0x030000FF)
    x = (x | (x << 8)) & np.uint32(0x0300F00F)
    x = (x | (x << 4)) & np.uint32(0x030C30C3)
    x = (x | (x << 2)) & np.uint32(0x09249249)
    return x


def _pack111011(nx: np.ndarray, ny: np.ndarray, nz: np.ndarray) -> np.ndarray:
    ix = np.rint(np.clip(nx, 0.0, 1.0) * 2047.0).astype(np.uint32)
    iy = np.rint(np.clip(ny, 0.0, 1.0) * 1023.0).astype(np.uint32)
    iz = np.rint(np.clip(nz, 0.0, 1.0) * 2047.0).astype(np.uint32)
    return (ix << np.uint32(21)) | (iy << np.uint32(11)) | iz


def _pack8888(c0: np.ndarray, c1: np.ndarray, c2: np.ndarray, c3: np.ndarray) -> np.ndarray:
    b0 = np.rint(np.clip(c0, 0.0, 1.0) * 255.0).astype(np.uint32)
    b1 = np.rint(np.clip(c1, 0.0, 1.0) * 255.0).astype(np.uint32)
    b2 = np.rint(np.clip(c2, 0.0, 1.0) * 255.0).astype(np.uint32)
    b3 = np.rint(np.clip(c3, 0.0, 1.0) * 255.0).astype(np.uint32)
    return (b0 << np.uint32(24)) | (b1 << np.uint32(16)) | (b2 << np.uint32(8)) | b3


def _pack_rotations_u32(quats_wxyz: np.ndarray) -> np.ndarray:
    """Pack unit quaternions [N, 4] (w,x,y,z) via PlayCanvas smallest-three 2+10+10+10 encoding."""
    n = int(quats_wxyz.shape[0])
    if n == 0:
        return np.zeros((0,), dtype=np.uint32)
    norms = np.linalg.norm(quats_wxyz, axis=1, keepdims=True)
    q = np.where(
        norms > 1e-12,
        quats_wxyz / np.maximum(norms, 1e-12),
        np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
    )
    largest = np.argmax(np.abs(q), axis=1)
    idx_n = np.arange(n)
    neg = q[idx_n, largest] < 0.0
    if np.any(neg):
        q = q.copy()
        q[neg] = -q[neg]

    out = np.zeros((n,), dtype=np.uint32)
    scale_u = 1.0 / _SQRT2
    for k in range(4):
        mask = largest == k
        if not np.any(mask):
            continue
        cols = [j for j in range(4) if j != k]
        sub = q[mask][:, cols]
        u = np.clip(sub * scale_u + 0.5, 0.0, 1.0)
        q10 = np.rint(u * 1023.0).astype(np.uint32)
        out[mask] = (
            (np.uint32(k) << np.uint32(30))
            | (q10[:, 0] << np.uint32(20))
            | (q10[:, 1] << np.uint32(10))
            | q10[:, 2]
        )
    return out


def _unpack_rotations_u32(packed: np.ndarray) -> np.ndarray:
    """Unpack PlayCanvas smallest-three 2+10+10+10 uint32 into [N, 4] float32 quaternions (w,x,y,z)."""
    n = int(packed.shape[0])
    if n == 0:
        return np.zeros((0, 4), dtype=np.float32)
    largest = (packed >> np.uint32(30)) & np.uint32(0x3)
    c0 = (((packed >> np.uint32(20)) & np.uint32(0x3FF)).astype(np.float32) / 1023.0 - 0.5) * _SQRT2
    c1 = (((packed >> np.uint32(10)) & np.uint32(0x3FF)).astype(np.float32) / 1023.0 - 0.5) * _SQRT2
    c2 = ((packed & np.uint32(0x3FF)).astype(np.float32) / 1023.0 - 0.5) * _SQRT2
    rem_sq = np.maximum(0.0, 1.0 - (c0 * c0 + c1 * c1 + c2 * c2))
    c_max = np.sqrt(rem_sq).astype(np.float32)

    q = np.zeros((n, 4), dtype=np.float32)
    for k in range(4):
        mask = largest == k
        if not np.any(mask):
            continue
        cols = [j for j in range(4) if j != k]
        q[mask, k] = c_max[mask]
        q[mask, cols[0]] = c0[mask]
        q[mask, cols[1]] = c1[mask]
        q[mask, cols[2]] = c2[mask]
    return q


def inspect_compressed_ply_header(path: str | Path) -> dict:
    """Parse ASCII PLY header and detect whether file uses PlayCanvas chunk-compressed layout."""
    in_path = Path(path)
    header_lines: list[str] = []
    with open(in_path, "rb") as f:
        while True:
            raw = f.readline()
            if not raw:
                raise ValueError(f"Truncated PLY header in {in_path}")
            line = raw.decode("ascii").strip()
            header_lines.append(line)
            if line == "end_header":
                break
        payload_off = f.tell()

    elements: dict[str, tuple[int, list[tuple[str, str]]]] = {}
    cur_elem: str | None = None
    chunk_size_hint: int | None = None
    for line in header_lines:
        if line.startswith("comment jstp_chunk_size "):
            try:
                chunk_size_hint = int(line.split()[-1])
            except ValueError:
                pass
        elif line.startswith("element "):
            parts = line.split()
            cur_elem = parts[1]
            elements[cur_elem] = (int(parts[2]), [])
        elif line.startswith("property ") and cur_elem is not None:
            parts = line.split()
            elements[cur_elem][1].append((parts[1], parts[2]))

    num_chunks, chunk_props = elements.get("chunk", (0, []))
    num_vertices, vertex_props = elements.get("vertex", (0, []))
    num_sh, sh_props = elements.get("sh", (0, []))
    v_names = [name for _, name in vertex_props]
    is_compressed = ("chunk" in elements) and ("packed_position" in v_names)
    return {
        "is_compressed": bool(is_compressed),
        "num_chunks": int(num_chunks),
        "num_vertices": int(num_vertices),
        "num_sh": int(num_sh),
        "chunk_size_hint": chunk_size_hint,
        "chunk_props": [name for _, name in chunk_props],
        "vertex_props": v_names,
        "sh_props": [name for _, name in sh_props],
        "chunk_prop_types": chunk_props,
        "vertex_prop_types": vertex_props,
        "sh_prop_types": sh_props,
        "payload_offset": int(payload_off),
    }


def load_compressed_ply(path: str | Path, *, device: torch.device | None = None) -> dict:
    """Decode PlayCanvas SuperSplat chunk-quantized .compressed.ply into standard 3DGS tensors."""
    in_path = Path(path)
    meta = inspect_compressed_ply_header(in_path)
    if not meta["is_compressed"]:
        raise ValueError(f"{in_path} is not a chunk-compressed PlayCanvas PLY file")

    num_chunks = meta["num_chunks"]
    n = meta["num_vertices"]
    num_sh = meta["num_sh"]
    if n == 0:
        return _decode_ply_struct_array(np.empty(0, dtype=np.dtype([("x", "<f4")])), [], [], device=device)

    type_map = {"float": "<f4", "float32": "<f4", "uint": "<u4", "uint32": "<u4", "uchar": "<u1", "uint8": "<u1"}
    chunk_dtype = np.dtype([(name, type_map[t]) for t, name in meta["chunk_prop_types"]])
    vert_dtype = np.dtype([(name, type_map[t]) for t, name in meta["vertex_prop_types"]])
    sh_dtype = np.dtype([(name, type_map[t]) for t, name in meta["sh_prop_types"]]) if meta["sh_prop_types"] else None

    with open(in_path, "rb") as f:
        f.seek(meta["payload_offset"])
        chunks = np.fromfile(f, dtype=chunk_dtype, count=num_chunks)
        verts = np.fromfile(f, dtype=vert_dtype, count=n)
        sh_arr = np.fromfile(f, dtype=sh_dtype, count=num_sh) if (sh_dtype is not None and num_sh > 0) else None

    if meta.get("chunk_size_hint"):
        chunk_size = int(meta["chunk_size_hint"])
    elif (num_chunks - 1) * 256 < n <= num_chunks * 256:
        chunk_size = 256
    else:
        chunk_size = int(np.ceil(n / float(max(1, num_chunks))))
    chunk_ids = np.minimum(np.arange(n, dtype=np.int64) // max(1, chunk_size), max(0, num_chunks - 1))

    ppos = verts["packed_position"]
    nx = ((ppos >> np.uint32(21)) & np.uint32(0x7FF)).astype(np.float32) / 2047.0
    ny = ((ppos >> np.uint32(11)) & np.uint32(0x3FF)).astype(np.float32) / 1023.0
    nz = (ppos & np.uint32(0x7FF)).astype(np.float32) / 2047.0
    min_x, max_x = chunks["min_x"][chunk_ids], chunks["max_x"][chunk_ids]
    min_y, max_y = chunks["min_y"][chunk_ids], chunks["max_y"][chunk_ids]
    min_z, max_z = chunks["min_z"][chunk_ids], chunks["max_z"][chunk_ids]
    means = np.stack(
        (
            min_x + nx * (max_x - min_x),
            min_y + ny * (max_y - min_y),
            min_z + nz * (max_z - min_z),
        ),
        axis=1,
    ).astype(np.float32)

    pscl = verts["packed_scale"]
    sx = ((pscl >> np.uint32(21)) & np.uint32(0x7FF)).astype(np.float32) / 2047.0
    sy = ((pscl >> np.uint32(11)) & np.uint32(0x3FF)).astype(np.float32) / 1023.0
    sz = (pscl & np.uint32(0x7FF)).astype(np.float32) / 2047.0
    log_scales = np.stack(
        (
            chunks["min_scale_x"][chunk_ids] + sx * (chunks["max_scale_x"][chunk_ids] - chunks["min_scale_x"][chunk_ids]),
            chunks["min_scale_y"][chunk_ids] + sy * (chunks["max_scale_y"][chunk_ids] - chunks["min_scale_y"][chunk_ids]),
            chunks["min_scale_z"][chunk_ids] + sz * (chunks["max_scale_z"][chunk_ids] - chunks["min_scale_z"][chunk_ids]),
        ),
        axis=1,
    ).astype(np.float32)

    quats = _unpack_rotations_u32(verts["packed_rotation"])

    pcol = verts["packed_color"]
    nr = ((pcol >> np.uint32(24)) & np.uint32(0xFF)).astype(np.float32) / 255.0
    ng = ((pcol >> np.uint32(16)) & np.uint32(0xFF)).astype(np.float32) / 255.0
    nb = ((pcol >> np.uint32(8)) & np.uint32(0xFF)).astype(np.float32) / 255.0
    alpha = (pcol & np.uint32(0xFF)).astype(np.float32) / 255.0
    if "min_r" in chunks.dtype.names and "max_r" in chunks.dtype.names:
        r = chunks["min_r"][chunk_ids] + nr * (chunks["max_r"][chunk_ids] - chunks["min_r"][chunk_ids])
        g = chunks["min_g"][chunk_ids] + ng * (chunks["max_g"][chunk_ids] - chunks["min_g"][chunk_ids])
        b = chunks["min_b"][chunk_ids] + nb * (chunks["max_b"][chunk_ids] - chunks["min_b"][chunk_ids])
    else:
        r, g, b = nr, ng, nb
    rgb = np.stack((r, g, b), axis=1).astype(np.float32)
    sh_dc = ((rgb - 0.5) / _SH_C0)[:, None, :].astype(np.float32)

    alpha_safe = np.clip(alpha.astype(np.float64), 1e-5, 1.0 - 1e-5)
    opacity_logits = np.log(alpha_safe / (1.0 - alpha_safe)).astype(np.float32).reshape(n, 1)

    if sh_arr is not None and len(meta["sh_props"]) > 0:
        u8_mat = sh_arr.view(np.uint8).reshape(num_sh, len(meta["sh_props"]))
        vals = (u8_mat.astype(np.float32) / 255.0 - 0.5) * 8.0
        k_bands = len(meta["sh_props"]) // 3
        sh_rest = vals.reshape(n, 3, k_bands).transpose(0, 2, 1).astype(np.float32)
    else:
        sh_rest = np.zeros((n, 0, 3), dtype=np.float32)

    out = {
        "means": torch.from_numpy(np.ascontiguousarray(means)),
        "quats": torch.from_numpy(np.ascontiguousarray(quats)),
        "log_scales": torch.from_numpy(np.ascontiguousarray(log_scales)),
        "opacity_logits": torch.from_numpy(np.ascontiguousarray(opacity_logits)),
        "sh_dc": torch.from_numpy(np.ascontiguousarray(sh_dc)),
        "sh_rest": torch.from_numpy(np.ascontiguousarray(sh_rest)),
    }
    if device is not None:
        out = {k: v.to(device) for k, v in out.items()}
    out["props"] = meta["vertex_props"] + meta["sh_props"]
    return out


def load_any_ply(path: str | Path, *, device: torch.device | None = None) -> dict:
    """Load either standard binary 3DGS .ply or PlayCanvas chunk-compressed .compressed.ply."""
    meta = inspect_compressed_ply_header(path)
    if meta["is_compressed"]:
        return load_compressed_ply(path, device=device)
    return load_standard_ply(path, device=device)


def export_compressed_ply(
    src_ply: str | Path,
    dst_ply: str | Path,
    *,
    chunk_size: int = 256,
    sh_degree: int = 1,
) -> dict:
    """Export standard 3DGS .ply to PlayCanvas SuperSplat chunk-quantized .compressed.ply (~8-15x smaller)."""
    src_path = Path(src_ply)
    dst_path = Path(dst_ply)
    dst_path.parent.mkdir(parents=True, exist_ok=True)

    bands_for_deg = {0: 0, 1: 3, 2: 8, 3: 15}
    meta_c = inspect_compressed_ply_header(src_path)
    sh_flat: np.ndarray | None = None
    if not meta_c["is_compressed"]:
        n, props, payload_off = _read_ply_header(src_path)
        if n <= 0:
            raise ValueError(f"Cannot export compressed PLY with 0 Gaussians from {src_path}")
        f_rest_cols = [p for p in props if p.startswith("f_rest_")]
        avail_bands = len(f_rest_cols) // 3
        max_avail_deg = 3 if avail_bands >= 15 else (2 if avail_bands >= 8 else (1 if avail_bands >= 3 else 0))
        eff_sh_deg = min(max(0, int(sh_degree)), max_avail_deg)
        k_bands = bands_for_deg[eff_sh_deg]
        n_sh_coeffs = 3 * k_bands

        dtype = np.dtype([(p, "<f4") for p in props])
        arr = np.memmap(src_path, dtype=dtype, mode="r", offset=payload_off, shape=(n,))
        try:
            means = np.stack([arr["x"], arr["y"], arr["z"]], axis=1).astype(np.float32, copy=False)
            quats = np.stack([arr["rot_0"], arr["rot_1"], arr["rot_2"], arr["rot_3"]], axis=1).astype(np.float32, copy=False)
            log_scales = np.clip(
                np.stack([arr["scale_0"], arr["scale_1"], arr["scale_2"]], axis=1).astype(np.float32, copy=False),
                -20.0,
                20.0,
            )
            op_logits = np.clip(np.array(arr["opacity"], dtype=np.float32, copy=True).reshape(-1), -30.0, 30.0)
            sh_dc = np.stack([arr["f_dc_0"], arr["f_dc_1"], arr["f_dc_2"]], axis=1).astype(np.float32, copy=False).reshape(n, 3)
            if k_bands > 0:
                sel_cols = [f_rest_cols[ch * avail_bands + b] for ch in range(3) for b in range(k_bands)]
                sh_flat = np.stack([arr[c] for c in sel_cols], axis=1).astype(np.float32, copy=False)
        finally:
            _close_memmap(arr)
            del arr
        alpha = (1.0 / (1.0 + np.exp(-op_logits.astype(np.float64)))).astype(np.float32)
        del op_logits
        rgb = (0.5 + _SH_C0 * sh_dc).astype(np.float32)
        del sh_dc
    else:
        data = load_any_ply(src_path, device=None)
        means = data.pop("means").detach().cpu().float().numpy()
        n = int(means.shape[0])
        if n <= 0:
            raise ValueError(f"Cannot export compressed PLY with 0 Gaussians from {src_path}")
        quats = data.pop("quats").detach().cpu().float().numpy()
        log_scales = np.clip(data.pop("log_scales").detach().cpu().float().numpy(), -20.0, 20.0)
        op_logits = np.clip(data.pop("opacity_logits").detach().cpu().float().numpy().reshape(-1), -30.0, 30.0)
        alpha = (1.0 / (1.0 + np.exp(-op_logits.astype(np.float64)))).astype(np.float32)
        del op_logits
        sh_dc = data.pop("sh_dc").detach().cpu().float().numpy().reshape(n, 3)
        rgb = (0.5 + _SH_C0 * sh_dc).astype(np.float32)
        del sh_dc
        sh_rest = data.pop("sh_rest").detach().cpu().float().numpy()
        del data
        avail_bands = int(sh_rest.shape[1]) if (sh_rest.ndim == 3 and sh_rest.size > 0) else 0
        max_avail_deg = 3 if avail_bands >= 15 else (2 if avail_bands >= 8 else (1 if avail_bands >= 3 else 0))
        eff_sh_deg = min(max(0, int(sh_degree)), max_avail_deg)
        k_bands = bands_for_deg[eff_sh_deg]
        n_sh_coeffs = 3 * k_bands
        if k_bands > 0:
            sh_flat = np.ascontiguousarray(sh_rest[:, :k_bands, :].transpose(0, 2, 1).reshape(n, n_sh_coeffs), dtype=np.float32)
        del sh_rest
        gc.collect()

    # 30-bit 3D Morton spatial sort so each chunk_size group has tight bounds
    bmin = means.min(axis=0)
    bmax = means.max(axis=0)
    span_global = np.maximum(bmax - bmin, 1e-6)
    coords = np.clip(np.rint(((means - bmin) / span_global) * 1023.0), 0.0, 1023.0).astype(np.uint32)
    morton = (
        (_part1by2_u32(coords[:, 2]) << np.uint32(2))
        | (_part1by2_u32(coords[:, 1]) << np.uint32(1))
        | _part1by2_u32(coords[:, 0])
    )
    del coords
    order = np.argsort(morton, kind="stable")
    del morton
    gc.collect()

    means = means[order]
    log_scales = log_scales[order]
    alpha = alpha[order]
    rgb = rgb[order]

    csize = max(1, int(chunk_size))
    num_chunks = (n + csize - 1) // csize
    chunk_table = np.zeros((num_chunks, 18), dtype="<f4")
    vert_table = np.zeros((n, 4), dtype="<u4")

    quats = quats[order]
    vert_table[:, 1] = _pack_rotations_u32(quats)
    del quats

    if sh_flat is not None and n_sh_coeffs > 0:
        sh_ord = sh_flat[order]
        del sh_flat
        sh_u8 = np.clip(np.rint((sh_ord / 8.0 + 0.5) * 255.0), 0.0, 255.0).astype(np.uint8)
        del sh_ord
    else:
        sh_u8 = None
    del order
    gc.collect()

    n_full_chunks = n // csize
    n_full = n_full_chunks * csize
    if n_full_chunks > 0:
        p_blk = means[:n_full].reshape(n_full_chunks, csize, 3)
        p_min = p_blk.min(axis=1)
        p_max = p_blk.max(axis=1)
        p_den = np.where((p_max - p_min) > 1e-12, p_max - p_min, 1.0)
        p_norm = np.clip((p_blk - p_min[:, None, :]) / p_den[:, None, :], 0.0, 1.0).reshape(n_full, 3)

        sc_blk = log_scales[:n_full].reshape(n_full_chunks, csize, 3)
        sc_min = sc_blk.min(axis=1)
        sc_max = sc_blk.max(axis=1)
        sc_den = np.where((sc_max - sc_min) > 1e-12, sc_max - sc_min, 1.0)
        sc_norm = np.clip((sc_blk - sc_min[:, None, :]) / sc_den[:, None, :], 0.0, 1.0).reshape(n_full, 3)

        c_blk = rgb[:n_full].reshape(n_full_chunks, csize, 3)
        c_min = c_blk.min(axis=1)
        c_max = c_blk.max(axis=1)
        c_den = np.where((c_max - c_min) > 1e-12, c_max - c_min, 1.0)
        c_norm = np.clip((c_blk - c_min[:, None, :]) / c_den[:, None, :], 0.0, 1.0).reshape(n_full, 3)

        chunk_table[:n_full_chunks, 0:3] = p_min
        chunk_table[:n_full_chunks, 3:6] = p_max
        chunk_table[:n_full_chunks, 6:9] = sc_min
        chunk_table[:n_full_chunks, 9:12] = sc_max
        chunk_table[:n_full_chunks, 12:15] = c_min
        chunk_table[:n_full_chunks, 15:18] = c_max

        vert_table[:n_full, 0] = _pack111011(p_norm[:, 0], p_norm[:, 1], p_norm[:, 2])
        vert_table[:n_full, 2] = _pack111011(sc_norm[:, 0], sc_norm[:, 1], sc_norm[:, 2])
        vert_table[:n_full, 3] = _pack8888(c_norm[:, 0], c_norm[:, 1], c_norm[:, 2], alpha[:n_full])
        del p_norm, sc_norm, c_norm

    if n_full < n:
        ci = n_full_chunks
        s0, s1 = n_full, n

        p_sub = means[s0:s1]
        p_min = p_sub.min(axis=0)
        p_max = p_sub.max(axis=0)
        p_den = np.where((p_max - p_min) > 1e-12, p_max - p_min, 1.0)
        p_norm = np.clip((p_sub - p_min) / p_den, 0.0, 1.0)

        sc_sub = log_scales[s0:s1]
        sc_min = sc_sub.min(axis=0)
        sc_max = sc_sub.max(axis=0)
        sc_den = np.where((sc_max - sc_min) > 1e-12, sc_max - sc_min, 1.0)
        sc_norm = np.clip((sc_sub - sc_min) / sc_den, 0.0, 1.0)

        c_sub = rgb[s0:s1]
        c_min = c_sub.min(axis=0)
        c_max = c_sub.max(axis=0)
        c_den = np.where((c_max - c_min) > 1e-12, c_max - c_min, 1.0)
        c_norm = np.clip((c_sub - c_min) / c_den, 0.0, 1.0)

        chunk_table[ci, 0:3] = p_min
        chunk_table[ci, 3:6] = p_max
        chunk_table[ci, 6:9] = sc_min
        chunk_table[ci, 9:12] = sc_max
        chunk_table[ci, 12:15] = c_min
        chunk_table[ci, 15:18] = c_max

        vert_table[s0:s1, 0] = _pack111011(p_norm[:, 0], p_norm[:, 1], p_norm[:, 2])
        vert_table[s0:s1, 2] = _pack111011(sc_norm[:, 0], sc_norm[:, 1], sc_norm[:, 2])
        vert_table[s0:s1, 3] = _pack8888(c_norm[:, 0], c_norm[:, 1], c_norm[:, 2], alpha[s0:s1])

    del means, log_scales, rgb, alpha
    gc.collect()

    chunk_prop_names = [
        "min_x", "min_y", "min_z", "max_x", "max_y", "max_z",
        "min_scale_x", "min_scale_y", "min_scale_z",
        "max_scale_x", "max_scale_y", "max_scale_z",
        "min_r", "min_g", "min_b", "max_r", "max_g", "max_b",
    ]
    header_lines = [
        "ply",
        "format binary_little_endian 1.0",
        "comment generated by jstp_3dgs",
    ]
    if csize != 256:
        header_lines.append(f"comment jstp_chunk_size {csize}")
    header_lines.extend([
        f"element chunk {num_chunks}",
        *[f"property float {nm}" for nm in chunk_prop_names],
        f"element vertex {n}",
        "property uint packed_position",
        "property uint packed_rotation",
        "property uint packed_scale",
        "property uint packed_color",
    ])
    if n_sh_coeffs > 0:
        header_lines.append(f"element sh {n}")
        header_lines.extend(f"property uchar f_rest_{i}" for i in range(n_sh_coeffs))
    header_lines.append("end_header\n")
    header_bytes = "\n".join(header_lines).encode("ascii")

    with open(dst_path, "wb") as f:
        f.write(header_bytes)
        f.write(np.ascontiguousarray(chunk_table, dtype="<f4").tobytes())
        f.write(np.ascontiguousarray(vert_table, dtype="<u4").tobytes())
        if sh_u8 is not None:
            f.write(np.ascontiguousarray(sh_u8, dtype="<u1").tobytes())

    src_mb = round(src_path.stat().st_size / (1024.0 * 1024.0), 3)
    dst_mb = round(dst_path.stat().st_size / (1024.0 * 1024.0), 3)
    ratio = round(src_path.stat().st_size / float(max(1, dst_path.stat().st_size)), 2)
    return {
        "src_ply": str(src_path.resolve()),
        "dst_ply": str(dst_path.resolve()),
        "num_gaussians": int(n),
        "num_chunks": int(num_chunks),
        "sh_degree": int(eff_sh_deg),
        "src_mb": src_mb,
        "dst_mb": dst_mb,
        "compression_ratio": ratio,
    }
