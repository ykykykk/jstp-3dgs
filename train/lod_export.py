"""Trained Multi-Level Precision Native 3DGS PLY Exporter (Progressive Importance Pruning + Manifold-Locked Fine-Tuning).

Exports standard binary little-endian native 3DGS .ply files (no external/compressed container formats) across
multiple precision tiers (e.g. high / medium / low / tiny) using:
  1. Exact rendering-driven multi-view importance scoring (transmittance-weighted coverage W_{v,i} + exact
     Hutchinson opacity-removal Jacobian sensitivity S_{v,i}, backend-agnostic across gsplat 3DGS/2DGS & CPU).
  2. Anti-hole 3D voxel spatial-coverage anchor preservation + global importance selection.
  3. Analytic tangent-plane scale dilation + automatic progressive cascade (max <=3.5x reduction per sub-stage).
  4. Multi-view fine-tuning on real training photos (with exact 1:1 crop supervision for >4MP images, undistortion
     valid-pixel masking, Surface-Manifold one-sided inward lock, and mid-stage budget-neutral dead-splat recycling),
     or automatic Teacher-Student self-distillation when raw images are omitted.
"""
from __future__ import annotations

from dataclasses import dataclass
import gc
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch import Tensor
from torch.nn import functional as F

from ..config import JSTP3DGSConfig
from ..core.data import load_image_set
from ..core.geometry import quat_to_rotmat
from ..core.hardware import compute_auto_profile, configure_torch_backends, make_adam
from ..field.explicit import ExplicitGaussianField, sh_coeff_count
from ..field.ply_io import (
    _read_ply_header,
    load_standard_ply,
    save_standard_ply,
)
from ..field.surface_manifold import (
    classify_local_shape_regimes,
    enforce_surface_manifold_constraints,
    project_quats_to_tangent_cone,
)
from .growth import compute_binomial_relocation_state
from .losses import _field_radial_coeffs, _regularization_terms, _transient_occluder_weights
from .renderer import (
    C0,
    _gsplat_available,
    photometric_loss,
    photometric_loss_batch,
    psnr_from_rgb,
    render_gaussians,
    render_gaussians_batch,
    render_gaussians_tiled,
)
from .visibility_carving import opacity_binary_sharpness_loss


@dataclass(frozen=True)
class LodSpec:
    """Single target level in a trained native-PLY precision pyramid."""

    name: str
    target_gaussians: int
    sh_degree: int
    steps: int


def _parse_count_or_ratio(token: str, n_full: int) -> int:
    s = token.strip().lower()
    if not s:
        raise ValueError("Empty LOD target token")
    if s.endswith("%"):
        pct = float(s[:-1])
        if pct <= 0.0 or pct >= 100.0:
            raise ValueError(f"LOD percentage must be in (0, 100), got {token!r}")
        return max(1, int(round(n_full * (pct / 100.0))))
    mult = 1.0
    if s.endswith("m"):
        mult = 1_000_000.0
        s = s[:-1]
    elif s.endswith("k"):
        mult = 1_000.0
        s = s[:-1]
    val = float(s) * mult
    if val <= 0.0:
        raise ValueError(f"LOD target must be positive, got {token!r}")
    if val < 1.0 and mult == 1.0:
        return max(1, int(round(n_full * val)))
    return max(1, int(round(val)))


def _default_sh_for_ratio(ratio: float, src_sh: int, target_n: int) -> int:
    """Choose optimal native-PLY SH degree for target density (smaller tiers trim redundant high-order SH)."""
    s = max(0, min(3, int(src_sh)))
    if ratio >= 0.20 and target_n >= 400_000:
        return min(s, 3)
    if ratio >= 0.07 and target_n >= 120_000:
        return min(s, 2)
    if ratio >= 0.015 or target_n >= 40_000:
        return min(s, 1)
    return min(s, 1) if target_n >= 20_000 else 0


def _auto_steps_for_tier(
    n_full: int,
    target_n: int,
    *,
    is_cuda: bool,
    is_ultrares: bool,
    explicit_steps: int = 0,
) -> int:
    if explicit_steps > 0:
        return int(explicit_steps)
    if not is_cuda or n_full < 5_000:
        return 35 if n_full >= 500 else 20
    ratio = float(target_n) / float(max(1, n_full))
    if is_ultrares:
        if ratio >= 0.12:
            return 800
        if ratio >= 0.03:
            return 1000
        return 1200
    if ratio >= 0.20:
        return 450
    if ratio >= 0.07:
        return 550
    if ratio >= 0.02:
        return 700
    return 850


def parse_lod_specs(
    levels_spec: str,
    n_full: int,
    *,
    src_sh_degree: int = 3,
    sh_degree_override: int | None = None,
    steps_override: int = 0,
    is_cuda: bool = True,
    is_ultrares: bool = False,
    min_gaussians: int | None = None,
) -> list[LodSpec]:
    """Parse 'auto' or custom LOD level spec into strictly descending LodSpec list.

    Supported formats:
      - 'auto': 4-tier native-PLY pyramid (lod1_high, lod2_medium, lod3_low, lod4_tiny)
      - '500k,150k,50k,15k' or '25%,10%,3%,1%' or '0.25,0.08,0.02'
      - 'high=800k:sh3,med=250k:sh2,low=80k:sh1,tiny=25k:sh0'
    """
    n_f = max(1, int(n_full))
    src_sh = max(0, min(3, int(src_sh_degree)))
    min_g = int(min_gaussians) if min_gaussians is not None else (500 if n_f >= 20_000 else 32)
    spec_s = (levels_spec or "auto").strip()
    raw_items: list[tuple[str, int, int]] = []

    if spec_s.lower() == "auto":
        # Ratio + upper cap delivers well-balanced native PLYs across 500k, 3.3M Garden, and 14.2M DJI 45MP
        defaults = [
            ("lod1_high", min(int(round(0.30 * n_f)), 2_000_000), min(src_sh, 3)),
            ("lod2_medium", min(int(round(0.10 * n_f)), 600_000), min(src_sh, 2)),
            ("lod3_low", min(int(round(0.03 * n_f)), 180_000), min(src_sh, 1)),
            ("lod4_tiny", min(int(round(0.01 * n_f)), 50_000), min(src_sh, 1)),
        ]
        for nm, cnt, sh_d in defaults:
            if sh_degree_override is not None:
                sh_d = max(0, min(src_sh, int(sh_degree_override)))
            raw_items.append((nm, cnt, sh_d))
    else:
        parts = [p.strip() for p in spec_s.split(",") if p.strip()]
        if not parts:
            raise ValueError(f"Invalid empty --lod-levels specification: {levels_spec!r}")
        for idx, tok in enumerate(parts, start=1):
            custom_name: str | None = None
            body = tok
            if "=" in body:
                custom_name, body = body.split("=", 1)
                custom_name = "".join(c if (c.isalnum() or c in ("_", "-")) else "_" for c in custom_name.strip())
            sh_tok: int | None = None
            if ":" in body:
                body, opt = body.split(":", 1)
                opt_s = opt.strip().lower()
                if opt_s.startswith("sh"):
                    sh_tok = int(opt_s[2:])
                else:
                    sh_tok = int(opt_s)
            cnt = _parse_count_or_ratio(body, n_f)
            if sh_tok is not None:
                sh_d = max(0, min(src_sh, int(sh_tok)))
            elif sh_degree_override is not None:
                sh_d = max(0, min(src_sh, int(sh_degree_override)))
            else:
                sh_d = _default_sh_for_ratio(float(cnt) / float(n_f), src_sh, cnt)
            if not custom_name:
                if cnt >= 1_000_000 and cnt % 1_000_000 == 0:
                    tag_sz = f"{cnt // 1_000_000}m"
                elif cnt >= 1_000:
                    tag_sz = f"{max(1, int(round(cnt / 1000.0)))}k"
                else:
                    tag_sz = str(cnt)
                custom_name = f"lod{idx}_{tag_sz}"
            raw_items.append((custom_name, cnt, sh_d))

    # Sort descending by target count and deduplicate/prune redundant or invalid tiers
    is_auto = spec_s.lower() == "auto"
    raw_items.sort(key=lambda x: x[1], reverse=True)
    out: list[LodSpec] = []
    seen_names: set[str] = set()
    prev_n = n_f
    for nm, cnt, sh_d in raw_items:
        cnt_clamped = min(cnt, int(round(0.95 * n_f)) if not is_auto else int(round(0.92 * n_f)))
        if cnt_clamped < min_g:
            continue
        if out and (cnt_clamped >= (int(round(0.90 * prev_n)) if is_auto else prev_n)):
            continue
        if cnt_clamped >= n_f:
            continue
        uniq_nm = nm
        suffix = 2
        while uniq_nm in seen_names:
            uniq_nm = f"{nm}_{suffix}"
            suffix += 1
        seen_names.add(uniq_nm)
        st = _auto_steps_for_tier(
            n_f, cnt_clamped, is_cuda=is_cuda, is_ultrares=is_ultrares, explicit_steps=steps_override
        )
        out.append(LodSpec(name=uniq_nm, target_gaussians=cnt_clamped, sh_degree=sh_d, steps=st))
        prev_n = cnt_clamped
    return out


def _resolve_device(device: str) -> torch.device:
    if device == "cpu":
        return torch.device("cpu")
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested for export-lods but torch.cuda.is_available() is False")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _sample_strided(items: list[int], max_n: int) -> list[int]:
    if len(items) <= max_n or max_n <= 0:
        return list(items)
    return [items[(i * len(items)) // max_n] for i in range(max_n)]


def _c2w_to_w2c(mat: list[list[float]], dev: torch.device) -> Tensor:
    c2w = torch.tensor(np.asarray(mat, dtype=np.float64), device=dev, dtype=torch.float32)
    return torch.linalg.inv(c2w)


def _load_ply_sh0_and_cpu_rest(
    ply_path: Path, dev: torch.device
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, int, Tensor]:
    """Load standard PLY with base params on `dev` and sh_rest kept in CPU RAM (safe up to 20M Gaussians on 24GB)."""
    n, props, off = _read_ply_header(ply_path)
    if n <= 0:
        raise ValueError(f"Input PLY has 0 Gaussians: {ply_path}")
    f_rest_cols = [p for p in props if p.startswith("f_rest_")]
    k_rest = len(f_rest_cols) // 3
    src_sh_deg = 3 if k_rest >= 15 else (2 if k_rest >= 8 else (1 if k_rest >= 3 else 0))

    if n <= 4_500_000:
        d = load_standard_ply(ply_path, device=None)
        means = d.pop("means").to(dev, dtype=torch.float32)
        quats = d.pop("quats").to(dev, dtype=torch.float32)
        quats = quats / torch.sqrt((quats * quats).sum(dim=-1, keepdim=True) + 1e-12)
        log_scales = d.pop("log_scales").to(dev, dtype=torch.float32).clamp(-10.0, 4.5)
        op_logits = d.pop("opacity_logits").to(dev, dtype=torch.float32).reshape(-1, 1).clamp(-8.0, 8.0)
        sh_dc = d.pop("sh_dc").to(dev, dtype=torch.float32).reshape(-1, 1, 3)
        sh_rest_cpu = d.pop("sh_rest").cpu().float()
        if sh_rest_cpu.numel() > 0:
            sh_rest_norm = sh_rest_cpu.square().sum(dim=(1, 2)).sqrt()
        else:
            sh_rest_norm = torch.zeros((n,), dtype=torch.float32)
        return means, quats, log_scales, op_logits, sh_dc, sh_rest_cpu, src_sh_deg, sh_rest_norm

    # Huge multi-block cloud (>4.5M, e.g. 14M-18M 45MP DJI): stream-read directly to pinned CPU/GPU avoiding peak copies
    dtype = np.dtype([(p, "<f4") for p in props])
    means_cpu = torch.empty((n, 3), dtype=torch.float32)
    quats_cpu = torch.empty((n, 4), dtype=torch.float32)
    ls_cpu = torch.empty((n, 3), dtype=torch.float32)
    op_cpu = torch.empty((n, 1), dtype=torch.float32)
    dc_cpu = torch.empty((n, 1, 3), dtype=torch.float32)
    sh_rest_cpu = torch.empty((n, k_rest, 3), dtype=torch.float32) if k_rest > 0 else torch.zeros((n, 0, 3), dtype=torch.float32)
    sh_rest_norm = torch.zeros((n,), dtype=torch.float32)

    chunk = 500_000
    with open(ply_path, "rb") as f:
        f.seek(off)
        pos = 0
        while pos < n:
            take = min(chunk, n - pos)
            arr = np.fromfile(f, dtype=dtype, count=take)
            m = len(arr)
            if m == 0:
                break
            means_cpu[pos : pos + m] = torch.from_numpy(np.stack((arr["x"], arr["y"], arr["z"]), axis=1).astype(np.float32, copy=False))
            q_np = np.stack((arr["rot_0"], arr["rot_1"], arr["rot_2"], arr["rot_3"]), axis=1).astype(np.float32, copy=False)
            q_np /= np.maximum(np.linalg.norm(q_np, axis=1, keepdims=True), 1e-12)
            quats_cpu[pos : pos + m] = torch.from_numpy(q_np)
            ls_cpu[pos : pos + m] = torch.from_numpy(
                np.clip(np.stack((arr["scale_0"], arr["scale_1"], arr["scale_2"]), axis=1).astype(np.float32, copy=False), -10.0, 4.5)
            )
            op_cpu[pos : pos + m, 0] = torch.from_numpy(np.clip(arr["opacity"].astype(np.float32, copy=False), -8.0, 8.0))
            dc_cpu[pos : pos + m, 0, :] = torch.from_numpy(
                np.stack((arr["f_dc_0"], arr["f_dc_1"], arr["f_dc_2"]), axis=1).astype(np.float32, copy=False)
            )
            if k_rest > 0:
                fr = np.stack([arr[c] for c in f_rest_cols], axis=1).astype(np.float32, copy=False)
                sr = np.ascontiguousarray(fr.reshape(m, 3, k_rest).transpose(0, 2, 1))
                sr_t = torch.from_numpy(sr)
                sh_rest_cpu[pos : pos + m] = sr_t
                sh_rest_norm[pos : pos + m] = sr_t.square().sum(dim=(1, 2)).sqrt()
            pos += m

    means = means_cpu.to(dev)
    quats = quats_cpu.to(dev)
    log_scales = ls_cpu.to(dev)
    op_logits = op_cpu.to(dev)
    sh_dc = dc_cpu.to(dev)
    del means_cpu, quats_cpu, ls_cpu, op_cpu, dc_cpu
    gc.collect()
    return means, quats, log_scales, op_logits, sh_dc, sh_rest_cpu, src_sh_deg, sh_rest_norm


def compute_gaussian_importance(
    means: Tensor,
    quats: Tensor,
    log_scales: Tensor,
    opacity_logits: Tensor,
    sh_dc: Tensor,
    poses_w2c: list[Tensor],
    K_full: Tensor,
    width: int,
    height: int,
    *,
    sh_rest_norm: Tensor | None = None,
    target_sh_degree: int = 3,
    surface_mode: str = "3dgs",
    backend: str = "auto",
    packed: bool = True,
    antialiased: bool = True,
    max_score_views: int = 64,
    score_max_side: int = 640,
    seed: int = 42,
    radial_coeffs_1: Tensor | None = None,
) -> dict[str, Tensor]:
    """Compute exact rendering-driven multi-view Gaussian importance (zero custom CUDA kernels, VRAM-safe to 20M).

    Combines two exact autograd signals computed natively through the rasterizer (gsplat 3DGS/2DGS or torch_tile):
      1. Transmittance-weighted coverage W_{v,i} = (1 / HW) * sum_p T_{v,p,i} * alpha_{v,p,i} via constant-color
         unclipped sh_dc=0 probe (guaranteed > 0 for every visible Gaussian regardless of real RGB color!).
      2. Exact Hutchinson opacity-removal Jacobian sensitivity S_{v,i} = |alpha_i * d<z, I_v> / d alpha_i| using
         Rademacher probe z in {-1, +1} and exact (1 - alpha_i)^{-1} chain-rule compensation (high for contrast edges
         & non-redundant splats, near-zero for redundant overlapping flat-surface duplicates and occluded splats!).
    """
    dev = means.device
    n = int(means.size(0))
    if n == 0 or not poses_w2c:
        z = torch.zeros((n,), device=dev, dtype=torch.float32)
        return {"importance": z, "w_max": z, "w_mean": z, "sensitivity": z, "vis_views": z}

    m_det = means.detach().float()
    q_det = quats.detach().float()
    ls_det = log_scales.detach().float().clamp(-10.0, 4.5)
    op_clamped = opacity_logits.detach().float().reshape(-1, 1).clamp(-6.0, 6.0)
    alpha_c = torch.sigmoid(op_clamped).reshape(-1)
    inv_one_minus_a = 1.0 / (1.0 - alpha_c).clamp_min(1e-3)
    dc_det = sh_dc.detach().float().reshape(n, 1, 3)

    # Scale scoring resolution cleanly while keeping aspect ratio & exact principal point
    max_orig = max(int(width), int(height))
    sc = min(1.0, float(score_max_side) / float(max(1, max_orig)))
    sw = max(32, int(round(width * sc)))
    sh = max(32, int(round(height * sc)))
    sx = float(sw) / float(max(1, width))
    sy = float(sh) / float(max(1, height))
    K_s = K_full.detach().to(dev, dtype=torch.float32).clone()
    K_s[0, 0] *= sx
    K_s[0, 2] *= sx
    K_s[1, 1] *= sy
    K_s[1, 2] *= sy
    inv_hw = 1.0 / float(sw * sh)
    inv_sqrt_hw3 = 1.0 / math.sqrt(float(sw * sh * 3))

    v_indices = _sample_strided(list(range(len(poses_w2c))), max_score_views)
    n_v = max(1, len(v_indices))

    w_max = torch.zeros((n,), device=dev, dtype=torch.float32)
    w_sum = torch.zeros((n,), device=dev, dtype=torch.float32)
    s_max = torch.zeros((n,), device=dev, dtype=torch.float32)
    s_sq_sum = torch.zeros((n,), device=dev, dtype=torch.float32)
    vis_views = torch.zeros((n,), device=dev, dtype=torch.float32)

    bg_zero = torch.zeros((3,), device=dev, dtype=torch.float32)
    bg_mid = torch.full((3,), 0.5, device=dev, dtype=torch.float32)
    gen = torch.Generator(device=dev).manual_seed(int(seed) + 1337)
    rc_use = radial_coeffs_1 if (radial_coeffs_1 is not None and surface_mode != "2dgs") else None

    for vi in v_indices:
        T_v = poses_w2c[vi].to(dev, dtype=torch.float32)

        # Pass A: exact transmittance-weighted screen coverage W_{v,i} (c_i == 0.5 > 0 everywhere, zero clipping)
        sh_probe = torch.zeros((n, 1, 3), device=dev, dtype=torch.float32, requires_grad=True)
        out_a = render_gaussians(
            m_det, q_det, ls_det, op_clamped, sh_probe, T_v, K_s, sw, sh,
            sh_degree=0, bg_color=bg_zero, need_depth=False,
            backend=backend, surface_mode=surface_mode, packed=packed, antialiased=antialiased,
            radial_coeffs=rc_use,
        )
        out_a.rgb.sum().backward()
        if sh_probe.grad is not None:
            w_v = sh_probe.grad.detach()[:, 0, :].mean(dim=-1).clamp_min(0.0) * (inv_hw / float(C0))
            w_v = torch.where(torch.isfinite(w_v), w_v, torch.zeros_like(w_v))
            w_max = torch.maximum(w_max, w_v)
            w_sum.add_(w_v)
            vis_views.add_((w_v > 1e-10).float())
        del out_a, sh_probe

        # Pass B: exact Hutchinson opacity-removal Jacobian sensitivity |alpha_i * d<z, I_v> / d alpha_i|
        op_var = op_clamped.clone().requires_grad_(True)
        out_b = render_gaussians(
            m_det, q_det, ls_det, op_var, dc_det, T_v, K_s, sw, sh,
            sh_degree=0, bg_color=bg_mid, need_depth=False,
            backend=backend, surface_mode=surface_mode, packed=packed, antialiased=antialiased,
            radial_coeffs=rc_use,
        )
        z_rad = torch.randint(0, 2, out_b.rgb.shape, generator=gen, device=dev, dtype=torch.int8).float().mul_(2.0).sub_(1.0)
        (out_b.rgb * z_rad).sum().backward()
        if op_var.grad is not None:
            g_a = (op_var.grad.detach().reshape(-1) * inv_one_minus_a).abs() * inv_sqrt_hw3
            g_a = torch.where(torch.isfinite(g_a), g_a, torch.zeros_like(g_a))
            s_max = torch.maximum(s_max, g_a)
            s_sq_sum.add_(g_a.square())
        del out_b, op_var, z_rad

    with torch.no_grad():
        vis = w_max > 1e-10
        w_mean = w_sum / float(n_v)
        struct = 0.65 * w_max + 0.35 * w_mean
        s_rms = torch.sqrt(s_sq_sum / float(n_v) + 1e-18)
        sens = 0.60 * s_max + 0.40 * s_rms

        if bool(vis.any()):
            sens_v = sens[vis]
            s_sub = sens_v[:: max(1, int(sens_v.numel()) // 131_072)]
            s_med = float(s_sub.median().item())
            sens_norm = (sens / max(s_med, 1e-9)).clamp(0.0, 8.0)
        else:
            sens_norm = torch.ones_like(sens)

        sh_bonus = torch.ones_like(struct)
        if target_sh_degree >= 1 and sh_rest_norm is not None and sh_rest_norm.numel() == n and bool(vis.any()):
            sh_n = sh_rest_norm.to(dev, dtype=torch.float32)
            sh_v = sh_n[vis]
            sh_sub = sh_v[:: max(1, int(sh_v.numel()) // 131_072)]
            p90 = float(torch.quantile(sh_sub, 0.90).item()) if sh_sub.numel() >= 8 else float(sh_sub.max().item())
            if p90 > 1e-6:
                sh_bonus = 1.0 + 0.25 * (sh_n / p90).clamp(0.0, 2.0)

        importance = torch.where(vis, struct * (0.30 + 0.70 * sens_norm) * sh_bonus, torch.zeros_like(struct))

    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "importance": importance,
        "w_max": w_max,
        "w_mean": w_mean,
        "sensitivity": sens,
        "vis_views": vis_views,
    }


@torch.no_grad()
def select_pruned_indices(
    importance: Tensor,
    means: Tensor,
    opacity_logits: Tensor,
    target_n: int,
    *,
    spatial_anchor_frac: float = 0.22,
) -> Tensor:
    """Select `target_n` Gaussians via anti-hole 3D voxel spatial skeleton + global importance top-K (pure GPU)."""
    n = int(importance.numel())
    k = max(1, min(int(target_n), n))
    if k >= n:
        return torch.arange(n, device=importance.device, dtype=torch.long)

    dev = importance.device
    vis_mask = importance > 0.0
    n_vis = int(vis_mask.sum().item())
    if n_vis == 0:
        # Degenerate fallback: sort by opacity if cameras saw nothing
        return torch.topk(opacity_logits.reshape(-1), k=k, largest=True, sorted=False).indices

    if n_vis <= k:
        vis_idx = vis_mask.nonzero(as_tuple=False).squeeze(-1)
        need = k - n_vis
        if need <= 0:
            return vis_idx
        rem_mask = ~vis_mask
        rem_idx = rem_mask.nonzero(as_tuple=False).squeeze(-1)
        top_rem = torch.topk(opacity_logits.reshape(-1)[rem_idx], k=min(need, int(rem_idx.numel())), largest=True, sorted=False).indices
        return torch.cat((vis_idx, rem_idx[top_rem]), dim=0)

    vis_idx = vis_mask.nonzero(as_tuple=False).squeeze(-1)
    imp_v = importance[vis_idx]
    ord_local = torch.argsort(imp_v, descending=True)
    ord_global = vis_idx[ord_local]  # visible Gaussians sorted strictly descending by importance

    anchor_budget = int(round(float(spatial_anchor_frac) * float(k)))
    if anchor_budget < 16 or k < 64:
        return ord_global[:k]

    # 3D spatial voxel skeleton: pick the single highest-importance Gaussian in each occupied coarse 3D cell
    pts_v = means[ord_global].float()
    sub = pts_v[:: max(1, int(pts_v.size(0)) // 131_072)]
    p_lo = torch.quantile(sub, 0.02, dim=0)
    p_hi = torch.quantile(sub, 0.98, dim=0)
    span = (p_hi - p_lo).clamp_min(1e-4)
    # Surface occupies ~O(G^2) voxels inside a G^3 cube -> pick G so ~anchor_budget surface cells get occupied
    grid_n = max(8, min(1024, int(round(math.sqrt(float(anchor_budget) * 1.35)))))
    cell_sz = float(span.max().item()) / float(grid_n)
    # Offset by +2^20 before clamping so points outside [p02, p98] keep distinct voxel keys instead of colliding at 0
    ijk = (torch.floor((pts_v - p_lo.unsqueeze(0)) / max(cell_sz, 1e-6)).long() + 1_048_576).clamp(0, 2_097_151)
    ck = (ijk[:, 0] << 42) | (ijk[:, 1] << 21) | ijk[:, 2]

    # Stable sort preserves descending importance within every voxel -> first element per key is exact voxel winner!
    perm = torch.argsort(ck, stable=True)
    ck_s = ck[perm]
    is_first = torch.ones_like(ck_s, dtype=torch.bool)
    is_first[1:] = ck_s[1:] != ck_s[:-1]
    winner_pos_in_ord = perm[is_first]
    if winner_pos_in_ord.numel() > anchor_budget:
        # ord_global is already sorted descending by importance -> smallest positions have highest importance!
        winner_pos_in_ord = torch.topk(winner_pos_in_ord, k=anchor_budget, largest=False, sorted=False).values

    picked = torch.zeros((ord_global.numel(),), device=dev, dtype=torch.bool)
    picked[winner_pos_in_ord] = True
    n_anc = int(picked.sum().item())
    rem_need = k - n_anc
    if rem_need > 0:
        unpicked_pos = (~picked).nonzero(as_tuple=False).squeeze(-1)
        picked[unpicked_pos[:rem_need]] = True
    return ord_global[picked]


@torch.no_grad()
def _apply_tangent_area_dilation(
    log_scales: Tensor,
    prune_ratio: float,
    *,
    is_2dgs: bool,
    max_log_scale: float,
) -> Tensor:
    """Scale-aware tangent-plane dilation: seal post-prune gaps on fine splats without bloating already-large slabs."""
    if prune_ratio <= 1.05 or log_scales.numel() == 0:
        return log_scales.clamp(-10.0, max_log_scale)
    delta_max = math.log(min(1.36, float(prune_ratio) ** 0.24))
    ls = log_scales.clone()
    sc_max = torch.exp(ls.clamp(-10.0, 4.5)).max(dim=-1).values
    s_med = float(sc_max[:: max(1, int(sc_max.numel()) // 65536)].median().item())
    # Taper dilation smoothly from 1.0 on fine/median splats down to 0.0 on already-large (>=6x median) slabs
    taper = (1.0 - ((sc_max / max(s_med, 1e-6)) - 2.0).clamp(0.0, 4.0) / 4.0).unsqueeze(-1)
    delta = delta_max * taper
    if is_2dgs:
        ls[:, 0] = (ls[:, 0] + delta[:, 0]).clamp(-10.0, max_log_scale)
        ls[:, 1] = (ls[:, 1] + delta[:, 0]).clamp(-10.0, max_log_scale)
        ls[:, 2] = torch.minimum(ls[:, 0], ls[:, 1]) - 4.0
        return ls
    # 3DGS: identify minimum thickness axis per Gaussian and dilate ONLY the 2 tangent axes
    min_ax = ls.argmin(dim=-1, keepdim=True)
    dil = delta.expand_as(ls).clone()
    dil.scatter_(1, min_ax, 0.0)
    return (ls + dil).clamp(-10.0, max_log_scale)


def _compute_progressive_schedule(cur_n: int, target_n: int, *, max_ratio_per_hop: float = 3.5, vram_cap_n: int = 3_000_000) -> list[int]:
    """Build smooth intermediate target counts so huge jumps (e.g. 3.3M -> 30k) cascade in <=3.5x steps."""
    if target_n >= cur_n:
        return [target_n]
    # First hop respects GPU training VRAM cap so 14M -> 2M never tries to allocate >vram_cap_n Adam states
    first_start = min(cur_n, max(target_n, vram_cap_n))
    if float(first_start) / float(max(1, target_n)) <= max_ratio_per_hop:
        return [target_n]
    hops: list[int] = []
    n_cur = first_start
    if float(cur_n) / float(max(1, first_start)) > 1.5 and float(first_start) / float(max(1, target_n)) > 1.8:
        hops.append(first_start)
    while float(n_cur) / float(max(1, target_n)) > max_ratio_per_hop:
        n_next = max(target_n, int(round(float(n_cur) / max_ratio_per_hop)))
        if n_next <= int(round(1.35 * target_n)):
            break
        hops.append(n_next)
        n_cur = n_next
    hops.append(target_n)
    return hops


@torch.no_grad()
def _build_manifold_anchor_state(
    means: Tensor,
    quats: Tensor,
    log_scales: Tensor,
    cam_centers: Tensor,
    *,
    ext_val: float,
    prune_ratio_from_full: float,
    is_2dgs: bool = False,
) -> dict[str, Tensor]:
    """Construct Surface-Manifold one-sided anchor state from surviving converged Gaussians."""
    dev = means.device
    n = int(means.size(0))
    # For 2DGS, normal is always local axis 2; for 3DGS, normal aligns with minimum-scale axis
    rot = quat_to_rotmat(quats.detach().float())
    if is_2dgs:
        anc_n = F.normalize(rot[:, :, 2], dim=-1)
    else:
        min_ax = log_scales.detach().argmin(dim=-1)
        idx_ar = torch.arange(n, device=dev)
        anc_n = F.normalize(rot[idx_ar, :, min_ax], dim=-1)
    # Orient normals toward median camera centroid
    if cam_centers.numel() > 0:
        to_cam = cam_centers.mean(dim=0, keepdim=True) - means.detach().float()
        flip = (anc_n * to_cam).sum(dim=-1, keepdim=True) < 0.0
        anc_n = torch.where(flip, -anc_n, anc_n)

    ls_sorted = log_scales.detach().clamp(-10.0, 4.5).sort(dim=-1).values
    s_xy = torch.exp(0.5 * (ls_sorted[:, 1] + ls_sorted[:, 2]))
    m_med = means.detach()[:: max(1, n // 16384)].median(dim=0).values
    d_cam_med = float((cam_centers - m_med.unsqueeze(0)).norm(dim=-1).median().item()) if cam_centers.size(0) >= 1 else ext_val
    relax = min(2.2, max(1.0, float(prune_ratio_from_full) ** 0.16))
    n_drift = torch.maximum(2.0 * s_xy, torch.full_like(s_xy, 0.0028 * relax * max(1e-3, d_cam_med))).clamp(
        min=0.0005 * ext_val, max=0.020 * ext_val
    )
    shape_cls, max_tilt, smooth_n = classify_local_shape_regimes(
        means.detach().float(), anc_n, ext=ext_val, scales_xy=s_xy, device=dev
    )
    return {
        "means": means.detach().float().clone(),
        "normals": smooth_n,
        "max_n_drift": n_drift,
        "shape_class": shape_cls,
        "max_tilt_rad": max_tilt,
        "is_specular": torch.zeros((n,), device=dev, dtype=torch.bool),
    }


@torch.no_grad()
def _recycle_dead_splats_in_place(
    field: ExplicitGaussianField,
    opt: torch.optim.Optimizer,
    grad_score: Tensor,
    anchor_state: dict[str, Tensor] | None,
    *,
    is_2dgs: bool,
    dead_opacity: float = 0.025,
    max_swap_frac: float = 0.025,
    max_donor_scale: float | None = None,
) -> int:
    """Budget-neutral relocation: replace strictly dead Gaussians onto compact high-error live donors."""
    n = int(field.num_gaussians)
    if n < 64:
        return 0
    dev = field.means.device
    op = torch.sigmoid(field.opacity_logits.data.reshape(-1))
    dead = op < float(dead_opacity)
    n_dead = int(dead.sum().item())
    max_swap = max(1, int(round(float(max_swap_frac) * float(n))))

    sc_max = torch.exp(field.log_scales.data.clamp(-10.0, 4.5)).max(dim=-1).values
    s_med = float(sc_max[:: max(1, n // 65536)].median().item())
    live = (~dead) & (op >= 0.15) & (grad_score > 0.0)
    if max_donor_scale is not None and max_donor_scale > 0.0:
        live &= sc_max <= float(max_donor_scale)
    n_live = int(live.sum().item())
    if n_dead == 0 or n_live < 8:
        return 0

    dead_idx = dead.nonzero(as_tuple=False).squeeze(-1)
    if dead_idx.numel() > max_swap:
        dead_idx = dead_idx[torch.topk(op[dead_idx], k=max_swap, largest=False, sorted=False).indices]
    n_reloc = int(dead_idx.numel())

    live_idx = live.nonzero(as_tuple=False).squeeze(-1)
    # Normalize donor gradient by relative scale so huge background slabs never steal donor slots from fine details
    norm_score = grad_score[live_idx] / (1.0 + (sc_max[live_idx] / max(s_med, 1e-6)).clamp_max(16.0))
    k_don = min(n_reloc, n_live)
    top_live = live_idx[torch.topk(norm_score, k=k_don, largest=True, sorted=False).indices]
    if k_don < n_reloc:
        rep = (n_reloc + k_don - 1) // k_don
        donors = top_live.repeat(rep)[:n_reloc]
    else:
        donors = top_live

    # Exact binomial opacity & scale preservation matching train/growth.py (expects linear opacity & linear scale)
    counts = torch.ones((n,), device=dev, dtype=torch.long)
    counts.index_add_(0, donors, torch.ones_like(donors, dtype=torch.long))
    donor_counts = counts[donors]
    op_don = torch.sigmoid(field.opacity_logits.data[donors].clamp(-8.0, 8.0))
    sc_don = torch.exp(field.log_scales.data[donors].clamp(-10.0, 4.5))
    new_op_prob, new_sc = compute_binomial_relocation_state(op_don, sc_don, donor_counts)
    new_op_prob = new_op_prob.clamp(1e-4, 1.0 - 1e-4)
    new_op_log = torch.log(new_op_prob / (1.0 - new_op_prob)).clamp(-8.0, 8.0)
    new_ls = torch.log(new_sc.clamp_min(1e-5)).clamp(-10.0, 4.5)
    if is_2dgs:
        new_ls[:, 2] = torch.minimum(new_ls[:, 0], new_ls[:, 1]) - 4.0

    # Tangent-plane jitter so child separates cleanly along surface without lifting into free air
    rot_d = quat_to_rotmat(field.quats.data[donors])
    sc_d = torch.exp(new_ls.clamp(-10.0, 4.5))
    jitter_local = torch.randn((n_reloc, 3), device=dev, dtype=torch.float32) * 0.35
    if is_2dgs:
        jitter_local[:, 2] = 0.0
    else:
        min_ax = new_ls.argmin(dim=-1, keepdim=True)
        jitter_local.scatter_(1, min_ax, 0.0)
    offset_w = torch.einsum("nij,nj->ni", rot_d, jitter_local * sc_d)

    # Update donors & write relocated children into dead slots in-place
    uniq_donors, inv_d = torch.unique(donors, return_inverse=True)
    # Assign one copy of split opacity/scale to unique donors
    first_pos = torch.zeros((uniq_donors.numel(),), device=dev, dtype=torch.long)
    first_pos.scatter_(0, inv_d, torch.arange(n_reloc, device=dev, dtype=torch.long))
    field.opacity_logits.data[uniq_donors] = new_op_log[first_pos]
    field.log_scales.data[uniq_donors] = new_ls[first_pos]

    field.means.data[dead_idx] = field.means.data[donors] + offset_w
    field.quats.data[dead_idx] = field.quats.data[donors]
    field.log_scales.data[dead_idx] = new_ls
    field.opacity_logits.data[dead_idx] = new_op_log
    field.sh_dc.data[dead_idx] = field.sh_dc.data[donors]
    if field.sh_rest.size(1) > 0:
        field.sh_rest.data[dead_idx] = field.sh_rest.data[donors]

    if anchor_state is not None:
        for k_a, v_a in anchor_state.items():
            if torch.is_tensor(v_a) and v_a.size(0) == n:
                v_a[dead_idx] = v_a[donors]

    # Zero optimizer momentum for relocated rows so they adapt cleanly
    for group in opt.param_groups:
        for p in group["params"]:
            st = opt.state.get(p)
            if not st:
                continue
            for sk in ("exp_avg", "exp_avg_sq"):
                buf = st.get(sk)
                if torch.is_tensor(buf) and buf.size(0) == n:
                    buf[dead_idx].zero_()
    return n_reloc


def _finetune_lod_stage(
    field: ExplicitGaussianField,
    *,
    images,
    teacher_targets: dict[int, tuple[Tensor, Tensor]] | None,
    poses_w2c: list[Tensor],
    K_full: Tensor,
    width: int,
    height: int,
    train_views: list[int],
    steps: int,
    ext_val: float,
    prune_ratio_from_full: float,
    surface_mode: str,
    backend: str,
    packed: bool,
    antialiased: bool,
    use_manifold_lock: bool,
    transient_robust: bool,
    seed: int,
    label: str,
) -> dict[str, float]:
    """Fine-tune a pruned ExplicitGaussianField with real multi-view photos (or teacher targets) + manifold lock."""
    dev = field.means.device
    n_g = int(field.num_gaussians)
    if steps <= 0 or n_g == 0 or not train_views:
        return {"steps": 0, "final_loss": 0.0, "recycled": 0}

    is_2dgs = (surface_mode == "2dgs") and _gsplat_available(dev)
    is_ultrares = (width * height) > 4_000_000 and (images is not None)
    profile = compute_auto_profile(
        dev, cfg=JSTP3DGSConfig(), num_views=len(poses_w2c), width=width, height=height, has_gsplat=_gsplat_available(dev)
    )
    configure_torch_backends(profile)

    b_cap = 1 if (is_ultrares or teacher_targets is not None) else (4 if (dev.type == "cuda" and profile.vram_gb >= 16.0) else (2 if dev.type == "cuda" else 1))
    b_views = max(1, min(b_cap, len(train_views)))
    lr_g_scale = min(2.0, math.sqrt(float(b_views))) if b_views >= 2 else 1.0

    # Exact 1:1 native-pixel tile grid for >4MP photos (zero downscaling, mirrors SceneTrainer!)
    native_tiles: list[tuple[int, int, int, int]] | None = None
    if is_ultrares:
        max_tile_px = 5_200_000.0 if (dev.type == "cuda" and profile.vram_gb >= 20.0) else 2_800_000.0
        nx = max(1, int(math.ceil(math.sqrt(float(width * height) / max_tile_px))))
        cw_step = (width + nx - 1) // nx
        ch_step = (height + nx - 1) // nx
        native_tiles = []
        for ty in range(nx):
            y0 = ty * ch_step
            ch = min(ch_step, height - y0)
            if ch <= 0:
                continue
            for tx in range(nx):
                x0 = tx * cw_step
                cw = min(cw_step, width - x0)
                if cw > 0:
                    native_tiles.append((x0, y0, cw, ch))

    with torch.no_grad():
        poses_t = torch.stack([poses_w2c[v].to(dev, dtype=torch.float32) for v in train_views], dim=0)
        cam_cs = -torch.einsum("nji,nj->ni", poses_t[:, :3, :3], poses_t[:, :3, 3])
        ref_center = cam_cs.mean(dim=0) if cam_cs.size(0) >= 1 else field.means.data.median(dim=0).values
        cam_rad = float((cam_cs - ref_center.unsqueeze(0)).norm(dim=-1).median().item()) if cam_cs.size(0) >= 2 else 1.0
        spatial_scale = min(max(1.0, ext_val, 2.0 * cam_rad), max(1.0, 3.0 * ext_val))

    # Radial-aware scale cap: keep foreground splats tight so compact LODs never spawn giant foreground blobs,
    # while allowing distant background/sky-horizon splats to scale proportionally with distance!
    fg_scale_frac = min(0.135, 0.055 * max(1.0, float(prune_ratio_from_full) ** 0.20))
    max_global_scale = min(0.32 * max(1.0, ext_val), max(0.25, 3.0 * fg_scale_frac * max(1.0, ext_val)))
    max_log_scale = min(2.5, math.log(max(0.08, max_global_scale)))
    r_ref_norm = max(ext_val, cam_rad, 1e-3)
    with torch.no_grad():
        r_init = (field.means.data - ref_center.unsqueeze(0)).norm(dim=-1)
        per_g_max_scale = (fg_scale_frac * max(1.0, ext_val) * (r_init / r_ref_norm).clamp_min(1.0)).clamp(
            min=0.04, max=max(0.08, max_global_scale)
        )
        per_g_max_ls = torch.log(per_g_max_scale).unsqueeze(-1)
        field.log_scales.data = torch.minimum(field.log_scales.data, per_g_max_ls).clamp_min(-10.0)

    anchor_state: dict[str, Tensor] | None = None
    if use_manifold_lock and n_g >= 64:
        anchor_state = _build_manifold_anchor_state(
            field.means.data, field.quats.data, field.log_scales.data, cam_cs,
            ext_val=ext_val, prune_ratio_from_full=prune_ratio_from_full, is_2dgs=is_2dgs,
        )
        project_quats_to_tangent_cone(
            field.quats, anchor_state["normals"], anchor_state["max_tilt_rad"], is_specular=anchor_state["is_specular"]
        )

    lr_m0 = 0.00010 * spatial_scale * lr_g_scale
    lr_m1 = 0.000004 * spatial_scale * lr_g_scale
    lr_s0 = (0.014 if is_ultrares else 0.010) * lr_g_scale
    lr_q0 = (0.006 if is_ultrares else 0.004) * lr_g_scale
    lr_o0 = 0.032 * min(1.5, lr_g_scale)
    lr_dc0 = 0.0025 * lr_g_scale
    lr_rest0 = 0.00015 * lr_g_scale

    g_groups = [
        {"name": "means", "params": [field.means], "lr": lr_m0},
        {"name": "scales", "params": [field.log_scales], "lr": lr_s0},
        {"name": "quats", "params": [field.quats], "lr": lr_q0},
        {"name": "opacity", "params": [field.opacity_logits], "lr": lr_o0},
        {"name": "sh_dc", "params": [field.sh_dc], "lr": lr_dc0},
    ]
    if field.sh_rest.size(1) > 0:
        g_groups.append({"name": "sh_rest", "params": [field.sh_rest], "lr": lr_rest0})

    use_sel_adam = False
    if dev.type == "cuda" and _gsplat_available(dev):
        try:
            from gsplat import SelectiveAdam

            opt: torch.optim.Optimizer = SelectiveAdam(g_groups, eps=1e-8, betas=(0.9, 0.999))
            use_sel_adam = True
        except Exception:
            opt = make_adam(g_groups, use_fused=profile.use_fused_adam)
    else:
        opt = make_adam(g_groups, use_fused=False)

    # Lightweight config object for _regularization_terms
    reg_cfg = JSTP3DGSConfig(
        surface_mode=("2dgs" if is_2dgs else "3dgs"),
        needle_reg_weight=0.004,
        needle_aspect_thresh=10.0,
        opacity_reg_weight=0.00025,
        scale_reg_weight=0.0004,
        sh_degree=field.sh_degree,
    )
    op_bin_w = 0.0008 if n_g >= 256 else 0.0
    rc_1 = _field_radial_coeffs(field, 1, dev) if (not is_2dgs) else None
    rc_b = _field_radial_coeffs(field, b_views, dev) if (not is_2dgs) else None

    rng = torch.Generator(device="cpu").manual_seed(int(seed) + 7919)
    grad_acc = torch.zeros((n_g,), device=dev, dtype=torch.float32)
    vis_acc = torch.zeros((n_g,), device=dev, dtype=torch.float32)
    recycle_steps = {int(round(0.40 * steps)), int(round(0.72 * steps))} if (steps >= 80 and n_g >= 256) else set()
    total_recycled = 0
    last_loss = 0.0
    K_dev = K_full.to(dev, dtype=torch.float32)
    zero_exp = torch.zeros((), device=dev, dtype=torch.float32)

    # Strictly-masked per-view Adam state for optional outdoor exposure compensation (zero momentum coasting)
    exp_m_g = torch.zeros_like(field.exp_gain.data)
    exp_v_g = torch.zeros_like(field.exp_gain.data)
    exp_m_b = torch.zeros_like(field.exp_bias.data)
    exp_v_b = torch.zeros_like(field.exp_bias.data)
    exp_t_v = torch.zeros((field.num_views,), device=dev, dtype=torch.long)
    train_views_t = torch.as_tensor(train_views, device=dev, dtype=torch.long) if train_views else None

    # Build deterministic view schedule (for ultrares, group crops per view to keep LRU image cache 100% hot!)
    ultrares_sched: list[tuple[int, int]] | None = None
    if is_ultrares and native_tiles:
        ultrares_sched = []
        n_tiles = len(native_tiles)
        reps_per_view = min(4, n_tiles)
        while len(ultrares_sched) < steps:
            perm_v = torch.randperm(len(train_views), generator=rng).tolist()
            for pi in perm_v:
                vid = train_views[pi]
                t_perm = torch.randperm(n_tiles, generator=rng).tolist()[:reps_per_view]
                for ti in t_perm:
                    ultrares_sched.append((vid, ti))
                    if len(ultrares_sched) >= steps:
                        break
                if len(ultrares_sched) >= steps:
                    break

    for step in range(1, steps + 1):
        frac = float(step - 1) / float(max(1, steps - 1))
        cos_w = 0.5 * (1.0 + math.cos(math.pi * frac))
        for g in opt.param_groups:
            nm = g["name"]
            if nm == "means":
                g["lr"] = lr_m1 + (lr_m0 - lr_m1) * cos_w
            elif nm == "scales":
                g["lr"] = lr_s0 * (0.20 + 0.80 * cos_w)
            elif nm == "quats":
                g["lr"] = lr_q0 * (0.25 + 0.75 * cos_w)
            elif nm == "opacity":
                g["lr"] = lr_o0 * (0.25 + 0.75 * cos_w)
            elif nm == "sh_dc":
                g["lr"] = lr_dc0 * (0.20 + 0.80 * cos_w)
            elif nm == "sh_rest":
                g["lr"] = lr_rest0 * (0.20 + 0.80 * cos_w)

        opt.zero_grad(set_to_none=True)
        if field.use_exposure:
            field.exp_gain.grad = None
            field.exp_bias.grad = None
        vis_step_full: Tensor | None = None
        step_exp_vids: list[int] = []
        step_alpha_mean = 1.0

        if teacher_targets is not None:
            # Image-free Teacher-Student Self-Distillation mode
            vid = train_views[int(torch.randint(0, len(train_views), (1,), generator=rng).item())]
            tgt_rgb_cpu, tgt_d_cpu = teacher_targets[vid]
            tgt = tgt_rgb_cpu.to(dev, dtype=torch.float32)
            tgt_d = tgt_d_cpu.to(dev, dtype=torch.float32)
            th, tw = tgt.shape[0], tgt.shape[1]
            K_t = K_dev.clone()
            K_t[0, 0] *= float(tw) / float(width)
            K_t[0, 2] *= float(tw) / float(width)
            K_t[1, 1] *= float(th) / float(height)
            K_t[1, 2] *= float(th) / float(height)
            T_v = poses_w2c[vid].to(dev, dtype=torch.float32)
            active_idx, m_a, q_a, ls_a, op_a, sh_a = field.render_attributes_for_views(T_v, K_t, tw, th)
            bg_c = torch.full((3,), 0.5, device=dev, dtype=torch.float32)
            out = render_gaussians(
                m_a, q_a, ls_a, op_a, sh_a, T_v, K_t, tw, th,
                sh_degree=field.sh_degree, bg_color=bg_c, need_depth=True,
                backend=backend, surface_mode=("2dgs" if is_2dgs else "3dgs"),
                packed=packed, antialiased=antialiased, expected_depth=True, radial_coeffs=rc_1,
            )
            p_loss = photometric_loss(out.rgb, tgt)
            # Gentle teacher depth anchor prevents floaters even without raw images
            d_valid = (tgt_d > 0.05) & (out.alpha.detach() > 0.35)
            if bool(d_valid.any()):
                pred_d = out.median_depth if (is_2dgs and out.median_depth is not None) else out.depth
                d_err = (pred_d[d_valid] - tgt_d[d_valid]).abs() / tgt_d[d_valid].clamp_min(0.1)
                d_loss = 0.04 * d_err.clamp(max=0.5).mean()
            else:
                d_loss = zero_exp
            vis_l = out.visible_mask
            loss = _regularization_terms(
                reg_cfg, field, ls_a, op_a, p_loss, max(1.0, ext_val),
                exp_reg=zero_exp, vis_mask=vis_l, sh_coeffs=sh_a,
            ) + d_loss
            if op_bin_w > 0.0:
                loss = loss + opacity_binary_sharpness_loss(op_a, vis_mask=vis_l, weight=op_bin_w)
            if active_idx is not None:
                vis_step_full = torch.zeros((n_g,), device=dev, dtype=torch.bool)
                vis_step_full[active_idx] = vis_l
            else:
                vis_step_full = vis_l
        elif b_views >= 2 and not is_ultrares:
            pick = torch.randint(0, len(train_views), (b_views,), generator=rng).tolist()
            vids = [train_views[i] for i in pick]
            tgt_b = images.sample_rgb_batch(vids, "full", dev)
            th, tw = tgt_b.shape[1], tgt_b.shape[2]
            T_b = torch.stack([poses_w2c[v].to(dev, dtype=torch.float32) for v in vids], dim=0)
            active_idx, m_a, q_a, ls_a, op_a, sh_a = field.render_attributes_for_views(T_b, K_dev, tw, th)
            bg_b = torch.full((b_views, 3), 0.12 + 0.76 * float(torch.rand(1, generator=rng).item()), device=dev, dtype=torch.float32)
            out_b = render_gaussians_batch(
                m_a, q_a, ls_a, op_a, sh_a, T_b, K_dev, tw, th,
                sh_degree=field.sh_degree, bg_color=bg_b, need_depth=False,
                backend=backend, surface_mode=("2dgs" if is_2dgs else "3dgs"),
                packed=packed, antialiased=antialiased, radial_coeffs=rc_b,
            )
            pred_b = field.apply_views_exposure(out_b.rgb, vids)
            step_exp_vids = list(vids)
            step_alpha_mean = float(out_b.alpha.detach().mean().item())
            w_rob = _transient_occluder_weights(pred_b, tgt_b, out_b.alpha) if transient_robust else None
            valid_b = images.get_valid_mask(tw, th, device=dev) if hasattr(images, "get_valid_mask") else None
            if valid_b is not None:
                vb_f = valid_b.float().unsqueeze(0).expand(b_views, th, tw)
                w_rob = vb_f if w_rob is None else (w_rob * vb_f)
            p_loss = photometric_loss_batch(pred_b, tgt_b, weight_bhw=w_rob, reduction="mean")
            if field.use_exposure:
                v_t = torch.as_tensor(vids, device=dev, dtype=torch.long)
                exp_reg_s = 0.005 * ((field.exp_gain[v_t] - 1.0).square().mean() + field.exp_bias[v_t].square().mean())
            else:
                exp_reg_s = zero_exp
            vis_l = out_b.visible_mask.any(dim=0)
            loss = _regularization_terms(
                reg_cfg, field, ls_a, op_a, p_loss, max(1.0, ext_val),
                exp_reg=exp_reg_s, vis_mask=vis_l, sh_coeffs=sh_a,
            )
            if op_bin_w > 0.0:
                loss = loss + opacity_binary_sharpness_loss(op_a, vis_mask=vis_l, weight=op_bin_w)
            if active_idx is not None:
                vis_step_full = torch.zeros((n_g,), device=dev, dtype=torch.bool)
                vis_step_full[active_idx] = vis_l
            else:
                vis_step_full = vis_l
        else:
            crop_box: tuple[int, int, int, int] | None = None
            if ultrares_sched is not None and native_tiles:
                vid, ti = ultrares_sched[step - 1]
                crop_box = native_tiles[ti]
                x0, y0, cw, ch = crop_box
                tgt = images.get_rgb_crop(vid, x0, y0, cw, ch, dev)
                th, tw = tgt.shape[0], tgt.shape[1]
                K_s = K_dev.clone()
                K_s[0, 2] -= float(x0)
                K_s[1, 2] -= float(y0)
            else:
                vid = train_views[int(torch.randint(0, len(train_views), (1,), generator=rng).item())]
                tgt = images.get_rgb(vid, "full", dev)
                th, tw = tgt.shape[0], tgt.shape[1]
                K_s = K_dev
            T_v = poses_w2c[vid].to(dev, dtype=torch.float32)
            active_idx, m_a, q_a, ls_a, op_a, sh_a = field.render_attributes_for_views(T_v, K_s, tw, th)
            bg_c = torch.full((3,), 0.12 + 0.76 * float(torch.rand(1, generator=rng).item()), device=dev, dtype=torch.float32)
            out = render_gaussians(
                m_a, q_a, ls_a, op_a, sh_a, T_v, K_s, tw, th,
                sh_degree=field.sh_degree, bg_color=bg_c, need_depth=False,
                backend=backend, surface_mode=("2dgs" if is_2dgs else "3dgs"),
                packed=packed, antialiased=antialiased, radial_coeffs=rc_1,
            )
            pred = field.apply_view_exposure(out.rgb, vid)
            step_exp_vids = [vid]
            step_alpha_mean = float(out.alpha.detach().mean().item())
            w_rob = _transient_occluder_weights(pred, tgt, out.alpha) if transient_robust else None
            valid_b = images.get_valid_mask(tw, th, crop_box=crop_box, device=dev) if hasattr(images, "get_valid_mask") else None
            if valid_b is not None:
                w_rob = valid_b.float() if w_rob is None else (w_rob * valid_b.float())
            p_loss = photometric_loss(pred, tgt, weight_hw=w_rob)
            exp_reg_s = (
                0.005 * ((field.exp_gain[vid] - 1.0).square().mean() + field.exp_bias[vid].square().mean())
                if field.use_exposure
                else zero_exp
            )
            vis_l = out.visible_mask
            loss = _regularization_terms(
                reg_cfg, field, ls_a, op_a, p_loss, max(1.0, ext_val),
                exp_reg=exp_reg_s, vis_mask=vis_l, sh_coeffs=sh_a,
            )
            if op_bin_w > 0.0:
                loss = loss + opacity_binary_sharpness_loss(op_a, vis_mask=vis_l, weight=op_bin_w)
            if active_idx is not None:
                vis_step_full = torch.zeros((n_g,), device=dev, dtype=torch.bool)
                vis_step_full[active_idx] = vis_l
            else:
                vis_step_full = vis_l

        loss.backward()
        last_loss = float(loss.detach().item())

        with torch.no_grad():
            if field.means.grad is not None and vis_step_full is not None:
                mg = field.means.grad.detach().norm(dim=-1)
                mg = torch.where(torch.isfinite(mg) & vis_step_full, mg, torch.zeros_like(mg))
                grad_acc.add_(mg)
                vis_acc.add_(vis_step_full.float())

        if use_sel_adam and vis_step_full is not None:
            if n_g < 1_000_000:
                torch.nn.utils.clip_grad_norm_(field.per_gaussian_parameters(), 10.0)
            opt.step(visibility=vis_step_full)
        else:
            torch.nn.utils.clip_grad_norm_(field.per_gaussian_parameters(), 10.0)
            opt.step()

        with torch.no_grad():
            if (
                field.use_exposure
                and step_exp_vids
                and step_alpha_mean >= 0.65
                and field.exp_gain.grad is not None
                and field.exp_bias.grad is not None
            ):
                ev_idx = torch.as_tensor(sorted(set(step_exp_vids)), device=dev, dtype=torch.long)
                gg = field.exp_gain.grad[ev_idx].clamp(-0.5, 0.5)
                gb = field.exp_bias.grad[ev_idx].clamp(-0.5, 0.5)
                exp_t_v[ev_idx] += 1
                tv_f = exp_t_v[ev_idx].float().unsqueeze(-1)
                b1, b2 = 0.85, 0.99
                exp_m_g[ev_idx] = b1 * exp_m_g[ev_idx] + (1.0 - b1) * gg
                exp_v_g[ev_idx] = b2 * exp_v_g[ev_idx] + (1.0 - b2) * (gg * gg)
                exp_m_b[ev_idx] = b1 * exp_m_b[ev_idx] + (1.0 - b1) * gb
                exp_v_b[ev_idx] = b2 * exp_v_b[ev_idx] + (1.0 - b2) * (gb * gb)
                bc1 = (1.0 - b1 ** tv_f).clamp_min(1e-4)
                bc2 = (1.0 - b2 ** tv_f).clamp_min(1e-4)
                exp_lr = 0.004 * (0.25 + 0.75 * cos_w)
                dg = exp_lr * (exp_m_g[ev_idx] / bc1) / (torch.sqrt(exp_v_g[ev_idx] / bc2) + 1e-6)
                db = exp_lr * (exp_m_b[ev_idx] / bc1) / (torch.sqrt(exp_v_b[ev_idx] / bc2) + 1e-6)
                field.exp_gain.data[ev_idx] = (field.exp_gain.data[ev_idx] - dg).clamp(0.72, 1.38)
                field.exp_bias.data[ev_idx] = (field.exp_bias.data[ev_idx] - db).clamp(-0.18, 0.18)
                if step % 20 == 0 and train_views_t is not None:
                    seen_e = train_views_t[exp_t_v[train_views_t] > 0]
                    if seen_e.numel() >= 4:
                        g_m = field.exp_gain.data[seen_e].mean(dim=0, keepdim=True).clamp(0.75, 1.35)
                        b_m = field.exp_bias.data[seen_e].mean(dim=0, keepdim=True)
                        field.exp_gain.data[seen_e] = (field.exp_gain.data[seen_e] / g_m).clamp(0.72, 1.38)
                        field.exp_bias.data[seen_e] = (field.exp_bias.data[seen_e] - b_m).clamp(-0.18, 0.18)

            if is_2dgs:
                field.log_scales.data[:, :2] = torch.minimum(field.log_scales.data[:, :2], per_g_max_ls).clamp_min(-10.0)
                field.log_scales.data[:, 2] = torch.minimum(field.log_scales.data[:, 0], field.log_scales.data[:, 1]) - 4.0
            else:
                field.log_scales.data = torch.minimum(field.log_scales.data, per_g_max_ls).clamp_min(-10.0)
            field.opacity_logits.data.clamp_(-8.0, 8.0)

            if anchor_state is not None:
                eff_act = vis_step_full if (use_sel_adam and vis_step_full is not None and step % 40 != 0 and step < steps) else None
                enforce_surface_manifold_constraints(
                    field.means, field.quats, field.log_scales, anchor_state,
                    is_2dgs=is_2dgs, tangent_mult=24.0, active_mask=eff_act,
                )

        if step in recycle_steps:
            avg_g = grad_acc / vis_acc.clamp_min(1.0)
            rec = _recycle_dead_splats_in_place(
                field, opt, avg_g, anchor_state, is_2dgs=is_2dgs,
                max_donor_scale=float(fg_scale_frac * max(1.0, ext_val) * 0.85),
            )
            total_recycled += rec
            grad_acc.zero_()
            vis_acc.zero_()
            with torch.no_grad():
                r_cur = (field.means.data - ref_center.unsqueeze(0)).norm(dim=-1)
                per_g_max_ls = torch.log(
                    (fg_scale_frac * max(1.0, ext_val) * (r_cur / r_ref_norm).clamp_min(1.0)).clamp(
                        min=0.04, max=max(0.08, max_global_scale)
                    )
                ).unsqueeze(-1)

    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return {"steps": int(steps), "final_loss": round(last_loss, 5), "recycled": int(total_recycled)}


@torch.no_grad()
def _evaluate_field_psnr(
    field: ExplicitGaussianField,
    images,
    poses_w2c: list[Tensor],
    K_full: Tensor,
    width: int,
    height: int,
    eval_views: list[int],
    *,
    surface_mode: str,
    backend: str,
    packed: bool,
    antialiased: bool,
    capture_views: list[int] | None = None,
    thumb_max_width: int = 640,
) -> tuple[float | None, float, dict[int, Tensor]]:
    """Evaluate exact mean PSNR and alpha on `eval_views`, optionally capturing RGB thumbnails for comparison grid."""
    if not eval_views or images is None:
        return None, 0.0, {}
    dev = field.means.device
    K_dev = K_full.to(dev, dtype=torch.float32)
    is_2dgs = (surface_mode == "2dgs") and _gsplat_available(dev)
    rc_1 = _field_radial_coeffs(field, 1, dev) if (not is_2dgs) else None
    cap_set = set(capture_views or [])
    captured: dict[int, Tensor] = {}
    psnrs: list[float] = []
    alphas: list[float] = []

    means, quats, ls, op, sh = field.render_attributes()
    use_tiled = (width * height) > 4_000_000
    for vid in eval_views:
        tgt = images.get_rgb(vid, "full", dev if not use_tiled else torch.device("cpu"))
        T_v = poses_w2c[vid].to(dev, dtype=torch.float32)
        bg = tgt.mean(dim=(0, 1)).to(dev, dtype=torch.float32)
        if use_tiled:
            pred_c, alpha_c = render_gaussians_tiled(
                means, quats, ls, op, sh, T_v, K_dev, width, height,
                sh_degree=field.sh_degree, bg_color=bg, backend=backend,
                surface_mode=("2dgs" if is_2dgs else "3dgs"), packed=packed,
                antialiased=antialiased, max_tile_edge=2048,
                radial_coeffs=rc_1,
            )
            pred_eval = pred_c.cpu()
            if field.use_exposure:
                g_e = field.exp_gain[vid].detach().cpu().clamp(0.5, 1.8).view(1, 1, 3)
                b_e = field.exp_bias[vid].detach().cpu().clamp(-0.35, 0.35).view(1, 1, 3)
                pred_eval = (pred_eval * g_e + b_e).clamp(0.0, 1.0)
            tgt_eval = tgt.cpu()
            alpha_m = float(alpha_c.mean().item())
        else:
            out = render_gaussians(
                means, quats, ls, op, sh, T_v, K_dev, width, height,
                sh_degree=field.sh_degree, bg_color=bg, need_depth=False,
                backend=backend, surface_mode=("2dgs" if is_2dgs else "3dgs"),
                packed=packed, antialiased=antialiased, radial_coeffs=rc_1,
            )
            pred_eval = field.apply_view_exposure(out.rgb, vid)
            tgt_eval = tgt
            alpha_m = float(out.alpha.mean().item())
        psnrs.append(float(psnr_from_rgb(pred_eval, tgt_eval)))
        alphas.append(alpha_m)
        if vid in cap_set:
            im = pred_eval.detach().cpu().clamp(0.0, 1.0)
            if thumb_max_width > 0 and im.size(1) > thumb_max_width:
                tw = int(thumb_max_width)
                th = max(16, int(round(im.size(0) * (float(tw) / float(im.size(1))))))
                im = F.interpolate(im.permute(2, 0, 1).unsqueeze(0), size=(th, tw), mode="area")[0].permute(1, 2, 0)
            captured[vid] = im
    mean_p = round(sum(psnrs) / float(len(psnrs)), 2) if psnrs else None
    mean_a = round(sum(alphas) / float(len(alphas)), 4) if alphas else 0.0
    return mean_p, mean_a, captured


@torch.no_grad()
def _evaluate_teacher_psnr(
    field: ExplicitGaussianField,
    teacher_targets: dict[int, tuple[Tensor, Tensor]],
    poses_w2c: list[Tensor],
    K_full: Tensor,
    width: int,
    height: int,
    eval_views: list[int],
    *,
    surface_mode: str,
    backend: str,
    packed: bool,
    antialiased: bool,
    capture_views: list[int] | None = None,
) -> tuple[float | None, float, dict[int, Tensor]]:
    """Evaluate student fidelity against teacher renders when raw images are omitted."""
    if not eval_views or not teacher_targets:
        return None, 0.0, {}
    dev = field.means.device
    K_dev = K_full.to(dev, dtype=torch.float32)
    is_2dgs = (surface_mode == "2dgs") and _gsplat_available(dev)
    rc_1 = _field_radial_coeffs(field, 1, dev) if (not is_2dgs) else None
    bg = torch.full((3,), 0.5, device=dev, dtype=torch.float32)
    cap_set = set(capture_views or [])
    captured: dict[int, Tensor] = {}
    psnrs: list[float] = []
    alphas: list[float] = []
    means, quats, ls, op, sh = field.render_attributes()
    for vid in eval_views:
        pair = teacher_targets.get(vid)
        if pair is None:
            continue
        tgt = pair[0].to(dev, dtype=torch.float32)
        th, tw = tgt.shape[0], tgt.shape[1]
        K_t = K_dev.clone()
        K_t[0, 0] *= float(tw) / float(width)
        K_t[0, 2] *= float(tw) / float(width)
        K_t[1, 1] *= float(th) / float(height)
        K_t[1, 2] *= float(th) / float(height)
        T_v = poses_w2c[vid].to(dev, dtype=torch.float32)
        out = render_gaussians(
            means, quats, ls, op, sh, T_v, K_t, tw, th,
            sh_degree=field.sh_degree, bg_color=bg, need_depth=False,
            backend=backend, surface_mode=("2dgs" if is_2dgs else "3dgs"),
            packed=packed, antialiased=antialiased, radial_coeffs=rc_1,
        )
        psnrs.append(float(psnr_from_rgb(out.rgb, tgt)))
        alphas.append(float(out.alpha.mean().item()))
        if vid in cap_set:
            captured[vid] = out.rgb.detach().cpu().clamp(0.0, 1.0)
    mean_p = round(sum(psnrs) / float(len(psnrs)), 2) if psnrs else None
    mean_a = round(sum(alphas) / float(len(alphas)), 4) if alphas else 0.0
    return mean_p, mean_a, captured


@torch.no_grad()
def _build_teacher_targets(
    means: Tensor,
    quats: Tensor,
    log_scales: Tensor,
    opacity_logits: Tensor,
    sh_dc: Tensor,
    sh_rest_cpu: Tensor,
    poses_w2c: list[Tensor],
    K_full: Tensor,
    width: int,
    height: int,
    target_views: list[int],
    *,
    src_sh_deg: int,
    surface_mode: str,
    backend: str,
    packed: bool,
    antialiased: bool,
    max_side: int = 800,
) -> dict[int, tuple[Tensor, Tensor]]:
    """Render high-density teacher RGB+Depth targets onto CPU for image-free LOD self-distillation."""
    dev = means.device
    n = int(means.size(0))
    sc = min(1.0, float(max_side) / float(max(1, width, height)))
    tw = max(32, int(round(width * sc)))
    th = max(32, int(round(height * sc)))
    K_t = K_full.detach().to(dev, dtype=torch.float32).clone()
    K_t[0, 0] *= float(tw) / float(width)
    K_t[0, 2] *= float(tw) / float(width)
    K_t[1, 1] *= float(th) / float(height)
    K_t[1, 2] *= float(th) / float(height)
    bg = torch.full((3,), 0.5, device=dev, dtype=torch.float32)

    # Use full SH when cloud fits VRAM comfortably, else SH0+SH1 for huge >4.5M clouds
    if n <= 4_500_000 and sh_rest_cpu.numel() > 0:
        sh_all = torch.cat((sh_dc, sh_rest_cpu.to(dev)), dim=1)
        deg_use = src_sh_deg
    else:
        sh_all = sh_dc
        deg_use = 0

    targets: dict[int, tuple[Tensor, Tensor]] = {}
    is_2dgs = (surface_mode == "2dgs") and _gsplat_available(dev)
    for vid in target_views:
        T_v = poses_w2c[vid].to(dev, dtype=torch.float32)
        out = render_gaussians(
            means, quats, log_scales, opacity_logits, sh_all, T_v, K_t, tw, th,
            sh_degree=deg_use, bg_color=bg, need_depth=True,
            backend=backend, surface_mode=("2dgs" if is_2dgs else "3dgs"),
            packed=packed, antialiased=antialiased, expected_depth=True,
        )
        d_map = out.median_depth if (is_2dgs and out.median_depth is not None) else out.depth
        targets[vid] = (out.rgb.detach().clamp(0.0, 1.0).cpu(), d_map.detach().cpu())
    del sh_all
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return targets


def _save_lod_comparison_grid(
    out_path: Path,
    col_labels: list[str],
    rows_per_col: list[list[Tensor]],
) -> Path | None:
    """Save horizontal-per-LOD comparison grid [GT | Full | LOD1 | LOD2 | ...] with clean headers."""
    if not col_labels or not rows_per_col or not rows_per_col[0]:
        return None
    n_cols = len(col_labels)
    n_rows = len(rows_per_col[0])
    h0, w0, _ = rows_per_col[0][0].shape
    hdr_h = 28
    canvas = Image.new("RGB", (w0 * n_cols, hdr_h + h0 * n_rows), (18, 18, 22))
    draw = ImageDraw.Draw(canvas)
    for ci, lbl in enumerate(col_labels):
        draw.text((ci * w0 + 8, 6), lbl, fill=(240, 244, 248))
        for ri in range(n_rows):
            img_t = rows_per_col[ci][ri]
            if img_t.shape[0] != h0 or img_t.shape[1] != w0:
                img_t = F.interpolate(img_t.permute(2, 0, 1).unsqueeze(0), size=(h0, w0), mode="area")[0].permute(1, 2, 0)
            u8 = (img_t.clamp(0.0, 1.0).numpy() * 255.0).round().astype(np.uint8)
            canvas.paste(Image.fromarray(u8), (ci * w0, hdr_h + ri * h0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return out_path


def _sanitize_and_save_native_ply(
    field: ExplicitGaussianField,
    dst_ply: Path,
    *,
    target_sh_degree: int,
    surface_mode: str,
) -> dict:
    """Export strictly clean, finite, standard native binary 3DGS .ply at exact `target_sh_degree`."""
    baked = field.bake_to_standard_gaussians()
    means = baked["means"].cpu()
    quats = baked["quats"].cpu()
    ls = baked["log_scales"].cpu()
    op = baked["opacity_logits"].cpu()
    sh_dc = baked["sh_dc"].cpu()
    sh_rest = baked["sh_rest"].cpu()

    fin = (
        torch.isfinite(means).all(dim=-1)
        & torch.isfinite(quats).all(dim=-1)
        & torch.isfinite(ls).all(dim=-1)
        & torch.isfinite(op).all(dim=-1)
        & torch.isfinite(sh_dc.reshape(means.size(0), -1)).all(dim=-1)
    )
    if sh_rest.numel() > 0:
        fin &= torch.isfinite(sh_rest.reshape(means.size(0), -1)).all(dim=-1)

    if not bool(fin.all()):
        means, quats, ls, op, sh_dc = means[fin], quats[fin], ls[fin], op[fin], sh_dc[fin]
        if sh_rest.size(0) == fin.size(0):
            sh_rest = sh_rest[fin]

    # WebGL/SuperSplat-safe thickness floor for 2DGS surfels matching clean_and_orient_ply_for_export
    if str(surface_mode).lower() == "2dgs" and ls.size(0) > 0:
        min_s01 = torch.minimum(ls[:, 0], ls[:, 1])
        ls = ls.clone()
        ls[:, 2] = torch.maximum(ls[:, 2], min_s01 - 2.302585)

    k_need = max(0, sh_coeff_count(target_sh_degree) - 1)
    if k_need == 0:
        sh_rest_out = torch.zeros((means.size(0), 0, 3), dtype=torch.float32)
    elif sh_rest.size(1) >= k_need:
        sh_rest_out = sh_rest[:, :k_need, :].contiguous()
    else:
        pad = torch.zeros((means.size(0), k_need - sh_rest.size(1), 3), dtype=torch.float32)
        sh_rest_out = torch.cat((sh_rest, pad), dim=1).contiguous()

    save_standard_ply(
        dst_ply,
        {
            "means": means,
            "quats": quats,
            "log_scales": ls,
            "opacity_logits": op,
            "sh_dc": sh_dc,
            "sh_rest": sh_rest_out,
        },
    )
    op_prob = torch.sigmoid(op.reshape(-1))
    dead_pct = round(100.0 * float((op_prob < 0.02).float().mean().item()), 2) if op_prob.numel() > 0 else 0.0
    return {
        "ply": str(dst_ply.resolve()),
        "num_gaussians": int(means.size(0)),
        "sh_degree": int(target_sh_degree),
        "file_mb": round(dst_ply.stat().st_size / (1024.0 * 1024.0), 3),
        "dead_frac_lt_0_02_pct": dead_pct,
        "mean_opacity": round(float(op_prob.mean().item()), 4) if op_prob.numel() > 0 else 0.0,
    }


def export_trained_ply_lods(
    ply_path: str | Path,
    transforms_path: str | Path,
    out_dir: str | Path,
    *,
    images_dir: str | Path | None = None,
    images_store=None,
    levels: str = "auto",
    steps: int = 0,
    sh_degree_override: int | None = None,
    surface_mode: str = "3dgs",
    device: str = "auto",
    backend: str = "auto",
    holdout_every: int = 0,
    holdout_offset: int = 0,
    use_manifold_lock: bool = True,
    transient_robust: bool = False,
    use_exposure: bool = False,
    seed: int = 42,
) -> dict:
    """Export a progressive multi-level precision pyramid of TRAINED native standard 3DGS .ply files.

    Each LOD level is produced via exact rendering-driven importance scoring, anti-hole spatial-coverage pruning,
    tangent-plane scale dilation, progressive sub-stage cascade, and multi-view fine-tuning (on real photos when
    `images_dir` or `images_store` is provided, else via Teacher-Student self-distillation from `ply_path`).
    """
    t0 = perf_counter()
    ply_p = Path(ply_path).resolve()
    tf_p = Path(transforms_path).resolve()
    out_p = Path(out_dir).resolve()
    out_p.mkdir(parents=True, exist_ok=True)
    if not ply_p.is_file():
        raise FileNotFoundError(f"Input PLY not found: {ply_p}")
    if not tf_p.is_file():
        raise FileNotFoundError(f"transforms.json not found: {tf_p}")

    dev = _resolve_device(device)
    tf = json.loads(tf_p.read_text(encoding="utf-8"))
    frames = [fr for fr in (tf.get("frames") or []) if fr.get("admitted", True) and "transform_matrix" in fr]
    if len(frames) < 2:
        raise ValueError(f"transforms.json must contain at least 2 admitted frames, got {len(frames)}")

    width = int(tf.get("w") or 0)
    height = int(tf.get("h") or 0)
    fl_x = float(tf.get("fl_x") or (1.2 * max(width, 1)))
    fl_y = float(tf.get("fl_y") or fl_x)
    cx = float(tf.get("cx") or (0.5 * width))
    cy = float(tf.get("cy") or (0.5 * height))
    k1 = float(tf.get("k1") or 0.0)
    k2 = float(tf.get("k2") or 0.0)
    u_k1 = float(tf.get("undistorted_from_k1") or 0.0)
    u_k2 = float(tf.get("undistorted_from_k2") or 0.0)

    # Build dense pose array indexed by view_index (falling back to compact 0..M-1 if needed)
    max_vid = max(int(fr.get("view_index", i)) for i, fr in enumerate(frames))
    owns_images = False
    images = images_store
    if images is None and images_dir is not None:
        img_root = Path(images_dir)
        if not img_root.is_dir():
            raise FileNotFoundError(f"Images directory not found: {img_root}")
        images = load_image_set(
            img_root, width=width, height=height, device=dev, streaming=True, cache_ram_mb=2048
        )
        owns_images = True
        if abs(u_k1) + abs(u_k2) > 1e-6 and hasattr(images, "set_radial_undistort"):
            images.set_radial_undistort(fl_x, fl_y, cx, cy, u_k1, u_k2)
        if dev.type == "cuda" and (width * height) <= 4_000_000 and hasattr(images, "warm_gpu_cache"):
            prof_d = compute_auto_profile(
                dev, cfg=JSTP3DGSConfig(), num_views=len(images), width=width, height=height, has_gsplat=_gsplat_available(dev)
            )
            if prof_d.gpu_image_cache_mb > 0:
                images.warm_gpu_cache(prof_d.gpu_image_cache_mb, io_workers=prof_d.io_workers)

    if images is not None and (width <= 0 or height <= 0):
        width, height = int(images.width), int(images.height)
    K_full = torch.tensor([[fl_x, 0.0, cx], [0.0, fl_y, cy], [0.0, 0.0, 1.0]], dtype=torch.float32)

    # Map frames to valid image indices (match by file_path name if image count differs, else view_index)
    num_views = len(images) if images is not None else (max_vid + 1)
    name_to_idx = {images.get_meta(i).name: i for i in range(len(images))} if images is not None else {}
    poses_w2c: list[Tensor] = [torch.eye(4, dtype=torch.float32) for _ in range(num_views)]
    admitted_views: list[int] = []
    for i, fr in enumerate(frames):
        vid = int(fr.get("view_index", i))
        fp = str(fr.get("file_path", ""))
        if images is not None:
            fp_base = Path(fp).name if fp else ""
            if fp and fp in name_to_idx:
                vid = name_to_idx[fp]
            elif fp_base and fp_base in name_to_idx:
                vid = name_to_idx[fp_base]
            elif vid < 0 or vid >= len(images):
                continue
        poses_w2c[vid] = _c2w_to_w2c(fr["transform_matrix"], torch.device("cpu"))
        admitted_views.append(vid)
    admitted_views = sorted(set(admitted_views))
    if len(admitted_views) < 2:
        raise ValueError("Fewer than 2 matched views between transforms.json and images")

    # Honest holdout split: held-out views are NEVER used for importance scoring or LOD fine-tuning!
    h_ev = int(holdout_every or 0)
    if h_ev > 0 and len(admitted_views) >= 4:
        h_off = int(holdout_offset) % h_ev
        train_views = [v for v in admitted_views if (v % h_ev) != h_off]
        heldout_views = [v for v in admitted_views if (v % h_ev) == h_off]
        if not train_views:
            train_views, heldout_views = list(admitted_views), []
    else:
        train_views, heldout_views = list(admitted_views), []

    # Load full source native PLY (sh_rest stays in CPU RAM -> safe up to 20M Gaussians on 24GB GPU!)
    means, quats, log_scales, op_logits, sh_dc, sh_rest_cpu, src_sh_deg, sh_rest_norm = _load_ply_sh0_and_cpu_rest(ply_p, dev)
    n_full = int(means.size(0))
    src_mb = round(ply_p.stat().st_size / (1024.0 * 1024.0), 3)
    is_ultrares = (width * height) > 4_000_000 and (images is not None)

    specs = parse_lod_specs(
        levels,
        n_full,
        src_sh_degree=src_sh_deg,
        sh_degree_override=sh_degree_override,
        steps_override=steps,
        is_cuda=(dev.type == "cuda"),
        is_ultrares=is_ultrares,
    )
    if not specs:
        raise ValueError(
            f"No valid LOD tiers smaller than input Gaussian count ({n_full:,}) for levels={levels!r}"
        )

    with torch.no_grad():
        m_sub = means[:: max(1, n_full // 65536)].float()
        m_med = m_sub.median(dim=0).values
        ext_val = max(0.5, float((m_sub - m_med.unsqueeze(0)).norm(dim=-1).median().item()))
        if dev.type == "cuda":
            try:
                cuda_idx = dev.index if dev.index is not None else torch.cuda.current_device()
                free_b, _ = torch.cuda.mem_get_info(cuda_idx)
                # ~350 bytes/Gaussian for SelectiveAdam + SH3 + buffers -> safe cap leaving >=4GB headroom
                vram_cap_n = max(250_000, min(3_500_000, int((max(0, free_b - 4_000_000_000)) // 1800)))
            except Exception:
                vram_cap_n = 2_000_000
        else:
            vram_cap_n = 500_000

    # Prepare comparison views & optional full-model baseline metrics
    eval_tr = _sample_strided(train_views, 8 if is_ultrares else 16)
    eval_ho = _sample_strided(heldout_views, 8 if is_ultrares else 16) if heldout_views else []
    grid_views = _sample_strided(eval_ho if eval_ho else eval_tr, 4)
    col_labels: list[str] = []
    grid_cols: list[list[Tensor]] = []
    thumb_w = 512 if is_ultrares else 480

    if images is not None and grid_views:
        gt_thumbs: list[Tensor] = []
        for gv in grid_views:
            im = images.get_rgb(gv, "full", torch.device("cpu")).clamp(0.0, 1.0)
            if im.size(1) > thumb_w:
                th = max(16, int(round(im.size(0) * (float(thumb_w) / float(im.size(1))))))
                im = F.interpolate(im.permute(2, 0, 1).unsqueeze(0), size=(th, thumb_w), mode="area")[0].permute(1, 2, 0)
            gt_thumbs.append(im)
        col_labels.append("Ground Truth")
        grid_cols.append(gt_thumbs)

    # Evaluate full source PLY baseline on the exact same eval views (only if fits VRAM cleanly)
    full_train_psnr: float | None = None
    full_heldout_psnr: float | None = None
    if images is not None and n_full <= 4_500_000:
        with torch.no_grad():
            full_field = ExplicitGaussianField(
                means, quats, log_scales, op_logits, sh_dc,
                num_views=num_views, init_focal=fl_x, sh_degree=src_sh_deg,
                use_exposure=False, k1=k1, k2=k2, sh_rest=sh_rest_cpu.to(dev),
            ).to(dev)
            full_train_psnr, _, cap_tr = _evaluate_field_psnr(
                full_field, images, poses_w2c, K_full, width, height, eval_tr,
                surface_mode=surface_mode, backend=backend, packed=True, antialiased=True,
                capture_views=(grid_views if not eval_ho else None), thumb_max_width=thumb_w,
            )
            cap_ho: dict[int, Tensor] = {}
            if eval_ho:
                full_heldout_psnr, _, cap_ho = _evaluate_field_psnr(
                    full_field, images, poses_w2c, K_full, width, height, eval_ho,
                    surface_mode=surface_mode, backend=backend, packed=True, antialiased=True,
                    capture_views=grid_views, thumb_max_width=thumb_w,
                )
            cap_full = cap_ho if eval_ho else cap_tr
            if grid_views and all(gv in cap_full for gv in grid_views):
                p_str = f"{full_heldout_psnr:.2f}dB" if full_heldout_psnr is not None else (f"{full_train_psnr:.2f}dB" if full_train_psnr is not None else "")
                col_labels.append(f"Full {n_full // 1000}k ({src_mb:.0f}MB) {p_str}")
                grid_cols.append([cap_full[gv] for gv in grid_views])
            del full_field
            if dev.type == "cuda":
                torch.cuda.empty_cache()

    # Optional image-free teacher self-distillation targets
    teacher_targets: dict[int, tuple[Tensor, Tensor]] | None = None
    if images is None:
        distill_views = _sample_strided(train_views, min(48, len(train_views)))
        print(
            f"[LOD Export] No --images provided -> rendering {len(distill_views)} teacher RGB+Depth views for self-distillation",
            flush=True,
        )
        teacher_targets = _build_teacher_targets(
            means, quats, log_scales, op_logits, sh_dc, sh_rest_cpu,
            poses_w2c, K_full, width, height, distill_views,
            src_sh_deg=src_sh_deg, surface_mode=surface_mode, backend=backend, packed=True, antialiased=True,
        )
        train_views = distill_views
        eval_tr = _sample_strided(distill_views, 12)
        grid_views = _sample_strided(distill_views, 4)
        if grid_views:
            col_labels.append(f"Teacher Full {n_full // 1000}k ({src_mb:.0f}MB)")
            grid_cols.append([teacher_targets[gv][0] for gv in grid_views])

    print(
        f"[LOD Export] Source: {ply_p.name} ({n_full:,} Gaussians, SH{src_sh_deg}, {src_mb:.1f} MB) -> "
        + ", ".join(f"{sp.name}={sp.target_gaussians:,}(SH{sp.sh_degree})" for sp in specs),
        flush=True,
    )

    rc_score = None
    if abs(k1) + abs(k2) > 1e-8 and surface_mode != "2dgs":
        rc_score = torch.zeros((1, 6), device=dev, dtype=torch.float32)
        rc_score[0, 0] = k1
        rc_score[0, 1] = k2

    # Progressive Fine -> Coarse Cascade!
    cur_means = means
    cur_quats = quats
    cur_ls = log_scales
    cur_op = op_logits
    cur_dc = sh_dc
    cur_rest_cpu = sh_rest_cpu
    cur_rest_norm = sh_rest_norm
    cur_sh_deg = src_sh_deg
    is_2dgs = (surface_mode == "2dgs") and _gsplat_available(dev)

    tier_reports: list[dict] = []
    try:
        for sp in specs:
            t_lv = perf_counter()
            cur_n = int(cur_means.size(0))
            hops = _compute_progressive_schedule(cur_n, sp.target_gaussians, max_ratio_per_hop=3.5, vram_cap_n=vram_cap_n)
            field_lv: ExplicitGaussianField | None = None
            ft_info: dict[str, float] = {"steps": 0, "final_loss": 0.0, "recycled": 0}

            for hop_i, hop_target in enumerate(hops):
                is_final_hop = (hop_i == len(hops) - 1)
                hop_sh = sp.sh_degree if is_final_hop else min(cur_sh_deg, max(sp.sh_degree, 1))
                hop_steps = sp.steps if is_final_hop else max(30, min(220, sp.steps // 3))

                # 1. Exact rendering-driven multi-view importance score on current state
                # Scale view count with dataset size (up to 180 views) so wide multi-strip aerial surveys keep 100% edge coverage
                score_views_n = min(len(train_views), max(64, min(180, (len(train_views) + 1) // 2)))
                imp_info = compute_gaussian_importance(
                    cur_means, cur_quats, cur_ls, cur_op, cur_dc,
                    [poses_w2c[v] for v in train_views], K_full, width, height,
                    sh_rest_norm=cur_rest_norm, target_sh_degree=hop_sh,
                    surface_mode=surface_mode, backend=backend, packed=True, antialiased=True,
                    max_score_views=score_views_n, score_max_side=640,
                    seed=seed + hop_target, radial_coeffs_1=rc_score,
                )

                # 2. Anti-hole 3D voxel skeleton + global top-K selection
                keep_idx = select_pruned_indices(
                    imp_info["importance"], cur_means, cur_op, hop_target, spatial_anchor_frac=0.22
                )
                prune_ratio = float(cur_means.size(0)) / float(max(1, keep_idx.numel()))
                ratio_from_full = float(n_full) / float(max(1, keep_idx.numel()))
                max_scale_frac = min(0.28, 0.12 * max(1.0, ratio_from_full ** 0.22))
                max_ls = min(2.8, math.log(max(0.08, max_scale_frac * max(1.0, ext_val))))

                # 3. Slice surviving tensors & apply analytic tangent-plane scale dilation
                k_rest_hop = max(0, sh_coeff_count(hop_sh) - 1)
                keep_cpu = keep_idx.detach().cpu()
                m_sub = cur_means[keep_idx].detach()
                q_sub = cur_quats[keep_idx].detach()
                ls_sub = _apply_tangent_area_dilation(
                    cur_ls[keep_idx].detach(), prune_ratio, is_2dgs=is_2dgs, max_log_scale=max_ls
                )
                op_sub = cur_op[keep_idx].detach()
                dc_sub = cur_dc[keep_idx].detach()
                if k_rest_hop > 0 and cur_rest_cpu.size(1) > 0:
                    k_copy = min(k_rest_hop, int(cur_rest_cpu.size(1)))
                    sr_part = cur_rest_cpu[keep_cpu, :k_copy, :].to(dev, dtype=torch.float32)
                    if k_copy < k_rest_hop:
                        pad = torch.zeros((sr_part.size(0), k_rest_hop - k_copy, 3), device=dev, dtype=torch.float32)
                        sr_sub = torch.cat((sr_part, pad), dim=1)
                    else:
                        sr_sub = sr_part
                else:
                    sr_sub = torch.zeros((m_sub.size(0), k_rest_hop, 3), device=dev, dtype=torch.float32)

                # Free source tensors before allocating Adam states on first hop (critical for 14M+ clouds!)
                del cur_means, cur_quats, cur_ls, cur_op, cur_dc, cur_rest_cpu, cur_rest_norm, imp_info
                if dev.type == "cuda":
                    torch.cuda.empty_cache()

                field_lv = ExplicitGaussianField(
                    m_sub, q_sub, ls_sub, op_sub, dc_sub,
                    num_views=num_views, init_focal=fl_x, sh_degree=hop_sh,
                    use_exposure=bool(use_exposure), k1=k1, k2=k2, sh_rest=sr_sub,
                ).to(dev)
                del m_sub, q_sub, ls_sub, op_sub, dc_sub, sr_sub
                if dev.type == "cuda":
                    torch.cuda.empty_cache()

                # 4. Multi-view fine-tuning with Surface-Manifold lock & dead-splat recycling
                ft_info = _finetune_lod_stage(
                    field_lv,
                    images=images,
                    teacher_targets=teacher_targets,
                    poses_w2c=poses_w2c,
                    K_full=K_full,
                    width=width,
                    height=height,
                    train_views=train_views,
                    steps=hop_steps,
                    ext_val=ext_val,
                    prune_ratio_from_full=ratio_from_full,
                    surface_mode=surface_mode,
                    backend=backend,
                    packed=True,
                    antialiased=True,
                    use_manifold_lock=use_manifold_lock,
                    transient_robust=transient_robust,
                    seed=seed + hop_target,
                    label=f"{sp.name}[{hop_i + 1}/{len(hops)}]",
                )

                # Promote fine-tuned field as the input for the next hop / next coarser LOD tier!
                cur_means = field_lv.means.detach().clone()
                cur_quats = F.normalize(field_lv.quats.detach().float(), dim=-1)
                cur_ls = field_lv.log_scales.detach().clone()
                cur_op = field_lv.opacity_logits.detach().clone()
                cur_dc = field_lv.sh_dc.detach().clone()
                cur_rest_cpu = field_lv.sh_rest.detach().cpu().clone()
                cur_rest_norm = (
                    cur_rest_cpu.square().sum(dim=(1, 2)).sqrt()
                    if cur_rest_cpu.numel() > 0
                    else torch.zeros((cur_means.size(0),), dtype=torch.float32)
                )
                cur_sh_deg = hop_sh

                if not is_final_hop:
                    del field_lv
                    field_lv = None
                    if dev.type == "cuda":
                        torch.cuda.empty_cache()

            assert field_lv is not None
            dst_ply = out_p / f"scene_{sp.name}.ply"
            ply_meta = _sanitize_and_save_native_ply(
                field_lv, dst_ply, target_sh_degree=sp.sh_degree, surface_mode=surface_mode
            )

            # Honest evaluation on train & held-out views (or against teacher renders in image-free mode)
            if teacher_targets is not None:
                tr_psnr, tr_alpha, cap_tr = _evaluate_teacher_psnr(
                    field_lv, teacher_targets, poses_w2c, K_full, width, height, eval_tr,
                    surface_mode=surface_mode, backend=backend, packed=True, antialiased=True,
                    capture_views=grid_views,
                )
            else:
                tr_psnr, tr_alpha, cap_tr = _evaluate_field_psnr(
                    field_lv, images, poses_w2c, K_full, width, height, eval_tr,
                    surface_mode=surface_mode, backend=backend, packed=True, antialiased=True,
                    capture_views=(grid_views if not eval_ho else None), thumb_max_width=thumb_w,
                )
            ho_psnr: float | None = None
            cap_ho = {}
            if eval_ho:
                ho_psnr, _, cap_ho = _evaluate_field_psnr(
                    field_lv, images, poses_w2c, K_full, width, height, eval_ho,
                    surface_mode=surface_mode, backend=backend, packed=True, antialiased=True,
                    capture_views=grid_views, thumb_max_width=thumb_w,
                )
            cap_use = cap_ho if eval_ho else cap_tr
            if grid_views and all(gv in cap_use for gv in grid_views):
                if teacher_targets is not None and tr_psnr is not None:
                    p_lbl = f"vsT {tr_psnr:.2f}dB"
                elif ho_psnr is not None:
                    p_lbl = f"{ho_psnr:.2f}dB"
                elif tr_psnr is not None:
                    p_lbl = f"{tr_psnr:.2f}dB"
                else:
                    p_lbl = ""
                cnt_k = f"{ply_meta['num_gaussians'] / 1000.0:.0f}k" if ply_meta["num_gaussians"] >= 1000 else str(ply_meta["num_gaussians"])
                col_labels.append(f"{sp.name} {cnt_k} SH{sp.sh_degree} ({ply_meta['file_mb']:.1f}MB) {p_lbl}")
                grid_cols.append([cap_use[gv] for gv in grid_views])

            lv_elapsed = round(perf_counter() - t_lv, 2)
            size_ratio = round(src_mb / max(1e-4, float(ply_meta["file_mb"])), 1)
            point_ratio = round(float(n_full) / float(max(1, ply_meta["num_gaussians"])), 1)
            lv_rep = {
                "name": sp.name,
                "ply": ply_meta["ply"],
                "filename": dst_ply.name,
                "num_gaussians": ply_meta["num_gaussians"],
                "point_reduction_x": point_ratio,
                "sh_degree": ply_meta["sh_degree"],
                "file_mb": ply_meta["file_mb"],
                "size_reduction_x": size_ratio,
                "hops": hops,
                "finetune_steps": int(ft_info["steps"]),
                "recycled_dead_splats": int(ft_info["recycled"]),
                "train_psnr": tr_psnr,
                "heldout_psnr": ho_psnr,
                "mean_alpha": tr_alpha,
                "mean_opacity": ply_meta["mean_opacity"],
                "dead_frac_lt_0_02_pct": ply_meta["dead_frac_lt_0_02_pct"],
                "elapsed_s": lv_elapsed,
            }
            tier_reports.append(lv_rep)
            print(
                f"  [LOD {sp.name}] {ply_meta['num_gaussians']:,} pts ({point_ratio}x) | SH{sp.sh_degree} | "
                f"{ply_meta['file_mb']:.2f} MB ({size_ratio}x smaller) | "
                f"train={tr_psnr} dB | heldout={ho_psnr} dB | dead={ply_meta['dead_frac_lt_0_02_pct']}% | {lv_elapsed:.1f}s",
                flush=True,
            )
            del field_lv
            if dev.type == "cuda":
                torch.cuda.empty_cache()
    finally:
        cur_means = cur_quats = cur_ls = cur_op = cur_dc = cur_rest_cpu = cur_rest_norm = None  # type: ignore[assignment]
        means = quats = log_scales = op_logits = sh_dc = sh_rest_cpu = sh_rest_norm = None  # type: ignore[assignment]
        if owns_images and images is not None and hasattr(images, "clear_ram_cache"):
            images.clear_ram_cache()
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    comp_path: Path | None = None
    if len(col_labels) >= 2:
        comp_path = _save_lod_comparison_grid(out_p / "lods_comparison.png", col_labels, grid_cols)

    total_elapsed = round(perf_counter() - t0, 2)
    report = {
        "status": "ok",
        "format": "native_3dgs_ply",
        "supervision_mode": ("real_images" if teacher_targets is None else "teacher_self_distillation"),
        "source_ply": str(ply_p),
        "source_num_gaussians": int(n_full),
        "source_sh_degree": int(src_sh_deg),
        "source_file_mb": src_mb,
        "source_train_psnr": full_train_psnr,
        "source_heldout_psnr": full_heldout_psnr,
        "surface_mode": str(surface_mode),
        "device": str(dev),
        "holdout_every": h_ev,
        "elapsed_s": total_elapsed,
        "levels": tier_reports,
        "comparison_png": str(comp_path) if comp_path else None,
        "report_json": str((out_p / "lods_report.json").resolve()),
    }
    (out_p / "lods_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report
