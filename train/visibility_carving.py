"""Stage 3 Photogrammetry Surface Anchoring, MVS Depth Supervision & Multi-View Free-Space Visibility Carving.

Eliminates mid-air floating Gaussians and thick semi-transparent volumetric clouds via four physical invariants:
  1. MvsDepthBank: verified multi-view PatchMatch depth lookup (strictly nearest-neighbor at edges, zero flying bridges).
  2. Differentiable MVS surface depth loss + online Free-Space Ray Penalty (pushes off-surface floaters back onto the
     true surface and drives their opacity toward 0 every training step).
  3. Deterministic Multi-View Free-Space Visibility Carving Pruner (prunes any Gaussian observed in empty space in front
     of verified surfaces across >=2 cameras, plus deeply buried underground waste splats).
  4. Surface-Anchor Trust Region Projection (bounds normal-axis drift relative to initial MVS surface while allowing
     sub-pixel tangent sliding to lock onto 1:1 native image textures).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F


@dataclass
class MvsDepthBank:
    """CPU-resident bank of strictly multi-view verified float16 MVS depth maps (0.0 = unverified/invalid)."""

    depths_cpu: dict[int, Tensor]  # vid -> [H_mvs, W_mvs] float16 CPU
    mvs_width: int
    mvs_height: int
    orig_width: int
    orig_height: int

    def __len__(self) -> int:
        return len(self.depths_cpu)

    def has_view(self, vid: int) -> bool:
        return int(vid) in self.depths_cpu

    @torch.no_grad()
    def sample_for_render(
        self,
        vid: int,
        *,
        out_w: int,
        out_h: int,
        crop_box: tuple[int, int, int, int] | None = None,
        device: torch.device = torch.device("cuda"),
    ) -> tuple[Tensor, Tensor] | None:
        """Fetch (depth_hw [out_h, out_w] float32, valid_hw [out_h, out_w] bool) aligned to full frame or native crop.

        Strictly uses nearest-neighbor sampling to guarantee zero interpolated flying-bridge depths at roof/cliff edges.
        """
        d_raw = self.depths_cpu.get(int(vid))
        if d_raw is None:
            return None
        hm, wm = int(d_raw.size(0)), int(d_raw.size(1))
        if hm <= 0 or wm <= 0:
            return None

        if crop_box is not None:
            x0, y0, cw, ch = int(crop_box[0]), int(crop_box[1]), int(crop_box[2]), int(crop_box[3])
            sx = float(wm) / float(max(1, self.orig_width))
            sy = float(hm) / float(max(1, self.orig_height))
            mx0 = max(0, min(wm - 1, int(math.floor(float(x0) * sx))))
            my0 = max(0, min(hm - 1, int(math.floor(float(y0) * sy))))
            mx1 = max(mx0 + 1, min(wm, int(math.ceil(float(x0 + cw) * sx))))
            my1 = max(my0 + 1, min(hm, int(math.ceil(float(y0 + ch) * sy))))
            sub = d_raw[my0:my1, mx0:mx1].to(device=device, dtype=torch.float32)
            if sub.size(0) != out_h or sub.size(1) != out_w:
                sub = F.interpolate(sub.view(1, 1, sub.size(0), sub.size(1)), size=(out_h, out_w), mode="nearest")[0, 0]
        else:
            sub = d_raw.to(device=device, dtype=torch.float32)
            if sub.size(0) != out_h or sub.size(1) != out_w:
                sub = F.interpolate(sub.view(1, 1, hm, wm), size=(out_h, out_w), mode="nearest")[0, 0]

        valid = torch.isfinite(sub) & (sub > 0.05)
        if not valid.any():
            return None
        return sub, valid


def mvs_depth_supervision_loss(
    pred_depth: Tensor | None,
    alpha: Tensor,
    depth_mvs: Tensor | None,
    valid_mvs: Tensor | None,
    *,
    weight: float = 0.08,
    huber_rel: float = 0.012,
) -> Tensor:
    """Scale-invariant relative Huber depth supervision against verified multi-view PatchMatch depth maps."""
    if pred_depth is None or depth_mvs is None or valid_mvs is None or float(weight) <= 0.0:
        return alpha.new_zeros(())
    # Support both [H, W] and [B, H, W]
    valid = (
        valid_mvs
        & (alpha.detach() > 0.45)
        & torch.isfinite(pred_depth.detach())
        & (pred_depth.detach() > 0.05)
        & (depth_mvs > 0.05)
    )
    if not valid.any():
        return alpha.new_zeros(())
    d_m = depth_mvs[valid]
    d_p = pred_depth[valid]
    rel_err = ((d_p - d_m) / d_m.clamp_min(0.05)).abs()
    delta = max(1e-4, float(huber_rel))
    huber = torch.where(rel_err <= delta, 0.5 * rel_err * rel_err / delta, rel_err - 0.5 * delta)
    return float(weight) * huber.mean()


def freespace_ray_penalty_loss(
    means: Tensor,
    op_logits: Tensor,
    T_w2c: Tensor,
    K: Tensor,
    width: int,
    height: int,
    depth_mvs: Tensor | None,
    valid_mvs: Tensor | None,
    *,
    weight: float = 0.05,
    rel_margin: float = 0.012,
    abs_margin: float = 0.0,
) -> Tensor:
    """Differentiable per-step free-space ray violation loss.

    Any Gaussian positioned strictly in empty air in front of a verified MVS surface receives gradients that
    simultaneously push its opacity -> 0 and push its 3D center backward onto the verified surface!
    """
    if depth_mvs is None or valid_mvs is None or float(weight) <= 0.0 or means.size(0) == 0:
        return means.new_zeros(())
    # Project Gaussians into current camera/tile (keeping grad through means for depth pull-back!)
    R = T_w2c[:3, :3].detach().float()
    t = T_w2c[:3, 3].detach().float()
    pc = means.float() @ R.t() + t.unsqueeze(0)
    z = pc[:, 2]
    with torch.no_grad():
        fx, fy = float(K[0, 0].item()), float(K[1, 1].item())
        cx, cy = float(K[0, 2].item()), float(K[1, 2].item())
        z_safe = z.detach().clamp_min(0.05)
        u = (fx * (pc[:, 0].detach() / z_safe) + cx).floor().long()
        v = (fy * (pc[:, 1].detach() / z_safe) + cy).floor().long()
        inb = (z.detach() > 0.05) & (u >= 0) & (u < int(width)) & (v >= 0) & (v < int(height))
        if not inb.any():
            return means.new_zeros(())
        idx_in = inb.nonzero(as_tuple=False).squeeze(-1)
        ui, vi = u[idx_in], v[idx_in]
        vm_ok = valid_mvs[vi, ui]
        if not vm_ok.any():
            return means.new_zeros(())
        idx_m = idx_in[vm_ok]
        d_surf = depth_mvs[vi[vm_ok], ui[vm_ok]]
        d_thresh = (1.0 - float(rel_margin)) * d_surf - float(abs_margin)
        viol_mask = z.detach()[idx_m] < d_thresh
        if not viol_mask.any():
            return means.new_zeros(())
        idx_v = idx_m[viol_mask]
        d_th_v = d_thresh[viol_mask]
        d_sf_v = d_surf[viol_mask]
        denom_cnt = max(1.0, float(idx_m.numel()))

    # Smoothly bounded log1p violation: strictly non-zero pull-back gradient even for far-away floaters, zero gradient explosion!
    z_v = z[idx_v]
    op_v = torch.sigmoid(op_logits.reshape(-1)[idx_v].float())
    raw_pen = F.relu((d_th_v - z_v) / (0.02 * d_sf_v).clamp_min(1e-3))
    pen = torch.log1p(raw_pen)
    return float(weight) * (op_v * pen).sum() / denom_cnt


def opacity_binary_sharpness_loss(
    op_logits: Tensor,
    *,
    vis_mask: Tensor | None = None,
    weight: float = 0.0015,
) -> Tensor:
    """Gentle binary opacity prior 4*o*(1-o) collapsing semi-transparent volumetric fog into crisp thin surfaces."""
    if float(weight) <= 0.0 or op_logits.numel() == 0:
        return op_logits.new_zeros(())
    op = torch.sigmoid(op_logits.reshape(-1).float())
    ent = 4.0 * op * (1.0 - op)  # 0 at solid/dead, 1 at 0.5 fog
    if vis_mask is not None and vis_mask.numel() == op.numel():
        vf = vis_mask.to(dtype=ent.dtype)
        return float(weight) * (ent * vf).sum() / vf.sum().clamp_min(1.0)
    return float(weight) * ent.mean()


@torch.no_grad()
def enforce_surface_anchor_trust_region(
    means: Tensor,
    anchor_means: Tensor,
    anchor_normals: Tensor,
    max_normal_drift: Tensor | float,
    max_tangent_drift: Tensor | float,
) -> None:
    """In-place surface-locked projection: bounds normal-axis drift relative to MVS surface while allowing tangent refinement."""
    if means.size(0) == 0 or anchor_means.size(0) != means.size(0):
        return
    delta = means.data - anchor_means
    dn = (delta * anchor_normals).sum(dim=-1, keepdim=True)  # signed normal displacement
    dt = delta - dn * anchor_normals  # in-plane tangent displacement

    if torch.is_tensor(max_normal_drift):
        lim_n = max_normal_drift.view(-1, 1)
    else:
        lim_n = float(max_normal_drift)
    dn_c = torch.clamp(dn, min=-lim_n, max=lim_n) if not torch.is_tensor(lim_n) else torch.maximum(torch.minimum(dn, lim_n), -lim_n)

    dt_norm = dt.norm(dim=-1, keepdim=True)
    if torch.is_tensor(max_tangent_drift):
        lim_t = max_tangent_drift.view(-1, 1)
    else:
        lim_t = torch.full_like(dt_norm, float(max_tangent_drift))
    scale_t = torch.where(dt_norm > lim_t, lim_t / dt_norm.clamp_min(1e-8), torch.ones_like(dt_norm))
    dt_c = dt * scale_t
    means.data.copy_(anchor_means + dn_c * anchor_normals + dt_c)


@torch.no_grad()
def carve_freespace_floaters(
    means: Tensor,
    depth_bank: MvsDepthBank,
    poses_w2c: dict[int, Tensor] | Tensor,
    K_full: Tensor,
    *,
    view_ids: list[int] | None = None,
    max_views: int = 64,
    rel_front_margin: float = 0.015,
    rel_surf_tol: float = 0.025,
    rel_behind_margin: float = 0.040,
    min_front_views: int = 2,
    prune_buried: bool = True,
    exempt_buried_mask: Tensor | None = None,
    chunk_size: int = 500_000,
    device: torch.device | None = None,
) -> tuple[Tensor, dict]:
    """Deterministic multi-view free-space visibility carving for 3DGS pruning and geometric auditing.

    Projects all Gaussians into verified MVS depth maps:
      - Mid-air floater: strictly in front of verified surface in >= `min_front_views` views AND `n_front > n_surf`.
      - Buried underground ghost: strictly behind verified opaque surface in ALL observed views (`n_cov >= 3`, `n_surf == 0`).

    Returns (keep_mask [N] bool on means.device, stats dict).
    """
    n = int(means.size(0))
    orig_dev = means.device
    dev = device or (orig_dev if orig_dev.type == "cuda" else torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    empty_stats = {
        "n_total": n, "n_floaters": 0, "n_buried": 0, "n_kept": n,
        "floater_pct": 0.0, "buried_pct": 0.0, "views_checked": 0,
    }
    if n == 0 or len(depth_bank) == 0:
        return torch.ones((n,), device=orig_dev, dtype=torch.bool), empty_stats

    avail_vids = sorted(depth_bank.depths_cpu.keys())
    if view_ids is not None:
        vset = {int(v) for v in view_ids}
        cand_vids = [v for v in avail_vids if v in vset]
        if not cand_vids:
            cand_vids = avail_vids
    else:
        cand_vids = avail_vids

    if len(cand_vids) > int(max_views):
        step_v = len(cand_vids) / float(max_views)
        sel_vids = [cand_vids[int(i * step_v)] for i in range(int(max_views))]
    else:
        sel_vids = cand_vids

    hm, wm = int(depth_bank.mvs_height), int(depth_bank.mvs_width)
    sx = float(wm) / float(max(1, depth_bank.orig_width))
    sy = float(hm) / float(max(1, depth_bank.orig_height))
    K_cpu = K_full.detach().cpu().float()
    fx = float(K_cpu[0, 0].item()) * sx
    fy = float(K_cpu[1, 1].item()) * sy
    cx = float(K_cpu[0, 2].item()) * sx
    cy = float(K_cpu[1, 2].item()) * sy

    def _get_T(vid: int) -> Tensor | None:
        if isinstance(poses_w2c, dict):
            T = poses_w2c.get(int(vid))
            return None if T is None else T.detach().to(dev, dtype=torch.float32)
        if 0 <= int(vid) < int(poses_w2c.size(0)):
            return poses_w2c[int(vid)].detach().to(dev, dtype=torch.float32)
        return None

    # Accumulate counts on CPU or GPU depending on N (always bounded < 1 GB VRAM via chunking)
    n_cov = torch.zeros(n, device=orig_dev, dtype=torch.int16)
    n_front = torch.zeros(n, device=orig_dev, dtype=torch.int16)
    n_surf = torch.zeros(n, device=orig_dev, dtype=torch.int16)
    n_behind = torch.zeros(n, device=orig_dev, dtype=torch.int16)

    views_checked = 0
    for vid in sel_vids:
        T = _get_T(vid)
        d_cpu = depth_bank.depths_cpu.get(vid)
        if T is None or d_cpu is None:
            continue
        d_map = d_cpu.to(dev, dtype=torch.float32)
        R_t = T[:3, :3].t()
        t_v = T[:3, 3].view(1, 3)
        views_checked += 1

        for s0 in range(0, n, max(1, int(chunk_size))):
            s1 = min(n, s0 + max(1, int(chunk_size)))
            m_c = means[s0:s1].to(dev, dtype=torch.float32)
            pc = m_c @ R_t + t_v
            z = pc[:, 2]
            z_safe = z.clamp_min(0.05)
            u = (fx * (pc[:, 0] / z_safe) + cx).floor().long()
            v = (fy * (pc[:, 1] / z_safe) + cy).floor().long()
            inb = (z > 0.05) & (u >= 0) & (u < wm) & (v >= 0) & (v < hm)
            if not inb.any():
                continue
            d_s = d_map[v.clamp(0, hm - 1), u.clamp(0, wm - 1)]
            ok = inb & (d_s > 0.05)
            if not ok.any():
                continue
            front = ok & (z < (1.0 - float(rel_front_margin)) * d_s)
            surf = ok & ((z - d_s).abs() <= float(rel_surf_tol) * d_s)
            behind = ok & (z > (1.0 + float(rel_behind_margin)) * d_s)
            n_cov[s0:s1] += ok.to(device=orig_dev, dtype=torch.int16)
            n_front[s0:s1] += front.to(device=orig_dev, dtype=torch.int16)
            n_surf[s0:s1] += surf.to(device=orig_dev, dtype=torch.int16)
            n_behind[s0:s1] += behind.to(device=orig_dev, dtype=torch.int16)
        del d_map

    is_floater = (n_front >= int(min_front_views)) & (n_front > n_surf)
    if prune_buried:
        is_buried = (n_cov >= 3) & (n_behind == n_cov) & (n_surf == 0) & (~is_floater)
        if exempt_buried_mask is not None and int(exempt_buried_mask.numel()) == n:
            is_buried = is_buried & (~exempt_buried_mask.to(device=orig_dev, dtype=torch.bool))
    else:
        is_buried = torch.zeros_like(is_floater)
    keep = ~(is_floater | is_buried)

    n_fl = int(is_floater.sum().item())
    n_bu = int(is_buried.sum().item())
    n_kp = int(keep.sum().item())
    stats = {
        "n_total": n,
        "n_floaters": n_fl,
        "n_buried": n_bu,
        "n_kept": n_kp,
        "floater_pct": round(100.0 * float(n_fl) / float(max(1, n)), 3),
        "buried_pct": round(100.0 * float(n_bu) / float(max(1, n)), 3),
        "views_checked": views_checked,
    }
    return keep, stats


@torch.no_grad()
def extract_gs_surface_samples_for_sdf(
    field,
    images,
    train_views: list[int],
    *,
    is_specular: Tensor | None = None,
    mvs_depth_bank: MvsDepthBank | None = None,
    surface_mode: str = "3dgs",
    backend: str = "auto",
    max_views: int = 24,
    render_max_side: int = 640,
    max_total_points: int = 120_000,
    rgb_err_thresh: float = 0.065,
    alpha_thresh: float = 0.85,
    device: torch.device | None = None,
) -> tuple[Tensor, Tensor]:
    """Render primary surface Gaussians (strictly excluding specular layer!) across stratified views to extract
    high-confidence photometrically verified 3D surface points & normals for periodic LatentSurfaceSDF refinement.
    """
    from .renderer import render_gaussians

    dev = device or field.means.device
    if not train_views or field.num_gaussians < 64:
        return torch.empty((0, 3), device=dev), torch.empty((0, 3), device=dev)

    # Strictly render ONLY primary surface Gaussians (~is_specular) so mirror/glass reflections never dent the surface!
    m_all = field.means.detach()
    q_all = field.quats.detach()
    ls_all = field.log_scales.detach()
    op_all = field.opacity_logits.detach()
    sh_all = (
        torch.cat((field.sh_dc.detach(), field.sh_rest.detach()), dim=1)
        if (field.k_sh > 1 and field.sh_rest.numel() > 0)
        else field.sh_dc.detach()
    )
    if is_specular is not None and int(is_specular.numel()) == int(m_all.size(0)) and bool(is_specular.any().item()):
        keep_s = ~is_specular.to(m_all.device)
        if int(keep_s.sum().item()) >= 64:
            m_all, q_all, ls_all, op_all, sh_all = m_all[keep_s], q_all[keep_s], ls_all[keep_s], op_all[keep_s], sh_all[keep_s]

    n_v = len(train_views)
    if n_v > int(max_views):
        sel_vids = [train_views[int((i * n_v) // int(max_views))] for i in range(int(max_views))]
    else:
        sel_vids = list(train_views)

    orig_w, orig_h = int(images.width), int(images.height)
    sc = min(1.0, float(render_max_side) / float(max(1, orig_w, orig_h)))
    rw = max(64, int(round(orig_w * sc)) // 2 * 2)
    rh = max(64, int(round(orig_h * sc)) // 2 * 2)
    K_full = field.view_K(orig_w, orig_h).detach().to(dev, dtype=torch.float32)
    K_r = K_full.clone()
    K_r[0, 0] *= float(rw) / float(orig_w)
    K_r[0, 2] *= float(rw) / float(orig_w)
    K_r[1, 1] *= float(rh) / float(orig_h)
    K_r[1, 2] *= float(rh) / float(orig_h)
    fx, fy, cx, cy = float(K_r[0, 0]), float(K_r[1, 1]), float(K_r[0, 2]), float(K_r[1, 2])

    ys = torch.arange(rh, device=dev, dtype=torch.float32) + 0.5
    xs = torch.arange(rw, device=dev, dtype=torch.float32) + 0.5
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    rays = torch.stack(((gx - cx) / fx, (gy - cy) / fy, torch.ones_like(gx)), dim=-1)  # [rh, rw, 3]

    per_view_cap = max(1000, int(max_total_points) // max(1, len(sel_vids)))
    pts_list: list[Tensor] = []
    nrm_list: list[Tensor] = []
    # Pick fast image scale for GT error gating (zero downscaling of training — strictly fast GT check for SDF!)
    q_w = int(getattr(images, "q_w", max(16, orig_w // 4)))
    h_w = int(getattr(images, "half_w", max(16, orig_w // 2)))
    gt_scale = "quarter" if rw <= q_w + 16 else ("half" if rw <= h_w + 16 else "full")
    use_fast_draft = (
        (orig_w * orig_h) > 8_000_000
        and hasattr(images, "items")
        and len(images.items) > max(sel_vids)
    )
    u_grid_sdf: Tensor | None = None
    if use_fast_draft:
        u_par = getattr(images, "_undistort_params", None)
        if u_par is not None and len(u_par) == 6 and (abs(float(u_par[4])) + abs(float(u_par[5])) > 1e-6):
            from ..core.data import build_radial_undistort_grid

            sx_u, sy_u = float(rw) / float(max(1, orig_w)), float(rh) / float(max(1, orig_h))
            u_grid_sdf = build_radial_undistort_grid(
                rw, rh, float(u_par[0]) * sx_u, float(u_par[1]) * sy_u,
                float(u_par[2]) * sx_u, float(u_par[3]) * sy_u,
                float(u_par[4]), float(u_par[5]), device=dev,
            )

    for vid in sel_vids:
        T_v = field.view_pose_w2c(vid).detach().to(dev, dtype=torch.float32)
        out = render_gaussians(
            m_all, q_all, ls_all, op_all, sh_all, T_v, K_r, rw, rh,
            sh_degree=field.sh_degree, need_depth=True, backend=backend,
            surface_mode=surface_mode, packed=True, antialiased=True,
            expected_depth=True, depth_mode="median",
        )
        dep = out.median_depth if (surface_mode == "2dgs" and out.median_depth is not None) else out.depth
        if dep is None:
            continue
        rgb_p = field.apply_view_exposure(out.rgb, vid) if field.use_exposure else out.rgb

        # Load matched GT thumbnail for photometric confidence gating
        gt_t: Tensor | None = None
        if use_fast_draft:
            try:
                import numpy as np
                from pathlib import Path
                from PIL import Image, ImageOps

                p_im = Path(images.items[vid].path)
                if p_im.is_file():
                    with Image.open(p_im) as im:
                        im.draft("RGB", (rw, rh))
                        im = ImageOps.exif_transpose(im)
                        if im.mode != "RGB":
                            im = im.convert("RGB")
                        if im.size != (rw, rh):
                            im = im.resize((rw, rh), Image.BILINEAR)
                        gt_t = torch.from_numpy(np.asarray(im, dtype=np.float32) * (1.0 / 255.0)).to(dev)
                    if u_grid_sdf is not None:
                        from ..core.data import undistort_rgb_hwc

                        gt_t = undistort_rgb_hwc(gt_t, u_grid_sdf)
            except Exception:
                gt_t = None
        if gt_t is None:
            gt_raw = images.get_rgb(vid, gt_scale, dev)
            if int(gt_raw.size(0)) != rh or int(gt_raw.size(1)) != rw:
                gt_t = F.interpolate(gt_raw.permute(2, 0, 1).unsqueeze(0), size=(rh, rw), mode="area")[0].permute(1, 2, 0)
            else:
                gt_t = gt_raw

        rgb_err = (rgb_p - gt_t).abs().mean(dim=-1)
        ok = (
            torch.isfinite(dep)
            & (dep > 0.05)
            & (out.alpha >= float(alpha_thresh))
            & (rgb_err <= float(rgb_err_thresh))
        )
        # Cross-check against verified MVS depth where available (prevents single-view depth hallucination!)
        if mvs_depth_bank is not None and mvs_depth_bank.has_view(vid):
            ms = mvs_depth_bank.sample_for_render(vid, out_w=rw, out_h=rh, device=dev)
            if ms is not None:
                dm, vm = ms
                mvs_agree = (~vm) | ((dep - dm).abs() <= 0.06 * dm.clamp_min(0.05))
                ok = ok & mvs_agree
        # Exclude 2px image border so finite-difference depth normals are clean
        ok[:2, :] = False; ok[-2:, :] = False; ok[:, :2] = False; ok[:, -2:] = False
        if int(ok.sum().item()) < 64:
            continue

        # Back-project camera-space 3D points & compute clean outward surface normals from depth gradients
        P_cam = rays * dep.unsqueeze(-1)
        dPx = 0.5 * (P_cam[1:-1, 2:] - P_cam[1:-1, :-2])
        dPy = 0.5 * (P_cam[2:, 1:-1] - P_cam[:-2, 1:-1])
        n_cam_in = torch.linalg.cross(dPy, dPx, dim=-1)
        # Reject depth-discontinuity cliff pixels (huge depth jump across neighbors)
        d_c = dep[1:-1, 1:-1].clamp_min(0.05)
        jump = (
            (dep[1:-1, 2:] - d_c).abs()
            + (dep[1:-1, :-2] - d_c).abs()
            + (dep[2:, 1:-1] - d_c).abs()
            + (dep[:-2, 1:-1] - d_c).abs()
        ) / d_c
        n_len = n_cam_in.norm(dim=-1)
        ok_in = ok[1:-1, 1:-1] & (jump < 0.08) & (n_len > 1e-7)
        if int(ok_in.sum().item()) < 32:
            continue

        n_u = n_cam_in / n_len.unsqueeze(-1).clamp_min(1e-7)
        # Orient camera-space normals toward camera (n . ray < 0)
        flip = (n_u * rays[1:-1, 1:-1]).sum(dim=-1, keepdim=True) > 0.0
        n_u = torch.where(flip, -n_u, n_u)

        iy, ix = ok_in.nonzero(as_tuple=True)
        n_k = int(iy.numel())
        if n_k > per_view_cap:
            pick = torch.linspace(0, n_k - 1, steps=per_view_cap, device=dev).long()
            iy, ix = iy[pick], ix[pick]
        p_c_sel = P_cam[iy + 1, ix + 1]
        n_c_sel = n_u[iy, ix]
        R_v = T_v[:3, :3]
        c_v = -(R_v.t() @ T_v[:3, 3])
        p_w = p_c_sel @ R_v + c_v.unsqueeze(0)
        n_w = F.normalize(n_c_sel @ R_v, dim=-1)
        pts_list.append(p_w)
        nrm_list.append(n_w)

    if not pts_list:
        return torch.empty((0, 3), device=dev), torch.empty((0, 3), device=dev)
    return torch.cat(pts_list, dim=0), torch.cat(nrm_list, dim=0)
