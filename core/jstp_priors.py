"""Lightweight geometric & training priors for pose-free 2DGS/3DGS reconstruction.

Retains five empirically verified training heuristics and geometric guards:
  - Scale-equivariant scene calibration (`SceneScaleCalibration`)
  - Empirical view-transition sampling weights (`measured_view_transition_weights`)
  - Flat-disk-preserving needle aspect suppression (`needle_aspect_penalty`)
  - Near-camera floater opacity suppression (`near_camera_floater_penalty`)
  - Multi-view position vs. appearance gradient conflict attribution (`classify_conflict_signals`)
"""
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@torch.no_grad()
def measured_view_transition_weights(
    poses_w2c: Tensor,
    images_small: Tensor,
    valid_mask: Tensor,
    *,
    max_weight: float = 4.0,
    floor: float = 1.0,
    chunk_size: int = 512,
) -> Tensor:
    """Scale-equivariant view sampling weights from nearest-neighbor baselines and thumbnail image diffs."""
    if max_weight < floor or floor <= 0.0:
        raise ValueError("Require 0 < floor <= max_weight")
    v = poses_w2c.size(0)
    dev = poses_w2c.device
    weights = torch.full((v,), floor, device=dev, dtype=torch.float32)
    idx_valid = valid_mask.nonzero(as_tuple=False).squeeze(-1)
    m = len(idx_valid)
    if m < 2:
        return weights

    R = poses_w2c[idx_valid, :3, :3].float()
    t = poses_w2c[idx_valid, :3, 3].float()
    centers = -torch.einsum("nji,nj->ni", R, t)
    centers = centers - centers.mean(dim=0, keepdim=True)
    if m <= chunk_size:
        pair_dist = torch.cdist(centers, centers, compute_mode="donot_use_mm_for_euclid_dist")
        pair_dist_masked = pair_dist + torch.eye(m, device=dev) * 1e9
        nn_dist = pair_dist_masked.min(dim=-1).values
        nn_idx = pair_dist_masked.argmin(dim=-1)
    else:
        nn_dist = torch.empty(m, device=dev, dtype=torch.float32)
        nn_idx = torch.empty(m, device=dev, dtype=torch.long)
        for c0 in range(0, m, chunk_size):
            c1 = min(m, c0 + chunk_size)
            d_blk = torch.cdist(centers[c0:c1], centers, compute_mode="donot_use_mm_for_euclid_dist")
            rows = torch.arange(c1 - c0, device=dev, dtype=torch.long)
            cols = torch.arange(c0, c1, device=dev, dtype=torch.long)
            d_blk[rows, cols] = 1e9
            min_vals, min_cols = d_blk.min(dim=-1)
            nn_dist[c0:c1] = min_vals
            nn_idx[c0:c1] = min_cols

    med_step = nn_dist.median().clamp_min(1e-6)
    rel_pos = nn_dist / med_step
    pos_chg = rel_pos / (1.0 + rel_pos)  # strictly invariant to scene coordinate scaling

    R_nn = R[nn_idx]
    tr = torch.einsum("mij,mij->m", R, R_nn)
    ang = torch.acos(((tr - 1.0) * 0.5).clamp(-1.0, 1.0)) / math.pi

    imgs = images_small[idx_valid].float().reshape(m, -1)
    img_diff = (imgs - imgs[nn_idx]).abs().mean(dim=-1).clamp(0.0, 1.0)
    img_rel = img_diff / (0.12 + img_diff)

    ratio = (0.45 * pos_chg + 0.30 * ang + 0.25 * img_rel).clamp(0.0, 1.0)
    w_valid = floor + (max_weight - floor) * ratio
    w_valid = torch.where(ratio < 0.05, torch.full_like(w_valid, floor), w_valid)
    weights[idx_valid] = w_valid
    return weights


class SceneScaleCalibration(nn.Module):
    """Scale-equivariant scene ruler calibrating canonical unit distance and scene extent."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("scene_center", torch.zeros(3, dtype=torch.float32))
        self.register_buffer("baseline_unit", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("extent_unit", torch.tensor(2.0, dtype=torch.float32))
        self.register_buffer("calibrated", torch.tensor(False, dtype=torch.bool))

    @torch.no_grad()
    def fit_from_seed(self, cam_centers: Tensor, pts3d: Tensor) -> tuple[Tensor, float]:
        """Compute normalization center and canonical distance scale so seed cameras sit at radius ~3.0."""
        n_cam = cam_centers.size(0)
        if n_cam >= 2:
            cc_sub = cam_centers[:: max(1, n_cam // 512)][:512].float() if n_cam > 512 else cam_centers.float()
            dists = torch.cdist(cc_sub, cc_sub)
            nz = dists[dists > 1e-6]
            base_u = float(nz.median().item()) if len(nz) > 0 else 1.0
        else:
            base_u = 1.0
        center = pts3d.median(dim=0).values if len(pts3d) > 0 else cam_centers.mean(dim=0)
        if len(pts3d) > 0 and n_cam >= 1:
            cam_dist = float((cam_centers.float() - center.unsqueeze(0)).norm(dim=-1).median().item())
            world_unit = (cam_dist / 3.0) if cam_dist > 1e-4 else base_u
        else:
            world_unit = base_u
        ext = (
            float((pts3d - center).norm(dim=-1).median().clamp_min(0.25 * world_unit).item())
            if len(pts3d) > 0
            else 2.0 * world_unit
        )
        self.scene_center.copy_(center.detach().float())
        self.baseline_unit.fill_(max(world_unit, 1e-5))
        self.extent_unit.fill_(max(ext, 0.25 * world_unit, 1e-4))
        self.calibrated.fill_(True)
        return self.scene_center, float(self.baseline_unit.item())


def needle_aspect_penalty(log_scales: Tensor, *, max_aspect: float = 6.0) -> Tensor:
    """Surfel-safe needle suppression: penalize 1D needles (`s_max / s_mid > max_aspect`) while preserving thin 2D surface discs.

    Also applies a mild safety floor only on degenerate extreme billboards (`s_max / s_min > max(32, 5*max_aspect)`).
    """
    if log_scales.numel() == 0:
        return log_scales.new_zeros(())
    ls_sorted = torch.sort(log_scales.float(), dim=-1).values
    ls_min, ls_mid, ls_max = ls_sorted[..., 0], ls_sorted[..., 1], ls_sorted[..., 2]
    needle_excess = F.relu((ls_max - ls_mid) - math.log(max(1.5, float(max_aspect))))
    billboard_thresh = max(32.0, 5.0 * float(max_aspect))
    flat_excess = F.relu((ls_max - ls_min) - math.log(billboard_thresh))
    return needle_excess.square().mean() + 0.25 * flat_excess.square().mean()


def near_camera_floater_penalty(
    depths_cam: Tensor,
    visible_mask: Tensor,
    opacities: Tensor,
    *,
    near_radius: float = 0.15,
) -> Tensor:
    """Sync-free near-camera opacity suppression `-log(1 - P(floater))` inside the near-plane danger zone."""
    if depths_cam.numel() == 0 or near_radius <= 0.0:
        return depths_cam.new_zeros(())
    vis_m = visible_mask & torch.isfinite(depths_cam)
    d_safe = torch.where(vis_m, depths_cam.float(), torch.full_like(depths_cam.float(), 1e4))
    p_near = torch.sigmoid((float(near_radius) - d_safe) * 18.0)
    near_w = (vis_m & (d_safe > -0.1) & (p_near > 0.05)).to(opacities.dtype)
    p_floater = (opacities.float() * p_near).clamp(0.0, 0.98)
    return -torch.log((1.0 - p_floater * near_w).clamp_min(1e-4)).sum() / near_w.sum().clamp_min(1.0)


@torch.no_grad()
def classify_conflict_signals(
    pos_vec_acc: Tensor,
    pos_abs_acc: Tensor,
    sh_vec_acc: Tensor,
    sh_abs_acc: Tensor,
    vis_counts: Tensor,
    *,
    pos_grad_thresh: float = 2.0e-4,
    conflict_thresh: float = 0.35,
) -> dict[str, Tensor]:
    """Multi-view gradient conflict attribution separating geometric blur from appearance-only specular shift."""
    cnt = vis_counts.clamp_min(1.0)
    avg_pos_vec = pos_vec_acc.norm(dim=-1) / cnt
    avg_pos_abs = pos_abs_acc / cnt
    pos_conflict = (avg_pos_abs - avg_pos_vec) / avg_pos_abs.clamp_min(1e-6)
    avg_sh_vec = sh_vec_acc.norm(dim=-1) / cnt
    avg_sh_abs = sh_abs_acc / cnt
    sh_conflict = (avg_sh_abs - avg_sh_vec) / avg_sh_abs.clamp_min(1e-6)
    vis_m = vis_counts >= 1.0
    sh_med = avg_sh_abs[vis_m].median() if vis_m.any() else avg_sh_abs.new_zeros(())
    sh_floor = (sh_med * 0.25).clamp_min(1e-7)
    app_only = (
        (avg_pos_abs < float(pos_grad_thresh))
        & ((sh_conflict > min(0.25, float(conflict_thresh))) | (avg_sh_abs > sh_med * 1.8))
        & (avg_sh_abs > sh_floor)
        & vis_m
    )
    geom_conflict = (avg_pos_abs >= float(pos_grad_thresh)) | (
        (pos_conflict > float(conflict_thresh)) & (avg_pos_abs >= 0.5 * float(pos_grad_thresh))
    )
    return {
        "avg_pos_abs": avg_pos_abs,
        "pos_conflict": pos_conflict,
        "avg_sh_abs": avg_sh_abs,
        "sh_conflict": sh_conflict,
        "app_only_mask": app_only,
        "geom_conflict_mask": geom_conflict,
    }
