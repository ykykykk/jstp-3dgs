"""SpatialBlockEngine: 2-phase bounded-memory block training with snake-order Halo Sync and streaming PLY merger."""
import gc
import json
import math
import os
from pathlib import Path

import torch
from torch import Tensor

from ..config import JSTP3DGSConfig
from ..core.geometry import SpatialBlock, estimate_scales_spatial_hash, partition_scene_blocks
from ..core.jstp_priors import SceneScaleCalibration
from ..field.explicit import ExplicitGaussianField
from ..field.ply_io import merge_ply_shards, save_standard_ply
from ..sfm.patchmatch_mvs import (
    PatchMatchMVSResult,
    adapt_mvs_cloud_multiscale_anisotropic,
    load_point_cloud_ply,
    mvs_result_to_gaussian_tensors,
    run_patchmatch_mvs,
)
from .trainer import ConsolidationReport, SceneTrainer
from .visibility_carving import MvsDepthBank


def _order_blocks_snake(blocks: list[SpatialBlock], means_cpu: Tensor) -> list[SpatialBlock]:
    """Order spatial blocks along nearest-neighbor spatial traversal to maximize finished-neighbor Halo Sync."""
    if len(blocks) <= 2:
        return list(blocks)
    p_min = means_cpu.min(dim=0).values
    p_max = means_cpu.max(dim=0).values
    centers: list[Tensor] = []
    for b in blocks:
        lo = torch.where(b.interior_min < -1e8, p_min, b.interior_min)
        hi = torch.where(b.interior_max > 1e8, p_max, b.interior_max)
        centers.append(0.5 * (lo + hi))
    # Start from the block with highest view coverage for strongest initial anchor halo
    start = max(range(len(blocks)), key=lambda i: (len(blocks[i].view_ids), -i))
    order = [start]
    rem = set(range(len(blocks))) - {start}
    while rem:
        cur_c = centers[order[-1]]
        nxt = min(rem, key=lambda j: float((centers[j] - cur_c).square().sum().item()))
        order.append(nxt)
        rem.remove(nxt)
    return [blocks[i] for i in order]


def _extract_boundary_halo_cpu(
    baked_int: dict[str, Tensor],
    blk: SpatialBlock,
    means_global_min: Tensor,
    means_global_max: Tensor,
    *,
    halo_ratio: float,
    max_halo_splats: int = 48_000,
    is_2dgs: bool = False,
) -> dict[str, Tensor]:
    """Extract clean, non-oversized refined interior Gaussians near a block's faces for fast Halo Sync."""
    m = baked_int["means"]
    n = int(m.size(0))
    if n == 0:
        return {k: v[:0] for k, v in baked_int.items()}
    lo = torch.where(blk.interior_min < -1e8, means_global_min, blk.interior_min)
    hi = torch.where(blk.interior_max > 1e8, means_global_max, blk.interior_max)
    span = (hi - lo).clamp_min(1e-3)
    band = max(0.10, float(halo_ratio) * 1.15) * span

    # Select points within `band` of any finite (non-outermost) interior boundary face
    near_face = torch.zeros(n, dtype=torch.bool)
    for ax in range(3):
        if float(blk.interior_min[ax].item()) > -1e8:
            near_face |= (m[:, ax] - blk.interior_min[ax]) <= band[ax]
        if float(blk.interior_max[ax].item()) < 1e8:
            near_face |= (blk.interior_max[ax] - m[:, ax]) <= band[ax]

    # Strictly filter out giant sky/overdraw blobs & near-invisible fog before syncing into neighbor blocks!
    sc_all = torch.exp(baked_int["log_scales"].float().clamp(-10.0, 4.5))
    s_max = sc_all[:, :2].max(dim=-1).values if is_2dgs else sc_all.max(dim=-1).values
    s_med = float(s_max.median().item()) if n > 0 else 0.05
    max_halo_s = max(0.08, 8.0 * s_med)
    op_all = torch.sigmoid(baked_int["opacity_logits"].reshape(-1).float())
    clean_face = near_face & (s_max <= max_halo_s) & (op_all >= 0.12)
    idx = clean_face.nonzero(as_tuple=False).squeeze(-1)
    if idx.numel() == 0:
        idx = (near_face & (s_max <= max(0.25, 16.0 * s_med))).nonzero(as_tuple=False).squeeze(-1)
    if idx.numel() > max_halo_splats:
        # Spatially stratified uniform selection over solid boundary splats (prevents clumped gaps near seams)
        solid_idx = idx[op_all[idx] >= 0.25]
        pool_h = solid_idx if solid_idx.numel() >= max_halo_splats else idx
        pick_h = torch.linspace(0, int(pool_h.numel()) - 1, steps=int(max_halo_splats)).long()
        idx = pool_h[pick_h]
        area_ratio = float(pool_h.numel()) / float(max(1, int(max_halo_splats)))
    else:
        area_ratio = 1.0

    sh_dc = baked_int["sh_dc"][idx]
    sh_rest = baked_int["sh_rest"][idx]
    sh_coeffs = torch.cat((sh_dc, sh_rest), dim=1) if sh_rest.numel() > 0 else sh_dc
    ls_h = baked_int["log_scales"][idx].clone()
    if area_ratio > 1.15:
        # Gentle area-preserving tangent dilation so subsampled neighbor halo stays watertight across the seam
        pad_log = 0.35 * math.log(min(4.0, area_ratio))
        if is_2dgs:
            ls_h[:, :2] = (ls_h[:, :2] + pad_log).clamp(-10.0, 4.5)
        else:
            # Dilate the two largest (tangent) axes while preserving thin normal axis
            min_ax = ls_h.argmin(dim=-1)
            row_i = torch.arange(ls_h.size(0), device=ls_h.device)
            ls_h = (ls_h + pad_log).clamp(-10.0, 4.5)
            ls_h[row_i, min_ax] = (ls_h[row_i, min_ax] - pad_log).clamp(-10.0, 4.5)
    return {
        "means": baked_int["means"][idx].contiguous(),
        "quats": baked_int["quats"][idx].contiguous(),
        "log_scales": ls_h.contiguous(),
        "opacity_logits": baked_int["opacity_logits"][idx].contiguous(),
        "sh_coeffs": sh_coeffs.contiguous(),
        "interior_min": blk.interior_min.clone(),
        "interior_max": blk.interior_max.clone(),
    }


@torch.no_grad()
def _calibrate_global_exposure_from_mvs(
    images,
    field,
    dense_mvs: PatchMatchMVSResult,
    train_views: list[int],
    *,
    dev: torch.device,
) -> tuple[Tensor, Tensor, dict[str, float]]:
    """Fast, outlier-immune global per-view exposure calibration from multi-view fused MVS surface colors.

    Calibrates `(exp_gain, exp_bias)` ONCE globally across all training views before multi-block training so every
    spatial block shares identical frozen exposure parameters — completely eliminating block-boundary brightness seams!
    """
    from concurrent.futures import ThreadPoolExecutor

    import numpy as np
    from PIL import Image

    n_views = int(field.num_views)
    gain_out = torch.ones((n_views, 3), dtype=torch.float32)
    bias_out = torch.zeros((n_views, 3), dtype=torch.float32)
    n_pts = int(dense_mvs.means.size(0))
    if n_pts < 256 or len(train_views) < 4:
        return gain_out, bias_out, {"calibrated_views": 0.0, "gain_std": 0.0, "bias_std": 0.0}

    n_sub = min(140_000, n_pts)
    pick_m = torch.linspace(0, n_pts - 1, steps=n_sub).long() if n_pts > n_sub else torch.arange(n_pts)
    p_m = dense_mvs.means[pick_m].to(device=dev, dtype=torch.float32)
    c_m = dense_mvs.colors[pick_m].to(device=dev, dtype=torch.float32).clamp(0.0, 1.0)

    orig_w, orig_h = int(images.width), int(images.height)
    sc_th = min(1.0, 640.0 / float(max(1, orig_w, orig_h)))
    tw = max(32, int(round(orig_w * sc_th)))
    th = max(32, int(round(orig_h * sc_th)))
    K_full = field.view_K(orig_w, orig_h).detach().to(dev, dtype=torch.float32)
    fx = float(K_full[0, 0].item()) * (float(tw) / float(orig_w))
    fy = float(K_full[1, 1].item()) * (float(th) / float(orig_h))
    cx = float(K_full[0, 2].item()) * (float(tw) / float(orig_w))
    cy = float(K_full[1, 2].item()) * (float(th) / float(orig_h))
    bx_lo, bx_hi = int(0.06 * tw), int(0.94 * tw)
    by_lo, by_hi = int(0.06 * th), int(0.94 * th)

    use_fast_draft = (
        hasattr(images, "items")
        and len(images.items) >= n_views
        and max(orig_w, orig_h) > 1600
        and Path(images.items[train_views[0]].path).is_file()
    )

    def _load_thumb_np(vid: int) -> tuple[int, np.ndarray | None]:
        try:
            if use_fast_draft:
                with Image.open(images.items[vid].path) as im:
                    im.draft("RGB", (tw, th))
                    if im.mode != "RGB":
                        im = im.convert("RGB")
                    if im.size != (tw, th):
                        im = im.resize((tw, th), Image.BILINEAR)
                    return vid, np.asarray(im, dtype=np.float32) * (1.0 / 255.0)
            q_t = images.get_rgb(vid, "quarter", torch.device("cpu")).float()
            if int(q_t.size(1)) != tw or int(q_t.size(0)) != th:
                q_t = torch.nn.functional.interpolate(
                    q_t.permute(2, 0, 1).unsqueeze(0), size=(th, tw), mode="bilinear", align_corners=False
                )[0].permute(1, 2, 0)
            return vid, q_t.numpy()
        except Exception:
            return vid, None

    cal_vids: list[int] = []
    if use_fast_draft:
        with ThreadPoolExecutor(max_workers=12) as pool:
            thumb_iter = list(pool.map(_load_thumb_np, train_views))
    else:
        thumb_iter = [_load_thumb_np(v) for v in train_views]

    for vid, arr_np in thumb_iter:
        if arr_np is None:
            continue
        T_v = field.view_pose_w2c(vid).detach().to(dev, dtype=torch.float32)
        pc = p_m @ T_v[:3, :3].t() + T_v[:3, 3].unsqueeze(0)
        z = pc[:, 2]
        vz = z > 0.05
        if not vz.any():
            continue
        u = (fx * (pc[vz, 0] / z[vz]) + cx).long()
        vv = (fy * (pc[vz, 1] / z[vz]) + cy).long()
        ok = (u >= bx_lo) & (u < bx_hi) & (vv >= by_lo) & (vv < by_hi)
        if int(ok.sum().item()) < 200:
            continue
        u_ok, v_ok, z_ok = u[ok], vv[ok], z[vz][ok]
        c_ok = c_m[vz][ok]
        # Z-buffer front-surface filter (descending depth overwrite -> strictly front-most surface per thumbnail pixel!)
        lin = v_ok * tw + u_ok
        ord_d = torch.argsort(z_ok, descending=True)
        front_idx = torch.full((th * tw,), -1, device=dev, dtype=torch.long)
        front_idx[lin[ord_d]] = ord_d
        valid_f = front_idx >= 0
        if int(valid_f.sum().item()) < 200:
            continue
        pix_sel = valid_f.nonzero(as_tuple=False).squeeze(-1)
        pt_sel = front_idx[pix_sel]
        arr_t = torch.from_numpy(arr_np).to(dev, dtype=torch.float32).reshape(-1, 3)
        y_rgb = arr_t[pix_sel]
        x_rgb = c_ok[pt_sel]
        # Reject single-view transient occluders (drone landing gear, moving cars) & saturated extremes
        xm = x_rgb.mean(dim=-1)
        inl = ((y_rgb - x_rgb).abs().mean(dim=-1) < 0.14) & (xm > 0.06) & (xm < 0.94)
        if int(inl.sum().item()) < 160:
            continue
        xi = x_rgb[inl]
        yi = y_rgb[inl]
        mx = xi.median(dim=0).values
        my = yi.median(dim=0).values
        dx = xi - mx.unsqueeze(0)
        dy = yi - my.unsqueeze(0)
        var_x = (dx * dx).mean(dim=0).clamp_min(0.008)
        lam = 0.25 * var_x  # Gentle L2 shrinkage toward identity gain=1.0
        g_v = ((dx * dy).mean(dim=0) + lam) / ((dx * dx).mean(dim=0) + lam)
        b_v = 0.65 * (my - g_v * mx)
        gain_out[vid] = g_v.clamp(0.88, 1.14).cpu()
        bias_out[vid] = b_v.clamp(-0.05, 0.05).cpu()
        cal_vids.append(vid)

    if len(cal_vids) >= 4:
        ci = torch.as_tensor(cal_vids, dtype=torch.long)
        g_mean = gain_out[ci].mean(dim=0, keepdim=True).clamp(0.85, 1.15)
        b_mean = bias_out[ci].mean(dim=0, keepdim=True)
        gain_out[ci] = (gain_out[ci] / g_mean).clamp(0.88, 1.14)
        bias_out[ci] = (bias_out[ci] - b_mean).clamp(-0.05, 0.05)
        g_std = float(gain_out[ci].std().item())
        b_std = float(bias_out[ci].std().item())
        # Keep exact identity (1, 0) for genuinely constant-exposure manual captures
        if g_std < 0.008 and b_std < 0.006:
            gain_out.fill_(1.0)
            bias_out.zero_()
            g_std, b_std = 0.0, 0.0
    else:
        g_std, b_std = 0.0, 0.0

    del p_m, c_m
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return gain_out, bias_out, {"calibrated_views": float(len(cal_vids)), "gain_std": g_std, "bias_std": b_std}


def _boxes_overlap(a_min: Tensor, a_max: Tensor, b_min: Tensor, b_max: Tensor) -> bool:
    return bool(((a_min <= b_max) & (b_min <= a_max)).all().item())


class SpatialBlockEngine:
    """Bounded-memory multi-block 3DGS engine with CoarseScaffold, snake-order Halo Sync, and streaming PLY merge."""

    def __init__(self, cfg: JSTP3DGSConfig):
        self.cfg = cfg

    def consolidate_blocks(
        self,
        field,
        images,
        cal: SceneScaleCalibration,
        *,
        admitted_views: list[int],
        out_dir: Path,
        anchor_view: int | None = None,
        stage2_reproj_px: float | None = None,
        track_anchors: dict[int, tuple[Tensor, Tensor]] | None = None,
        stop_after_blocks: int = 0,
        eval_heldout_align: bool = True,
    ) -> tuple[ConsolidationReport, Path]:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        dev = images.device
        is_2dgs = getattr(self.cfg, "surface_mode", "3dgs") == "2dgs"
        ext_val = max(1.0, float(cal.extent_unit.item() / cal.baseline_unit.item()))

        global_held_set = (
            {v for v in admitted_views if v % self.cfg.holdout_every == (int(self.cfg.holdout_offset) % self.cfg.holdout_every)}
            if (self.cfg.holdout_every > 0 and len(admitted_views) >= 4)
            else set()
        )
        global_train_views = [v for v in admitted_views if v not in global_held_set] or list(admitted_views)

        # Stage 2.5: Photogrammetry-First Dense Surface Seeding (external --init-ply OR built-in GPU PatchMatch MVS)
        dense_mvs: PatchMatchMVSResult | None = None
        mvs_depth_bank: MvsDepthBank | None = None
        mvs_initialized = False
        init_ply_str = str(getattr(self.cfg, "init_ply_path", "") or "").strip()
        if init_ply_str:
            p_ext, n_ext, c_ext = load_point_cloud_ply(init_ply_str)
            if p_ext.size(0) >= 64:
                with torch.no_grad():
                    if n_ext is None:
                        cam_cs = torch.stack(
                            [-(field.view_pose_w2c(v).detach().cpu()[:3, :3].t() @ field.view_pose_w2c(v).detach().cpu()[:3, 3]) for v in global_train_views],
                            dim=0,
                        )
                        cam_sub = cam_cs[:: max(1, cam_cs.size(0) // 128)][:128]
                        n_list = []
                        for s0 in range(0, p_ext.size(0), 100_000):
                            s1 = min(p_ext.size(0), s0 + 100_000)
                            nn_c = torch.cdist(p_ext[s0:s1], cam_sub).argmin(dim=-1)
                            n_list.append(torch.nn.functional.normalize(cam_sub[nn_c] - p_ext[s0:s1], dim=-1))
                        n_ext = torch.cat(n_list, dim=0)
                    else:
                        n_ext = torch.nn.functional.normalize(n_ext.float(), dim=-1)
                    # Estimate local spacing scale from spatial hash on subsampled cloud
                    sub_p = p_ext[:: max(1, p_ext.size(0) // 200_000)].to(dev)
                    ls_sub = estimate_scales_spatial_hash(sub_p, ext_val)
                    s_med_ext = float(torch.exp(ls_sub[:, 0].median()).clamp(min=0.0002 * ext_val, max=0.03 * ext_val).item())
                    sc_ext = torch.full((p_ext.size(0),), s_med_ext, dtype=torch.float32)
                    del sub_p, ls_sub
                dense_mvs = PatchMatchMVSResult(
                    means=p_ext.float().cpu(),
                    normals=n_ext.float().cpu(),
                    colors=c_ext.float().cpu(),
                    scales_xy=sc_ext,
                    verified_depths={},
                    mvs_width=0,
                    mvs_height=0,
                    num_keyframes=0,
                    elapsed_s=0.0,
                    dense_ply_path=Path(init_ply_str),
                )
                mvs_initialized = True
                print(
                    f"[Stage 2.5 ExternalPLY] initialized {p_ext.size(0):,} photogrammetry points from {init_ply_str}",
                    flush=True,
                )
        elif (
            bool(getattr(self.cfg, "patchmatch_mvs", True))
            and dev.type == "cuda"
            and len(global_train_views) >= 8
            and max(images.width, images.height) >= 160
        ):
            max_mvs_pts = min(16_000_000, max(350_000, int(self.cfg.max_gaussians)))
            try:
                mvs_res = run_patchmatch_mvs(
                    images,
                    field,
                    global_train_views,
                    ext=ext_val,
                    max_side=int(getattr(self.cfg, "mvs_max_side", 1600)),
                    max_keyframes=int(getattr(self.cfg, "mvs_max_keyframes", 160)),
                    num_src=int(getattr(self.cfg, "mvs_num_src", 6)),
                    max_dense_points=max_mvs_pts,
                    out_dir=out_dir,
                    resume=bool(self.cfg.resume),
                    seed=int(self.cfg.seed),
                    dev=dev,
                )
                if mvs_res.means.size(0) >= 1000:
                    # Supplement extreme outer flight-perimeter gaps (where MVS overlap < 2) with cleaned Stage 2 SfM landmarks
                    # strictly outside occupied MVS coarse cells (zero interior redundancy, zero outer-edge voids!)
                    try:
                        from ..sfm.tracks import clean_sparse_point_cloud

                        sfm_p = field.means.detach().float().to(dev)
                        if sfm_p.size(0) >= 64:
                            poses_s = torch.stack([field.view_pose_w2c(v).detach().to(dev) for v in global_train_views], dim=0)
                            cl_s = clean_sparse_point_cloud(sfm_p, poses_s, ext=ext_val, min_keep_frac=0.85)
                            sfm_c = sfm_p[cl_s] if int(cl_s.sum().item()) >= 32 else sfm_p
                            cell_s = max(0.015 * ext_val, float(mvs_res.scales_xy[:: max(1, mvs_res.scales_xy.size(0) // 100_000)].median().item()) * 12.0)
                            p_ref_s = mvs_res.means[:: max(1, mvs_res.means.size(0) // 100_000)].median(dim=0).values.to(dev)
                            # Hash occupied coarse cells of MVS cloud
                            m_sub = mvs_res.means[:: max(1, mvs_res.means.size(0) // 1_500_000)].to(dev)
                            gm = torch.floor((m_sub - p_ref_s.unsqueeze(0)) / cell_s).long()
                            km = (gm[:, 0] + 524_288).clamp(0, 1_048_575) + ((gm[:, 1] + 524_288).clamp(0, 1_048_575) << 20) + ((gm[:, 2] + 524_288).clamp(0, 1_048_575) << 40)
                            km_u = torch.unique(km)
                            gs = torch.floor((sfm_c - p_ref_s.unsqueeze(0)) / cell_s).long()
                            ks = (gs[:, 0] + 524_288).clamp(0, 1_048_575) + ((gs[:, 1] + 524_288).clamp(0, 1_048_575) << 20) + ((gs[:, 2] + 524_288).clamp(0, 1_048_575) << 40)
                            pos_s = torch.searchsorted(km_u, ks).clamp(0, max(0, int(km_u.numel()) - 1))
                            miss_s = (km_u[pos_s] != ks)
                            if miss_s.any():
                                p_gap = sfm_c[miss_s]
                                idx_gap = cl_s.nonzero(as_tuple=False).squeeze(-1)[miss_s] if int(cl_s.sum().item()) >= 32 else miss_s.nonzero(as_tuple=False).squeeze(-1)
                                c_gap = (0.5 + 0.28209479177387814 * field.sh_dc.detach().float().to(dev)[idx_gap, 0, :]).clamp(0.0, 1.0)
                                cam_cs_s = -torch.einsum("nji,nj->ni", poses_s[:, :3, :3].float(), poses_s[:, :3, 3].float())
                                cam_sub_s = cam_cs_s[:: max(1, cam_cs_s.size(0) // 128)][:128]
                                nn_gap = torch.cdist(p_gap, cam_sub_s).argmin(dim=-1)
                                n_gap = torch.nn.functional.normalize(cam_sub_s[nn_gap] - p_gap, dim=-1)
                                sc_gap = (1.8 * torch.exp(estimate_scales_spatial_hash(p_gap, ext_val)[:, 0])).clamp(min=0.002 * ext_val, max=0.045 * ext_val)
                                mvs_res = PatchMatchMVSResult(
                                    means=torch.cat((mvs_res.means, p_gap.cpu()), dim=0),
                                    normals=torch.cat((mvs_res.normals, n_gap.cpu()), dim=0),
                                    colors=torch.cat((mvs_res.colors, c_gap.cpu()), dim=0),
                                    scales_xy=torch.cat((mvs_res.scales_xy, sc_gap.cpu()), dim=0),
                                    verified_depths=mvs_res.verified_depths,
                                    mvs_width=mvs_res.mvs_width,
                                    mvs_height=mvs_res.mvs_height,
                                    num_keyframes=mvs_res.num_keyframes,
                                    elapsed_s=mvs_res.elapsed_s,
                                    dense_ply_path=mvs_res.dense_ply_path,
                                )
                                print(
                                    f"[Stage 2.5 PerimeterFill] supplemented +{p_gap.size(0):,} cleaned outer-edge SfM landmarks (total={mvs_res.means.size(0):,})",
                                    flush=True,
                                )
                            del m_sub, km, km_u
                    except Exception:
                        pass
                    dense_mvs = mvs_res
                    mvs_initialized = True
                    if mvs_res.verified_depths:
                        mvs_depth_bank = MvsDepthBank(
                            depths_cpu=mvs_res.verified_depths,
                            mvs_width=mvs_res.mvs_width,
                            mvs_height=mvs_res.mvs_height,
                            orig_width=images.width,
                            orig_height=images.height,
                        )
            except Exception as exc:
                print(f"[Stage 2.5 PatchMatch-MVS Warning] falling back to DirectSurfel: {exc!r}", flush=True)

        if self.cfg.num_spatial_blocks > 0:
            n_blocks = int(self.cfg.num_spatial_blocks)
        else:
            is_huge_res = (images.width * images.height) > 4_000_000
            if len(admitted_views) < 48 and self.cfg.max_gaussians <= 4_000_000 and not is_huge_res:
                n_blocks = 1
            else:
                n_blocks = max(1, math.ceil(self.cfg.max_gaussians / max(1, self.cfg.block_max_gaussians)))
                if len(admitted_views) < 48 and not is_huge_res:
                    n_blocks = min(n_blocks, 2)

        # Convert raw uniform dense_mvs cloud into curvature/texture-adaptive multi-scale anisotropic Gaussians ONCE globally!
        adapted_mvs: dict[str, object] | None = None
        if mvs_initialized and dense_mvs is not None:
            res_ratio_g = (
                float(max(images.width, images.height)) / float(max(1, dense_mvs.mvs_width, dense_mvs.mvs_height))
                if dense_mvs.mvs_width > 0
                else 1.0
            )
            # Target ~68% of total max_gaussians globally (leaves rich ADC headroom while keeping 100% of flat ellipses!)
            max_adapt_pts = max(1000, int(0.68 * float(self.cfg.max_gaussians)))
            adapted_mvs = adapt_mvs_cloud_multiscale_anisotropic(
                dense_mvs,
                ext=ext_val,
                max_out_points=max_adapt_pts,
                res_ratio=res_ratio_g,
                is_2dgs=is_2dgs,
                init_opacity_logit=0.85,
                device=dev,
            )

        if n_blocks <= 1:
            anc_nrm_single: Tensor | None = None
            if mvs_initialized and adapted_mvs is not None:
                m_ad: Tensor = adapted_mvs["means"]  # type: ignore[assignment]
                n_ad: Tensor = adapted_mvs["normals"]  # type: ignore[assignment]
                q_ad: Tensor = adapted_mvs["quats"]  # type: ignore[assignment]
                ls_ad: Tensor = adapted_mvs["log_scales"]  # type: ignore[assignment]
                op_ad: Tensor = adapted_mvs["opacity_logits"]  # type: ignore[assignment]
                dc_ad: Tensor = adapted_mvs["sh_dc"]  # type: ignore[assignment]
                k_rest_s = max(0, (int(field.sh_degree) + 1) ** 2 - 1)
                sh_rest_s = torch.zeros((m_ad.size(0), k_rest_s, 3), device=dev, dtype=torch.float32)
                field.replace_gaussian_tensors(
                    m_ad.to(dev), q_ad.to(dev), ls_ad.to(dev), op_ad.to(dev), dc_ad.to(dev), sh_rest_s
                )
                anc_nrm_single = n_ad.to(dev)
                del sh_rest_s
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
            single_ckpt = (out_dir / "stage3_single" / "step_ckpt.pt") if self.cfg.resume else None
            rep = SceneTrainer(self.cfg).consolidate(
                field,
                images,
                cal,
                admitted_views=admitted_views,
                anchor_view=anchor_view,
                ckpt_path=single_ckpt,
                block_label="Single",
                stage2_reproj_px=stage2_reproj_px,
                track_anchors=track_anchors,
                eval_heldout_align=eval_heldout_align,
                mvs_depth_bank=mvs_depth_bank,
                anchor_normals_init=anc_nrm_single,
                mvs_initialized=mvs_initialized,
            )
            baked = field.bake_to_standard_gaussians(chunk_size=65536)
            ply_path = save_standard_ply(out_dir / "scene.ply", baked)
            return rep, ply_path

        shards_dir = out_dir / "stage3_blocks"
        shards_dir.mkdir(parents=True, exist_ok=True)
        coarse_baked: dict[str, Tensor] | None = None
        coarse_sh_all: Tensor | None = None
        mvs_ctx_cpu: dict[str, Tensor] | None = None

        # Phase 1: When Dense PatchMatch MVS initialized the scene, skip CoarseScaffold blur-fest and build a crisp
        # exterior context shell (~360k solid multi-scale surface splats) preserving ALL coarse flat roof ellipses!
        if mvs_initialized and adapted_mvs is not None:
            m_ad_all: Tensor = adapted_mvs["means"]  # type: ignore[assignment]
            q_ad_all: Tensor = adapted_mvs["quats"]  # type: ignore[assignment]
            ls_ad_all: Tensor = adapted_mvs["log_scales"]  # type: ignore[assignment]
            op_ad_all: Tensor = adapted_mvs["opacity_logits"]  # type: ignore[assignment]
            dc_ad_all: Tensor = adapted_mvs["sh_dc"]  # type: ignore[assignment]
            fl_ad_all: Tensor = adapted_mvs["is_coarse_flat"]  # type: ignore[assignment]
            n_mvs_all = int(m_ad_all.size(0))
            n_ctx_cap = min(n_mvs_all, 360_000)
            if n_mvs_all > n_ctx_cap:
                flat_ids = fl_ad_all.nonzero(as_tuple=False).squeeze(-1)
                det_ids = (~fl_ad_all).nonzero(as_tuple=False).squeeze(-1)
                n_fl_take = min(int(flat_ids.numel()), n_ctx_cap // 2)
                p_fl = flat_ids[torch.linspace(0, int(flat_ids.numel()) - 1, steps=n_fl_take).long()] if n_fl_take > 0 else flat_ids[:0]
                n_dt_take = max(0, n_ctx_cap - n_fl_take)
                p_dt = det_ids[torch.linspace(0, int(det_ids.numel()) - 1, steps=min(n_dt_take, int(det_ids.numel()))).long()] if (n_dt_take > 0 and det_ids.numel() > 0) else det_ids[:0]
                pick_ctx = torch.cat((p_fl, p_dt), dim=0)
                ls_ctx = ls_ad_all[pick_ctx].clone()
                # Gentle area-preserving scale boost on subsampled detail context points so exterior renders watertightly
                if p_dt.numel() > 0 and det_ids.numel() > p_dt.numel():
                    pad_dt = 0.48 * math.log(min(64.0, float(det_ids.numel()) / float(max(1, int(p_dt.numel())))))
                    ls_ctx[n_fl_take:, :2] = (ls_ctx[n_fl_take:, :2] + pad_dt).clamp_max(math.log(max(1e-4, 0.035 * ext_val)))
                if p_fl.numel() > 0 and flat_ids.numel() > p_fl.numel():
                    pad_fl = 0.48 * math.log(min(16.0, float(flat_ids.numel()) / float(max(1, int(p_fl.numel())))))
                    ls_ctx[:n_fl_take, :2] = (ls_ctx[:n_fl_take, :2] + pad_fl).clamp_max(math.log(max(1e-4, 0.05 * ext_val)))
            else:
                pick_ctx = torch.arange(n_mvs_all)
                ls_ctx = ls_ad_all
            mvs_ctx_cpu = {
                "means": m_ad_all[pick_ctx].contiguous(),
                "quats": q_ad_all[pick_ctx].contiguous(),
                "log_scales": ls_ctx.contiguous(),
                "opacity_logits": op_ad_all[pick_ctx].contiguous(),
                "sh_coeffs": dc_ad_all[pick_ctx].contiguous(),
            }
        elif self.cfg.block_coarse_steps > 0:
            coarse_ckpt = shards_dir / "coarse_scaffold.pt"
            resumed_coarse = False
            if self.cfg.resume and coarse_ckpt.is_file():
                try:
                    cs = torch.load(coarse_ckpt, map_location="cpu", weights_only=False)
                    if cs.get("field_type", "explicit") == "explicit" and "field" in cs:
                        field.load_checkpoint_payload(cs["field"], dev)
                        resumed_coarse = True
                        print(f"[Stage 3/3 CoarseScaffold] resumed from {coarse_ckpt.name} (G={field.num_gaussians})", flush=True)
                    del cs
                except Exception as exc:
                    print(f"[Stage 3/3 CoarseScaffold Warning] failed to load {coarse_ckpt.name}: {exc!r} (retraining)", flush=True)
                    resumed_coarse = False

            if not resumed_coarse:
                coarse_cfg = self.cfg.with_overrides(
                    num_spatial_blocks=1,
                    max_gaussians=self.cfg.block_coarse_max_gaussians,
                    consolidation_steps=self.cfg.block_coarse_steps,
                    adc_until_step=max(1, int(0.75 * self.cfg.block_coarse_steps)),
                    coarse_warmup_frac=0.0,
                    progressive_sh=True,
                    mcmc_growth_ratio=max(0.12, self.cfg.mcmc_growth_ratio),
                )
                coarse_step_ckpt = (shards_dir / "coarse_step_ckpt.pt") if self.cfg.resume else None
                SceneTrainer(coarse_cfg).consolidate(
                    field,
                    images,
                    cal,
                    admitted_views=admitted_views,
                    anchor_view=anchor_view,
                    ckpt_path=coarse_step_ckpt,
                    block_label="CoarseScaffold",
                    stage2_reproj_px=stage2_reproj_px,
                    track_anchors=track_anchors,
                    eval_heldout_align=False,
                )
                if self.cfg.resume:
                    cs_tmp = coarse_ckpt.with_name(coarse_ckpt.name + ".tmp")
                    torch.save({"field_type": "explicit", "field": field.checkpoint_payload_cpu()}, cs_tmp)
                    os.replace(cs_tmp, coarse_ckpt)

            with torch.no_grad():
                baked_gpu = field.bake_to_standard_gaussians(chunk_size=65536)
                coarse_baked = {k: v.detach().cpu() for k, v in baked_gpu.items()}
                del baked_gpu
                coarse_sh_all = (
                    torch.cat((coarse_baked["sh_dc"], coarse_baked["sh_rest"]), dim=1)
                    if (field.k_sh > 1 and coarse_baked["sh_rest"].numel() > 0)
                    else coarse_baked["sh_dc"]
                )
                if dev.type == "cuda":
                    torch.cuda.empty_cache()

        poses_cpu = {vid: field.view_pose_w2c(vid).detach().cpu() for vid in admitted_views}
        if mvs_initialized and adapted_mvs is not None:
            means_cpu = adapted_mvs["means"]  # type: ignore[assignment]
        elif mvs_initialized and dense_mvs is not None:
            means_cpu = dense_mvs.means
        elif coarse_baked is not None:
            means_cpu = coarse_baked["means"]
        else:
            means_cpu = field.means.detach().cpu()
        means_g_min, means_g_max = means_cpu.min(dim=0).values, means_cpu.max(dim=0).values
        K_part = field.view_K(images.width, images.height).detach().cpu()
        blocks = partition_scene_blocks(
            means_cpu,
            poses_cpu,
            num_blocks=n_blocks,
            halo_ratio=self.cfg.block_halo_ratio,
            K=K_part,
            image_size=(images.width, images.height),
        )
        ordered_blocks = _order_blocks_snake(blocks, means_cpu)
        blk_int_cnts = [
            int(((means_cpu >= b.interior_min.view(1, 3)) & (means_cpu < b.interior_max.view(1, 3))).all(dim=-1).sum().item())
            for b in ordered_blocks
        ]
        print(
            f"[Stage 3/3 BlockPartition+SnakeHaloSync] {len(ordered_blocks)} blocks | "
            f"order={[b.block_id for b in ordered_blocks]} | int_pts={blk_int_cnts} | views={[len(b.view_ids) for b in ordered_blocks]}",
            flush=True,
        )

        manifest_path = shards_dir / "manifest.json"
        completed: dict[int, dict] = {}
        if self.cfg.resume and manifest_path.exists():
            try:
                old_mf = json.loads(manifest_path.read_text(encoding="utf-8"))
                for rec in old_mf.get("blocks", []):
                    sp = Path(rec["shard"])
                    if not sp.is_file():
                        sp = shards_dir / sp.name
                    if sp.is_file():
                        completed[int(rec["block_id"])] = {**rec, "shard": sp.name}
            except Exception as exc:
                print(f"[Stage 3/3 Manifest Warning] failed to load {manifest_path.name}: {exc!r} (restarting manifest)", flush=True)
                completed = {}

        snap = field.checkpoint_payload_cpu()
        init_focal = float(torch.exp(snap["log_focal"][0]).item())
        k1_f, k2_f = float(snap["distortion"][0].item()), float(snap["distortion"][1].item())
        admitted_set = set(admitted_views)
        block_by_id = {b.block_id: b for b in blocks}

        agg_stats = {
            "adc_events": 0, "geom_splits": 0, "geom_clones": 0, "pruned": 0,
            "mcmc_relocated": 0, "app_conflict_boosts": 0,
            "psnr_sum": 0.0, "heldout_psnr_list": [], "heldout_aligned_list": [],
            "alpha_sum": 0.0, "peak_vram": 0.0, "backend_used": "torch_tile", "batch_views": 1,
            "gpu_util_means": [], "gpu_util_maxs": [], "mem_util_means": [], "power_means": [],
        }
        shard_paths: list[Path] = []
        finished_ids: set[int] = set(completed.keys())
        blocks_trained_now = 0
        # Calibrate global per-view exposure ONCE across all training views when skipping CoarseScaffold,
        # then strictly freeze exposure inside every spatial block so adjacent blocks NEVER develop brightness seams!
        exp_cache_p = shards_dir / "exposure_shared.pt"
        if field.use_exposure and mvs_initialized and dense_mvs is not None:
            loaded_global_exp = False
            if self.cfg.resume and exp_cache_p.is_file():
                try:
                    ec = torch.load(exp_cache_p, map_location="cpu", weights_only=False)
                    if bool(ec.get("global_mvs_calibrated", False)) and ec["exp_gain"].shape == snap["exp_gain"].shape:
                        snap["exp_gain"] = ec["exp_gain"]
                        snap["exp_bias"] = ec["exp_bias"]
                        field.exp_gain.data.copy_(snap["exp_gain"].to(field.exp_gain.device))
                        field.exp_bias.data.copy_(snap["exp_bias"].to(field.exp_bias.device))
                        loaded_global_exp = True
                except Exception:
                    loaded_global_exp = False
            if not loaded_global_exp:
                eg_g, eb_g, exp_st = _calibrate_global_exposure_from_mvs(
                    images, field, dense_mvs, global_train_views, dev=dev
                )
                snap["exp_gain"] = eg_g
                snap["exp_bias"] = eb_g
                field.exp_gain.data.copy_(eg_g.to(field.exp_gain.device))
                field.exp_bias.data.copy_(eb_g.to(field.exp_bias.device))
                print(
                    f"[Stage 3/3 GlobalExposure] calibrated {int(exp_st['calibrated_views'])} views from multi-view MVS "
                    f"(gain_std={exp_st['gain_std']:.4f}, bias_std={exp_st['bias_std']:.4f}; frozen across all blocks)",
                    flush=True,
                )
                if self.cfg.resume:
                    ec_tmp = exp_cache_p.with_name(exp_cache_p.name + ".tmp")
                    torch.save({"exp_gain": eg_g, "exp_bias": eb_g, "global_mvs_calibrated": True}, ec_tmp)
                    os.replace(ec_tmp, exp_cache_p)

        for seq_pos, blk in enumerate(ordered_blocks):
            shard_p = shards_dir / f"block_{blk.block_id:03d}.ply"
            halo_p = shards_dir / f"block_{blk.block_id:03d}_halo.pt"
            if blk.block_id in completed and shard_p.is_file():
                rec = completed[blk.block_id]
                shard_paths.append(shard_p)
                agg_stats["adc_events"] += int(rec.get("adc_events", 0))
                agg_stats["geom_splits"] += int(rec.get("geom_splits", 0))
                agg_stats["geom_clones"] += int(rec.get("geom_clones", 0))
                agg_stats["pruned"] += int(rec.get("pruned", 0))
                agg_stats["mcmc_relocated"] += int(rec.get("mcmc_relocated", 0))
                agg_stats["app_conflict_boosts"] += int(rec.get("app_conflict_boosts", 0))
                agg_stats["psnr_sum"] += float(rec.get("train_psnr", 0.0))
                if rec.get("heldout_psnr") is not None:
                    agg_stats["heldout_psnr_list"].append(float(rec["heldout_psnr"]))
                if rec.get("heldout_psnr_pose_aligned") is not None:
                    agg_stats["heldout_aligned_list"].append(float(rec["heldout_psnr_pose_aligned"]))
                agg_stats["alpha_sum"] += float(rec.get("mean_alpha", 1.0))
                agg_stats["peak_vram"] = max(agg_stats["peak_vram"], float(rec.get("peak_vram_mb", 0.0)))
                agg_stats["backend_used"] = str(rec.get("backend_used", agg_stats["backend_used"]))
                agg_stats["batch_views"] = max(agg_stats["batch_views"], int(rec.get("batch_views", 1)))
                u_rec = rec.get("gpu_util_summary") or {}
                if u_rec.get("gpu_util_mean_pct") is not None:
                    agg_stats["gpu_util_means"].append(float(u_rec["gpu_util_mean_pct"]))
                if u_rec.get("gpu_util_max_pct") is not None:
                    agg_stats["gpu_util_maxs"].append(float(u_rec["gpu_util_max_pct"]))
                if u_rec.get("mem_util_mean_pct") is not None:
                    agg_stats["mem_util_means"].append(float(u_rec["mem_util_mean_pct"]))
                if u_rec.get("power_mean_w") is not None:
                    agg_stats["power_means"].append(float(u_rec["power_mean_w"]))
                continue

            hmin, hmax = blk.halo_min.view(1, 3), blk.halo_max.view(1, 3)
            src_means_pool = (
                adapted_mvs["means"]  # type: ignore[assignment]
                if (mvs_initialized and adapted_mvs is not None)
                else (dense_mvs.means if (mvs_initialized and dense_mvs is not None) else snap["means"])
            )
            hal_mask = ((src_means_pool >= hmin) & (src_means_pool <= hmax)).all(dim=-1)

            # Halo Sync: load high-res refined boundary halos from adjacent ALREADY-finished neighbors!
            synced_halos: list[dict[str, Tensor]] = []
            superseded_mask = torch.zeros(src_means_pool.size(0), dtype=torch.bool)
            for fid in sorted(finished_ids):
                if fid == blk.block_id:
                    continue
                f_blk = block_by_id.get(fid)
                f_halo_p = shards_dir / f"block_{fid:03d}_halo.pt"
                if f_blk is None or not f_halo_p.is_file():
                    continue
                if not _boxes_overlap(blk.halo_min, blk.halo_max, f_blk.interior_min, f_blk.interior_max):
                    continue
                try:
                    hd = torch.load(f_halo_p, map_location="cpu", weights_only=False)
                    if hd["means"].size(0) > 0:
                        synced_halos.append(hd)
                        # Only points inside finished neighbor's interior AND inside current block's halo are replaced by hd!
                        in_fin = ((src_means_pool >= f_blk.interior_min.view(1, 3)) & (src_means_pool < f_blk.interior_max.view(1, 3))).all(dim=-1)
                        superseded_mask |= (in_fin & hal_mask)
                except Exception as exc:
                    print(f"[Stage 3/3 HaloSync Warning] skipped corrupted halo {f_halo_p.name}: {exc!r}", flush=True)
                    continue

            # Trainable active points = halo points NOT already superseded by a finished neighbor's high-res halo
            active_mask = hal_mask & (~superseded_mask)
            hal_idx = active_mask.nonzero(as_tuple=False).squeeze(-1)
            if hal_idx.numel() < min(64, src_means_pool.size(0)):
                hal_idx = hal_mask.nonzero(as_tuple=False).squeeze(-1)
            if hal_idx.numel() < min(64, src_means_pool.size(0)):
                center_b = 0.5 * (
                    torch.where(hmin < -1e8, means_g_min.view(1, 3), hmin)
                    + torch.where(hmax > 1e8, means_g_max.view(1, 3), hmax)
                )
                hal_idx = torch.topk((src_means_pool - center_b).norm(dim=-1), k=min(64, src_means_pool.size(0)), largest=False).indices
                active_mask = torch.zeros(src_means_pool.size(0), dtype=torch.bool)
                active_mask[hal_idx] = True

            # Build frozen exterior context = [finished neighbors' high-res boundary halos] + [crisp MVS/coarse exterior shell]
            ctx_gpu: dict[str, Tensor] | None = None
            if self.cfg.block_context_splats and (synced_halos or mvs_ctx_cpu is not None or (coarse_baked is not None and coarse_sh_all is not None)):
                ctx_parts: dict[str, list[Tensor]] = {k: [] for k in ("means", "quats", "log_scales", "opacity_logits", "sh_coeffs")}
                n_synced = 0
                for hd in synced_halos:
                    n_synced += int(hd["means"].size(0))
                    for k in ctx_parts:
                        ctx_parts[k].append(hd[k])
                if mvs_ctx_cpu is not None:
                    # Exclude active block halo from exterior MVS context so active splats + synced halos own the halo cleanly!
                    in_cur_hal = ((mvs_ctx_cpu["means"] >= hmin) & (mvs_ctx_cpu["means"] <= hmax)).all(dim=-1)
                    ext_m = ~in_cur_hal
                    if ext_m.any():
                        for k in ctx_parts:
                            ctx_parts[k].append(mvs_ctx_cpu[k][ext_m])
                elif coarse_baked is not None and coarse_sh_all is not None:
                    cs_sc = torch.exp(coarse_baked["log_scales"].float().clamp(-10.0, 4.5))
                    cs_smax = cs_sc[:, :2].max(dim=-1).values if is_2dgs else cs_sc.max(dim=-1).values
                    cs_med = float(cs_smax.median().item()) if cs_smax.numel() > 0 else 0.05
                    coarse_ctx_mask = (~active_mask) & (~superseded_mask) & (cs_smax <= max(0.15, 10.0 * cs_med))
                    if coarse_ctx_mask.any():
                        ctx_parts["means"].append(coarse_baked["means"][coarse_ctx_mask])
                        ctx_parts["quats"].append(coarse_baked["quats"][coarse_ctx_mask])
                        ctx_parts["log_scales"].append(coarse_baked["log_scales"][coarse_ctx_mask])
                        ctx_parts["opacity_logits"].append(coarse_baked["opacity_logits"][coarse_ctx_mask])
                        ctx_parts["sh_coeffs"].append(coarse_sh_all[coarse_ctx_mask])
                if ctx_parts["means"]:
                    # Align SH channels across synced halos (SH3) and MVS exterior shell (SH0) cleanly
                    max_k_sh = max(int(t.size(1)) for t in ctx_parts["sh_coeffs"])
                    aligned_sh = []
                    for t_sh in ctx_parts["sh_coeffs"]:
                        if int(t_sh.size(1)) < max_k_sh:
                            pad = torch.zeros((t_sh.size(0), max_k_sh - int(t_sh.size(1)), 3), dtype=t_sh.dtype)
                            aligned_sh.append(torch.cat((t_sh, pad), dim=1))
                        else:
                            aligned_sh.append(t_sh[:, :max_k_sh, :])
                    ctx_parts["sh_coeffs"] = aligned_sh
                    ctx_gpu = {k: torch.cat(v, dim=0).to(dev) for k, v in ctx_parts.items()}
                    if n_synced > 0:
                        print(
                            f"[Stage 3/3 HaloSync Block {seq_pos + 1}/{len(ordered_blocks)} (id={blk.block_id})] "
                            f"synced {n_synced} high-res boundary splats from {len(synced_halos)} finished neighbor(s)",
                            flush=True,
                        )
            synced_halos.clear()

            b_views = [v for v in blk.view_ids if v in admitted_set] or list(admitted_views)
            blk_anchor_normals: Tensor | None = None
            if mvs_initialized and adapted_mvs is not None:
                # Cap block starting density at 68% of block_max_gaussians while ALWAYS preserving 100% of Tier-0/Tier-1
                # large flat-surface Gaussians (zero roof pinholes + ~47% ADC headroom for 1:1 native edge splitting)!
                blk_init_cap = max(1000, int(0.68 * float(self.cfg.block_max_gaussians)))
                fl_ad_b: Tensor = adapted_mvs["is_coarse_flat"]  # type: ignore[assignment]
                if hal_idx.numel() > blk_init_cap:
                    is_fl_h = fl_ad_b[hal_idx]
                    fl_h = hal_idx[is_fl_h]
                    dt_h = hal_idx[~is_fl_h]
                    if fl_h.numel() >= blk_init_cap:
                        hal_idx_use = fl_h[torch.linspace(0, int(fl_h.numel()) - 1, steps=blk_init_cap).long()]
                    else:
                        rem_dt = blk_init_cap - int(fl_h.numel())
                        pick_dt = dt_h[torch.linspace(0, int(dt_h.numel()) - 1, steps=min(rem_dt, int(dt_h.numel()))).long()]
                        hal_idx_use = torch.cat((fl_h, pick_dt), dim=0)
                else:
                    hal_idx_use = hal_idx
                k_rest_b = max(0, (int(field.sh_degree) + 1) ** 2 - 1)
                sh_rest_b = torch.zeros((hal_idx_use.numel(), k_rest_b, 3), dtype=torch.float32)
                blk_anchor_normals = adapted_mvs["normals"][hal_idx_use].to(dev)  # type: ignore[index]
                local_field = ExplicitGaussianField(
                    means=adapted_mvs["means"][hal_idx_use],  # type: ignore[index]
                    quats=adapted_mvs["quats"][hal_idx_use],  # type: ignore[index]
                    log_scales=adapted_mvs["log_scales"][hal_idx_use],  # type: ignore[index]
                    opacity_logits=adapted_mvs["opacity_logits"][hal_idx_use],  # type: ignore[index]
                    sh_dc=adapted_mvs["sh_dc"][hal_idx_use],  # type: ignore[index]
                    sh_rest=sh_rest_b,
                    num_views=len(images),
                    init_focal=init_focal,
                    sh_degree=field.sh_degree,
                    use_exposure=field.use_exposure,
                    k1=k1_f,
                    k2=k2_f,
                ).to(dev)
                del sh_rest_b
            else:
                local_field = ExplicitGaussianField(
                    means=snap["means"][hal_idx],
                    quats=snap["quats"][hal_idx],
                    log_scales=snap["log_scales"][hal_idx],
                    opacity_logits=snap["opacity_logits"][hal_idx],
                    sh_dc=snap["sh_dc"][hal_idx],
                    sh_rest=snap["sh_rest"][hal_idx],
                    num_views=len(images),
                    init_focal=init_focal,
                    sh_degree=field.sh_degree,
                    use_exposure=field.use_exposure,
                    k1=k1_f,
                    k2=k2_f,
                ).to(dev)
            with torch.no_grad():
                local_field.log_focal.copy_(snap["log_focal"].to(dev))
                local_field.cam_rotvec.copy_(snap["cam_rotvec"].to(dev))
                local_field.cam_trans.copy_(snap["cam_trans"].to(dev))
                local_field.exp_gain.copy_(snap["exp_gain"].to(dev))
                local_field.exp_bias.copy_(snap["exp_bias"].to(dev))
                for bv in b_views:
                    local_field.view_admitted[bv] = True

            blk_cfg = self.cfg.with_overrides(
                max_gaussians=self.cfg.block_max_gaussians,
                holdout_every=0,
                progressive_sh=(False if (self.cfg.block_coarse_steps > 0 and not mvs_initialized) else self.cfg.progressive_sh),
            )
            b_held = [v for v in b_views if v in global_held_set]
            b_train = [v for v in b_views if v not in global_held_set]
            if not b_train:
                b_held, b_train = [], list(b_views)
            b_anchor = anchor_view if (anchor_view is not None and anchor_view in b_train) else b_train[0]
            blk_ckpt = (shards_dir / f"block_{blk.block_id:03d}_ckpt.pt") if self.cfg.resume else None

            b_rep = SceneTrainer(blk_cfg).consolidate(
                local_field,
                images,
                cal,
                admitted_views=b_views,
                anchor_view=b_anchor,
                ckpt_path=blk_ckpt,
                block_label=f"Block {seq_pos + 1}/{len(ordered_blocks)} (id={blk.block_id})",
                heldout_views_override=b_held,
                freeze_cameras=True,
                freeze_exposure=True,
                context_gaussians=ctx_gpu,
                interior_bounds=(blk.interior_min, blk.interior_max),
                halo_bounds=(blk.halo_min, blk.halo_max),
                eval_heldout_align=False,
                mvs_depth_bank=mvs_depth_bank,
                anchor_normals_init=blk_anchor_normals,
                mvs_initialized=mvs_initialized,
            )
            del blk_anchor_normals

            baked_int = local_field.extract_interior_baked(blk.interior_min, blk.interior_max, chunk_size=65536)
            save_standard_ply(shard_p, baked_int)
            # Save compact, scale-sanitized high-res boundary halo for downstream snake-ordered neighbor blocks
            halo_cache = _extract_boundary_halo_cpu(
                baked_int, blk, means_g_min, means_g_max,
                halo_ratio=self.cfg.block_halo_ratio,
                max_halo_splats=int(getattr(self.cfg, "halo_max_splats_per_neighbor", 48_000)),
                is_2dgs=(getattr(self.cfg, "surface_mode", "3dgs") == "2dgs"),
            )
            h_tmp = halo_p.with_name(halo_p.name + ".tmp")
            torch.save(halo_cache, h_tmp)
            os.replace(h_tmp, halo_p)
            del halo_cache

            n_int = int(baked_int["means"].size(0))
            shard_paths.append(shard_p)
            finished_ids.add(blk.block_id)

            agg_stats["adc_events"] += b_rep.adc_events
            agg_stats["geom_splits"] += b_rep.geom_splits
            agg_stats["geom_clones"] += b_rep.geom_clones
            agg_stats["pruned"] += b_rep.pruned
            agg_stats["mcmc_relocated"] += b_rep.mcmc_relocated
            agg_stats["app_conflict_boosts"] += b_rep.app_conflict_boosts
            agg_stats["psnr_sum"] += b_rep.train_psnr
            if b_rep.heldout_psnr is not None:
                agg_stats["heldout_psnr_list"].append(b_rep.heldout_psnr)
            if b_rep.heldout_psnr_pose_aligned is not None:
                agg_stats["heldout_aligned_list"].append(b_rep.heldout_psnr_pose_aligned)
            agg_stats["alpha_sum"] += b_rep.mean_alpha
            agg_stats["peak_vram"] = max(agg_stats["peak_vram"], b_rep.peak_vram_mb)
            agg_stats["backend_used"] = b_rep.backend_used
            agg_stats["batch_views"] = max(agg_stats["batch_views"], b_rep.batch_views)
            if b_rep.gpu_util_summary.get("gpu_util_mean_pct") is not None:
                agg_stats["gpu_util_means"].append(float(b_rep.gpu_util_summary["gpu_util_mean_pct"]))
            if b_rep.gpu_util_summary.get("gpu_util_max_pct") is not None:
                agg_stats["gpu_util_maxs"].append(float(b_rep.gpu_util_summary["gpu_util_max_pct"]))
            if b_rep.gpu_util_summary.get("mem_util_mean_pct") is not None:
                agg_stats["mem_util_means"].append(float(b_rep.gpu_util_summary["mem_util_mean_pct"]))
            if b_rep.gpu_util_summary.get("power_mean_w") is not None:
                agg_stats["power_means"].append(float(b_rep.gpu_util_summary["power_mean_w"]))

            completed[blk.block_id] = {
                "block_id": blk.block_id,
                "shard": shard_p.name,
                "num_interior_gaussians": n_int,
                "train_psnr": b_rep.train_psnr,
                "heldout_psnr": b_rep.heldout_psnr,
                "heldout_psnr_pose_aligned": b_rep.heldout_psnr_pose_aligned,
                "mean_alpha": b_rep.mean_alpha,
                "peak_vram_mb": b_rep.peak_vram_mb,
                "backend_used": b_rep.backend_used,
                "batch_views": b_rep.batch_views,
                "adc_events": b_rep.adc_events,
                "geom_splits": b_rep.geom_splits,
                "geom_clones": b_rep.geom_clones,
                "pruned": b_rep.pruned,
                "mcmc_relocated": b_rep.mcmc_relocated,
                "app_conflict_boosts": b_rep.app_conflict_boosts,
                "gpu_util_summary": b_rep.gpu_util_summary,
            }
            mf_tmp = manifest_path.with_name(manifest_path.name + ".tmp")
            mf_tmp.write_text(
                json.dumps({"num_blocks": len(blocks), "blocks": [completed[k] for k in sorted(completed)]}, indent=2),
                encoding="utf-8",
            )
            os.replace(mf_tmp, manifest_path)

            del ctx_gpu, local_field, baked_int
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()

            blocks_trained_now += 1
            if int(stop_after_blocks) > 0 and blocks_trained_now >= int(stop_after_blocks) and len(finished_ids) < len(ordered_blocks):
                print(
                    f"[Stage 3/3 BlockPause] completed {len(finished_ids)}/{len(ordered_blocks)} blocks "
                    f"(trained {blocks_trained_now} this run); pausing cleanly for external backup/resume.",
                    flush=True,
                )
                nb_done = float(max(1, len(finished_ids)))
                held_avg_p = round(sum(agg_stats["heldout_psnr_list"]) / len(agg_stats["heldout_psnr_list"]), 2) if agg_stats["heldout_psnr_list"] else None
                held_al_p = round(sum(agg_stats["heldout_aligned_list"]) / len(agg_stats["heldout_aligned_list"]), 2) if agg_stats["heldout_aligned_list"] else None
                return (
                    ConsolidationReport(
                        steps_run=self.cfg.consolidation_steps * len(finished_ids),
                        adc_events=agg_stats["adc_events"],
                        geom_splits=agg_stats["geom_splits"],
                        geom_clones=agg_stats["geom_clones"],
                        pruned=agg_stats["pruned"],
                        app_conflict_boosts=agg_stats["app_conflict_boosts"],
                        final_gaussians=sum(int(completed[k]["num_interior_gaussians"]) for k in completed),
                        effective_bundle_count=1.0,
                        train_psnr=round(agg_stats["psnr_sum"] / nb_done, 2),
                        heldout_psnr=held_avg_p,
                        heldout_psnr_pose_aligned=held_al_p,
                        peak_vram_mb=round(agg_stats["peak_vram"], 1),
                        mean_alpha=round(agg_stats["alpha_sum"] / nb_done, 4),
                        num_blocks_merged=0,
                        backend_used=agg_stats["backend_used"],
                        history=[],
                        batch_views=agg_stats["batch_views"],
                        gpu_util_summary={},
                        mcmc_relocated=agg_stats["mcmc_relocated"],
                        cameras_frozen=True,
                    ),
                    Path(""),
                )

        # Merge shards in deterministic block_id order
        ordered_shards = [shards_dir / f"block_{b.block_id:03d}.ply" for b in sorted(blocks, key=lambda x: x.block_id)]
        merged_path, total_g = merge_ply_shards(ordered_shards, out_dir / "scene.ply")
        nb = float(max(1, len(blocks)))
        held_avg = round(sum(agg_stats["heldout_psnr_list"]) / len(agg_stats["heldout_psnr_list"]), 2) if agg_stats["heldout_psnr_list"] else None
        held_al_avg = round(sum(agg_stats["heldout_aligned_list"]) / len(agg_stats["heldout_aligned_list"]), 2) if agg_stats["heldout_aligned_list"] else None
        agg_util: dict = {}
        if agg_stats["gpu_util_means"]:
            agg_util["gpu_util_mean_pct"] = round(sum(agg_stats["gpu_util_means"]) / len(agg_stats["gpu_util_means"]), 1)
        if agg_stats["gpu_util_maxs"]:
            agg_util["gpu_util_max_pct"] = round(max(agg_stats["gpu_util_maxs"]), 1)
        if agg_stats["mem_util_means"]:
            agg_util["mem_util_mean_pct"] = round(sum(agg_stats["mem_util_means"]) / len(agg_stats["mem_util_means"]), 1)
        if agg_stats["power_means"]:
            agg_util["power_mean_w"] = round(sum(agg_stats["power_means"]) / len(agg_stats["power_means"]), 1)

        return (
            ConsolidationReport(
                steps_run=self.cfg.consolidation_steps * len(blocks),
                adc_events=agg_stats["adc_events"],
                geom_splits=agg_stats["geom_splits"],
                geom_clones=agg_stats["geom_clones"],
                pruned=agg_stats["pruned"],
                app_conflict_boosts=agg_stats["app_conflict_boosts"],
                final_gaussians=total_g,
                effective_bundle_count=1.0,
                train_psnr=round(agg_stats["psnr_sum"] / nb, 2),
                heldout_psnr=held_avg,
                heldout_psnr_pose_aligned=held_al_avg,
                peak_vram_mb=round(agg_stats["peak_vram"], 1),
                mean_alpha=round(agg_stats["alpha_sum"] / nb, 4),
                num_blocks_merged=len(blocks),
                backend_used=agg_stats["backend_used"],
                history=[],
                batch_views=agg_stats["batch_views"],
                gpu_util_summary=agg_util,
                mcmc_relocated=agg_stats["mcmc_relocated"],
                cameras_frozen=True,
            ),
            merged_path,
        )
