"""Mathematical & geometric invariant tests for v4.0 Photogrammetry-First PatchMatch MVS & Free-Space Carving."""
from __future__ import annotations

import math
import tempfile
from pathlib import Path

import torch
from torch.nn import functional as F

from ..core.data import ImageItem, ImageSet, compute_radial_valid_mask
from ..core.geometry import quat_to_rotmat, rotmat_to_quat
from ..field.explicit import ExplicitGaussianField
from ..field.surface_manifold import (
    LatentSurfaceSDF,
    classify_local_shape_regimes,
    enforce_surface_manifold_constraints,
    measure_surface_planarity_alignment,
)
from ..sfm.patchmatch_mvs import (
    PatchMatchMVSResult,
    adapt_mvs_cloud_multiscale_anisotropic,
    load_point_cloud_ply,
    normal_to_quat_wxyz,
    save_point_cloud_ply,
    select_mvs_keyframes_and_sources,
)
from ..sfm.tracks import clean_sparse_point_cloud
from ..train.block_engine import _calibrate_global_exposure_from_mvs
from ..train.growth import apply_unified_growth_step, prune_gaussians_by_mask
from ..train.visibility_carving import (
    MvsDepthBank,
    carve_freespace_floaters,
    enforce_surface_anchor_trust_region,
    freespace_ray_penalty_loss,
    mvs_depth_supervision_loss,
    opacity_binary_sharpness_loss,
)


def test_sparse_outlier_clean_and_valid_mask(dev: torch.device) -> None:
    """clean_sparse_point_cloud prunes wild +2000m flying rays while keeping clean terrain; undistort valid mask catches corners."""
    gen = torch.Generator(device="cpu").manual_seed(7)
    # Dense clean 2D terrain patch (1000 points around z=0, x,y in [-1, 1]) + 20 wild high-altitude outliers
    xy = (torch.rand((1000, 2), generator=gen) * 2.0 - 1.0)
    z = torch.randn((1000, 1), generator=gen) * 0.02
    clean_pts = torch.cat((xy, z), dim=-1).to(dev)
    outliers = torch.tensor([[0.1, 0.2, 18.0], [-0.4, 0.3, -25.0], [30.0, 0.0, 5.0]], device=dev)
    outliers = outliers.repeat(7, 1) + torch.randn((21, 3), generator=gen).to(dev) * 0.5
    pts_all = torch.cat((clean_pts, outliers), dim=0)

    # 8 overhead cameras at z = +2.5 looking down at origin
    poses = {}
    for i in range(8):
        ang = 2.0 * math.pi * i / 8.0
        c = torch.tensor([0.8 * math.cos(ang), 0.8 * math.sin(ang), 2.5], device=dev)
        T = torch.eye(4, device=dev)
        T[:3, 3] = -c
        poses[i] = T
    keep = clean_sparse_point_cloud(pts_all, poses, ext=1.0, min_keep_frac=0.85)
    assert float(keep[:1000].float().mean().item()) >= 0.95, "clean terrain points over-pruned"
    assert int(keep[1000:].sum().item()) == 0, f"failed to prune flying outliers: {int(keep[1000:].sum().item())} left"

    # Positive k1 (pincushion: radial > 1) pushes corner sample coordinates outside raw bounds -> corners masked False;
    # Negative k1 (barrel: radial < 1) pulls corners inward -> interior & corners stay valid True.
    vm_pos = compute_radial_valid_mask(400, 300, 300.0, 300.0, 200.0, 150.0, k1=0.25, k2=0.0, device=dev)
    assert vm_pos.shape == (300, 400)
    assert bool(vm_pos[150, 200].item()) is True, "image center must be valid"
    assert bool(vm_pos[0, 0].item()) is False and bool(vm_pos[0, 399].item()) is False, "extrapolated corner must be masked"
    vm_neg = compute_radial_valid_mask(400, 300, 300.0, 300.0, 200.0, 150.0, k1=-0.25, k2=0.0, device=dev)
    assert bool(vm_neg[150, 200].item()) is True and bool(vm_neg[0, 0].item()) is True


def test_point_cloud_ply_roundtrip_and_kf_select(dev: torch.device) -> None:
    """Standard point-cloud PLY binary round-trip and azimuthally-balanced keyframe/source selection."""
    gen = torch.Generator(device="cpu").manual_seed(11)
    pts = torch.randn((256, 3), generator=gen)
    nrm = F.normalize(torch.randn((256, 3), generator=gen), dim=-1)
    col = torch.rand((256, 3), generator=gen)
    with tempfile.TemporaryDirectory() as td:
        p = save_point_cloud_ply(Path(td) / "dense_mvs.ply", pts, nrm, col)
        pts2, nrm2, col2 = load_point_cloud_ply(p)
        assert pts2.shape == pts.shape and nrm2 is not None
        assert float((pts2 - pts).abs().max().item()) < 1e-5
        assert float((nrm2 - nrm).abs().max().item()) < 1e-5
        assert float((col2 - col).abs().max().item()) <= (1.0 / 255.0 + 1e-4)

    # Ring of 24 cameras looking inward at origin -> sources must lie strictly inside keyframes
    poses_list = []
    for i in range(24):
        ang = 2.0 * math.pi * i / 24.0
        eye = torch.tensor([3.0 * math.cos(ang), 0.2 * math.sin(2 * ang), 3.0 * math.sin(ang)], device=dev)
        fwd = F.normalize(-eye, dim=0)
        up = torch.tensor([0.0, 1.0, 0.0], device=dev)
        right = F.normalize(torch.linalg.cross(fwd, up, dim=0), dim=0)
        down = torch.linalg.cross(fwd, right, dim=0)
        R_c2w = torch.stack((right, down, fwd), dim=1)
        T = torch.eye(4, device=dev)
        T[:3, :3] = R_c2w.t()
        T[:3, 3] = -(R_c2w.t() @ eye)
        poses_list.append(T)
    poses_t = torch.stack(poses_list, dim=0)
    refs, nbrs, _ = select_mvs_keyframes_and_sources(poses_t, max_keyframes=12, num_src=4)
    assert len(refs) == 12
    ref_set = set(refs)
    for r in refs:
        assert len(nbrs[r]) == 4
        assert all(s in ref_set and s != r for s in nbrs[r])


def test_freespace_carving_and_ray_penalty(dev: torch.device) -> None:
    """Multi-view free-space carving prunes 100% of mid-air floaters & buried ghosts while keeping 100% of surface points."""
    H, W = 64, 64
    K = torch.tensor([[64.0, 0.0, 32.0], [0.0, 64.0, 32.0], [0.0, 0.0, 1.0]], device=dev, dtype=torch.float32)
    # 4 cameras on a small horizontal grid at z_world = 0 looking along +Z toward a true plane at z_world = 5.0
    poses_w2c: dict[int, torch.Tensor] = {}
    depths_cpu: dict[int, torch.Tensor] = {}
    offsets = [(-0.2, -0.2), (0.2, -0.2), (-0.2, 0.2), (0.2, 0.2)]
    for vid, (cx_w, cy_w) in enumerate(offsets):
        T = torch.eye(4, device=dev, dtype=torch.float32)
        T[0, 3] = -cx_w
        T[1, 3] = -cy_w
        poses_w2c[vid] = T
        depths_cpu[vid] = torch.full((H, W), 5.0, dtype=torch.float16)

    bank = MvsDepthBank(depths_cpu=depths_cpu, mvs_width=W, mvs_height=H, orig_width=W, orig_height=H)

    # 100 true surface points at z=5.0, 30 mid-air floaters at z=2.5, 30 buried ghosts at z=8.0
    surf_pts = torch.zeros((100, 3), device=dev)
    surf_pts[:, :2] = torch.linspace(-0.8, 0.8, 100, device=dev).unsqueeze(-1) * torch.tensor([[1.0, 0.5]], device=dev)
    surf_pts[:, 2] = 5.0
    float_pts = torch.zeros((30, 3), device=dev)
    float_pts[:, :2] = torch.linspace(-0.4, 0.4, 30, device=dev).unsqueeze(-1) * torch.tensor([[1.0, -0.5]], device=dev)
    float_pts[:, 2] = 2.5
    buried_pts = torch.zeros((30, 3), device=dev)
    buried_pts[:, :2] = torch.linspace(-0.4, 0.4, 30, device=dev).unsqueeze(-1) * torch.tensor([[0.5, 1.0]], device=dev)
    buried_pts[:, 2] = 8.0
    all_pts = torch.cat((surf_pts, float_pts, buried_pts), dim=0)

    keep, st = carve_freespace_floaters(
        all_pts, bank, poses_w2c, K, min_front_views=2, prune_buried=True, device=dev
    )
    assert bool(keep[:100].all().item()), "true surface points must never be carved"
    assert int(keep[100:130].sum().item()) == 0, "all mid-air floaters must be carved"
    assert int(keep[130:].sum().item()) == 0, "all deeply buried ghosts must be carved"
    assert st["n_floaters"] == 30 and st["n_buried"] == 30

    # Check differentiable freespace_ray_penalty_loss gradients: pushes opacity DOWN and depth z UP toward surface!
    m_param = all_pts.clone().detach().requires_grad_(True)
    op_param = torch.zeros((all_pts.size(0), 1), device=dev, requires_grad=True)
    d_mvs, v_mvs = bank.sample_for_render(0, out_w=W, out_h=H, device=dev)
    loss_fs = freespace_ray_penalty_loss(m_param, op_param, poses_w2c[0], K, W, H, d_mvs, v_mvs, weight=1.0)
    loss_fs.backward()
    assert float(op_param.grad[100:130].mean().item()) > 0.0, "floater opacity grad must be positive (drive opacity->0)"
    assert float(m_param.grad[100:130, 2].mean().item()) < 0.0, "floater depth grad must be negative (push z toward surface)"
    assert float(op_param.grad[:100].abs().max().item()) == 0.0, "true surface points must have zero freespace penalty"

    # Check MVS depth supervision & binary opacity sharpness loss finite & positive on mismatch
    d_pred = torch.full((H, W), 4.0, device=dev, requires_grad=True)
    alpha = torch.ones((H, W), device=dev)
    l_dep = mvs_depth_supervision_loss(d_pred, alpha, d_mvs, v_mvs, weight=0.1)
    assert float(l_dep.item()) > 0.0 and torch.isfinite(l_dep)
    l_bin = opacity_binary_sharpness_loss(torch.zeros((16, 1), device=dev), weight=0.01)
    l_bin_solid = opacity_binary_sharpness_loss(torch.full((16, 1), 6.0, device=dev), weight=0.01)
    assert float(l_bin.item()) > 5.0 * float(l_bin_solid.item())


def test_surface_anchor_trust_region_and_tangential_adc(dev: torch.device) -> None:
    """Trust region locks normal-axis drift while allowing tangent motion; anchored ADC splits in-plane & migrates anchors."""
    n = 128
    anc_m = torch.zeros((n, 3), device=dev)
    anc_m[:, 0] = torch.linspace(-1.0, 1.0, n, device=dev)
    anc_n = torch.tensor([[0.0, 0.0, 1.0]], device=dev).expand(n, 3).contiguous()
    # Try moving +5.0 along normal (+Z) and +0.4 along tangent (+X)
    means = anc_m.clone()
    means[:, 2] += 5.0
    means[:, 0] += 0.4
    enforce_surface_anchor_trust_region(means, anc_m, anc_n, max_normal_drift=0.25, max_tangent_drift=1.0)
    assert float((means[:, 2] - anc_m[:, 2]).abs().max().item()) <= 0.25 + 1e-5
    assert float((means[:, 0] - (anc_m[:, 0] + 0.4)).abs().max().item()) < 1e-5

    # Build ExplicitGaussianField on surface and run tangential ADC + prune_gaussians_by_mask
    quats = normal_to_quat_wxyz(anc_n)
    log_scales = torch.tensor([[-2.0, -2.0, -4.1]], device=dev).expand(n, 3).clone()
    op_logits = torch.full((n, 1), 1.0, device=dev)
    sh_dc = torch.zeros((n, 1, 3), device=dev)
    fld = ExplicitGaussianField(anc_m, quats, log_scales, op_logits, sh_dc, num_views=4, init_focal=100.0, sh_degree=1).to(dev)
    opt = torch.optim.Adam(fld.per_gaussian_parameters(), lr=1e-3)
    anc_state = {"means": anc_m.clone(), "normals": anc_n.clone(), "max_n_drift": torch.full((n,), 0.25, device=dev)}

    # Trigger high-gradient split on first 32 splats
    pos_vec = torch.zeros((n, 2), device=dev)
    pos_abs = torch.zeros(n, device=dev)
    pos_abs[:32] = 0.01
    vis = torch.ones(n, device=dev)
    rad = torch.full((n,), 6.0, device=dev)
    res = apply_unified_growth_step(
        fld, opt,
        pos_vec_acc=pos_vec, pos_abs_acc=pos_abs,
        sh_vec_acc=torch.zeros((n, 3), device=dev), sh_abs_acc=torch.zeros(n, device=dev),
        vis_counts=vis, max_scale_allowed=torch.full((n,), 1.0, device=dev),
        max_gaussians=256, dead_opacity=0.05, growth_ratio=0.15, needle_split_ratio=8.0,
        ext=2.0, step=100, adc_interval=100, adc_until_step=500,
        max_radii_px=rad, split_rad_px=3.0, anchor_state=anc_state,
    )
    assert res["split"] > 0 and fld.num_gaussians > n
    assert anc_state["means"].size(0) == fld.num_gaussians
    assert anc_state["normals"].size(0) == fld.num_gaussians
    # All split/cloned children must remain strictly on the z=0 tangent plane!
    assert float(fld.means.data[:, 2].abs().max().item()) < 1e-5, f"off-plane normal drift on anchored split: {fld.means.data[:,2].abs().max().item()}"

    # Prune 20 splats cleanly and verify anchor_state & optimizer stay synchronized
    km = torch.ones(fld.num_gaussians, device=dev, dtype=torch.bool)
    km[:20] = False
    n_pr = prune_gaussians_by_mask(fld, opt, km, anchor_state=anc_state)
    assert n_pr == 20 and anc_state["means"].size(0) == fld.num_gaussians


def test_adaptive_multiscale_aniso_and_global_exposure(dev: torch.device) -> None:
    """Adaptive MVS builder coarsens flat roofs into large ellipses, aligns sharp edges along tangent, & global exposure resists occluders."""
    # 1. Synthetic dense surface on z=0: left half (x in [-2, 0]) is uniform smooth grey roof;
    #    right half (x in [0.2, 2.0]) has sharp vertical high-contrast stripes (color gradient along X -> edge tangent along Y!)
    gx = torch.linspace(-2.0, 2.0, 100)
    gy = torch.linspace(-2.0, 2.0, 100)
    yy, xx = torch.meshgrid(gy, gx, indexing="ij")
    pts = torch.stack((xx.reshape(-1), yy.reshape(-1), torch.zeros(10000)), dim=-1)
    nrms = torch.tensor([[0.0, 0.0, 1.0]]).expand(10000, 3).contiguous()
    cols = torch.full((10000, 3), 0.55)
    # Sharp black/white vertical stripes on x > 0.2 (edges run strictly along Y axis!)
    stripe_hi = (pts[:, 0] > 0.2) & (torch.sin(pts[:, 0] * 18.0) > 0.0)
    stripe_lo = (pts[:, 0] > 0.2) & (~stripe_hi)
    cols[stripe_hi] = 0.88
    cols[stripe_lo] = 0.14
    sc = torch.full((10000,), 0.03)
    mvs = PatchMatchMVSResult(
        means=pts, normals=nrms, colors=cols, scales_xy=sc,
        verified_depths={}, mvs_width=512, mvs_height=512, num_keyframes=8, elapsed_s=0.0,
    )
    ad = adapt_mvs_cloud_multiscale_anisotropic(mvs, ext=2.0, max_out_points=10000, res_ratio=2.0, is_2dgs=False, device=dev)
    st = ad["stats"]
    assert st["n_tier0"] + st["n_tier1"] > 0, f"expected coarse flat ellipses on smooth roof, got {st}"
    assert st["n_tier2"] > 0, "expected fine edge detail points on high-contrast stripes"
    assert st["n_out"] < st["n_in"], f"expected decimation of flat roof: {st}"
    flat_m = ad["is_coarse_flat"]
    sc_all_ad = torch.exp(ad["log_scales"]).max(dim=-1).values
    assert float(sc_all_ad[flat_m].median().item()) >= 3.0 * float(sc_all_ad[~flat_m].median().item()), "flat ellipses must be >=3x larger than fine edge splats"

    # Verify edge-detail Gaussians break s_x == s_y symmetry and align major axis (+X local) along Y stripe edge!
    det_ls = ad["log_scales"][~flat_m]
    det_sc = torch.exp(det_ls)
    det_ar = det_sc[:, 0] / det_sc[:, 1].clamp_min(1e-8)
    assert float(det_ar.min().item()) >= 1.25, f"circular stationary point not broken: min_ar={det_ar.min().item()}"
    assert float(det_ar.max().item()) >= 1.65, f"strong edges not pre-elongated: max_ar={det_ar.max().item()}"
    # Check strong-edge points (ar >= 1.65) align their local +X axis along world Y (|t1_y| > 0.7)
    strong_e = det_ar >= 1.65
    R_det = quat_to_rotmat(ad["quats"][~flat_m][strong_e])
    t1_w = R_det[:, :, 0]
    assert float(t1_w[:, 1].abs().median().item()) > 0.70, f"edge tangents misaligned: med|ty|={t1_w[:,1].abs().median().item():.3f}"

    # 2. Verify load_point_cloud_ply filters NaN vertices cleanly
    pts_nan = pts[:32].clone()
    pts_nan[5, 0] = float("nan")
    with tempfile.TemporaryDirectory() as td:
        p_nan = save_point_cloud_ply(Path(td) / "nan_test.ply", pts_nan, nrms[:32], cols[:32])
        p_clean, n_clean, c_clean = load_point_cloud_ply(p_nan)
        assert p_clean.size(0) == 31 and torch.isfinite(p_clean).all() and n_clean is not None and c_clean.size(0) == 31

    # 3. Verify ImageSet half_w/q_w parity + _calibrate_global_exposure_from_mvs recovery & occluder immunity
    H, W = 64, 64
    items: list[ImageItem] = []
    # 6 views observing the z=0 plane from z=3.5 with varied ground-truth gains [0.92..1.08] + a black occluder on view 0
    gt_gains = [0.92, 0.96, 1.00, 1.02, 1.04, 1.06]
    # Build matching dense plane RGB pattern
    ys = torch.linspace(-1.4, 1.4, H)
    xs = torch.linspace(-1.4, 1.4, W)
    gy_i, gx_i = torch.meshgrid(ys, xs, indexing="ij")
    base_rgb = torch.stack(
        (
            0.45 + 0.25 * torch.sin(gx_i * 2.5),
            0.45 + 0.25 * torch.cos(gy_i * 2.5),
            0.45 + 0.20 * torch.sin((gx_i + gy_i) * 2.0),
        ),
        dim=-1,
    ).clamp(0.10, 0.90)
    # Build matching MVS points exactly corresponding to the base_rgb plane at z=0
    m_p = torch.stack((gx_i.reshape(-1), gy_i.reshape(-1), torch.zeros(H * W)), dim=-1)
    m_n = torch.tensor([[0.0, 0.0, 1.0]]).expand(H * W, 3).contiguous()
    m_c = base_rgb.reshape(-1, 3)
    mvs_exp = PatchMatchMVSResult(
        means=m_p, normals=m_n, colors=m_c, scales_xy=torch.full((H * W,), 0.04),
        verified_depths={}, mvs_width=W, mvs_height=H, num_keyframes=6, elapsed_s=0.0,
    )
    for vi, g_v in enumerate(gt_gains):
        img_v = (base_rgb * g_v).clamp(0.0, 1.0)
        if vi == 0:
            # Stamp a 25% solid black drone landing-gear occluder onto view 0
            img_v[: H // 2, : W // 2, :] = 0.0
        img_h = F.interpolate(img_v.permute(2, 0, 1).unsqueeze(0), size=(H // 2, W // 2), mode="area")[0].permute(1, 2, 0)
        img_q = F.interpolate(img_v.permute(2, 0, 1).unsqueeze(0), size=(H // 4, W // 4), mode="area")[0].permute(1, 2, 0)
        items.append(ImageItem(index=vi, name=f"v{vi}.png", path=f"v{vi}.png", rgb=img_v.to(dev), rgb_half=img_h.to(dev), rgb_quarter=img_q.to(dev), fx_init=80.0, fy_init=80.0, cx=W * 0.5, cy=H * 0.5, focal_source="synthetic"))
    img_set = ImageSet(items=items, width=W, height=H, device=dev)
    assert img_set.half_w == W // 2 and img_set.half_h == H // 2 and img_set.q_w == W // 4 and img_set.q_h == H // 4

    fld_e = ExplicitGaussianField(
        means=m_p[:16], quats=normal_to_quat_wxyz(m_n[:16]), log_scales=torch.full((16, 3), -3.0),
        opacity_logits=torch.ones((16, 1)), sh_dc=torch.zeros((16, 1, 3)),
        num_views=6, init_focal=80.0, sh_degree=0, use_exposure=True,
    ).to(dev)
    with torch.no_grad():
        # Camera at (0, 0, -3.5) looking along +Z at z=0 plane -> T_w2c = [I | (0,0,3.5)]
        fld_e.cam_rotvec.zero_()
        fld_e.cam_trans.zero_()
        fld_e.cam_trans[:, 2] = 3.5
    eg, eb, exp_st = _calibrate_global_exposure_from_mvs(img_set, fld_e, mvs_exp, list(range(6)), dev=dev)
    assert int(exp_st["calibrated_views"]) == 6
    # Global zero-centering check
    assert abs(float(eg.mean().item()) - 1.0) < 0.02
    assert abs(float(eb.mean().item())) < 0.015
    # View 5 (brighter, 1.06) must have strictly higher gain than View 0 (darker, 0.92 + black occluder)
    assert float(eg[5].mean().item()) > float(eg[0].mean().item()) + 0.05


def test_latent_sdf_manifold_and_specular_layer(dev: torch.device) -> None:
    """LatentSurfaceSDF fits continuous planes, enforces h<=0 & 1-DoF in-plane rotation, and gates specular layer cleanly."""
    gen = torch.Generator(device="cpu").manual_seed(19)
    # 1. Fit LatentSurfaceSDF to a clean flat plane z=0 (outward normal +Z toward cameras at z=+3)
    xy = (torch.rand((2048, 2), generator=gen) * 2.0 - 1.0)
    pts_plane = torch.cat((xy, torch.zeros((2048, 1))), dim=-1).to(dev)
    nrm_plane = torch.tensor([[0.0, 0.0, 1.0]], device=dev).expand(2048, 3).contiguous()
    cams = torch.tensor([[0.0, 0.0, 3.0], [1.0, 0.5, 3.0], [-1.0, -0.5, 3.0]], device=dev)

    sdf = LatentSurfaceSDF(
        torch.tensor([-1.2, -1.2, -0.8], device=dev),
        torch.tensor([1.2, 1.2, 0.8], device=dev),
        resolutions=(8, 16, 32),
        log2_hashmap_size=13,
        hidden_dim=32,
    ).to(dev)
    st = sdf.fit_surface(pts_plane, nrm_plane, cam_centers=cams, ext=1.5, steps=120, batch_size=512, lr=1e-2, seed=7)
    assert st["surf_mae"] < 0.03, f"SDF surface MAE too large: {st}"
    assert st["nrm_cos"] > 0.95, f"SDF normal alignment poor: {st}"

    # Verify sign convention (+air above z=0, -interior below z=0) & Newton surface projection!
    p_air = torch.tensor([[0.0, 0.0, 0.25], [0.4, -0.3, 0.25]], device=dev)
    p_in = torch.tensor([[0.0, 0.0, -0.25], [0.4, -0.3, -0.25]], device=dev)
    s_air, n_air = sdf.query_sdf_and_normal(p_air)
    s_in, _ = sdf.query_sdf_and_normal(p_in)
    assert bool((s_air > 0.05).all().item()), f"air SDF must be positive: {s_air}"
    assert bool((s_in < -0.05).all().item()), f"interior SDF must be negative: {s_in}"
    assert float(n_air[:, 2].mean().item()) > 0.95

    noisy = pts_plane[:128].clone()
    noisy[:, 2] = (torch.rand(128, generator=gen).to(dev) * 0.20 - 0.10)
    p_proj, n_proj, _ = sdf.project_to_surface(noisy, steps=3, max_total_shift=0.25)
    assert float(p_proj[:, 2].abs().median().item()) < 0.02, f"projection failed to snap to z=0: {p_proj[:,2].abs().median().item()}"
    assert float(n_proj[:, 2].median().item()) > 0.95

    # 2. Shape regime classifier: planar sheet -> Class 0 (tilt=0), 3D volumetric cloud -> Class 2 (tilt>0.5 rad)
    vol_pts = (torch.randn((1024, 3), generator=gen).to(dev) * 0.12) + torch.tensor([[4.0, 0.0, 0.0]], device=dev)
    vol_nrm = F.normalize(torch.randn((1024, 3), generator=gen).to(dev), dim=-1)
    comb_p = torch.cat((pts_plane, vol_pts), dim=0)
    comb_n = torch.cat((nrm_plane, vol_nrm), dim=0)
    cls_all, tilt_all, _ = classify_local_shape_regimes(comb_p, comb_n, ext=1.5, scales_xy=torch.full((comb_p.size(0),), 0.04, device=dev), device=dev)
    assert float((cls_all[:2048] == 0).float().mean().item()) > 0.85, "flat sheet must classify as Planar Class 0"
    assert float((tilt_all[:2048] == 0.0).float().mean().item()) > 0.85, "planar sheet must lock 1-DoF in-plane rotation"
    assert float((cls_all[2048:] == 2).float().mean().item()) > 0.70, "3D cloud must classify as Volumetric Class 2"

    # 3. One-sided manifold lock: primary planar Gaussian CANNOT float > 0, CAN recede inward <= 0, CAN slide tangentially,
    #    and preserves exact 35-deg in-plane twist while locking Z strictly to +Z! Specular Gaussian CAN go behind & tilt freely!
    m_test = torch.zeros((4, 3), device=dev)
    # 0: planar tries to float +2.0 into air & slide +1.2 in X
    m_test[0] = torch.tensor([1.2, 0.0, 2.0], device=dev)
    # 1: planar recedes inward -0.05 (allowed!)
    m_test[1] = torch.tensor([0.3, 0.0, -0.05], device=dev)
    # 2: specular reflection tries to recede behind glass -0.30 (allowed!)
    m_test[2] = torch.tensor([0.0, 0.0, -0.30], device=dev)
    # 3: specular reflection tries to float +2.0 into empty air in front of glass (FORBIDDEN!)
    m_test[3] = torch.tensor([0.0, 0.0, 2.0], device=dev)

    # Build a tilted+twisted rotation: rotate 35 deg around Z (in-plane twist), then tilt 40 deg around X (out-of-plane)
    th_in, th_tilt = math.radians(35.0), math.radians(40.0)
    Rz = torch.tensor([[math.cos(th_in), -math.sin(th_in), 0.0], [math.sin(th_in), math.cos(th_in), 0.0], [0.0, 0.0, 1.0]], device=dev)
    Rx = torch.tensor([[1.0, 0.0, 0.0], [0.0, math.cos(th_tilt), -math.sin(th_tilt)], [0.0, math.sin(th_tilt), math.cos(th_tilt)]], device=dev)
    R_bad = (Rx @ Rz).unsqueeze(0).expand(4, 3, 3).contiguous()
    q_test = rotmat_to_quat(R_bad).clone()
    ls_test = torch.full((4, 3), -2.0, device=dev)
    anc = {
        "means": torch.zeros((4, 3), device=dev),
        "normals": torch.tensor([[0.0, 0.0, 1.0]], device=dev).expand(4, 3).contiguous(),
        "max_n_drift": torch.full((4,), 0.15, device=dev),
        "shape_class": torch.tensor([0, 0, 0, 0], device=dev, dtype=torch.uint8),
        "max_tilt_rad": torch.tensor([0.0, 0.0, math.pi, math.pi], device=dev),
        "is_specular": torch.tensor([False, False, True, True], device=dev),
    }
    enforce_surface_manifold_constraints(m_test, q_test, ls_test, anc, is_2dgs=False, tangent_mult=18.0)
    assert float(m_test[0, 2].item()) <= 1e-6, f"planar Gaussian floated into air: z={m_test[0,2].item()}"
    assert abs(float(m_test[0, 0].item()) - 1.2) < 1e-5, "tangential sliding must remain free"
    assert abs(float(m_test[1, 2].item()) + 0.05) < 1e-5, "inward subsurface recession must be allowed"
    assert abs(float(m_test[2, 2].item()) + 0.30) < 1e-5, "specular reflection behind glass must be allowed"
    assert float(m_test[3, 2].item()) <= 0.12 * 0.15 + 1e-4, f"specular Gaussian floated in front of glass: z={m_test[3,2].item()}"

    R_after = quat_to_rotmat(q_test)
    # Planar Gaussians 0 & 1: Z axis locked strictly to +Z, while preserving the exact ~35-deg in-plane X twist!
    assert float(R_after[0, 2, 2].abs().item()) > 0.9999, f"planar Gaussian not locked in-plane: z_dot={R_after[0,2,2].item()}"
    twist_deg = math.degrees(math.atan2(float(R_after[0, 1, 0].item()), float(R_after[0, 0, 0].item())))
    assert abs(abs(twist_deg) - 35.0) < 8.0, f"in-plane twist lost during projection: {twist_deg:.1f} deg"
    # Planar Gaussian 0 kept flat (s_z <= 0.16 * s_xy), while Specular Gaussian 2 keeps free 3D tilt & thickness!
    assert float(torch.exp(ls_test[0, 2] - ls_test[0, 0]).item()) <= 0.20
    assert float(R_after[2, 2, 2].abs().item()) < 0.85, "specular Gaussian should preserve free 3D tilt"

    # 3b. Verify SelectiveAdam active_mask projection matches full projection bit-for-bit on active rows & skips inactive rows!
    m_act = torch.tensor([[1.2, 0.0, 2.0], [0.3, 0.0, 2.0], [0.0, 0.0, -0.30], [0.0, 0.0, 2.0]], device=dev)
    q_act = rotmat_to_quat(R_bad).clone()
    ls_act = torch.full((4, 3), -2.0, device=dev)
    act_mask = torch.tensor([True, False, True, False], device=dev)
    enforce_surface_manifold_constraints(m_act, q_act, ls_act, anc, is_2dgs=False, tangent_mult=18.0, active_mask=act_mask)
    assert torch.allclose(m_act[0], m_test[0], atol=1e-5), "active row 0 must match full projection"
    assert abs(float(m_act[1, 2].item()) - 2.0) < 1e-6, "inactive row 1 must remain untouched"
    assert abs(float(m_act[3, 2].item()) - 2.0) < 1e-6, "inactive row 3 must remain untouched"

    # 4. Verify measure_surface_planarity_alignment reports near-0 deg alignment on our locked planar sheet!
    q_pl = normal_to_quat_wxyz(nrm_plane)
    ls_pl = torch.tensor([[-2.5, -2.5, -5.0]], device=dev).expand(2048, 3).contiguous()
    al_m = measure_surface_planarity_alignment(pts_plane, q_pl, ls_pl, cam_centers=cams, ext=1.5)
    assert al_m.get("planar_frac_pct", 0.0) > 80.0 and al_m.get("planar_normal_align_deg_p50", 99.0) < 2.0, f"bad planarity align: {al_m}"

    # 5. Verify specular spawning on app_only conflict in apply_unified_growth_step respects max_specular_frac
    n_g = 128
    fld = ExplicitGaussianField(
        pts_plane[:n_g].clone(), normal_to_quat_wxyz(nrm_plane[:n_g]),
        torch.tensor([[-2.5, -2.5, -4.5]], device=dev).expand(n_g, 3).clone(),
        torch.full((n_g, 1), 1.5, device=dev), torch.zeros((n_g, 1, 3), device=dev),
        num_views=4, init_focal=100.0, sh_degree=2,
    ).to(dev)
    opt = torch.optim.Adam(fld.per_gaussian_parameters(), lr=1e-3)
    anc_g = {
        "means": pts_plane[:n_g].clone(),
        "normals": nrm_plane[:n_g].clone(),
        "max_n_drift": torch.full((n_g,), 0.15, device=dev),
        "shape_class": torch.zeros(n_g, device=dev, dtype=torch.uint8),
        "max_tilt_rad": torch.zeros(n_g, device=dev),
        "is_specular": torch.zeros(n_g, device=dev, dtype=torch.bool),
    }
    # Strong SH appearance conflict (vec=0, abs=1.0 -> conflict=1.0) with low pos_grad -> triggers app_only specular spawn!
    res = apply_unified_growth_step(
        fld, opt,
        pos_vec_acc=torch.zeros((n_g, 2), device=dev), pos_abs_acc=torch.full((n_g,), 1e-6, device=dev),
        sh_vec_acc=torch.zeros((n_g, 3), device=dev), sh_abs_acc=torch.full((n_g,), 1.0, device=dev),
        vis_counts=torch.full((n_g,), 4.0, device=dev), max_scale_allowed=torch.full((n_g,), 1.0, device=dev),
        max_gaussians=256, dead_opacity=0.05, growth_ratio=0.10, needle_split_ratio=20.0,
        ext=1.5, step=200, adc_interval=100, adc_until_step=500,
        anchor_state=anc_g, max_specular_frac=0.06,
    )
    assert res.get("specular_added", 0) > 0, f"expected specular spawn on app_only conflict, got {res}"
    assert int(anc_g["is_specular"].sum().item()) == res["specular_added"]
    assert float(anc_g["is_specular"].float().mean().item()) <= 0.15


TESTS = [
    ("v40_sparse_outlier_clean_and_valid_mask", test_sparse_outlier_clean_and_valid_mask, True),
    ("v40_point_cloud_ply_roundtrip_and_kf_select", test_point_cloud_ply_roundtrip_and_kf_select, True),
    ("v40_freespace_carving_and_ray_penalty", test_freespace_carving_and_ray_penalty, True),
    ("v40_surface_anchor_trust_region_and_tangential_adc", test_surface_anchor_trust_region_and_tangential_adc, True),
    ("v40_adaptive_multiscale_aniso_and_global_exposure", test_adaptive_multiscale_aniso_and_global_exposure, True),
    ("v40_latent_sdf_manifold_and_specular_layer", test_latent_sdf_manifold_and_specular_layer, True),
]
