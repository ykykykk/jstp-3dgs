"""Renderer autograd/parity, unified adaptive MCMC growth, geometry-locked SceneTrainer & Halo Sync SpatialBlockEngine."""
from pathlib import Path
import tempfile

import torch
from torch.nn import functional as F

from ..config import get_preset_config
from ..core.data import ImageItem, ImageSet
from ..core.geometry import se3_exp
from ..core.jstp_priors import SceneScaleCalibration
from ..field import ExplicitGaussianField, load_standard_ply
from ..train import (
    SceneTrainer,
    _gsplat_available,
    apply_unified_growth_step,
    check_gsplat_parity,
    compute_binomial_relocation_state,
    render_gaussians,
    track_reprojection_anchor_loss,
)
from ..train.block_engine import SpatialBlockEngine


def _make_render_scene(dev: torch.device, n_views: int = 6):
    gen = torch.Generator(device="cpu").manual_seed(30)
    w, h = 64, 48
    K = torch.tensor([[64.0, 0.0, 32.0], [0.0, 64.0, 24.0], [0.0, 0.0, 1.0]], device=dev)
    m_gt = (torch.randn((48, 3), generator=gen) * 0.4 + torch.tensor([0.0, 0.0, 2.6])).to(dev)
    q_gt = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=dev).expand(48, 4).clone()
    ls_gt = torch.full((48, 3), -2.4, device=dev)
    op_gt = torch.full((48, 1), 2.0, device=dev)
    sh_gt = (torch.randn((48, 1, 3), generator=gen) * 0.65).to(dev)
    poses = [se3_exp(torch.tensor([0.0, 0.12 * (i - 2), 0.0, -0.25 * (i - 2), 0.05 * (i % 2), 0.0], device=dev)) for i in range(n_views)]
    items = []
    for i, T in enumerate(poses):
        rgb = render_gaussians(m_gt, q_gt, ls_gt, op_gt, sh_gt, T, K, w, h, sh_degree=0, backend="torch_tile").rgb.detach()
        items.append(ImageItem(i, f"v{i}.png", Path(f"v{i}.png"), rgb, rgb[::2, ::2], rgb[::4, ::4], 64.0, 64.0, 32.0, 24.0, "default"))
    return ImageSet(items, w, h, dev), m_gt, q_gt, ls_gt, op_gt, sh_gt, poses, K


def test_renderer_autograd_chunk_and_gsplat_parity(dev: torch.device) -> None:
    torch.manual_seed(31)
    w, h = 48, 36
    means = torch.tensor([[0.05, -0.02, 2.4], [-0.12, 0.08, 2.7], [0.15, 0.10, 3.0]], device=dev, requires_grad=True)
    quats = torch.tensor([[1.0, 0.1, 0.0, 0.0], [1.0, 0.0, 0.1, 0.0], [1.0, 0.0, 0.0, 0.1]], device=dev, requires_grad=True)
    ls = torch.tensor([[-2.1, -2.0, -2.2], [-1.9, -2.1, -2.0], [-2.0, -1.8, -2.1]], device=dev, requires_grad=True)
    op = torch.tensor([[0.7], [0.5], [0.4]], device=dev, requires_grad=True)
    sh = torch.randn(3, 9, 3, device=dev) * 0.3
    sh.requires_grad_(True)
    xi = torch.tensor([0.04, -0.03, 0.02, 0.01, 0.01, 0.04], device=dev, requires_grad=True)
    K = torch.tensor([[60.0, 0.0, 24.0], [0.0, 60.0, 18.0], [0.0, 0.0, 1.0]], device=dev)

    out = render_gaussians(means, quats, ls, op, sh, se3_exp(xi), K, w, h, sh_degree=2, depth_chunk=2, track_2d_grad=True, backend="torch_tile")
    (out.rgb - 0.35).square().mean().backward()
    for p in (means, quats, ls, op, sh, xi, out.means2d):
        assert p.grad is not None and torch.isfinite(p.grad).all() and float(p.grad.abs().sum().item()) > 0.0

    # Depth-chunk invariance (Ampere/Ada TF32 matmul uses 10-bit mantissa -> ~3e-4 vs 6e-8 in strict FP32)
    o1 = render_gaussians(means.detach(), quats.detach(), ls.detach(), op.detach(), sh.detach(), torch.eye(4, device=dev), K, w, h, depth_chunk=1, backend="torch_tile")
    o2 = render_gaussians(means.detach(), quats.detach(), ls.detach(), op.detach(), sh.detach(), torch.eye(4, device=dev), K, w, h, depth_chunk=8, backend="torch_tile")
    chunk_tol = 1e-3 if (dev.type == "cuda" and torch.backends.cuda.matmul.allow_tf32) else 1e-5
    assert float((o1.rgb - o2.rgb).abs().max().item()) < chunk_tol

    if _gsplat_available(dev):
        par = check_gsplat_parity()
        assert par["ok"], f"gsplat parity failed: {par}"


def test_unified_growth_binomial_surfel_safe_and_adam(dev: torch.device) -> None:
    torch.manual_seed(32)
    # Binomial relocation law invariant: N=2 copies strictly reduce opacity & adjust scale cleanly
    o_old = torch.tensor([0.75, 0.90], device=dev)
    s_old = torch.full((2, 3), 0.1, device=dev)
    o_new, s_new = compute_binomial_relocation_state(o_old, s_old, torch.tensor([2, 3], device=dev))
    assert (o_new < o_old).all() and (s_new < s_old).all() and torch.isfinite(s_new).all()

    # Surfel-safe growth: thin 16:16:1 flat surfel must NOT be split as needle, while true 100:2:1 needle IS split
    n = 32
    m = torch.randn(n, 3, device=dev) * 0.5 + torch.tensor([0.0, 0.0, 3.0], device=dev)
    q = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=dev).expand(n, 4).clone()
    ls = torch.full((n, 3), -2.5, device=dev)
    ls[0] = torch.log(torch.tensor([0.005, 0.08, 0.08], device=dev))   # clean 16:16:1 surface disk (s_max/s_mid=1.0)
    ls[1] = torch.log(torch.tensor([0.001, 0.002, 0.10], device=dev))  # extreme 1D needle (s_max/s_mid=50.0 > 8.0)
    op = torch.full((n, 1), 1.5, device=dev)
    op[2] = -6.0  # dead splat -> relocated
    ef = ExplicitGaussianField(m, q, ls, op, torch.zeros((n, 1, 3), device=dev), num_views=2, init_focal=64.0, sh_degree=1).to(dev)
    opt = torch.optim.Adam(ef.per_gaussian_parameters(), lr=1e-3)
    sum(p.square().sum() for p in ef.per_gaussian_parameters()).backward()
    opt.step()

    res = apply_unified_growth_step(
        ef, opt,
        pos_vec_acc=torch.zeros((n, 2), device=dev),
        pos_abs_acc=torch.full((n,), 1e-5, device=dev),
        sh_vec_acc=torch.zeros((n, 3), device=dev),
        sh_abs_acc=torch.zeros(n, device=dev),
        vis_counts=torch.ones(n, device=dev),
        max_scale_allowed=torch.full((n,), 5.0, device=dev),
        max_gaussians=64,
        dead_opacity=0.05,
        growth_ratio=0.10,
        needle_split_ratio=8.0,
        ext=1.0,
        step=10,
        adc_interval=10,
        adc_until_step=40,
    )
    assert res["relocated"] == 1 and res["split"] == 1 and ef.num_gaussians > n
    # Clean 16:16:1 disk at index 0 must NOT be split (s_max/s_mid == 1.0), while extreme needle at index 1 was shrunk along major axis!
    s0 = torch.exp(ef.log_scales.data[0]).sort().values
    s1 = torch.exp(ef.log_scales.data[1]).sort().values
    assert float((s0[2] / s0[1]).item()) < 1.2 and float((s1[2] / s1[1]).item()) < 35.0
    # Adam state must match resized parameters cleanly
    for p in ef.per_gaussian_parameters():
        assert opt.state[p]["exp_avg"].size(0) == ef.num_gaussians

    # Regression guard: invisible behind-wall ghosts (vis_counts == 0, op == 0.60) MUST NEVER be cloned or relocated onto!
    n2 = 40
    m2 = torch.zeros((n2, 3), device=dev)
    m2[:20, 0] = 0.0   # visible cluster
    m2[20:, 0] = 50.0  # unseen ghost cluster
    op2 = torch.full((n2, 1), 0.4, device=dev)  # sigmoid(0.4) ~ 0.60
    op2[0] = -6.0  # dead splat to relocate
    vis2 = torch.zeros(n2, device=dev)
    vis2[:20] = 5.0
    ef_g = ExplicitGaussianField(
        m2, torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=dev).expand(n2, 4).clone(),
        torch.full((n2, 3), -2.5, device=dev), op2, torch.zeros((n2, 1, 3), device=dev),
        num_views=2, init_focal=64.0, sh_degree=0,
    ).to(dev)
    opt_g = torch.optim.Adam(ef_g.per_gaussian_parameters(), lr=1e-3)
    res_g = apply_unified_growth_step(
        ef_g, opt_g,
        pos_vec_acc=torch.zeros((n2, 2), device=dev),
        pos_abs_acc=torch.where(vis2 > 0, torch.full((n2,), 1e-3, device=dev), torch.zeros(n2, device=dev)),
        sh_vec_acc=torch.zeros((n2, 3), device=dev),
        sh_abs_acc=torch.zeros(n2, device=dev),
        vis_counts=vis2,
        max_scale_allowed=torch.full((n2,), 5.0, device=dev),
        max_gaussians=80,
        dead_opacity=0.05,
        growth_ratio=0.30,
        needle_split_ratio=8.0,
        ext=1.0,
        step=10,
        adc_interval=10,
        adc_until_step=30,
    )
    assert (res_g["cloned"] + res_g["split"]) > 0 and res_g["relocated"] == 1
    # All newly added Gaussians & relocated dead splat must lie strictly in the visible x~0 cluster, ZERO in x=50 ghosts!
    assert int((ef_g.means.data[n2:, 0] > 25.0).sum().item()) == 0, "Invisible ghosts were cloned!"
    assert float(ef_g.means.data[0, 0].item()) < 25.0, "Dead splat was relocated onto invisible ghost!"


def test_trainer_geometry_lock_track_anchor_and_resume(dev: torch.device) -> None:
    imgs, m_gt, q_gt, ls_gt, op_gt, sh_gt, poses, K = _make_render_scene(dev, n_views=6)
    cal = SceneScaleCalibration().to(dev)
    cal.fit_from_seed(torch.zeros((2, 3), device=dev), m_gt)
    cfg = get_preset_config("smoke").with_overrides(
        consolidation_steps=20, adc_interval=10, adc_until_step=16, max_gaussians=120, sh_degree=1, holdout_every=3, ckpt_interval=10, resume=True,
    )

    # 1. Default geometry-locked training (zero pose drift!)
    ef = ExplicitGaussianField(m_gt + 0.04 * torch.randn_like(m_gt), q_gt, ls_gt, torch.zeros_like(op_gt), sh_gt * 0.5, num_views=6, init_focal=64.0, sh_degree=1).to(dev)
    for i, T in enumerate(poses):
        ef.set_view_pose_w2c(i, T)
    rot_before = ef.cam_rotvec.detach().clone()
    with tempfile.TemporaryDirectory() as td:
        ck_p = Path(td) / "step_ckpt.pt"
        SceneTrainer(cfg).consolidate(ef, imgs, cal, admitted_views=list(range(6)), ckpt_path=ck_p, max_steps_stop=10, stage2_reproj_px=0.35)
        assert ck_p.is_file()
        rep = SceneTrainer(cfg).consolidate(ef, imgs, cal, admitted_views=list(range(6)), ckpt_path=ck_p, stage2_reproj_px=0.35)
    assert rep.cameras_frozen and torch.allclose(ef.cam_rotvec.detach(), rot_before)
    assert rep.train_psnr > 17.5

    # 2. Track-reprojection anchor loss sanity (zero at exact GT pose, positive when perturbed)
    anchors = {}
    for vid, T in enumerate(poses[:2]):
        pc = m_gt[:12] @ T[:3, :3].t() + T[:3, 3]
        uv = (pc[:, :2] / pc[:, 2:3]) * 64.0 + torch.tensor([32.0, 24.0], device=dev)
        anchors[vid] = (m_gt[:12].cpu(), uv.cpu())
    l_exact = float(track_reprojection_anchor_loss(ef, [0, 1], anchors, K).item())
    ef.cam_rotvec.data[1] += 0.05
    l_pert = float(track_reprojection_anchor_loss(ef, [0, 1], anchors, K).item())
    assert l_exact < 1e-5 and l_pert > 1e-4

    # 3. Visible-only regularization invariant: invisible Gaussians get exact 0.0 gradient
    from ..train.losses import _regularization_terms

    ef.zero_grad(set_to_none=True)
    vm = torch.zeros(ef.num_gaussians, dtype=torch.bool, device=dev)
    vm[:8] = True
    reg = _regularization_terms(
        cfg.with_overrides(opacity_reg_weight=0.01, scale_reg_weight=0.01, needle_reg_weight=0.05),
        ef, ef.log_scales, ef.opacity_logits, torch.zeros((), device=dev), 2.0,
        exp_reg=torch.zeros((), device=dev), vis_mask=vm,
    )
    reg.backward()
    assert float(ef.opacity_logits.grad[8:].abs().max().item()) == 0.0
    assert float(ef.log_scales.grad[8:].abs().max().item()) == 0.0
    assert float(ef.sh_rest.grad[8:].abs().max().item()) == 0.0
    assert float(ef.opacity_logits.grad[:8].abs().sum().item()) > 0.0


def test_refine_poses_and_exposure_training(dev: torch.device) -> None:
    imgs, m_gt, q_gt, ls_gt, op_gt, sh_gt, poses, K = _make_render_scene(dev, n_views=6)
    cal = SceneScaleCalibration().to(dev)
    cal.fit_from_seed(torch.zeros((2, 3), device=dev), m_gt)

    # 1. --refine-poses (freeze_cameras=False) with 2D-3D track anchors: cameras refine safely without runaway drift
    ef = ExplicitGaussianField(m_gt.clone(), q_gt.clone(), ls_gt.clone(), op_gt.clone(), sh_gt.clone(), num_views=6, init_focal=64.0, sh_degree=0).to(dev)
    anchors = {}
    for i, T in enumerate(poses):
        T_init = T if i == 0 else (se3_exp(torch.tensor([0.02, -0.02, 0.01, 0.02, -0.01, 0.02], device=dev)) @ T)
        ef.set_view_pose_w2c(i, T_init)
        pc = m_gt[:16] @ T[:3, :3].t() + T[:3, 3]
        uv = (pc[:, :2] / pc[:, 2:3]) * 64.0 + torch.tensor([32.0, 24.0], device=dev)
        anchors[i] = (m_gt[:16].cpu(), uv.cpu())
    rot_init = ef.cam_rotvec.detach().clone()
    cfg_ref = get_preset_config("smoke").with_overrides(
        consolidation_steps=20, adc_interval=10, adc_until_step=16, max_gaussians=80, sh_degree=0, holdout_every=0,
        freeze_cameras=False, track_anchor_weight=0.2,
    )
    rep_ref = SceneTrainer(cfg_ref).consolidate(ef, imgs, cal, admitted_views=list(range(6)), anchor_view=0, track_anchors=anchors)
    assert not rep_ref.cameras_frozen
    # Anchor view 0 must stay locked while non-anchor cameras refine cleanly under track_anchor_weight
    assert float((ef.cam_rotvec.detach()[0] - rot_init[0]).abs().max().item()) < 1e-6
    delta_non_anc = float((ef.cam_rotvec.detach()[1:] - rot_init[1:]).abs().max().item())
    assert 1e-5 < delta_non_anc < 0.25, f"Unexpected pose refinement delta={delta_non_anc}"

    # 2. Regularized per-view affine exposure (--use-exposure) with checkpoint resume
    ef_exp = ExplicitGaussianField(
        m_gt + 0.03 * torch.randn_like(m_gt), q_gt, ls_gt, torch.zeros_like(op_gt), sh_gt * 0.5,
        num_views=6, init_focal=64.0, sh_degree=1, use_exposure=True,
    ).to(dev)
    for i, T in enumerate(poses):
        ef_exp.set_view_pose_w2c(i, T)
    cfg_e = get_preset_config("smoke").with_overrides(
        use_exposure=True, consolidation_steps=16, adc_interval=8, adc_until_step=12,
        max_gaussians=128, sh_degree=1, holdout_every=0, ckpt_interval=8, resume=True,
    )
    with tempfile.TemporaryDirectory() as td:
        ck_e = Path(td) / "exp_ckpt.pt"
        SceneTrainer(cfg_e).consolidate(ef_exp, imgs, cal, admitted_views=list(range(6)), ckpt_path=ck_e, max_steps_stop=8, stage2_reproj_px=0.3)
        assert ck_e.is_file()
        rep_e = SceneTrainer(cfg_e).consolidate(ef_exp, imgs, cal, admitted_views=list(range(6)), ckpt_path=ck_e, stage2_reproj_px=0.3)
    assert rep_e.train_psnr > 16.0 and ef_exp.num_gaussians >= 48


def test_spatial_block_engine_halo_sync(dev: torch.device) -> None:
    imgs, m_gt, q_gt, ls_gt, op_gt, sh_gt, poses, K = _make_render_scene(dev, n_views=6)
    cal = SceneScaleCalibration().to(dev)
    cal.fit_from_seed(torch.zeros((2, 3), device=dev), m_gt)
    ef = ExplicitGaussianField(m_gt, q_gt, ls_gt, torch.zeros_like(op_gt), sh_gt * 0.5, num_views=6, init_focal=64.0, sh_degree=1).to(dev)
    for i, T in enumerate(poses):
        ef.set_view_pose_w2c(i, T)
    cfg_b = get_preset_config("smoke").with_overrides(
        num_spatial_blocks=2, block_max_gaussians=90, block_coarse_steps=10, block_coarse_max_gaussians=64,
        consolidation_steps=12, adc_interval=6, adc_until_step=10, sh_degree=1, resume=True,
    )
    with tempfile.TemporaryDirectory() as td:
        # Pause cleanly after 1 block (--stop-after-blocks 1), then resume to finish block 2 + merge
        rep_p, ply_p0 = SpatialBlockEngine(cfg_b).consolidate_blocks(
            ef, imgs, cal, admitted_views=list(range(6)), out_dir=Path(td), stage2_reproj_px=0.35, stop_after_blocks=1
        )
        assert rep_p.num_blocks_merged == 0 and str(ply_p0) in ("", ".")
        rep, ply_p = SpatialBlockEngine(cfg_b).consolidate_blocks(
            ef, imgs, cal, admitted_views=list(range(6)), out_dir=Path(td), stage2_reproj_px=0.35, stop_after_blocks=0
        )
        assert ply_p.is_file() and rep.num_blocks_merged == 2 and rep.cameras_frozen
        s0_p = Path(td) / "stage3_blocks" / "block_000.ply"
        s1_p = Path(td) / "stage3_blocks" / "block_001.ply"
        assert (Path(td) / "stage3_blocks" / "block_000_halo.pt").is_file()
        assert (Path(td) / "stage3_blocks" / "block_001_halo.pt").is_file()
        b0 = load_standard_ply(s0_p)
        b1 = load_standard_ply(s1_p)
        loaded = load_standard_ply(ply_p)
        assert loaded["means"].size(0) == rep.final_gaussians == (b0["means"].size(0) + b1["means"].size(0))
        # Strict disjoint interior check: block_000 and block_001 bounding boxes must not overlap across the KD split axis!
        if b0["means"].size(0) > 0 and b1["means"].size(0) > 0:
            min0, max0 = b0["means"].min(dim=0).values, b0["means"].max(dim=0).values
            min1, max1 = b1["means"].min(dim=0).values, b1["means"].max(dim=0).values
            separated = bool(((max0 <= min1 + 1e-5) | (max1 <= min0 + 1e-5)).any().item())
            assert separated, f"Block interiors overlap along all axes! b0=[{min0},{max0}] b1=[{min1},{max1}]"


def test_v2_2dgs_packed_surfel_losses_and_halo_hygiene(dev: torch.device) -> None:
    from ..core.geometry import SpatialBlock
    from ..train.block_engine import _extract_boundary_halo_cpu
    from ..train.losses import _regularization_terms

    # 1. Regression guard for losses.py:152 — flat 16:16:1 surfels MUST get ZERO needle penalty in both 2DGS and 3DGS!
    ls_test = torch.log(
        torch.tensor(
            [
                [0.08, 0.08, 0.005],  # flat 16:16:1 surfel -> 0 penalty
                [0.10, 0.004, 0.002], # 1D needle (25:1 tangent aspect) -> strictly positive penalty
            ],
            device=dev,
            dtype=torch.float32,
        )
    )
    ef_dummy = ExplicitGaussianField(
        torch.zeros((2, 3), device=dev),
        torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=dev).expand(2, 4).clone(),
        ls_test.clone(),
        torch.ones((2, 1), device=dev),
        torch.zeros((2, 1, 3), device=dev),
        num_views=2,
        init_focal=64.0,
        sh_degree=0,
    ).to(dev)
    for smode in ("2dgs", "3dgs"):
        cfg_n = get_preset_config("smoke").with_overrides(
            surface_mode=smode, needle_reg_weight=0.10, needle_aspect_thresh=6.0, opacity_reg_weight=0.0, scale_reg_weight=0.0
        )
        # Only surfel visible -> penalty must be exact 0.0
        l_surf = _regularization_terms(
            cfg_n, ef_dummy, ls_test, ef_dummy.opacity_logits, torch.zeros((), device=dev), 1.0,
            exp_reg=torch.zeros((), device=dev), vis_mask=torch.tensor([True, False], device=dev),
        )
        assert float(l_surf.item()) == 0.0, f"{smode} penalized flat 16:16:1 surfel: {l_surf.item()}"
        # Only needle visible -> penalty must be strictly positive
        l_ndl = _regularization_terms(
            cfg_n, ef_dummy, ls_test, ef_dummy.opacity_logits, torch.zeros((), device=dev), 1.0,
            exp_reg=torch.zeros((), device=dev), vis_mask=torch.tensor([False, True], device=dev),
        )
        assert float(l_ndl.item()) > 0.05, f"{smode} failed to penalize 1D needle: {l_ndl.item()}"

    # 2. Regression guard for Halo giant-splat pollution — giant s=10.0 sky blobs must NEVER leak into boundary halo!
    n_ok, n_giant = 100, 10
    m_h = torch.zeros((n_ok + n_giant, 3), dtype=torch.float32)
    m_h[:, 0] = 0.95  # right next to block interior_max x=1.0
    ls_h = torch.full((n_ok + n_giant, 3), float(torch.log(torch.tensor(0.01)).item()), dtype=torch.float32)
    ls_h[n_ok:, :] = float(torch.log(torch.tensor(10.0)).item())  # 1000x giant sky monsters!
    op_h = torch.full((n_ok + n_giant, 1), 2.5, dtype=torch.float32)
    baked_h = {
        "means": m_h,
        "quats": torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(n_ok + n_giant, 4).clone(),
        "log_scales": ls_h,
        "opacity_logits": op_h,
        "sh_dc": torch.zeros((n_ok + n_giant, 1, 3)),
        "sh_rest": torch.zeros((n_ok + n_giant, 0, 3)),
    }
    blk_h = SpatialBlock(
        block_id=0,
        interior_min=torch.tensor([0.0, -1.0, -1.0]),
        interior_max=torch.tensor([1.0, 1.0, 1.0]),
        halo_min=torch.tensor([-0.2, -1.2, -1.2]),
        halo_max=torch.tensor([1.2, 1.2, 1.2]),
        view_ids=[0],
    )
    hc = _extract_boundary_halo_cpu(baked_h, blk_h, torch.tensor([0.0, -1.0, -1.0]), torch.tensor([2.0, 1.0, 1.0]), halo_ratio=0.15, is_2dgs=True)
    assert hc["means"].size(0) == n_ok, f"Expected {n_ok} clean halo splats, got {hc['means'].size(0)}"
    assert float(torch.exp(hc["log_scales"]).max().item()) < 0.05, "Giant overdraw splat leaked into boundary halo!"

    # 3. End-to-end 2DGS (depth distortion + normal consistency + thin surfel clamp) AND packed 3DGS training check
    imgs, m_gt, q_gt, ls_gt, op_gt, sh_gt, poses, K = _make_render_scene(dev, n_views=6)
    cal = SceneScaleCalibration().to(dev)
    cal.fit_from_seed(torch.zeros((2, 3), device=dev), m_gt)
    for smode in ("2dgs", "3dgs"):
        ef2 = ExplicitGaussianField(
            m_gt + 0.03 * torch.randn_like(m_gt), q_gt.clone(), ls_gt.clone(), torch.zeros_like(op_gt), sh_gt * 0.5,
            num_views=6, init_focal=64.0, sh_degree=1,
        ).to(dev)
        for i, T in enumerate(poses):
            ef2.set_view_pose_w2c(i, T)
        cfg_m = get_preset_config("smoke").with_overrides(
            surface_mode=smode, packed_gsplat=True, adaptive_growth=True,
            consolidation_steps=16, adc_interval=8, adc_until_step=12, max_gaussians=120, sh_degree=1, holdout_every=0,
            dist_loss_weight=0.01, normal_loss_weight=0.05, dist_start_frac=0.2, normal_start_frac=0.25,
        )
        rep_m = SceneTrainer(cfg_m).consolidate(ef2, imgs, cal, admitted_views=list(range(6)), stage2_reproj_px=0.35)
        assert rep_m.train_psnr > 15.0 and ef2.num_gaussians >= 48
        if dev.type == "cuda" and _gsplat_available(dev) and smode == "2dgs":
            assert rep_m.backend_used.startswith("gsplat_2dgs")
            sc2 = torch.exp(ef2.log_scales.data)
            # 2DGS surfels must have razor-thin normal axis s_z <= 0.05 * min(s_x, s_y)
            assert float((sc2[:, 2] / torch.minimum(sc2[:, 0], sc2[:, 1]).clamp_min(1e-8)).max().item()) < 0.05

    # 4. v2.1 regression guard: aerial-scale surfels (s_max < 0.008*ext) MUST still split when screen-space max_radii_px >= 5px
    n_ae = 32
    ef_ae = ExplicitGaussianField(
        torch.randn((n_ae, 3), device=dev) * 0.5,
        torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=dev).repeat(n_ae, 1),
        torch.log(torch.tensor([[0.010, 0.010, 0.0002]], device=dev)).repeat(n_ae, 1),
        torch.full((n_ae, 1), 1.5, device=dev),
        torch.zeros((n_ae, 1, 3), device=dev),
        num_views=4, init_focal=64.0, sh_degree=0,
    ).to(dev)
    opt_ae = torch.optim.Adam(ef_ae.per_gaussian_parameters(), lr=1e-3)
    res_ae = apply_unified_growth_step(
        ef_ae, opt_ae,
        pos_vec_acc=torch.full((n_ae, 2), 9e-5, device=dev),
        pos_abs_acc=torch.full((n_ae,), 9e-5, device=dev),
        sh_vec_acc=torch.zeros((n_ae, 3), device=dev),
        sh_abs_acc=torch.zeros((n_ae,), device=dev),
        vis_counts=torch.ones((n_ae,), device=dev),
        max_scale_allowed=torch.full((n_ae,), 1.0, device=dev),
        max_gaussians=128,
        dead_opacity=0.05,
        growth_ratio=0.10,
        needle_split_ratio=8.0,
        ext=3.1,
        step=100,
        adc_interval=100,
        adc_until_step=1000,
        pos_grad_thresh=0.00006,
        is_2dgs=True,
        adaptive_growth=True,
        max_radii_px=torch.full((n_ae,), 14.0, device=dev),
        split_rad_px=5.0,
    )
    assert res_ae["split"] > 0, f"Blurry 14px aerial surfels failed to split under v2.1 screen-space rule: {res_ae}"
    assert float(torch.exp(ef_ae.log_scales.data[:, :2]).min().item()) < 0.008, "Split child surfels did not shrink!"

    # Direct packed 2DGS forward/backward exact parity against unpacked 2DGS (v2.3)
    if dev.type == "cuda" and _gsplat_available(dev):
        m_u = m_gt.clone().requires_grad_(True)
        m_p = m_gt.clone().requires_grad_(True)
        sh_u = sh_gt.clone().requires_grad_(True)
        sh_p = sh_gt.clone().requires_grad_(True)
        T2 = torch.stack(poses[:2], dim=0)
        from ..train.renderer import render_gaussians_batch
        ou = render_gaussians_batch(
            m_u, q_gt, ls_gt, op_gt, sh_u, T2, K, 64, 48,
            sh_degree=0, surface_mode="2dgs", packed=False, track_2d_grad=True, need_depth=True, distloss=True,
        )
        op_b = render_gaussians_batch(
            m_p, q_gt, ls_gt, op_gt, sh_p, T2, K, 64, 48,
            sh_degree=0, surface_mode="2dgs", packed=True, track_2d_grad=True, need_depth=True, distloss=True,
        )
        assert op_b.backend_used == "gsplat_2dgs_packed"
        assert float((ou.rgb - op_b.rgb).abs().max().item()) < 1e-5
        assert float((ou.median_depth - op_b.median_depth).abs().max().item()) < 1e-5
        assert float((ou.normals - op_b.normals).abs().max().item()) < 1e-5
        (ou.rgb.sum() + ou.distort.sum()).backward()
        (op_b.rgb.sum() + op_b.distort.sum()).backward()
        assert float((m_u.grad - m_p.grad).abs().max().item()) < 1e-3
        assert op_b.grad_2d is not None and op_b.grad_2d.grad is not None and op_b.packed_gaussian_ids is not None
        # Empty frustum (all points behind camera) must not crash in packed 2DGS mode
        m_neg = m_gt.clone()
        m_neg[:, 2] = -5.0
        o_emp = render_gaussians_batch(m_neg, q_gt, ls_gt, op_gt, sh_gt, T2, K, 64, 48, sh_degree=0, surface_mode="2dgs", packed=True)
        assert o_emp.rgb.shape == (2, 48, 64, 3) and float(o_emp.alpha.max().item()) == 0.0


def test_direct_surfel_zncc_plane_sweep_and_orientation(dev: torch.device) -> None:
    from ..core.geometry import quat_to_rotmat
    from ..train.direct_surfel import _normal_to_quat, _plane_sweep_zncc_single

    torch.manual_seed(91)
    # 1. Exact local +Z surface normal alignment invariant for _normal_to_quat
    n_gt = F.normalize(torch.randn(128, 3, device=dev), dim=-1)
    q_n = _normal_to_quat(n_gt)
    R_n = quat_to_rotmat(q_n)
    local_z = R_n[:, :, 2]
    assert float((local_z - n_gt).abs().max().item()) < 1e-5, "Surfel local +Z axis failed to match target normal!"
    det_r = torch.linalg.det(R_n)
    assert float((det_r - 1.0).abs().max().item()) < 1e-5, "Surfel tangent frame is not right-handed SO(3)!"

    # 2. Pure-geometry ZNCC plane-sweep depth recovery on a textured fronto-parallel plane at Z_gt = 2.40
    H, W = 64, 80
    fx, fy, cx, cy = 80.0, 80.0, 40.0, 32.0
    K = torch.tensor([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], device=dev, dtype=torch.float32)
    z_gt = 2.40

    def _plane_texture(x_w: torch.Tensor, y_w: torch.Tensor) -> torch.Tensor:
        r = 0.5 + 0.35 * torch.sin(5.0 * x_w + 2.3 * y_w) * torch.cos(3.7 * y_w)
        g = 0.5 + 0.35 * torch.cos(6.1 * x_w - 4.2 * y_w)
        b = 0.5 + 0.35 * torch.sin(4.4 * x_w * x_w + 5.5 * y_w)
        return torch.stack((r, g, b), dim=0).clamp(0.0, 1.0)

    ys = torch.arange(H, device=dev, dtype=torch.float32) + 0.5
    xs = torch.arange(W, device=dev, dtype=torch.float32) + 0.5
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")

    def _render_plane_view(tx: float, ty: float) -> tuple[torch.Tensor, torch.Tensor]:
        # Camera translated at (-tx, -ty, 0) in world -> T_w2c has translation (+tx, +ty, 0)
        xw = ((gx - cx) / fx) * z_gt - tx
        yw = ((gy - cy) / fy) * z_gt - ty
        img = _plane_texture(xw, yw)
        T = torch.eye(4, device=dev, dtype=torch.float32)
        T[0, 3] = tx
        T[1, 3] = ty
        return img, T

    ref_img, T_ref = _render_plane_view(0.0, 0.0)
    src0, T_s0 = _render_plane_view(0.18, 0.0)
    src1, T_s1 = _render_plane_view(-0.16, 0.10)
    d_est, zncc_best, _ = _plane_sweep_zncc_single(
        ref_img.unsqueeze(0),
        torch.stack((src0, src1), dim=0),
        T_ref,
        torch.stack((T_s0, T_s1), dim=0),
        K,
        d_min=1.0,
        d_max=5.0,
        num_planes=48,
        depth_chunk=16,
    )
    # Inspect interior patch (away from shifted borders)
    d_mid = d_est[12:H - 12, 14:W - 14]
    z_mid = zncc_best[12:H - 12, 14:W - 14]
    rel_err = float((d_mid - z_gt).abs().median().item()) / z_gt
    assert rel_err < 0.02, f"DirectSurfel ZNCC plane-sweep median rel depth err too high: {rel_err:.4f}"
    assert float(z_mid.median().item()) > 0.85, f"DirectSurfel ZNCC score too low: {float(z_mid.median().item()):.3f}"


def test_native_res_tiled_parity_and_camera_lock(dev: torch.device) -> None:
    import numpy as np
    from PIL import Image
    from ..core.data import load_image_set
    from ..train.renderer import render_gaussians, render_gaussians_tiled

    # 1. Hard-requirement native full-res load (width=0, height=0) preserves exact native (W, H) without resizing
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        arr0 = np.zeros((74, 118, 3), dtype=np.uint8)
        arr0[10:30, 20:50, 0] = 220
        Image.fromarray(arr0).save(td_p / "a.png")
        Image.fromarray(arr0).save(td_p / "b.png")
        imgs_nat = load_image_set(td_p, width=0, height=0, device=dev)
        assert imgs_nat.width == 118 and imgs_nat.height == 74
        crop = imgs_nat.get_rgb_crop(0, 20, 10, 30, 20, dev)
        assert crop.shape == (20, 30, 3) and float(crop[..., 0].mean().item()) > 0.8

    # 2. Exact 1:1 native-pixel K_crop tiled rendering matches full-frame rendering to < 1e-5
    torch.manual_seed(101)
    G = 256
    m = torch.randn(G, 3, device=dev) * 0.4 + torch.tensor([0.0, 0.0, 2.8], device=dev)
    q = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=dev).expand(G, 4).clone()
    ls = torch.full((G, 3), -2.8, device=dev)
    op = torch.ones((G, 1), device=dev)
    sh = torch.rand((G, 1, 3), device=dev)
    T = torch.eye(4, device=dev)
    W, H = 96, 64
    K = torch.tensor([[80.0, 0.0, 48.0], [0.0, 80.0, 32.0], [0.0, 0.0, 1.0]], device=dev)
    smode = "2dgs" if dev.type == "cuda" else "3dgs"
    o_full = render_gaussians(m, q, ls, op, sh, T, K, W, H, sh_degree=0, surface_mode=smode, packed=True)
    rgb_st = torch.empty_like(o_full.rgb)
    for y0 in (0, 32):
        for x0 in (0, 48):
            Kt = K.clone()
            Kt[0, 2] -= float(x0)
            Kt[1, 2] -= float(y0)
            ot = render_gaussians(m, q, ls, op, sh, T, Kt, 48, 32, sh_degree=0, surface_mode=smode, packed=True)
            rgb_st[y0 : y0 + 32, x0 : x0 + 48] = ot.rgb
    assert float((o_full.rgb - rgb_st).abs().max().item()) < 1e-4
    # Also verify render_gaussians_tiled wrapper
    rgb_t, alp_t = render_gaussians_tiled(m, q, ls, op, sh, T, K, W, H, sh_degree=0, surface_mode=smode, packed=True)
    assert rgb_t.shape == (H, W, 3) and alp_t.shape == (H, W) and float((rgb_t.to(dev) - o_full.rgb).abs().max().item()) < 1e-4

    # 3. Scale-invariant camera auto-lock: 3.4 px reproj on 8192px (0.41px @ 1K) MUST stay locked!
    tr = SceneTrainer(get_preset_config("ultra"))
    assert tr._resolve_freeze_cameras(None, 3.40, max_img_side=8192) is True
    assert tr._resolve_freeze_cameras(None, 20.0, max_img_side=8192) is False
    assert tr._resolve_freeze_cameras(None, 0.40, max_img_side=960) is True
    assert tr._resolve_freeze_cameras(None, 2.50, max_img_side=960) is False


def test_v31_frustum_cull_ssim_and_area_split(dev: torch.device) -> None:
    import math
    from ..field.explicit import ExplicitGaussianField
    from ..train.growth import _split_explicit_along_major
    from ..train.renderer import render_gaussians, ssim_score_batch

    # 1. Frustum culling in ExplicitGaussianField.render_attributes_for_views: forward & backward parity
    torch.manual_seed(311)
    n_vis, n_far = 60, 140
    m_vis = torch.randn(n_vis, 3, device=dev) * 0.25 + torch.tensor([0.0, 0.0, 3.0], device=dev)
    m_far = torch.randn(n_far, 3, device=dev) * 0.5 + torch.tensor([40.0, 0.0, -5.0], device=dev)
    means0 = torch.cat((m_vis, m_far), dim=0)
    quats0 = torch.nn.functional.normalize(torch.randn(n_vis + n_far, 4, device=dev), dim=-1)
    ls0 = torch.full((n_vis + n_far, 3), -3.0, device=dev)
    op0 = torch.full((n_vis + n_far, 1), 1.0, device=dev)
    dc0 = torch.randn(n_vis + n_far, 1, 3, device=dev) * 0.3
    rest0 = torch.randn(n_vis + n_far, 3, 3, device=dev) * 0.05

    f_full = ExplicitGaussianField(means0, quats0, ls0, op0, dc0, num_views=1, init_focal=90.0, sh_degree=1, sh_rest=rest0)
    f_cull = ExplicitGaussianField(means0, quats0, ls0, op0, dc0, num_views=1, init_focal=90.0, sh_degree=1, sh_rest=rest0)
    T = torch.eye(4, device=dev)
    W, H = 64, 48
    K = torch.tensor([[90.0, 0.0, 32.0], [0.0, 90.0, 24.0], [0.0, 0.0, 1.0]], device=dev)
    smode = "2dgs" if dev.type == "cuda" else "3dgs"

    m_a, q_a, ls_a, op_a, sh_a = f_full.render_attributes(sh_degree_override=1)
    o_full = render_gaussians(m_a, q_a, ls_a, op_a, sh_a, T, K, W, H, sh_degree=1, surface_mode=smode, packed=True)
    (o_full.rgb ** 2).mean().backward()

    a_idx, m_c, q_c, ls_c, op_c, sh_c = f_cull.render_attributes_for_views(
        T, K, W, H, sh_degree_override=1, frustum_cull_min_n=1,
    )
    assert a_idx is not None and int(a_idx.numel()) == n_vis, f"expected {n_vis} active splats, got {a_idx}"
    o_cull = render_gaussians(m_c, q_c, ls_c, op_c, sh_c, T, K, W, H, sh_degree=1, surface_mode=smode, packed=True)
    (o_cull.rgb ** 2).mean().backward()

    rgb_err = float((o_full.rgb.detach() - o_cull.rgb.detach()).abs().max().item())
    grad_err = float((f_full.means.grad[:n_vis] - f_cull.means.grad[:n_vis]).abs().max().item())
    assert rgb_err < 1e-4, f"frustum-culled forward RGB mismatch: {rgb_err}"
    assert grad_err < 1e-4, f"frustum-culled backward grad mismatch: {grad_err}"
    assert float(f_cull.means.grad[n_vis:].abs().max().item()) == 0.0

    # 2. Fast batched separable 15-ch SSIM matches explicit 2D Gaussian conv2d SSIM (< 1e-5)
    x = torch.rand(2, 48, 64, 3, device=dev)
    y = (x + 0.15 * torch.randn_like(x)).clamp(0.0, 1.0)
    ws = 11
    ssim_fast = ssim_score_batch(x, y, window_size=ws)
    coords = torch.arange(ws, device=dev, dtype=torch.float32) - ws // 2
    g1 = torch.exp(-(coords ** 2) / (2.0 * 1.5 ** 2))
    g1 = g1 / g1.sum()
    k2 = (g1[:, None] * g1[None, :]).view(1, 1, ws, ws).expand(3, 1, ws, ws).contiguous()
    pad = ws // 2
    xp, yp = x.permute(0, 3, 1, 2), y.permute(0, 3, 1, 2)
    mu_x = torch.nn.functional.conv2d(xp, k2, padding=pad, groups=3)
    mu_y = torch.nn.functional.conv2d(yp, k2, padding=pad, groups=3)
    sx2 = torch.nn.functional.conv2d(xp * xp, k2, padding=pad, groups=3) - mu_x * mu_x
    sy2 = torch.nn.functional.conv2d(yp * yp, k2, padding=pad, groups=3) - mu_y * mu_y
    sxy = torch.nn.functional.conv2d(xp * yp, k2, padding=pad, groups=3) - mu_x * mu_y
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim_ref = (((2.0 * mu_x * mu_y + c1) * (2.0 * sxy + c2)) / ((mu_x * mu_x + mu_y * mu_y + c1) * (sx2 + sy2 + c2).clamp_min(1e-8))).mean(dim=1)
    ssim_err = float((ssim_fast - ssim_ref).abs().max().item())
    assert ssim_err < 1e-5, f"separable SSIM mismatch vs 2D reference: {ssim_err}"

    # 3. 2DGS surface-area-conserving split: two children together preserve/exceed parent disc area
    n_sp = 32
    ls_init = torch.stack((
        torch.full((n_sp,), -2.5, device=dev),
        torch.full((n_sp,), -3.0, device=dev),
        torch.full((n_sp,), -7.0, device=dev),
    ), dim=1)
    f_sp = ExplicitGaussianField(
        torch.zeros(n_sp, 3, device=dev),
        torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=dev).expand(n_sp, 4).clone(),
        ls_init,
        torch.ones(n_sp, 1, device=dev),
        torch.zeros(n_sp, 1, 3, device=dev),
        num_views=1, init_focal=90.0, sh_degree=0,
    )
    opt_sp = torch.optim.Adam(f_sp.per_gaussian_parameters(), lr=1e-3)
    area_before = float((torch.exp(ls_init[:, 0]) * torch.exp(ls_init[:, 1])).sum().item())
    add_lists: tuple[list[torch.Tensor], ...] = ([], [], [], [], [], [])
    n_added = _split_explicit_along_major(
        f_sp, opt_sp, f_sp.per_gaussian_parameters(),
        torch.arange(n_sp, device=dev), torch.exp(ls_init),
        offset_frac=0.35, scale_mult=0.625, uniform_shrink=True, is_2dgs=True, add_lists=add_lists,
    )
    assert n_added == n_sp
    ls_after = torch.cat((f_sp.log_scales.data, add_lists[2][0]), dim=0)
    area_after = float((torch.exp(ls_after[:, 0]) * torch.exp(ls_after[:, 1])).sum().item())
    assert area_after >= area_before * 1.05, f"2DGS split collapsed surface area: {area_after:.4f} < {area_before:.4f}"
    flat_gap = float((torch.minimum(ls_after[:, 0], ls_after[:, 1]) - ls_after[:, 2]).min().item())
    assert flat_gap >= 3.99, f"2DGS split lost flat normal scale_2: min_gap={flat_gap:.3f}"


def test_v32_circular_inpaint_transient_and_multiblock_exposure(dev: torch.device) -> None:
    from ..train.direct_surfel import _inpaint_depth_circular_safe
    from ..train.losses import _transient_occluder_weights

    # 1. Circular edge-stopping depth inpainting: fills smooth bounded void isotropically, blocks 50% cliff jump!
    H, W = 64, 64
    dep = torch.full((H, W), 3.0, device=dev)
    valid = torch.ones((H, W), dtype=torch.bool, device=dev)
    # Punch a small circular hole in smooth plane
    yy, xx = torch.meshgrid(torch.arange(H, device=dev), torch.arange(W, device=dev), indexing="ij")
    hole = ((yy - 32) ** 2 + (xx - 32) ** 2) <= 49
    valid[hole] = False
    dep[hole] = 0.0
    dep_out, ok_out = _inpaint_depth_circular_safe(dep, valid, radius=7, passes=3, max_rel_spread=0.08)
    assert bool(ok_out[hole].all().item())
    assert float((dep_out[hole] - 3.0).abs().max().item()) < 0.02

    # Punch a hole straddling a 50% depth cliff (3.0 vs 6.0): edge-stopping guard must refuse to smear cliff!
    dep2 = torch.where(xx < 32, torch.full((H, W), 3.0, device=dev), torch.full((H, W), 6.0, device=dev))
    valid2 = torch.ones((H, W), dtype=torch.bool, device=dev)
    valid2[28:36, 28:36] = False
    dep2[28:36, 28:36] = 0.0
    _, ok_cliff = _inpaint_depth_circular_safe(dep2, valid2, radius=7, passes=1, max_rel_spread=0.08)
    assert not bool(ok_cliff[32, 32].item()), "edge-stopping inpaint smeared across a 50% depth cliff!"

    # 2. Transient occluder weighting: downweights black landing-gear blob on alpha=1, preserves 1.0 on alpha=0 holes!
    pred = torch.full((64, 64, 3), 0.65, device=dev)
    tgt = pred.clone()
    tgt[44:64, 0:20, :] = 0.02  # black occluder in bottom-left corner
    tgt[0:12, 48:64, :] = 0.05  # genuine hole region
    alpha = torch.ones((64, 64), device=dev)
    alpha[0:12, 48:64] = 0.10
    w = _transient_occluder_weights(pred, tgt, alpha)
    assert float(w[50:60, 4:14].mean().item()) < 0.30, f"occluder blob not downweighted: {w[50:60, 4:14].mean().item()}"
    assert float(w[2:10, 50:60].min().item()) == 1.0, "alpha<=0.75 coverage hole must retain exact 1.0 weight!"
    assert float(w[10:30, 10:30].min().item()) > 0.98, "clean static pixels were falsely downweighted!"

    # 3. 3DGS multi-block CoarseScaffold -> Phase-2 frozen exposure consistency
    imgs, m_gt, q_gt, ls_gt, op_gt, sh_gt, poses, _ = _make_render_scene(dev, n_views=6)
    cal = SceneScaleCalibration().to(dev)
    cal.fit_from_seed(torch.zeros((2, 3), device=dev), m_gt)
    ef = ExplicitGaussianField(
        m_gt + 0.03 * torch.randn_like(m_gt), q_gt.clone(), ls_gt.clone(), torch.zeros_like(op_gt), sh_gt * 0.5,
        num_views=6, init_focal=64.0, sh_degree=1, use_exposure=True,
    ).to(dev)
    for i, T in enumerate(poses):
        ef.set_view_pose_w2c(i, T)
    with tempfile.TemporaryDirectory() as td:
        cfg_mb = get_preset_config("smoke").with_overrides(
            surface_mode="3dgs", use_exposure=True, num_spatial_blocks=2,
            block_coarse_steps=8, block_coarse_max_gaussians=96,
            block_max_gaussians=120, consolidation_steps=12, adc_interval=6, adc_until_step=8,
            holdout_every=0, resume=False,
        )
        rep_mb, ply_mb = SpatialBlockEngine(cfg_mb).consolidate_blocks(
            ef, imgs, cal, admitted_views=list(range(6)), out_dir=Path(td), anchor_view=0, eval_heldout_align=False,
        )
        assert rep_mb.num_blocks_merged == 2 and ply_mb.is_file() and rep_mb.final_gaussians > 0
        # Masked per-view exposure must keep bounds [0.72, 1.38] / [-0.18, 0.18] (no dense-Adam momentum explosion!)
        assert float(ef.exp_gain.min().item()) >= 0.719 and float(ef.exp_gain.max().item()) <= 1.381
        assert float(ef.exp_bias.min().item()) >= -0.181 and float(ef.exp_bias.max().item()) <= 0.181


TESTS: list[tuple[str, object, bool]] = [
    ("train_renderer_autograd_chunk_parity", test_renderer_autograd_chunk_and_gsplat_parity, True),
    ("train_unified_growth_surfel_safe_adam", test_unified_growth_binomial_surfel_safe_and_adam, True),
    ("train_geometry_lock_track_anchor_resume", test_trainer_geometry_lock_track_anchor_and_resume, True),
    ("train_refine_poses_and_exposure", test_refine_poses_and_exposure_training, True),
    ("train_block_engine_halo_sync", test_spatial_block_engine_halo_sync, True),
    ("train_v2_2dgs_packed_losses_halo_hygiene", test_v2_2dgs_packed_surfel_losses_and_halo_hygiene, True),
    ("train_direct_surfel_zncc_plane_sweep", test_direct_surfel_zncc_plane_sweep_and_orientation, True),
    ("train_native_res_tiled_parity_and_camera_lock", test_native_res_tiled_parity_and_camera_lock, True),
    ("train_v31_frustum_cull_ssim_and_area_split", test_v31_frustum_cull_ssim_and_area_split, True),
    ("train_v32_circular_inpaint_transient_multiblock", test_v32_circular_inpaint_transient_and_multiblock_exposure, True),
]
