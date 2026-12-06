"""Renderer autograd/parity, unified JSTP-MCMC growth, geometry-locked SceneTrainer & Halo Sync SpatialBlockEngine."""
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

    # Depth-chunk invariance
    o1 = render_gaussians(means.detach(), quats.detach(), ls.detach(), op.detach(), sh.detach(), torch.eye(4, device=dev), K, w, h, depth_chunk=1, backend="torch_tile")
    o2 = render_gaussians(means.detach(), quats.detach(), ls.detach(), op.detach(), sh.detach(), torch.eye(4, device=dev), K, w, h, depth_chunk=8, backend="torch_tile")
    assert float((o1.rgb - o2.rgb).abs().max().item()) < 1e-5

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

    # Surfel-safe growth: flat surfel must NOT be split as needle, while true needle IS split
    n = 32
    m = torch.randn(n, 3, device=dev) * 0.5 + torch.tensor([0.0, 0.0, 3.0], device=dev)
    q = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=dev).expand(n, 4).clone()
    ls = torch.full((n, 3), -2.5, device=dev)
    ls[0] = torch.log(torch.tensor([0.02, 0.08, 0.08], device=dev))   # clean 4:4:1 surface disk (s_max/s_min = 4.0 <= 8.0)
    ls[1] = torch.log(torch.tensor([0.001, 0.002, 0.10], device=dev))  # extreme needle (s_max/s_min = 100.0 > 8.0)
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
    # Clean 4:4:1 disk at index 0 must NOT be split (s_max/s_min <= 4.1), while extreme needle at index 1 was shrunk along major axis!
    s0 = torch.exp(ef.log_scales.data[0]).sort().values
    s1 = torch.exp(ef.log_scales.data[1]).sort().values
    assert float((s0[2] / s0[0]).item()) < 4.2 and float((s1[2] / s1[1]).item()) < 35.0
    # Adam state must match resized parameters cleanly
    for p in ef.per_gaussian_parameters():
        assert opt.state[p]["exp_avg"].size(0) == ef.num_gaussians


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


def test_spatial_block_engine_halo_sync(dev: torch.device) -> None:
    imgs, m_gt, q_gt, ls_gt, op_gt, sh_gt, poses, _ = _make_render_scene(dev, n_views=6)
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
        rep, ply_p = SpatialBlockEngine(cfg_b).consolidate_blocks(ef, imgs, cal, admitted_views=list(range(6)), out_dir=Path(td), stage2_reproj_px=0.35)
        assert ply_p.is_file() and rep.num_blocks_merged == 2 and rep.cameras_frozen
        assert (Path(td) / "stage3_blocks" / "block_000_halo.pt").is_file()
        assert (Path(td) / "stage3_blocks" / "block_001_halo.pt").is_file()
        loaded = load_standard_ply(ply_p)
        assert loaded["means"].size(0) == rep.final_gaussians and rep.final_gaussians >= 40


TESTS: list[tuple[str, object, bool]] = [
    ("train_renderer_autograd_chunk_parity", test_renderer_autograd_chunk_and_gsplat_parity, True),
    ("train_unified_growth_surfel_safe_adam", test_unified_growth_binomial_surfel_safe_and_adam, True),
    ("train_geometry_lock_track_anchor_resume", test_trainer_geometry_lock_track_anchor_and_resume, True),
    ("train_block_engine_halo_sync", test_spatial_block_engine_halo_sync, True),
]
