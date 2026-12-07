"""Core geometry, spatial hashing, KD-tree blocks, streaming data, and JSTP prior invariants."""
import math
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from ..config import get_preset_config
from ..core.data import StreamingImageStore, load_image_set
from ..core.geometry import (
    apply_radial_distortion,
    assign_neighbor_indices_hash,
    estimate_scales_spatial_hash,
    estimate_sim3_umeyama,
    optimize_sim3_pose_graph,
    partition_scene_blocks,
    quat_to_rotmat,
    rodrigues_to_mat,
    rotmat_to_quat,
    se3_exp,
    se3_from_rt,
    se3_log,
    undistort_norm_points,
)
from ..core.hardware import compute_auto_profile
from ..core.jstp_priors import (
    SceneScaleCalibration,
    classify_conflict_signals,
    measured_view_transition_weights,
    near_camera_floater_penalty,
    needle_aspect_penalty,
)


def test_se3_rodrigues_quats_and_distortion(dev: torch.device) -> None:
    torch.manual_seed(1)
    xis = torch.tensor(
        [
            [0.0, 0.0, 0.0, 0.2, -0.3, 1.5],
            [1e-6, -2e-6, 1e-6, -0.5, 0.4, 2.0],
            [0.35, -0.52, 0.28, 0.7, -0.1, 3.2],
            [3.13, 0.02, -0.01, -0.4, 0.9, 1.1],
        ],
        device=dev,
        dtype=torch.float32,
    )
    T = se3_exp(xis)
    err = float((T - se3_exp(se3_log(T))).abs().max().item())
    assert err < 1e-4, f"SE(3) roundtrip err={err}"

    # Regression guard for near-pi rotations (174..180 deg) around oblique 3D axes (reverse drone flight legs!)
    ax = F.normalize(torch.tensor([[0.3, -0.5, 0.8124], [-0.7, 0.4, -0.59], [0.1, 0.9, -0.42]], device=dev, dtype=torch.float64), dim=-1)
    for deg in (174.5, 175.0, 176.0, 177.5, 179.0, 179.9, 180.0):
        xi_np = torch.cat((ax * math.radians(deg), torch.tensor([[0.4, -1.2, 2.3], [-0.8, 0.5, 1.7], [1.1, 0.2, -0.9]], device=dev, dtype=torch.float64)), dim=-1)
        T_np = se3_exp(xi_np)
        err_np = float((T_np - se3_exp(se3_log(T_np))).abs().max().item())
        assert err_np < 1e-7, f"Near-pi SE(3) roundtrip err={err_np} at deg={deg}"

    rv = torch.tensor([0.25, -0.18, 0.32], device=dev, dtype=torch.float32, requires_grad=True)
    w_mat = torch.arange(9, device=dev, dtype=torch.float32).view(3, 3)
    (rodrigues_to_mat(rv) * w_mat).sum().backward()
    grad_ad = rv.grad.clone()
    for d in range(3):
        delta = torch.zeros(3, device=dev)
        delta[d] = 1e-4
        fd = float((((rodrigues_to_mat(rv.detach() + delta) - rodrigues_to_mat(rv.detach() - delta)) * w_mat).sum() / 2e-4).item())
        assert abs(fd - float(grad_ad[d].item())) < 2e-2

    q = F.normalize(torch.randn(32, 4, device=dev), dim=-1)
    R = quat_to_rotmat(q)
    assert float((R @ R.transpose(-1, -2) - torch.eye(3, device=dev)).abs().max().item()) < 1e-5
    assert float((R - quat_to_rotmat(rotmat_to_quat(R))).abs().max().item()) < 1e-5

    uv = (torch.rand(64, 2, device=dev) - 0.5) * 0.9
    uv_d = apply_radial_distortion(uv, -0.18, 0.05)
    uv_u = undistort_norm_points(uv_d, -0.18, 0.05)
    assert float((uv_u - uv).abs().max().item()) < 1e-4


def test_spatial_hash_sim3_and_pose_graph(dev: torch.device) -> None:
    torch.manual_seed(2)
    pts = torch.randn(1500, 3, device=dev) * 2.5
    ls = estimate_scales_spatial_hash(pts, extent=2.5)
    assert ls.shape == (1500, 3) and torch.isfinite(ls).all()
    # Regression guard: distant background outliers must NOT bloat foreground dense cluster scales
    dense = torch.randn(1400, 3, device=dev) * 0.25
    far = torch.randn(100, 3, device=dev) * 35.0
    ls_mix = estimate_scales_spatial_hash(torch.cat((dense, far), dim=0), extent=1.5)
    assert float(torch.exp(ls_mix[:1400, 0]).median().item()) < 0.08, "Distant outliers bloated dense scales!"

    ref = torch.randn(300, 3, device=dev)
    qry = ref[:50] + 1e-4 * torch.randn(50, 3, device=dev)
    nn_idx = assign_neighbor_indices_hash(qry, ref)
    assert (nn_idx == torch.arange(50, device=dev)).all()

    R_gt = rodrigues_to_mat(torch.tensor([0.3, -0.4, 0.2], device=dev))
    t_gt = torch.tensor([1.2, -0.5, 0.8], device=dev)
    s_gt = 1.75
    dst = s_gt * (pts[:100] @ R_gt.t()) + t_gt
    s_e, R_e, t_e = estimate_sim3_umeyama(pts[:100], dst)
    assert abs(s_e - s_gt) < 1e-3 and float((R_e - R_gt).abs().max().item()) < 1e-3 and float((t_e - t_gt).abs().max().item()) < 1e-3

    # 3-world closed Sim(3) loop graph with slight perturbation
    R01 = rodrigues_to_mat(torch.tensor([0.0, 0.25, 0.0], device=dev))
    R12 = rodrigues_to_mat(torch.tensor([0.0, 0.30, 0.0], device=dev))
    R02 = R01 @ R12
    t01 = torch.tensor([1.0, 0.0, 0.2], device=dev)
    t12 = torch.tensor([0.8, 0.1, -0.3], device=dev)
    t02 = 1.2 * (R01 @ t12) + t01
    edges = [(0, 1, 1.2, R01, t01, 50.0), (1, 2, 0.9, R12, t12, 50.0), (0, 2, 1.08, R02, t02, 50.0)]
    sol = optimize_sim3_pose_graph(3, edges, anchor_world=0, steps=80, lr=0.05)
    assert abs(sol[0][0] - 1.0) < 1e-5
    assert abs(sol[2][0] - 1.08) < 0.05


def test_kdtree_tilted_blocks_and_frustum_assign(dev: torch.device) -> None:
    torch.manual_seed(3)
    # Tilted elongated corridor rotated 45 deg
    base = torch.stack((torch.linspace(-6.0, 6.0, 800), torch.randn(800) * 0.4, torch.randn(800) * 0.4), dim=-1)
    R_tilt = rodrigues_to_mat(torch.tensor([0.2, 0.78, -0.35]))
    pts = base @ R_tilt.t()
    poses = {i: se3_from_rt(torch.eye(3), torch.tensor([-float(i - 4), 0.0, 4.0])) for i in range(9)}
    K = torch.tensor([[120.0, 0.0, 64.0], [0.0, 120.0, 48.0], [0.0, 0.0, 1.0]])
    blocks = partition_scene_blocks(pts, poses, num_blocks=4, halo_ratio=0.15, K=K, image_size=(128, 96))
    assert len(blocks) == 4
    counts = [int(((pts >= b.interior_min.view(1, 3)) & (pts < b.interior_max.view(1, 3))).all(dim=-1).sum().item()) for b in blocks]
    assert sum(counts) == 800, f"Blocks not disjoint partition: {counts}"
    assert min(counts) >= 120, f"Imbalanced KD-tree blocks: {counts}"
    assert all(len(b.view_ids) >= 1 for b in blocks)


def test_streaming_data_and_hardware_profile(dev: torch.device) -> None:
    with tempfile.TemporaryDirectory() as td:
        for i in range(4):
            arr = np.full((32, 48, 3), 40 * (i + 1), dtype=np.uint8)
            Image.fromarray(arr).save(Path(td) / f"img_{i:02d}.png")
        s_mem = load_image_set(td, width=48, height=32, device=dev, streaming=False)
        s_lru = load_image_set(td, width=48, height=32, device=dev, streaming=True, cache_ram_mb=32)
        assert isinstance(s_lru, StreamingImageStore)
        assert float((s_mem.get_rgb(2, "full", dev) - s_lru.get_rgb(2, "full", dev)).abs().max().item()) < 1e-6
        assert float((s_mem.sample_rgb_batch([0, 3], "half", dev) - s_lru.sample_rgb_batch([0, 3], "half", dev)).abs().max().item()) < 1e-6

    cfg = get_preset_config("ultra")
    prof_t4 = compute_auto_profile(
        torch.device("cpu"), cfg=cfg, num_views=185, width=1200, height=800, has_gsplat=True,
        _override_hw={"device_type": "cuda", "gpu_name": "Tesla T4", "vram_gb": 15.0, "sm_count": 40, "cc_major": 7, "cc_minor": 5, "cpu_count": 4},
    )
    assert prof_t4.consolidate_cam_batch >= 2 and prof_t4.use_amp and not prof_t4.use_tf32


def test_jstp_priors_surfel_needle_and_conflict(dev: torch.device) -> None:
    torch.manual_seed(4)
    # Surfel-safe needle suppression: thin 2D surface discs (16:16:1) incur ZERO penalty;
    # true 1D needles (200:2:1) incur strong penalty; extreme 100:100:1 billboards trigger mild safety guard!
    disks = torch.log(torch.tensor([[0.005, 0.08, 0.08], [0.08, 0.005, 0.08]], device=dev))
    assert float(needle_aspect_penalty(disks, max_aspect=6.0).item()) < 1e-6
    needles = torch.log(torch.tensor([[0.001, 0.002, 0.20]], device=dev))
    assert float(needle_aspect_penalty(needles, max_aspect=6.0).item()) > 1.0
    extreme_billboards = torch.log(torch.tensor([[0.001, 0.15, 0.15]], device=dev))
    assert float(needle_aspect_penalty(extreme_billboards, max_aspect=6.0).item()) > 0.1

    # Near-camera floater suppression
    d_cam = torch.tensor([0.05, 2.5, 3.0], device=dev)
    vis = torch.tensor([True, True, True], device=dev)
    op = torch.tensor([0.9, 0.9, 0.9], device=dev)
    fl_near = float(near_camera_floater_penalty(d_cam, vis, op, near_radius=0.20).item())
    fl_far = float(near_camera_floater_penalty(torch.tensor([1.5, 2.5, 3.0], device=dev), vis, op, near_radius=0.20).item())
    assert fl_near > 0.5 and fl_far < 1e-4

    # Multi-view gradient conflict attribution separates geometric blur from appearance-only conflict
    vis_c = torch.tensor([10.0, 10.0], device=dev)
    pos_vec = torch.tensor([[0.0001, 0.0], [0.0002, 0.0]], device=dev)
    pos_abs = torch.tensor([0.0005, 0.008], device=dev)   # 0: low pos grad, 1: high pos grad
    sh_vec = torch.tensor([[0.001, 0.0, 0.0], [0.001, 0.0, 0.0]], device=dev)
    sh_abs = torch.tensor([0.05, 0.002], device=dev)       # 0: high conflicting SH grad -> app_only
    sig = classify_conflict_signals(pos_vec, pos_abs, sh_vec, sh_abs, vis_c, pos_grad_thresh=0.0002)
    assert bool(sig["app_only_mask"][0].item()) and not bool(sig["app_only_mask"][1].item())
    assert bool(sig["geom_conflict_mask"][1].item())

    # View transition weights + scale calibration
    cal = SceneScaleCalibration().to(dev)
    c_c, base_u = cal.fit_from_seed(torch.tensor([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]], device=dev), torch.randn(32, 3, device=dev))
    assert cal.calibrated.item() and base_u > 0.0 and c_c.shape == (3,)
    poses = torch.stack([se3_exp(torch.tensor([0.0, 0.1 * i, 0.0, -0.2 * i, 0.0, 0.0], device=dev)) for i in range(6)])
    imgs = torch.rand(6, 16, 24, 3, device=dev)
    w = measured_view_transition_weights(poses, imgs, torch.ones(6, dtype=torch.bool, device=dev))
    assert w.shape == (6,) and float(w.min().item()) >= 1.0


TESTS: list[tuple[str, object, bool]] = [
    ("core_se3_quats_distortion", test_se3_rodrigues_quats_and_distortion, True),
    ("core_spatial_hash_sim3_graph", test_spatial_hash_sim3_and_pose_graph, True),
    ("core_kdtree_tilted_blocks", test_kdtree_tilted_blocks_and_frustum_assign, True),
    ("core_streaming_and_hw_profile", test_streaming_data_and_hardware_profile, True),
    ("core_jstp_priors_surfel_conflict", test_jstp_priors_surfel_needle_and_conflict, True),
]
