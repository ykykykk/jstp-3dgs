"""Zero-COLMAP SfM invariants: RootSIFT, BoW, LO-F-RANSAC, Kruppa focal, LM Schur+Distortion BA, TrackBank & WorldGraphAligner."""
import math
from pathlib import Path
import tempfile

import torch
from torch.nn import functional as F

from ..config import get_preset_config
from ..core.data import ImageItem, ImageSet
from ..core.geometry import apply_radial_distortion, rodrigues_to_mat, se3_exp, se3_from_rt
from ..sfm import (
    TrackBank,
    WorldGraphAligner,
    _PairEdge,
    _Track,
    build_scene_bow_tfidf_sim,
    estimate_focal_from_fundamental_edges,
    estimate_fundamental_ransac,
    estimate_pure_rotation_ransac,
    export_track_anchors,
    extract_rootsift_keypoints_batch,
    fuse_cross_world_edges,
    lm_bundle_adjustment,
    match_rootsift_pairs_gpu,
    merge_cross_world_tracks,
    partition_view_graph_into_worlds,
    retriangulate_tracks,
)
from ..sfm.world_graph import _load_world_track_bank
from ..train.renderer import render_gaussians


def _make_synth_orbit_scene(n_views: int, w: int, h: int, fx: float, dev: torch.device, *, add_junk: bool = False):
    gen = torch.Generator(device="cpu").manual_seed(101 + n_views)
    m = (torch.randn((48, 3), generator=gen) * 0.65).to(dev)
    m[:, 2] += 3.2
    q = torch.zeros((48, 4), device=dev)
    q[:, 0] = 1.0
    ls = torch.full((48, 3), -2.4, device=dev)
    op = torch.full((48, 1), 2.5, device=dev)
    sh = (torch.randn((48, 1, 3), generator=gen) * 0.9).to(dev)
    K = torch.tensor([[fx, 0.0, 0.5 * w], [0.0, fx, 0.5 * h], [0.0, 0.0, 1.0]], device=dev)

    items = []
    for i in range(n_views):
        ang = -0.35 + 0.70 * float(i) / float(max(1, n_views - 1))
        R = rodrigues_to_mat(torch.tensor([0.04 * math.sin(i), ang, 0.0], device=dev))
        c = torch.tensor([1.15 * math.sin(ang), 0.12 * math.cos(i), 3.2 - 3.2 * math.cos(ang)], device=dev)
        T = se3_from_rt(R, -(R @ c))
        rgb = render_gaussians(m, q, ls, op, sh, T, K, w, h, sh_degree=0, backend="torch_tile").rgb.detach()
        items.append(ImageItem(i, f"v{i:02d}.png", Path(f"v{i:02d}.png"), rgb, rgb[::2, ::2], rgb[::4, ::4], fx, fx, 0.5 * w, 0.5 * h, "exif"))
    if add_junk:
        # Smooth off-distribution color ramp (no shared 3D geometry with scene)
        ramp_y = torch.linspace(0.05, 0.95, h, device=dev).view(h, 1, 1)
        ramp_x = torch.linspace(0.95, 0.05, w, device=dev).view(1, w, 1)
        junk = torch.cat((ramp_y.expand(h, w, 1), ramp_x.expand(h, w, 1), torch.full((h, w, 1), 0.4, device=dev)), dim=-1)
        items.append(ImageItem(n_views, "junk.png", Path("junk.png"), junk, junk[::2, ::2], junk[::4, ::4], fx, fx, 0.5 * w, 0.5 * h, "exif"))
    return ImageSet(items, w, h, dev)


def test_rootsift_bow_fransac_and_kruppa(dev: torch.device) -> None:
    torch.manual_seed(10)
    # Non-periodic multi-scale textured synthetic pair so Lowe's ratio test has unique descriptors on CPU & CUDA fp16
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, 160, device=dev), torch.linspace(-1, 1, 160, device=dev), indexing="ij")
    raw_noise = torch.randn((1, 1, 40, 40), device=dev)
    smooth_n = torch.nn.functional.interpolate(raw_noise, size=(160, 160), mode="bilinear", align_corners=False)[0, 0]
    tex = 0.5 + 0.18 * torch.sin(14 * xx + 2.5 * xx * yy) * torch.cos(13 * yy) + 0.22 * smooth_n
    img0 = torch.stack((tex, tex.roll(7, dims=1) + 0.15 * xx, 1.0 - tex + 0.15 * yy), dim=-1).clamp(0, 1)
    img1 = img0.roll(6, dims=1).roll(3, dims=0)
    res = extract_rootsift_keypoints_batch(torch.stack((img0, img1), dim=0), max_keypoints=512, contrast_thresh=0.008, device=dev)
    assert res[0][0].size(0) >= 64 and res[0][1].size(1) == 128
    m = match_rootsift_pairs_gpu([r[0] for r in res], [r[1] for r in res], [r[2] for r in res], [(0, 1)], dev=dev)
    assert (0, 1) in m and m[(0, 1)][2].size(0) >= 24

    bow = build_scene_bow_tfidf_sim([r[1] for r in res], dev, num_words=32)
    assert bow is not None and bow.shape == (2, 2) and float(bow[0, 1].item()) > 0.3

    # Exact synthetic F-RANSAC + Kruppa focal self-calibration recovery
    w, h, fx_gt = 800, 600, 720.0
    K = torch.tensor([[fx_gt, 0.0, 400.0], [0.0, fx_gt, 300.0], [0.0, 0.0, 1.0]], device=dev)
    pts3d = torch.randn(120, 3, device=dev) * 0.9 + torch.tensor([0.0, 0.0, 4.0], device=dev)
    edges = {}
    for ei in range(8):
        R = rodrigues_to_mat(torch.tensor([0.12 * (ei - 3), 0.22 * (ei - 3), 0.08 * ei], device=dev))
        t = torch.tensor([0.5 * math.cos(ei), 0.3 * math.sin(ei), 0.2 * (ei % 3)], device=dev)
        p1 = pts3d[:, :2] / pts3d[:, 2:3]
        pc2 = pts3d @ R.t() + t
        p2 = pc2[:, :2] / pc2[:, 2:3]
        uv1 = p1 * fx_gt + torch.tensor([400.0, 300.0], device=dev)
        uv2 = p2 * fx_gt + torch.tensor([400.0, 300.0], device=dev)
        F_mat, inl, n_inl = estimate_fundamental_ransac(uv1, uv2, iters=128, thresh_px=2.0, min_inliers=20, seed=42 + ei)
        assert F_mat is not None and n_inl >= 80
        edges[(0, ei + 1)] = _PairEdge(0, ei + 1, uv1[inl], uv2[inl], p1[inl], p2[inl], torch.ones(n_inl, device=dev), [], F_mat=F_mat, num_inliers=n_inl, homography_ratio=0.3)
    f_est, _ = estimate_focal_from_fundamental_edges(edges, w, h, dev=dev)
    assert abs(f_est - fx_gt) / fx_gt < 0.08, f"Kruppa focal off: est={f_est} gt={fx_gt}"

    # Pure-rotation Kabsch RANSAC with 20% gross outliers (zero translation pan)
    R_pan = rodrigues_to_mat(torch.tensor([0.05, 0.42, -0.03], device=dev))
    pc_pan = pts3d @ R_pan.t()
    uv_pan1 = (pts3d[:, :2] / pts3d[:, 2:3]) * fx_gt + torch.tensor([400.0, 300.0], device=dev)
    uv_pan2 = (pc_pan[:, :2] / pc_pan[:, 2:3]) * fx_gt + torch.tensor([400.0, 300.0], device=dev)
    uv_pan2_noisy = uv_pan2.clone()
    uv_pan2_noisy[:24] += torch.tensor([180.0, -140.0], device=dev)  # 20% gross outliers
    R_rec, inl_r, n_inr, med_err_r = estimate_pure_rotation_ransac(
        uv_pan1, uv_pan2_noisy, K, K, iters=128, thresh_px=4.0, min_inliers=40, seed=77
    )
    assert R_rec is not None and n_inr >= 90 and med_err_r < 0.5
    rot_err_deg = math.degrees(math.acos(max(-1.0, min(1.0, (float(torch.trace(R_rec @ R_pan.t()).item()) - 1.0) * 0.5))))
    assert rot_err_deg < 0.1, f"Pure-rotation RANSAC angle error too high: {rot_err_deg}"


def test_lm_schur_ba_focal_and_distortion(dev: torch.device) -> None:
    torch.manual_seed(11)
    pts = torch.randn(80, 3, device=dev) * 0.7 + torch.tensor([0.0, 0.0, 3.2], device=dev)
    poses_gt = {i: se3_exp(torch.tensor([0.05 * i - 0.15, -0.09 * i + 0.22, 0.02 * i, -0.35 * i + 0.8, 0.12 * (i % 3 - 1), 0.08 * i], device=dev)) for i in range(6)}
    k1_gt, k2_gt, f_gt = -0.14, 0.04, 1.15
    ov, op, ouv = [], [], []
    for v, T in poses_gt.items():
        pc = pts @ T[:3, :3].t() + T[:3, 3]
        uv_d = f_gt * apply_radial_distortion(pc[:, :2] / pc[:, 2:3], k1_gt, k2_gt)
        for pi in range(pts.size(0)):
            ov.append(v)
            op.append(pi)
            ouv.append(uv_d[pi])
    poses_noisy = {v: (T if v == 0 else se3_exp(torch.randn(6, device=dev) * 0.015) @ T) for v, T in poses_gt.items()}
    f_out, d_out = [], []
    _, _, med = lm_bundle_adjustment(
        poses_noisy, pts + torch.randn_like(pts) * 0.015, ov, torch.tensor(op, device=dev), torch.stack(ouv),
        anchor_view=0, scale_ref_view=1, max_iters=25, optimize_focal=True, optimize_distortion=True, focal_scale_out=f_out, distortion_out=d_out,
    )
    assert abs(f_out[0] - f_gt) < 0.02 and abs(d_out[0] - k1_gt) < 0.01 and abs(d_out[1] - k2_gt) < 0.01 and med < 1e-4


def test_trackbank_ooc_merge_and_anchors(dev: torch.device) -> None:
    torch.manual_seed(12)
    K = torch.tensor([[100.0, 0.0, 50.0], [0.0, 100.0, 50.0], [0.0, 0.0, 1.0]], device=dev)
    poses = {i: se3_exp(torch.tensor([0.0, 0.1 * i, 0.0, -0.4 * i, 0.0, 0.0], device=dev)) for i in range(4)}
    pts = torch.randn(30, 3, device=dev) * 0.5 + torch.tensor([0.0, 0.0, 3.0], device=dev)
    tb0, tb1 = TrackBank(), TrackBank()
    for i in range(30):
        f_i = F.normalize(torch.randn(16, device=dev), dim=0)
        obs0, obs1 = {}, {}
        for v in (0, 1, 2):
            pc = poses[v][:3, :3] @ pts[i] + poses[v][:3, 3]
            obs0[v] = (K[:2, :2] @ (pc[:2] / pc[2])) + K[:2, 2]
        for v in (1, 2, 3):
            pc = poses[v][:3, :3] @ pts[i] + poses[v][:3, 3]
            obs1[v] = (K[:2, :2] @ (pc[:2] / pc[2])) + K[:2, 2]
        tb0.add_track(_Track(xyz=pts[i], feat=f_i, obs=obs0, obs_kp={v: i for v in obs0}))
        tb1.add_track(_Track(xyz=pts[i], feat=f_i, obs=obs1, obs_kp={v: i for v in obs1}))

    with tempfile.TemporaryDirectory() as td:
        p0, p1 = Path(td) / "w0.pt", Path(td) / "w1.pt"
        for p, tb in ((p0, tb0), (p1, tb1)):
            torch.save({"tracks": [(tr.xyz.cpu(), tr.feat.cpu(), {k: v.cpu() for k, v in tr.obs.items()}, dict(tr.obs_kp)) for tr in tb.tracks if tr is not None]}, p)
        eye3, z3 = torch.eye(3, device=dev), torch.zeros(3, device=dev)
        merged = merge_cross_world_tracks(
            None, [(1.0, eye3, z3), (1.0, eye3, z3)], [0, 1], poses, lambda _: K, device=dev,
            world_track_loader=lambda wi: _load_world_track_bank([p0, p1][wi], torch.device("cpu"), feat_dtype=torch.float16),
            consume_inputs=True, track_storage_device=torch.device("cpu"), feat_dtype=torch.float16,
        )
        assert len(merged) == 30
        anchors = export_track_anchors(merged, [0, 1, 2, 3], max_per_view=16)
        assert len(anchors) == 4 and anchors[0][0].shape == (16, 3)
        retriangulate_tracks(merged, poses, lambda _: K, device=dev)
        assert len(merged) >= 24

    # Graph partition check
    dummy_edges = {(i, i + 1): _PairEdge(i, i + 1, torch.zeros(1, 2), torch.zeros(1, 2), torch.zeros(1, 2), torch.zeros(1, 2), torch.ones(1), [], num_inliers=50) for i in range(19)}
    ws = partition_view_graph_into_worlds(20, dummy_edges, world_size=8, overlap=2)
    assert len(ws) >= 3 and set().union(*ws) == set(range(20))


def test_world_graph_aligner_single_multi_and_resume(dev: torch.device) -> None:
    imgs = _make_synth_orbit_scene(5, 64, 48, 70.0, dev, add_junk=True)
    cfg = get_preset_config("smoke").with_overrides(
        local_world_size=16, max_gaussians=300, min_inliers=8, ransac_iters=128, pnp_iters=128, optimize_distortion=True
    )
    field, cal, rep = WorldGraphAligner(cfg).align_and_initialize(imgs)
    assert 5 in rep.rejected_views and len(rep.admitted_views) >= 4 and rep.num_local_worlds == 1
    assert torch.isfinite(field.distortion).all() and abs(rep.calibrated_k1) < 1.0 and abs(rep.calibrated_k2) < 1.0

    # Multi-world + disk resume (explicitly exercises incremental WorldGraph Sim(3) stitching)
    imgs8 = _make_synth_orbit_scene(8, 64, 48, 70.0, dev)
    cfg_m = cfg.with_overrides(sfm_mode="incremental", local_world_size=4, local_world_overlap=2, resume=True)
    with tempfile.TemporaryDirectory() as td:
        _, _, r1 = WorldGraphAligner(cfg_m).align_and_initialize(imgs8, checkpoint_dir=td)
        assert r1.num_local_worlds >= 2 and len(r1.admitted_views) >= 5
        assert (Path(td) / "stage1_sensory" / "state.pt").is_file()
        _, _, r2 = WorldGraphAligner(cfg_m).align_and_initialize(imgs8, checkpoint_dir=td)
        assert r2.admitted_views == r1.admitted_views


def test_ccr_global_rotation_and_ray_consensus(dev: torch.device) -> None:
    from ..core.geometry import rodrigues_to_mat
    from ..sfm.ccr_global import global_rotation_averaging, solve_ccr_positions

    torch.manual_seed(77)
    # 7 cameras: 6 on an orbit ring + 1 pure-rotation view sharing exact center with view 0!
    V = 7
    R_gt_list, c_gt_list = [], []
    for i in range(6):
        ang = 2.0 * math.pi * float(i) / 6.0
        c = torch.tensor([2.5 * math.cos(ang), 0.25 * math.sin(2.0 * ang), 2.5 * math.sin(ang)], device=dev, dtype=torch.float32)
        fwd = F.normalize(-c, dim=0)
        up = torch.tensor([0.0, -1.0, 0.0], device=dev, dtype=torch.float32)
        right = F.normalize(torch.linalg.cross(up, fwd, dim=0), dim=0)
        up2 = torch.linalg.cross(fwd, right, dim=0)
        R_gt_list.append(torch.stack((right, up2, fwd), dim=0))
        c_gt_list.append(c)
    # View 6: exact zero-translation pure-rotation (15 deg yaw from view 0)
    R_pure = rodrigues_to_mat(torch.tensor([0.0, 0.26, 0.05], device=dev)) @ R_gt_list[0]
    R_gt_list.append(R_pure)
    c_gt_list.append(c_gt_list[0].clone())
    R_gt = torch.stack(R_gt_list, dim=0)
    c_gt = torch.stack(c_gt_list, dim=0)

    # 1. Global SO(3) rotation averaging with small noise + 1 grossly corrupted outlier edge
    ei_l, ej_l, Rji_l, w_l = [], [], [], []
    for i in range(V):
        for j in range(i + 1, V):
            R_ji = R_gt[j] @ R_gt[i].t()
            if (i, j) == (1, 4):
                R_ji = rodrigues_to_mat(torch.tensor([1.2, -0.9, 0.7], device=dev)) @ R_ji  # corrupted outlier!
            else:
                R_ji = rodrigues_to_mat(torch.randn(3, device=dev) * 0.004) @ R_ji
            ei_l.append(i)
            ej_l.append(j)
            Rji_l.append(R_ji)
            w_l.append(1.0)
    R_est, _ = global_rotation_averaging(
        V,
        torch.tensor(ei_l, device=dev, dtype=torch.long),
        torch.tensor(ej_l, device=dev, dtype=torch.long),
        torch.stack(Rji_l, dim=0),
        torch.tensor(w_l, device=dev, dtype=torch.float32),
        dev,
    )
    # Align global gauge at view 0 and check all 7 cameras (including pure-rotation view 6!)
    R_align = R_gt[0].t() @ R_est[0]
    R_aligned = R_est @ R_align.t()
    dR = torch.bmm(R_aligned, R_gt.transpose(-1, -2))
    cos_err = ((dR[:, 0, 0] + dR[:, 1, 1] + dR[:, 2, 2] - 1.0) * 0.5).clamp(-1.0, 1.0)
    err_deg = torch.acos(cos_err) * (180.0 / math.pi)
    assert float(err_deg.max().item()) < 0.8, f"CCR SO(3) averaging error too large: {err_deg.tolist()}"

    # 2. Cheirality-Convex Joint Ray-Consensus (CCR) with 5% corrupted ray outliers
    M = 48
    X_gt = torch.randn(M, 3, device=dev) * 0.65
    ov_l, ok_l, od_l = [], [], []
    for k in range(M):
        for v in range(V):
            vec = X_gt[k] - c_gt[v]
            if float((R_gt[v, 2] @ vec).item()) > 0.3:
                d_w = F.normalize(vec, dim=0)
                if (k * V + v) % 23 == 0:
                    d_w = F.normalize(d_w + torch.tensor([0.35, -0.25, 0.15], device=dev), dim=0)  # 4% outlier rays
                ov_l.append(v)
                ok_l.append(k)
                od_l.append(d_w)
    obs_v = torch.tensor(ov_l, dtype=torch.long)
    obs_k = torch.tensor(ok_l, dtype=torch.long)
    obs_d = torch.stack(od_l, dim=0).cpu()
    c_est, X_est = solve_ccr_positions(V, M, obs_v, obs_k, obs_d, dev, num_iters=14)
    # Verify cheirality + reprojection ray angle accuracy (scale-invariant!)
    vec_est = X_est[obs_k.to(dev)] - c_est[obs_v.to(dev)]
    z_est = (R_gt[obs_v.to(dev), 2] * vec_est).sum(dim=-1)
    assert float((z_est > 0.05).float().mean().item()) > 0.96, "CCR failed cheirality!"
    ang_err = torch.acos((F.normalize(vec_est, dim=-1) * obs_d.to(dev)).sum(dim=-1).clamp(-1.0, 1.0)) * (180.0 / math.pi)
    assert float(ang_err.median().item()) < 0.25, f"CCR median ray error too large: {float(ang_err.median().item()):.3f} deg"
    # Pure-rotation camera 6 must sit at exact same position as camera 0 (zero parallax collapse!)
    c_scale = float((c_est - c_est.mean(dim=0, keepdim=True)).norm(dim=-1).median().item())
    pure_gap = float((c_est[6] - c_est[0]).norm().item()) / max(1e-6, c_scale)
    assert pure_gap < 0.02, f"Pure-rotation camera drifted from view 0: rel_gap={pure_gap:.4f}"


TESTS: list[tuple[str, object, bool]] = [
    ("sfm_rootsift_bow_fransac_kruppa", test_rootsift_bow_fransac_and_kruppa, True),
    ("sfm_lm_schur_ba_focal_distortion", test_lm_schur_ba_focal_and_distortion, True),
    ("sfm_trackbank_ooc_merge_anchors", test_trackbank_ooc_merge_and_anchors, True),
    ("sfm_ccr_global_rotation_and_ray_consensus", test_ccr_global_rotation_and_ray_consensus, True),
    ("sfm_world_graph_single_multi_resume", test_world_graph_aligner_single_multi_and_resume, False),
]
