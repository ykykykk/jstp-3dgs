"""Mathematical, JSTP/V9 & A100-CUDA verification suite for all 40 invariants."""
import math
from pathlib import Path
import tempfile

import torch
from torch import Tensor
from torch.nn import functional as F

_VERIFY_DEVICE: torch.device = torch.device("cpu")


def _verify_device() -> torch.device:
    return _VERIFY_DEVICE


def _to_device_image_set(items: list["ImageItem"], width: int, height: int, dev: torch.device) -> "ImageSet":
    if dev.type == "cpu":
        return ImageSet(items=items, width=width, height=height, device=dev)
    moved = [
        ImageItem(
            index=it.index,
            name=it.name,
            path=it.path,
            rgb=it.rgb.to(dev),
            rgb_half=it.rgb_half.to(dev),
            rgb_quarter=it.rgb_quarter.to(dev),
            fx_init=it.fx_init,
            fy_init=it.fy_init,
            cx=it.cx,
            cy=it.cy,
            focal_source=it.focal_source,
            exif_timestamp=it.exif_timestamp,
        )
        for it in items
    ]
    return ImageSet(items=moved, width=width, height=height, device=dev)

from ..aligner import LocalWorldAligner, _PairEdge, estimate_focal_from_fundamental_edges
from ..config import get_preset_config
from ..consolidator import JointConsolidator, preserve_adam_after_adc
from ..data import ImageItem, ImageSet
from ..geometry import (
    quat_to_rotmat,
    rodrigues_to_mat,
    rotmat_to_quat,
    se3_exp,
    se3_from_rt,
    se3_log,
    sparse_bundle_adjustment,
)
from ..latent_field import JSTPLatentGaussianField
from ..ply_io import load_standard_ply, save_standard_ply
from ..renderer import C0, render_gaussians
from ..sensory import JSTPSensoryEncoder, match_pair_reciprocal
from ..v9_primitives import (
    BeatTape,
    JSTPPoseFieldV9,
    ModalityAgnosticMoE,
    SceneScaleCalibration,
    ScopeHead,
    gaussian_mixture_crps,
    gmm_confidence,
    measured_view_transition_weights,
    project_non_interfering,
)


def _check_se3_and_rodrigues() -> None:
    torch.manual_seed(1)
    # Test small, medium, and near-pi rotations
    xis = torch.tensor(
        [
            [0.0, 0.0, 0.0, 0.2, -0.3, 1.5],
            [1e-6, -2e-6, 1e-6, -0.5, 0.4, 2.0],
            [0.35, -0.52, 0.28, 0.7, -0.1, 3.2],
            [3.13, 0.02, -0.01, -0.4, 0.9, 1.1],
        ],
        dtype=torch.float32,
    )
    T = se3_exp(xis)
    xi_rec = se3_log(T)
    T_rec = se3_exp(xi_rec)
    err = float((T - T_rec).abs().max().item())
    assert err < 1e-4, f"SE(3) exp/log roundtrip error too high: {err}"

    # Finite-difference gradient check near 0 and moderate angle
    xi_p = torch.tensor([0.02, -0.01, 0.03, 0.1, -0.2, 0.5], dtype=torch.float64, requires_grad=True)
    # Use float32 finite-diff on rodrigues_to_mat
    rv = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32, requires_grad=True)
    R0 = rodrigues_to_mat(rv)
    (R0.sum()).backward()
    assert torch.isfinite(rv.grad).all(), "Non-finite gradient at zero rotvec"

    rv2 = torch.tensor([0.25, -0.18, 0.32], dtype=torch.float32, requires_grad=True)
    loss_val = (rodrigues_to_mat(rv2) * torch.arange(9, dtype=torch.float32).view(3, 3)).sum()
    loss_val.backward()
    grad_ad = rv2.grad.clone()
    eps = 1e-4
    for d in range(3):
        delta = torch.zeros(3)
        delta[d] = eps
        fp = (rodrigues_to_mat(rv2.detach() + delta) * torch.arange(9, dtype=torch.float32).view(3, 3)).sum()
        fm = (rodrigues_to_mat(rv2.detach() - delta) * torch.arange(9, dtype=torch.float32).view(3, 3)).sum()
        fd = float(((fp - fm) / (2 * eps)).item())
        assert abs(fd - float(grad_ad[d].item())) < 2e-2, f"Rodrigues FD mismatch dim {d}: {fd} vs {grad_ad[d]}"


def _check_quats() -> None:
    torch.manual_seed(2)
    q = F.normalize(torch.randn(32, 4), dim=-1)
    R = quat_to_rotmat(q)
    ortho = (R @ R.transpose(-1, -2) - torch.eye(3)).abs().max().item()
    assert ortho < 1e-5, f"Quaternion rotation not orthogonal: {ortho}"
    q_rec = rotmat_to_quat(R)
    R_rec = quat_to_rotmat(q_rec)
    r_err = float((R - R_rec).abs().max().item())
    assert r_err < 1e-5, f"Quat<->Mat roundtrip failed: {r_err}"


def _check_renderer_autograd() -> None:
    torch.manual_seed(3)
    w, h = 48, 36
    means = torch.tensor([[0.05, -0.02, 2.4], [-0.12, 0.08, 2.7], [0.15, 0.1, 3.0]], requires_grad=True)
    quats = torch.tensor([[1.0, 0.1, 0.0, 0.0], [1.0, 0.0, 0.1, 0.0], [1.0, 0.0, 0.0, 0.1]], requires_grad=True)
    log_scales = torch.tensor([[-2.1, -2.0, -2.2], [-1.9, -2.1, -2.0], [-2.0, -1.8, -2.1]], requires_grad=True)
    op_logits = torch.tensor([[0.7], [0.5], [0.4]], requires_grad=True)
    sh = torch.zeros((3, 9, 3), requires_grad=True)
    with torch.no_grad():
        sh[:, 0, :] = torch.tensor([[0.6, -0.4, 0.2], [-0.3, 0.7, -0.2], [0.2, 0.3, 0.8]])

    xi = torch.tensor([0.05, -0.04, 0.02, 0.02, 0.01, 0.05], requires_grad=True)
    log_f = torch.tensor([torch.log(torch.tensor(60.0)).item()], requires_grad=True)

    def _loss_fn(m, q, ls, op, shc, x_i, lf):
        T = se3_exp(x_i)
        f = torch.exp(lf[0])
        z = f.new_zeros(())
        o = f.new_ones(())
        K = torch.stack(
            (
                torch.stack((f, z, torch.full_like(f, 0.5 * w))),
                torch.stack((z, f, torch.full_like(f, 0.5 * h))),
                torch.stack((z, z, o)),
            )
        )
        out = render_gaussians(m, q, ls, op, shc, T, K, w, h, sh_degree=2, depth_chunk=2, track_2d_grad=True)
        target = torch.full((h, w, 3), 0.35)
        return (out.rgb - target).square().mean(), out

    loss, out = _loss_fn(means, quats, log_scales, op_logits, sh, xi, log_f)
    loss.backward()
    for name, param in [("means", means), ("quats", quats), ("log_scales", log_scales), ("op", op_logits), ("sh", sh), ("xi", xi), ("log_f", log_f), ("means2d", out.means2d)]:
        assert param.grad is not None and torch.isfinite(param.grad).all() and param.grad.abs().sum() > 0, (
            f"Missing/zero/nonfinite gradient for {name}: {param.grad}"
        )

    # Finite-difference spot check on means[0,0], xi[0], and log_f[0]
    eps = 1e-3
    with torch.no_grad():
        dm = torch.zeros_like(means)
        dm[0, 0] = eps
        lp, _ = _loss_fn(means + dm, quats, log_scales, op_logits, sh, xi, log_f)
        lm, _ = _loss_fn(means - dm, quats, log_scales, op_logits, sh, xi, log_f)
        fd_m = float(((lp - lm) / (2 * eps)).item())
        assert abs(fd_m - float(means.grad[0, 0].item())) < 1e-3, f"means FD mismatch: {fd_m} vs {means.grad[0,0]}"

        dx = torch.zeros_like(xi)
        dx[0] = eps
        lxp, _ = _loss_fn(means, quats, log_scales, op_logits, sh, xi + dx, log_f)
        lxm, _ = _loss_fn(means, quats, log_scales, op_logits, sh, xi - dx, log_f)
        fd_x = float(((lxp - lxm) / (2 * eps)).item())
        assert abs(fd_x - float(xi.grad[0].item())) < 1e-3, f"xi FD mismatch: {fd_x} vs {xi.grad[0]}"

        df = torch.tensor([eps])
        lfp, _ = _loss_fn(means, quats, log_scales, op_logits, sh, xi, log_f + df)
        lfm, _ = _loss_fn(means, quats, log_scales, op_logits, sh, xi, log_f - df)
        fd_f = float(((lfp - lfm) / (2 * eps)).item())
        assert abs(fd_f - float(log_f.grad[0].item())) < 1e-3, f"log_f FD mismatch: {fd_f} vs {log_f.grad[0]}"


def _check_chunk_invariance() -> None:
    torch.manual_seed(4)
    n = 60
    means = torch.randn(n, 3) * 0.4 + torch.tensor([0.0, 0.0, 2.5])
    quats = F.normalize(torch.randn(n, 4), dim=-1)
    ls = torch.full((n, 3), -2.2)
    op = torch.randn(n, 1)
    sh = torch.randn(n, 9, 3) * 0.4
    T = torch.eye(4)
    K = torch.tensor([[64.0, 0.0, 32.0], [0.0, 64.0, 24.0], [0.0, 0.0, 1.0]])
    o1 = render_gaussians(means, quats, ls, op, sh, T, K, 64, 48, depth_chunk=4)
    o2 = render_gaussians(means, quats, ls, op, sh, T, K, 64, 48, depth_chunk=32)
    diff_rgb = float((o1.rgb - o2.rgb).abs().max().item())
    diff_d = float((o1.depth - o2.depth).abs().max().item())
    assert diff_rgb < 1e-5 and diff_d < 1e-5, f"Chunk invariance broken: rgb={diff_rgb}, depth={diff_d}"


def _check_latent_field_and_bake() -> None:
    torch.manual_seed(5)
    n = 32
    field = JSTPLatentGaussianField(
        means=torch.randn(n, 3),
        quats=F.normalize(torch.randn(n, 4), dim=-1),
        log_scales=torch.full((n, 3), -2.0),
        opacity_logits=torch.zeros(n, 1),
        sh_dc=torch.randn(n, 1, 3) * 0.3,
        num_views=4,
        init_focal=120.0,
        sh_degree=2,
        addr_dim=16,
        spec_dim=32,
        omega_rank=4,
        num_experts=4,
        top_k_experts=2,
    )
    # At init, omega_P == 0 and write_V == 0 -> shared delta == 0
    shd0, _, _ = field.shared_delta()
    assert float(shd0.abs().max().item()) < 1e-7, "Initial shared delta must be zero"

    # Simulate learned updates across P, Q, write_U, write_V, MoE
    with torch.no_grad():
        field.omega_P.normal_(0.0, 0.2)
        field.write_V.normal_(0.0, 0.2)
    m, q, ls, op, sh, aux, gated = field.effective_attributes()
    loss = (ls.square().mean() + op.square().mean() + sh.square().mean() + aux)
    loss.backward()
    for p_name, p in [("omega_P", field.omega_P), ("omega_Q", field.omega_Q), ("z_raw", field.z_raw), ("write_V", field.write_V), ("bundle_tau", field.bundle_tau)]:
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0, f"No grad on {p_name}"

    baked = field.bake_to_standard_gaussians()
    sh_baked = torch.cat((baked["sh_dc"], baked["sh_rest"]), dim=1)
    assert float((ls - baked["log_scales"]).abs().max().item()) < 1e-5
    assert float((op - baked["opacity_logits"]).abs().max().item()) < 1e-5
    assert float((sh - sh_baked).abs().max().item()) < 1e-5


def _check_moe() -> None:
    torch.manual_seed(6)
    moe = ModalityAgnosticMoE(32, 64, num_experts=4, top_k=2)
    x = torch.randn(2, 16, 32, requires_grad=True)
    valid = torch.ones(2, 16, dtype=torch.bool)
    valid[1, 10:] = False
    out, aux = moe(x, valid)
    assert torch.isfinite(aux) and float(aux.item()) > 0
    assert float(out[1, 10:].abs().max().item()) == 0.0
    (out.square().mean() + aux).backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def _check_agem_projection() -> None:
    g_new = [torch.tensor([1.0, -2.0]), torch.tensor([0.5, 0.5])]
    g_anc = [torch.tensor([0.0, 2.0]), torch.tensor([0.5, 0.5])]
    # dot = -4 + 0.5 = -3.5 < 0
    proj = project_non_interfering(g_new, g_anc)
    dot_after = sum(float((p * a).sum().item()) for p, a in zip(proj, g_anc))
    assert dot_after >= -1e-5, f"A-GEM failed to remove negative dot product: {dot_after}"

    g_pos = [torch.tensor([1.0, 2.0]), torch.tensor([0.5, 0.5])]
    proj_pos = project_non_interfering(g_pos, g_anc)
    diff = sum(float((p - o).abs().max().item()) for p, o in zip(proj_pos, g_pos))
    assert diff < 1e-7, "A-GEM should leave non-conflicting gradient untouched"


def _check_transition_weights_scale_equivariance() -> None:
    torch.manual_seed(7)
    poses = torch.eye(4).unsqueeze(0).repeat(4, 1, 1)
    poses[1, :3, 3] = torch.tensor([1.0, 0.0, 0.0])
    poses[2, :3, 3] = torch.tensor([1.05, 0.0, 0.0])  # very close to view 1
    poses[3, :3, 3] = torch.tensor([4.0, 1.0, 0.0])   # far jump
    imgs = torch.rand(4, 16, 20, 3)
    imgs[2] = imgs[1] + 0.01 * torch.randn_like(imgs[1])
    valid = torch.ones(4, dtype=torch.bool)

    w1 = measured_view_transition_weights(poses, imgs, valid, max_weight=4.0)
    poses_scaled = poses.clone()
    poses_scaled[:, :3, 3] *= 100.0
    w100 = measured_view_transition_weights(poses_scaled, imgs, valid, max_weight=4.0)
    assert float((w1 - w100).abs().max().item()) < 1e-5, "Transition weights not scale equivariant"
    assert float(w1[3].item()) > float(w1[2].item()) + 0.3, f"Expected higher weight on diverse view: {w1}"

    # Identical poses & images -> floor weight 1.0
    poses_same = torch.eye(4).unsqueeze(0).repeat(3, 1, 1)
    imgs_same = imgs[0:1].repeat(3, 1, 1, 1)
    w_same = measured_view_transition_weights(poses_same, imgs_same, torch.ones(3, dtype=torch.bool), max_weight=4.0)
    assert float((w_same - 1.0).abs().max().item()) < 1e-5, f"Identical views should get weight 1.0, got {w_same}"


def _check_gmm_crps_and_confidence() -> None:
    torch.manual_seed(8)
    mix_logits = torch.tensor([[[2.0, -3.0, -3.0]], [[0.0, 0.0, 0.0]]], dtype=torch.float32)
    mu_norm = torch.tensor([[[[0.1, -0.1], [1.0, 1.0], [-1.0, -1.0]]], [[[-1.5, 0.0], [0.0, 1.5], [1.5, 0.0]]]])
    sig_sharp = torch.full((2, 1, 3, 2), 0.1)
    sig_wide = torch.full((2, 1, 3, 2), 1.5)
    c_sharp = gmm_confidence(mix_logits[0:1], mu_norm[0:1], sig_sharp[0:1])
    c_multi = gmm_confidence(mix_logits[1:2], mu_norm[1:2], sig_wide[1:2])
    assert float(c_sharp.item()) > float(c_multi.item()) + 0.4, f"Confidence should separate unimodal sharp vs multimodal wide: {c_sharp} vs {c_multi}"

    y_good = mu_norm[0:1, :, 0, :]
    y_bad = y_good + 3.0
    w = F.softmax(mix_logits[0:1], dim=-1)
    crps_good = gaussian_mixture_crps(y_good, w, mu_norm[0:1], sig_sharp[0:1])
    crps_bad = gaussian_mixture_crps(y_bad, w, mu_norm[0:1], sig_sharp[0:1])
    assert float(crps_bad.mean().item()) > float(crps_good.mean().item()) + 1.5


def _check_scope_detach() -> None:
    head = ScopeHead(32)
    h = torch.randn(4, 32, requires_grad=True)
    logits = head(h)
    loss = F.binary_cross_entropy_with_logits(logits, torch.tensor([1.0, 0.0, 1.0, 0.0]))
    loss.backward()
    assert h.grad is None, "ScopeHead MUST detach backbone hidden tensor"
    assert head.proj.weight.grad is not None and head.proj.weight.grad.abs().sum() > 0


def _check_beattape() -> None:
    tape = BeatTape()
    for i in range(6):
        desc = torch.zeros(16)
        desc[i % 3] = 1.0
        tape.append(i, f"img_{i}.jpg", torch.zeros(8, 8, 3), torch.eye(4), desc)
    assert len(tape) == 6
    lag2 = tape.read_lag(2)
    assert lag2 is not None and lag2["view_idx"] == 4
    tape.edit(1, pose_w2c=torch.eye(4) * 2.0)
    assert float(tape.read_index(1)["pose_w2c"][0, 0].item()) == 2.0
    q_desc = torch.zeros(16)
    q_desc[1] = 1.0
    cands = tape.query_loop_candidates(q_desc, torch.eye(4), min_lag=3, top_k=2)
    assert 1 in cands, f"BeatTape failed to recall matching loop view 1: {cands}"


def _check_pose_field_v9() -> None:
    torch.manual_seed(9)
    net = JSTPPoseFieldV9(feat_dim=32, d_model=64, num_experts=4, components=4)
    d_ref = F.normalize(torch.randn(4, 32), dim=-1)
    d_qry = F.normalize(torch.randn(4, 32), dim=-1)
    pred = net(d_ref, d_qry)
    tgt = torch.randn(4, 6) * 0.3
    sc = torch.tensor([1.0, 1.0, 0.0, 1.0])
    loss = net.training_loss(pred, tgt, sc)
    loss.backward()
    assert torch.isfinite(loss)
    sampled = net.flow_pose.sample(pred["hidden"].detach(), pred["base"], pred["unit"], steps=3)
    assert sampled.shape == (4, 6) and torch.isfinite(sampled).all()


def _check_sensory_encoder() -> None:
    torch.manual_seed(10)
    # Synthetic textured 96x72 images (checker + colored blobs)
    h, w = 72, 96
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, h), torch.linspace(-1, 1, w), indexing="ij")
    img0 = torch.stack(
        (
            0.5 + 0.4 * torch.sin(10 * xx) * torch.cos(8 * yy),
            0.5 + 0.4 * torch.cos(7 * xx + 5 * yy),
            0.5 + 0.4 * torch.sin(12 * yy - 4 * xx),
        ),
        dim=-1,
    ).clamp(0, 1)
    # Second view shifted slightly
    img1 = torch.roll(img0, shifts=(4, -6), dims=(0, 1))
    imgs = torch.stack((img0, img1), dim=0)

    enc = JSTPSensoryEncoder(feat_dim=32, ema_decay=0.98)
    stats = enc.fit_self_supervised(imgs, steps=24, batch_size=2, lr=2e-3, warp_max_deg=20.0, seed=10)
    assert stats["final_loss"] < stats["first_loss"], f"Sensory training did not reduce loss: {stats}"

    views = enc.encode_images(imgs, max_keypoints=256)
    pa, pb, w_m = match_pair_reciprocal(views[0], views[1], w, h, max_matches=160)
    assert len(pa) >= 20, f"Too few reciprocal matches on synthetic scene: {len(pa)}"
    # Check median shift matches (-6, +4) reasonably closely
    shift = (pb - pa).median(dim=0).values
    err_shift = float((shift - torch.tensor([-6.0, 4.0])).norm().item())
    assert err_shift < 4.5, f"Reciprocal matches median shift inaccurate: {shift.tolist()}"


def _make_synthetic_scene_images() -> ImageSet:
    """Render 5 cameras around 2 colorful symmetric objects + 1 pure-noise junk image (no COLMAP!)."""
    torch.manual_seed(11)
    w, h = 112, 84
    fx = 120.0
    K = torch.tensor([[fx, 0.0, 0.5 * w], [0.0, fx, 0.5 * h], [0.0, 0.0, 1.0]])

    # Build 2 distinct colorful textured blobs at [-0.6, 0, 0] and [+0.6, 0, 0] + ground pattern
    pts_list = []
    cols_list = []
    rng = torch.Generator().manual_seed(11)
    for cx, base_col in [(-0.55, torch.tensor([0.85, 0.25, 0.20])), (0.55, torch.tensor([0.20, 0.55, 0.90]))]:
        p = torch.randn((45, 3), generator=rng) * 0.22 + torch.tensor([cx, 0.0, 0.0])
        c = (base_col.unsqueeze(0) + torch.randn((45, 3), generator=rng) * 0.18).clamp(0.05, 0.98)
        pts_list.append(p)
        cols_list.append(c)
    # Background textured board behind objects so plenty of correspondences exist across views
    gy, gx = torch.meshgrid(torch.linspace(-1.4, 1.4, 8), torch.linspace(-1.8, 1.8, 10), indexing="ij")
    board_p = torch.stack((gx.reshape(-1), gy.reshape(-1), torch.full((80,), -0.6)), dim=-1)
    board_c = torch.stack(
        (
            0.5 + 0.4 * torch.sin(4.0 * board_p[:, 0]),
            0.5 + 0.4 * torch.cos(4.0 * board_p[:, 1]),
            0.4 + 0.3 * torch.sin(3.0 * (board_p[:, 0] + board_p[:, 1])),
        ),
        dim=-1,
    ).clamp(0.05, 0.95)
    pts_list.append(board_p)
    cols_list.append(board_c)

    means = torch.cat(pts_list, dim=0)
    cols = torch.cat(cols_list, dim=0)
    n = means.size(0)
    quats = torch.zeros((n, 4))
    quats[:, 0] = 1.0
    ls = torch.full((n, 3), -1.8)
    op = torch.full((n, 1), 2.5)
    sh = torch.zeros((n, 9, 3))
    sh[:, 0, :] = (cols - 0.5) / C0

    # 5 camera viewpoints looking at origin from radius ~3.2
    angles_deg = [-22.0, -10.0, 0.0, 12.0, 24.0]
    items: list[ImageItem] = []
    bg = torch.tensor([0.15, 0.15, 0.18])
    for idx, ad in enumerate(angles_deg):
        th = ad * 3.14159265 / 180.0
        cam_pos = torch.tensor([3.2 * torch.sin(torch.tensor(th)).item(), 0.25 * (idx - 2) * 0.3, -3.2 * torch.cos(torch.tensor(th)).item()])
        fwd = F.normalize(-cam_pos, dim=0)
        up = torch.tensor([0.0, 1.0, 0.0])
        right = F.normalize(torch.linalg.cross(up, fwd), dim=0)
        true_up = torch.linalg.cross(fwd, right)
        R_w2c = torch.stack((right, true_up, fwd), dim=0)
        t_w2c = -(R_w2c @ cam_pos)
        T = se3_from_rt(R_w2c, t_w2c)
        with torch.no_grad():
            out = render_gaussians(means, quats, ls, op, sh, T, K, w, h, sh_degree=0, bg_color=bg, depth_chunk=32)
            rgb = out.rgb.clamp(0, 1)
        items.append(
            ImageItem(
                index=idx,
                name=f"syn_{idx}.png",
                path=f"syn_{idx}.png",
                rgb=rgb,
                rgb_half=F.interpolate(rgb.permute(2, 0, 1).unsqueeze(0), size=(h // 2, w // 2), mode="area").squeeze(0).permute(1, 2, 0),
                rgb_quarter=F.interpolate(rgb.permute(2, 0, 1).unsqueeze(0), size=(h // 4, w // 4), mode="area").squeeze(0).permute(1, 2, 0),
                fx_init=fx,
                fy_init=fx,
                cx=0.5 * w,
                cy=0.5 * h,
                focal_source="synthetic",
            )
        )

    # 6th image: pure uncorrelated noise junk image -> MUST be rejected (valid=False)
    junk_rgb = torch.rand((h, w, 3), generator=rng)
    items.append(
        ImageItem(
            index=5,
            name="junk_noise.png",
            path="junk_noise.png",
            rgb=junk_rgb,
            rgb_half=F.interpolate(junk_rgb.permute(2, 0, 1).unsqueeze(0), size=(h // 2, w // 2), mode="area").squeeze(0).permute(1, 2, 0),
            rgb_quarter=F.interpolate(junk_rgb.permute(2, 0, 1).unsqueeze(0), size=(h // 4, w // 4), mode="area").squeeze(0).permute(1, 2, 0),
            fx_init=fx,
            fy_init=fx,
            cx=0.5 * w,
            cy=0.5 * h,
            focal_source="synthetic",
        )
    )
    return ImageSet(items=items, width=w, height=h, device=torch.device("cpu"))


def _check_synthetic_e2e_alignment() -> None:
    dev = _verify_device()
    raw_images = _make_synthetic_scene_images()
    images = _to_device_image_set(raw_images.items, raw_images.width, raw_images.height, dev)
    cfg = get_preset_config("cpu_smoke").with_overrides(
        image_width=images.width,
        image_height=images.height,
        sensory_steps=22,
        sensory_batch=4,
        verify_steps=16,
        admit_loss_thresh=0.22,
        consolidation_steps=35,
        adc_interval=15,
        adc_until_step=30,
        reciprocal_interval=15,
        witness_interval=10,
        max_gaussians=600,
    )
    aligner = LocalWorldAligner(cfg)
    field, _, cal, tape, a_rep = aligner.align_and_initialize(images)

    assert 5 in a_rep.rejected_views, f"Junk noise view 5 was NOT rejected! admitted={a_rep.admitted_views}"
    assert len(a_rep.admitted_views) >= 4, f"Too few valid views admitted: {a_rep.admitted_views}"
    assert not bool(field.view_admitted[5].item())
    assert len(tape) == len(a_rep.admitted_views)

    cons = JointConsolidator(cfg)
    c_rep = cons.consolidate(field, images, cal, admitted_views=a_rep.admitted_views)
    assert c_rep.train_psnr > 17.5, f"Synthetic reconstruction PSNR unexpectedly low: {c_rep.train_psnr}"
    assert c_rep.reciprocal_trials >= 1
    assert c_rep.adc_events >= 1


def _check_consolidator_conflict_and_floater() -> None:
    """Verify 4-way appearance-only conflict attribution (no geom split) & negative floater suppression."""
    torch.manual_seed(14)
    w, h = 64, 48
    fx = 80.0
    # Create a clean specular surface scene: 20 Gaussians at z=2.0 viewed from two close views with color shift (specular)
    # plus 1 deliberate near-camera high-opacity floater at z=0.08
    pts = torch.zeros((21, 3))
    gy, gx = torch.meshgrid(torch.linspace(-0.4, 0.4, 4), torch.linspace(-0.5, 0.5, 5), indexing="ij")
    pts[:20, 0] = gx.reshape(-1)
    pts[:20, 1] = gy.reshape(-1)
    pts[:20, 2] = 2.0
    # Deliberate near-camera floater at z = 0.08 (inside near_plane_guard)
    pts[20] = torch.tensor([0.0, 0.0, 0.08])

    quats = torch.zeros((21, 4))
    quats[:, 0] = 1.0
    ls = torch.full((21, 3), -1.6)
    op = torch.full((21, 1), 1.0)
    op[20, 0] = 0.5  # near-camera floater inside guard zone
    sh_dc = torch.zeros((21, 1, 3))

    dev = _verify_device()
    field = JSTPLatentGaussianField(
        means=pts,
        quats=quats,
        log_scales=ls,
        opacity_logits=op,
        sh_dc=sh_dc,
        num_views=2,
        init_focal=fx,
        sh_degree=2,
        addr_dim=16,
        spec_dim=32,
        omega_rank=4,
        num_experts=2,
        top_k_experts=1,
        use_exposure=False,
        use_transient_mask=False,
    ).to(dev)
    field.set_view_pose_w2c(0, torch.eye(4, device=dev), admitted=True)
    field.set_view_pose_w2c(1, se3_from_rt(torch.eye(3, device=dev), torch.tensor([0.05, 0.0, 0.0], device=dev)), admitted=True)

    # Targets match surface geometry perfectly (grey) EXCEPT view 0 vs view 1 have opposite tint -> pure appearance conflict!
    t0 = torch.full((h, w, 3), 0.55)
    t1 = torch.full((h, w, 3), 0.45)
    t0[:, :, 0] = 0.75
    t1[:, :, 2] = 0.75

    def _mk_item(idx: int, rgb: Tensor) -> ImageItem:
        return ImageItem(
            index=idx,
            name=f"c_{idx}.png",
            path=f"c_{idx}.png",
            rgb=rgb,
            rgb_half=F.interpolate(rgb.permute(2, 0, 1).unsqueeze(0), size=(h // 2, w // 2), mode="area").squeeze(0).permute(1, 2, 0),
            rgb_quarter=F.interpolate(rgb.permute(2, 0, 1).unsqueeze(0), size=(h // 4, w // 4), mode="area").squeeze(0).permute(1, 2, 0),
            fx_init=fx,
            fy_init=fx,
            cx=0.5 * w,
            cy=0.5 * h,
            focal_source="synthetic",
        )

    images = _to_device_image_set([_mk_item(0, t0), _mk_item(1, t1)], w, h, dev)
    cal = SceneScaleCalibration().to(dev)
    cal.fit_from_seed(
        torch.tensor([[0.0, 0.0, 0.0], [-0.05, 0.0, 0.0]], device=dev),
        pts[:20].to(dev),
    )

    cfg = get_preset_config("cpu_smoke").with_overrides(
        image_width=w,
        image_height=h,
        consolidation_steps=36,
        adc_interval=12,
        adc_until_step=36,
        reciprocal_interval=100,
        witness_interval=100,
        pos_grad_thresh=0.05,  # high position threshold so pure appearance conflict does not split geometry
        floater_neg_weight=0.5,
        near_plane_guard=0.25,
        use_exposure=False,
        use_transient_mask=False,
        max_gaussians=100,
    )
    with torch.no_grad():
        op_floater_before = float(torch.sigmoid(field.effective_attributes()[3][20, 0]).item())
    cons = JointConsolidator(cfg)
    rep = cons.consolidate(field, images, cal, admitted_views=[0, 1])

    # Check floater suppression reduced near-camera effective opacity (or pushed/pruned it)
    if field.num_gaussians > 20:
        with torch.no_grad():
            op_floater_after = float(torch.sigmoid(field.effective_attributes()[3][20, 0]).item())
        assert op_floater_after < op_floater_before - 0.03, (
            f"Negative floater suppression did not reduce near-camera opacity: {op_floater_before} -> {op_floater_after}"
        )
    assert rep.geom_splits == 0, f"Pure appearance conflict should not trigger geometric splits, got {rep.geom_splits}"
    assert rep.app_conflict_boosts > 0 or rep.adc_events >= 1


def _check_ply_roundtrip() -> None:
    torch.manual_seed(12)
    baked = {
        "means": torch.randn(20, 3),
        "quats": F.normalize(torch.randn(20, 4), dim=-1),
        "log_scales": torch.randn(20, 3),
        "opacity_logits": torch.randn(20, 1),
        "sh_dc": torch.randn(20, 1, 3),
        "sh_rest": torch.randn(20, 8, 3),
    }
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "test.ply"
        save_standard_ply(p, baked)
        loaded = load_standard_ply(p)
        for k in ("means", "quats", "log_scales", "opacity_logits", "sh_dc", "sh_rest"):
            err = float((baked[k] - loaded[k]).abs().max().item())
            assert err < 1e-6, f"PLY roundtrip mismatch on {k}: {err}"


def _check_sparse_bundle_adjustment() -> None:
    torch.manual_seed(17)
    pts_true = torch.randn(24, 3) * 0.45 + torch.tensor([0.0, 0.0, 2.5])
    T_true: dict[int, Tensor] = {0: torch.eye(4)}
    for v in range(1, 4):
        xi_v = torch.tensor([0.06 * (v - 2), -0.05 * v, 0.02 * (v - 1), -0.25 * (v - 1), 0.1 * v, 0.05])
        T_true[v] = se3_exp(xi_v)

    obs_v: list[int] = []
    obs_p: list[int] = []
    obs_uv: list[Tensor] = []
    for vid, Tv in T_true.items():
        pc = pts_true @ Tv[:3, :3].t() + Tv[:3, 3]
        assert (pc[:, 2] > 0.5).all()
        uv = pc[:, :2] / pc[:, 2:3]
        for pid in range(pts_true.size(0)):
            obs_v.append(vid)
            obs_p.append(pid)
            obs_uv.append(uv[pid])

    obs_p_t = torch.tensor(obs_p, dtype=torch.long)
    obs_uv_t = torch.stack(obs_uv, dim=0)

    # Perturb poses 1..3 (keep view 0 exact) & perturb 3D points
    poses_init: dict[int, Tensor] = {0: T_true[0].clone()}
    for v in range(1, 4):
        poses_init[v] = se3_exp(se3_log(T_true[v]) + 0.07 * torch.randn(6))
    pts_init = pts_true + 0.08 * torch.randn_like(pts_true)

    with torch.no_grad():
        errs_before = []
        for k, vid in enumerate(obs_v):
            Tv = poses_init[vid]
            pc = Tv[:3, :3] @ pts_init[obs_p[k]] + Tv[:3, 3]
            errs_before.append(float((pc[:2] / pc[2] - obs_uv_t[k]).norm().item()))
        med_before = sorted(errs_before)[len(errs_before) // 2]

    poses_ref, pts_ref, med_after = sparse_bundle_adjustment(
        poses_init,
        pts_init,
        obs_v,
        obs_p_t,
        obs_uv_t,
        anchor_view=0,
        scale_ref_view=1,
        steps=60,
    )
    anchor_diff = float((poses_ref[0] - T_true[0]).abs().max().item())
    assert anchor_diff < 1e-6, f"Anchor view 0 drifted during BA: {anchor_diff}"
    assert med_after < 5e-3 and med_after < med_before / 5.0, (
        f"Sparse BA did not converge cleanly: before={med_before:.5f}, after={med_after:.5f}"
    )


def _check_adam_preserved_and_priority_adc() -> None:
    torch.manual_seed(18)
    n = 72
    field = JSTPLatentGaussianField(
        means=torch.arange(n, dtype=torch.float32).unsqueeze(-1).repeat(1, 3) * 0.1,
        quats=F.normalize(torch.randn(n, 4), dim=-1),
        log_scales=torch.full((n, 3), -2.0),
        opacity_logits=torch.zeros(n, 1),
        sh_dc=torch.randn(n, 1, 3) * 0.2,
        num_views=3,
        init_focal=100.0,
        sh_degree=1,
        addr_dim=16,
        spec_dim=32,
        omega_rank=4,
        num_experts=2,
        top_k_experts=1,
    )
    opt = torch.optim.Adam(
        [
            {"name": "means", "params": [field.means], "lr": 0.01},
            {
                "name": "rest_g",
                "params": [
                    field.quats,
                    field.base_log_scales,
                    field.base_opacity_logits,
                    field.base_sh_dc,
                    field.base_sh_rest,
                    field.z_raw,
                    field.delta_attr,
                ],
                "lr": 0.01,
            },
            {"name": "shared", "params": [field.omega_P, field.omega_Q, field.bundle_tau, *list(field.moe.parameters()), field.write_U, field.write_V], "lr": 0.01},
            {"name": "cam", "params": [field.cam_rotvec, field.cam_trans], "lr": 0.01},
        ]
    )

    for _ in range(5):
        opt.zero_grad(set_to_none=True)
        m, q, ls, op, sh, aux, _ = field.effective_attributes()
        T0 = field.view_pose_w2c(0)
        loss = m.square().mean() + ls.square().mean() + op.square().mean() + sh.square().mean() + aux + T0.square().mean()
        loss.backward()
        opt.step()

    omega_exp_id = id(opt.state[field.omega_P]["exp_avg"])
    writev_step = int(opt.state[field.write_V]["step"].item())
    pre_means_exp = opt.state[field.means]["exp_avg"].clone()

    old_per_g = field.per_gaussian_parameters()
    keep_mask = torch.ones(n, dtype=torch.bool)
    keep_mask[0] = False  # prune index 0 -> n_keep = 71 (>= 64 safety floor)
    split_mask = torch.zeros(n, dtype=torch.bool)
    split_mask[[2, 60]] = True
    clone_mask = torch.zeros(n, dtype=torch.bool)
    priority = torch.arange(n, dtype=torch.float32)

    # max_gaussians=72 -> room_net=1 -> ONLY the higher-priority candidate (index 60, not 2) must split!
    res = field.apply_adc_step(
        split_mask=split_mask,
        clone_mask=clone_mask,
        keep_mask=keep_mask,
        max_gaussians=72,
        priority_score=priority,
    )
    surv_idx = res["surv_idx"]
    n_added = int(res["n_added"])
    surv_list = surv_idx.tolist()
    assert 60 not in surv_list and 2 in surv_list and 0 not in surv_list, (
        f"Priority ADC split wrong index: surv sample={[x for x in (0, 2, 60) if x in surv_list]}"
    )

    preserve_adam_after_adc(opt, old_per_g, field.per_gaussian_parameters(), surv_idx, n_added)
    assert id(opt.state[field.omega_P]["exp_avg"]) == omega_exp_id, "Shared param Adam state was replaced!"
    assert int(opt.state[field.write_V]["step"].item()) == writev_step == 5
    new_means_exp = opt.state[field.means]["exp_avg"]
    assert float((new_means_exp[: len(surv_list)] - pre_means_exp[surv_idx]).abs().max().item()) < 1e-7
    assert float(new_means_exp[len(surv_list) :].abs().max().item()) == 0.0

    # Also verify clone priority on another step
    m_before_clone = field.means.detach().clone()
    clone_m2 = torch.zeros(field.num_gaussians, dtype=torch.bool)
    clone_m2[[3, 60]] = True
    old2 = field.per_gaussian_parameters()
    res2 = field.apply_adc_step(
        split_mask=torch.zeros(field.num_gaussians, dtype=torch.bool),
        clone_mask=clone_m2,
        keep_mask=torch.ones(field.num_gaussians, dtype=torch.bool),
        max_gaussians=field.num_gaussians + 1,
        priority_score=torch.arange(field.num_gaussians, dtype=torch.float32),
    )
    preserve_adam_after_adc(opt, old2, field.per_gaussian_parameters(), res2["surv_idx"], int(res2["n_added"]))
    assert float((field.means[-1] - m_before_clone[60]).abs().max().item()) < 1e-6, "Priority clone picked wrong index"

    # Subsequent optimizer step must succeed cleanly
    opt.zero_grad(set_to_none=True)
    m, _, ls, op, sh, aux, _ = field.effective_attributes()
    loss2 = m.square().mean() + ls.square().mean() + op.square().mean() + sh.square().mean() + aux
    loss2.backward()
    opt.step()
    assert int(opt.state[field.write_V]["step"].item()) == 6


def _check_targeted_reciprocal_write_restores_weights() -> None:
    torch.manual_seed(19)
    images = _make_synthetic_scene_images()
    cfg = get_preset_config("cpu_smoke").with_overrides(image_width=images.width, image_height=images.height)
    n = 48
    pts = torch.randn(n, 3) * 0.4
    quats = torch.zeros(n, 4)
    quats[:, 0] = 1.0
    field = JSTPLatentGaussianField(
        means=pts,
        quats=quats,
        log_scales=torch.full((n, 3), -1.8),
        opacity_logits=torch.full((n, 1), 1.0),
        sh_dc=torch.randn(n, 1, 3) * 0.3,
        num_views=len(images),
        init_focal=images.items[0].fx_init,
        sh_degree=1,
        addr_dim=16,
        spec_dim=32,
        omega_rank=4,
        num_experts=2,
        top_k_experts=1,
    )
    with torch.no_grad():
        field.omega_P.normal_(0.0, 0.15)
        field.write_V.normal_(0.0, 0.08)
    for vid in (0, 1):
        field.set_view_pose_w2c(vid, torch.eye(4) if vid == 0 else se3_from_rt(torch.eye(3), torch.tensor([0.3, 0.0, 0.0])), admitted=True)

    cal = SceneScaleCalibration()
    cal.fit_from_seed(torch.tensor([[0.0, 0.0, 0.0], [-0.3, 0.0, 0.0]]), pts)
    cons = JointConsolidator(cfg)
    V_before = field.write_V.data.clone()
    rng = torch.Generator(device="cpu").manual_seed(19)
    trials, _, _ = cons._reciprocal_trial_write(field, images, [0, 1], cal, rng)
    assert trials == 1
    assert float((field.write_V.data - V_before).abs().max().item()) == 0.0, "write_V was not strictly restored!"
    assert torch.isfinite(field.z_raw).all()


def _check_sensory_global_desc_trained() -> None:
    torch.manual_seed(20)
    h, w = 48, 64
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, h), torch.linspace(-1, 1, w), indexing="ij")
    imgs = []
    for k in range(4):
        img = torch.stack(
            (
                0.5 + 0.4 * torch.sin((6 + k) * xx + k),
                0.5 + 0.4 * torch.cos((5 + k) * yy - k),
                0.5 + 0.3 * torch.sin(4 * xx - 5 * yy + k),
            ),
            dim=-1,
        ).clamp(0, 1)
        imgs.append(img)
    imgs_t = torch.stack(imgs, dim=0)
    enc = JSTPSensoryEncoder(feat_dim=24, ema_decay=0.98)
    w_before = enc.online_enc.global_proj.weight.detach().clone()
    enc.fit_self_supervised(imgs_t, steps=6, batch_size=4, lr=2e-3, warp_max_deg=20.0, seed=20)
    diff = float((enc.online_enc.global_proj.weight - w_before).abs().max().item())
    assert diff > 1e-4, f"global_proj remained untrained (diff={diff})"


def _check_scene_scale_normalization_and_tile_subbatch() -> None:
    torch.manual_seed(21)
    cam_centers = torch.tensor([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]], dtype=torch.float32)
    pts = torch.randn(32, 3) * 0.15 + torch.tensor([0.05, 0.0, 4.0])
    cal = SceneScaleCalibration()
    center, unit = cal.fit_from_seed(cam_centers, pts)
    cam_dist = float((cam_centers - center.unsqueeze(0)).norm(dim=-1).median().item())
    ratio = cam_dist / unit
    assert abs(ratio - 3.0) < 1e-4 and unit > 1.0, (
        f"Expected distance-normalized unit (~1.33, dist/unit=3.0), got unit={unit}, ratio={ratio}"
    )

    # Dense overlapping Gaussians overlapping many tiles (> 12,000 tile-gaussian pairs) -> test sub-batching invariance
    n = 90
    means = torch.randn(n, 3) * 0.5 + torch.tensor([0.0, 0.0, 2.5])
    quats = F.normalize(torch.randn(n, 4), dim=-1)
    ls = torch.full((n, 3), 0.2)
    op = torch.randn(n, 1) * 0.5
    sh = torch.randn(n, 4, 3) * 0.3
    T = torch.eye(4)
    K = torch.tensor([[120.0, 0.0, 64.0], [0.0, 120.0, 48.0], [0.0, 0.0, 1.0]])
    o1 = render_gaussians(means, quats, ls, op, sh, T, K, 128, 96, sh_degree=1, depth_chunk=8)
    o2 = render_gaussians(means, quats, ls, op, sh, T, K, 128, 96, sh_degree=1, depth_chunk=48)
    diff_rgb = float((o1.rgb - o2.rgb).abs().max().item())
    diff_d = float((o1.depth - o2.depth).abs().max().item())
    assert diff_rgb < 1e-4 and diff_d < 5e-4, f"Tile sub-batching mismatch: rgb={diff_rgb}, depth={diff_d}"


def _make_textured_orbit_scene(
    *,
    num_valid: int = 7,
    width: int = 64,
    height: int = 48,
    include_junk: bool = True,
    two_clusters: bool = False,
    seed: int = 123,
) -> tuple[list[torch.Tensor], list[torch.Tensor], torch.Tensor, dict[str, torch.Tensor]]:
    """Render deterministic textured multi-view images via forward Gaussian projection."""
    import math

    g = torch.Generator().manual_seed(seed)
    n_g = 64
    if two_clusters:
        left = torch.randn(n_g // 2, 3, generator=g) * torch.tensor([0.22, 0.25, 0.20]) + torch.tensor([-0.65, 0.0, 3.0])
        right = torch.randn(n_g // 2, 3, generator=g) * torch.tensor([0.22, 0.25, 0.20]) + torch.tensor([0.65, 0.0, 3.0])
        means = torch.cat([left, right], dim=0)
    else:
        means = torch.randn(n_g, 3, generator=g) * torch.tensor([0.45, 0.35, 0.35]) + torch.tensor([0.0, 0.0, 3.0])
    quats = F.normalize(torch.randn(n_g, 4, generator=g), dim=-1)
    log_scales = torch.full((n_g, 3), math.log(0.11))
    op_logits = torch.full((n_g, 1), 2.4)
    sh = torch.zeros((n_g, 4, 3), dtype=torch.float32)
    colors = torch.rand((n_g, 3), generator=g) * 0.85 + 0.10
    sh[:, 0, :] = (colors - 0.5) / C0

    focal = float(width) * 1.1
    K = torch.tensor(
        [[focal, 0.0, width * 0.5], [0.0, focal, height * 0.5], [0.0, 0.0, 1.0]],
        dtype=torch.float32,
    )
    target = torch.tensor([0.0, 0.0, 3.0], dtype=torch.float32)
    up_world = torch.tensor([0.0, -1.0, 0.0], dtype=torch.float32)

    rgbs = []
    poses_w2c = []
    bg = torch.tensor([0.08, 0.10, 0.12], dtype=torch.float32)
    for i in range(num_valid):
        az = -0.55 + 1.10 * (i / max(1, num_valid - 1))
        el = 0.12 * math.sin(i * 1.3)
        radius = 3.0
        cam_c = target + torch.tensor(
            [
                radius * math.sin(az) * math.cos(el),
                radius * math.sin(el),
                -radius * math.cos(az) * math.cos(el),
            ],
            dtype=torch.float32,
        )
        z_cam = F.normalize(target - cam_c, dim=0)
        x_cam = F.normalize(torch.linalg.cross(up_world, z_cam), dim=0)
        y_cam = F.normalize(torch.linalg.cross(z_cam, x_cam), dim=0)
        R_c2w = torch.stack([x_cam, y_cam, z_cam], dim=1)
        R_w2c = R_c2w.T
        t_w2c = -R_w2c @ cam_c
        T = torch.eye(4, dtype=torch.float32)
        T[:3, :3] = R_w2c
        T[:3, 3] = t_w2c
        poses_w2c.append(T)
        with torch.no_grad():
            out = render_gaussians(
                means, quats, log_scales, op_logits, sh,
                T, K, width, height, sh_degree=1, bg_color=bg, tile_size=16, depth_chunk=32,
            )
        rgbs.append(out.rgb.clamp(0.0, 1.0))

    if include_junk:
        junk = torch.rand((height, width, 3), generator=g)
        rgbs.append(junk)

    return rgbs, poses_w2c, K, {
        "means": means, "quats": quats, "log_scales": log_scales, "op_logits": op_logits, "sh": sh,
    }


def _check_streaming_image_store_lru_equivalence() -> None:
    import tempfile
    from pathlib import Path
    import numpy as np
    from PIL import Image
    from ..data import StreamingImageStore, load_image_set

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        rng = np.random.default_rng(22)
        for i in range(6):
            arr = rng.integers(0, 256, size=(32, 48, 3), dtype=np.uint8)
            Image.fromarray(arr).save(root / f"img_{i:02d}.png")

        eager = load_image_set(root, width=48, height=32, streaming=False)
        stream = load_image_set(root, width=48, height=32, streaming=True, cache_ram_mb=1)
        assert isinstance(stream, StreamingImageStore)
        assert len(stream) == len(eager) == 6

        for i in range(6):
            assert stream.get_meta(i).name == eager.get_meta(i).name
            assert abs(stream.get_meta(i).fx_init - eager.get_meta(i).fx_init) < 1e-6
            for scale in ("full", "half", "quarter"):
                diff = float((stream.get_rgb(i, scale=scale) - eager.get_rgb(i, scale=scale)).abs().max().item())
                assert diff < 1e-6, f"Streaming mismatch idx={i} scale={scale}: {diff}"
                k_diff = float((stream.get_K(i, scale=scale) - eager.get_K(i, scale=scale)).abs().max().item())
                assert k_diff < 1e-6

        batch_s = stream.sample_rgb_batch([0, 2, 5], scale="half")
        batch_e = eager.sample_rgb_batch([0, 2, 5], scale="half")
        assert float((batch_s - batch_e).abs().max().item()) < 1e-6

        # Tiny 10 KB LRU budget forces eviction across 6 x (48*32*3=4608 B) images
        tiny = load_image_set(root, width=48, height=32, streaming=True, cache_ram_mb=0.01)
        assert isinstance(tiny, StreamingImageStore)
        for i in range(6):
            _ = tiny.get_rgb(i)
            assert tiny.cache_bytes <= tiny.max_cache_bytes, (
                f"LRU cache exceeded budget: {tiny.cache_bytes} > {tiny.max_cache_bytes}"
            )
        assert tiny.lru_misses == 6
        _ = tiny.get_rgb(5)
        assert tiny.lru_hits >= 1


def _check_spatial_hash_knn_and_sim3_umeyama() -> None:
    from ..geometry import rodrigues_to_mat, se3_exp
    from ..spatial import (
        apply_sim3_to_points,
        apply_sim3_to_pose_w2c,
        assign_neighbor_indices_hash,
        estimate_scales_spatial_hash,
        estimate_sim3_umeyama,
    )

    torch.manual_seed(23)
    pts_large = torch.randn(20_000, 3) * 2.0
    scales_large = estimate_scales_spatial_hash(pts_large, extent=12.0, k=3)
    assert scales_large.shape == (20_000, 3)
    assert torch.isfinite(scales_large).all() and bool((torch.exp(scales_large) > 0.0).all().item())

    # Compare spatial-hash path (n > 1024) against exact cdist on 1,536 points
    pts_mid = pts_large[:1536]
    s_hash_lin = torch.exp(estimate_scales_spatial_hash(pts_mid, extent=10.0, k=3)[:, 0])
    dmat = torch.cdist(pts_mid, pts_mid)
    dmat.fill_diagonal_(1e9)
    s_exact_lin = (0.65 * dmat.topk(3, dim=-1, largest=False).values.mean(dim=-1)).clamp(0.15, 2.5)
    med_ratio = float((s_hash_lin / s_exact_lin.clamp(min=1e-6)).median().item())
    assert 0.75 < med_ratio < 1.35, f"Unexpected spatial-hash scale median ratio: {med_ratio}"

    # Neighbor recall on slightly perturbed queries into 20,000 refs
    gt_idx = torch.arange(0, 20_000, 10)
    queries = pts_large[gt_idx] + torch.randn(gt_idx.numel(), 3) * 0.002
    found_idx = assign_neighbor_indices_hash(queries, pts_large)
    exact_match = float((found_idx == gt_idx).float().mean().item())
    assert exact_match > 0.85, f"Spatial hash NN exact match too low: {exact_match}"

    # Umeyama Sim(3) recovery + projection equivariance
    scale_gt = 7.3
    R_gt = rodrigues_to_mat(torch.tensor([0.35, -0.45, 0.25]))
    t_gt = torch.tensor([1.5, -2.2, 0.8])
    src_pts = torch.randn(50, 3) * 2.0 + torch.tensor([0.0, 0.0, 4.0])
    dst_pts = scale_gt * (src_pts @ R_gt.T) + t_gt

    s_est, R_est, t_est = estimate_sim3_umeyama(src_pts, dst_pts, with_scale=True)
    assert abs(s_est - scale_gt) < 1e-4, f"Sim3 scale err: {s_est} vs {scale_gt}"
    assert float((R_est - R_gt).abs().max().item()) < 1e-4
    assert float((t_est - t_gt).abs().max().item()) < 1e-4

    T_src_w2c = se3_exp(torch.tensor([[0.15, -0.10, 0.05, 0.3, -0.2, 1.2]]))[0]
    T_dst_w2c = apply_sim3_to_pose_w2c(T_src_w2c, s_est, R_est, t_est)
    pts_dst = apply_sim3_to_points(src_pts, s_est, R_est, t_est)

    Xc_src = (T_src_w2c[:3, :3] @ src_pts.T + T_src_w2c[:3, 3:4]).T
    Xc_dst = (T_dst_w2c[:3, :3] @ pts_dst.T + T_dst_w2c[:3, 3:4]).T
    uv_src = Xc_src[:, :2] / Xc_src[:, 2:3]
    uv_dst = Xc_dst[:, :2] / Xc_dst[:, 2:3]
    assert float((uv_src - uv_dst).abs().max().item()) < 1e-4
    assert abs(float((Xc_dst[:, 2] / Xc_src[:, 2]).median().item()) - scale_gt) < 1e-4


def _check_frustum_culled_latent_field_equiv() -> None:
    import math

    torch.manual_seed(24)
    means_front = torch.rand(40, 3) * torch.tensor([0.4, 0.3, 2.5]) + torch.tensor([-0.2, -0.15, 2.0])
    means_back = torch.rand(40, 3) * torch.tensor([0.4, 0.3, 2.5]) + torch.tensor([-0.2, -0.15, -5.0])
    means = torch.cat([means_front, means_back], dim=0)

    field = JSTPLatentGaussianField(
        means=means,
        quats=F.normalize(torch.randn(80, 4), dim=-1),
        log_scales=torch.full((80, 3), math.log(0.08)),
        opacity_logits=torch.full((80, 1), 0.5),
        sh_dc=torch.randn(80, 1, 3) * 0.2,
        num_views=4,
        init_focal=64.0,
        sh_degree=1,
        addr_dim=16,
        spec_dim=24,
        num_experts=4,
        use_sparse_delta=True,
    )
    with torch.no_grad():
        field.delta_attr.normal_(0.0, 0.05)
        field.omega_P.normal_(0.0, 0.1)
        field.write_V.normal_(0.0, 0.1)

    T_w2c = torch.eye(4)
    K = torch.tensor([[64.0, 0.0, 32.0], [0.0, 64.0, 24.0], [0.0, 0.0, 1.0]])

    active_idx, m_a, q_a, ls_a, op_a, sh_a, _, _, _ = field.effective_attributes_for_view(
        T_w2c, K, 64, 48
    )
    assert active_idx.numel() == 40 and bool((active_idx < 40).all().item()), (
        f"Expected exactly 40 front Gaussians, got {active_idx.tolist()[:10]}"
    )

    m_f, q_f, ls_f, op_f, sh_f, _, _ = field.effective_attributes()
    assert float((m_a - m_f[active_idx]).abs().max().item()) < 1e-6
    assert float((q_a - q_f[active_idx]).abs().max().item()) < 1e-6
    assert float((ls_a - ls_f[active_idx]).abs().max().item()) < 1e-6
    assert float((op_a - op_f[active_idx]).abs().max().item()) < 1e-6
    assert float((sh_a - sh_f[active_idx]).abs().max().item()) < 1e-6

    loss_f = (m_f[active_idx].sum() + 0.5 * op_f[active_idx].sum() + 0.3 * sh_f[active_idx].sum())
    loss_f.backward()
    grads_full = {
        "means": field.means.grad.detach().clone(),
        "z_raw": field.z_raw.grad.detach().clone(),
        "omega_P": field.omega_P.grad.detach().clone(),
        "write_V": field.write_V.grad.detach().clone(),
    }
    field.zero_grad(set_to_none=True)

    _, m_c, _, _, op_c, sh_c, _, _, _ = field.effective_attributes_for_view(T_w2c, K, 64, 48)
    loss_c = (m_c.sum() + 0.5 * op_c.sum() + 0.3 * sh_c.sum())
    loss_c.backward()
    for name, gf in grads_full.items():
        gc = getattr(field, name).grad
        assert float((gf - gc).abs().max().item()) < 1e-5, f"Grad mismatch on {name}"


def _check_sparse_tile_renderer_equivalence() -> None:
    torch.manual_seed(25)
    n = 80
    means_base = torch.randn(n, 3) * 0.45 + torch.tensor([0.0, 0.0, 2.8])
    quats = F.normalize(torch.randn(n, 4), dim=-1)
    ls = torch.full((n, 3), -2.2)
    op = torch.randn(n, 1) * 0.6 + 0.5
    sh = torch.randn(n, 4, 3) * 0.25
    T_base = torch.eye(4)
    K = torch.tensor([[80.0, 0.0, 32.0], [0.0, 80.0, 24.0], [0.0, 0.0, 1.0]])

    m1 = means_base.clone().requires_grad_(True)
    xi1 = torch.zeros(1, 6, requires_grad=True)
    o1 = render_gaussians(
        m1, quats, ls, op, sh, se3_exp(xi1)[0] @ T_base, K, 64, 48,
        sh_degree=1, depth_chunk=24, _force_sparse_binning=False,
    )
    (o1.rgb.pow(2).sum() + 0.1 * o1.depth.sum()).backward()

    m2 = means_base.clone().requires_grad_(True)
    xi2 = torch.zeros(1, 6, requires_grad=True)
    o2 = render_gaussians(
        m2, quats, ls, op, sh, se3_exp(xi2)[0] @ T_base, K, 64, 48,
        sh_degree=1, depth_chunk=24, _force_sparse_binning=True,
    )
    (o2.rgb.pow(2).sum() + 0.1 * o2.depth.sum()).backward()

    assert float((o1.rgb - o2.rgb).abs().max().item()) < 1e-4
    assert float((o1.depth - o2.depth).abs().max().item()) < 1e-4
    assert float((m1.grad - m2.grad).abs().max().item()) < 1e-3
    assert float((xi1.grad - xi2.grad).abs().max().item()) < 1e-3


def _check_hierarchical_multi_world_stitching() -> None:
    from ..aligner import HierarchicalWorldAligner

    torch.manual_seed(26)
    rgbs, _, _, _ = _make_textured_orbit_scene(
        num_valid=7, width=64, height=48, include_junk=True, two_clusters=False, seed=26,
    )
    f_val = 64.0 * 1.1
    items = [
        ImageItem(
            index=i,
            name=f"view_{i:02d}.png",
            path="",
            rgb=rgbs[i],
            rgb_half=F.interpolate(rgbs[i].permute(2, 0, 1).unsqueeze(0), scale_factor=0.5, mode="area")[0].permute(1, 2, 0),
            rgb_quarter=F.interpolate(rgbs[i].permute(2, 0, 1).unsqueeze(0), scale_factor=0.25, mode="area")[0].permute(1, 2, 0),
            fx_init=f_val,
            fy_init=f_val,
            cx=32.0,
            cy=24.0,
            focal_source="test",
        )
        for i in range(len(rgbs))
    ]
    dev = _verify_device()
    images = _to_device_image_set(items, 64, 48, dev)
    cfg = get_preset_config("cpu_smoke").with_overrides(
        image_width=64,
        image_height=48,
        local_world_size=5,
        local_world_overlap=3,
        sensory_steps=12,
        ba_global_interval=10,
    )
    field, _, _, _, rep = HierarchicalWorldAligner(cfg).align_and_initialize(images)
    assert rep.num_local_worlds >= 2, f"Expected >= 2 local worlds, got {rep.num_local_worlds}"
    assert len(rep.admitted_views) >= 5, f"Too few admitted views across worlds: {rep.admitted_views}"
    assert 7 in rep.rejected_views, f"Junk view 7 should be rejected, rejected={rep.rejected_views}"
    assert rep.ba_median_reproj_norm < 0.03, f"Reproj err too high: {rep.ba_median_reproj_norm}"
    assert field.num_gaussians >= 16


def _check_spatial_block_consolidation_and_ply_merge() -> None:
    import math
    import tempfile
    from pathlib import Path
    from ..consolidator import SpatialBlockConsolidator
    from ..ply_io import inspect_ply_header_stats, merge_ply_shards

    rgbs, poses, K, scene = _make_textured_orbit_scene(
        num_valid=4, width=48, height=32, include_junk=False, two_clusters=True, seed=27,
    )
    f_val = float(K[0, 0].item())
    items = [
        ImageItem(
            index=i,
            name=f"blk_{i:02d}.png",
            path="",
            rgb=rgbs[i],
            rgb_half=F.interpolate(rgbs[i].permute(2, 0, 1).unsqueeze(0), scale_factor=0.5, mode="area")[0].permute(1, 2, 0),
            rgb_quarter=F.interpolate(rgbs[i].permute(2, 0, 1).unsqueeze(0), scale_factor=0.25, mode="area")[0].permute(1, 2, 0),
            fx_init=f_val,
            fy_init=f_val,
            cx=24.0,
            cy=16.0,
            focal_source="test",
        )
        for i in range(4)
    ]
    dev = _verify_device()
    images = _to_device_image_set(items, 48, 32, dev)

    means = scene["means"]
    field = JSTPLatentGaussianField(
        means=means,
        quats=scene["quats"],
        log_scales=torch.full((means.size(0), 3), math.log(0.10)),
        opacity_logits=torch.full((means.size(0), 1), 1.5),
        sh_dc=scene["sh"][:, 0:1, :],
        num_views=4,
        init_focal=f_val,
        sh_degree=1,
        addr_dim=16,
        spec_dim=24,
        num_experts=4,
        use_sparse_delta=True,
    ).to(dev)
    with torch.no_grad():
        for vid, T in enumerate(poses):
            field.set_view_pose_w2c(vid, T, admitted=True)
    cal = SceneScaleCalibration().to(dev)
    cal.fit_from_seed(torch.zeros(4, 3, device=dev), means.to(dev))

    cfg = get_preset_config("cpu_smoke").with_overrides(
        image_width=48,
        image_height=32,
        num_spatial_blocks=2,
        block_halo_ratio=0.15,
        consolidation_steps=4,
        max_gaussians=128,
        resume=True,
    )
    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        consolidator = SpatialBlockConsolidator(cfg)
        rep1, ply_path = consolidator.consolidate_blocks(
            field, images, cal, admitted_views=[0, 1, 2, 3], out_dir=out_dir, anchor_view=0,
        )
        assert rep1.num_blocks_merged == 2, f"Expected 2 blocks merged, got {rep1.num_blocks_merged}"
        b0 = out_dir / "stage3_blocks" / "block_000.ply"
        b1 = out_dir / "stage3_blocks" / "block_001.ply"
        manifest = out_dir / "stage3_blocks" / "manifest.json"
        assert b0.is_file() and b1.is_file() and manifest.is_file() and ply_path.is_file()

        stats_m = inspect_ply_header_stats(ply_path)
        stats_0 = inspect_ply_header_stats(b0)
        stats_1 = inspect_ply_header_stats(b1)
        assert stats_m["num_gaussians"] == rep1.final_gaussians
        assert stats_m["num_gaussians"] == stats_0["num_gaussians"] + stats_1["num_gaussians"]
        assert stats_m["num_gaussians"] > 0 and stats_m["all_finite"] is True

        # Check resume keeps completed shard files untouched
        b0_bytes = b0.read_bytes()
        b1_bytes = b1.read_bytes()
        rep2, _ = consolidator.consolidate_blocks(
            field, images, cal, admitted_views=[0, 1, 2, 3], out_dir=out_dir, anchor_view=0,
        )
        assert rep2.final_gaussians == rep1.final_gaussians
        assert b0.read_bytes() == b0_bytes and b1.read_bytes() == b1_bytes

        # Also test direct out-of-core merge_ply_shards helper
        merged_alt, n_alt = merge_ply_shards([b0, b1], out_dir / "alt_merged.ply")
        assert n_alt == stats_m["num_gaussians"] and merged_alt.is_file()


def _check_doctor_and_large_presets() -> None:
    from ..renderer import get_backend_diagnostics

    large = get_preset_config("large_scene")
    massive = get_preset_config("massive_scene")
    assert large.max_gaussians == 1_000_000 and large.streaming_data is True and large.block_max_gaussians == 500_000
    assert massive.max_gaussians == 5_000_000 and massive.streaming_data is True and massive.block_max_gaussians == 600_000

    diag = get_backend_diagnostics()
    for key in (
        "torch_version",
        "cuda_available",
        "active_default_backend",
        "packages",
        "build_tools",
        "scalability_recommendations",
    ):
        assert key in diag, f"Missing key in diagnostics: {key}"
    assert "gsplat" in diag["packages"] and "diff_gaussian_rasterization" in diag["packages"]
    assert "gsplat_version" in diag and diag["system_ram_gb"] > 0
    assert "gcc" in diag["build_tools"] and "g++" in diag["build_tools"]


def _check_colab_gsplat_compat_and_portable_resume() -> None:
    import ast
    import json
    import math
    import re
    import sys
    import tempfile
    import types
    from pathlib import Path

    from .. import renderer as renderer_mod
    from ..consolidator import SpatialBlockConsolidator

    # 1. Mock gsplat on CPU to verify v1.4 [1,N] & v1.5 [1,N,2] radii, RGB+D compositing, means2d.grad & empty input
    orig_mod = sys.modules.get("gsplat")
    orig_cached = renderer_mod._GSPLAT_IMPORT_OK
    try:
        for radii_mode in ("v14", "v15"):
            fake_gsplat = types.ModuleType("gsplat")

            def _fake_rasterization(
                *,
                means,
                quats,
                scales,
                opacities,
                colors,
                viewmats,
                Ks,
                width,
                height,
                eps2d=0.3,
                sh_degree=2,
                render_mode="RGB+D",
                backgrounds=None,
                tile_size=16,
                packed=False,
                absgrad=False,
                _mode=radii_mode,
            ):
                assert render_mode == "RGB+D"
                assert backgrounds is None
                assert packed is False and absgrad is False
                assert viewmats.shape == (1, 4, 4) and Ks.shape == (1, 3, 3)
                n_pts = means.size(0)
                pc = means @ viewmats[0, :3, :3].t() + viewmats[0, :3, 3]
                m2d = (pc[:, :2] * 10.0 + 20.0).unsqueeze(0)  # [1, N, 2]
                m2d.retain_grad()
                scalar_coupling = (
                    0.01 * m2d.sum()
                    + 0.01 * scales.sum()
                    + 0.01 * opacities.sum()
                    + 0.01 * colors[:, 0, :].sum()
                )
                rgb_part = torch.full((1, height, width, 3), 0.25, dtype=torch.float32) + scalar_coupling * 1e-5
                depth_part = torch.full((1, height, width, 1), 1.5, dtype=torch.float32) + scalar_coupling * 1e-5
                renders = torch.cat((rgb_part, depth_part), dim=-1)
                alphas = torch.full((1, height, width, 1), 0.6, dtype=torch.float32)
                radii = (
                    torch.full((1, n_pts, 2), 4.0, dtype=torch.float32)
                    if _mode == "v15"
                    else torch.full((1, n_pts), 4.0, dtype=torch.float32)
                )
                depths = pc[:, 2].detach().unsqueeze(0)
                return renders, alphas, {"means2d": m2d, "radii": radii, "depths": depths}

            fake_gsplat.rasterization = _fake_rasterization
            sys.modules["gsplat"] = fake_gsplat
            renderer_mod._GSPLAT_IMPORT_OK = True

            n = 12
            m = torch.randn(n, 3, requires_grad=True)
            q = F.normalize(torch.randn(n, 4), dim=-1)
            ls = torch.full((n, 3), -2.0)
            op = torch.zeros((n, 1))
            sh = torch.randn(n, 4, 3) * 0.2
            T = torch.eye(4)
            K = torch.tensor([[64.0, 0.0, 16.0], [0.0, 64.0, 12.0], [0.0, 0.0, 1.0]])
            bg = torch.tensor([0.5, 0.25, 0.75])

            out = render_gaussians(
                m, q, ls, op, sh, T, K, 32, 24,
                sh_degree=1, bg_color=bg, track_2d_grad=True, backend="gsplat",
            )
            assert out.backend_used == "gsplat"
            assert out.radii.shape == (n,) and out.visible_mask.shape == (n,)
            assert bool(out.visible_mask.all().item())
            # alpha=0.6, base rgb≈0.25 -> manual blend 0.25 + 0.4 * bg
            exp_rgb = 0.25 + 0.4 * bg.view(1, 1, 3)
            assert float((out.rgb.detach() - exp_rgb).abs().max().item()) < 5e-3

            (out.rgb.sum() + out.depth.sum()).backward()
            assert out.means2d.grad is not None and out.means2d.grad.shape == (1, n, 2)
            assert torch.isfinite(out.means2d.grad).all()
            m2g = out.means2d.grad.detach()
            if m2g.ndim == 3 and m2g.size(0) == 1:
                m2g = m2g[0]
            assert m2g.shape == (n, 2)
            assert m.grad is not None and torch.isfinite(m.grad).all()

            out_empty = render_gaussians(
                torch.zeros((0, 3)), torch.zeros((0, 4)), torch.zeros((0, 3)),
                torch.zeros((0, 1)), torch.zeros((0, 4, 3)), T, K, 32, 24,
                sh_degree=1, bg_color=bg, backend="gsplat",
            )
            assert out_empty.backend_used == "gsplat" and out_empty.radii.shape == (0,)
    finally:
        if orig_mod is None:
            sys.modules.pop("gsplat", None)
        else:
            sys.modules["gsplat"] = orig_mod
        renderer_mod._GSPLAT_IMPORT_OK = orig_cached

    # 2. Portable resume manifest test (rewritten stale Colab/Windows shard prefixes must still resolve locally)
    rgbs, poses, K, scene = _make_textured_orbit_scene(
        num_valid=4, width=48, height=32, include_junk=False, two_clusters=True, seed=29,
    )
    f_val = float(K[0, 0].item())
    items = [
        ImageItem(
            index=i,
            name=f"port_{i:02d}.png",
            path="",
            rgb=rgbs[i],
            rgb_half=F.interpolate(rgbs[i].permute(2, 0, 1).unsqueeze(0), scale_factor=0.5, mode="area")[0].permute(1, 2, 0),
            rgb_quarter=F.interpolate(rgbs[i].permute(2, 0, 1).unsqueeze(0), scale_factor=0.25, mode="area")[0].permute(1, 2, 0),
            fx_init=f_val,
            fy_init=f_val,
            cx=24.0,
            cy=16.0,
            focal_source="test",
        )
        for i in range(4)
    ]
    dev_v = _verify_device()
    images = _to_device_image_set(items, 48, 32, dev_v)
    means = scene["means"]
    field = JSTPLatentGaussianField(
        means=means,
        quats=scene["quats"],
        log_scales=torch.full((means.size(0), 3), math.log(0.10)),
        opacity_logits=torch.full((means.size(0), 1), 1.5),
        sh_dc=scene["sh"][:, 0:1, :],
        num_views=4,
        init_focal=f_val,
        sh_degree=1,
        addr_dim=16,
        spec_dim=24,
        num_experts=4,
        use_sparse_delta=True,
    ).to(dev_v)
    with torch.no_grad():
        for vid, T_p in enumerate(poses):
            field.set_view_pose_w2c(vid, T_p, admitted=True)
    cal = SceneScaleCalibration().to(dev_v)
    cal.fit_from_seed(torch.zeros(4, 3, device=dev_v), means.to(dev_v))

    cfg = get_preset_config("cpu_smoke").with_overrides(
        image_width=48,
        image_height=32,
        num_spatial_blocks=2,
        block_halo_ratio=0.15,
        consolidation_steps=2,
        max_gaussians=128,
        resume=True,
    )
    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        cons = SpatialBlockConsolidator(cfg)
        rep1, _ = cons.consolidate_blocks(
            field, images, cal, admitted_views=[0, 1, 2, 3], out_dir=out_dir, anchor_view=0,
        )
        mf_path = out_dir / "stage3_blocks" / "manifest.json"
        mf_data = json.loads(mf_path.read_text(encoding="utf-8"))
        assert mf_data["blocks"][0]["shard"] == "block_000.ply"
        b0_bytes = (out_dir / "stage3_blocks" / "block_000.ply").read_bytes()
        for rec in mf_data["blocks"]:
            rec["shard"] = f"/nonexistent/colab/old_drive/{Path(rec['shard']).name}"
        mf_path.write_text(json.dumps(mf_data, indent=2), encoding="utf-8")

        rep2, _ = cons.consolidate_blocks(
            field, images, cal, admitted_views=[0, 1, 2, 3], out_dir=out_dir, anchor_view=0,
        )
        assert rep2.final_gaussians == rep1.final_gaussians
        assert (out_dir / "stage3_blocks" / "block_000.ply").read_bytes() == b0_bytes

    # 3. Validate Colab notebook JSON, Python syntax, LF line endings on setup_colab.sh, and zero secrets
    pkg_root = Path(__file__).resolve().parents[1]
    nb_path = pkg_root / "colab_runner.ipynb"
    sh_path = pkg_root / "scripts" / "setup_colab.sh"
    ps_path = pkg_root / "scripts" / "pack_for_colab.ps1"
    rj_path = pkg_root / "scripts" / "run_colab_job.py"
    assert nb_path.is_file() and sh_path.is_file() and ps_path.is_file() and rj_path.is_file()

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4 and len(nb["cells"]) >= 11
    for cell in nb["cells"]:
        if cell.get("cell_type") == "code":
            lines = [ln for ln in cell["source"] if not ln.lstrip().startswith(("!", "%"))]
            ast.parse("".join(lines))

    ast.parse(rj_path.read_text(encoding="utf-8"))

    sh_bytes = sh_path.read_bytes()
    assert b"\r" not in sh_bytes, "setup_colab.sh must use LF line endings (no CR bytes)"

    secret_re = re.compile(
        r"(AIza[0-9A-Za-z_-]{20,}|ghp_[0-9A-Za-z]{20,}|sk-[0-9A-Za-z]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY-----|ya29\.[0-9A-Za-z_-]+)"
    )
    for asset in (nb_path, sh_path, ps_path, rj_path):
        txt = asset.read_text(encoding="utf-8")
        assert secret_re.search(txt) is None, f"Unexpected secret-like pattern in {asset.name}"

    import contextlib
    import io
    from ..scripts import run_colab_job

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        run_colab_job.main([
            "--dry-run", "--dataset-source", "mipnerf360", "--scene", "garden", "--preset", "large_scene", "--holdout-every", "8"
        ])
    dry = json.loads(buf.getvalue())
    assert dry["dataset_name"] == "mipnerf360_garden"
    assert "--holdout-every" in dry["reconstruct_cmd"] and "--resume" in dry["reconstruct_cmd"]
    assert run_colab_job.resolve_dataset_name(
        dataset_source="drive_dataset", scene="garden", img_subdir="images", drive_dataset_name="my_photos"
    ) == "my_photos"


def _check_chunked_transition_weights_and_stratified_witness() -> None:
    import math
    from ..consolidator import _select_stratified_witnesses

    torch.manual_seed(30)
    m = 128
    rot_mats = quat_to_rotmat(F.normalize(torch.randn(m, 4), dim=-1))
    trans = torch.randn(m, 3) * 3.0
    poses = torch.eye(4).unsqueeze(0).repeat(m, 1, 1)
    poses[:, :3, :3] = rot_mats
    poses[:, :3, 3] = trans
    imgs_s = torch.rand(m, 8, 12, 3)
    valid = torch.ones(m, dtype=torch.bool)

    w_dense = measured_view_transition_weights(poses, imgs_s, valid, chunk_size=1024)
    w_chunk = measured_view_transition_weights(poses, imgs_s, valid, chunk_size=32)
    assert float((w_dense - w_chunk).abs().max().item()) < 1e-6

    # Large M=1200 chunked scalability + scene-scale equivariance check
    m_big = 1200
    rot_b = quat_to_rotmat(F.normalize(torch.randn(m_big, 4), dim=-1))
    trans_b = torch.randn(m_big, 3) * 4.0
    poses_b1 = torch.eye(4).unsqueeze(0).repeat(m_big, 1, 1)
    poses_b1[:, :3, :3] = rot_b
    poses_b1[:, :3, 3] = trans_b
    poses_b2 = poses_b1.clone()
    poses_b2[:, :3, 3] = trans_b * 5.5
    imgs_b = torch.rand(m_big, 8, 12, 3)
    valid_b = torch.ones(m_big, dtype=torch.bool)
    w_b1 = measured_view_transition_weights(poses_b1, imgs_b, valid_b, chunk_size=256)
    w_b2 = measured_view_transition_weights(poses_b2, imgs_b, valid_b, chunk_size=256)
    assert float((w_b1 - w_b2).abs().max().item()) < 1e-5

    # Stratified A-GEM witness pool on 24 circle cameras
    n_c = 24
    poses_c = torch.eye(4).unsqueeze(0).repeat(n_c, 1, 1)
    centers_c = []
    for i in range(n_c):
        ang = 2.0 * math.pi * (float(i) / float(n_c))
        c_vec = torch.tensor([math.cos(ang), 0.0, math.sin(ang)], dtype=torch.float32)
        centers_c.append(c_vec)
        poses_c[i, :3, 3] = -c_vec
    centers_t = torch.stack(centers_c, dim=0)

    picked = _select_stratified_witnesses(poses_c, list(range(n_c)), 4)
    assert len(picked) == 4 and len(set(picked)) == 4
    d_strat = torch.cdist(centers_t[picked], centers_t[picked]) + torch.eye(4) * 1e9
    d_naive = torch.cdist(centers_t[:4], centers_t[:4]) + torch.eye(4) * 1e9
    assert float(d_strat.min().item()) > 1.5 * float(d_naive.min().item())


def _check_progressive_sh_opacity_damping_and_midstep_resume() -> None:
    import math
    import tempfile
    from pathlib import Path

    rgbs, poses, K, scene = _make_textured_orbit_scene(
        num_valid=4, width=48, height=32, include_junk=False, two_clusters=False, seed=31,
    )
    f_val = float(K[0, 0].item())
    items = [
        ImageItem(
            index=i,
            name=f"prog_{i:02d}.png",
            path="",
            rgb=rgbs[i],
            rgb_half=F.interpolate(rgbs[i].permute(2, 0, 1).unsqueeze(0), scale_factor=0.5, mode="area")[0].permute(1, 2, 0),
            rgb_quarter=F.interpolate(rgbs[i].permute(2, 0, 1).unsqueeze(0), scale_factor=0.25, mode="area")[0].permute(1, 2, 0),
            fx_init=f_val,
            fy_init=f_val,
            cx=24.0,
            cy=16.0,
            focal_source="test",
        )
        for i in range(4)
    ]
    dev = _verify_device()
    images = _to_device_image_set(items, 48, 32, dev)

    def _make_field() -> JSTPLatentGaussianField:
        f = JSTPLatentGaussianField(
            means=scene["means"],
            quats=scene["quats"],
            log_scales=torch.full((scene["means"].size(0), 3), math.log(0.10)),
            opacity_logits=torch.full((scene["means"].size(0), 1), 1.5),
            sh_dc=scene["sh"][:, 0:1, :],
            num_views=4,
            init_focal=f_val,
            sh_degree=1,
            addr_dim=16,
            spec_dim=24,
            num_experts=4,
            use_sparse_delta=True,
        ).to(dev)
        with torch.no_grad():
            for vid, T_p in enumerate(poses):
                f.set_view_pose_w2c(vid, T_p, admitted=True)
        return f

    cal = SceneScaleCalibration().to(dev)
    cal.fit_from_seed(torch.zeros(4, 3, device=dev), scene["means"].to(dev))
    cfg = get_preset_config("cpu_smoke").with_overrides(
        image_width=48,
        image_height=32,
        progressive_sh=True,
        opacity_reset_interval=4,
        ckpt_interval=2,
        consolidation_steps=6,
        adc_interval=2,
        adc_until_step=4,
        max_gaussians=140,
        resume=True,
    )

    with tempfile.TemporaryDirectory() as tmp:
        ckpt_p = Path(tmp) / "step_ckpt.pt"
        field1 = _make_field()
        rep_part = JointConsolidator(cfg).consolidate(
            field1, images, cal, admitted_views=[0, 1, 2, 3], anchor_view=0,
            ckpt_path=ckpt_p, max_steps_stop=2,
        )
        assert ckpt_p.is_file(), "Mid-step checkpoint must exist after step 2"
        ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        assert ck["step"] == 2 and rep_part.adc_events >= 1

        field2 = _make_field()
        rep_fin = JointConsolidator(cfg).consolidate(
            field2, images, cal, admitted_views=[0, 1, 2, 3], anchor_view=0,
            ckpt_path=ckpt_p, max_steps_stop=None,
        )
        assert not ckpt_p.exists(), "Completed consolidation should remove temporary step_ckpt.pt"
        assert rep_fin.backend_used in ("torch_tile", "gsplat")
        assert rep_fin.adc_events >= 2
        assert torch.isfinite(field2.means).all() and torch.isfinite(field2.base_opacity_logits).all()


def _check_stage1_and_per_world_hierarchical_resume() -> None:
    import tempfile
    from pathlib import Path
    from ..aligner import HierarchicalWorldAligner

    torch.manual_seed(32)
    rgbs, _, _, _ = _make_textured_orbit_scene(
        num_valid=7, width=64, height=48, include_junk=True, two_clusters=False, seed=32,
    )
    f_val = 64.0 * 1.1
    items = [
        ImageItem(
            index=i,
            name=f"hier_{i:02d}.png",
            path="",
            rgb=rgbs[i],
            rgb_half=F.interpolate(rgbs[i].permute(2, 0, 1).unsqueeze(0), scale_factor=0.5, mode="area")[0].permute(1, 2, 0),
            rgb_quarter=F.interpolate(rgbs[i].permute(2, 0, 1).unsqueeze(0), scale_factor=0.25, mode="area")[0].permute(1, 2, 0),
            fx_init=f_val,
            fy_init=f_val,
            cx=32.0,
            cy=24.0,
            focal_source="test",
        )
        for i in range(len(rgbs))
    ]
    dev = _verify_device()
    images = _to_device_image_set(items, 64, 48, dev)
    cfg = get_preset_config("cpu_smoke").with_overrides(
        image_width=64,
        image_height=48,
        local_world_size=5,
        local_world_overlap=3,
        sensory_steps=10,
        ba_global_interval=10,
        resume=True,
    )

    with tempfile.TemporaryDirectory() as tmp:
        ckpt_dir = Path(tmp)
        f1, _, _, _, r1 = HierarchicalWorldAligner(cfg).align_and_initialize(images, checkpoint_dir=ckpt_dir)
        assert r1.num_local_worlds >= 2
        assert (ckpt_dir / "stage1_sensory" / "state.pt").is_file()
        assert (ckpt_dir / "stage2_alignment" / "worlds" / "world_000.pt").is_file()
        assert (ckpt_dir / "stage2_alignment" / "worlds" / "world_001.pt").is_file()

        f2, _, _, _, r2 = HierarchicalWorldAligner(cfg).align_and_initialize(images, checkpoint_dir=ckpt_dir)
        assert r2.num_local_worlds == r1.num_local_worlds
        assert r2.admitted_views == r1.admitted_views
        assert r2.rejected_views == r1.rejected_views
        assert r2.ba_median_reproj_norm < 0.03
        assert f2.num_gaussians == f1.num_gaussians


def _check_public_benchmark_strict_image_only_filter() -> None:
    import io
    import re
    import tarfile
    import tempfile
    import zipfile
    from pathlib import Path
    from PIL import Image
    from ..scripts import fetch_public_benchmark as fb

    def _png_bytes(color: tuple[int, int, int]) -> bytes:
        buf = io.BytesIO()
        Image.new("RGB", (16, 16), color).save(buf, format="JPEG")
        return buf.getvalue()

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        z_path = root / "mock_360_v2.zip"
        ds_dir = root / "datasets"
        ext_dir = root / "nvme_garden"

        with zipfile.ZipFile(z_path, "w") as zf:
            zf.writestr("garden/images/DSC01.JPG", _png_bytes((255, 0, 0)))
            zf.writestr("garden/images/DSC02.JPG", _png_bytes((0, 255, 0)))
            zf.writestr("garden/images/._DSC01.JPG", b"appledouble")
            zf.writestr("garden/images/nested/DSC03.JPG", b"nested")
            zf.writestr("garden/images_4/DSC01.JPG", b"downscaled")
            zf.writestr("garden/sparse/0/cameras.bin", b"colmap_cam")
            zf.writestr("garden/sparse/0/points3D.bin", b"colmap_pts")
            zf.writestr("garden/poses_bounds.npy", b"llff_poses")
            zf.writestr("360_v2/bicycle/images/IMG01.JPG", _png_bytes((0, 0, 255)))
            zf.writestr("360_v2/bicycle/sparse/0/images.bin", b"colmap_img")
            zf.writestr("__MACOSX/garden/images/._DSC01.JPG", b"mac")

        res = fb.fetch_and_prepare_benchmarks(
            ["garden", "bicycle"],
            img_subdir="images",
            out_datasets_dir=ds_dir,
            zip_path=z_path,
            extract_scene="garden",
            extract_dir=ext_dir,
        )
        g_tar = res["garden"]
        b_tar = res["bicycle"]
        assert g_tar.name == "mipnerf360_garden.tar" and b_tar.name == "mipnerf360_bicycle.tar"

        with tarfile.open(g_tar, "r:*") as tf:
            g_names = sorted(tf.getnames())
        with tarfile.open(b_tar, "r:*") as tf:
            b_names = sorted(tf.getnames())
        assert g_names == ["DSC01.JPG", "DSC02.JPG"], f"Unexpected garden tar entries: {g_names}"
        assert b_names == ["IMG01.JPG"], f"Unexpected bicycle tar entries: {b_names}"

        ext_files = sorted(p.name for p in ext_dir.iterdir() if p.is_file())
        assert ext_files == ["DSC01.JPG", "DSC02.JPG"], f"Unexpected extracted files: {ext_files}"

    fb_path = Path(__file__).resolve().parents[1] / "scripts" / "fetch_public_benchmark.py"
    secret_re = re.compile(
        r"(AIza[0-9A-Za-z_-]{20,}|ghp_[0-9A-Za-z]{20,}|sk-[0-9A-Za-z]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY-----|ya29\.[0-9A-Za-z_-]+)"
    )
    assert secret_re.search(fb_path.read_text(encoding="utf-8")) is None


def _check_highres_sensory_cap_and_balanced_unbounded_blocks() -> None:
    import math
    from ..sensory import _compute_sensory_hw, _sensory_fetch_scale
    from ..spatial import partition_scene_blocks

    assert _compute_sensory_hw(4032, 3024, 512) == (384, 512)
    assert _compute_sensory_hw(120, 90, 512) == (90, 120)
    assert _sensory_fetch_scale(4032, 3024, 512) == "quarter"
    assert _sensory_fetch_scale(1280, 854, 512) == "half"
    assert _sensory_fetch_scale(400, 300, 512) == "full"

    # Synthetic textured 480x320 RGB store checking tiered scale="half" fetch and full-res keypoint scaling
    ys = torch.arange(320, dtype=torch.float32).unsqueeze(1)
    xs = torch.arange(480, dtype=torch.float32).unsqueeze(0)
    pat = torch.stack(
        (
            0.5 + 0.45 * torch.sin(xs * 0.23) * torch.cos(ys * 0.19),
            0.5 + 0.45 * torch.cos(xs * 0.17 + ys * 0.21),
            0.5 + 0.45 * torch.sin(xs * 0.11 - ys * 0.27),
        ),
        dim=-1,
    ).clamp(0.0, 1.0)
    imgs_hr = torch.stack([pat, torch.roll(pat, shifts=(6, 10), dims=(0, 1))], dim=0)

    requested_scales: list[str] = []

    class _MockHRStore:
        def __init__(self, data: Tensor):
            self.data = data
            self.width = int(data.size(2))
            self.height = int(data.size(1))

        def __len__(self) -> int:
            return int(self.data.size(0))

        def sample_rgb_batch(self, indices: list[int], scale: str = "full", device: torch.device | None = None) -> Tensor:
            requested_scales.append(scale)
            x = self.data[indices]
            if scale == "half":
                x = F.interpolate(
                    x.permute(0, 3, 1, 2), size=(self.height // 2, self.width // 2), mode="area"
                ).permute(0, 2, 3, 1)
            elif scale == "quarter":
                x = F.interpolate(
                    x.permute(0, 3, 1, 2), size=(self.height // 4, self.width // 4), mode="area"
                ).permute(0, 2, 3, 1)
            return x if device is None else x.to(device)

    store_hr = _MockHRStore(imgs_hr)
    enc = JSTPSensoryEncoder(feat_dim=24)
    fit_s = enc.fit_self_supervised(store_hr, steps=2, batch_size=2, seed=34, max_sensory_side=128)
    assert math.isfinite(fit_s["final_loss"])
    assert "half" in requested_scales, f"Expected tiered half fetch on 480x320, got {requested_scales}"

    encoded = enc.encode_images(store_hr, max_keypoints=96, compact=False, batch_size=2, max_sensory_side=128)
    assert len(encoded) == 2
    assert encoded[0].feat4 is not None and tuple(encoded[0].feat4.shape[1:]) == (20, 32)
    kxy = encoded[0].kpts_xy
    assert float(kxy[:, 0].min().item()) >= 0.0 and float(kxy[:, 0].max().item()) <= 480.0
    assert float(kxy[:, 1].min().item()) >= 0.0 and float(kxy[:, 1].max().item()) <= 320.0
    assert bool(((kxy[:, 0] > 240.0) & (kxy[:, 1] > 160.0)).any()), "Keypoints must map back to full (480, 320) frame"

    # Also exercise stride-2 sampling path (sh * sw > 80_000) on 640x420 with max_sensory_side=512
    imgs_s2 = F.interpolate(imgs_hr.permute(0, 3, 1, 2), size=(420, 640), mode="bilinear", align_corners=False).permute(0, 2, 3, 1)
    fit_s2 = enc.fit_self_supervised(imgs_s2, steps=1, batch_size=2, seed=34, max_sensory_side=512)
    assert math.isfinite(fit_s2["final_loss"])

    # Skewed unbounded 360 point cloud partitioning: balanced counts & tight outer halo
    g = torch.Generator().manual_seed(34)
    core_pts = torch.rand(800, 3, generator=g)
    far_pts = torch.rand(200, 3, generator=g) * 50.0 + 50.0
    pts_unb = torch.cat([core_pts, far_pts], dim=0)
    poses_c = {i: torch.eye(4, dtype=torch.float32) for i in range(8)}
    for i in range(8):
        poses_c[i][:3, 3] = -torch.tensor([0.5 + 0.1 * ((i % 3) - 1), 0.5, 0.5], dtype=torch.float32)

    blocks = partition_scene_blocks(pts_unb, poses_c, num_blocks=8, halo_ratio=0.20, min_views_per_block=2)
    assert len(blocks) == 8
    hit_counts = torch.zeros(pts_unb.size(0), dtype=torch.long)
    blk_counts: list[int] = []
    for b in blocks:
        in_b = ((pts_unb >= b.interior_min.unsqueeze(0)) & (pts_unb < b.interior_max.unsqueeze(0))).all(dim=-1)
        hit_counts += in_b.long()
        blk_counts.append(int(in_b.sum().item()))
    assert bool((hit_counts == 1).all()), "Every unbounded point must fall into exactly one interior block"
    assert min(blk_counts) >= 30 and max(blk_counts) <= 5.0 * min(blk_counts), f"Imbalanced skewed block counts: {blk_counts}"

    # Isotropic 360 unbounded scene (core around origin + outer 360 ring) should partition nearly uniformly
    core_360 = torch.randn(800, 3, generator=g) * 0.4
    ring_dir = F.normalize(torch.randn(200, 3, generator=g), dim=-1)
    ring_rad = 40.0 + 40.0 * torch.rand(200, 1, generator=g)
    pts_360 = torch.cat([core_360, ring_dir * ring_rad], dim=0)
    blocks_360 = partition_scene_blocks(pts_360, poses_c, num_blocks=8, halo_ratio=0.20, min_views_per_block=2)
    ring_cnts = [
        int(((pts_360 >= b.interior_min.unsqueeze(0)) & (pts_360 < b.interior_max.unsqueeze(0))).all(dim=-1).sum().item())
        for b in blocks_360
    ]
    assert sum(ring_cnts) == 1000 and min(ring_cnts) >= 60 and max(ring_cnts) <= 2.5 * min(ring_cnts), (
        f"Imbalanced 360 block counts: {ring_cnts}"
    )

    origin_probe = torch.tensor([0.05, 0.05, 0.05])
    high_blocks = [b for b in blocks if bool((b.interior_max > 1e8).all()) and bool((b.interior_min > 0.2).all())]
    assert len(high_blocks) >= 1
    for hb in high_blocks:
        in_halo = bool(((origin_probe >= hb.halo_min) & (origin_probe <= hb.halo_max)).all())
        assert not in_halo, f"Outer far block halo swallowed foreground core: halo_min={hb.halo_min.tolist()}"

    # Degenerate planar cloud fallback & >65,536 quantile subsample safety
    pts_flat = torch.cat(
        [
            torch.cat([torch.zeros(600, 1), torch.rand(600, 2, generator=g) * 2.0 - 1.0], dim=-1),
            torch.rand(400, 3, generator=g) * 4.0 - 2.0,
        ],
        dim=0,
    )
    blocks_deg = partition_scene_blocks(pts_flat, poses_c, num_blocks=8, halo_ratio=0.20, min_views_per_block=2)
    deg_hits = torch.zeros(pts_flat.size(0), dtype=torch.long)
    for b in blocks_deg:
        assert bool((b.interior_min < b.interior_max).all())
        deg_hits += ((pts_flat >= b.interior_min.unsqueeze(0)) & (pts_flat < b.interior_max.unsqueeze(0))).all(dim=-1).long()
    assert bool((deg_hits == 1).all())

    pts_big = torch.rand(70_000, 3, generator=g)
    blocks_big = partition_scene_blocks(pts_big, poses_c, num_blocks=8, halo_ratio=0.20, min_views_per_block=2)
    assert len(blocks_big) == 8


def _check_unbounded_scale_guard_and_needle_reg() -> None:
    import math

    torch.manual_seed(35)
    rgbs, poses, K, scene = _make_textured_orbit_scene(
        num_valid=4, width=32, height=24, include_junk=False, two_clusters=False, seed=35,
    )
    f_val = float(K[0, 0].item())
    items = [
        ImageItem(
            index=i,
            name=f"unb_{i:02d}.png",
            path="",
            rgb=rgbs[i],
            rgb_half=F.interpolate(rgbs[i].permute(2, 0, 1).unsqueeze(0), scale_factor=0.5, mode="area")[0].permute(1, 2, 0),
            rgb_quarter=F.interpolate(rgbs[i].permute(2, 0, 1).unsqueeze(0), scale_factor=0.25, mode="area")[0].permute(1, 2, 0),
            fx_init=f_val,
            fy_init=f_val,
            cx=16.0,
            cy=12.0,
            focal_source="test",
        )
        for i in range(4)
    ]
    dev = _verify_device()
    images = _to_device_image_set(items, 32, 24, dev)

    cal = SceneScaleCalibration().to(dev)
    cal.scene_center.zero_()
    cal.baseline_unit.fill_(1.0)
    cal.extent_unit.fill_(2.5)
    ext = 2.5

    cfg = get_preset_config("cpu_smoke").with_overrides(
        image_width=32,
        image_height=24,
        frustum_cull_latent=False,
        use_transient_mask=False,
        use_exposure=False,
        opacity_reset_interval=0,
        consolidation_steps=1,
        adc_interval=1,
        adc_until_step=1,
        max_gaussians=128,
        floater_neg_weight=0.0,
        rigid_flow_lock_thresh=1.5,
    )
    cons = JointConsolidator(cfg)

    # 1. Exact analytical needle regularizer test via one out-of-frustum Gaussian at y=20
    n_fg = scene["means"].size(0)
    n_tot = n_fg + 1
    means_n = torch.cat([scene["means"], torch.tensor([[0.0, 20.0, 3.0]])], dim=0)
    quats_n = torch.cat([scene["quats"], torch.tensor([[1.0, 0.0, 0.0, 0.0]])], dim=0)
    sh_n = torch.cat([scene["sh"][:, 0:1, :], torch.zeros((1, 1, 3))], dim=0)
    op_n = torch.cat([torch.full((n_fg, 1), 2.4), torch.full((1, 1), 4.0)], dim=0)
    ls_n = torch.full((n_tot, 3), math.log(0.11))

    fld = JSTPLatentGaussianField(
        means=means_n,
        quats=quats_n,
        log_scales=ls_n,
        opacity_logits=op_n,
        sh_dc=sh_n,
        num_views=4,
        init_focal=f_val,
        sh_degree=1,
        addr_dim=16,
        spec_dim=24,
        num_experts=4,
        use_sparse_delta=False,
    ).to(dev)
    with torch.no_grad():
        for vid, T_p in enumerate(poses):
            fld.set_view_pose_w2c(vid, T_p, admitted=True)

    def _eval_needle_loss(probe_scales: tuple[float, float, float]) -> tuple[float, float, Tensor]:
        with torch.no_grad():
            fld.base_log_scales.data[-1] = torch.tensor(
                [math.log(probe_scales[0]), math.log(probe_scales[1]), math.log(probe_scales[2])],
                device=dev,
                dtype=fld.base_log_scales.dtype,
            )
            eff_ls = fld.effective_attributes()[2].detach()
        loss_t, _, _, _, _, p_loss_t, _ = cons._compute_view_loss(fld, images, 0, cal, full_res=True)
        return float(loss_t.item()), float(p_loss_t.item()), eff_ls

    l_iso, p_iso, _ = _eval_needle_loss((0.10, 0.10, 0.10))
    l_8, p_8, eff_ls_8 = _eval_needle_loss((0.16, 0.02, 0.08))
    l_60, p_60, eff_ls_60 = _eval_needle_loss((0.60, 0.01, 0.01))
    assert abs(p_iso - p_60) < 1e-6 and abs(p_iso - p_8) < 1e-6
    assert float((eff_ls_8.max(dim=-1).values - eff_ls_8.min(dim=-1).values).max().item()) < math.log(12.0)
    assert abs(l_8 - l_iso) < 1e-6, f"Aspect ratio 8:1 (<12:1) should have zero penalty, delta={l_8 - l_iso}"
    expected_delta = float(
        (0.002 * F.relu((eff_ls_60.max(dim=-1).values - eff_ls_60.min(dim=-1).values) - math.log(12.0)).square().mean()).item()
    )
    assert expected_delta > 1e-5
    assert abs((l_60 - l_8) - expected_delta) < 1e-6, (
        f"Needle reg mismatch: got {l_60 - l_8:.7f}, expected {expected_delta:.7f}"
    )

    # 2. Radial unbounded ADC pruning guard check in live camera frame
    cam_cs = torch.stack([-(T[:3, :3].t() @ T[:3, 3]) for T in poses], dim=0)
    ref_center = cam_cs.mean(dim=0)
    cam_rad = float((cam_cs - ref_center.unsqueeze(0)).norm(dim=-1).median().item())
    r_ref = max(ext, cam_rad)

    near_bad_pos = torch.tensor([0.0, 0.0, -0.8], dtype=torch.float32)  # behind all cameras, within r_ref
    assert float((near_bad_pos - ref_center).norm().item()) <= r_ref
    far_pos = ref_center + torch.tensor([0.0, 0.0, -4.0 * r_ref], dtype=torch.float32)

    means_adc = torch.cat([scene["means"], near_bad_pos.unsqueeze(0), far_pos.unsqueeze(0), far_pos.unsqueeze(0)], dim=0)
    quats_adc = torch.cat([scene["quats"], torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 3)], dim=0)
    ls_fg = torch.full((n_fg, 3), math.log(0.11))
    ls_adc = torch.cat(
        [
            ls_fg,
            torch.full((1, 3), math.log(1.10 * ext)),   # near & > 0.65*ext -> prune
            torch.full((1, 3), math.log(1.60 * ext)),   # far (4*r_ref -> max 2.6*ext) -> survive
            torch.full((1, 3), math.log(6.00 * ext)),   # far & > 4.0*ext cap -> prune
        ],
        dim=0,
    )
    op_adc = torch.cat([torch.full((n_fg, 1), 2.4), torch.full((3, 1), 4.0)], dim=0)
    sh_adc = torch.cat(
        [
            scene["sh"][:, 0:1, :],
            torch.tensor([[[-11.0, 0.0, 0.0]], [[-22.0, 0.0, 0.0]], [[-33.0, 0.0, 0.0]]], dtype=torch.float32),
        ],
        dim=0,
    )
    fld_adc = JSTPLatentGaussianField(
        means=means_adc,
        quats=quats_adc,
        log_scales=ls_adc,
        opacity_logits=op_adc,
        sh_dc=sh_adc,
        num_views=4,
        init_focal=f_val,
        sh_degree=1,
        addr_dim=16,
        spec_dim=24,
        num_experts=4,
        use_sparse_delta=False,
    ).to(dev)
    with torch.no_grad():
        for vid, T_p in enumerate(poses):
            fld_adc.set_view_pose_w2c(vid, T_p, admitted=True)

    rep = cons.consolidate(fld_adc, images, cal, admitted_views=[0, 1, 2, 3], anchor_view=0)
    assert rep.adc_events >= 1
    rem_dc0 = fld_adc.base_sh_dc[:, 0, 0]
    assert not bool(((rem_dc0 + 11.0).abs() < 0.25).any()), "Bloated foreground Gaussian near center must be pruned"
    assert bool(((rem_dc0 + 22.0).abs() < 0.25).any()), "Valid far-field Gaussian must survive radial ADC guard"
    assert not bool(((rem_dc0 + 33.0).abs() < 0.25).any()), "Oversized far-field Gaussian (>4*ext) must be pruned"


def _check_streamed_ply_frustum_and_multiblock_camera_lock() -> None:
    import math
    import tempfile
    from pathlib import Path
    from ..ply_io import load_ply_frustum_subset

    torch.manual_seed(36)
    n_in, n_out = 1000, 1000
    g = torch.Generator().manual_seed(36)
    xyz_in = torch.cat(
        [
            (torch.rand(n_in, 1, generator=g) * 1.6 - 0.8),
            (torch.rand(n_in, 1, generator=g) * 1.2 - 0.6),
            (torch.rand(n_in, 1, generator=g) * 2.0 + 2.5),
        ],
        dim=-1,
    )
    xyz_behind = torch.cat(
        [
            (torch.rand(n_out // 2, 2, generator=g) * 2.0 - 1.0),
            -(torch.rand(n_out // 2, 1, generator=g) * 4.5 + 0.5),
        ],
        dim=-1,
    )
    xyz_outside = torch.cat(
        [
            (torch.rand(n_out // 2, 1, generator=g) * 10.0 + 15.0),
            (torch.rand(n_out // 2, 1, generator=g) * 2.0 - 1.0),
            (torch.rand(n_out // 2, 1, generator=g) * 2.0 + 2.0),
        ],
        dim=-1,
    )
    means = torch.cat([xyz_in, xyz_behind, xyz_outside], dim=0)
    n_tot = means.size(0)
    quats = F.normalize(torch.randn(n_tot, 4, generator=g), dim=-1)
    log_scales = torch.full((n_tot, 3), math.log(0.06))
    op_logits = torch.full((n_tot, 1), 1.8)
    sh_dc = torch.rand(n_tot, 1, 3, generator=g) * 1.5 - 0.75
    sh_rest = torch.rand(n_tot, 3, 3, generator=g) * 0.2 - 0.1

    T_w2c = torch.eye(4, dtype=torch.float32)
    K = torch.tensor([[60.0, 0.0, 32.0], [0.0, 60.0, 24.0], [0.0, 0.0, 1.0]], dtype=torch.float32)
    bg = torch.tensor([0.1, 0.12, 0.14], dtype=torch.float32)

    with tempfile.TemporaryDirectory() as tmp:
        ply_p = Path(tmp) / "scene_2k.ply"
        save_standard_ply(
            ply_p,
            {
                "means": means,
                "quats": quats,
                "log_scales": log_scales,
                "opacity_logits": op_logits,
                "sh_dc": sh_dc,
                "sh_rest": sh_rest,
            },
        )
        full_ply = load_standard_ply(ply_p, device=torch.device("cpu"))
        assert full_ply["means"].shape == (n_tot, 3)
        assert float((full_ply["means"] - means).abs().max().item()) < 1e-6

        sub = load_ply_frustum_subset(
            ply_p, T_w2c, K, 64, 48, device=torch.device("cpu"), margin=0.35, chunk_verts=250, max_gaussians=10_000,
        )
        assert sub["total_ply_gaussians"] == n_tot
        assert sub["means"].size(0) == n_in, f"Expected exact {n_in} in-frustum Gaussians, got {sub['means'].size(0)}"

        sh_full = torch.cat([full_ply["sh_dc"], full_ply["sh_rest"]], dim=1)
        sh_sub = torch.cat([sub["sh_dc"], sub["sh_rest"]], dim=1)
        out_full = render_gaussians(
            full_ply["means"], full_ply["quats"], full_ply["log_scales"], full_ply["opacity_logits"],
            sh_full, T_w2c, K, 64, 48, sh_degree=1, bg_color=bg, track_2d_grad=False,
        )
        out_sub = render_gaussians(
            sub["means"], sub["quats"], sub["log_scales"], sub["opacity_logits"],
            sh_sub, T_w2c, K, 64, 48, sh_degree=1, bg_color=bg, track_2d_grad=False,
        )
        assert float((out_full.rgb - out_sub.rgb).abs().max().item()) < 1e-5

        capped = load_ply_frustum_subset(
            ply_p, T_w2c, K, 64, 48, device=torch.device("cpu"), margin=0.35, chunk_verts=120, max_gaussians=200,
        )
        assert capped["means"].size(0) == 200 and torch.isfinite(capped["means"]).all()

    # Check freeze_cameras=True locks shared Stage-2 poses & focal while allowing Gaussians to optimize
    rgbs, poses, K_s, scene = _make_textured_orbit_scene(
        num_valid=4, width=32, height=24, include_junk=False, two_clusters=False, seed=36,
    )
    f_val = float(K_s[0, 0].item())
    items = [
        ImageItem(
            index=i,
            name=f"lock_{i:02d}.png",
            path="",
            rgb=rgbs[i],
            rgb_half=F.interpolate(rgbs[i].permute(2, 0, 1).unsqueeze(0), scale_factor=0.5, mode="area")[0].permute(1, 2, 0),
            rgb_quarter=F.interpolate(rgbs[i].permute(2, 0, 1).unsqueeze(0), scale_factor=0.25, mode="area")[0].permute(1, 2, 0),
            fx_init=f_val,
            fy_init=f_val,
            cx=16.0,
            cy=12.0,
            focal_source="test",
        )
        for i in range(4)
    ]
    dev = _verify_device()
    images = _to_device_image_set(items, 32, 24, dev)
    fld = JSTPLatentGaussianField(
        means=scene["means"],
        quats=scene["quats"],
        log_scales=torch.full((scene["means"].size(0), 3), math.log(0.11)),
        opacity_logits=torch.full((scene["means"].size(0), 1), 2.4),
        sh_dc=scene["sh"][:, 0:1, :],
        num_views=4,
        init_focal=f_val,
        sh_degree=1,
        addr_dim=16,
        spec_dim=24,
        num_experts=4,
        use_sparse_delta=False,
    ).to(dev)
    with torch.no_grad():
        for vid, T_p in enumerate(poses):
            fld.set_view_pose_w2c(vid, T_p, admitted=True)
        fld.cam_rotvec[1].add_(0.02)
        fld.cam_trans[2].add_(-0.02)

    rot_before = fld.cam_rotvec.detach().clone()
    tr_before = fld.cam_trans.detach().clone()
    f_before = fld.log_focal.detach().clone()
    means_before = fld.means.detach().clone()

    cal = SceneScaleCalibration().to(dev)
    cal.fit_from_seed(torch.zeros(4, 3, device=dev), scene["means"].to(dev))
    cfg = get_preset_config("cpu_smoke").with_overrides(
        image_width=32, image_height=24, consolidation_steps=4, adc_until_step=0, max_gaussians=128,
    )
    JointConsolidator(cfg).consolidate(
        fld, images, cal, admitted_views=[0, 1, 2, 3], anchor_view=0, freeze_cameras=True,
    )
    assert torch.equal(fld.cam_rotvec, rot_before)
    assert torch.equal(fld.cam_trans, tr_before)
    assert torch.equal(fld.log_focal, f_before)
    assert float((fld.means - means_before).abs().max().item()) > 1e-4


def _check_vectorized_ba_sim3_graph_and_large_world_partition() -> None:
    import math
    from ..aligner import partition_view_graph_into_worlds
    from ..geometry import optimize_sim3_pose_graph

    torch.manual_seed(37)
    g = torch.Generator().manual_seed(37)

    # 1. Vectorized sparse_bundle_adjustment with anchor + frozen view
    pts_gt = torch.cat(
        [
            torch.rand(36, 2, generator=g) * 1.4 - 0.7,
            torch.rand(36, 1, generator=g) * 1.5 + 3.2,
        ],
        dim=-1,
    )
    poses_gt: dict[int, Tensor] = {}
    for vid in range(6):
        rot = torch.tensor([0.04 * (vid - 2.5), -0.05 * (vid - 2.5), 0.02 * vid], dtype=torch.float32)
        tr = torch.tensor([0.35 * (vid - 2.5), 0.08 * math.sin(vid), 0.05 * vid], dtype=torch.float32)
        poses_gt[vid] = se3_exp(torch.cat([rot, tr], dim=0))

    obs_vids: list[int] = []
    obs_pidx: list[int] = []
    obs_uvs: list[Tensor] = []
    for vid, T_g in poses_gt.items():
        pc = pts_gt @ T_g[:3, :3].t() + T_g[:3, 3]
        uv = pc[:, :2] / pc[:, 2:3]
        for pi in range(pts_gt.size(0)):
            obs_vids.append(vid)
            obs_pidx.append(pi)
            obs_uvs.append(uv[pi])

    poses_noisy = {
        vid: (T if vid in (0, 1, 5) else (se3_exp(torch.randn(6, generator=g) * 0.03) @ T))
        for vid, T in poses_gt.items()
    }
    pts_noisy = pts_gt + torch.randn_like(pts_gt) * 0.05
    poses_ref, pts_ref, med_rep = sparse_bundle_adjustment(
        poses_noisy,
        pts_noisy,
        obs_vids,
        torch.tensor(obs_pidx, dtype=torch.long),
        torch.stack(obs_uvs, dim=0),
        anchor_view=0,
        scale_ref_view=1,
        frozen_views={5},
        steps=45,
    )
    assert med_rep < 0.01, f"Expected vectorized BA median reproj < 0.01, got {med_rep}"
    assert torch.equal(poses_ref[0], poses_noisy[0]) and torch.equal(poses_ref[5], poses_noisy[5])
    assert torch.isfinite(pts_ref).all()

    poses_same, pts_same, med_frozen = sparse_bundle_adjustment(
        poses_noisy,
        pts_noisy,
        obs_vids,
        torch.tensor(obs_pidx, dtype=torch.long),
        torch.stack(obs_uvs, dim=0),
        anchor_view=0,
        frozen_views={0, 1, 2, 3, 4, 5},
    )
    assert med_frozen == 0.0 and torch.equal(pts_same, pts_noisy)

    # 2. Vectorized 7-DoF Sim(3) pose graph loop closure over 8 worlds
    n_w = 8
    s_gt = [1.0]
    R_gt = [torch.eye(3, dtype=torch.float32)]
    t_gt = [torch.zeros(3, dtype=torch.float32)]
    for w in range(1, n_w):
        s_gt.append(1.0 + 0.08 * math.sin(w))
        R_gt.append(rodrigues_to_mat(torch.tensor([0.1 * w, -0.15 * w, 0.08 * w], dtype=torch.float32)))
        t_gt.append(torch.tensor([2.0 * math.cos(w), 1.5 * math.sin(w), 0.4 * w], dtype=torch.float32))

    def _rel_edge(a: int, b: int, *, drift: float = 0.0, weight: float = 1.0) -> tuple[int, int, float, Tensor, Tensor, float]:
        s_ab = (s_gt[b] / s_gt[a]) * (1.0 + drift)
        R_ab = R_gt[a].t() @ R_gt[b]
        t_ab = (R_gt[a].t() @ (t_gt[b] - t_gt[a])) / s_gt[a] + drift
        return (a, b, s_ab, R_ab, t_ab, weight)

    sim3_edges = [_rel_edge(w, w + 1, drift=0.03 if w == 3 else 0.0, weight=1.0) for w in range(n_w - 1)]
    sim3_edges.append(_rel_edge(0, n_w - 1, drift=0.0, weight=5.0))
    sim3_edges.append(_rel_edge(0, 4, drift=0.0, weight=4.0))

    opt_w = optimize_sim3_pose_graph(n_w, sim3_edges, anchor_world=0, steps=120, lr=0.04)
    assert opt_w[0][0] == 1.0 and float((opt_w[0][1] - torch.eye(3)).abs().max().item()) == 0.0
    assert float(opt_w[0][2].abs().max().item()) == 0.0
    max_s_err = max(abs(opt_w[w][0] - s_gt[w]) / s_gt[w] for w in range(n_w))
    max_t_err = max(float((opt_w[w][2] - t_gt[w]).norm().item()) for w in range(n_w))
    assert max_s_err < 0.03 and max_t_err < 0.08, f"Sim(3) loop closure error too high: s={max_s_err}, t={max_t_err}"

    # 3. O(E) partition_view_graph_into_worlds on 1,200 views
    class _BeamStub:
        def __init__(self, inliers: int):
            self.inliers = inliers

    class _EdgeStub:
        def __init__(self, inliers: int):
            self.beams = [_BeamStub(inliers)]

    n_views_big = 1200
    fake_edges: dict = {}
    for i in range(n_views_big):
        for off in (1, 2, 3):
            j = (i + off) % n_views_big
            a, b = (i, j) if i < j else (j, i)
            fake_edges[(a, b)] = _EdgeStub(60 - off * 10)

    worlds = partition_view_graph_into_worlds(n_views_big, fake_edges, world_size=48, overlap=6)
    covered_views = set()
    for wi, sub in enumerate(worlds):
        assert 6 <= len(sub) <= 48
        if wi >= 1:
            assert len(set(sub) & covered_views) >= 2, f"World {wi} lacks >=2 bridge views with covered set"
        covered_views.update(sub)
    assert covered_views == set(range(n_views_big))


def _check_hardware_auto_profile_batched_render_and_trackbank_equiv() -> None:
    import math
    from PIL import Image
    from ..aligner import TrackBank, _Track
    from ..data import StreamingImageStore, load_image_set
    from ..hardware import compute_auto_profile, format_profile_summary, make_adam
    from ..renderer import (
        photometric_loss,
        photometric_loss_batch,
        render_gaussians_batch,
        ssim_score,
        ssim_score_batch,
    )
    from ..sensory import match_pairs_batch_gpu

    torch.manual_seed(38)
    cpu_cfg = get_preset_config("full")
    p_cpu = compute_auto_profile(torch.device("cpu"), cfg=cpu_cfg, num_views=185, width=800, height=534, has_gsplat=False)
    assert p_cpu.device_type == "cpu" and not p_cpu.use_tf32 and not p_cpu.use_amp and not p_cpu.use_fused_adam
    assert p_cpu.consolidate_cam_batch == 1 and p_cpu.gpu_image_cache_mb == 0
    assert "CPU" in format_profile_summary(p_cpu)

    p_t4 = compute_auto_profile(
        torch.device("cpu"), cfg=cpu_cfg, num_views=185, width=800, height=534, has_gsplat=True,
        _override_hw={"device_type": "cuda", "gpu_name": "Tesla T4", "vram_gb": 14.56, "sm_count": 40, "cc_major": 7, "cc_minor": 5, "cpu_count": 2},
    )
    p_3090 = compute_auto_profile(
        torch.device("cpu"), cfg=cpu_cfg, num_views=185, width=800, height=534, has_gsplat=True,
        _override_hw={"device_type": "cuda", "gpu_name": "RTX 3090", "vram_gb": 24.0, "sm_count": 82, "cc_major": 8, "cc_minor": 6, "cpu_count": 16},
    )
    p_a100 = compute_auto_profile(
        torch.device("cpu"), cfg=cpu_cfg, num_views=185, width=800, height=534, has_gsplat=True,
        _override_hw={"device_type": "cuda", "gpu_name": "A100", "vram_gb": 39.49, "sm_count": 108, "cc_major": 8, "cc_minor": 0, "cpu_count": 12},
    )
    p_h100 = compute_auto_profile(
        torch.device("cpu"), cfg=cpu_cfg, num_views=185, width=800, height=534, has_gsplat=True,
        _override_hw={"device_type": "cuda", "gpu_name": "H100", "vram_gb": 80.0, "sm_count": 132, "cc_major": 9, "cc_minor": 0, "cpu_count": 24},
    )
    p_4k = compute_auto_profile(
        torch.device("cpu"), cfg=cpu_cfg, num_views=185, width=3840, height=2160, has_gsplat=True,
        _override_hw={"device_type": "cuda", "gpu_name": "Tesla T4", "vram_gb": 14.56, "sm_count": 40, "cc_major": 7, "cc_minor": 5, "cpu_count": 2},
    )
    assert (not p_t4.use_tf32) and p_t4.amp_dtype == torch.float16
    assert p_3090.use_tf32 and p_a100.use_tf32 and p_h100.use_tf32
    assert p_a100.amp_dtype == torch.bfloat16 and p_h100.amp_dtype == torch.bfloat16
    assert p_h100.consolidate_cam_batch >= p_a100.consolidate_cam_batch >= p_3090.consolidate_cam_batch >= p_t4.consolidate_cam_batch >= 2
    assert p_t4.consolidate_cam_batch >= p_4k.consolidate_cam_batch >= 2
    assert p_h100.gpu_image_cache_mb >= p_a100.gpu_image_cache_mb > p_3090.gpu_image_cache_mb >= p_t4.gpu_image_cache_mb > 0

    # Multi-view batched rendering + SSIM + gradient equivalence against single-view
    rgbs, poses, K_s, scene = _make_textured_orbit_scene(num_valid=4, width=32, height=24, include_junk=False, seed=38)
    rgb_t = torch.stack(rgbs[:4], dim=0)
    fld = JSTPLatentGaussianField(
        means=scene["means"].clone(),
        quats=scene["quats"].clone(),
        log_scales=torch.full((scene["means"].size(0), 3), math.log(0.11)),
        opacity_logits=torch.full((scene["means"].size(0), 1), 1.8),
        sh_dc=scene["sh"][:, 0:1, :].clone(),
        num_views=4,
        init_focal=float(K_s[0, 0].item()),
        sh_degree=1,
        addr_dim=16,
        spec_dim=24,
        num_experts=4,
    )
    with torch.no_grad():
        for vi in range(4):
            fld.set_view_pose_w2c(vi, poses[vi], admitted=True)
            fld.exp_gain[vi].fill_(0.95 + 0.03 * vi)
            fld.exp_bias[vi].fill_(0.02 * (vi - 1.5))

    m, q, ls, op, sh, _, _ = fld.effective_attributes()
    m_b = m.detach().clone().requires_grad_(True)
    T_batch = fld.view_poses_w2c_batch([0, 1, 2])
    bg_b = rgb_t[:3].mean(dim=(1, 2))
    out_b = render_gaussians_batch(
        m_b, q.detach(), ls.detach(), op.detach(), sh.detach(),
        T_batch, K_s, 32, 24, sh_degree=1, bg_color=bg_b, track_2d_grad=True, backend="torch_tile",
    )
    assert out_b.rgb.shape == (3, 24, 32, 3) and out_b.means2d.shape == (3, m.size(0), 2)
    loss_b = photometric_loss_batch(out_b.rgb, rgb_t[:3], reduction="mean")
    loss_b.backward()
    assert out_b.means2d.grad is not None and out_b.means2d.grad.shape == (3, m.size(0), 2)

    m_s = m.detach().clone().requires_grad_(True)
    singles = [
        render_gaussians(
            m_s, q.detach(), ls.detach(), op.detach(), sh.detach(),
            fld.view_pose_w2c(i), K_s, 32, 24, sh_degree=1, bg_color=bg_b[i], track_2d_grad=True, backend="torch_tile",
        )
        for i in range(3)
    ]
    single_rgb = torch.stack([o.rgb for o in singles], dim=0)
    assert float((out_b.rgb.detach() - single_rgb.detach()).abs().max().item()) < 1e-5
    loss_s = torch.stack([photometric_loss(singles[i].rgb, rgb_t[i]) for i in range(3)]).mean()
    loss_s.backward()
    assert float((m_b.grad - m_s.grad).abs().max().item()) < 1e-4

    ss_b = ssim_score_batch(out_b.rgb.detach(), rgb_t[:3])
    ss_s = torch.stack([ssim_score(singles[i].rgb.detach(), rgb_t[i]) for i in range(3)], dim=0)
    assert float((ss_b - ss_s).abs().max().item()) < 1e-6

    # Batched exposure, transient masks, and union frustum culling
    exp_b = fld.apply_views_exposure(out_b.rgb.detach(), [0, 1, 2])
    exp_s = torch.stack([fld.apply_view_exposure(singles[i].rgb.detach(), i) for i in range(3)], dim=0)
    assert float((exp_b - exp_s).abs().max().item()) < 1e-6
    vm_b = fld.views_valid_map([0, 1, 2], 24, 32)
    vm_s = torch.stack([fld.view_valid_map(i, 24, 32) for i in range(3)], dim=0)
    assert vm_b is not None and float((vm_b - vm_s).abs().max().item()) < 1e-6

    union_idx, _, _, _, _, _, _, _, _ = fld.effective_attributes_for_views(T_batch, K_s, 32, 24)
    union_set = set(union_idx.tolist())
    for i in range(3):
        si, *_ = fld.effective_attributes_for_view(T_batch[i], K_s, 32, 24)
        assert set(si.tolist()).issubset(union_set)

    # Batched encoder & match_pairs_batch_gpu vs single match_pair_reciprocal
    enc = JSTPSensoryEncoder(feat_dim=32)
    evs_fp32 = enc.encode_images(rgb_t, max_keypoints=128, compact=False, batch_size=2)
    evs_compact = enc.encode_images(rgb_t, max_keypoints=128, compact=True, batch_size=2)
    pairs = [(0, 1), (1, 2), (2, 3), (0, 2)]
    m_batch = match_pairs_batch_gpu(evs_fp32, pairs, 32, 24, dev=torch.device("cpu"), max_matches=64, batch_size=2)
    m_batch_c = match_pairs_batch_gpu(evs_compact, pairs, 32, 24, dev=torch.device("cpu"), max_matches=64, batch_size=2)
    for pr in pairs:
        pa1, pb1, _ = match_pair_reciprocal(evs_fp32[pr[0]], evs_fp32[pr[1]], 32, 24, max_matches=64)
        if len(pa1) > 0:
            pa2, pb2, _ = m_batch[pr]
            assert pa2.size(0) == pa1.size(0) and float((pa2 - pa1).abs().max().item()) < 1e-4
            assert float((pb2 - pb1).abs().max().item()) < 1e-4
            assert pr in m_batch_c and m_batch_c[pr][0].size(0) > 0

    # TrackBank get_ba_tensors, cache invalidation on update_xyz_batch, and StreamingImageStore prefetch
    tb = TrackBank()
    t0 = tb.add_track(_Track(xyz=torch.tensor([0.1, 0.2, 3.0]), feat=F.normalize(torch.ones(8), dim=0), obs={0: torch.tensor([10.0, 12.0]), 1: torch.tensor([11.0, 12.0])}))
    _ = tb.add_track(_Track(xyz=torch.tensor([-0.2, 0.1, 3.2]), feat=F.normalize(torch.ones(8), dim=0), obs={0: torch.tensor([14.0, 10.0]), 2: torch.tensor([15.0, 10.0])}))
    _ = tb.add_track(_Track(xyz=torch.tensor([0.3, -0.1, 2.9]), feat=F.normalize(torch.ones(8), dim=0), obs={1: torch.tensor([18.0, 11.0]), 2: torch.tensor([19.0, 11.0])}))
    _ = tb.add_track(_Track(xyz=torch.tensor([0.0, 0.3, 3.1]), feat=F.normalize(torch.ones(8), dim=0), obs={0: torch.tensor([20.0, 14.0]), 1: torch.tensor([21.0, 14.0])}))
    tb.add_observation(t0, 2, torch.tensor([12.0, 12.0]))
    _, _, xyz_before = tb.get_view_obs(0, torch.device("cpu"))
    assert xyz_before is not None
    tb.update_xyz_batch([t0], torch.tensor([[0.9, 0.8, 4.0]]))
    _, _, xyz_after = tb.get_view_obs(0, torch.device("cpu"))
    assert float((xyz_after[0] - torch.tensor([0.9, 0.8, 4.0])).abs().max().item()) < 1e-6
    tids_ba, pts_ba, vids_ba, vloc_ba, pt_idx_ba, px_ba = tb.get_ba_tensors({0, 1, 2}, torch.device("cpu"))
    assert len(tids_ba) == 4 and pts_ba is not None and len(vids_ba) == 9 and px_ba is not None

    with tempfile.TemporaryDirectory() as tmpdir:
        for i in range(4):
            arr = (rgbs[i].clamp(0.0, 1.0).numpy() * 255.0).round().astype("uint8")
            Image.fromarray(arr).save(Path(tmpdir) / f"img_{i:02d}.png")
        st = load_image_set(tmpdir, width=32, height=24, streaming=True, cache_ram_mb=16)
        assert isinstance(st, StreamingImageStore)
        st.prefetch_indices([0, 1, 2, 3], max_workers=4)
        b_rgb = st.sample_rgb_batch([0, 1, 2, 3], "full", torch.device("cpu"))
        assert b_rgb.shape == (4, 24, 32, 3)

    # Multi-view JointConsolidator step with consolidate_batch_views=2
    dev_v = _verify_device()
    cal = SceneScaleCalibration().to(dev_v)
    cal.fit_from_seed(torch.zeros(4, 3, device=dev_v), scene["means"].to(dev_v))
    fld = fld.to(dev_v)
    items = [
        ImageItem(
            index=i,
            name=f"bv_{i:02d}.png",
            path="",
            rgb=rgbs[i],
            rgb_half=F.interpolate(rgbs[i].permute(2, 0, 1).unsqueeze(0), scale_factor=0.5, mode="area")[0].permute(1, 2, 0),
            rgb_quarter=F.interpolate(rgbs[i].permute(2, 0, 1).unsqueeze(0), scale_factor=0.25, mode="area")[0].permute(1, 2, 0),
            fx_init=float(K_s[0, 0].item()),
            fy_init=float(K_s[0, 0].item()),
            cx=16.0,
            cy=12.0,
            focal_source="test",
        )
        for i in range(4)
    ]
    img_set = _to_device_image_set(items, 32, 24, dev_v)
    cfg_bv = get_preset_config("cpu_smoke").with_overrides(
        image_width=32,
        image_height=24,
        consolidation_steps=6,
        adc_until_step=4,
        adc_interval=3,
        max_gaussians=128,
        consolidate_batch_views=2,
        auto_gpu_saturate=False,
    )
    opt_chk = make_adam([fld.means], lr=1e-3, use_fused=False)
    assert opt_chk is not None
    c_rep = JointConsolidator(cfg_bv).consolidate(
        fld, img_set, cal, admitted_views=[0, 1, 2, 3], anchor_view=0, freeze_cameras=False
    )
    assert c_rep.batch_views == 2 and torch.isfinite(fld.means).all() and c_rep.train_psnr > 5.0

    # Regression check: damp_effective_opacity clears shared/sparse offsets and keeps opacity above gsplat 1/255 cliff
    with torch.no_grad():
        fld.write_V.data[:, 3].fill_(-5.0)
        if fld.use_sparse_delta and fld.delta_attr.numel() > 0:
            fld.delta_attr.data[:, 3].fill_(-5.0)
        fld.base_opacity_logits.data.fill_(-4.0)
    fld.damp_effective_opacity(max_logit=-1.6, min_logit=-3.0)
    with torch.no_grad():
        _, _, _, op_log_after, _, _, _ = fld.effective_attributes()
        op_eff = torch.sigmoid(op_log_after.reshape(-1))
    assert float(op_eff.min().item()) >= 0.04 and float(op_eff.max().item()) <= 0.20


def _check_focal_ba_opacity_guard_and_batched_heldout() -> None:
    # 1. Pure-PyTorch focal self-calibration inside sparse_bundle_adjustment on 12-view 360 orbit
    torch.manual_seed(39)
    dev = torch.device("cpu")
    w_img, h_img = 64, 48
    f_true = 0.75 * float(w_img)  # 48.0 px (wide-angle)
    f_init = 1.35 * f_true        # perturbed initial guess (64.8 px)

    pts_world = (torch.rand((48, 3), dtype=torch.float32) - 0.5) * 1.4
    pts_world[:, 2] += 0.0
    poses_true: dict[int, Tensor] = {}
    poses_noisy: dict[int, Tensor] = {}
    up = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32)
    obs_vids: list[int] = []
    obs_pidx: list[int] = []
    obs_uv_norm: list[Tensor] = []

    for vi in range(12):
        ang = 2.0 * math.pi * float(vi) / 12.0
        cam_c = torch.tensor([2.6 * math.cos(ang), 0.25 * math.sin(2.0 * ang), 2.6 * math.sin(ang)], dtype=torch.float32)
        z_ax = F.normalize(-cam_c, dim=0)
        x_ax = F.normalize(torch.linalg.cross(up, z_ax), dim=0)
        y_ax = torch.linalg.cross(z_ax, x_ax)
        R = torch.stack((x_ax, y_ax, z_ax), dim=0)
        t = -(R @ cam_c)
        Tw = torch.eye(4, dtype=torch.float32)
        Tw[:3, :3] = R
        Tw[:3, 3] = t
        poses_true[vi] = Tw
        if vi in (0, 1):
            poses_noisy[vi] = Tw.clone()
        else:
            dxi = torch.randn(6) * torch.tensor([0.02, 0.02, 0.02, 0.03, 0.03, 0.03])
            poses_noisy[vi] = se3_exp(dxi) @ Tw

        p_cam = (pts_world @ R.t()) + t.unsqueeze(0)
        valid = p_cam[:, 2] > 0.3
        for pi in valid.nonzero(as_tuple=False).squeeze(-1).tolist():
            # Project using true focal -> pixels -> normalize by perturbed f_init!
            u_px = f_true * (p_cam[pi, 0] / p_cam[pi, 2]) + 0.5 * w_img
            v_px = f_true * (p_cam[pi, 1] / p_cam[pi, 2]) + 0.5 * h_img
            obs_vids.append(vi)
            obs_pidx.append(pi)
            obs_uv_norm.append(torch.stack(((u_px - 0.5 * w_img) / f_init, (v_px - 0.5 * h_img) / f_init)))

    pts_init = pts_world + 0.03 * torch.randn_like(pts_world)
    obs_pidx_t = torch.tensor(obs_pidx, dtype=torch.long)
    obs_uv_t = torch.stack(obs_uv_norm, dim=0)
    f_out: list[float] = []
    poses_ref, pts_ref, med_after = sparse_bundle_adjustment(
        poses_noisy,
        pts_init,
        obs_vids,
        obs_pidx_t,
        obs_uv_t,
        anchor_view=0,
        scale_ref_view=1,
        steps=75,
        lr_pose=0.015,
        lr_pts=0.02,
        lr_focal=0.018,
        optimize_focal=True,
        focal_scale_out=f_out,
    )
    assert len(f_out) == 1
    assert f_out[0] < 0.90, f"Expected focal scale < 0.90 toward {f_true/f_init:.3f}, got {f_out[0]:.4f}"
    assert med_after < 0.03, f"Expected median reproj < 0.03, got {med_after:.5f}"

    # 2. Gentle opacity damping stays strictly above 1/255 cull cliff
    dev_v = _verify_device()
    rgbs_s, poses_s, K_s, scene_s = _make_textured_orbit_scene(
        num_valid=6, width=32, height=24, include_junk=False, seed=39
    )
    cal = SceneScaleCalibration().to(dev_v)
    cal.fit_from_seed(torch.zeros(6, 3, device=dev_v), scene_s["means"].to(dev_v))
    fld = JSTPLatentGaussianField(
        means=scene_s["means"].clone(),
        quats=scene_s["quats"].clone(),
        log_scales=torch.full((scene_s["means"].size(0), 3), math.log(0.11), dtype=torch.float32),
        opacity_logits=torch.full((scene_s["means"].size(0), 1), -3.5, dtype=torch.float32),
        sh_dc=scene_s["sh"][:, 0:1, :].clone(),
        num_views=6,
        init_focal=float(K_s[0, 0].item()),
        sh_degree=1,
        addr_dim=16,
        spec_dim=24,
        num_experts=4,
        seed=39,
    ).to(dev_v)
    with torch.no_grad():
        fld.write_V.data[:, 3].fill_(-4.0)
        if fld.use_sparse_delta and fld.delta_attr.numel() > 0:
            fld.delta_attr.data[:, 3].fill_(-4.0)
    fld.damp_effective_opacity(max_logit=-1.2, min_logit=-2.6)
    with torch.no_grad():
        _, _, _, op_l, _, _, _ = fld.effective_attributes()
        op_vals = torch.sigmoid(op_l.reshape(-1))
    assert float(op_vals.min().item()) > (1.0 / 255.0) * 10.0

    # 3. Held-out batched pose alignment returns heldout_psnr_pose_aligned >= heldout_psnr
    for vi in range(6):
        fld.set_view_pose_w2c(vi, poses_s[vi], admitted=True)
    items = [
        ImageItem(
            index=i,
            name=f"v{i}.png",
            path="",
            rgb=rgbs_s[i],
            rgb_half=F.interpolate(rgbs_s[i].permute(2, 0, 1).unsqueeze(0), size=(12, 16), mode="area")[0].permute(1, 2, 0),
            rgb_quarter=F.interpolate(rgbs_s[i].permute(2, 0, 1).unsqueeze(0), size=(6, 8), mode="area")[0].permute(1, 2, 0),
            fx_init=float(K_s[0, 0].item()),
            fy_init=float(K_s[0, 0].item()),
            cx=16.0,
            cy=12.0,
            focal_source="test",
        )
        for i in range(6)
    ]
    img_set = _to_device_image_set(items, 32, 24, dev_v)
    cfg_h = get_preset_config("cpu_smoke").with_overrides(
        image_width=32,
        image_height=24,
        consolidation_steps=8,
        adc_until_step=4,
        adc_interval=4,
        opacity_reset_interval=4,
        holdout_every=3,
        max_gaussians=128,
        consolidate_batch_views=2,
        auto_gpu_saturate=False,
    )
    rep = JointConsolidator(cfg_h).consolidate(
        fld, img_set, cal, admitted_views=[0, 1, 2, 3, 4, 5], anchor_view=0, freeze_cameras=False
    )
    assert rep.heldout_psnr is not None and rep.heldout_psnr_pose_aligned is not None
    assert rep.heldout_psnr_pose_aligned >= rep.heldout_psnr


def _check_builtin_diagnostics_summary() -> None:
    import json
    from PIL import Image
    from ..diagnostics import run_diagnostics
    from ..ply_io import save_transforms_json

    dev_v = _verify_device()
    rgbs_d, poses_d, K_d, scene_d = _make_textured_orbit_scene(
        num_valid=6, width=32, height=24, include_junk=False, seed=40
    )
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        img_dir = root / "images"
        run_dir = root / "run"
        img_dir.mkdir(parents=True, exist_ok=True)
        run_dir.mkdir(parents=True, exist_ok=True)
        names = []
        for i, rgb in enumerate(rgbs_d):
            name = f"img_{i:02d}.png"
            names.append(name)
            arr = (rgb.clamp(0.0, 1.0).numpy() * 255.0).round().astype("uint8")
            Image.fromarray(arr).save(img_dir / name)

        baked = {
            "means": scene_d["means"],
            "quats": scene_d["quats"],
            "log_scales": torch.full((scene_d["means"].size(0), 3), math.log(0.11)),
            "opacity_logits": torch.full((scene_d["means"].size(0), 1), 1.6),
            "sh_dc": scene_d["sh"][:, 0:1, :],
            "sh_rest": scene_d["sh"][:, 1:, :],
        }
        save_standard_ply(run_dir / "scene.ply", baked)
        save_transforms_json(run_dir / "transforms.json", poses_d, K_d, names, [True] * 6, 32, 24)
        rep_stub = {
            "elapsed_seconds": 1.2,
            "resolution": [32, 24],
            "focal_px_initial": float(K_d[0, 0].item()),
            "focal_px_final": float(K_d[0, 0].item()),
            "focal_source": "synthetic",
            "config": {"holdout_every": 3, "max_images": 0},
            "alignment": {"admitted_views": [0, 1, 2, 3, 4, 5]},
            "consolidation": {
                "mean_alpha": 0.95,
                "peak_vram_mb": 0.0,
                "backend_used": "gsplat" if dev_v.type == "cuda" else "torch_tile",
                "batch_views": 2,
            },
            "gpu_utilization": {"gpu_util_mean_pct": 50.0},
        }
        (run_dir / "report.json").write_text(json.dumps(rep_stub), encoding="utf-8")

        diag = run_diagnostics(run_dir, img_dir, device=str(dev_v), holdout_every=3)
        assert (run_dir / "diagnostics.json").is_file()
        for key in (
            "pose_and_focal_health",
            "gaussian_distribution_health",
            "heldout_attribution",
            "hardware_efficiency",
        ):
            assert key in diag
        gh = diag["gaussian_distribution_health"]
        assert gh["all_finite"] is True and math.isfinite(gh["opacity_p50"])
        ha = diag["heldout_attribution"]
        assert ha["evaluated"] is True
        assert math.isfinite(ha["mean_raw_psnr"]) and ha["mean_aligned_psnr"] >= ha["mean_raw_psnr"] - 0.5


def _check_colmap_bin_parser_and_eval_poses() -> None:
    import json
    import numpy as np
    from PIL import Image
    from ..ply_io import save_transforms_json
    from ..pose_eval import (
        ColmapCamera,
        ColmapImage,
        _qvec_to_rotmat,
        _rotmat_to_qvec,
        _write_colmap_sparse_bin,
        eval_poses,
        load_colmap_sparse,
    )

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        sp_dir = root / "ref" / "sparse" / "0"
        f_ref = 500.0
        w_ref, h_ref = 800, 534
        k1_ref = -0.05
        cam = ColmapCamera(
            camera_id=1,
            model="SIMPLE_RADIAL",
            width=w_ref,
            height=h_ref,
            fx=f_ref,
            fy=f_ref,
            cx=400.0,
            cy=267.0,
            k1=k1_ref,
            k2=0.0,
            params=(f_ref, 400.0, 267.0, k1_ref),
        )

        # Build 16-view 360 orbit in world coordinates
        ref_imgs = []
        poses_ref_w2c = []
        names = []
        for i in range(16):
            ang = 2.0 * math.pi * float(i) / 16.0
            C = np.array([3.5 * math.cos(ang), 0.3 * math.sin(2.0 * ang), 3.5 * math.sin(ang)], dtype=np.float64)
            z_ax = -C / np.linalg.norm(C)
            up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
            x_ax = np.cross(up, z_ax)
            x_ax /= np.linalg.norm(x_ax)
            y_ax = np.cross(z_ax, x_ax)
            R_c2w = np.stack([x_ax, y_ax, z_ax], axis=1)
            R_w2c = R_c2w.T
            t_w2c = -(R_w2c @ C)
            qw, qx, qy, qz = _rotmat_to_qvec(R_w2c)
            R_rt = _qvec_to_rotmat(qw, qx, qy, qz)
            assert float(np.max(np.abs(R_rt - R_w2c))) < 1e-10
            nm = f"DSC_{i:04d}.JPG"
            names.append(nm)
            poses_ref_w2c.append(
                torch.tensor(
                    [
                        [R_w2c[0, 0], R_w2c[0, 1], R_w2c[0, 2], t_w2c[0]],
                        [R_w2c[1, 0], R_w2c[1, 1], R_w2c[1, 2], t_w2c[1]],
                        [R_w2c[2, 0], R_w2c[2, 1], R_w2c[2, 2], t_w2c[2]],
                        [0.0, 0.0, 0.0, 1.0],
                    ],
                    dtype=torch.float32,
                )
            )
            ref_imgs.append(
                ColmapImage(
                    image_id=i + 1,
                    camera_id=1,
                    name=nm,
                    R_w2c=R_w2c,
                    t_w2c=t_w2c,
                    R_c2w=R_c2w,
                    C_world=C,
                )
            )

        _write_colmap_sparse_bin(sp_dir, [cam], ref_imgs)
        cams_read, imgs_read = load_colmap_sparse(sp_dir)
        assert len(cams_read) == 1 and cams_read[1].model == "SIMPLE_RADIAL" and abs(cams_read[1].k1 - k1_ref) < 1e-8
        assert len(imgs_read) == 16

        # 1. Exact 7-DoF Sim(3) gauge transformation with zero noise
        from ..spatial import apply_sim3_to_pose_w2c
        from ..geometry import rodrigues_to_mat

        s_g = 2.75
        R_g = rodrigues_to_mat(torch.tensor([0.35, -0.60, 0.25], dtype=torch.float32))
        t_g = torch.tensor([1.8, -2.4, 0.9], dtype=torch.float32)
        poses_sim = [apply_sim3_to_pose_w2c(T, s_g, R_g, t_g) for T in poses_ref_w2c]
        K_exact = torch.tensor([[f_ref, 0.0, 400.0], [0.0, f_ref, 267.0], [0.0, 0.0, 1.0]], dtype=torch.float32)
        tf_exact = root / "run_exact" / "transforms.json"
        save_transforms_json(tf_exact, poses_sim, K_exact, names, [True] * 16, w_ref, h_ref)

        ev_exact = eval_poses(tf_exact, sp_dir)
        assert ev_exact["num_matched"] == 16
        assert ev_exact["rot_err_deg_max"] < 0.05, f"Expected <0.05 deg, got {ev_exact['rot_err_deg_max']}"
        assert ev_exact["ate_pct_max"] < 0.05
        assert ev_exact["rra_1deg"] == 100.0 and ev_exact["rta_1deg"] == 100.0
        assert ev_exact["abs_focal_rel_err_pct"] < 1e-3
        assert (root / "run_exact" / "pose_eval.json").is_file()
        assert (root / "run_exact" / "pose_comparison.png").is_file()
        with Image.open(root / "run_exact" / "pose_comparison.png") as pim:
            assert pim.size == (1800, 920)

        # 2. Known +10% focal bias and 2.0 deg rotation perturbation on 4 views (also test scaled width)
        poses_pert = list(poses_sim)
        dR_2deg = se3_exp(torch.tensor([math.radians(2.0), 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32))
        for k_v in (2, 5, 9, 13):
            poses_pert[k_v] = dR_2deg @ poses_pert[k_v]
        K_bias = torch.tensor(
            [[1.10 * (f_ref * 0.5), 0.0, 200.0], [0.0, 1.10 * (f_ref * 0.5), 133.5], [0.0, 0.0, 1.0]],
            dtype=torch.float32,
        )
        tf_pert = root / "run_pert" / "transforms.json"
        save_transforms_json(tf_pert, poses_pert, K_bias, names, [True] * 16, w_ref // 2, h_ref // 2)
        ev_pert = eval_poses(tf_pert, sp_dir)
        assert abs(ev_pert["focal_rel_err_pct"] - 10.0) < 0.05
        assert abs(ev_pert["rot_err_deg_max"] - 2.0) < 0.05
        assert ev_pert["rot_err_deg_median"] < 0.05


def _check_rootsift_subpixel_and_lm_schur_ba() -> None:
    from ..aligner.ba_lm import lm_bundle_adjustment, lm_compute_analytical_jacobians
    from ..aligner.matching import (
        estimate_fundamental_ransac,
        extract_rootsift_keypoints_batch,
        match_rootsift_pairs_gpu,
    )
    from ..geometry import rotation_angle_deg, se3_from_rt

    dev = _verify_device()
    torch.manual_seed(42)

    # 1. Analytical Jacobian finite-difference check in float64 (pose, 3D point, log_focal, k1, k2)
    m_fd = 6
    R_fd = rodrigues_to_mat(torch.tensor([[0.15, -0.22, 0.08]], dtype=torch.float64)).expand(m_fd, 3, 3).contiguous()
    t_fd = torch.tensor([[0.25, -0.18, 2.4]], dtype=torch.float64).expand(m_fd, 3).contiguous()
    X_fd = (torch.rand((m_fd, 3), dtype=torch.float64) - 0.5) * 1.2 + torch.tensor([0.1, -0.1, 1.5], dtype=torch.float64)
    uv_obs_fd = torch.randn((m_fd, 2), dtype=torch.float64) * 0.1
    alpha_fd = torch.tensor(0.14, dtype=torch.float64)
    k1_fd = torch.tensor(-0.12, dtype=torch.float64)
    k2_fd = torch.tensor(0.04, dtype=torch.float64)

    res0, J_c, J_p, _, J_intr, _ = lm_compute_analytical_jacobians(
        R_fd,
        t_fd,
        X_fd,
        uv_obs_fd,
        torch.exp(alpha_fd),
        k1_fd,
        k2_fd,
        optimize_focal=True,
        optimize_distortion=True,
    )
    assert J_intr is not None and J_intr.shape == (m_fd, 2, 3)
    eps = 1e-6

    for c_dim in range(6):
        dxi = torch.zeros(6, dtype=torch.float64)
        dxi[c_dim] = eps
        Tp = se3_exp(dxi) @ se3_from_rt(R_fd[0], t_fd[0])
        Tm = se3_exp(-dxi) @ se3_from_rt(R_fd[0], t_fd[0])
        rp = lm_compute_analytical_jacobians(
            Tp[:3, :3].unsqueeze(0).expand(m_fd, 3, 3),
            Tp[:3, 3].unsqueeze(0).expand(m_fd, 3),
            X_fd,
            uv_obs_fd,
            torch.exp(alpha_fd),
            k1_fd,
            k2_fd,
        )[0]
        rm = lm_compute_analytical_jacobians(
            Tm[:3, :3].unsqueeze(0).expand(m_fd, 3, 3),
            Tm[:3, 3].unsqueeze(0).expand(m_fd, 3),
            X_fd,
            uv_obs_fd,
            torch.exp(alpha_fd),
            k1_fd,
            k2_fd,
        )[0]
        fd_c = (rp - rm) / (2.0 * eps)
        err_c = float((fd_c - J_c[:, :, c_dim]).abs().max().item())
        assert err_c < 1e-6, f"J_c dim {c_dim} FD mismatch: {err_c}"

    for p_dim in range(3):
        dX = torch.zeros_like(X_fd)
        dX[:, p_dim] = eps
        rp = lm_compute_analytical_jacobians(R_fd, t_fd, X_fd + dX, uv_obs_fd, torch.exp(alpha_fd), k1_fd, k2_fd)[0]
        rm = lm_compute_analytical_jacobians(R_fd, t_fd, X_fd - dX, uv_obs_fd, torch.exp(alpha_fd), k1_fd, k2_fd)[0]
        fd_p = (rp - rm) / (2.0 * eps)
        err_p = float((fd_p - J_p[:, :, p_dim]).abs().max().item())
        assert err_p < 1e-6, f"J_p dim {p_dim} FD mismatch: {err_p}"

    rp_f = lm_compute_analytical_jacobians(R_fd, t_fd, X_fd, uv_obs_fd, torch.exp(alpha_fd + eps), k1_fd, k2_fd)[0]
    rm_f = lm_compute_analytical_jacobians(R_fd, t_fd, X_fd, uv_obs_fd, torch.exp(alpha_fd - eps), k1_fd, k2_fd)[0]
    assert float(((rp_f - rm_f) / (2.0 * eps) - J_intr[:, :, 0]).abs().max().item()) < 1e-6
    rp_k1 = lm_compute_analytical_jacobians(R_fd, t_fd, X_fd, uv_obs_fd, torch.exp(alpha_fd), k1_fd + eps, k2_fd)[0]
    rm_k1 = lm_compute_analytical_jacobians(R_fd, t_fd, X_fd, uv_obs_fd, torch.exp(alpha_fd), k1_fd - eps, k2_fd)[0]
    assert float(((rp_k1 - rm_k1) / (2.0 * eps) - J_intr[:, :, 1]).abs().max().item()) < 1e-6
    rp_k2 = lm_compute_analytical_jacobians(R_fd, t_fd, X_fd, uv_obs_fd, torch.exp(alpha_fd), k1_fd, k2_fd + eps)[0]
    rm_k2 = lm_compute_analytical_jacobians(R_fd, t_fd, X_fd, uv_obs_fd, torch.exp(alpha_fd), k1_fd, k2_fd - eps)[0]
    assert float(((rp_k2 - rm_k2) / (2.0 * eps) - J_intr[:, :, 2]).abs().max().item()) < 1e-6

    # 2. LM + Schur BA with +40% wrong initial focal & 10% gross outliers on 16-view 360 orbit
    g = torch.Generator(device="cpu").manual_seed(420)
    f_true = 480.0
    f_init = 1.40 * f_true
    pts_gt = (torch.rand((80, 3), generator=g, dtype=torch.float32) - 0.5) * 1.6
    poses_gt: dict[int, Tensor] = {}
    poses_init: dict[int, Tensor] = {}
    up = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32)
    obs_vids: list[int] = []
    obs_pidx: list[int] = []
    obs_uvs: list[Tensor] = []

    for vi in range(16):
        ang = 2.0 * math.pi * float(vi) / 16.0
        cam_c = torch.tensor([3.0 * math.cos(ang), 0.3 * math.sin(2.0 * ang), 3.0 * math.sin(ang)], dtype=torch.float32)
        z_ax = F.normalize(-cam_c, dim=0)
        x_ax = F.normalize(torch.linalg.cross(up, z_ax), dim=0)
        y_ax = torch.linalg.cross(z_ax, x_ax)
        R = torch.stack((x_ax, y_ax, z_ax), dim=0)
        Tw = se3_from_rt(R, -(R @ cam_c))
        poses_gt[vi] = Tw.to(dev)
        if vi in (0, 1):
            poses_init[vi] = Tw.clone().to(dev)
        else:
            dxi_n = torch.randn(6, generator=g) * torch.tensor([0.04, 0.04, 0.04, 0.05, 0.05, 0.05])
            poses_init[vi] = (se3_exp(dxi_n) @ Tw).to(dev)
        pc = (pts_gt @ R.t()) + (-(R @ cam_c)).unsqueeze(0)
        for pi in range(pts_gt.size(0)):
            if float(pc[pi, 2].item()) > 0.3:
                uv_t = (f_true / f_init) * (pc[pi, :2] / pc[pi, 2])
                if ((vi * 17 + pi * 13) % 10) == 0:
                    uv_t = uv_t + torch.tensor([0.22, -0.18], dtype=torch.float32)  # 10% gross outlier!
                obs_vids.append(vi)
                obs_pidx.append(pi)
                obs_uvs.append(uv_t)

    pts_noisy = (pts_gt + 0.05 * torch.randn(pts_gt.shape, generator=g)).to(dev)
    f_out: list[float] = []
    poses_ref, _, med_rep = lm_bundle_adjustment(
        poses_init,
        pts_noisy,
        obs_vids,
        torch.tensor(obs_pidx, device=dev, dtype=torch.long),
        torch.stack(obs_uvs, dim=0).to(dev),
        anchor_view=0,
        scale_ref_view=1,
        max_iters=20,
        huber_delta=0.005,
        loss_type="cauchy",
        optimize_focal=True,
        focal_scale_out=f_out,
    )
    f_pred = f_init * float(f_out[0])
    f_err_pct = abs(f_pred - f_true) / f_true * 100.0
    rot_errs = sorted(rotation_angle_deg(poses_ref[vi][:3, :3], poses_gt[vi][:3, :3]) for vi in range(16))
    med_rot_err = rot_errs[len(rot_errs) // 2]
    assert torch.equal(poses_ref[0], poses_init[0]), "Anchor view shifted during LM BA"
    assert f_err_pct < 0.5, f"Focal recovery error too high: {f_err_pct:.3f}% (pred={f_pred:.2f} vs {f_true})"
    assert med_rot_err < 0.1, f"Median rotation error too high: {med_rot_err:.4f} deg"
    assert med_rep < 1e-3, f"Median reproj too high: {med_rep:.6f}"

    # 3. GPU Multi-scale DoG + Sub-pixel RootSIFT invariance (15 deg rot, 0.88x scale) & junk rejection
    h_s, w_s = 120, 160
    yy, xx = torch.meshgrid(
        torch.arange(h_s, dtype=torch.float32) + 0.5,
        torch.arange(w_s, dtype=torch.float32) + 0.5,
        indexing="ij",
    )
    img1 = torch.zeros((h_s, w_s), dtype=torch.float32)
    for k_b in range(72):
        bx = 16.0 + ((k_b * 47.3) % (w_s - 32))
        by = 16.0 + ((k_b * 31.7) % (h_s - 32))
        amp = 0.55 if (k_b % 2 == 0) else -0.50
        sig = 2.0 + 0.35 * (k_b % 4)
        img1 = img1 + amp * torch.exp(-((xx - bx) ** 2 + (yy - by) ** 2) / (2.0 * sig * sig))
    img1 = (0.5 + 0.45 * torch.tanh(img1)).clamp(0.0, 1.0)
    rgb1 = img1.unsqueeze(-1).expand(h_s, w_s, 3).contiguous()

    theta = math.radians(15.0)
    sc_w = 0.88
    cx_w, cy_w = 0.5 * w_s, 0.5 * h_s
    tx_w, ty_w = 3.5, -2.5
    c_t, s_t = math.cos(theta), math.sin(theta)
    dx2 = xx - cx_w - tx_w
    dy2 = yy - cy_w - ty_w
    u1_src = (c_t * dx2 + s_t * dy2) / sc_w + cx_w
    v1_src = (-s_t * dx2 + c_t * dy2) / sc_w + cy_w
    grid = torch.stack((2.0 * u1_src / w_s - 1.0, 2.0 * v1_src / h_s - 1.0), dim=-1).unsqueeze(0)
    rgb2 = F.grid_sample(
        rgb1.permute(2, 0, 1).unsqueeze(0), grid, mode="bilinear", padding_mode="reflection", align_corners=False
    )[0].permute(1, 2, 0).contiguous()
    junk = torch.rand((h_s, w_s, 3), generator=g, dtype=torch.float32)

    imgs_batch = torch.stack((rgb1, rgb2, junk), dim=0).to(dev)
    sift_feats = extract_rootsift_keypoints_batch(imgs_batch, max_keypoints=1024, contrast_thresh=0.008, device=dev)
    m_sift = match_rootsift_pairs_gpu(
        [f[0] for f in sift_feats],
        [f[1] for f in sift_feats],
        [f[2] for f in sift_feats],
        [(0, 1), (0, 2)],
        dev=dev,
        ratio_thresh=0.80,
    )
    assert (0, 1) in m_sift, "RootSIFT found 0 matches on rotated/scaled synthetic warp!"
    _, _, p1, p2, w12 = m_sift[(0, 1)]
    assert p1.size(0) >= 35, f"Too few RootSIFT matches on synthetic warp: {p1.size(0)}"
    dx1 = p1[:, 0] - cx_w
    dy1 = p1[:, 1] - cy_w
    p2_true_x = sc_w * (c_t * dx1 - s_t * dy1) + cx_w + tx_w
    p2_true_y = sc_w * (s_t * dx1 + c_t * dy1) + cy_w + ty_w
    p2_true = torch.stack((p2_true_x, p2_true_y), dim=-1)
    px_errs = (p2 - p2_true).norm(dim=-1)
    inl_frac = float((px_errs < 1.2).float().mean().item())
    med_err = float(px_errs.median().item())
    assert inl_frac >= 0.85, f"RootSIFT inlier frac {inl_frac:.3f} < 0.85 (matches={p1.size(0)})"
    assert med_err < 0.5, f"RootSIFT sub-pixel median error {med_err:.3f} >= 0.5 px"

    if (0, 2) in m_sift:
        _, _, pj1, pj2, wj = m_sift[(0, 2)]
        _, _, n_inl_j = estimate_fundamental_ransac(pj1, pj2, wj, iters=128, thresh_px=2.0, min_inliers=5, seed=42)
        assert n_inl_j < 6, f"Random noise produced {n_inl_j} F-inliers!"

    # 4. Large-angle (~170 deg) SE(3) exp/log roundtrip must stay TF32-immune in float32
    axis_170 = F.normalize(torch.tensor([0.3, -0.7, 0.65], device=dev, dtype=torch.float32), dim=0) * math.radians(170.0)
    xi_170 = torch.cat((axis_170, torch.tensor([0.8, -1.2, 0.4], device=dev, dtype=torch.float32)), dim=0)
    T_170 = se3_exp(xi_170)
    R_170 = T_170[:3, :3].double()
    ortho_err_170 = float((R_170.t() @ R_170 - torch.eye(3, device=dev, dtype=torch.float64)).abs().max().item())
    assert ortho_err_170 < 1e-5, f"SO(3) orthogonality error at 170 deg too high: {ortho_err_170}"
    T_170_rt = se3_exp(se3_log(T_170))
    rot_rt_err = rotation_angle_deg(T_170[:3, :3], T_170_rt[:3, :3])
    assert rot_rt_err < 0.01, f"SE(3) log/exp roundtrip error at 170 deg too high: {rot_rt_err:.4f} deg"


def _check_mcmc_relocation_and_ultra_preset() -> None:
    import tempfile
    from pathlib import Path
    from ..consolidator import (
        JointConsolidator,
        apply_mcmc_step,
        compute_binomial_relocation_state,
    )
    from ..hardware import compute_auto_profile, make_adam
    from ..ply_io import inspect_ply_header_stats, load_standard_ply, save_standard_ply

    dev = _verify_device()
    torch.manual_seed(43)

    # 1. Binomial relocation conservation theorem in float64 across ratios 1..4
    op_old = torch.tensor([0.2, 0.5, 0.75, 0.9], device=dev, dtype=torch.float32)
    sc_old = torch.tensor([[0.1, 0.2, 0.3], [0.4, 0.4, 0.4], [0.05, 0.15, 0.2], [0.3, 0.2, 0.1]], device=dev)
    ratios = torch.tensor([1, 2, 3, 4], device=dev, dtype=torch.long)
    op_new, sc_new = compute_binomial_relocation_state(op_old, sc_old, ratios)
    assert float((op_new[0] - op_old[0]).abs().item()) < 1e-6
    assert float((sc_new[0] - sc_old[0]).abs().max().item()) < 1e-6
    composed = 1.0 - torch.pow(1.0 - op_new.double(), ratios.double())
    assert float((composed - op_old.double()).abs().max().item()) < 1e-5
    assert bool(torch.isfinite(sc_new).all().item()) and float(sc_new.min().item()) > 0.0

    # 2. Live MCMC step: dead relocation + Adam row reset + 20:1 needle split + quota growth
    n_g = 80
    means = torch.randn(n_g, 3, device=dev) * 0.4 + torch.tensor([0.0, 0.0, 3.0], device=dev)
    quats = F.normalize(torch.randn(n_g, 4, device=dev), dim=-1)
    ls = torch.full((n_g, 3), math.log(0.08), device=dev)
    op_l = torch.full((n_g, 1), 1.5, device=dev)
    sh_dc = torch.randn(n_g, 1, 3, device=dev) * 0.2
    fld = JSTPLatentGaussianField(
        means=means,
        quats=quats,
        log_scales=ls,
        opacity_logits=op_l,
        sh_dc=sh_dc,
        num_views=4,
        init_focal=60.0,
        sh_degree=1,
        addr_dim=16,
        spec_dim=24,
        num_experts=2,
        top_k_experts=1,
        use_sparse_delta=False,
    ).to(dev)
    opt = make_adam(
        [{"name": "pg", "params": fld.per_gaussian_parameters(), "lr": 0.01}],
        use_fused=False,
    )
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        m, q, l_s, o_l, sh, aux, _ = fld.effective_attributes()
        (m.square().mean() + l_s.square().mean() + o_l.square().mean() + sh.square().mean() + aux).backward()
        opt.step()

    with torch.no_grad():
        fld.base_opacity_logits.data[:3].fill_(-7.0)  # dead (< 0.001)
        fld.base_log_scales.data[5] = torch.tensor([math.log(0.40), math.log(0.02), math.log(0.02)], device=dev)
        fld.base_log_scales.data[6] = torch.tensor([math.log(0.02), math.log(0.40), math.log(0.02)], device=dev)
        _, _, log_s_eff, op_eff, _, _, _ = fld.effective_attributes(include_shared=False)

    surv_row_exp_before = opt.state[fld.means]["exp_avg"][15].clone()
    assert float(surv_row_exp_before.abs().max().item()) > 0.0

    res_mcmc = apply_mcmc_step(
        fld,
        opt,
        avg_pos_abs=torch.ones(n_g, device=dev) * 0.01,
        log_s=log_s_eff,
        op_log=op_eff,
        max_scale_allowed=torch.full((n_g,), 5.0, device=dev),
        max_gaussians=96,
        mcmc_dead_opacity=0.012,
        mcmc_growth_ratio=0.10,
        needle_split_ratio=10.5,
        ext=2.0,
        step=100,
        adc_interval=100,
        adc_until_step=500,
    )
    assert res_mcmc["relocated"] == 3, f"Expected 3 dead relocated, got {res_mcmc}"
    assert res_mcmc["split"] == 2, f"Expected 2 needles split, got {res_mcmc}"
    assert res_mcmc["cloned"] > 0 and fld.num_gaussians <= 96
    dead_reset_exp = opt.state[fld.means]["exp_avg"][:3]
    assert float(dead_reset_exp.abs().max().item()) == 0.0, "Relocated dead Adam rows must be reset"
    assert float((opt.state[fld.means]["exp_avg"][15] - surv_row_exp_before).abs().max().item()) < 1e-7
    sc_after = torch.exp(fld.base_log_scales.data)
    ar_after = sc_after.max(dim=-1).values / sc_after.min(dim=-1).values.clamp_min(1e-8)
    assert float(ar_after[[5, 6]].max().item()) < 12.0, f"20:1 needles not split: {ar_after[[5, 6]].tolist()}"

    # 2b. Verify isotropic large high-gradient blob splits uniformly by 0.625x while keeping aspect ~1.0
    n_cur_b = fld.num_gaussians
    with torch.no_grad():
        fld.base_log_scales.data[10] = math.log(0.25)
        fld.base_opacity_logits.data[10] = 1.5
        _, _, ls_b, op_b, _, _, _ = fld.effective_attributes(include_shared=False)
    avg_pos_b = torch.zeros(n_cur_b, device=dev)
    avg_pos_b[10] = 0.01
    res_blob = apply_mcmc_step(
        fld,
        opt,
        avg_pos_abs=avg_pos_b,
        log_s=ls_b,
        op_log=op_b,
        max_scale_allowed=torch.full((n_cur_b,), 5.0, device=dev),
        max_gaussians=n_cur_b + 8,
        mcmc_dead_opacity=0.012,
        mcmc_growth_ratio=0.05,
        needle_split_ratio=0.0,
        ext=2.0,
        step=100,
        adc_interval=100,
        adc_until_step=500,
        pos_grad_thresh=0.0002,
    )
    assert res_blob["split"] == 1 and res_blob["cloned"] > 0
    sc_b10 = torch.exp(fld.base_log_scales.data[10])
    sc_child = torch.exp(fld.base_log_scales.data[n_cur_b])
    assert float((sc_child - 0.25 * 0.625).abs().max().item()) < 1e-4
    assert abs(float((sc_b10.max() / sc_b10.min()).item()) - 1.0) < 1e-4
    assert abs(float((sc_child.max() / sc_child.min()).item()) - 1.0) < 1e-4

    # 3. End-to-end JointConsolidator MCMC + ultra preset + streamed SH3 PLY parity
    rgbs, poses, K_s, scene = _make_textured_orbit_scene(num_valid=4, width=32, height=24, seed=43)
    items = [
        ImageItem(
            index=i,
            name=f"mc_{i:02d}.png",
            path="",
            rgb=rgbs[i],
            rgb_half=F.interpolate(rgbs[i].permute(2, 0, 1).unsqueeze(0), scale_factor=0.5, mode="area")[0].permute(1, 2, 0),
            rgb_quarter=F.interpolate(rgbs[i].permute(2, 0, 1).unsqueeze(0), scale_factor=0.25, mode="area")[0].permute(1, 2, 0),
            fx_init=float(K_s[0, 0].item()),
            fy_init=float(K_s[0, 0].item()),
            cx=16.0,
            cy=12.0,
            focal_source="test",
        )
        for i in range(4)
    ]
    img_set = _to_device_image_set(items, 32, 24, dev)
    fld_mc = JSTPLatentGaussianField(
        means=scene["means"],
        quats=scene["quats"],
        log_scales=torch.full((scene["means"].size(0), 3), math.log(0.11)),
        opacity_logits=torch.full((scene["means"].size(0), 1), 1.4),
        sh_dc=scene["sh"][:, 0:1, :],
        num_views=4,
        init_focal=float(K_s[0, 0].item()),
        sh_degree=1,
        addr_dim=16,
        spec_dim=24,
        num_experts=2,
        top_k_experts=1,
        use_sparse_delta=False,
    ).to(dev)
    with torch.no_grad():
        for vid, T_p in enumerate(poses):
            fld_mc.set_view_pose_w2c(vid, T_p, admitted=True)
    cal = SceneScaleCalibration().to(dev)
    cal.fit_from_seed(torch.zeros(4, 3, device=dev), scene["means"].to(dev))
    cfg_mc = get_preset_config("cpu_smoke").with_overrides(
        image_width=32,
        image_height=24,
        consolidation_steps=6,
        adc_interval=3,
        adc_until_step=4,
        max_gaussians=120,
        consolidate_batch_views=2,
        mcmc_relocate=True,
        mcmc_growth_ratio=0.10,
        needle_split_ratio=10.5,
        needle_reg_weight=0.008,
        needle_aspect_thresh=10.0,
        opacity_reg_weight=0.001,
        scale_reg_weight=0.0005,
        use_sparse_delta=False,
    )
    rep_mc = JointConsolidator(cfg_mc).consolidate(fld_mc, img_set, cal, admitted_views=[0, 1, 2, 3], anchor_view=0)
    assert rep_mc.adc_events >= 1 and rep_mc.train_psnr > 5.0 and torch.isfinite(fld_mc.means).all()

    ultra = get_preset_config("ultra")
    assert ultra.image_width == 1200 and ultra.image_height == 800
    assert ultra.sh_degree == 3 and ultra.max_gaussians == 2_250_000 and ultra.mcmc_relocate is True
    prof_u = compute_auto_profile(
        torch.device("cpu"),
        cfg=ultra,
        num_views=185,
        width=ultra.image_width,
        height=ultra.image_height,
        has_gsplat=True,
        _override_hw={"gpu_name": "Sim-A100", "vram_gb": 40.0, "sm_count": 108, "cc_major": 8, "cc_minor": 0},
    )
    assert 2 <= prof_u.consolidate_cam_batch <= 8

    # Streamed SH3 PLY parity across multiple chunks
    n_p = 45
    baked_p = {
        "means": torch.randn(n_p, 3),
        "quats": F.normalize(torch.randn(n_p, 4), dim=-1),
        "log_scales": torch.full((n_p, 3), -2.0),
        "opacity_logits": torch.randn(n_p, 1),
        "sh_dc": torch.randn(n_p, 1, 3),
        "sh_rest": torch.randn(n_p, 15, 3),
    }
    with tempfile.TemporaryDirectory() as td:
        ply_p = Path(td) / "ultra_stream.ply"
        save_standard_ply(ply_p, baked_p, chunk_size=17)
        st = inspect_ply_header_stats(ply_p)
        assert st["num_gaussians"] == n_p and st["sh_rest_bands"] == 15 and st["all_finite"] is True
        loaded_p = load_standard_ply(ply_p, device=torch.device("cpu"))
        for key in ("means", "quats", "log_scales", "opacity_logits", "sh_dc", "sh_rest"):
            assert float((loaded_p[key] - baked_p[key]).abs().max().item()) < 1e-6, f"PLY chunk mismatch on {key}"

    # 4. Sanitize uninitialized NaN in culled gsplat meta["depths"] / meta["means2d"] slots
    import sys
    import types
    from .. import renderer as renderer_mod
    from ..consolidator.losses import compute_batch_loss

    orig_mod = sys.modules.get("gsplat")
    orig_cached = renderer_mod._GSPLAT_IMPORT_OK
    try:
        fake_gsplat = types.ModuleType("gsplat")

        def _nan_culled_rasterization(*, means, quats, scales, opacities, colors, viewmats, Ks, width, height, **kw):
            c_b, n_pts = viewmats.size(0), means.size(0)
            coupling = (means.sum() + opacities.sum() + colors.sum()) * 1e-5
            renders = torch.full((c_b, height, width, 4), 0.3, device=means.device, dtype=torch.float32) + coupling
            alphas = torch.full((c_b, height, width, 1), 0.7, device=means.device, dtype=torch.float32)
            m2d = torch.zeros((c_b, n_pts, 2), device=means.device, dtype=torch.float32, requires_grad=True)
            radii = torch.full((c_b, n_pts), 4.0, device=means.device, dtype=torch.float32)
            depths = torch.full((c_b, n_pts), 2.5, device=means.device, dtype=torch.float32)
            # Simulate gsplat cudaEmpty garbage (NaN) on culled index 0
            radii[:, 0] = 0.0
            depths[:, 0] = float("nan")
            return renders, alphas, {"means2d": m2d, "radii": radii, "depths": depths}

        fake_gsplat.rasterization = _nan_culled_rasterization
        sys.modules["gsplat"] = fake_gsplat
        renderer_mod._GSPLAT_IMPORT_OK = True

        fld_nan = JSTPLatentGaussianField(
            means=scene["means"],
            quats=scene["quats"],
            log_scales=torch.full((scene["means"].size(0), 3), math.log(0.11)),
            opacity_logits=torch.full((scene["means"].size(0), 1), 1.2),
            sh_dc=scene["sh"][:, 0:1, :],
            num_views=4,
            init_focal=float(K_s[0, 0].item()),
            sh_degree=1,
            addr_dim=16,
            spec_dim=24,
            num_experts=2,
            top_k_experts=1,
            use_sparse_delta=False,
        ).to(dev)
        with torch.no_grad():
            for vid, T_p in enumerate(poses):
                fld_nan.set_view_pose_w2c(vid, T_p, admitted=True)
        cfg_nan = cfg_mc.with_overrides(backend="gsplat", frustum_cull_latent=False, floater_neg_weight=0.1)
        loss_nan, out_nan, *_ = compute_batch_loss(
            cfg_nan, fld_nan, img_set, [0, 1], cal, full_res=True, track_2d_grad=True, include_floater_neg=True
        )
        assert bool(torch.isfinite(out_nan.depths_cam).all().item())
        assert bool(torch.isfinite(loss_nan).all().item())
        loss_nan.backward()
        assert fld_nan.base_opacity_logits.grad is not None and bool(torch.isfinite(fld_nan.base_opacity_logits.grad).all().item())
        assert fld_nan.means.grad is not None and bool(torch.isfinite(fld_nan.means.grad).all().item())
    finally:
        if orig_mod is None:
            sys.modules.pop("gsplat", None)
        else:
            sys.modules["gsplat"] = orig_mod
        renderer_mod._GSPLAT_IMPORT_OK = orig_cached

    # 5. Unmasked MoE equivalence & multi-chunk BF16 checkpointed shared_delta on CUDA
    from ..v9_primitives import ModalityAgnosticMoE

    moe_eq = ModalityAgnosticMoE(24, 48, num_experts=4, top_k=2).to(dev)
    x_eq = torch.randn(32, 24, device=dev)
    out_none, aux_none = moe_eq(x_eq, valid=None)
    out_ones, aux_ones = moe_eq(x_eq, valid=torch.ones(32, dtype=torch.bool, device=dev))
    assert float((out_none - out_ones).abs().max().item()) < 1e-6
    assert float((aux_none - aux_ones).abs().item()) < 1e-6

    if dev.type == "cuda":
        n_ck = 140_000
        fld_ck = JSTPLatentGaussianField(
            means=torch.randn(n_ck, 3, device=dev),
            quats=F.normalize(torch.randn(n_ck, 4, device=dev), dim=-1),
            log_scales=torch.full((n_ck, 3), -2.0, device=dev),
            opacity_logits=torch.zeros(n_ck, 1, device=dev),
            sh_dc=torch.zeros(n_ck, 1, 3, device=dev),
            num_views=2,
            init_focal=500.0,
            sh_degree=3,
            addr_dim=24,
            spec_dim=48,
            omega_rank=8,
            num_experts=4,
            top_k_experts=2,
            use_sparse_delta=False,
        ).to(dev)
        with torch.no_grad():
            fld_ck.omega_P.normal_(0.0, 0.2)
            fld_ck.write_V.normal_(0.0, 0.2)
        g_params_ck = [fld_ck.z_raw, fld_ck.omega_P, fld_ck.omega_Q, fld_ck.bundle_tau, fld_ck.write_U, fld_ck.write_V]

        # Test torch.autograd.grad (AGEM path) across multiple chunks (chunk_size=65536)
        sh_ck, aux_ck, gmean_ck = fld_ck.shared_delta(chunk_size=65536)
        assert sh_ck.shape == (n_ck, fld_ck.attr_dim) and gmean_ck.shape == (1, fld_ck.bundle_dim)
        loss_ag = sh_ck.square().mean() + 0.01 * aux_ck + 0.002 * fld_ck.effective_bundle_count(gmean_ck)
        grads_ag = torch.autograd.grad(loss_ag, g_params_ck, allow_unused=True)
        for p_n, g_a in zip(["z_raw", "omega_P", "omega_Q", "bundle_tau", "write_U", "write_V"], grads_ag):
            assert g_a is not None and torch.isfinite(g_a).all() and float(g_a.abs().max().item()) > 0.0, f"Bad autograd.grad on {p_n}"

        # Test standard loss.backward() + neff parity vs unchunked fp32 reference
        sh_ck2, aux_ck2, gmean_ck2 = fld_ck.shared_delta(chunk_size=65536)
        neff_ck = float(fld_ck.effective_bundle_count(gmean_ck2).item())
        loss_bw = sh_ck2.square().mean() + 0.01 * aux_ck2 + 0.002 * fld_ck.effective_bundle_count(gmean_ck2)
        loss_bw.backward()
        for p_n, p_t in zip(["z_raw", "omega_P", "omega_Q", "bundle_tau", "write_U", "write_V"], g_params_ck):
            assert p_t.grad is not None and torch.isfinite(p_t.grad).all() and float(p_t.grad.abs().max().item()) > 0.0, f"Bad backward grad on {p_n}"
        with torch.no_grad():
            phi_ref = fld_ck.spectral_keys()
            gated_ref = phi_ref * torch.sigmoid((phi_ref.abs() - fld_ck.bundle_tau.unsqueeze(0)) / 0.06)
            neff_ref = float(fld_ck.effective_bundle_count(gated_ref).item())
            assert abs(neff_ck - neff_ref) < 5e-2, f"neff mismatch: {neff_ck} vs {neff_ref}"


def _check_cloud_viewer_orbit_and_compressed_ply() -> None:
    import math
    import tempfile
    from pathlib import Path
    import numpy as np
    from ..ply_io import (
        export_compressed_ply,
        inspect_compressed_ply_header,
        load_compressed_ply,
        save_standard_ply,
        save_transforms_json,
    )
    from ..viewer import (
        _find_ffmpeg_exe,
        _prepare_resident_splats,
        _render_single_frame,
        check_viewer_vram_guard,
        compute_scene_frame,
        fit_orbit_trajectory,
        interpolate_camera_loop,
        load_transforms_json,
        make_opencv_lookat_c2w,
        render_orbit_video,
    )

    dev = _verify_device()
    rng = np.random.default_rng(44)
    # 600 well-separated Gaussians on a jittered 10x10x6 grid -> 3 PlayCanvas chunks of 256
    gx, gy, gz = np.meshgrid(np.linspace(-2.5, 2.5, 10), np.linspace(-2.5, 2.5, 10), np.linspace(-1.5, 1.5, 6), indexing="ij")
    grid_pts = np.stack((gx.reshape(-1), gy.reshape(-1), gz.reshape(-1)), axis=1).astype(np.float32)
    means_np = grid_pts + rng.uniform(-0.08, 0.08, size=grid_pts.shape).astype(np.float32)
    quats_np = rng.normal(size=(600, 4)).astype(np.float32)
    quats_np /= np.linalg.norm(quats_np, axis=1, keepdims=True)
    scales_np = rng.uniform(-3.8, -1.2, size=(600, 3)).astype(np.float32)
    op_np = rng.uniform(-1.2, 2.0, size=(600, 1)).astype(np.float32)
    sh_dc_np = rng.uniform(-1.5, 1.5, size=(600, 1, 3)).astype(np.float32)
    sh_rest_np = rng.uniform(-2.0, 2.0, size=(600, 15, 3)).astype(np.float32)

    baked = {
        "means": torch.from_numpy(means_np),
        "quats": torch.from_numpy(quats_np),
        "log_scales": torch.from_numpy(scales_np),
        "opacity_logits": torch.from_numpy(op_np),
        "sh_dc": torch.from_numpy(sh_dc_np),
        "sh_rest": torch.from_numpy(sh_rest_np),
    }

    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        raw_ply = td / "scene.ply"
        cmp_ply = td / "scene.compressed.ply"
        cmp3_ply = td / "scene_sh3.compressed.ply"
        save_standard_ply(raw_ply, baked, chunk_size=256)

        stats1 = export_compressed_ply(raw_ply, cmp_ply, chunk_size=256, sh_degree=1)
        assert stats1["num_gaussians"] == 600 and stats1["num_chunks"] == 3 and stats1["sh_degree"] == 1
        assert cmp_ply.stat().st_size < 0.25 * raw_ply.stat().st_size, "Compressed PLY must be <0.25x raw size"

        hdr = inspect_compressed_ply_header(cmp_ply)
        assert hdr["is_compressed"] is True and hdr["num_chunks"] == 3 and hdr["num_vertices"] == 600
        assert len(hdr["sh_props"]) == 9

        stats3 = export_compressed_ply(raw_ply, cmp3_ply, chunk_size=256, sh_degree=3)
        hdr3 = inspect_compressed_ply_header(cmp3_ply)
        assert stats3["sh_degree"] == 3 and len(hdr3["sh_props"]) == 45

        dec = load_compressed_ply(cmp_ply, device=torch.device("cpu"))
        dmat = torch.cdist(dec["means"], baked["means"])
        nn_idx = dmat.argmin(dim=1)
        assert len(set(nn_idx.tolist())) == 600, "Morton-reordered points must map 1-to-1 to source Gaussians"

        mean_mae = float((dec["means"] - baked["means"][nn_idx]).abs().mean().item())
        scale_mae = float((dec["log_scales"] - baked["log_scales"][nn_idx]).abs().mean().item())
        dc_mae = float((dec["sh_dc"] - baked["sh_dc"][nn_idx]).abs().mean().item())
        op_mae = float((torch.sigmoid(dec["opacity_logits"]) - torch.sigmoid(baked["opacity_logits"][nn_idx])).abs().mean().item())
        sh1_mae = float((dec["sh_rest"] - baked["sh_rest"][nn_idx, :3, :]).abs().mean().item())

        q_dec = F.normalize(dec["quats"], dim=-1)
        q_ref = F.normalize(baked["quats"][nn_idx], dim=-1)
        dots = (q_dec * q_ref).sum(dim=-1).abs().clamp(max=1.0)
        q_err_deg = float((2.0 * torch.acos(dots) * (180.0 / math.pi)).mean().item())

        assert mean_mae < 1e-2, f"means MAE too high: {mean_mae}"
        assert scale_mae < 2e-2, f"log_scales MAE too high: {scale_mae}"
        assert q_err_deg < 1.0, f"quat geodesic error too high: {q_err_deg}"
        assert dc_mae < 3e-2, f"sh_dc MAE too high: {dc_mae}"
        assert op_mae < 2e-2, f"opacity MAE too high: {op_mae}"
        assert sh1_mae < 3e-2, f"sh_rest MAE too high: {sh1_mae}"

        # 2. Synthetic tilted OpenCV camera ring + orbit & loop generation
        true_up = np.array([0.1, -1.0, 0.05], dtype=np.float64)
        true_up /= np.linalg.norm(true_up)
        true_center = np.array([0.4, -0.2, 0.1], dtype=np.float64)
        e1_ref = np.cross(true_up, np.array([0.0, 0.0, 1.0], dtype=np.float64))
        e1_ref /= np.linalg.norm(e1_ref)
        e2_ref = np.cross(true_up, e1_ref)
        e2_ref /= np.linalg.norm(e2_ref)

        poses_w2c = []
        names = []
        admitted = []
        K_t = torch.tensor([[80.0, 0.0, 32.0], [0.0, 80.0, 24.0], [0.0, 0.0, 1.0]], dtype=torch.float32)
        for i in range(24):
            th = (2.0 * math.pi * float(i)) / 24.0
            pos_i = true_center + 4.0 * math.cos(th) * e1_ref + 4.0 * math.sin(th) * e2_ref + 0.6 * true_up
            c2w_i = make_opencv_lookat_c2w(pos_i, true_center, true_up)
            w2c_t = torch.linalg.inv(torch.from_numpy(c2w_i)).float()
            poses_w2c.append(w2c_t)
            names.append(f"frame_{i:03d}.png")
            admitted.append(True)

        tf_path = save_transforms_json(td / "transforms.json", poses_w2c, K_t, names, admitted, 64, 48)
        tf_data = load_transforms_json(tf_path)
        s_frame = compute_scene_frame(means_np, tf_data["c2w_list"])
        assert float(np.dot(s_frame["up"], true_up)) > 0.99
        assert float(np.sqrt(np.sum((s_frame["center"] - true_center) ** 2))) < 0.25

        for traj in (
            fit_orbit_trajectory(tf_data["c2w_list"], means_np, num_frames=36),
            interpolate_camera_loop(tf_data["c2w_list"], num_frames=36, means_np=means_np),
        ):
            assert len(traj) == 36
            for mat in traj:
                assert np.all(np.isfinite(mat))
                R_t = torch.from_numpy(mat[:3, :3])
                assert float(torch.linalg.norm(R_t.t() @ R_t - torch.eye(3, dtype=torch.float64)).item()) < 1e-5
                assert abs(float(torch.linalg.det(R_t).item()) - 1.0) < 1e-5

        # 3. VRAM guard unit check (with mocked torch.cuda.mem_get_info)
        raw_bytes = int(raw_ply.stat().st_size)
        orig_mem_info = torch.cuda.mem_get_info
        try:
            torch.cuda.mem_get_info = lambda *_a, **_kw: (int(1.5 * raw_bytes), 16 * (1024 ** 3))
            raised = False
            try:
                check_viewer_vram_guard(raw_ply, torch.device("cuda"))
            except RuntimeError as exc:
                raised = "VRAM safety guard" in str(exc) and "--max-splats" in str(exc)
            assert raised, "VRAM guard should block when free < 2.5x PLY size"

            torch.cuda.mem_get_info = lambda *_a, **_kw: (int(3.0 * raw_bytes), 16 * (1024 ** 3))
            ok_guard = check_viewer_vram_guard(raw_ply, torch.device("cuda"))
            assert ok_guard["checked"] is True

            torch.cuda.mem_get_info = lambda *_a, **_kw: (int(1.0 * raw_bytes), 16 * (1024 ** 3))
            sub_guard = check_viewer_vram_guard(raw_ply, torch.device("cuda"), max_splats=100)
            assert sub_guard["checked"] is True
        finally:
            torch.cuda.mem_get_info = orig_mem_info

        # 4. Multi-mode frame rendering (RGB / Depth / Alpha) & optional MP4 check
        scene_res = _prepare_resident_splats(cmp_ply, dev, max_splats=0)
        K_np = tf_data["K"]
        c2w_0 = tf_data["c2w_list"][0]
        for mode in ("RGB", "Depth", "Alpha"):
            img_u8 = _render_single_frame(scene_res, c2w_0, K_np, 64, 48, render_mode=mode, bg_rgb=(0.0, 0.0, 0.0))
            assert img_u8.shape == (48, 64, 3) and img_u8.dtype == np.uint8
            assert int(img_u8.max()) > int(img_u8.min()), f"Rendered {mode} frame should be non-constant"

        has_imageio = False
        try:
            import imageio.v2  # noqa: F401
            has_imageio = True
        except Exception:
            pass
        if _find_ffmpeg_exe() is not None or has_imageio:
            out_mp4 = td / "tiny_orbit.mp4"
            orb_res = render_orbit_video(
                cmp_ply, tf_path, out_mp4, width=64, height=48, fps=6, frames=6, device=dev.type
            )
            assert out_mp4.is_file() and out_mp4.stat().st_size > 0 and orb_res["frames"] == 6


def _check_cross_world_merge_and_mega_block_context() -> None:
    import json
    import socket
    import tempfile
    from pathlib import Path

    from ..aligner.matching import build_scene_bow_tfidf_sim
    from ..aligner.tracks import TrackBank, _PairEdge, _Track, fuse_cross_world_edges
    from ..config import get_preset_config
    from ..consolidator import SpatialBlockConsolidator
    from ..geometry import RelativePoseBeam, se3_from_rt
    from ..latent_field import JSTPLatentGaussianField
    from ..ply_io import inspect_ply_header_stats
    from ..renderer import render_gaussians
    from ..v9_primitives import SceneScaleCalibration
    from ..viewer import _pick_available_port

    dev = _verify_device()

    # 1. Verify PRESETS["mega"] contract
    mega = get_preset_config("mega")
    assert mega.sh_degree == 3
    assert mega.num_spatial_blocks == 4
    assert mega.block_max_gaussians == 1_400_000
    assert mega.block_coarse_steps == 1200
    assert mega.block_coarse_max_gaussians == 320_000
    assert mega.block_context_splats is True
    assert mega.streaming_data is True
    assert mega.local_world_size == 200
    assert mega.local_world_overlap == 28

    # 1b. Verify build_scene_bow_tfidf_sim matches views sharing local RootSIFT clusters
    torch.manual_seed(123)
    cluster_words = F.normalize(torch.randn(40, 128, device=dev), dim=-1)
    bg0 = F.normalize(torch.randn(8, 128, device=dev), dim=-1)
    bg1 = F.normalize(torch.randn(8, 128, device=dev), dim=-1)
    bg2 = F.normalize(torch.randn(44, 128, device=dev), dim=-1)
    v0 = F.normalize(torch.cat((cluster_words[:36] + 0.02 * torch.randn(36, 128, device=dev), bg0), dim=0), dim=-1)
    v1 = F.normalize(torch.cat((cluster_words[:36] + 0.02 * torch.randn(36, 128, device=dev), bg1), dim=0), dim=-1)
    v2 = bg2
    sim_bow = build_scene_bow_tfidf_sim([v0, v1, v2], dev, num_words=64, iters=10, seed=42)
    assert sim_bow is not None and sim_bow.shape == (3, 3)
    assert float(sim_bow[0, 1].item()) > 0.7 and float(sim_bow[0, 1].item()) > float(sim_bow[0, 2].item()) + 0.40, (
        f"Expected v0~v1 > 0.7 and > v0~v2 + 0.40, got {sim_bow}"
    )

    # 2. Verify fuse_cross_world_edges merges separate cross-world tracks & adds observations
    K_mat = torch.tensor([[60.0, 0.0, 32.0], [0.0, 60.0, 24.0], [0.0, 0.0, 1.0]], device=dev, dtype=torch.float32)
    T0 = torch.eye(4, device=dev, dtype=torch.float32)
    T1 = se3_from_rt(torch.eye(3, device=dev, dtype=torch.float32), torch.tensor([-0.5, 0.0, 0.0], device=dev))
    T2 = se3_from_rt(torch.eye(3, device=dev, dtype=torch.float32), torch.tensor([-1.0, 0.0, 0.0], device=dev))
    T3 = se3_from_rt(torch.eye(3, device=dev, dtype=torch.float32), torch.tensor([-1.5, 0.0, 0.0], device=dev))
    global_poses = {0: T0, 1: T1, 2: T2, 3: T3}

    def _proj(T: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
        pc = T[:3, :3] @ X + T[:3, 3]
        return torch.stack((60.0 * pc[0] / pc[2] + 32.0, 60.0 * pc[1] / pc[2] + 24.0))

    X_a = torch.tensor([0.2, 0.1, 3.0], device=dev, dtype=torch.float32)
    X_b = torch.tensor([-0.2, -0.1, 3.2], device=dev, dtype=torch.float32)
    tb = TrackBank()
    tid_a0 = tb.add_track(
        _Track(
            xyz=X_a.clone(),
            feat=torch.tensor([1.0, 0.0, 0.0, 0.0], device=dev),
            obs={0: _proj(T0, X_a), 1: _proj(T1, X_a)},
            obs_kp={0: 10, 1: 11},
        )
    )
    tid_a1 = tb.add_track(
        _Track(
            xyz=X_a.clone(),
            feat=torch.tensor([1.0, 0.0, 0.0, 0.0], device=dev),
            obs={2: _proj(T2, X_a), 3: _proj(T3, X_a)},
            obs_kp={2: 12, 3: 13},
        )
    )
    tid_b0 = tb.add_track(
        _Track(
            xyz=X_b.clone(),
            feat=torch.tensor([0.0, 1.0, 0.0, 0.0], device=dev),
            obs={0: _proj(T0, X_b), 1: _proj(T1, X_b)},
            obs_kp={0: 20, 1: 21},
        )
    )
    edge_cross = _PairEdge(
        i=1,
        j=2,
        pts_i_px=torch.stack((_proj(T1, X_a), _proj(T1, X_b)), dim=0),
        pts_j_px=torch.stack((_proj(T2, X_a), _proj(T2, X_b)), dim=0),
        pts_i_norm=torch.zeros((2, 2), device=dev),
        pts_j_norm=torch.zeros((2, 2), device=dev),
        weights=torch.ones(2, device=dev),
        beams=[
            RelativePoseBeam(
                T_21=torch.eye(4, device=dev),
                inlier_mask=torch.ones(2, dtype=torch.bool, device=dev),
                inliers=2,
                score=1.0,
                parallax_deg=5.0,
            )
        ],
        idx_i=torch.tensor([11, 21], device=dev, dtype=torch.long),
        idx_j=torch.tensor([12, 22], device=dev, dtype=torch.long),
    )
    n_m, n_o = fuse_cross_world_edges(
        tb,
        {(1, 2): edge_cross},
        {0: [0], 1: [0], 2: [1], 3: [1]},
        global_poses,
        lambda _vid: K_mat,
        max_reproj_px=3.0,
        device=dev,
    )
    assert n_m == 1 and n_o == 1, f"Expected (1 merge, 1 obs), got ({n_m}, {n_o})"
    assert len(tb) == 2 and tb.tracks[tid_a1] is None
    assert set(tb.tracks[tid_a0].obs.keys()) == {0, 1, 2, 3}
    assert set(tb.tracks[tid_b0].obs.keys()) == {0, 1, 2}

    # 3. Verify Phase A coarse scaffold + Phase B context + mid-run resume
    torch.manual_seed(77)
    n_pts = 40
    means_w = torch.cat(
        (
            torch.tensor([[-0.9, 0.0, 3.2], [0.9, 0.0, 3.2]], device=dev).repeat_interleave(n_pts // 2, dim=0)
            + 0.18 * torch.randn((n_pts, 3), device=dev),
        ),
        dim=0,
    )
    quats_w = torch.zeros((n_pts, 4), device=dev)
    quats_w[:, 0] = 1.0
    field = JSTPLatentGaussianField(
        means=means_w,
        quats=quats_w,
        log_scales=torch.full((n_pts, 3), -2.4, device=dev),
        opacity_logits=torch.full((n_pts, 1), 0.7, device=dev),
        sh_dc=torch.randn((n_pts, 1, 3), device=dev) * 0.4,
        num_views=4,
        init_focal=60.0,
        sh_degree=1,
        seed=11,
    ).to(dev)
    cam_poses = [
        se3_from_rt(torch.eye(3, device=dev), torch.tensor([-0.6 + 0.4 * k, 0.0, 0.0], device=dev))
        for k in range(4)
    ]
    with torch.no_grad():
        for vi, Tp in enumerate(cam_poses):
            field.set_view_pose_w2c(vi, Tp, admitted=True)
        gm, gq, gl, go, gsh, _, _ = field.effective_attributes()
        rgbs = [
            render_gaussians(gm, gq, gl, go, gsh, Tp, K_mat, 48, 32, sh_degree=1).rgb.detach()
            for Tp in cam_poses
        ]
    items_blk = [
        ImageItem(
            index=i,
            name=f"mega_{i:02d}.png",
            path="",
            rgb=rgbs[i],
            rgb_half=F.interpolate(rgbs[i].permute(2, 0, 1).unsqueeze(0), scale_factor=0.5, mode="area")[0].permute(1, 2, 0),
            rgb_quarter=F.interpolate(rgbs[i].permute(2, 0, 1).unsqueeze(0), scale_factor=0.25, mode="area")[0].permute(1, 2, 0),
            fx_init=60.0,
            fy_init=60.0,
            cx=24.0,
            cy=16.0,
            focal_source="test",
        )
        for i in range(len(rgbs))
    ]
    images = _to_device_image_set(items_blk, 48, 32, dev)
    cal = SceneScaleCalibration().to(dev)
    cal.fit_from_seed(torch.zeros((2, 3), device=dev), means_w)

    cfg = get_preset_config("cpu_smoke").with_overrides(
        image_width=48,
        image_height=32,
        sh_degree=1,
        num_spatial_blocks=2,
        block_max_gaussians=96,
        block_halo_ratio=0.15,
        block_coarse_steps=4,
        block_coarse_max_gaussians=64,
        block_context_splats=True,
        consolidation_steps=4,
        max_gaussians=256,
        mcmc_relocate=True,
        adc_interval=2,
        adc_until_step=3,
        resume=True,
    )
    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        cons = SpatialBlockConsolidator(cfg)
        rep1, ply_path = cons.consolidate_blocks(
            field, images, cal, admitted_views=[0, 1, 2, 3], out_dir=out_dir, anchor_view=0,
        )
        assert rep1.num_blocks_merged == 2
        coarse_ckpt = out_dir / "stage3_blocks" / "coarse_scaffold.pt"
        b0 = out_dir / "stage3_blocks" / "block_000.ply"
        b1 = out_dir / "stage3_blocks" / "block_001.ply"
        manifest = out_dir / "stage3_blocks" / "manifest.json"
        assert coarse_ckpt.is_file() and b0.is_file() and b1.is_file() and manifest.is_file() and ply_path.is_file()
        stats_m = inspect_ply_header_stats(ply_path)
        assert stats_m["num_gaussians"] > 0 and stats_m["all_finite"] is True

        # Simulate mid-run interruption after block 0 by removing block 1 and patching manifest
        # (also inject an absolute shard path to ensure resume normalizes manifest paths back to relative!)
        b0_bytes = b0.read_bytes()
        coarse_bytes = coarse_ckpt.read_bytes()
        b1.unlink()
        mf_obj = json.loads(manifest.read_text(encoding="utf-8"))
        for rec in mf_obj["blocks"]:
            assert not Path(rec["shard"]).is_absolute(), f"Expected relative shard path, got {rec['shard']}"
            assert rec["shard"] == f"block_{int(rec['block_id']):03d}.ply"
        mf_obj["blocks"] = [
            {**rec, "shard": str((out_dir / "stage3_blocks" / f"block_{int(rec['block_id']):03d}.ply").resolve())}
            for rec in mf_obj["blocks"]
            if int(rec["block_id"]) == 0
        ]
        manifest.write_text(json.dumps(mf_obj, indent=2), encoding="utf-8")

        rep2, _ = cons.consolidate_blocks(
            field, images, cal, admitted_views=[0, 1, 2, 3], out_dir=out_dir, anchor_view=0,
        )
        assert coarse_ckpt.read_bytes() == coarse_bytes, "Coarse scaffold checkpoint should be reused cleanly"
        assert b0.read_bytes() == b0_bytes, "Completed block_000.ply should be reused untouched on resume"
        assert b1.is_file() and rep2.final_gaussians > 0
        mf_resumed = json.loads(manifest.read_text(encoding="utf-8"))
        for rec in mf_resumed["blocks"]:
            assert not Path(rec["shard"]).is_absolute(), f"Resumed manifest leaked abs path: {rec['shard']}"
            assert rec["shard"] == f"block_{int(rec['block_id']):03d}.ply"
        assert rep2.adc_events == rep1.adc_events and rep2.adc_events > 0, (
            f"Expected resumed adc_events={rep2.adc_events} == rep1={rep1.adc_events}"
        )

    # 4. Verify _pick_available_port skips an already-occupied port
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
        srv.bind(("127.0.0.1", 0))
        occ_port = int(srv.getsockname()[1])
        picked = _pick_available_port("127.0.0.1", occ_port, max_tries=16)
        assert picked > occ_port, f"Expected port > {occ_port}, got {picked}"


def _check_cross_world_overlap_fusion_cpu_ckpt_and_rgb_mode() -> None:
    import tempfile
    from pathlib import Path

    from ..aligner.tracks import TrackBank, _PairEdge, _Track, fuse_cross_world_edges, merge_cross_world_tracks
    from ..consolidator.adc_mcmc import preserve_adam_after_adc
    from ..consolidator.joint import _opt_state_dict_cpu
    from ..consolidator.losses import _concat_context_gaussians
    from ..geometry import RelativePoseBeam, se3_from_rt
    from ..hardware import make_adam
    from ..ply_io import export_compressed_ply, load_compressed_ply, save_standard_ply
    from ..renderer import render_gaussians

    dev = _verify_device()
    K_mat = torch.tensor([[60.0, 0.0, 32.0], [0.0, 60.0, 24.0], [0.0, 0.0, 1.0]], device=dev, dtype=torch.float32)

    def _proj(T: Tensor, X: Tensor) -> Tensor:
        pc = T[:3, :3] @ X + T[:3, 3]
        return torch.stack((60.0 * pc[0] / pc[2] + 32.0, 60.0 * pc[1] / pc[2] + 24.0))

    T0 = torch.eye(4, device=dev, dtype=torch.float32)
    T1 = se3_from_rt(torch.eye(3, device=dev, dtype=torch.float32), torch.tensor([-0.5, 0.0, 0.0], device=dev))
    T2 = se3_from_rt(torch.eye(3, device=dev, dtype=torch.float32), torch.tensor([-1.0, 0.0, 0.0], device=dev))
    T4 = se3_from_rt(torch.eye(3, device=dev, dtype=torch.float32), torch.tensor([0.5, 0.0, 0.0], device=dev))
    ident = (1.0, torch.eye(3, device=dev, dtype=torch.float32), torch.zeros(3, device=dev, dtype=torch.float32))

    # 1. merge_cross_world_tracks must NOT collapse two distinct same-world keypoints within px_thresh
    X_p = torch.tensor([0.0, 0.0, 3.0], device=dev, dtype=torch.float32)
    X_q = torch.tensor([0.1, 0.0, 3.0], device=dev, dtype=torch.float32)  # 2.0 px away in T0
    tb_w0 = TrackBank()
    tb_w0.add_track(
        _Track(
            xyz=X_p.clone(),
            feat=torch.tensor([1.0, 0.0, 0.0, 0.0], device=dev),
            obs={0: _proj(T0, X_p), 1: _proj(T1, X_p)},
            obs_kp={0: 100, 1: 110},
        )
    )
    tb_w0.add_track(
        _Track(
            xyz=X_q.clone(),
            feat=torch.tensor([1.0, 0.0, 0.0, 0.0], device=dev),
            obs={0: _proj(T0, X_q), 1: _proj(T1, X_q)},
            obs_kp={0: 101, 1: 111},
        )
    )
    tb_w1 = TrackBank()
    tb_w1.add_track(
        _Track(
            xyz=X_p.clone(),
            feat=torch.tensor([1.0, 0.0, 0.0, 0.0], device=dev),
            obs={1: _proj(T1, X_p), 2: _proj(T2, X_p)},
            obs_kp={1: 110, 2: 200},
        )
    )
    merged_tb = merge_cross_world_tracks(
        [tb_w0, tb_w1],
        [ident, ident],
        [0, 1],
        {0: T0, 1: T1, 2: T2},
        lambda _v: K_mat,
        px_thresh=4.8,
        max_rad=50.0,
        device=dev,
    )
    assert len(merged_tb) == 2, f"Distinct same-world keypoints collapsed: expected 2 tracks, got {len(merged_tb)}"
    obs_sizes = sorted(len(tr.obs) for tr in merged_tb.tracks if tr is not None)
    assert obs_sizes == [2, 3], f"Expected obs counts [2, 3] after exact kp merge, got {obs_sizes}"

    # 2. fuse_cross_world_edges fuses overlap-boundary edges ({0} <-> {0, 1}) AND blocks shared-view conflicts
    X1 = torch.tensor([0.2, 0.1, 3.0], device=dev, dtype=torch.float32)
    X2 = torch.tensor([-0.25, 0.05, 3.1], device=dev, dtype=torch.float32)
    X3 = torch.tensor([0.05, -0.25, 3.2], device=dev, dtype=torch.float32)
    tb_f = TrackBank()
    tid_l = tb_f.add_track(
        _Track(
            xyz=X1.clone(),
            feat=torch.tensor([1.0, 0.0, 0.0, 0.0], device=dev),
            obs={0: _proj(T0, X1), 4: _proj(T4, X1)},
            obs_kp={0: 10, 4: 14},
        )
    )
    tid_r = tb_f.add_track(
        _Track(
            xyz=X1.clone(),
            feat=torch.tensor([1.0, 0.0, 0.0, 0.0], device=dev),
            obs={1: _proj(T1, X1), 2: _proj(T2, X1)},
            obs_kp={1: 11, 2: 12},
        )
    )
    tid_1side = tb_f.add_track(
        _Track(
            xyz=X2.clone(),
            feat=torch.tensor([0.0, 1.0, 0.0, 0.0], device=dev),
            obs={0: _proj(T0, X2), 4: _proj(T4, X2)},
            obs_kp={0: 20, 4: 24},
        )
    )
    tid_bad_a = tb_f.add_track(
        _Track(
            xyz=X3.clone(),
            feat=torch.tensor([0.0, 0.0, 1.0, 0.0], device=dev),
            obs={0: _proj(T0, X3), 2: _proj(T2, X3)},
            obs_kp={0: 30, 2: 32},
        )
    )
    tid_bad_b = tb_f.add_track(
        _Track(
            xyz=X3.clone(),
            feat=torch.tensor([0.0, 0.0, 1.0, 0.0], device=dev),
            obs={1: _proj(T1, X3), 2: _proj(T2, X3) + torch.tensor([10.0, 0.0], device=dev)},
            obs_kp={1: 31, 2: 33},
        )
    )
    edge_ov = _PairEdge(
        i=0,
        j=1,
        pts_i_px=torch.stack((_proj(T0, X1), _proj(T0, X2), _proj(T0, X3)), dim=0),
        pts_j_px=torch.stack((_proj(T1, X1), _proj(T1, X2), _proj(T1, X3)), dim=0),
        pts_i_norm=torch.zeros((3, 2), device=dev),
        pts_j_norm=torch.zeros((3, 2), device=dev),
        weights=torch.ones(3, device=dev),
        beams=[
            RelativePoseBeam(
                T_21=torch.eye(4, device=dev),
                inlier_mask=torch.ones(3, dtype=torch.bool, device=dev),
                inliers=3,
                score=1.0,
                parallax_deg=5.0,
            )
        ],
        idx_i=torch.tensor([10, 20, 30], device=dev, dtype=torch.long),
        idx_j=torch.tensor([11, 21, 31], device=dev, dtype=torch.long),
    )
    n_m, n_o = fuse_cross_world_edges(
        tb_f,
        {(0, 1): edge_ov},
        {0: [0], 1: [0, 1], 2: [1], 4: [0]},
        {0: T0, 1: T1, 2: T2, 4: T4},
        lambda _v: K_mat,
        max_reproj_px=3.0,
        device=dev,
    )
    assert n_m == 1 and n_o == 1, f"Expected (1 merge, 1 obs) on overlap boundary, got ({n_m}, {n_o})"
    assert tb_f.tracks[tid_l] is not None and tb_f.tracks[tid_r] is None
    assert set(tb_f.tracks[tid_l].obs.keys()) == {0, 1, 2, 4}
    assert set(tb_f.tracks[tid_1side].obs.keys()) == {0, 1, 4}
    assert tb_f.tracks[tid_bad_a] is not None and tb_f.tracks[tid_bad_b] is not None, "Conflicting shared-view tracks merged!"

    # 3. _opt_state_dict_cpu round-trips cleanly on standard (and CUDA fused) Adam without GPU cloning
    fused_modes = [False, True] if dev.type == "cuda" else [False]
    for use_fused in fused_modes:
        p1 = torch.nn.Parameter(torch.tensor([[1.0, -2.0], [0.5, 3.0]], device=dev, dtype=torch.float32))
        p2 = torch.nn.Parameter(p1.detach().clone())
        opt1 = make_adam([p1], lr=0.05, use_fused=use_fused)
        opt2 = make_adam([p2], lr=0.05, use_fused=use_fused)
        for _ in range(2):
            opt1.zero_grad(set_to_none=True)
            (p1.pow(2).sum()).backward()
            opt1.step()
            opt2.zero_grad(set_to_none=True)
            (p2.pow(2).sum()).backward()
            opt2.step()
        sd_cpu = _opt_state_dict_cpu(opt1)
        for st_dict in sd_cpu["state"].values():
            for tv in st_dict.values():
                if torch.is_tensor(tv):
                    assert tv.device.type == "cpu", f"Expected CPU tensor in _opt_state_dict_cpu, got {tv.device}"
        opt2.load_state_dict(sd_cpu)
        opt1.zero_grad(set_to_none=True)
        opt2.zero_grad(set_to_none=True)
        ((p1 * torch.tensor([[1.5, 0.5], [-0.5, 2.0]], device=dev)).pow(2).sum()).backward()
        ((p2 * torch.tensor([[1.5, 0.5], [-0.5, 2.0]], device=dev)).pow(2).sum()).backward()
        opt1.step()
        opt2.step()
        assert float((p1 - p2).abs().max().item()) < 1e-6, "Optimizer CPU state round-trip mismatch"

    # 4. preserve_adam_after_adc contiguous_prefix=True parity
    old_a = [torch.nn.Parameter(torch.randn(10, 3, device=dev))]
    old_b = [torch.nn.Parameter(old_a[0].detach().clone())]
    opt_a = make_adam(old_a, lr=0.01, use_fused=False)
    opt_b = make_adam(old_b, lr=0.01, use_fused=False)
    for opt_x, px in ((opt_a, old_a[0]), (opt_b, old_b[0])):
        for _ in range(2):
            opt_x.zero_grad(set_to_none=True)
            px.pow(2).sum().backward()
            opt_x.step()
    new_a = [torch.nn.Parameter(torch.cat((old_a[0].detach(), torch.zeros(4, 3, device=dev)), dim=0))]
    new_b = [torch.nn.Parameter(torch.cat((old_b[0].detach(), torch.zeros(4, 3, device=dev)), dim=0))]
    surv = torch.arange(10, device=dev, dtype=torch.long)
    preserve_adam_after_adc(opt_a, old_a, new_a, surv, 4, contiguous_prefix=False)
    preserve_adam_after_adc(opt_b, old_b, new_b, surv, 4, contiguous_prefix=True)
    for key in ("exp_avg", "exp_avg_sq"):
        diff_m = float((opt_a.state[new_a[0]][key] - opt_b.state[new_b[0]][key]).abs().max().item())
        assert diff_m == 0.0, f"contiguous_prefix mismatch in {key}: {diff_m}"

    # 5. need_depth=False render parity & _concat_context_gaussians frustum culling
    torch.manual_seed(99)
    n_r = 16
    m_base = torch.randn((n_r, 3), device=dev) * 0.3 + torch.tensor([0.0, 0.0, 3.0], device=dev)
    q_r = F.normalize(torch.randn((n_r, 4), device=dev), dim=-1)
    ls_r = torch.full((n_r, 3), -2.2, device=dev)
    op_r = torch.zeros((n_r, 1), device=dev)
    sh_r = torch.zeros((n_r, 1, 3), device=dev)
    m_t = m_base.clone().requires_grad_(True)
    m_f = m_base.clone().requires_grad_(True)
    o_d = render_gaussians(m_t, q_r, ls_r, op_r, sh_r, T0, K_mat, 64, 48, sh_degree=0, need_depth=True)
    o_n = render_gaussians(m_f, q_r, ls_r, op_r, sh_r, T0, K_mat, 64, 48, sh_degree=0, need_depth=False)
    assert float((o_d.rgb - o_n.rgb).abs().max().item()) < 1e-5
    assert float((o_d.alpha - o_n.alpha).abs().max().item()) < 1e-5
    assert float((o_d.depths_cam - o_n.depths_cam).abs().max().item()) < 1e-5
    o_d.rgb.pow(2).sum().backward()
    o_n.rgb.pow(2).sum().backward()
    assert float((m_t.grad - m_f.grad).abs().max().item()) < 1e-5

    ctx_dict = {
        "means": torch.tensor([[0.0, 0.0, 3.0], [0.2, 0.0, 3.0], [0.0, 0.0, -2.0], [0.0, 0.0, -5.0]], device=dev),
        "quats": torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 4, device=dev),
        "log_scales": torch.full((4, 3), -2.0, device=dev),
        "opacity_logits": torch.zeros((4, 1), device=dev),
        "sh_coeffs": torch.zeros((4, 1, 3), device=dev),
    }
    r_m, _, _, _, _, n_act_c = _concat_context_gaussians(
        m_base, q_r, ls_r, op_r, sh_r, ctx_dict, T_w2c=T0, K=K_mat, width=64, height=48
    )
    assert n_act_c == n_r and int(r_m.size(0)) == n_r + 2, f"Expected 2 culled behind-camera splats, got total={r_m.size(0)}"

    # 6. Vectorized export_compressed_ply round-trip for exact chunk multiple (512) & non-multiple (300)
    with tempfile.TemporaryDirectory() as tmp:
        for n_cnt in (512, 300):
            pts = (torch.rand((n_cnt, 3), dtype=torch.float32) - 0.5) * 2.0
            q_p = F.normalize(torch.randn((n_cnt, 4), dtype=torch.float32), dim=-1)
            ls_p = torch.rand((n_cnt, 3), dtype=torch.float32) * 2.0 - 3.5
            op_p = torch.randn((n_cnt, 1), dtype=torch.float32)
            dc_p = torch.randn((n_cnt, 1, 3), dtype=torch.float32) * 0.5
            rest_p = torch.randn((n_cnt, 3, 3), dtype=torch.float32) * 0.2
            src_p = Path(tmp) / f"src_{n_cnt}.ply"
            dst_p = Path(tmp) / f"dst_{n_cnt}.compressed.ply"
            save_standard_ply(
                src_p,
                {"means": pts, "quats": q_p, "log_scales": ls_p, "opacity_logits": op_p, "sh_dc": dc_p, "sh_rest": rest_p},
            )
            export_compressed_ply(src_p, dst_p, chunk_size=256, sh_degree=1)
            dec = load_compressed_ply(dst_p, device=torch.device("cpu"))
            assert int(dec["means"].size(0)) == n_cnt
            for k in ("means", "quats", "log_scales", "opacity_logits", "sh_dc", "sh_rest"):
                assert bool(torch.isfinite(dec[k]).all().item()), f"Non-finite {k} for N={n_cnt}"
            nn_dist = torch.cdist(dec["means"], pts).min(dim=-1).values.max()
            assert float(nn_dist.item()) < 2e-2, f"Max compressed position error {nn_dist.item()} for N={n_cnt}"

        # Also test down-exporting SH3 (15 bands) -> sh_degree=1 (3 bands) channel-major memmap slice
        sh3_n = 300
        pts3 = (torch.rand((sh3_n, 3), dtype=torch.float32) - 0.5) * 2.0
        q3 = F.normalize(torch.randn((sh3_n, 4), dtype=torch.float32), dim=-1)
        ls3 = torch.rand((sh3_n, 3), dtype=torch.float32) * 2.0 - 3.5
        op3 = torch.randn((sh3_n, 1), dtype=torch.float32)
        dc3 = torch.randn((sh3_n, 1, 3), dtype=torch.float32) * 0.4
        rest3 = torch.randn((sh3_n, 15, 3), dtype=torch.float32) * 0.25
        src3_p = Path(tmp) / "src_sh3.ply"
        dst1_p = Path(tmp) / "dst_sh1.compressed.ply"
        save_standard_ply(src3_p, {"means": pts3, "quats": q3, "log_scales": ls3, "opacity_logits": op3, "sh_dc": dc3, "sh_rest": rest3})
        export_compressed_ply(src3_p, dst1_p, chunk_size=256, sh_degree=1)
        dec1 = load_compressed_ply(dst1_p, device=torch.device("cpu"))
        assert dec1["sh_rest"].shape == (sh3_n, 3, 3)
        nn_idx = torch.cdist(dec1["means"], pts3).argmin(dim=-1)
        sh_diff = float((dec1["sh_rest"] - rest3[nn_idx, :3, :]).abs().max().item())
        assert sh_diff < 0.05, f"SH3->SH1 memmap compressed export mismatch: max_err={sh_diff}"


def _check_giga_sparse_ba_pcg_prim_sim3_and_ram_cache() -> None:
    import tempfile
    from pathlib import Path
    import numpy as np
    from PIL import Image

    from ..aligner.ba_lm import _solve_schur_spd, lm_bundle_adjustment
    from ..config import get_preset_config
    from ..data import load_image_set
    from ..geometry import optimize_sim3_pose_graph, se3_from_rt

    dev = _verify_device()

    # 1. Verify _solve_schur_spd 6x6 block-Jacobi PCG matches exact Cholesky solve
    torch.manual_seed(123)
    c_free = 12
    n_intr = 1
    k_cam = 6 * c_free + n_intr
    A_rand = torch.randn((k_cam, k_cam), device=dev, dtype=torch.float64) * 0.05
    S_mat = A_rand @ A_rand.t() + torch.eye(k_cam, device=dev, dtype=torch.float64) * 2.0
    g_rhs = torch.randn((k_cam,), device=dev, dtype=torch.float64)
    ar6 = torch.arange(6, device=dev, dtype=torch.long)
    dofs6 = torch.arange(c_free, device=dev, dtype=torch.long).unsqueeze(1) * 6 + ar6.unsqueeze(0)
    x_pcg = _solve_schur_spd(S_mat, g_rhs, c_free, dofs6, pcg_thresh=0, max_pcg_iters=250)
    x_exact = torch.linalg.solve(S_mat, g_rhs)
    assert float((x_pcg - x_exact).abs().max().item()) < 1e-5, "Block-Jacobi PCG diverged from exact SPD solve"

    # Verify lm_bundle_adjustment with camera-locality point permutation + sparse-chunk Schur converges cleanly
    n_cams = 10
    poses_gt = {
        i: se3_from_rt(torch.eye(3, device=dev), torch.tensor([-0.25 * i, 0.05 * ((i % 3) - 1), 0.0], device=dev))
        for i in range(n_cams)
    }
    pts_gt = torch.cat(
        (
            torch.rand((80, 2), device=dev) * 2.0 - 1.0,
            torch.rand((80, 1), device=dev) * 1.5 + 3.0,
        ),
        dim=-1,
    )
    obs_v: list[int] = []
    obs_p: list[int] = []
    obs_uv: list[Tensor] = []
    for p_i in range(80):
        c_start = (p_i * n_cams) // 80
        for ci in range(max(0, c_start - 1), min(n_cams, c_start + 3)):
            Tp = poses_gt[ci]
            pc = Tp[:3, :3] @ pts_gt[p_i] + Tp[:3, 3]
            if float(pc[2].item()) > 0.5:
                obs_v.append(ci)
                obs_p.append(p_i)
                obs_uv.append(pc[:2] / pc[2])
    poses_noisy = {
        i: (
            poses_gt[i]
            if i == 0
            else se3_from_rt(
                poses_gt[i][:3, :3],
                poses_gt[i][:3, 3] + torch.tensor([0.04 * ((i % 2) * 2 - 1), -0.02, 0.02], device=dev),
            )
        )
        for i in range(n_cams)
    }
    pts_noisy = pts_gt + 0.04 * torch.randn_like(pts_gt)
    poses_ref, pts_ref, med_rep = lm_bundle_adjustment(
        poses_noisy,
        pts_noisy,
        obs_v,
        torch.tensor(obs_p, device=dev, dtype=torch.long),
        torch.stack(obs_uv, dim=0),
        anchor_view=0,
        scale_ref_view=1,
        max_iters=15,
        optimize_focal=False,
        optimize_distortion=False,
    )
    assert med_rep < 1e-4 and len(poses_ref) == n_cams and pts_ref.shape == pts_gt.shape, f"BA reproj too high: {med_rep}"

    # 2. Prim's max-weight spanning tree in optimize_sim3_pose_graph ignores weak corrupted shortcut (w=1)
    R_id = torch.eye(3, device=dev, dtype=torch.float32)
    ang = math.radians(25.0)
    R_bad = torch.tensor(
        [[math.cos(ang), -math.sin(ang), 0.0], [math.sin(ang), math.cos(ang), 0.0], [0.0, 0.0, 1.0]],
        device=dev,
        dtype=torch.float32,
    )
    # Chain 0 <- 1 <- 2 <- 3 with high weight=500 and ground-truth translations along +x (scale=1, R=I)
    edges_sim3 = [
        (0, 1, 1.0, R_id, torch.tensor([1.0, 0.0, 0.0], device=dev), 500.0),
        (1, 2, 1.0, R_id, torch.tensor([1.0, 0.0, 0.0], device=dev), 500.0),
        (2, 3, 1.0, R_id, torch.tensor([1.0, 0.0, 0.0], device=dev), 500.0),
        # Corrupted weak edge between 0 and 3: Prim avoids initializing from it, Huber ignores residual!
        (0, 3, 2.2, R_bad, torch.tensor([-4.0, 3.0, 2.0], device=dev), 1.0),
    ]
    sim3_out = optimize_sim3_pose_graph(4, edges_sim3, anchor_world=0, steps=60, lr=0.03)
    s3, R3, t3 = sim3_out[3]
    assert abs(s3 - 1.0) < 0.03, f"Prim Sim3 scale corrupted by weak edge: {s3}"
    assert float((R3 - R_id).abs().max().item()) < 0.04, f"Prim Sim3 rotation corrupted: {R3}"
    assert float((t3 - torch.tensor([3.0, 0.0, 0.0], device=dev)).norm().item()) < 0.08, f"Prim Sim3 trans corrupted: {t3}"

    # 3. StreamingImageStore.warm_ram_cache populates LRU in RAM with zero misses on sample_rgb_batch
    with tempfile.TemporaryDirectory() as tmp:
        img_d = Path(tmp) / "imgs"
        img_d.mkdir(parents=True, exist_ok=True)
        for k in range(4):
            arr = np.full((32, 48, 3), 40 * (k + 1), dtype=np.uint8)
            Image.fromarray(arr).save(img_d / f"im_{k:02d}.jpg", quality=95)
        store = load_image_set(img_d, width=48, height=32, device=dev, streaming=True, cache_ram_mb=32)
        ram_info = store.warm_ram_cache(io_workers=2)
        assert ram_info["cached_in_ram"] is True and ram_info["num_images"] == 4
        misses_before = int(store.lru_misses)
        batch_t = store.sample_rgb_batch([0, 1, 2, 3], scale="full", device=dev)
        assert batch_t.shape == (4, 32, 48, 3)
        assert int(store.lru_misses) == misses_before, f"Expected 0 extra LRU misses after warm_ram_cache, got {store.lru_misses - misses_before}"
        freed_bytes = store.clear_ram_cache()
        assert freed_bytes > 0 and store.cache_bytes == 0, f"clear_ram_cache failed: freed={freed_bytes}, cache_bytes={store.cache_bytes}"

    # 4. PRESETS["giga"] contract
    giga = get_preset_config("giga")
    assert giga.num_spatial_blocks == 8
    assert giga.block_max_gaussians == 1_400_000
    assert giga.max_gaussians == 11_200_000
    assert giga.cache_ram_mb == 16384
    assert giga.sh_degree == 3
    assert giga.mcmc_relocate is True

    # 5. Out-of-core checkpoint world loader + streaming merge_cross_world_tracks parity
    from ..aligner.local_world import _load_world_track_bank
    from ..aligner.tracks import TrackBank, _Track, merge_cross_world_tracks

    K_m = torch.tensor([[80.0, 0.0, 40.0], [0.0, 80.0, 30.0], [0.0, 0.0, 1.0]], device=dev, dtype=torch.float32)

    def _proj_m(T_m: Tensor, X_m: Tensor) -> Tensor:
        pc = T_m[:3, :3] @ X_m + T_m[:3, 3]
        return torch.stack((80.0 * pc[0] / pc[2] + 40.0, 80.0 * pc[1] / pc[2] + 30.0))

    Tm0 = torch.eye(4, device=dev, dtype=torch.float32)
    Tm1 = se3_from_rt(torch.eye(3, device=dev, dtype=torch.float32), torch.tensor([-0.6, 0.0, 0.0], device=dev))
    Tm2 = se3_from_rt(torch.eye(3, device=dev, dtype=torch.float32), torch.tensor([-1.2, 0.05, 0.0], device=dev))
    Xa = torch.tensor([0.1, -0.05, 3.2], device=dev, dtype=torch.float32)
    Xb = torch.tensor([-0.2, 0.15, 3.6], device=dev, dtype=torch.float32)
    Xc = torch.tensor([0.35, 0.2, 3.4], device=dev, dtype=torch.float32)
    fa = F.normalize(torch.tensor([1.0, 0.2, 0.0, 0.0], device=dev), dim=0)
    fb = F.normalize(torch.tensor([0.0, 1.0, 0.3, 0.0], device=dev), dim=0)
    fc = F.normalize(torch.tensor([0.0, 0.0, 1.0, 0.2], device=dev), dim=0)

    tb_a = TrackBank()
    tb_a.add_track(_Track(xyz=Xa.clone(), feat=fa.clone(), obs={0: _proj_m(Tm0, Xa), 1: _proj_m(Tm1, Xa)}, obs_kp={0: 10, 1: 20}))
    tb_a.add_track(_Track(xyz=Xb.clone(), feat=fb.clone(), obs={0: _proj_m(Tm0, Xb), 1: _proj_m(Tm1, Xb)}, obs_kp={0: 11, 1: 21}))
    tb_b = TrackBank()
    tb_b.add_track(_Track(xyz=Xa.clone(), feat=fa.clone(), obs={1: _proj_m(Tm1, Xa), 2: _proj_m(Tm2, Xa)}, obs_kp={1: 20, 2: 30}))
    tb_b.add_track(_Track(xyz=Xc.clone(), feat=fc.clone(), obs={1: _proj_m(Tm1, Xc), 2: _proj_m(Tm2, Xc)}, obs_kp={1: 22, 2: 32}))

    ident_s = (1.0, torch.eye(3, device=dev, dtype=torch.float32), torch.zeros(3, device=dev, dtype=torch.float32))
    g_poses = {0: Tm0, 1: Tm1, 2: Tm2}
    ref_merged = merge_cross_world_tracks(
        [tb_a, tb_b],
        [ident_s, ident_s],
        [0, 1],
        g_poses,
        lambda _v: K_m,
        px_thresh=2.5,
        max_rad=50.0,
        device=dev,
    )
    with tempfile.TemporaryDirectory() as tmp_w:
        ckpts: list[Path] = []
        for wi_c, tb_c in enumerate((tb_a, tb_b)):
            cp = Path(tmp_w) / f"world_{wi_c:03d}.pt"
            torch.save(
                {
                    "subset": [0, 1] if wi_c == 0 else [1, 2],
                    "tracks": [
                        (tr.xyz.cpu(), tr.feat.cpu(), {int(k): px.cpu() for k, px in tr.obs.items()}, dict(tr.obs_kp))
                        for tr in tb_c.tracks
                        if tr is not None
                    ],
                },
                cp,
            )
            ckpts.append(cp)
        tb_ov = _load_world_track_bank(ckpts[0], torch.device("cpu"), only_views={1}, feat_dtype=torch.float16)
        assert len(tb_ov) == 2 and all(set(tr.obs.keys()) == {1} for tr in tb_ov.tracks if tr is not None)
        ooc_merged = merge_cross_world_tracks(
            None,
            [ident_s, ident_s],
            [0, 1],
            g_poses,
            lambda _v: K_m,
            px_thresh=2.5,
            max_rad=50.0,
            device=dev,
            world_track_loader=lambda wi: _load_world_track_bank(ckpts[wi], torch.device("cpu"), feat_dtype=torch.float16),
            consume_inputs=True,
            track_storage_device=torch.device("cpu"),
            feat_dtype=torch.float16,
        )
        assert len(ooc_merged) == len(ref_merged) == 3, f"Track count mismatch: {len(ooc_merged)} vs {len(ref_merged)}"
        ref_sigs = sorted((tuple(sorted(tr.obs.keys())), tr.xyz.to(dev)) for tr in ref_merged.tracks if tr is not None)
        ooc_sigs = sorted((tuple(sorted(tr.obs.keys())), tr.xyz.to(dev)) for tr in ooc_merged.tracks if tr is not None)
        assert [s[0] for s in ref_sigs] == [s[0] for s in ooc_sigs] == [(0, 1), (0, 1, 2), (1, 2)]
        max_xyz_diff = max(float((rs[1] - os_[1]).abs().max().item()) for rs, os_ in zip(ref_sigs, ooc_sigs))
        assert max_xyz_diff < 1e-4, f"Streaming merge xyz diff too large: {max_xyz_diff}"


def _check_informative_edge_kruppa_focal_calibration() -> None:
    """Verify Kruppa focal self-calibration ignores degenerate planar edges and locks true focal on tilted pairs."""
    dev = _verify_device()
    w, h, f_true = 1200, 900, 775.0
    cx, cy = 0.5 * float(w), 0.5 * float(h)
    K = torch.tensor([[f_true, 0.0, cx], [0.0, f_true, cy], [0.0, 0.0, 1.0]], device=dev, dtype=torch.float64)
    K_inv = torch.linalg.inv(K)

    def _skew(v: Tensor) -> Tensor:
        return torch.tensor(
            [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]],
            device=dev,
            dtype=torch.float64,
        )

    def _make_F(rx: float, ry: float, rz: float, tx: float, ty: float, tz: float) -> Tensor:
        R = rodrigues_to_mat(torch.tensor([rx, ry, rz], device=dev, dtype=torch.float64)).to(torch.float64)
        t = torch.tensor([tx, ty, tz], device=dev, dtype=torch.float64)
        F_mat = K_inv.t() @ _skew(t) @ R @ K_inv
        return (F_mat / F_mat.norm().clamp_min(1e-12)).float()

    edges: dict[tuple[int, int], _PairEdge] = {}
    dummy_p = torch.zeros((4, 2), device=dev, dtype=torch.float32)
    dummy_w = torch.ones((4,), device=dev, dtype=torch.float32)

    # 60 high-inlier critical-motion degenerate edges (XY translation + Z yaw only, homography_ratio=0.98)
    for idx in range(60):
        ang_z = 0.15 * math.sin(0.37 * idx)
        tx = 1.0 + 0.2 * math.cos(0.51 * idx)
        ty = 0.3 * math.sin(0.73 * idx)
        Fm = _make_F(0.0, 0.0, ang_z, tx, ty, 0.0)
        edges[(idx * 2, idx * 2 + 1)] = _PairEdge(
            i=idx * 2,
            j=idx * 2 + 1,
            pts_i_px=dummy_p,
            pts_j_px=dummy_p,
            pts_i_norm=dummy_p,
            pts_j_norm=dummy_p,
            weights=dummy_w,
            beams=[],
            F_mat=Fm,
            num_inliers=400,
            homography_ratio=0.98,
        )

    # 16 informative 3D tilted edges (pitch/roll + non-zero t_z), even with lower inliers and homography_ratio=1.0
    for k in range(16):
        rx = 0.35 * math.cos(0.41 * k + 0.2)
        ry = 0.42 * math.sin(0.59 * k + 0.5)
        rz = 0.22 * math.sin(0.29 * k)
        tx = 0.9 * math.cos(0.33 * k)
        ty = 0.7 * math.sin(0.47 * k)
        tz = 0.6 + 0.25 * math.cos(0.61 * k)
        Fm = _make_F(rx, ry, rz, tx, ty, tz)
        edges[(1000 + k * 2, 1000 + k * 2 + 1)] = _PairEdge(
            i=1000 + k * 2,
            j=1000 + k * 2 + 1,
            pts_i_px=dummy_p,
            pts_j_px=dummy_p,
            pts_i_norm=dummy_p,
            pts_j_norm=dummy_p,
            weights=dummy_w,
            beams=[],
            F_mat=Fm,
            num_inliers=80,
            homography_ratio=1.0,
        )

    f_est, f_cost = estimate_focal_from_fundamental_edges(edges, w, h, dev=dev)
    rel_err = abs(f_est - f_true) / f_true
    assert rel_err < 0.025, f"Informative-edge Kruppa failed: est={f_est:.2f} vs true={f_true:.2f} (rel={rel_err:.4f}, cost={f_cost:.4f})"


def _check_kdtree_tilted_blocks_and_frustum_view_assign() -> None:
    """Verify KD-tree partition balances 45-deg tilted slabs & frustum visibility localizes block cameras."""
    from ..spatial import partition_scene_blocks

    g = torch.Generator(device="cpu").manual_seed(49)
    n_pts = 4000
    x = torch.rand(n_pts, 1, generator=g) * 8.0 - 4.0
    y = torch.rand(n_pts, 1, generator=g) * 7.0 - 3.5
    z = -y + 0.05 * torch.randn(n_pts, 1, generator=g)
    pts = torch.cat((x, y, z), dim=-1)

    # 32 cameras distributed over the 45-deg tilted ground plane looking along -normal (0, 1/sqrt(2), 1/sqrt(2))
    inv_s2 = 1.0 / math.sqrt(2.0)
    z_axis = F.normalize(torch.tensor([0.0, inv_s2, inv_s2], dtype=torch.float32), dim=0)
    x_axis = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float32)
    y_axis = torch.linalg.cross(z_axis, x_axis)
    R_cam = torch.stack((x_axis, y_axis, z_axis), dim=0)  # rows are world axes in cam coords

    poses: dict[int, Tensor] = {}
    for ci in range(32):
        ix = ci % 8
        iy = ci // 8
        cx_p = -3.5 + 1.0 * ix
        cy_p = -3.0 + 2.0 * iy
        cz_p = -cy_p
        c_pos = torch.tensor([cx_p, cy_p, cz_p], dtype=torch.float32) - 1.8 * z_axis
        T = torch.eye(4, dtype=torch.float32)
        T[:3, :3] = R_cam
        T[:3, 3] = -(R_cam @ c_pos)
        poses[ci] = T

    w_i, h_i = 400, 300
    K = torch.tensor([[260.0, 0.0, 200.0], [0.0, 260.0, 150.0], [0.0, 0.0, 1.0]], dtype=torch.float32)
    blocks = partition_scene_blocks(
        pts,
        poses,
        num_blocks=8,
        halo_ratio=0.15,
        K=K,
        image_size=(w_i, h_i),
        min_vis_frac=0.02,
    )
    assert len(blocks) == 8

    hit_counts = torch.zeros(n_pts, dtype=torch.long)
    cnts: list[int] = []
    view_cnts: list[int] = []
    for b in blocks:
        assert bool((b.interior_min < b.interior_max).all()), f"Invalid bounds on block {b.block_id}"
        in_b = ((pts >= b.interior_min.view(1, 3)) & (pts < b.interior_max.view(1, 3))).all(dim=-1)
        hit_counts += in_b.long()
        cnts.append(int(in_b.sum().item()))
        view_cnts.append(len(b.view_ids))

        blk_pts = pts[in_b]
        see_ok = 0
        for vid in b.view_ids:
            T_v = poses[vid]
            pc = blk_pts @ T_v[:3, :3].t() + T_v[:3, 3]
            zv = pc[:, 2]
            uv = 260.0 * (pc[:, :2] / zv.clamp_min(1e-5).unsqueeze(-1)) + torch.tensor([200.0, 150.0])
            vis_v = (zv > 0.05) & (uv[:, 0] >= 0.0) & (uv[:, 0] < w_i) & (uv[:, 1] >= 0.0) & (uv[:, 1] < h_i)
            if float(vis_v.float().mean().item()) >= 0.01:
                see_ok += 1
        frac_see = float(see_ok) / float(max(1, len(b.view_ids)))
        assert frac_see >= 0.90, f"Block {b.block_id} assigned non-seeing views: frac_see={frac_see:.2f}"

    assert bool((hit_counts == 1).all()), "KD-tree partition must cover every point exactly once"
    assert min(cnts) >= 420 and max(cnts) <= 580, f"Tilted slab counts imbalanced: {cnts}"
    assert max(view_cnts) < 24 and min(view_cnts) >= 4, f"Frustum camera localization failed: {view_cnts}"


_FAST_INVARIANTS = {
    "01_se3_exp_log_rodrigues_fd",
    "03_renderer_autograd_gauss_pose_focal_fd",
    "05_latent_field_omega_moe_bake_equiv",
    "16_standard_ply_roundtrip",
    "22_streaming_image_store_lru_equivalence",
    "23_spatial_hash_knn_and_sim3_umeyama",
    "24_frustum_culled_latent_field_equiv",
    "25_sparse_tile_renderer_equivalence",
    "28_doctor_and_large_presets",
    "29_colab_gsplat_compat_and_portable_resume",
    "30_chunked_transition_weights_and_stratified_witness",
    "31_progressive_sh_opacity_damping_and_midstep_resume",
    "33_public_benchmark_strict_image_only_filter",
    "34_highres_sensory_cap_and_balanced_unbounded_blocks",
    "35_unbounded_scale_guard_and_needle_reg",
    "36_streamed_ply_frustum_and_multiblock_camera_lock",
    "37_vectorized_ba_sim3_graph_and_large_world_partition",
    "38_hardware_auto_profile_batched_render_and_trackbank_equiv",
    "39_focal_ba_opacity_guard_and_batched_heldout",
    "40_builtin_diagnostics_summary",
    "41_colmap_bin_parser_and_eval_poses",
    "42_rootsift_subpixel_and_lm_schur_ba",
    "43_mcmc_relocation_and_ultra_preset",
    "44_cloud_viewer_orbit_and_compressed_ply",
    "45_cross_world_merge_and_mega_block_context",
    "46_cross_world_overlap_fusion_cpu_ckpt_and_rgb_mode",
    "47_giga_sparse_ba_pcg_prim_sim3_and_ram_cache",
    "48_informative_edge_kruppa_focal_calibration",
    "49_kdtree_tilted_blocks_and_frustum_view_assign",
}


def run_all_invariants(*, fast: bool = False, device: str = "cpu", only: str | None = None) -> None:
    global _VERIFY_DEVICE
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("verify --device cuda requested but CUDA is not available")
        target_dev = torch.device("cuda")
    elif device == "auto":
        target_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        target_dev = torch.device("cpu")

    checks = [
        ("01_se3_exp_log_rodrigues_fd", _check_se3_and_rodrigues),
        ("02_quaternion_ortho_roundtrip", _check_quats),
        ("03_renderer_autograd_gauss_pose_focal_fd", _check_renderer_autograd),
        ("04_renderer_tile_chunk_invariance", _check_chunk_invariance),
        ("05_latent_field_omega_moe_bake_equiv", _check_latent_field_and_bake),
        ("06_modality_agnostic_moe", _check_moe),
        ("07_agem_non_interfering_projection", _check_agem_projection),
        ("08_measured_transition_weight_scale_equiv", _check_transition_weights_scale_equivariance),
        ("09_gmm_crps_and_confidence", _check_gmm_crps_and_confidence),
        ("10_scope_head_grad_isolation", _check_scope_detach),
        ("11_beattape_history_lookback_errata", _check_beattape),
        ("12_jstp_pose_field_v9_forward_backward", _check_pose_field_v9),
        ("13_sensory_encoder_self_supervised", _check_sensory_encoder),
        ("14_e2e_pose_free_alignment_junk_rejection", _check_synthetic_e2e_alignment),
        ("15_consolidator_conflict_and_floater", _check_consolidator_conflict_and_floater),
        ("16_standard_ply_roundtrip", _check_ply_roundtrip),
        ("17_sparse_bundle_adjustment", _check_sparse_bundle_adjustment),
        ("18_adam_state_preserved_and_priority_adc", _check_adam_preserved_and_priority_adc),
        ("19_targeted_reciprocal_write_restores_weights", _check_targeted_reciprocal_write_restores_weights),
        ("20_sensory_global_desc_trained", _check_sensory_global_desc_trained),
        ("21_scene_scale_normalization_and_tile_subbatch", _check_scene_scale_normalization_and_tile_subbatch),
        ("22_streaming_image_store_lru_equivalence", _check_streaming_image_store_lru_equivalence),
        ("23_spatial_hash_knn_and_sim3_umeyama", _check_spatial_hash_knn_and_sim3_umeyama),
        ("24_frustum_culled_latent_field_equiv", _check_frustum_culled_latent_field_equiv),
        ("25_sparse_tile_renderer_equivalence", _check_sparse_tile_renderer_equivalence),
        ("26_hierarchical_multi_world_stitching", _check_hierarchical_multi_world_stitching),
        ("27_spatial_block_consolidation_and_ply_merge", _check_spatial_block_consolidation_and_ply_merge),
        ("28_doctor_and_large_presets", _check_doctor_and_large_presets),
        ("29_colab_gsplat_compat_and_portable_resume", _check_colab_gsplat_compat_and_portable_resume),
        ("30_chunked_transition_weights_and_stratified_witness", _check_chunked_transition_weights_and_stratified_witness),
        ("31_progressive_sh_opacity_damping_and_midstep_resume", _check_progressive_sh_opacity_damping_and_midstep_resume),
        ("32_stage1_and_per_world_hierarchical_resume", _check_stage1_and_per_world_hierarchical_resume),
        ("33_public_benchmark_strict_image_only_filter", _check_public_benchmark_strict_image_only_filter),
        ("34_highres_sensory_cap_and_balanced_unbounded_blocks", _check_highres_sensory_cap_and_balanced_unbounded_blocks),
        ("35_unbounded_scale_guard_and_needle_reg", _check_unbounded_scale_guard_and_needle_reg),
        ("36_streamed_ply_frustum_and_multiblock_camera_lock", _check_streamed_ply_frustum_and_multiblock_camera_lock),
        ("37_vectorized_ba_sim3_graph_and_large_world_partition", _check_vectorized_ba_sim3_graph_and_large_world_partition),
        ("38_hardware_auto_profile_batched_render_and_trackbank_equiv", _check_hardware_auto_profile_batched_render_and_trackbank_equiv),
        ("39_focal_ba_opacity_guard_and_batched_heldout", _check_focal_ba_opacity_guard_and_batched_heldout),
        ("40_builtin_diagnostics_summary", _check_builtin_diagnostics_summary),
        ("41_colmap_bin_parser_and_eval_poses", _check_colmap_bin_parser_and_eval_poses),
        ("42_rootsift_subpixel_and_lm_schur_ba", _check_rootsift_subpixel_and_lm_schur_ba),
        ("43_mcmc_relocation_and_ultra_preset", _check_mcmc_relocation_and_ultra_preset),
        ("44_cloud_viewer_orbit_and_compressed_ply", _check_cloud_viewer_orbit_and_compressed_ply),
        ("45_cross_world_merge_and_mega_block_context", _check_cross_world_merge_and_mega_block_context),
        ("46_cross_world_overlap_fusion_cpu_ckpt_and_rgb_mode", _check_cross_world_overlap_fusion_cpu_ckpt_and_rgb_mode),
        ("47_giga_sparse_ba_pcg_prim_sim3_and_ram_cache", _check_giga_sparse_ba_pcg_prim_sim3_and_ram_cache),
        ("48_informative_edge_kruppa_focal_calibration", _check_informative_edge_kruppa_focal_calibration),
        ("49_kdtree_tilted_blocks_and_frustum_view_assign", _check_kdtree_tilted_blocks_and_frustum_view_assign),
    ]
    tokens = [t.strip().lower() for t in only.split(",") if t.strip()] if only else []
    if fast and tokens:
        checks = [
            (name, fn)
            for name, fn in checks
            if (name in _FAST_INVARIANTS) or any(tok in name.lower() for tok in tokens)
        ]
    elif tokens:
        checks = [(name, fn) for name, fn in checks if any(tok in name.lower() for tok in tokens)]
    elif fast:
        checks = [(name, fn) for name, fn in checks if name in _FAST_INVARIANTS]

    prev_dev = _VERIFY_DEVICE
    _VERIFY_DEVICE = target_dev
    try:
        for name, fn in checks:
            fn()
            print(f"PASS {name}", flush=True)
    finally:
        _VERIFY_DEVICE = prev_dev
    tag = "FAST " if fast else ""
    print(f"ALL {len(checks)}/{len(checks)} {tag}INVARIANTS PASSED ON {target_dev.type.upper()}.", flush=True)


if __name__ == "__main__":
    run_all_invariants()
