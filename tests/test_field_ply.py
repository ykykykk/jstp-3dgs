"""Field representation (ExplicitGaussianField), radial undistortion & standard/compressed PLY I/O invariants."""
from pathlib import Path
import tempfile

import torch

from ..core.data import build_radial_undistort_grid, undistort_rgb_hwc
from ..core.geometry import se3_exp
from ..field import (
    ExplicitGaussianField,
    PlyMemmapReader,
    clean_and_orient_ply_for_export,
    export_compressed_ply,
    inspect_ply_header_stats,
    load_compressed_ply,
    load_ply_frustum_subset,
    load_standard_ply,
    merge_ply_shards,
    save_standard_ply,
    save_transforms_json,
)
from ..train.losses import _field_radial_coeffs
from ..train.renderer import render_gaussians


def test_explicit_field_and_radial_undistort(dev: torch.device) -> None:
    torch.manual_seed(20)
    n = 64
    m = torch.randn(n, 3, device=dev) * 0.5 + torch.tensor([0.0, 0.0, 3.0], device=dev)
    q = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=dev).expand(n, 4).clone()
    ls = torch.full((n, 3), -2.2, device=dev)
    op = torch.full((n, 1), 0.8, device=dev)
    dc = torch.randn(n, 1, 3, device=dev) * 0.4
    K = torch.tensor([[72.0, 0.0, 32.0], [0.0, 72.0, 24.0], [0.0, 0.0, 1.0]], device=dev)
    T = se3_exp(torch.tensor([0.02, -0.05, 0.01, 0.1, -0.05, 0.2], device=dev))

    ef = ExplicitGaussianField(m, q, ls, op, dc, num_views=4, init_focal=72.0, sh_degree=2, k1=-0.05, k2=0.01).to(dev)
    assert abs(ef.k1 - (-0.05)) < 1e-6 and abs(ef.k2 - 0.01) < 1e-6
    rc = _field_radial_coeffs(ef, 2, dev)
    assert rc is not None and rc.shape == (2, 6)
    assert abs(float(rc[0, 0].item()) - (-0.05)) < 1e-6 and abs(float(rc[1, 1].item()) - 0.01) < 1e-6
    ef_zero = ExplicitGaussianField(m[:4], q[:4], ls[:4], op[:4], dc[:4], num_views=4, init_focal=72.0, sh_degree=2).to(dev)
    assert _field_radial_coeffs(ef_zero, 2, dev) is None
    ef.set_view_pose_w2c(0, T)
    assert float((ef.view_pose_w2c(0) - T).abs().max().item()) < 1e-4
    ck = ef.checkpoint_payload_cpu()
    ef2 = ExplicitGaussianField(m[:4], q[:4], ls[:4], op[:4], dc[:4], num_views=4, init_focal=50.0, sh_degree=2).to(dev)
    ef2.load_checkpoint_payload(ck, dev)
    assert ef2.num_gaussians == n and float((ef2.means - ef.means).abs().max().item()) < 1e-6
    r_a = render_gaussians(*ef.render_attributes(), T, K, 64, 48, sh_degree=2).rgb
    r_b = render_gaussians(*ef2.render_attributes(), T, K, 64, 48, sh_degree=2).rgb
    assert float((r_a - r_b).abs().max().item()) < 1e-5

    # Radial undistortion identity (k1=k2=0) and non-trivial barrel distortion roundtrip check
    img = torch.rand((48, 64, 3), device=dev)
    g0 = build_radial_undistort_grid(64, 48, 72.0, 72.0, 32.0, 24.0, 0.0, 0.0, device=dev)
    assert float((undistort_rgb_hwc(img, g0) - img).abs().max().item()) < 1e-5
    g1 = build_radial_undistort_grid(64, 48, 72.0, 72.0, 32.0, 24.0, -0.15, 0.02, device=dev)
    u1 = undistort_rgb_hwc(img, g1)
    assert u1.shape == img.shape and torch.isfinite(u1).all() and float((u1 - img).abs().mean().item()) > 1e-3


def test_standard_frustum_shard_and_compressed_ply(dev: torch.device) -> None:
    torch.manual_seed(21)
    n = 512
    baked = {
        "means": torch.randn(n, 3) * 1.2 + torch.tensor([0.0, 0.0, 3.0]),
        "quats": torch.nn.functional.normalize(torch.randn(n, 4), dim=-1),
        "log_scales": torch.full((n, 3), -2.3),
        "opacity_logits": torch.randn(n, 1),
        "sh_dc": torch.randn(n, 1, 3) * 0.5,
        "sh_rest": torch.randn(n, 15, 3) * 0.1,
    }
    with tempfile.TemporaryDirectory() as td:
        p1 = save_standard_ply(Path(td) / "s1.ply", {k: v[:256] for k, v in baked.items()})
        p2 = save_standard_ply(Path(td) / "s2.ply", {k: v[256:] for k, v in baked.items()})
        pm, tot = merge_ply_shards([p1, p2], Path(td) / "merged.ply")
        assert tot == n
        loaded = load_standard_ply(pm, device=dev)
        assert float((loaded["means"].cpu() - baked["means"]).abs().max().item()) < 1e-5
        assert float((loaded["sh_rest"].cpu() - baked["sh_rest"]).abs().max().item()) < 1e-5

        stats = inspect_ply_header_stats(pm)
        assert stats["num_gaussians"] == n and stats["all_finite"] and stats["sh_rest_bands"] == 15

        K = torch.tensor([[120.0, 0.0, 64.0], [0.0, 120.0, 48.0], [0.0, 0.0, 1.0]])
        sub = load_ply_frustum_subset(pm, torch.eye(4), K, 128, 96, device=dev)
        assert 0 < sub["means"].size(0) <= n and sub["total_ply_gaussians"] == n
        with PlyMemmapReader(pm) as mm_reader:
            sub_mm = mm_reader.frustum_subset(torch.eye(4), K, 128, 96, device=dev)
        assert sub_mm["means"].shape == sub["means"].shape
        assert float((sub_mm["means"] - sub["means"]).abs().max().item()) < 1e-6

        for deg in (0, 1, 3):
            cp = Path(td) / f"scene_sh{deg}.compressed.ply"
            meta = export_compressed_ply(pm, cp, chunk_size=256, sh_degree=deg)
            assert meta["compression_ratio"] > 3.0 and meta["sh_degree"] == deg
            dec = load_compressed_ply(cp, device=dev)
            assert dec["means"].size(0) == n
            nn_err = float(torch.cdist(dec["means"].cpu(), baked["means"]).min(dim=1).values.max().item())
            assert nn_err < 0.05, f"compressed PLY quantization error too high: {nn_err}"

        tf_p = save_transforms_json(
            Path(td) / "transforms.json", [torch.eye(4)], K, ["0.png"], [True], 128, 96,
            k1=0.0, k2=0.0, undistorted_from=(-0.08, 0.02),
        )
        txt = tf_p.read_text(encoding="utf-8")
        assert '"k1": 0.0' in txt and '"undistorted_from_k1": -0.08' in txt and '"undistorted_from_k2": 0.02' in txt


def test_clean_and_orient_ply_export_aerial_upright(dev: torch.device) -> None:
    import json
    import numpy as np
    from ..core.geometry import rodrigues_to_mat

    torch.manual_seed(29)
    # Build a tilted aerial scene (45 deg pitch + 60 deg roll) with terrain + 16 sky-dome blobs + 40 deep underground floaters
    R_tilt = rodrigues_to_mat(torch.tensor([0.8, 0.55, -0.45], dtype=torch.float32))
    n_terr = 1200
    xy = (torch.rand(n_terr, 2) - 0.5) * 3.0
    z_terr = torch.randn(n_terr, 1) * 0.04
    pts_terr_local = torch.cat((xy, z_terr), dim=1)  # local +Z is up
    # Sky-dome far blobs at radius 15
    pts_sky_local = torch.nn.functional.normalize(torch.randn(16, 3), dim=-1) * 15.0
    # Underground floaters at z = -4.5
    pts_under_local = torch.cat(((torch.rand(40, 2) - 0.5) * 2.0, torch.full((40, 1), -4.5)), dim=1)
    pts_all = torch.cat((pts_terr_local, pts_sky_local, pts_under_local), dim=0) @ R_tilt.t() + torch.tensor([1.5, -2.0, 0.8])
    n_all = pts_all.size(0)
    quats = torch.nn.functional.normalize(torch.randn(n_all, 4), dim=-1)
    ls = torch.cat((torch.full((n_all, 2), -4.5), torch.full((n_all, 1), -9.5)), dim=1)
    ls[n_terr : n_terr + 16, :2] = -1.2  # giant sky-dome blobs
    op = torch.full((n_all, 1), 1.5)
    dc = torch.randn(n_all, 1, 3) * 0.4
    rest = torch.randn(n_all, 15, 3) * 0.05

    # 12 aerial cameras flying on flat local z = +2.5 plane looking down at terrain (4-way oblique + nadir)
    poses_w2c = []
    K = torch.tensor([[120.0, 0.0, 64.0], [0.0, 120.0, 48.0], [0.0, 0.0, 1.0]])
    for i in range(12):
        cx = -1.0 + 2.0 * float(i % 4) / 3.0
        cy = -0.8 + 1.6 * float(i // 4) / 2.0
        c_loc = torch.tensor([cx, cy, 2.5])
        c_w = R_tilt @ c_loc + torch.tensor([1.5, -2.0, 0.8])
        tgt_w = R_tilt @ torch.tensor([cx + 0.3 * ((i % 2) * 2 - 1), cy, 0.0]) + torch.tensor([1.5, -2.0, 0.8])
        fwd = torch.nn.functional.normalize(tgt_w - c_w, dim=0)
        ref = R_tilt @ torch.tensor([1.0 if i % 2 == 0 else 0.0, 0.0 if i % 2 == 0 else 1.0, 0.0])
        right = torch.nn.functional.normalize(torch.linalg.cross(fwd, ref, dim=0), dim=0)
        down = torch.linalg.cross(fwd, right, dim=0)
        R_w2c = torch.stack((right, down, fwd), dim=0)
        T = torch.eye(4)
        T[:3, :3] = R_w2c
        T[:3, 3] = -(R_w2c @ c_w)
        poses_w2c.append(T)

    with tempfile.TemporaryDirectory() as td:
        ply_p = Path(td) / "scene.ply"
        tf_p = Path(td) / "transforms.json"
        save_standard_ply(ply_p, {"means": pts_all, "quats": quats, "log_scales": ls, "opacity_logits": op, "sh_dc": dc, "sh_rest": rest})
        save_transforms_json(tf_p, poses_w2c, K, [f"{i}.png" for i in range(12)], [True] * 12, 128, 96)

        # Render view 0 BEFORE clean/rotate (only terrain splats)
        r_before = render_gaussians(
            pts_all[:n_terr].to(dev), quats[:n_terr].to(dev), ls[:n_terr].to(dev), op[:n_terr].to(dev),
            torch.cat((dc[:n_terr], rest[:n_terr]), dim=1).to(dev),
            poses_w2c[0].to(dev), K.to(dev), 128, 96, sh_degree=3, surface_mode="2dgs",
        ).rgb

        info = clean_and_orient_ply_for_export(ply_p, tf_p, surface_mode="2dgs")
        assert info["is_aerial"] and info["upright_aligned"]
        # All 16 sky-dome blobs and 40 underground floaters must be pruned!
        assert info["num_after"] == n_terr, f"expected {n_terr} kept, got {info}"

        dec = load_standard_ply(ply_p, device=dev)
        tf_obj = json.loads(tf_p.read_text(encoding="utf-8"))
        assert tf_obj.get("upright_aligned") is True and "sim3_applied" not in tf_obj
        # Cameras must now be strictly ABOVE terrain along COLMAP -Y up (cam_y < terrain_y ~ 0)!
        cam_y = [fr["transform_matrix"][1][3] for fr in tf_obj["frames"]]
        assert float(np.median(cam_y)) < -2.0, f"cameras not upright (-Y up): med_y={np.median(cam_y)}"
        assert float(dec["means"][:, 1].abs().median().item()) < 0.15
        # scale_2 thickness floor applied (<= 2.31 log-units below s0/s1)
        s01_min = torch.minimum(dec["log_scales"][:, 0], dec["log_scales"][:, 1])
        assert float((s01_min - dec["log_scales"][:, 2]).max().item()) <= 2.35

        # Rendered image from transformed view 0 must match pre-rotation render cleanly!
        c2w0 = torch.tensor(tf_obj["frames"][0]["transform_matrix"], device=dev, dtype=torch.float32)
        T0_new = torch.linalg.inv(c2w0)
        sh_new = torch.cat((dec["sh_dc"], dec["sh_rest"]), dim=1)
        r_after = render_gaussians(
            dec["means"], dec["quats"], dec["log_scales"], dec["opacity_logits"], sh_new,
            T0_new, K.to(dev), 128, 96, sh_degree=3, surface_mode="2dgs",
        ).rgb
        diff = float((r_after - r_before).abs().mean().item())
        assert diff < 0.01, f"upright SH+quat rotation render mismatch: mean_abs_diff={diff}"

        # Idempotency guard: running clean_and_orient_ply_for_export a second time must NOT re-rotate
        info2 = clean_and_orient_ply_for_export(ply_p, tf_p, surface_mode="2dgs")
        assert info2["upright_aligned"] is False and info2["num_after"] == n_terr

        # Diagnostics pose-drift helper must invert upright_se3_applied back to original Stage-2 pose (< 1e-4 deg)
        from ..eval.diagnostics import _c2w_transforms_to_w2c
        T0_recovered = _c2w_transforms_to_w2c(
            tf_obj["frames"][0]["transform_matrix"],
            dev,
            undo_transforms=[np.asarray(tf_obj["upright_se3_applied"], dtype=np.float64)],
        )
        d_pose = float((T0_recovered - poses_w2c[0].to(dev)).abs().max().item())
        assert d_pose < 1e-4, f"diagnostics undo_transforms mismatch: max_abs={d_pose}"


TESTS: list[tuple[str, object, bool]] = [
    ("field_explicit_and_radial_undistort", test_explicit_field_and_radial_undistort, True),
    ("field_ply_memmap_frustum_compressed", test_standard_frustum_shard_and_compressed_ply, True),
    ("field_clean_and_orient_ply_export", test_clean_and_orient_ply_export_aerial_upright, True),
]
