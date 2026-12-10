"""Invariants for trained multi-level precision native 3DGS PLY export (importance, spatial skeleton, training > naive prune)."""
from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from ..core.data import load_image_set
from ..field.ply_io import (
    _read_ply_header,
    inspect_ply_header_stats,
    load_standard_ply,
    save_standard_ply,
    save_transforms_json,
)
from ..train.lod_export import (
    _LodImagePyramid,
    _compute_image_edge_weights,
    _compute_progressive_schedule,
    _nyquist_max_side_for_tier,
    _recycle_dead_splats_in_place,
    compute_gaussian_importance,
    export_trained_ply_lods,
    parse_lod_specs,
    select_pruned_indices,
)
from ..train.renderer import C0, psnr_from_rgb, render_gaussians


def test_lod_spec_parser(dev: torch.device) -> None:
    # Auto pyramid across Garden (3.27M), DJI (14.2M), and small smoke (1,200)
    sp_dji = parse_lod_specs("auto", 14_193_135, src_sh_degree=3, is_cuda=True, is_ultrares=True)
    assert [s.target_gaussians for s in sp_dji] == [2_000_000, 600_000, 180_000, 50_000], sp_dji
    assert [s.sh_degree for s in sp_dji] == [3, 2, 1, 1], sp_dji

    sp_garden = parse_lod_specs("auto", 3_267_154, src_sh_degree=3, is_cuda=True)
    assert len(sp_garden) == 4
    assert all(sp_garden[i].target_gaussians > sp_garden[i + 1].target_gaussians for i in range(3))
    assert sp_garden[-1].target_gaussians < 40_000

    sp_smoke = parse_lod_specs("auto", 1_200, src_sh_degree=2, is_cuda=False)
    assert len(sp_smoke) >= 2 and all(s.sh_degree <= 2 for s in sp_smoke)

    # Custom mixed syntax: named + counts + explicit SH + percentage
    sp_custom = parse_lod_specs("tiny=1%:sh0,med=250k:sh2,hi=1m:sh3", 3_000_000, src_sh_degree=3)
    assert [s.name for s in sp_custom] == ["hi", "med", "tiny"], sp_custom
    assert [s.target_gaussians for s in sp_custom] == [1_000_000, 250_000, 30_000], sp_custom
    assert [s.sh_degree for s in sp_custom] == [3, 2, 0], sp_custom

    # Global SH override
    sp_ov = parse_lod_specs("20%,5%", 100_000, src_sh_degree=3, sh_degree_override=0)
    assert all(s.sh_degree == 0 for s in sp_ov)

    # Progressive schedule avoids wasted tiny first-hop while inserting smooth <=3.5x cascades on huge jumps
    hops_g = _compute_progressive_schedule(3_267_154, 30_000, max_ratio_per_hop=3.5, vram_cap_n=3_000_000)
    assert hops_g[-1] == 30_000 and hops_g[0] < 1_500_000 and len(hops_g) >= 3, hops_g
    hops_d = _compute_progressive_schedule(14_193_135, 50_000, max_ratio_per_hop=3.5, vram_cap_n=3_500_000)
    assert hops_d[0] == 3_500_000 and hops_d[-1] == 50_000 and all(hops_d[i] > hops_d[i + 1] for i in range(len(hops_d) - 1)), hops_d
    # 14.2M -> 2.0M (7.1x) must insert an intermediate 3.5M stabilization hop
    hops_d1 = _compute_progressive_schedule(14_193_135, 2_000_000, max_ratio_per_hop=3.5, vram_cap_n=3_500_000)
    assert hops_d1 == [3_500_000, 2_000_000], hops_d1

    # Epoch-driven steps & Nyquist full-frame resolution tiers on ultrares 45MP vs normal-res <=4MP
    sp_dji_ep = parse_lod_specs("auto", 14_193_135, src_sh_degree=3, is_cuda=True, is_ultrares=True, num_train_views=442)
    assert all(s.steps >= 900 for s in sp_dji_ep), sp_dji_ep
    assert _nyquist_max_side_for_tier(2_000_000, 8192, 5460) == 2048
    assert _nyquist_max_side_for_tier(600_000, 8192, 5460) == 1536
    assert _nyquist_max_side_for_tier(180_000, 8192, 5460) == 1280
    assert _nyquist_max_side_for_tier(50_000, 8192, 5460) == 1024
    assert _nyquist_max_side_for_tier(50_000, 1297, 840) == 0


def _look_at_w2c(eye: torch.Tensor, target: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    fwd = F.normalize(target - eye, dim=0)
    right = F.normalize(torch.linalg.cross(fwd, up), dim=0)
    down = F.normalize(torch.linalg.cross(fwd, right), dim=0)
    c2w = torch.eye(4, dtype=torch.float32)
    c2w[:3, 0] = right
    c2w[:3, 1] = down
    c2w[:3, 2] = fwd
    c2w[:3, 3] = eye
    return torch.linalg.inv(c2w)


def _make_synthetic_scene(dev: torch.device, *, n_grid: int = 18, n_views: int = 8):
    """Build a textured multi-color curved 3D patch with well-conditioned orbiting cameras."""
    g = torch.Generator(device="cpu").manual_seed(123)
    u = torch.linspace(-1.0, 1.0, n_grid)
    v = torch.linspace(-0.75, 0.75, n_grid)
    uu, vv = torch.meshgrid(u, v, indexing="ij")
    uu_f, vv_f = uu.reshape(-1), vv.reshape(-1)
    zz_f = 0.12 * torch.sin(2.5 * uu_f) * torch.cos(2.0 * vv_f)
    means = torch.stack((uu_f, vv_f, zz_f), dim=-1)
    n = int(means.size(0))

    quats = torch.zeros((n, 4), dtype=torch.float32)
    quats[:, 0] = 1.0
    log_scales = torch.full((n, 3), math.log(0.085), dtype=torch.float32)
    log_scales[:, 2] = math.log(0.020)
    opacity_logits = torch.full((n, 1), 2.2, dtype=torch.float32)

    # High-contrast checkerboard + smooth gradient RGB so both coverage and contrast are tested
    r = 0.5 + 0.42 * torch.sin(4.5 * uu_f + 0.5)
    gr = 0.5 + 0.42 * torch.cos(4.0 * vv_f - 0.3)
    b = 0.25 + 0.55 * (((torch.floor(uu_f * 3.0) + torch.floor(vv_f * 3.0)) % 2.0) > 0.5).float()
    rgb = torch.stack((r, gr, b), dim=-1).clamp(0.05, 0.95)
    sh_dc = ((rgb - 0.5) / C0).unsqueeze(1)
    sh_rest = (torch.randn((n, 15, 3), generator=g) * 0.02).float()

    w, h = 96, 72
    fx = 92.0
    K = torch.tensor([[fx, 0.0, 0.5 * w], [0.0, fx, 0.5 * h], [0.0, 0.0, 1.0]], dtype=torch.float32)
    poses: list[torch.Tensor] = []
    for i in range(n_views):
        ang = -0.55 + 1.10 * (float(i) / float(max(1, n_views - 1)))
        elev = 0.20 * math.sin(2.0 * math.pi * float(i) / float(n_views))
        eye = torch.tensor([2.6 * math.sin(ang), elev, 2.6 * math.cos(ang)], dtype=torch.float32)
        T = _look_at_w2c(eye, torch.zeros(3), torch.tensor([0.0, -1.0, 0.0])).to(dev)
        poses.append(T)
    return (
        means.to(dev), quats.to(dev), log_scales.to(dev), opacity_logits.to(dev),
        sh_dc.to(dev), sh_rest.to(dev), poses, K.to(dev), w, h,
    )


def test_lod_importance_and_spatial_pruning(dev: torch.device) -> None:
    means, quats, ls, op, sh_dc, sh_rest, poses, K, w, h = _make_synthetic_scene(dev, n_grid=12, n_views=6)
    n_vis_gt = int(means.size(0))

    # Append 40 Gaussians strictly behind all cameras (z > +6.0 while cameras sit at z ~ 2.6 looking at origin)
    n_behind = 40
    g = torch.Generator(device="cpu").manual_seed(99)
    m_behind = torch.stack((
        torch.randn(n_behind, generator=g) * 0.5,
        torch.randn(n_behind, generator=g) * 0.5,
        torch.full((n_behind,), 6.5),
    ), dim=-1).to(dev)
    q_behind = torch.zeros((n_behind, 4), device=dev)
    q_behind[:, 0] = 1.0
    ls_behind = torch.full((n_behind, 3), math.log(0.10), device=dev)
    op_behind = torch.full((n_behind, 1), 3.0, device=dev)
    dc_behind = torch.zeros((n_behind, 1, 3), device=dev)

    m_all = torch.cat((means, m_behind), dim=0)
    q_all = torch.cat((quats, q_behind), dim=0)
    ls_all = torch.cat((ls, ls_behind), dim=0)
    op_all = torch.cat((op, op_behind), dim=0)
    dc_all = torch.cat((sh_dc, dc_behind), dim=0)

    info = compute_gaussian_importance(
        m_all, q_all, ls_all, op_all, dc_all, poses, K, w, h,
        surface_mode="3dgs", backend="auto", score_max_side=96,
    )
    imp = info["importance"]
    assert torch.isfinite(imp).all(), "importance contains non-finite values"
    # Behind-camera Gaussians must have exact 0.0 importance!
    assert float(imp[n_vis_gt:].max().item()) == 0.0, f"behind-camera Gaussians got non-zero importance: {imp[n_vis_gt:].max().item()}"
    # Majority of front-surface Gaussians must have strictly positive importance
    assert float((imp[:n_vis_gt] > 0.0).float().mean().item()) > 0.85

    # Spatial-skeleton + top-K pruning must keep zero behind-camera points and cover all 4 XY quadrants
    keep = select_pruned_indices(imp, m_all, op_all, target_n=60, spatial_anchor_frac=0.25)
    assert int(keep.numel()) == 60
    assert int((keep >= n_vis_gt).sum().item()) == 0, "pruner selected invisible behind-camera Gaussians"
    kept_xy = m_all[keep, :2]
    q1 = bool(((kept_xy[:, 0] >= 0) & (kept_xy[:, 1] >= 0)).any().item())
    q2 = bool(((kept_xy[:, 0] < 0) & (kept_xy[:, 1] >= 0)).any().item())
    q3 = bool(((kept_xy[:, 0] < 0) & (kept_xy[:, 1] < 0)).any().item())
    q4 = bool(((kept_xy[:, 0] >= 0) & (kept_xy[:, 1] < 0)).any().item())
    assert q1 and q2 and q3 and q4, "spatial coverage guard missed a quadrant"

    # Edge-weighted importance scoring: edge map has mean ~1.0 and prioritizes high-contrast edges over flat zones
    syn_img = torch.full((48, 64, 3), 0.35, device=dev, dtype=torch.float32)
    syn_img[:, 32:, :] = 0.85
    ew = _compute_image_edge_weights(syn_img, boost=1.6)
    assert abs(float(ew.mean().item()) - 1.0) < 1e-3
    assert float(ew[:, 31].mean().item()) > 2.0 * float(ew[:, 8].mean().item())

    info_e = compute_gaussian_importance(
        m_all, q_all, ls_all, op_all, dc_all, poses, K, w, h,
        surface_mode="3dgs", backend="auto", score_max_side=96,
        rgb_fetcher=(lambda _vi, sw, sh, d: F.interpolate(syn_img.permute(2, 0, 1).unsqueeze(0), size=(sh, sw), mode="area")[0].permute(1, 2, 0).to(d)),
        edge_boost=1.6,
    )
    assert torch.isfinite(info_e["importance"]).all()
    assert float(info_e["importance"][n_vis_gt:].max().item()) == 0.0

    # Aerial 2D horizontal ground-footprint skeleton keeps full horizontal spread even when one corner dominates importance
    gx, gz = torch.meshgrid(torch.linspace(-10.0, 10.0, 20, device=dev), torch.linspace(-10.0, 10.0, 20, device=dev), indexing="ij")
    pts_aer = torch.stack((gx.reshape(-1), torch.zeros_like(gx.reshape(-1)), gz.reshape(-1)), dim=-1)
    # Give high importance strictly to quadrant (+X, +Z) and small positive importance elsewhere
    imp_aer = torch.where((pts_aer[:, 0] > 0) & (pts_aer[:, 2] > 0), torch.full((400,), 10.0, device=dev), torch.full((400,), 0.1, device=dev))
    op_aer = torch.full((400, 1), 2.0, device=dev)
    keep_aer = select_pruned_indices(
        imp_aer, pts_aer, op_aer, target_n=120, spatial_anchor_frac=0.40,
        is_aerial=True, up_vec=torch.tensor([0.0, -1.0, 0.0], device=dev),
    )
    assert int(keep_aer.numel()) == 120
    ka_xz = pts_aer[keep_aer][:, [0, 2]]
    assert bool(((ka_xz[:, 0] < -4.0) & (ka_xz[:, 1] < -4.0)).any().item()), "aerial 2D skeleton lost (-X,-Z) corner"
    assert bool(((ka_xz[:, 0] > 4.0) & (ka_xz[:, 1] < -4.0)).any().item()), "aerial 2D skeleton lost (+X,-Z) corner"
    assert bool(((ka_xz[:, 0] < -4.0) & (ka_xz[:, 1] > 4.0)).any().item()), "aerial 2D skeleton lost (-X,+Z) corner"


def test_lod_trained_native_ply_export_and_distillation(dev: torch.device) -> None:
    means, quats, ls, op, sh_dc, sh_rest, poses, K, w, h = _make_synthetic_scene(dev, n_grid=16, n_views=8)
    sh_full = torch.cat((sh_dc, sh_rest), dim=1)

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        img_dir = root / "images"
        img_dir.mkdir(parents=True, exist_ok=True)
        names: list[str] = []
        gt_imgs: list[torch.Tensor] = []
        with torch.no_grad():
            for i, T in enumerate(poses):
                out = render_gaussians(
                    means, quats, ls, op, sh_full, T, K, w, h,
                    sh_degree=3, bg_color=torch.zeros(3, device=dev), need_depth=False,
                    backend="auto", surface_mode="3dgs",
                )
                rgb_cpu = out.rgb.detach().clamp(0.0, 1.0).cpu()
                gt_imgs.append(rgb_cpu)
                nm = f"view_{i:03d}.png"
                names.append(nm)
                Image.fromarray((rgb_cpu.numpy() * 255.0).round().astype(np.uint8)).save(img_dir / nm)

        ply_src = root / "scene.ply"
        tf_src = root / "transforms.json"
        save_standard_ply(
            ply_src,
            {
                "means": means, "quats": quats, "log_scales": ls,
                "opacity_logits": op, "sh_dc": sh_dc, "sh_rest": sh_rest,
            },
        )
        save_transforms_json(tf_src, poses, K, names, [True] * len(poses), w, h)

        # Baseline: naive untrained opacity top-K pruning to 48 Gaussians (no fine-tuning!)
        naive_idx = torch.topk(op.reshape(-1), k=48, largest=True).indices
        naive_psnrs = []
        with torch.no_grad():
            for i, T in enumerate(poses):
                o_n = render_gaussians(
                    means[naive_idx], quats[naive_idx], ls[naive_idx], op[naive_idx], sh_dc[naive_idx],
                    T, K, w, h, sh_degree=0, bg_color=torch.zeros(3, device=dev), need_depth=False,
                    backend="auto", surface_mode="3dgs",
                )
                naive_psnrs.append(psnr_from_rgb(o_n.rgb.cpu(), gt_imgs[i]))
        naive_48_psnr = sum(naive_psnrs) / len(naive_psnrs)

        # 1. Real-image trained multi-level native PLY export (SH2 -> SH1 -> SH0)
        lod_dir = root / "lods_real"
        rep = export_trained_ply_lods(
            ply_src, tf_src, lod_dir,
            images_dir=img_dir,
            levels="med=128:sh2,low=80:sh1,tiny=48:sh0",
            steps=45,
            surface_mode="3dgs",
            device=dev.type,
            holdout_every=4,
            seed=42,
        )
        assert rep["status"] == "ok"
        assert rep["format"] == "native_3dgs_ply"
        assert rep["supervision_mode"] == "real_images"
        assert len(rep["levels"]) == 3
        assert (lod_dir / "lods_report.json").is_file()
        assert rep["comparison_png"] and Path(rep["comparison_png"]).is_file()

        expected = [("med", 128, 2, 8), ("low", 80, 1, 3), ("tiny", 48, 0, 0)]
        prev_bytes = ply_src.stat().st_size
        tiny_train_psnr = None
        for lv, (exp_nm, exp_n, exp_sh, exp_bands) in zip(rep["levels"], expected, strict=True):
            assert lv["name"] == exp_nm
            p_lv = Path(lv["ply"])
            assert p_lv.is_file()
            # Strictly native standard 3DGS PLY (element vertex + float x/y/z/opacity/scale/rot)
            n_hdr, props_hdr, _ = _read_ply_header(p_lv)
            assert n_hdr == exp_n and "x" in props_hdr and "opacity" in props_hdr and "rot_0" in props_hdr
            st = inspect_ply_header_stats(p_lv)
            assert st["all_finite"], f"non-finite values in {p_lv.name}"
            assert st["num_gaussians"] == exp_n, f"expected {exp_n}, got {st['num_gaussians']}"
            assert st["sh_rest_bands"] == exp_bands, f"expected {exp_bands} SH rest bands for SH{exp_sh}, got {st['sh_rest_bands']}"
            cur_bytes = p_lv.stat().st_size
            assert cur_bytes < prev_bytes, f"file size did not decrease: {cur_bytes} >= {prev_bytes}"
            prev_bytes = cur_bytes
            # Round-trip load check
            dec = load_standard_ply(p_lv, device=dev)
            assert int(dec["means"].size(0)) == exp_n
            assert lv["heldout_psnr"] is not None
            if exp_nm == "tiny":
                tiny_train_psnr = float(lv["train_psnr"])

        assert tiny_train_psnr is not None
        assert tiny_train_psnr > naive_48_psnr + 1.5, (
            f"Trained tiny LOD ({tiny_train_psnr:.2f} dB) did not clearly beat naive pruning ({naive_48_psnr:.2f} dB)"
        )

        # 2. Image-free Teacher-Student Self-Distillation fallback (no --images)
        distill_dir = root / "lods_teacher"
        rep_t = export_trained_ply_lods(
            ply_src, tf_src, distill_dir,
            images_dir=None,
            levels="compact=64:sh1",
            steps=25,
            surface_mode="3dgs",
            device=dev.type,
            seed=42,
        )
        assert rep_t["supervision_mode"] == "teacher_self_distillation"
        assert len(rep_t["levels"]) == 1
        assert rep_t["levels"][0]["train_psnr"] is not None
        p_t = Path(rep_t["levels"][0]["ply"])
        st_t = inspect_ply_header_stats(p_t)
        assert st_t["all_finite"] and st_t["num_gaussians"] == 64 and st_t["sh_rest_bands"] == 3

        # 3. Direct budget-neutral dead-splat recycling check (3DGS & 2DGS)
        from ..field.explicit import ExplicitGaussianField

        for is_2d in (False, True):
            op_mix = op.clone()
            op_mix[:12] = -5.5  # strictly dead (sigmoid(-5.5) < 0.005)
            fld = ExplicitGaussianField(
                means.clone(), quats.clone(), ls.clone(), op_mix, sh_dc.clone(),
                num_views=len(poses), init_focal=float(K[0, 0].item()), sh_degree=1,
            ).to(dev)
            opt_r = torch.optim.Adam(fld.per_gaussian_parameters(), lr=1e-3)
            g_score = torch.linspace(0.01, 1.0, fld.num_gaussians, device=dev)
            n_rec = _recycle_dead_splats_in_place(fld, opt_r, g_score, None, is_2dgs=is_2d, max_swap_frac=0.10)
            assert n_rec >= 12, f"expected >=12 dead splats recycled, got {n_rec}"
            assert torch.isfinite(fld.means.data).all() and torch.isfinite(fld.log_scales.data).all()
            assert torch.isfinite(fld.opacity_logits.data).all()
            assert float((torch.sigmoid(fld.opacity_logits.data[:12]) > 0.05).float().mean().item()) == 1.0

        # 4. 2DGS surface-mode compatibility check (gsplat_2dgs_packed on CUDA / torch_tile on CPU)
        lod_2d = root / "lods_2dgs"
        rep_2d = export_trained_ply_lods(
            ply_src, tf_src, lod_2d,
            images_dir=img_dir,
            levels="compact=96:sh1",
            steps=20,
            surface_mode="2dgs",
            device=dev.type,
            seed=42,
        )
        assert rep_2d["status"] == "ok" and len(rep_2d["levels"]) == 1
        st_2d = inspect_ply_header_stats(Path(rep_2d["levels"][0]["ply"]))
        assert st_2d["all_finite"] and st_2d["num_gaussians"] == 96 and st_2d["sh_rest_bands"] == 3

        # 5. SSIM fp32 safety under outer bfloat16 autocast on smooth constant patches (prevents ex2-mu^2 explosion!)
        if dev.type == "cuda":
            from ..train.renderer import ssim_score_batch

            xs = (torch.full((2, 64, 64, 3), 0.45, device=dev) + 0.002 * torch.randn((2, 64, 64, 3), device=dev)).requires_grad_(True)
            ys = torch.full((2, 64, 64, 3), 0.45, device=dev) + 0.002 * torch.randn((2, 64, 64, 3), device=dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                sm = ssim_score_batch(xs, ys)
            assert float(sm.min().item()) > 0.90 and float(sm.max().item()) <= 1.001, (float(sm.min()), float(sm.max()))
            (1.0 - sm).mean().backward()
            assert xs.grad is not None and torch.isfinite(xs.grad).all() and float(xs.grad.abs().max().item()) < 0.01

        # 6. _LodImagePyramid decode + radial undistortion + activate_resolution + sample_batch + sibling report.json inheritance
        store = load_image_set(img_dir, width=w, height=h, device=dev, streaming=True, cache_ram_mb=128)
        pyr = _LodImagePyramid(
            store, [0, 1, 2, 3],
            orig_w=w, orig_h=h, fl_x=float(K[0, 0].item()), fl_y=float(K[1, 1].item()),
            cx=float(K[0, 2].item()), cy=float(K[1, 2].item()),
            u_k1=-0.04, u_k2=0.01, base_max_side=80, device=dev,
        )
        aw, ah, aK, a_vm = pyr.activate_resolution(64)
        assert aw <= 64 and ah <= 64 and aK.shape == (3, 3) and a_vm is not None and a_vm.shape == (ah, aw)
        b_rgb = pyr.sample_batch([0, 2], dev)
        assert b_rgb.shape == (2, ah, aw, 3) and float(b_rgb.min().item()) >= 0.0 and float(b_rgb.max().item()) <= 1.0
        sc_rgb = pyr.get_rgb_for_score(1, 32, 24, dev)
        assert sc_rgb is not None and sc_rgb.shape == (24, 32, 3)
        pyr.clear()

        # Sibling report.json auto-inheritance (omitted args inherit, explicit args override)
        (root / "report.json").write_text(
            json.dumps({
                "config": {
                    "surface_mode": "2dgs",
                    "use_exposure": True,
                    "transient_robust_loss": True,
                    "holdout_every": 4,
                    "holdout_offset": 0,
                }
            }),
            encoding="utf-8",
        )
        lod_inh = root / "lods_inherit"
        rep_inh = export_trained_ply_lods(
            ply_src, tf_src, lod_inh,
            images_dir=img_dir,
            levels="compact=80:sh1",
            steps=18,
            device=dev.type,
            seed=42,
        )
        assert rep_inh["surface_mode"] == "2dgs"
        assert rep_inh["use_exposure"] is True
        assert rep_inh["transient_robust"] is True
        assert rep_inh["holdout_every"] == 4
        lv0 = rep_inh["levels"][0]
        assert lv0["effective_epochs"] > 0.0 and lv0["footprint_coverage_pct"] > 50.0 and len(lv0["train_resolution"]) == 2
        # Explicit caller override must take precedence over sibling report.json
        lod_ovr = root / "lods_override"
        rep_ovr = export_trained_ply_lods(
            ply_src, tf_src, lod_ovr,
            images_dir=img_dir,
            levels="compact=80:sh1",
            steps=10,
            surface_mode="3dgs",
            use_exposure=False,
            transient_robust=False,
            holdout_every=0,
            device=dev.type,
            seed=42,
        )
        assert rep_ovr["surface_mode"] == "3dgs"
        assert rep_ovr["use_exposure"] is False
        assert rep_ovr["transient_robust"] is False
        assert rep_ovr["holdout_every"] == 0


TESTS = [
    ("lod_spec_parser", test_lod_spec_parser, True),
    ("lod_importance_and_spatial_pruning", test_lod_importance_and_spatial_pruning, True),
    ("lod_trained_native_ply_export", test_lod_trained_native_ply_export_and_distillation, False),
]
