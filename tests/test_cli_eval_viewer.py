"""CLI presets, COLMAP offline pose eval, diagnostics, orbit video, compressed viewer & strict image-only benchmark filter."""
import json
from pathlib import Path
import struct
import tempfile
import zipfile

import numpy as np
from PIL import Image
import torch

from ..config import PRESETS, get_preset_config
from ..core.geometry import rodrigues_to_mat, rotmat_to_quat, se3_from_rt
from ..eval import eval_poses, run_diagnostics
from ..field import export_compressed_ply, save_standard_ply, save_transforms_json
from ..scripts.fetch_public_benchmark import extract_strict_images_from_zip, unpack_image_tar
from ..train import get_backend_diagnostics
from ..viewer import render_orbit_video


def _write_minimal_colmap_sparse(sparse_dir: Path, poses_w2c: list[torch.Tensor], fx: float, w: int, h: int) -> None:
    sparse_dir.mkdir(parents=True, exist_ok=True)
    # cameras.bin: 1 PINHOLE camera (model_id=1)
    with open(sparse_dir / "cameras.bin", "wb") as f:
        f.write(struct.pack("<Q", 1))
        f.write(struct.pack("<IiQQ4d", 1, 1, w, h, fx, fx, 0.5 * w, 0.5 * h))
    # images.bin
    with open(sparse_dir / "images.bin", "wb") as f:
        f.write(struct.pack("<Q", len(poses_w2c)))
        for idx, T in enumerate(poses_w2c):
            q = rotmat_to_quat(T[:3, :3]).cpu().numpy()
            t = T[:3, 3].cpu().numpy()
            f.write(struct.pack("<I4d3dI", idx + 1, float(q[0]), float(q[1]), float(q[2]), float(q[3]), float(t[0]), float(t[1]), float(t[2]), 1))
            f.write(f"img_{idx:02d}.png\x00".encode("utf-8"))
            f.write(struct.pack("<Q", 0))
    # points3D.bin (empty)
    with open(sparse_dir / "points3D.bin", "wb") as f:
        f.write(struct.pack("<Q", 0))


def test_presets_and_doctor(dev: torch.device) -> None:
    for name in ("smoke", "standard", "ultra", "high_density", "mega", "cpu_smoke", "low_gpu", "full", "giga"):
        cfg = get_preset_config(name)
        assert cfg.max_gaussians > 0 and cfg.consolidation_steps > 0
    # Hard architectural invariant: all production presets enforce zero image downscaling!
    for name in ("standard", "ultra", "high_density", "mega", "giga"):
        cfg = get_preset_config(name)
        assert cfg.image_width == 0 and cfg.image_height == 0 and cfg.coarse_warmup_frac == 0.0, f"{name} broke zero-downscaling invariant!"
    diag = get_backend_diagnostics()
    assert "torch_version" in diag and "cuda_available" in diag


def test_colmap_eval_poses_and_diagnostics(dev: torch.device) -> None:
    torch.manual_seed(40)
    w, h, fx = 96, 64, 88.0
    K = torch.tensor([[fx, 0.0, 48.0], [0.0, fx, 32.0], [0.0, 0.0, 1.0]])
    poses_gt = []
    for i in range(6):
        ang = 0.55 * float(i)
        R = rodrigues_to_mat(torch.tensor([0.05 * i, 0.25 * (i - 2), 0.02 * i]))
        c = torch.tensor([2.0 * float(np.sin(ang)), 0.45 * float(np.cos(1.7 * ang)), -3.0 + 0.8 * float(np.cos(ang))])
        poses_gt.append(se3_from_rt(R, -(R @ c)))

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        img_dir = td_p / "images"
        img_dir.mkdir()
        for i in range(6):
            Image.fromarray(np.full((h, w, 3), 100 + 10 * i, dtype=np.uint8)).save(img_dir / f"img_{i:02d}.png")
        ref_dir = td_p / "eval_ref" / "sparse0"
        _write_minimal_colmap_sparse(ref_dir, poses_gt, fx, w, h)

        # Apply arbitrary Sim(3) similarity transform to predicted poses -> eval_poses must recover <0.1 deg error
        R_s = rodrigues_to_mat(torch.tensor([0.4, -0.6, 0.3]))
        t_s = torch.tensor([2.0, -1.5, 0.8])
        s_s = 2.3
        poses_pred = []
        for T in poses_gt:
            c_g = -(T[:3, :3].t() @ T[:3, 3])
            R_p = T[:3, :3] @ R_s.t()
            c_p = s_s * (R_s @ c_g) + t_s
            poses_pred.append(se3_from_rt(R_p, -(R_p @ c_p)))

        run_dir = td_p / "run"
        tf_p = save_transforms_json(run_dir / "transforms.json", poses_pred, K, [f"img_{i:02d}.png" for i in range(6)], [True] * 6, w, h)
        pe = eval_poses(tf_p, ref_dir)
        assert pe["rot_err_deg_median"] < 0.05 and pe["abs_focal_rel_err_pct"] < 0.1

        # Built-in diagnostics + orbit video + compressed PLY
        baked = {
            "means": torch.randn(128, 3) * 0.5 + torch.tensor([0.0, 0.0, 2.5]),
            "quats": torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(128, 4).clone(),
            "log_scales": torch.full((128, 3), -2.2),
            "opacity_logits": torch.full((128, 1), 1.2),
            "sh_dc": torch.zeros((128, 1, 3)),
            "sh_rest": torch.zeros((128, 3, 3)),
        }
        ply_p = save_standard_ply(run_dir / "scene.ply", baked)
        (run_dir / "report.json").write_text(json.dumps({"resolution": [w, h], "focal_px_initial": fx, "focal_px_final": fx, "config": {"holdout_every": 3}}), encoding="utf-8")
        d_res = run_diagnostics(run_dir, img_dir, device=str(dev))
        assert d_res["gaussian_distribution_health"]["num_gaussians"] == 128
        assert d_res["heldout_attribution"]["evaluated"] and "diagnosis_hint" in d_res["heldout_attribution"]

        cp = run_dir / "scene.compressed.ply"
        export_compressed_ply(ply_p, cp, chunk_size=64, sh_degree=1)
        orb = render_orbit_video(cp, tf_p, run_dir / "orbit.mp4", width=64, height=48, fps=10, frames=6, device=str(dev))
        assert Path(orb["out_mp4"]).is_file() and orb["frames"] == 6


def test_strict_image_only_benchmark_filter(dev: torch.device) -> None:
    _ = dev
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        z_path = td_p / "mock_360.zip"
        with zipfile.ZipFile(z_path, "w") as zf:
            img_bytes = (td_p / "tmp.jpg")
            Image.fromarray(np.full((16, 16, 3), 128, dtype=np.uint8)).save(img_bytes)
            raw_jpg = img_bytes.read_bytes()
            zf.writestr("garden/images/DSC0001.JPG", raw_jpg)
            zf.writestr("garden/images/DSC0002.JPG", raw_jpg)
            zf.writestr("garden/sparse/0/cameras.bin", b"COLMAP_LEAK")
            zf.writestr("garden/poses_bounds.npy", b"POSE_LEAK")
        out_tars = td_p / "tars"
        res = extract_strict_images_from_zip(z_path, scenes=["garden"], out_datasets_dir=out_tars)
        assert "garden" in res and res["garden"][1] == 2
        out_stage = td_p / "staged" / "garden"
        n_unpacked = unpack_image_tar(res["garden"][0], out_stage)
        assert n_unpacked == 2
        extracted = [p.name for p in out_stage.rglob("*") if p.is_file()]
        assert len(extracted) == 2 and all(n.lower().endswith((".jpg", ".jpeg", ".png")) for n in extracted)


TESTS: list[tuple[str, object, bool]] = [
    ("cli_presets_and_doctor", test_presets_and_doctor, True),
    ("cli_colmap_eval_diagnostics_orbit", test_colmap_eval_poses_and_diagnostics, True),
    ("cli_benchmark_strict_image_only", test_strict_image_only_benchmark_filter, True),
]
