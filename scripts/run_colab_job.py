"""Headless runner for jstp_3dgs on Google Colab CLI / Colab MCP / Linux CUDA shells."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import zipfile

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _has_cuda() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def resolve_dataset_name(
    *,
    dataset_source: str,
    scene: str,
    img_subdir: str,
    drive_dataset_name: str,
) -> str:
    if dataset_source == "mipnerf360":
        clean_sc = scene.strip().lower()
        return f"mipnerf360_{clean_sc}" if img_subdir == "images" else f"mipnerf360_{clean_sc}_{img_subdir}"
    return drive_dataset_name.strip() or "custom_scene"


def build_reconstruct_cmd(
    args: argparse.Namespace,
    *,
    img_dir: Path,
    out_dir: Path,
    python_exe: str = sys.executable,
    has_cuda: bool = True,
) -> list[str]:
    cmd = [
        python_exe,
        "-u",
        "-m",
        "jstp_3dgs",
        "reconstruct",
        "--images",
        str(img_dir),
        "--out",
        str(out_dir),
        "--preset",
        args.preset,
        "--device",
        "cuda" if has_cuda else "cpu",
        "--backend",
        args.backend,
    ]
    if args.resume:
        cmd.append("--resume")
    if args.streaming == "true":
        cmd.append("--streaming")
    elif args.streaming == "false":
        cmd.append("--no-streaming")
    if args.max_images >= 0:
        cmd.extend(["--max-images", str(args.max_images)])
    if args.width > 0:
        cmd.extend(["--width", str(args.width)])
    if args.height > 0:
        cmd.extend(["--height", str(args.height)])
    if args.max_gaussians > 0:
        cmd.extend(["--max-gaussians", str(args.max_gaussians)])
    if args.consolidation_steps > 0:
        cmd.extend(["--consolidation-steps", str(args.consolidation_steps)])
    if args.num_blocks >= 0:
        cmd.extend(["--num-blocks", str(args.num_blocks)])
    if args.block_max_gaussians > 0:
        cmd.extend(["--block-max-gaussians", str(args.block_max_gaussians)])
    if args.local_world_size > 0:
        cmd.extend(["--local-world-size", str(args.local_world_size)])
    if args.holdout_every >= 0:
        cmd.extend(["--holdout-every", str(args.holdout_every)])
    if args.shuffle:
        cmd.append("--shuffle")
    if getattr(args, "no_diagnose", False):
        cmd.append("--no-diagnose")
    if getattr(args, "stop_after_stage2", False):
        cmd.append("--stop-after-stage2")
    return cmd


def _list_images(folder: Path) -> list[Path]:
    return sorted([p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS])


def _resolve_image_dir(root: Path) -> Path:
    if root.is_dir() and _list_images(root):
        return root
    if root.is_dir():
        for d in sorted(p for p in root.iterdir() if p.is_dir()):
            if _list_images(d):
                return d
    return root


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run jstp_3dgs end-to-end inside Google Colab CLI / Colab MCP / Linux CUDA"
    )
    p.add_argument("--drive-root", default="", help="Optional storage root (empty = NVMe-only no-Drive mode)")
    p.add_argument("--runs-root", default="/content/runs")
    p.add_argument("--datasets-root", default="/content/datasets")
    p.add_argument("--wheelhouse-dir", default="/content/wheelhouse")
    p.add_argument("--work-root", default="/content/work")
    p.add_argument("--code-tar", default="")
    p.add_argument("--dataset-source", default="mipnerf360", choices=("mipnerf360", "drive_dataset"))
    p.add_argument("--scene", default="garden")
    p.add_argument("--img-subdir", default="images", choices=("images", "images_2", "images_4", "images_8"))
    p.add_argument("--cache-extra-scenes", default="garden,bicycle")
    p.add_argument("--drive-dataset-name", default="custom_scene")
    p.add_argument("--run-name", default="mipnerf360_garden_l4_v1")
    p.add_argument(
        "--preset",
        default="standard",
        choices=("smoke", "standard", "ultra", "mega", "giga", "cpu_smoke", "low_gpu", "full", "large_scene", "massive_scene"),
    )
    p.add_argument("--backend", default="auto", choices=("auto", "gsplat", "torch_tile"))
    p.add_argument("--verify-mode", default="fast", choices=("fast", "full", "skip"))
    p.add_argument("--verify-device", default="auto", choices=("auto", "cpu", "cuda"))
    p.add_argument("--verify-only", default=None)
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--streaming", default="auto", choices=("auto", "true", "false"))
    p.add_argument("--holdout-every", type=int, default=8)
    p.add_argument("--max-images", type=int, default=-1)
    p.add_argument("--width", type=int, default=0)
    p.add_argument("--height", type=int, default=0)
    p.add_argument("--max-gaussians", type=int, default=0)
    p.add_argument("--consolidation-steps", type=int, default=0)
    p.add_argument("--num-blocks", type=int, default=-1)
    p.add_argument("--block-max-gaussians", type=int, default=0)
    p.add_argument("--local-world-size", type=int, default=0)
    p.add_argument("--shuffle", action="store_true")
    p.add_argument("--no-diagnose", action="store_true")
    p.add_argument("--stop-after-stage2", action="store_true")
    p.add_argument("--skip-setup", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="Print resolved commands without executing")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    drive_root = Path(args.drive_root) if args.drive_root.strip() else None
    work_root = Path(args.work_root)
    ds_name = resolve_dataset_name(
        dataset_source=args.dataset_source,
        scene=args.scene,
        img_subdir=args.img_subdir,
        drive_dataset_name=args.drive_dataset_name,
    )
    local_ds_root = Path(args.datasets_root) / ds_name
    out_dir = (drive_root / "runs" / args.run_name) if drive_root is not None else (Path(args.runs_root) / args.run_name)
    wheelhouse_dir = (drive_root / "wheelhouse") if drive_root is not None else Path(args.wheelhouse_dir)
    ds_archive_dir = (drive_root / "datasets") if drive_root is not None else Path(args.datasets_root)

    if args.dry_run:
        cmd = build_reconstruct_cmd(
            args,
            img_dir=local_ds_root,
            out_dir=out_dir,
            has_cuda=False,
        )
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "dataset_source": args.dataset_source,
                    "dataset_name": ds_name,
                    "img_dir": str(local_ds_root),
                    "out_dir": str(out_dir),
                    "verify_mode": args.verify_mode,
                    "verify_device": args.verify_device,
                    "reconstruct_cmd": cmd,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return

    if drive_root is not None:
        for sub in ("code", "datasets", "runs", "wheelhouse"):
            (drive_root / sub).mkdir(parents=True, exist_ok=True)
    else:
        Path(args.runs_root).mkdir(parents=True, exist_ok=True)
        Path(args.datasets_root).mkdir(parents=True, exist_ok=True)
        wheelhouse_dir.mkdir(parents=True, exist_ok=True)
    work_root.mkdir(parents=True, exist_ok=True)

    # 1. Sync code archive onto local NVMe unless caller already placed jstp_3dgs under work_root
    pkg_dst = work_root / "jstp_3dgs"
    code_tar_p = None
    if args.code_tar.strip():
        cand = Path(args.code_tar)
        code_tar_p = cand if (cand.is_absolute() or drive_root is None) else (drive_root / cand)
    if code_tar_p is not None and code_tar_p.is_file():
        if pkg_dst.exists():
            shutil.rmtree(pkg_dst)
        with tarfile.open(code_tar_p, "r:*") as tf:
            tf.extractall(work_root)
    if not (pkg_dst / "cli.py").is_file():
        raise FileNotFoundError(f"Missing jstp_3dgs/cli.py under {pkg_dst} and no archive found at {code_tar_p}")

    setup_sh = pkg_dst / "scripts" / "setup_colab.sh"
    if setup_sh.is_file():
        setup_sh.chmod(0o755)

    env_run = {
        **os.environ,
        "PYTHONPATH": f"{work_root}:{os.environ.get('PYTHONPATH', '')}".rstrip(":"),
        "PYTHONUNBUFFERED": "1",
    }
    has_cuda = _has_cuda()

    # 2. Setup gsplat + doctor diagnostics
    if not args.skip_setup and setup_sh.is_file():
        subprocess.run(["bash", str(setup_sh), str(wheelhouse_dir)], check=True, env=env_run)

    doc_cmd = [sys.executable, "-u", "-m", "jstp_3dgs", "doctor"]
    if has_cuda:
        doc_cmd.append("--check-gsplat")
    subprocess.run(doc_cmd, check=True, cwd=str(work_root), env=env_run)

    # 3. Prepare strict zero-COLMAP dataset onto local NVMe
    drive_ds_dir = ds_archive_dir
    if args.dataset_source == "mipnerf360" and not (
        _resolve_image_dir(local_ds_root).is_dir() and len(_list_images(_resolve_image_dir(local_ds_root))) > 0
    ):
        scenes_req = [args.scene.strip().lower()]
        for extra in args.cache_extra_scenes.split(","):
            es = extra.strip().lower()
            if es and es not in scenes_req:
                scenes_req.append(es)
        target_tar = drive_ds_dir / f"{ds_name}.tar"
        if not target_tar.is_file():
            fetch_script = pkg_dst / "scripts" / "fetch_public_benchmark.py"
            subprocess.run(
                [
                    sys.executable,
                    "-u",
                    str(fetch_script),
                    "--scenes",
                    ",".join(scenes_req),
                    "--img-subdir",
                    args.img_subdir,
                    "--out-datasets-dir",
                    str(drive_ds_dir),
                ],
                check=True,
                env=env_run,
            )

    img_dir = _resolve_image_dir(local_ds_root)
    if not (img_dir.is_dir() and len(_list_images(img_dir)) > 0):
        if local_ds_root.exists():
            shutil.rmtree(local_ds_root)
        local_ds_root.mkdir(parents=True, exist_ok=True)
        tar_cands = [drive_ds_dir / f"{ds_name}.tar", drive_ds_dir / f"{ds_name}.tar.gz", drive_ds_dir / f"{ds_name}.tgz"]
        zip_cand = drive_ds_dir / f"{ds_name}.zip"
        dir_cand = drive_ds_dir / ds_name
        chosen = next((p for p in tar_cands if p.is_file()), None)
        if chosen is not None:
            with tarfile.open(chosen, "r:*") as tf:
                tf.extractall(local_ds_root)
        elif zip_cand.is_file():
            with zipfile.ZipFile(zip_cand, "r") as zf:
                zf.extractall(local_ds_root)
        elif dir_cand.is_dir():
            for p in sorted(dir_cand.iterdir()):
                if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                    shutil.copy2(p, local_ds_root / p.name)
        else:
            raise FileNotFoundError(f"Dataset not found under {drive_ds_dir} for {ds_name}")
        img_dir = _resolve_image_dir(local_ds_root)

    if not _list_images(img_dir):
        raise RuntimeError(f"No valid image files found under {img_dir}")

    # 4. Verify invariants (CUDA-first when available)
    if args.verify_mode != "skip":
        v_cmd = [sys.executable, "-u", "-m", "jstp_3dgs", "verify", "--device", args.verify_device]
        if args.verify_mode == "fast":
            v_cmd.append("--fast")
        if args.verify_only:
            v_cmd.extend(["--only", args.verify_only])
        subprocess.run(v_cmd, check=True, cwd=str(work_root), env=env_run)

    # 5. Reconstruct + nvidia-smi sampler & stream log
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "gpu_util_samples.csv"
    stop_evt = threading.Event()

    def _sample_gpu() -> None:
        with open(csv_path, "w", encoding="utf-8") as gf:
            gf.write("ts,gpu_util_pct,mem_util_pct,mem_used_mib,power_w\n")
            while not stop_evt.is_set():
                try:
                    r = subprocess.run(
                        [
                            "nvidia-smi",
                            "--query-gpu=utilization.gpu,utilization.memory,memory.used,power.draw",
                            "--format=csv,noheader,nounits",
                        ],
                        capture_output=True,
                        text=True,
                        timeout=5,
                    )
                    line_s = r.stdout.strip().splitlines()[0].strip() if r.stdout.strip() else ""
                    if line_s:
                        gf.write(f"{time.time():.2f},{line_s}\n")
                        gf.flush()
                except Exception:
                    pass
                stop_evt.wait(2.0)

    sampler_th = threading.Thread(target=_sample_gpu, daemon=True) if has_cuda else None
    if sampler_th is not None:
        sampler_th.start()

    cmd = build_reconstruct_cmd(args, img_dir=img_dir, out_dir=out_dir, has_cuda=has_cuda)
    log_path = out_dir / "run.log"
    try:
        with open(log_path, "a", encoding="utf-8") as log_f:
            log_f.write("\n===== RUN START: " + " ".join(cmd) + " =====\n")
            log_f.flush()
            proc = subprocess.Popen(
                cmd,
                cwd=str(work_root),
                env=env_run,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                print(line, end="")
                log_f.write(line)
                log_f.flush()
            ret = proc.wait()
    finally:
        stop_evt.set()
        if sampler_th is not None:
            sampler_th.join(timeout=5)
    if ret != 0:
        raise RuntimeError(f"Reconstruction exited with code {ret}; see {log_path}")

    # 6. Streamed PLY verification & lightweight review bundle
    ply_file = out_dir / "scene.ply"
    if ply_file.is_file():
        subprocess.run([sys.executable, "-m", "jstp_3dgs", "inspect-ply", str(ply_file)], check=True, cwd=str(work_root), env=env_run)

    bundle_zip = out_dir / f"{args.run_name}_review_bundle.zip"
    with zipfile.ZipFile(bundle_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname in ("report.md", "report.json", "diagnostics.json", "transforms.json", "preview_comparison.png", "run.log", "gpu_util_samples.csv"):
            fpath = out_dir / fname
            if fpath.is_file():
                zf.write(fpath, arcname=f"{args.run_name}/{fname}")
    print(f"[run_colab_job] Done -> {out_dir} (bundle: {bundle_zip.name})", flush=True)


if __name__ == "__main__":
    main()
