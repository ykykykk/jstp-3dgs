---
name: reconstruct-3dgs
description: >-
  Run zero-COLMAP pure-geometry 3DGS or 2DGS reconstruction from a folder of photos using jstp_3dgs
  (CCR-SfM + GPU PatchMatch MVS + Surface-Manifold Latent-SDF + optional multi-LOD/mesh/ArUco/orbit outputs).
  Use when reconstructing 3D scenes from handheld 360-degree photos or large 45MP aerial drone surveys,
  running Stage 1-2 camera alignment only, seeding from an external dense PLY, resuming interrupted multi-block runs,
  or fetching strict image-only public benchmarks / packaging for Google Colab.
---

# Reconstruct 3DGS / 2DGS from Images (`jstp_3dgs reconstruct`)

Runs end-to-end pure-geometry photogrammetry-first 3DGS/2DGS reconstruction without COLMAP binaries or external 3D pretrained weights.

## Invocation Convention

Run commands from the parent directory of `jstp_3dgs` using `python -m jstp_3dgs ...` (or `jstp-3dgs ...` if installed via `pip install -e .`). On Windows with a project venv, invoke that venv's `python.exe`.

## Step 1: Select Preset & Surface Mode

Choose the simplest preset matching the dataset scale (full parameter table in [presets-and-flags.md](./references/presets-and-flags.md)):

| Scenario | Recommended Preset | Surface Mode | Key Flags |
| :--- | :--- | :--- | :--- |
| Quick smoke / CPU test | `smoke` | `3dgs` | `--device cpu` or `cuda` |
| Standard handheld / medium scene (`<=200` views) | `standard` or `ultra` | `3dgs` (best visual) or `2dgs` (mesh-first) | `--holdout-every 8` |
| High-detail 360° object / outdoor (`100–300` views, e.g. Garden) | `ultra` | `3dgs` | `--holdout-every 8 --extract-mesh` |
| Large 45MP multi-hundred aerial survey (e.g. DJI P1) | `high_density` | `3dgs` (preset default) | `--holdout-every 10 --resume` |
| Massive 500–2,000+ view survey (e.g. Mill-19) | `mega` or `giga` | `2dgs` or `3dgs` | `--resume` |

> **Hard default**: All production presets (`standard`, `ultra`, `high_density`, `mega`, `giga`) train at exact native full resolution (`image_width=0, image_height=0`, zero downscaling) and export trained native multi-LOD PLYs (`--export-lods` ON by default). Do **not** pass `--width`/`--height` unless the user explicitly asks to downscale.

## Step 2: Run Reconstruction

### A. Handheld / 360° Scene
```bash
python -m jstp_3dgs reconstruct \
  --images /path/to/images \
  --out /path/to/out_dir \
  --preset ultra --surface-mode 3dgs --device cuda \
  --holdout-every 8 --extract-mesh --no-render-orbit
```

### B. Large 45MP Aerial Survey (Multi-Block + Auto Exposure + Transient Masking)
```bash
python -m jstp_3dgs reconstruct \
  --images /path/to/aerial_photos \
  --out /path/to/out_dir \
  --preset high_density --device cuda \
  --holdout-every 10 --resume
```

### C. Special Modes
- **Stage 1–2 camera alignment only** (`transforms.json` + sparse BA check): add `--stop-after-stage2`.
- **Initialize directly from external photogrammetry dense cloud** (Metashape / COLMAP / OpenMVS): add `--init-ply /path/to/dense.ply`.
- **Incremental multi-world SfM fallback** (if CCR-SfM rejects views on degenerate sequences): add `--sfm-mode incremental`.
- **Resumable chunked execution** (e.g. cloud GPU time limits): pass `--resume --stop-after-blocks 1` to pause cleanly after each spatial block and re-run with `--resume`.
- **Include ArUco real-world metric calibration automatically**: add `--auto-aruco` (or `--aruco-config markers.json` / `--aruco-size-m 0.20`).
- **Skip optional post-stages** when iterating quickly: `--no-export-lods`, `--no-diagnose`, `--no-render-orbit`.

### D. Public Benchmark Fetch & Google Colab Packaging
- Fetch strict image-only public benchmark (zero COLMAP files extracted):
  ```bash
  python jstp_3dgs/scripts/fetch_public_benchmark.py --scene garden --out datasets/
  ```
- Package source for Google Colab GPU execution: run `jstp_3dgs/scripts/pack_for_colab.ps1` and open `jstp_3dgs/colab_runner.ipynb`.

## Step 3: Validate Outputs

After completion, inspect these generated artifacts in `<out_dir>`:
1. `report.json` & `report.md` — check `alignment.admitted_views` vs `num_input_images`, `ba_median_reproj_px` (target `< 1.0 px`), `consolidation.train_psnr`, `consolidation.heldout_psnr`, and `peak_vram_mb`.
2. `scene.ply` & `transforms.json` — verify upright-cleaned native binary 3DGS PLY exists and is finite.
3. `preview_comparison.png` (and `preview_native_1to1.png` on `>4MP` runs) — inspect visually for sharpness, seam alignment, and color consistency.
4. `diagnostics.json`, `preview_cross_section.png`, `preview_low_oblique.png` — verify `freespace_floater_pct < 0.2%` and zero sky/air floater clouds.
5. Optional outputs if enabled: `lods/lods_comparison.png`, `mesh/mesh_preview.png`, `aruco_calibration.json`, `orbit.mp4`.

## Common Pitfalls

- **Never run on CPU with `ultra`/`high_density`**: use `--preset smoke --device cpu` for CPU checks; full scenes require CUDA (`gsplat`).
- **OOM on tight VRAM (<16 GB)**: lower `--block-max-gaussians` (e.g. `400000`) or `--mvs-max-side 1280`, keep `--streaming` enabled.
- **Unordered photo folders**: supported automatically via BoW TF-IDF retrieval; pass `--shuffle` only when testing order-invariance.
