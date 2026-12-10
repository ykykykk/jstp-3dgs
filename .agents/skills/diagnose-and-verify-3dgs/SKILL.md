---
name: diagnose-and-verify-3dgs
description: >-
  Verify PyTorch/CUDA/gsplat environment readiness, run the 41-test mathematical and architectural invariant
  suite, diagnose reconstructed 3DGS geometry/floater/held-out quality, evaluate camera poses against reference
  COLMAP sparse/0, and inspect binary standard 3DGS .ply headers using jstp_3dgs doctor, verify, diagnose,
  eval-poses, and inspect-ply. Use whenever validating installs, debugging blurry/floating reconstructions,
  benchmarking pose drift, or auditing PLY files before delivery.
---

# Diagnose, Evaluate & Verify `jstp_3dgs`

Covers all 5 diagnostic and quality-assurance commands in `jstp_3dgs`.

## 1. Environment & Rasterizer Check (`doctor`)

```bash
python -m jstp_3dgs doctor --check-gsplat
```
- Confirms PyTorch/CUDA version, GPU VRAM, `gsplat` availability, auto compute profile, and forward/backward numerical parity (`gsplat_parity.ok: true`, `means_grad_cos > 0.999`).

## 2. Automated Invariant Test Suite (`verify`)

```bash
# Full 41-invariant suite on CUDA or CPU
python -m jstp_3dgs verify --device cuda
python -m jstp_3dgs verify --device cpu

# Fast smoke subset or targeted substring filter (comma-separated)
python -m jstp_3dgs verify --device cuda --fast
python -m jstp_3dgs verify --device cuda --only lod_,v40_
```
- Always run targeted `--only` checks during iteration and full CUDA + CPU suites before final commits/releases.

## 3. Reconstruction Quality & Geometry Health Diagnostics (`diagnose`)

```bash
python -m jstp_3dgs diagnose \
  --run-dir /path/to/run_dir \
  --images /path/to/original_photos \
  --device cuda
```
- Omit `--images` for PLY-only geometry/morphology health without held-out attribution; pass `--holdout-every N` if overriding `report.json`.
- Outputs in `<run_dir>`:
  - `diagnostics.json`:
    - `geometry_health.freespace_floater_pct` (target `< 0.1%`)
    - `geometry_health.planar_normal_align_deg_p50` (target `< 10°` on planar scenes)
    - `geometry_health.scale_p90_over_p10` & anisotropy breakdown
    - `heldout_attribution`: `mean_raw_psnr` vs `mean_aligned_psnr` (if `aligned - raw > 0.5 dB`, camera poses drifted; if near `0.0 dB`, visual error is appearance/density, not pose).
  - `preview_cross_section.png`: vertical elevation cross-section showing thickness & air cleanliness.
  - `preview_low_oblique.png`: free-space low-oblique view exposing any airborne floaters.

## 4. Offline Pose Accuracy vs Reference COLMAP (`eval-poses`)

```bash
python -m jstp_3dgs eval-poses \
  --pred /path/to/run/transforms.json \
  --ref-colmap /path/to/colmap/sparse/0 \
  --segment-size 48
```
- Strictly offline evaluation (never feeds COLMAP into reconstruction).
- Outputs `pose_eval.json` and `pose_comparison.png` (optional `--out-json`, `--out-plot`) with Sim(3)-aligned ATE, median rotation error (deg), focal length error (%), and per-segment breakdown.

## 5. Fast Standard Binary PLY Inspection (`inspect-ply`)

```bash
python -m jstp_3dgs inspect-ply /path/to/scene.ply
```
- Streams header and summary statistics in seconds (safe even on multi-GB 14M+ Gaussian PLYs).
- Verify `all_finite: true`, expected `num_gaussians`, `sh_rest_bands` (`0`=SH0, `3`=SH1, `8`=SH2, `15`=SH3), scale percentiles, and opacity distribution.
