# `jstp_3dgs reconstruct` Presets & CLI Reference

## Presets (`config.py`)

| Preset | Resolution | Max Gaussians | Spatial Blocks | Steps | Surface Mode | MVS Side / Keyframes | Multi-LOD Export | Best For |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | :---: | :--- |
| `smoke` | `128×86` (`max_images=6`) | `1,200` | `1` | `40` | `2dgs` | OFF | OFF | Fast CI / CPU smoke tests |
| `standard` | Native (`0×0`) | `500,000` | `1` | `2,000` | `2dgs` | `1280` / `96` | ON | Balanced single-block scenes |
| `ultra` | Native (`0×0`) | `3,500,000` | `1` | `3,600` | `2dgs` (override `3dgs`) | `1600` / `144` | ON | High-detail 360° & outdoor scenes |
| `high_density` | Native (`0×0`, streaming) | `18,000,000` | Auto (`4.5M`/blk) | `9,000` | `3dgs` | `2048` / `200` | ON | 45MP aerial drone surveys (`use_exposure=True`, `resume=True`) |
| `mega` | Native (`0×0`, streaming) | `6,000,000` | `4` (`1.5M`/blk) | `3,400` | `2dgs` | `1600` / `160` | ON | Large multi-block 500+ view scenes (`resume=True`) |
| `giga` | Native (`0×0`, streaming) | `16,000,000` | `8` (`2.0M`/blk) | `4,200` | `2dgs` | `2048` / `200` | ON | Massive 1,500+ view surveys (`resume=True`) |

Legacy compatible aliases: `cpu_smoke`, `low_gpu`, `full`, `large_scene`, `massive_scene`.

## Key CLI Flags (`python -m jstp_3dgs reconstruct`)

### Core & Hardware
- `--images DIR` (required): Input photo directory.
- `--out DIR` (required): Output directory.
- `--preset NAME`: Preset name (default `standard`).
- `--device {auto,cpu,cuda}` / `--backend {auto,torch_tile,gsplat}`.
- `--streaming / --no-streaming`: Force or disable LRU disk-to-RAM `StreamingImageStore`.
- `--resume`: Resume from `stage1_sensory/`, `stage2_alignment/`, `stage25_mvs/`, `stage3_blocks/` checkpoints.
- `--stop-after-stage2` / `--stop-after-blocks N`: Early clean stop points.

### Geometry, MVS & Surface Constraints
- `--surface-mode {2dgs,3dgs}`: `3dgs` for highest visual fidelity (antialiased packed), `2dgs` for surfel-native depth/normals.
- `--sfm-mode {ccr,incremental}`: `ccr` (global cheirality-convex SfM, default) or `incremental` (multi-world fallback).
- `--[no-]patchmatch-mvs`: Stage 2.5 GPU tilted-plane PatchMatch MVS & free-space carving (default ON).
- `--mvs-max-side PX` / `--mvs-max-keyframes N`: MVS pyramid resolution & keyframe budget.
- `--init-ply FILE`: External dense photogrammetry point cloud PLY to seed Stage 3 directly.
- `--[no-]surface-anchor-lock`: MVS normal-axis trust region (default ON).
- `--[no-]surface-manifold-lock`: One-sided `h <= 0` inward constraint + shape-adaptive in-plane rotation lock (default ON).
- `--[no-]latent-sdf-refine` / `--sdf-refine-interval N`: Periodic 6-level hash latent SDF refinement (default ON).
- `--[no-]optimize-distortion`: Joint Brown-Conrady `(k1, k2)` calibration in Stage 2 BA + pre-undistortion (default ON).
- `--[no-]use-exposure`: Zero-mean masked per-view affine exposure adaptation (essential for outdoor/aerial lighting shifts).
- `--[no-]transient-robust-loss`: Unsupervised transient/occluder robust weighting (e.g. drone landing gear, moving objects; default ON).
- `--refine-poses`: Allow Stage 3 camera pose refinement during first 25% steps with 2D-3D track anchors (default: geometry-locked).

### Data Subsetting, Blocks & Post-Stages
- `--max-images N`, `--indices 0,1,2,...`, `--width W`, `--height H`, `--shuffle`.
- `--consolidation-steps N`, `--max-gaussians N`, `--holdout-every N`.
- `--local-world-size N`, `--num-blocks N`, `--block-max-gaussians N`.
- `--[no-]export-lods`, `--lod-levels SPEC`, `--lod-steps N`.
- `--extract-mesh`, `--tsdf-backend {gpu_surfacenets,open3d}`, `--mesh-up-axis {z,y,none}`, `--collision-approx {none,sdf,convexDecomposition}`.
- `--auto-aruco`, `--aruco-config FILE`, `--aruco-dict NAME`, `--aruco-size-m M`, `--origin-id ID`.
- `--metric-scale S`, `--camera-height-m M`, `--scale-points "x1,y1,z1:x2,y2,z2:dist_m"`.
- `--[no-]render-orbit`, `--no-diagnose`.
