---
name: extract-isaac-mesh
description: >-
  Extract watertight/manifold RTX LiDAR and PhysX Collision meshes plus native OpenUSD (.usda) scenes for
  NVIDIA Isaac Sim (or Unity/Blender) from a reconstructed 3DGS/2DGS scene.ply using jstp_3dgs extract-mesh.
  Use when converting a 3DGS PLY into Isaac Sim LiDAR/collision meshes, choosing GPU-Direct-TSDF Surface Nets
  vs Open3D TSDF, configuring Z-up/Y-up metric scaling, or debugging mesh holes and collision approximations.
---

# Extract Isaac Sim LiDAR & PhysX Collision Meshes (`jstp_3dgs extract-mesh`)

Runs Stage 4 depth-filtered TSDF fusion (default: pure PyTorch `gpu_surfacenets` sparse-hash Surface Nets) to export paired high-detail RTX LiDAR meshes, simplified PhysX collision meshes, and zero-dependency OpenUSD `.usda` scene assemblies.

## Step 1: Choose Metric Scale & Up-Axis

- `--up-axis z` (default): NVIDIA Isaac Sim `+Z` up.
- `--up-axis y`: Unity / Blender `+Y` up.
- `--up-axis none`: Keep original SfM coordinates.

Metric scaling priority (highest first):
1. `--aruco-calib-json /path/to/aruco_calibration.json`: Exact Sim(3) from a prior `calibrate-aruco` run (recommended for real-world robotics).
2. `--auto-aruco-images /path/to/images` (+ optional `--aruco-config`, `--aruco-size-m`, `--origin-id`): Detect ArUco markers on the fly before aligning meshes.
3. `--scale-points "x1,y1,z1:x2,y2,z2:dist_m"`: Calibrate from two known SfM 3D points separated by `dist_m` meters.
4. `--camera-height-m H`: Auto-scale from known median camera height above ground in meters.
5. `--metric-scale S`: Direct scalar multiplier (default `1.0`).

## Step 2: Run `extract-mesh`

### Standard Isaac Sim Extraction (GPU-Direct-TSDF Surface Nets)
```bash
python -m jstp_3dgs extract-mesh \
  --ply /path/to/run/scene.ply \
  --transforms /path/to/run/transforms.json \
  --out /path/to/run/mesh \
  --surface-mode 3dgs \
  --tsdf-backend gpu_surfacenets \
  --up-axis z \
  --device cuda
```

> Match `--surface-mode` (`3dgs` or `2dgs`) to how `scene.ply` was trained (check sibling `report.json` if unsure).

### With ArUco Metric Calibration & PhysX Collision Approximation
```bash
python -m jstp_3dgs extract-mesh \
  --ply /path/to/run/scene.ply \
  --transforms /path/to/run/transforms.json \
  --out /path/to/run/mesh \
  --surface-mode 3dgs \
  --aruco-calib-json /path/to/run/aruco_calibration.json \
  --collision-approx convexDecomposition \
  --device cuda
```

### Tuning Flags (Only Adjust If Needed)
- `--tsdf-backend {gpu_surfacenets,open3d}`: Default `gpu_surfacenets`; switch to `open3d` only as fallback.
- `--lidar-faces N` (default `600000`) / `--collision-faces N` (default `120000`).
- `--max-views N` (default `200`) / `--render-max-edge PX` (default `800`).
- `--alpha-thresh F` (default `0.70`), `--consistency-neighbors N` (default `6`), `--consistency-tol F` (default `0.045`).
- `--voxel-size V`, `--sdf-trunc T`, `--depth-trunc D`: `0.0` = auto-calibrated from scene extent.
- `--collision-approx {none,sdf,convexDecomposition}`: `UsdPhysics.MeshCollisionAPI` approximation (`none` = exact triangle mesh for static environments).
- `--no-usd`: Skip `.usda` generation if only `.ply`/`.obj`/`.glb` are needed.

## Step 3: Validate Outputs

Check `<out>/`:
- `mesh_lidar.ply`, `mesh_lidar.obj`, `mesh_lidar.usda` (high-detail RTX LiDAR target)
- `mesh_collision.obj`, `mesh_collision.glb`, `mesh_collision.usda` (PhysX collision target)
- `scene_isaac.usda` (top-level Isaac Sim entry referencing both meshes with relative paths — keep files in the same directory)
- `sfm_to_isaac.json` (4×4 transform matrix from SfM frame to Isaac Sim frame)
- `mesh_report.json` — verify `mesh_lidar.lidar_raycast_hit_rate` (target `>95%`), `lidar_median_rel_depth_err` (target `<0.5%`), and `outward_nrm > 0.80`.
- `mesh_preview.png` — visually inspect surface completeness, normal shading, and absence of floating islands.
