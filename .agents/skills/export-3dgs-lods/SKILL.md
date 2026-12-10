---
name: export-3dgs-lods
description: >-
  Export a progressive pyramid of trained, strictly native standard binary 3DGS .ply files across multiple
  precision/size tiers (e.g. lod1_high through lod4_tiny) using jstp_3dgs export-lods.
  Use when the user wants compact/lightweight 3DGS PLY files (3 MB–50 MB) that retain high visual quality
  through importance pruning and multi-view fine-tuning (real images or image-free teacher self-distillation),
  instead of lossy container compression.
---

# Export Trained Multi-Level Native 3DGS PLY Pyramid (`jstp_3dgs export-lods`)

Produces strictly standard binary little-endian 3DGS `.ply` files (`scene_lod*.ply`) compatible with every standard 3DGS viewer/engine (SuperSplat, Unity, Blender, Isaac Sim, viser) — no proprietary compressed container formats.

## Key Capabilities (`v4.2`)

- **Nyquist-Adaptive Full-Frame Pyramid + Epoch-Driven Steps**: For ultra-high-resolution (`>4MP`, e.g. 45MP DJI) datasets, decodes & undistorts photos once and trains full-frame batches (`2048px B=2` → `1536px` → `1280px` → `1024px B=4`) for `5.5–14` full epochs; normal-res (`<=4MP`) scenes train at exact native resolution.
- **Dual-Mode Anti-Hole Skeleton**: Adaptive 2D horizontal ground-footprint grid for aerial surveys (`94–100%` map coverage) + 3D voxel skeleton for 360° scenes.
- **Edge-Weighted Importance + Delayed Transient Masking**: Prioritizes sharp buildings/edges over flat canopy duplicates; masks transient occluders (e.g. drone landing gear) only after `step > 35%` and `alpha > 0.85` so post-prune holes repair at 100% weight first.
- **Automatic Sibling `report.json` Inheritance**: When `--ply` sits next to a `report.json` from `reconstruct`, omitting `--surface-mode`, `--holdout-every`, `--holdout-offset`, `--use-exposure`, or `--transient-robust` automatically inherits the exact reconstruction settings (explicit CLI flags always override).

## Step 1: Run `export-lods`

### A. Real-Image Multi-View Fine-Tuning (Highest Quality — Recommended)
```bash
python -m jstp_3dgs export-lods \
  --ply /path/to/run/scene.ply \
  --transforms /path/to/run/transforms.json \
  --images /path/to/original_photos \
  --out /path/to/run/lods \
  --levels auto --device cuda
```

### B. Image-Free Teacher-Student Self-Distillation (No Original Photos Available)
Omit `--images`; renders teacher RGB+Depth targets from the high-density input PLY automatically:
```bash
python -m jstp_3dgs export-lods \
  --ply /path/to/scene.ply \
  --transforms /path/to/transforms.json \
  --out /path/to/lods \
  --levels auto --device cuda
```

### C. Custom Precision Tiers (`--levels`)
Supported `--levels` syntax (sorted automatically from largest to smallest):
- `auto`: 4-tier pyramid (`lod1_high` 30% cap 2M SH3, `lod2_medium` 10% cap 600k SH2, `lod3_low` 3% cap 180k SH1, `lod4_tiny` 1% cap 50k SH1).
- Absolute counts: `--levels "800k,250k,80k,25k"` or `"1m,300k,50k"`.
- Percentages: `--levels "25%,10%,3%,1%"`.
- Named tiers with per-tier SH degree: `--levels "med=250k:sh2,low=80k:sh1,tiny=25k:sh0"`.

### Useful Overrides
- `--steps N`: Override auto epoch-driven steps per tier (`0` = auto).
- `--sh-degree {0,1,2,3}`: Force a uniform SH degree across all exported tiers.
- `--surface-mode {auto,3dgs,2dgs}`: Default `auto` (inherits sibling `report.json` or `3dgs`).
- `--holdout-every N` / `--holdout-offset K`: Hold out every Nth view from LOD training for honest PSNR evaluation.
- `--[no-]use-exposure` / `--[no-]transient-robust` / `--no-manifold-lock`.

## Step 2: Validate Outputs

Inspect `<out>/`:
1. `lods_report.json` — verify for every tier:
   - `dead_frac_lt_0_02_pct` near `0.0%`
   - `mean_alpha >= 0.98` (high solid coverage)
   - `footprint_coverage_pct` (aerial surveys should stay `>92%` even at `lod4_tiny`)
   - `heldout_psnr` monotonic and cleanly above naive pruning
2. `lods_comparison.png` — visually inspect `[Ground Truth | Full | LOD1 | LOD2 | LOD3 | LOD4]` for crisp edges, zero holes, and zero occluder bleed.
3. Optional header sanity check: `python -m jstp_3dgs inspect-ply <out>/scene_lod4_tiny.ply` (`all_finite: true`).
