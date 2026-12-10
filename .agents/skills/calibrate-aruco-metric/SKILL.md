---
name: calibrate-aruco-metric
description: >-
  Generate physically exact 300-DPI printable multi-scale ArUco calibration sheets and calibrate a 3DGS
  reconstruction to true real-world meters, gravity-up (+Z or +Y), and world origin using jstp_3dgs
  generate-aruco-sheet and calibrate-aruco (with streaming Sim(3) PLY transform and exact Wigner-D SH rotation).
  Use when preparing physical ArUco markers before capture or converting an SfM-scale scene.ply and
  transforms.json into metric coordinates.
---

# Printable ArUco Sheets & Metric Sim(3) Calibration (`jstp_3dgs`)

Provides zero-config multi-scale ArUco sheet generation and metric calibration (`scene_metric.ply`, `transforms_metric.json`, `aruco_calibration.json`). Requires `opencv-contrib-python-headless` (`pip install -e ".[aruco]"`).

## Zero-Config Default ID-to-Size Table (`DICT_4X4_250`)

If no `--size-m` or `--aruco-config` is passed, marker physical side lengths are resolved automatically by ID range:
- `0–49`: `0.10 m` (10 cm)
- `50–99`: `0.20 m` (20 cm)
- `100–149`: `0.50 m` (50 cm)
- `150–199`: `1.00 m` (1.0 m)
- `200–249`: `2.00 m` (2.0 m)

## Workflow A: Generate Printable 300-DPI ArUco Sheet

```bash
python -m jstp_3dgs generate-aruco-sheet \
  --out /path/to/aruco_a4.png \
  --ids 50,0,1 \
  --aruco-dict DICT_4X4_250 \
  --paper a4 \
  --nested \
  --dpi 300
```

- Writes both `.png` and `.pdf` (with a 100 mm verification ruler) plus an automatic `<stem>_markers.json` sidecar.
- `--paper {a4,a3}`, `--nested` (1 large main marker + 2–4 small close-range markers), `--size-m M` (uniform physical size override).
- Print at **100% / Actual Size** (no fit-to-page scaling) and confirm the printed 100 mm ruler measures 100 mm.

## Workflow B: Calibrate Reconstructed Scene to True Meters

```bash
python -m jstp_3dgs calibrate-aruco \
  --images /path/to/original_photos \
  --transforms /path/to/run/transforms.json \
  --ply /path/to/run/scene.ply \
  --out /path/to/run \
  --up-axis z
```

### Key Options
- `--aruco-config markers.json`: Custom per-ID size/plane/origin configuration.
- `--aruco-dict NAME`: Supported dictionaries include `DICT_4X4_50/100/250/1000`, `DICT_5X5_50/100/250/1000`, `DICT_6X6_250`, `DICT_APRILTAG_36h11`.
- `--aruco-size-m M`: Uniform physical marker edge length in meters.
- `--origin-id ID`: Place this marker at world origin `(0, 0, 0)` with `+X` aligned along corner `c0 -> c1`.
- `--up-axis {z,y}`: `z` for Isaac Sim (`+Z` up), `y` for Unity/Blender (`+Y` up).
- `--min-side-px F`: Minimum detected marker pixel edge length (default `18.0`).
- `--no-apply`: Solve `aruco_calibration.json` only without streaming `scene_metric.ply`.

### Optional `markers.json` Schema
```json
{
  "dict": "DICT_4X4_250",
  "origin_id": 50,
  "markers": {
    "50": { "size_m": 0.20, "plane": "ground" },
    "0": { "size_m": 0.10, "plane": "ground" },
    "1": { "size_m": 0.10, "plane": "wall" }
  }
}
```
(`plane` accepts `"ground"`, `"wall"`, or `"any"`.)

## Validation

Inspect `<out>/aruco_calibration.json`:
- Verify `num_valid_markers >= 1` and `scale_cv_pct` is small (ideally `< 2–3%` across multiple markers).
- Verify `scene_metric.ply` (stream-transformed with exact Wigner-D SH rotation) and `transforms_metric.json` exist and pass `python -m jstp_3dgs inspect-ply <out>/scene_metric.ply`.
- Pass `--aruco-calib-json <out>/aruco_calibration.json` into `extract-mesh` to keep meshes in the exact same metric coordinate frame.
