---
name: preview-and-render-3dgs
description: >-
  Render offline 360-degree orbit or camera-loop inspection MP4 videos and launch the live GPU interactive
  viser + nerfview 3DGS viewer for any standard binary 3DGS .ply (scene.ply, scene_metric.ply, or
  lods/scene_lod*.ply) using jstp_3dgs render-orbit and view. Use when the user asks to inspect a PLY visually,
  generate a turntable/flythrough preview video, or open a live browser 3DGS viewer.
---

# Preview & Render 3DGS PLY (`jstp_3dgs render-orbit` / `view`)

Requires optional viewer dependencies (`pip install -e ".[viewer]"` — `viser`, `nerfview`, `imageio`, `imageio-ffmpeg`). Works with any standard binary 3DGS `.ply` (`scene.ply`, `scene_metric.ply`, or `lods/scene_lod*.ply`).

## Workflow A: Render Offline Inspection Video (`render-orbit`)

Preferred for automated inspection, remote/headless GPU runs, and sharing quick visual verification without downloading multi-GB PLY files.

```bash
python -m jstp_3dgs render-orbit \
  --ply /path/to/scene.ply \
  --transforms /path/to/transforms.json \
  --out /path/to/orbit.mp4 \
  --width 1200 --height 800 --fps 30 --frames 240 \
  --path orbit --device cuda
```

### Options
- `--transforms FILE`: Optional but strongly recommended — automatically computes upright orientation and camera ring / flight loop.
- `--path {orbit,camera_loop}`: `orbit` generates a smooth 360° turntable orbit; `camera_loop` flies smoothly through the reconstructed camera trajectory.
- `--sh-degree N`: Override SH degree (`-1` = scene max, `0`..`3` to test diffuse vs specular appearance).
- `--bg {black,white,gray}`: Background fill color (default `black`).
- `--width`, `--height`, `--fps`, `--frames`, `--device {auto,cpu,cuda}`, `--backend {auto,torch_tile,gsplat}`.

### Validation
- Confirm the output `.mp4` exists with non-zero size and JSON stdout reports `out_mp4` and expected frame count.

## Workflow B: Launch Live Interactive GPU Viewer (`view`)

> **Guardrail**: Never launch `view` automatically unless the user explicitly asks to open an interactive viewer, because it starts a long-running HTTP server. When launching from an agent tool, run it as a background daemon (`IsDaemon=true`) and report the exact URL (`http://localhost:<port>` or tunnel URL) to the user.

```bash
python -m jstp_3dgs view \
  --ply /path/to/scene.ply \
  --transforms /path/to/transforms.json \
  --port 8080 --share none --device cuda --idle-timeout 1800
```

### Options
- `--share {auto,cloudflared,colab,none}`: Use `none` on local machines (`http://localhost:8080`), `cloudflared` or `auto` for remote/cloud GPU sharing, `colab` inside Google Colab.
- `--max-splats N`: Optional opacity-filtered splat cap (`0` = all splats) for huge 14M+ scenes on tighter VRAM; alternatively load `lods/scene_lod2_medium.ply` or `lods/scene_lod3_low.ply` for smooth interactive FPS.
- `--idle-timeout SEC`: Seconds of inactivity before auto-shutdown (default `1800`; `0` disables timeout).
