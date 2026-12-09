# JSTP-3DGS Reconstruction Report

- **Device / Preset / Store**: `cuda` / `ultra` / `StreamingImageStore`
- **Backend (config / active / used)**: `auto` / `gsplat` / `gsplat`
- **Auto Profile / Batch Views / GPU Cache**: `[Hardware] NVIDIA GeForce RTX 3090 | SM=82 | VRAM=24.0GB | tf32=True | amp=bfloat16 | fused_adam=True | gpu_img_cache=4096MB | B(sensory=24, enc=32, pair=328, verify=41, warmup=6, cons=4)` | `B=4` | `gpu_cache={'cached_on_gpu': True, 'num_images': 185, 'bytes_mb': 936.78}`
- **GPU Utilization**: `{'gpu_util_mean_pct': 93.6, 'gpu_util_max_pct': 100.0, 'util_samples': 2366, 'mem_util_mean_pct': 52.3, 'power_mean_w': 316.5}`
- **Elapsed**: `1327.59 s`
- **Peak CUDA VRAM**: `11809.6 MB`
- **Images**: `185` (`1297x840`, focal `1556.4 -> 962.02 px`, source `default`)
- **Local Worlds / Aligned / Rejected (BA median reproj)**: `1` / `185` / `0` (`0.00044` norm)
- **Reserve Beam Events / Loop Closures**: `0` / `263`
- **Spatial Blocks Merged / Final Gaussians / Effective Bundles (N_eff) / Mean Alpha**: `1` / `3267154` / `1.0` / `0.9969`
- **Train PSNR / Held-out PSNR (raw / aligned)**: `26.4 dB` / `24.97` / `24.57`
- **ADC Events / Splits / Clones / Relocated / Pruned / App Boosts**: `20` / `1397280` / `130366` / `136753` / `308271` / `4883943`

Outputs: `scene.ply`, `transforms.json`, `preview_comparison.png`