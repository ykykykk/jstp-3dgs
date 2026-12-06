# `jstp_3dgs` v1.0 — JSTP 原生零 COLMAP 大规模 3DGS

一套完全独立、**不依赖 COLMAP、VGGT、MASt3R 或任何外部 3D 预训练权重**的 JSTP 原生 3D 高斯溅射（3DGS）系统：从原始图片集出发，零 CNN 纯几何完成亚度级 SfM 相机对齐与稀疏建图，默认以零冗余显存开销的 `ExplicitGaussianField`（可选 JSTP §6.6 压缩 `AnchorLatentGaussianField`）配合**几何锁定位姿**与**蛇形 Halo Sync 分块引擎**完成百万至千万级高斯重建，并通过云端交互式 `viser` 查看器与轻量复盘包交付。

## v1.0 架构分层（严格无环）

```text
config.py            # 4 主预设 (smoke / standard / ultra / mega) + 兼容别名 (giga / low_gpu / full ...)
  ▲
core/                # geometry (SE3/Sim3/Brown-Conrady/KD-Tree), jstp_priors, data (Streaming LRU), hardware
  ▲
sfm/                 # 零 CNN 统一 SfM: GPU DoG+RootSIFT + BoW + LO-F-RANSAC + WorldGraphAligner + float64 LM Schur+(k1,k2) BA
field/               # ExplicitGaussianField (默认零开销) + AnchorLatentGaussianField (§6.6 A->A*K 压缩) + 流式/压缩 PLY I/O
train/               # 双后端渲染 (gsplat/torch_tile) + 扁平面元安全(s_max/s_mid) JSTP-MCMC + 几何锁定 Trainer + Halo Sync 分块
eval/                # 严格离线 COLMAP 对比评测 (eval-poses) + 诊断归因 (diagnose)
viewer.py            # 云端 GPU 交互查看器 (viser + nerfview + cloudflared) + 360° 环绕巡检视频 (render-orbit)
cli.py               # 全兼容 CLI 入口
tests/               # 5 个模块化不变量测试套件 + runner.py
```

## JSTP 核心原则映射

| JSTP 核心机制 | `jstp_3dgs` v1.0 实现 | 代码位置 |
| --- | --- | --- |
| **§2.3 局部世界与物理尺度标定** | 高视差种子对建局部世界；超大规模自动划分重叠子世界并经 `Sim(3)` 环闭合并；`SceneScaleCalibration` 按中位基线标定尺度 | `core/jstp_priors.py`、`sfm/world_graph.py` |
| **§2.4 / §3.6 几何先验与像素重投影核验** | 纯 GPU DoG + RootSIFT + BoW + LO-F-RANSAC + 2D-3D PnP + float64 Schur LM BA（支持焦距与 `k1, k2` 畸变联合标定）；默认 Stage 3 锁定高精度 Stage 2 位姿以杜绝 `pose_drift`，开启 `--refine-poses` 时施加 2D-3D 轨迹锚点约束 | `sfm/features.py`、`sfm/ba_lm.py`、`train/trainer.py` |
| **§4.5 先强后弱 + 有限留备选** | 多峰歧义视角挂入 `reserve_beam`，无法通过几何重投影门槛的废片诚实标记 `admitted=False` | `sfm/world_graph.py` |
| **§6.6 锚点隐空间压缩（可选）** | 默认 `ExplicitGaussianField` 零 MLP/显存税；`--field-type anchor_latent` 启用 `A -> A×K` 谱地址共享写入头，导出前无损烘焙标准 `.ply` | `field/explicit.py`、`field/anchor_latent.py` |
| **§6.7 实测变化加权 + §10.7 负向抑浮片** | 仅按真实相机位姿差与像素变化分配 `1–4×` 采样权重；无同步近相机浮片负向惩罚；按 `s_max / s_mid` 保护扁平墙面/地面 surfel | `core/jstp_priors.py`、`train/losses.py`、`train/growth.py` |
| **蛇形 Halo Sync 有界显存分块** | CoarseScaffold 全局上下文 + 蛇形顺序遍历空间块，将已完成邻居的高精度边界高斯同步至相邻块，消除块缝并支持千万级高斯流式合并 | `train/block_engine.py`、`field/ply_io.py` |

## 命令行用法

```powershell
# 1. 模块化数学与架构不变量校验（本地 CPU ~10 秒全绿；云端可加 --device cuda）
python -m jstp_3dgs verify --device cpu

# 2. 环境与光栅化后端诊断（云端 CUDA 可加 --check-gsplat）
python -m jstp_3dgs doctor

# 3. 零 COLMAP 端到端重建（支持 smoke / standard / ultra / mega / giga 等预设与 --resume 断点续训）
python -m jstp_3dgs reconstruct `
  --images "/path/to/images" `
  --out "/path/to/run_dir" `
  --preset ultra --device cuda --resume --holdout-every 8

# 可选高阶开关：
#   --field-type anchor_latent   # 启用 §6.6 A->A*K 锚点隐空间压缩表示
#   --refine-poses               # 允许 Stage 3 前 25% 步数带轨迹锚点微调位姿（默认几何锁定）
#   --optimize-distortion        # Stage 2 BA 联合标定 Brown-Conrady 径向畸变 (k1, k2)
#   --stop-after-stage2          # 仅执行 Stage 1+2 零 COLMAP 相机对齐并输出 transforms.json

# 4. 离线评测、健康诊断、压缩与云端零下载交付
python -m jstp_3dgs eval-poses --pred run_dir/transforms.json --ref-colmap /path/to/ref/sparse/0
python -m jstp_3dgs diagnose --run-dir run_dir --images /path/to/images
python -m jstp_3dgs inspect-ply run_dir/scene.ply
python -m jstp_3dgs compress-ply --in run_dir/scene.ply --out run_dir/scene.compressed.ply --sh-degree 1
python -m jstp_3dgs render-orbit --ply run_dir/scene.ply --transforms run_dir/transforms.json --out run_dir/orbit.mp4
python -m jstp_3dgs view --ply run_dir/scene.ply --transforms run_dir/transforms.json --share cloudflared --idle-timeout 0
```

## 本地开发 → Colab 云端 GPU 工作流

1. **本地打包源码**：
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\jstp_3dgs\scripts\pack_for_colab.ps1
   ```
2. **云端运行**：使用 [`colab_runner.ipynb`](colab_runner.ipynb) 或无头脚本 [`scripts/run_colab_job.py`](scripts/run_colab_job.py)，自动拉取严格纯图片 Mip-NeRF 360 数据集（剔除所有 `sparse/` 与 `poses_bounds.npy`）、缓存 `gsplat` wheel 并持久化全阶段检查点。
3. **零下载云端交付**：无需将 GB 级 `.ply` 下载至本地，直接在云端运行 `view --share cloudflared` 在浏览器交互查看，仅拉取轻量复盘包（`report.json`、`diagnostics.json`、`pose_eval.json`、`preview_comparison.png`、`orbit.mp4`）。
