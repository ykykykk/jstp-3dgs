# `jstp_3dgs` v2.3 — 零 COLMAP 2DGS/3DGS + Isaac Sim 物理网格与 ArUco 真实尺度标定系统

一套完全独立、**不依赖 COLMAP、VGGT、MASt3R 或任何外部 3D 预训练权重**的 JSTP 原生 2DGS/3DGS 三维重建与 Isaac Sim 资产交付管线：
- **Stage 1–2（零 CNN 纯几何 SfM）**：GPU 批量 DoG+RootSIFT + BoW TF-IDF + LO-F-RANSAC + 空间环闭 + 多世界 `Sim(3)` 拼接 + float64 解析 3×3 Schur 补 LM BA（支持焦距与 Brown-Conrady `(k1, k2)` 畸变联合标定）。
- **Stage 3（直调 CUDA Packed 2DGS / 3DGS）**：原生 `gsplat_2dgs_packed` 光栅化（约 1.6× 提速、~2× 显存降幅）、`ExplicitGaussianField` 几何锁定训练、蛇形 Halo Sync 千万级分块流式合并、自动径向预去畸变。
- **Stage 4（Isaac Sim PhysX & RTX LiDAR 交付）**：PyTorch GPU 多视角深度一致性过滤 + 稀疏 `VoxelBlockGrid` TSDF 融合 + 外法向流形清理 + 零依赖原生 OpenUSD（`scene_isaac.usda` / `mesh_lidar.usda` / `mesh_collision.usda`）。
- **多尺度多 ArUco 自动真实尺度 + 重力竖直 + 原点 + Wigner-D SH 旋转标定**：支持零配置按 ID 区间自动识别 `0.10–2.00 m` 标定板、A4/A3 300-DPI 嵌套打印标定纸生成、自动剔除墙面/异常标定板、流式 `Sim(3)` 变换 PLY（含 `l=1..3` 球谐 Wigner-D 旋转）。

## v2.3 模块架构（严格无环）

```text
config.py            # 主预设 (smoke / standard / ultra / mega) + 兼容别名 (giga / low_gpu / full ...)
  ▲
core/                # geometry (SE3/Sim3/Brown-Conrady/KD-Tree), jstp_priors, data (Streaming LRU + 预去畸变),
                     # hardware (AutoComputeProfile), camera_paths, aruco_calib (多尺度 ArUco + Wigner-D SH)
  ▲
sfm/                 # features (GPU RootSIFT+BoW+LO-F-RANSAC), ba_lm (float64 解析 Schur BA),
                     # tracks (TrackBank+DLT), local_world, global_stitch (紧凑 CSR 序列化+Sim3), world_graph
field/               # ExplicitGaussianField + 流式/memmap/Sim(3) 变换/压缩 PLY I/O
train/               # renderer (gsplat_2dgs_packed + 3DGS), renderer_torch (CPU/纯 PyTorch 兜底),
                     # losses, growth (JSTP-MCMC + 扁平 surfel 保护), trainer, block_engine (蛇形 Halo Sync)
mesh/                # tsdf_mesh (GPU 多视角滤波 + TSDF + Embree LiDAR 验收), isaac_usd (零依赖 .usda 导出)
eval/                # heldout_align (早停位姿对齐), diagnostics (全量健康诊断), pose_eval (离线 COLMAP 对比)
viewer.py            # 本地交互式 viser 查看器 + 360° 环绕视频 (render-orbit)
cli.py               # 统一 CLI 入口
tests/               # 7 个测试套件（25 项数学、SfM、2DGS、Mesh、ArUco 闭环不变量）+ runner.py
```

## 常用命令

```powershell
# 1. 全量 25 项不变量校验（支持 --device cuda / cpu / --fast / --only）
python -m jstp_3dgs verify --device cuda

# 2. 环境与光栅化后端诊断
python -m jstp_3dgs doctor --check-gsplat

# 3. 零 COLMAP 端到端 2DGS 重建 + Isaac Sim 网格与 .usda 导出
python -m jstp_3dgs reconstruct `
  --images "datasets/mipnerf360_garden_images4" `
  --out "results/garden_run" `
  --preset ultra --device cuda --holdout-every 8 --extract-mesh --no-render-orbit

# 可选高阶开关：
#   --auto-aruco                 # 自动检测 ArUco 标定板并输出 scene_metric.ply + 对齐网格与视频
#   --aruco-config markers.json  # 自定义标定板尺寸/原点/平面配置
#   --optimize-distortion        # Stage 2 BA 联合标定 (k1, k2) 并在 2DGS 前自动去畸变
#   --refine-poses               # Stage 3 前 25% 步数带轨迹锚点微调位姿（默认几何锁定）
#   --use-exposure               # 开启每视角仿射曝光补偿
#   --stop-after-stage2          # 仅执行 Stage 1+2 相机对齐并输出 transforms.json

# 4. 独立提取 Isaac Sim RTX LiDAR + PhysX Collision 网格与 scene_isaac.usda
python -m jstp_3dgs extract-mesh `
  --ply results/garden_run/scene.ply `
  --transforms results/garden_run/transforms.json `
  --out results/garden_run/mesh --surface-mode 2dgs --device cuda

# 5. 生成可打印 300-DPI ArUco 标定纸 & 对已有场景执行 ArUco 真实尺度标定
python -m jstp_3dgs generate-aruco-sheet --out aruco_a4.png --ids 0,1,50 --paper a4 --nested
python -m jstp_3dgs calibrate-aruco --images /path/to/images --transforms run/transforms.json --ply run/scene.ply --out run

# 6. 诊断、离线位姿评测、压缩与巡检视频
python -m jstp_3dgs diagnose --run-dir results/garden_run --images datasets/mipnerf360_garden_images4 --device cuda
python -m jstp_3dgs eval-poses --pred results/garden_run/transforms.json --ref-colmap /path/to/ref/sparse/0
python -m jstp_3dgs compress-ply --in results/garden_run/scene.ply --out results/garden_run/scene.compressed.ply --sh-degree 1
python -m jstp_3dgs render-orbit --ply results/garden_run/scene.ply --transforms results/garden_run/transforms.json --out results/garden_run/orbit.mp4
```
