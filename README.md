# `jstp_3dgs` — 零 COLMAP 纯几何 2DGS/3DGS + Isaac Sim Real-to-Sim 重建管线

一套独立、轻量、**不依赖外部 COLMAP 二进制、也不依赖 VGGT / MASt3R 等任何外部 3D 预训练权重**的纯 Python/PyTorch 三维重建与机器人仿真资产（Real-to-Sim）交付管线：

- **Stage 1–2（内置纯几何 GPU SfM）**：GPU 批量 DoG + RootSIFT + BoW TF-IDF 检索（支持乱序图片）+ LO-F-RANSAC + 空间闭环 + 多世界 `Sim(3)` 拼接（含低视差拐角自动多世界回退 `AutoMultiWorld`）+ float64 解析 3×3 Schur 补 LM BA（支持焦距与 Brown-Conrady `(k1, k2)` 畸变联合标定）。
- **Stage 3（CUDA Packed 2DGS / 3DGS）**：直调 `gsplat_2dgs_packed` 光栅化（无 CUDA 时自动降级纯 PyTorch `torch_tile`），配备几何锁定训练、跨视角梯度冲突归因自适应 MCMC 增长、蛇形 Halo Sync 千万级分块流式合并与自动径向预去畸变。
- **Stage 4（Isaac Sim PhysX & RTX LiDAR 交付）**：PyTorch GPU 多视角深度一致性过滤 + 稀疏 `VoxelBlockGrid` TSDF 融合 + 外法向流形清理 + 零依赖原生 OpenUSD（`scene_isaac.usda` / `mesh_lidar.usda` / `mesh_collision.usda`）。
- **多尺度 ArUco 真实尺度标定**：按 ID 区间自动识别 `0.10–2.00 m` 标定板、生成 300-DPI A4/A3 嵌套打印纸、自动剔除墙面/离群标定板、流式 `Sim(3)` 变换 PLY（含 `l=1..3` 球谐 Wigner-D 旋转）。

> **项目定位说明**：`jstp_3dgs` 属于作者个人项目系列前缀；本仓库本质是一套**经典多视角几何 SfM + 2DGS + TSDF/OpenUSD** 工程管线（`core/jstp_priors.py` 中保留了 5 个轻量级几何与梯度启发式先验），并非基于神经网络学习的世界模型。

---

## 实测基准（严格纯图像，零 COLMAP / 零外部预训练权重）

| 场景 | 输入视角 | 模式 / 预设 | 位姿与对齐 | 留出 PSNR（对齐后） | 峰值显存 | Isaac Sim 网格（LiDAR 命中率 / 相对深度误差） |
| :--- | :---: | :--- | :--- | :---: | :---: | :--- |
| **Mip-NeRF 360 Room** | 311 (`1200×800`) | 3DGS (`mega`) | 中位旋转误差 `0.084°` · 焦距误差 `0.06%` | `30.16 dB` | `10.9 GB` (T4) | — |
| **Mip-NeRF 360 Bicycle** | 194 (`1200×800`) | 3DGS (`ultra`) | 中位旋转误差 `0.045°` · 焦距误差 `-0.02%` | `23.78 dB` | `7.1 GB` (T4) | — |
| **Mip-NeRF 360 Garden** | 185 (`900×600`) | 2DGS (`ultra`) | 零 COLMAP 全对齐 | `23.78 dB`（4.8 min） | `4.4 GB` (3090) | `599,999` 面 · `96.19%` / `0.199%` |
| **Mill-19 Rubble 航拍** | 1,678 (`1200×900`) | 2DGS (`giga`, 8 块) | `1,678/1,678` (100%) · 中位旋转 `0.791°` | `20.53 dB`（7.15M 高斯） | `4.7 GB` (3090) | `1,200,000` 面 · `98.92%` / `0.358%` |
| **实拍手持办公室 (`office.mp4`)** | 192 (`960×540`) | 2DGS (`ultra`, `v2.3.1`) | `188/192` 全闭环 · BA `0.439 px` | `25.67 dB`（训练 `27.89`） | **`3.8 GB`** (3090) | `599,999` 面 · `86.16%` / `0.204%` |

---

## 环境安装

需要 Python `>= 3.10` 和 PyTorch `>= 2.1`（推荐 CUDA 12.x；无 GPU 也可在 CPU 上跑纯 PyTorch 兜底和全量校验）：

```bash
# 1. 安装 PyTorch（按本机 CUDA 版本从 https://pytorch.org 安装）
pip install torch torchvision

# 2. 克隆并安装核心包（纯 CPU / 基础功能）
git clone https://github.com/ykykykk/jstp-3dgs.git
cd jstp-3dgs
pip install -e .

# 3. 按需安装可选组件（或直接 pip install -e ".[all]"）
pip install -e ".[cuda]"     # gsplat CUDA 2DGS/3DGS 光栅化后端（强烈推荐）
pip install -e ".[mesh]"     # Open3D + trimesh（Stage 4 TSDF 与 Isaac Sim 网格）
pip install -e ".[aruco]"    # OpenCV ArUco 多尺度真米制标定
pip install -e ".[viewer]"   # viser 交互查看器 + render-orbit 巡检视频
```

> **提示**：请以包目录的上一级为工作目录运行 `python -m jstp_3dgs ...`，或通过 `pip install -e .` 安装后直接使用 `jstp-3dgs ...`。

---

## 模块架构（严格无环）

```text
config.py            # 主预设 (smoke / standard / ultra / mega) + 兼容别名 (giga / low_gpu / full ...)
  ▲
core/                # geometry (SE3/Sim3/Brown-Conrady/KD-Tree), jstp_priors (轻量训练先验与几何护栏),
                     # data (Streaming LRU + 预去畸变), hardware (AutoComputeProfile), camera_paths,
                     # aruco_calib (多尺度 ArUco + Wigner-D SH 旋转)
  ▲
sfm/                 # features (GPU RootSIFT+BoW+LO-F-RANSAC+纯旋转校准), ba_lm (float64 解析 Schur BA),
                     # tracks (TrackBank+DLT), local_world, global_stitch (紧凑 CSR+Sim3), world_graph
field/               # ExplicitGaussianField + 流式/memmap/Sim(3) 变换/压缩 PLY I/O
train/               # renderer (gsplat_2dgs_packed + 3DGS), renderer_torch (CPU/纯 PyTorch 兜底),
                     # losses, growth (梯度冲突归因 + 自适应 MCMC + surfel 保护), trainer, block_engine
mesh/                # tsdf_mesh (GPU 多视角滤波 + TSDF + Embree LiDAR 验收), isaac_usd (零依赖 .usda 导出)
eval/                # heldout_align (早停位姿对齐), diagnostics (全量健康诊断), pose_eval (离线 COLMAP 对比)
viewer.py            # 本地交互式 viser 查看器 + 360° 环绕视频 (render-orbit)
cli.py               # 统一 CLI 入口
tests/               # 7 个测试套件（25 项数学、SfM、2DGS、Mesh、ArUco 闭环不变量）+ runner.py
```

---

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

# 常用高阶开关：
#   --auto-aruco                 # 自动检测 ArUco 标定板并输出 scene_metric.ply + 对齐网格与视频
#   --aruco-config markers.json  # 自定义标定板尺寸/原点/平面配置
#   --optimize-distortion        # Stage 2 BA 联合标定 (k1, k2) 并在 2DGS 前自动去畸变
#   --refine-poses               # Stage 3 前 25% 步数带轨迹锚点微调位姿（默认几何锁定）
#   --use-exposure               # 开启每视角仿射曝光补偿（手机自动曝光视频强烈建议开启）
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

## License

MIT License — 详见 [LICENSE](LICENSE)。
