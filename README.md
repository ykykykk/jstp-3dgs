# `jstp_3dgs` v3.2 — 零 COLMAP 纯几何 CCR-SfM + DirectSurfel + 多块原生 1:1 3DGS/2DGS + GPU-Direct-TSDF 重建管线

一套独立、轻量、**不依赖外部 COLMAP 二进制、也不依赖 VGGT / MASt3R 等任何外部 3D 预训练权重**的纯 Python/PyTorch 三维重建与机器人仿真资产（Real-to-Sim）交付管线。`v3.2` 在三项自研纯几何 GPU 核心算法基础上，实现了 **EXIF 软先验焦距联合自标定、通用 2DGS/3DGS 无空洞圆形平滑播种、严格掩码稀疏曝光优化、无权重起落架/瞬态遮挡鲁棒损失，以及面向 45MP 航拍的自动空间多块千万级原生 1:1 训练引擎**：

- **Stage 1–2（`CCR-SfM`：手性凸射线共识全局 SfM，`sfm/ccr_global.py`）**：
  - GPU 批量 DoG + RootSIFT + BoW TF-IDF 检索（支持乱序图片）+ LO-F-RANSAC；
  - 批量 GPU Essential 分解 + 标定纯旋转 Kabsch 兜底（免疫 0° 视差原地拐角）→ 谱/MST + Cauchy-IRLS `SO(3)` 全局旋转平均 → GPU 向量化已知旋转轨迹并查集 → **手性凸联合射线共识（CCR）**解析 3×3 轨迹 Schur 消元 + KKT 均值深度约束与 `1/z²` 尺度不变重加权 → 空间闭环 + 两阶段 float64 解析 Schur LM BA（**默认开启 `(k1, k2)` 径向畸变联合标定 + EXIF `±8%` 软先验焦距精调** + 轨迹跳变外点清洗 + **2DGS/3DGS 通用分块 GPU 零降采样预去畸变**；保留传统多世界增量 `Sim(3)` 求解作为 `--sfm-mode incremental` 回退）。
- **Stage 3（`DirectSurfel` + 自动空间多块千万级原生 1:1 训练引擎，`train/direct_surfel.py` / `train/growth.py` / `train/trainer.py` / `train/block_engine.py`）**：
  - **Step 0 通用无空洞表面播种（同时支持 2DGS 与 3DGS）**：144 混合空间最远点关键帧 96 平面逆深度 `5×5` RGB ZNCC 平面扫描 + 边缘覆盖率自适应几何一致性过滤（内区 3 视角共识、低重叠边缘自动保底不留洞）+ **10 轮圆形保边平滑屋顶封底**（无损封堵百米级无纹理铁皮厂房屋顶且遇深度悬崖自动截断）+ GPU 体素哈希去重；
  - **自动空间多块 + 块内 1:1 原生裁切过滤（`--preset high_density`）**：大场景自动按 3D 空间划分平衡分块（`CoarseScaffold` 先全局标定严格掩码稀疏曝光，再按蛇形 `HaloSync` 顺序分块精修，`4×3.5M` 合并输出 `11M+` 零浪费抗锯齿 3DGS，峰值显存暴降至 **6.6 GB**）；每块仅采样真正落入块内部的 `2048×1365` 1:1 原生块并开启完整工作集热缓存耗尽调度；
  - **锐化细节密度与鲁棒性**：全线透传 `absgrad=True`、精确原生像素分裂门控（`split_rad_px=3.0`）、平台-衰减 `lr_means` 调度、`92%` 高频梯度优先克隆权重、无方块伪影的圆形保边 `ResidualReseed`、**严格按视角掩码更新的稀疏曝光 Adam（零动量惯性漂移）**，以及**无权重瞬态/起落架遮挡鲁棒光度损失**。
- **Stage 4（`GPU-Direct-TSDF`：纯 PyTorch GPU 稀疏哈希 TSDF + 对偶 Surface Nets，`mesh/gpu_tsdf.py`）**：
  - 全程在 PyTorch GPU 完成多视角深度一致性滤波、紧致 `2³` 稀疏块 64-bit 哈希 TSDF 融合、零查表保证右手外法向绕序的 **GPU Dual Surface Nets** 等值面提取、GPU Shiloach-Vishkin 指针跳跃浮空碎块剔除、GPU Taubin 保体积平滑与网格预聚类，并零依赖导出原生 OpenUSD（`scene_isaac.usda` / `mesh_lidar.usda` / `mesh_collision.usda`，保留 Open3D CPU `VoxelBlockGrid` 作为 `--tsdf-backend open3d` 回退）。
- **零降采样原生全分辨率架构（硬性默认）**：`standard / ultra / high_density / mega / giga` 预设全线默认 `image_width=0, image_height=0, coarse_warmup_frac=0.0`（锁死原图原生分辨率、严禁降采样）；面对 4K / 8K / 45MP（`8192×5460`）超大原图，自动切换**主点平移 `K_crop` 1:1 原生像素象限监督 + 零误差分块拼接评估（与整图光栅化误差 `1.13e-6`）+ 自适应大内存 LRU 与异步解码预取**。
- **SuperSplat 开箱即用正向清洗导出 & 多尺度 ArUco 真实尺度标定**：
  - 流式 `O(1)` 内存 `clean_and_orient_ply_for_export`：自动剥离天空穹顶巨块与地下飞点、钳位 WebGL 安全 2DGS 厚度下限、按航拍飞行面/手持重力法向将 PLY 与 `transforms.json` 刚性对齐到标准 COLMAP/SuperSplat `-Y` 朝上居中坐标系（含精确 `l=1..3` Wigner-D 球谐旋转），对 `>=2.5M` 高斯自动伴随导出 ~4–10× 更小的 `scene.compressed.ply`；
  - ArUco 多尺度标定板自动识别 `0.10–2.00 m` 标定板、生成 300-DPI A4/A3 嵌套打印纸、自动剔除墙面/离群标定板并流式 `Sim(3)` 变换导出真米制资产。

> **项目定位说明**：`jstp_3dgs` 属于作者个人项目系列前缀；本仓库本质是一套**纯多视角几何 SfM + 2DGS + GPU Surface Nets / OpenUSD** 工程管线（`core/jstp_priors.py` 中保留了 5 个轻量级几何与梯度启发式先验），并非基于神经网络学习的世界模型。

---

## 实测基准（本地 RTX 3090 24 GB，严格纯图像、零 COLMAP / 零外部权重）

### 1. 实拍手持办公室长走廊闭环 (`office.mp4`, 192 视角 `960×540`)

| 指标 | `v2.3.1`（传统多世界 + 稀疏 2DGS + CPU TSDF） | `v3.0+`（`CCR-SfM` + `DirectSurfel-2DGS` + `GPU-Direct-TSDF`） | 提升 |
| :--- | :---: | :---: | :---: |
| **Stage 2 SfM 耗时** | `286.8 s` | **`57.4 s`** | **`5.0×` 加速** |
| **入组视角 / 轨迹 / BA 误差** | `188/192` · `28,494` · `0.439 px` | **`192/192` (100%)** · **`38,522`** · **`0.379 px`** | **全入组、精度更高** |
| **Stage 3 训练耗时（含初始化）** | `250.5 s`（4,500 步, `B=2`） | **`~183 s`**（`5.4s` DirectSurfel + 2,000 步, `B=4`） | **`1.4×` 加速** |
| **训练 PSNR / 留出对齐 PSNR** | `27.89 dB` / `25.67 dB` | **`28.23 dB`** / **`26.25 dB`** | **`+0.34` / `+0.58 dB`** |
| **Stage 4 网格 + USD 总耗时** | `155.9 s` | **`33.5 s`**（GPU Surface Nets 仅 `4.7 s`） | **`4.7×` 加速** |
| **网格外法向一致率 / 流形 / LiDAR 命中** | `0.766` · Edge-Manifold · `86.2%` | **`0.780`** · Edge-Manifold · `83.6%` | **更平滑、外法向更稳** |
| **Stage 2+3+4 核心总耗时** | `693.2 s`（11.6 min） | **`273.9 s`（4.6 min）** | **`2.5×` 加速** |

### 2. 全场景实测基准汇总

| 场景 | 输入视角 | 模式 / 预设 | 位姿与对齐 | 留出 PSNR（对齐后） | 峰值显存 | 交付物 / Isaac Sim 网格 |
| :--- | :---: | :--- | :--- | :---: | :---: | :--- |
| **Mip-NeRF 360 Room** | 311 (`1200×800`) | 3DGS (`mega`) | 中位旋转误差 `0.084°` · 焦距误差 `0.06%` | `30.16 dB` | `10.9 GB` (T4) | — |
| **Mip-NeRF 360 Bicycle** | 194 (`1200×800`) | 3DGS (`ultra`) | 中位旋转误差 `0.045°` · 焦距误差 `-0.02%` | `23.78 dB` | `7.1 GB` (T4) | — |
| **Mip-NeRF 360 Garden** | 185 (`900×600`) | 2DGS (`ultra`) | 零 COLMAP 全对齐 | `23.78 dB`（4.8 min） | `4.4 GB` (3090) | `599,999` 面 · `96.19%` / `0.199%` |
| **Mill-19 Rubble 航拍** | 1,678 (`1200×900`) | `CCR-SfM` + 2DGS (`giga`) | `1,678/1,678` · CCR 相对参考 ATE `0.003%` / `0.037°` · `0.386 px` | `20.53 dB`（7.15M 高斯） | `4.7 GB` (3090) | `1,200,000` 面 · `98.92%` / `0.358%` |
| **实拍手持办公室 (`office.mp4`)** | 192 (`960×540`) | `v3.0` (`ultra`) | `192/192` 全闭环 · CCR `57.4s` · BA `0.379 px` | **`26.25 dB`**（训练 **`28.23`**） | `4.7 GB` (3090) | `599,999` 面 (`33.5s`) · `83.60%` / `0.363%` |
| **DJI Zenmuse P1 45MP 航拍** | 503 (**原生 `8192×5460`**) | **`v3.2` (`high_density`, 4 块原生 1:1 抗锯齿 3DGS)** | **`492/503`** · BA **`0.750 px`** (`0.091 px@1K`) · 自标定 `f=8191.7px, k1=-0.0409, k2=-0.0286` | **`20.89 dB`**（原始留出 **`20.88 dB`**, `healthy`, 预览 `21.8–22.8 dB`） | **`6.6 GB`** (3090) | **`11,147,049` 零浪费正向 3DGS**（`scene.ply` + `651 MB` `scene.compressed.ply`）· `713,303` 面 GPU-TSDF 网格 (`3.45s`, `outward_nrm=0.870`) |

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
pip install -e ".[cuda]"     # gsplat CUDA 2DGS/3DGS 光栅化与 SelectiveAdam（强烈推荐）
pip install -e ".[mesh]"     # Open3D + trimesh（Stage 4 TSDF 与 Isaac Sim 网格）
pip install -e ".[aruco]"    # OpenCV ArUco 多尺度真米制标定
pip install -e ".[viewer]"   # viser 交互查看器 + render-orbit 巡检视频
```

> **提示**：请以包目录的上一级为工作目录运行 `python -m jstp_3dgs ...`，或通过 `pip install -e .` 安装后直接使用 `jstp-3dgs ...`。

---

## 模块架构（严格无环）

```text
config.py            # 主预设 (smoke / standard / ultra / high_density / mega) + 兼容别名 (giga / low_gpu / full ...)
  ▲
core/                # geometry (SE3/Sim3/Brown-Conrady/KD-Tree), jstp_priors (轻量训练先验与几何护栏),
                     # data (Streaming LRU + GPU 分块预去畸变), hardware (AutoComputeProfile), camera_paths (通用航拍/手持正向估计),
                     # aruco_calib (多尺度 ArUco + Wigner-D SH 旋转)
  ▲
sfm/                 # ccr_global (CCR-SfM 全局旋转平均+手性凸射线共识+径向畸变联合 BA), features (GPU RootSIFT+BoW+LO-F-RANSAC),
                     # ba_lm (float64 解析 Schur BA), tracks (TrackBank+DLT), local_world, global_stitch, world_graph
field/               # ExplicitGaussianField (GPU 视锥裁剪) + 流式/memmap/正向清洗/Sim(3) 变换/SuperSplat 压缩 PLY I/O
train/               # direct_surfel (GPU ZNCC 平面扫描定向 2D 面元 + 深度膨胀补洞 ResidualReseed),
                     # renderer (gsplat_2dgs_packed + 3DGS + 15-ch 可分离 SSIM), renderer_torch (CPU 兜底),
                     # losses, growth (2DGS 面积守恒分裂 + 零浪费微尘回收), trainer (SelectiveAdam + LRU 窗口预取), block_engine
mesh/                # gpu_tsdf (GPU 稀疏哈希 TSDF + Dual Surface Nets + GPU 碎块/Taubin/预聚类),
                     # tsdf_mesh (GPU 多视角滤波 + Embree LiDAR 验收), isaac_usd (零依赖 .usda 导出)
eval/                # heldout_align (早停位姿对齐), diagnostics (全量健康诊断), pose_eval (离线 COLMAP 对比)
viewer.py            # 本地交互式 viser 查看器 + 360° 环绕视频 (render-orbit)
cli.py               # 统一 CLI 入口
tests/               # 7 个测试套件（32 项数学、CCR-SfM、DirectSurfel、原生分块、圆形保边补洞、瞬态遮挡鲁棒权重、多块稀疏曝光、GPU Surface Nets、ArUco 不变量）+ runner.py
```

---

## 常用命令

```powershell
# 1. 全量 32 项不变量校验（支持 --device cuda / cpu / --fast / --only）
python -m jstp_3dgs verify --device cuda

# 2. 环境与光栅化后端诊断
python -m jstp_3dgs doctor --check-gsplat

# 3. 零 COLMAP 端到端 2DGS 重建 + Isaac Sim 网格与 .usda 导出
python -m jstp_3dgs reconstruct `
  --images "datasets/mipnerf360_garden_images4" `
  --out "results/garden_run" `
  --preset ultra --device cuda --holdout-every 8 --extract-mesh --no-render-orbit

# 3b. 45MP 大规模航拍自动多块千万级高密度重建（原生零降采样 + 抗锯齿 3DGS + 自动导出正向 scene.ply 与 scene.compressed.ply）
python -m jstp_3dgs reconstruct `
  --images "path/to/dji_p1_45mp_photos" `
  --out "results/dji_high_density" `
  --preset high_density --device cuda --holdout-every 8 --extract-mesh

# 常用高阶开关：
#   --preset {smoke,standard,ultra,high_density,mega,giga}  # 预设（high_density 自动多块 11M+ 抗锯齿 3DGS，显存仅 ~6.6 GB）
#   --sfm-mode {ccr,incremental}         # Stage 2 求解器（默认 ccr 全局手性凸射线共识）
#   --[no-]optimize-distortion           # Stage 2 BA 联合标定 (k1, k2) 与 EXIF 软先验焦距并通用去畸变（默认 ON）
#   --[no-]direct-surfel-init            # Stage 3 GPU ZNCC 平面扫描 Step-0 表面播种（2DGS/3DGS 通用，默认 ON）
#   --[no-]use-exposure                  # 开启/关闭严格掩码零均值每视角曝光自适应（high_density 默认 ON）
#   --[no-]transient-robust-loss         # 开启/关闭无权重起落架/移动物体瞬态遮挡鲁棒权重（默认 ON）
#   --tsdf-backend {gpu_surfacenets,open3d}  # Stage 4 TSDF 后端（默认 gpu_surfacenets）
#   --auto-aruco                         # 自动检测 ArUco 标定板并输出 scene_metric.ply + 对齐网格与视频
#   --aruco-config markers.json          # 自定义标定板尺寸/原点/平面配置
#   --refine-poses                       # Stage 3 前 25% 步数带轨迹锚点微调位姿（默认几何锁定）
#   --stop-after-stage2                  # 仅执行 Stage 1+2 相机对齐并输出 transforms.json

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
