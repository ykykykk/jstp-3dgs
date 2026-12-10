# `jstp_3dgs` v4.0 — 零 COLMAP 纯几何摄影测量优先 CCR-SfM + GPU PatchMatch MVS + 表面流形潜空间 SDF 3DGS/2DGS + GPU-Direct-TSDF 重建管线

一套独立、轻量、**不依赖外部 COLMAP 二进制、也不依赖 VGGT / MASt3R 等任何外部 3D 预训练权重、零 C++/nvcc 编译依赖**的纯 Python/PyTorch 三维重建与机器人仿真资产（Real-to-Sim）交付管线。`v4.0` 完成了**摄影测量优先（Photogrammetry-First）+ 表面流形约束 + 多分辨率哈希潜空间隐式 SDF 交替精炼 + 独立高光反射层**全栈升级，从数学上彻底根除空中浮空高斯，并实现了大平面大椭圆与边缘细长椭圆的多尺度各向异性贴合：

- **Stage 1–2（`CCR-SfM`：手性凸射线共识全局 SfM，`sfm/ccr_global.py` / `sfm/tracks.py`）**：
  - GPU 批量 DoG + RootSIFT + BoW TF-IDF 检索（支持乱序图片）+ LO-F-RANSAC；
  - 批量 GPU Essential 分解 + 标定纯旋转 Kabsch 兜底 → 谱/MST + Cauchy-IRLS `SO(3)` 全局旋转平均 → GPU 向量化轨迹并查集 → **手性凸联合射线共识（CCR）**解析 3×3 Schur 消元 → 空间闭环 + 两阶段 float64 解析 Schur LM BA（默认 `(k1, k2)` 径向畸变联合标定 + EXIF `±8%` 软先验焦距精调 + **Stage 2 稀疏孤立/浮空外点清洗 `clean_sparse_point_cloud`** + **零降采样分块 GPU 预去畸变与有效边界像素掩码 `get_valid_mask`**；保留传统多世界增量求解作为 `--sfm-mode incremental` 回退）。
- **Stage 2.5（纯 PyTorch GPU 倾斜平面 PatchMatch MVS + 多尺度各向异性自适应初始化，`sfm/patchmatch_mvs.py`）**：
  - **纯 GPU 倾斜平面 PatchMatch MVS**：两阶段（Pass 1 多尺度红黑棋盘格传播 + Pass 2 多视角几何深度一致性滤波）+ `3×3×3` 表面连通域除噪 + 跨视角光度核验的无纹理平滑屋顶封底 + 边缘外围 SfM 补盲，直接输出摄影测量级稠密点云（`dense_mvs.ply`）与百余张多视角验证深度图（也支持通过 `--init-ply` 直接导入 Metashape / COLMAP / OpenMVS 外部稠密点云）；
  - **多尺度各向异性自适应初始化（`adapt_mvs_cloud_multiscale_anisotropic`）**：纯 GPU `O(N)` 三级曲率、RGB 标准差与每体素 **`luma_range = max - min`** 门控自适应抽稀（仅空白无纹理屋顶合并为大椭圆，道路标线/砖缝/台阶/天窗格栅 100% 保留精细各向异性点并打破 `s_x == s_y` 旋转鞍点），兼顾高密度 1:1 细节与零冗余覆盖。
- **Stage 3（表面流形约束 + 潜空间隐式 SDF 交替精炼 + 自由空间可见性雕刻 + 独立高光层，`field/surface_manifold.py` / `train/visibility_carving.py` / `train/trainer.py` / `train/growth.py` / `train/block_engine.py`）**：
  - **单侧法向贴合与形状自适应面内旋转（`--[no-]surface-manifold-lock`）**：GPU `O(N)` 分块 cuSOLVER 安全 3×3 局部邻域协方差特征值分类（Planar 平面 / Ridge 棱边 / Volumetric 植被）——主表面点严格满足 `h ≤ 0`（Planar `[-0.35·h_in, 0]`、Ridge `[-h_in, 0]`，彻底禁止向上漂入空气！），旋转按局部几何限幅（Planar 严格 `1-DoF` 邻域平面内旋转、Ridge `≤ 12°`、植被 `≤ 38°`）；在 `SelectiveAdam` 下支持 `active_mask` 局部可见投影（450 万高斯单步从 `30.9 ms` 降至 **`2.5 ms` / `12.4×` 加速**）；
  - **6 级多分辨率哈希潜空间隐式 SDF 交替精炼（`--[no-]latent-sdf-refine`，`LatentSurfaceSDF`）**：纯 PyTorch 6 级 3D 哈希表（`16..512`，`<32 MB` 显存）+ Neuralangelo 有限差分法向与曲率平滑；引入**像素世界尺度上限（`≤ 4.5 px`）**且严格仅吸附纯 Planar 平面锚点（绝不磨圆 45MP 建筑墙角/窗户/台阶/天窗格栅），训练中定期用排高光主表面渲染采样更新潜空间 SDF（单次 ~`6.5 s`）；
  - **严格门控的独立高光/反射层**：仅在实体表面（`opacity ≥ 0.55`）上检测到强多视角尺度无关 SH 冲突（金属反光、玻璃窗、镜面球、水面）时，在反射面后方（`h ∈ [-2.5·h_in, +0.12·h_in]`）生成独立高光高斯（上限 `≤ 4%`，保留自由 3D 旋转与 `10×` 更轻的高阶 SH 正则，豁免埋地裁剪与不透明度二值化，且绝不污染主表面 SDF 平面）；
  - **确定性自由空间可见性雕刻 & 多块全局 MVS 曝光标定**：训练中叠加 MVS 深度监督 + 自由空间射线惩罚 + 不透明度二值化锐化 + 周期性 `FreeSpaceCarve`；多块模式跳过模糊 `CoarseScaffold`，由 MVS 点云 `7.5 s` 一次全局标定全视角曝光并跨块冻结（彻底消除块间接缝色差），配合蛇形 `HaloSync` 实现千万级 45MP 零降采样原生 1:1 训练。
- **Stage 4（`GPU-Direct-TSDF`：纯 PyTorch GPU 稀疏哈希 TSDF + 对偶 Surface Nets，`mesh/gpu_tsdf.py` / `mesh/tsdf_mesh.py`）**：
  - 24 GB 显存直接全量驻留最高 `18M` 高斯加速深度渲染，GPU 紧致 `2³` 稀疏块 64-bit 哈希 TSDF 融合 + Dual Surface Nets + GPU 浮空碎块剔除 + Taubin 保体积平滑，零依赖导出原生 OpenUSD（`scene_isaac.usda` / `mesh_lidar.usda` / `mesh_collision.usda`）；
  - 全自动形态与几何健康诊断（`diagnostics.json` + 垂直剖面图 `preview_cross_section.png` + 自由空气近景低仰角视图 `preview_low_oblique.png`），定量报告悬浮率 `freespace_floater_pct`、平面法向贴合中位角 `planar_normal_align_deg_p50`、多尺度跨度 `scale_p90_over_p10` 与椭圆各向异性分布。
- **零降采样原生全分辨率架构（硬性默认） & 原生多级精度训练型 PLY 导出（`train/lod_export.py`）**：
  - `standard / ultra / high_density / mega / giga` 预设全线默认 `image_width=0, image_height=0, coarse_warmup_frac=0.0`；超大原图自动主点平移 `K_crop` 1:1 裁切监督（24 GB GPU 上 `3×3` `5.2MP` 原生块）；自动导出正向清洗原生 `scene.ply` 与多尺度 ArUco 真米制标定；
  - **训练型原生多级精度 `.ply` 金字塔（`v4.2`，`export-lods` / `reconstruct --export-lods`，仅输出标准二进制 `.ply`，不依赖外部压缩容器格式）**：面向“极小体积/极低点数但仍要高画质”场景，按「边缘加权多视角透射率覆盖 $W_{v,i}$ + 精确 Hutchinson 去透明度雅可比敏感度 $S_{v,i}$ 联合评分 → 双模式防空洞骨架（大范围航拍自适应 2D 地面足迹网格 + 360° 环拍 3D 体素骨架）+ 全局 Top-K 选点 → 尺度感知切面膨胀 → 渐进级联（单跳 `≤3.5×`）→ **Nyquist 自适应全图金字塔 + Epoch 驱动调度**（45MP 航拍从 `0.08` 轮跃升至 `5.5–14` 满轮）+ 表面流形单侧锁定 + 延迟触发瞬态遮挡掩码（`>35%` 步且 `alpha>0.85`，先补洞再滤除无人机起落架）+ 严格 fp32 数值稳定 SSIM + 零浪费死点回收 + 同级 `report.json` 自动继承」导出 `lods/scene_lod1_high.ply` ～ `scene_lod4_tiny.ply`（支持原图多视角精调与无原图 Teacher-Student 自蒸馏双模式），并生成 `lods_report.json` 与 `lods_comparison.png`。

> **项目定位说明**：`jstp_3dgs` 属于作者个人项目系列前缀；本仓库本质是一套**纯多视角几何 SfM + GPU PatchMatch MVS + 表面流形潜空间 SDF 3DGS/2DGS + GPU Surface Nets / OpenUSD** 工程管线（`core/jstp_priors.py` 中保留了 5 个轻量级几何与梯度启发式先验），不依赖任何外部预训练 3D 模型权重。

---

## 实测基准（本地 RTX 3090 24 GB，严格纯图像、零 COLMAP / 零外部权重）

### 1. Mip-NeRF 360 Garden 原生分辨率 `v3.x` vs `v4.0` 对比（185 视角 `1297×840`，零降采样）

| 指标 | `v3.x`（DirectSurfel-2DGS） | **`v4.0`（PatchMatch MVS + SurfaceManifold + LatentSDF + Specular）** | 提升 |
| :--- | :---: | :---: | :---: |
| **原始留出 PSNR (`heldout_psnr`)** | `23.78 dB` | **`24.97 dB`**（训练 **`26.40 dB`**，对齐增益仅 `+0.01 dB`） | **`+1.19 dB`** |
| **自由空间空中悬浮率 (`freespace_floater_pct`)** | `>1–5%` | **`0.041%`**（垂直剖面与近景零浮空雾团） | **根除浮空点** |
| **严格平面法向贴合中位角 (`planar_normal_align_deg_p50`)** | 无约束 | **`4.31°`**（主表面严格平面占比 **`53.7%`**，单侧 `h ≤ 0` + `1-DoF` 旋转） | **激光扫描级贴合** |
| **多尺度各向异性分布** | 退化圆点为主 | **圆点(`＜1.5`) `22.1%` · 拉长椭圆(`＞3:1`) `37.75%` · `p90/p10 = 11.16×` · `＞12:1` 细针 `0.43%`** | **大面大椭圆+锐利棱边** |
| **独立高光反射层** | 无 | **`4.16%`**（自动锁定桌面金属反光环与镜面球，豁免埋地裁剪且不污染主平面） | **反光与几何解耦** |
| **Stage 4 网格 LiDAR 命中率 / 深度误差** | `96.19%` / `0.199%` | **`98.92%`** / **`0.122%`**（`599,998` 流形面，`35.7 s`，`outward_nrm=0.854`） | **`+2.73%` 命中 / 误差减半** |

> **Garden 完整实测输出下载**：全部基础重建文件（`scene.ply`、`dense_mvs.ply`、全套 Isaac Sim / LiDAR / PhysX 网格、报告预览图与阶段缓存）及最新 **`v4.2` 原生多级精度 `.ply` 金字塔**（`scene_lod1_high.ply` ～ `scene_lod4_tiny.ply`）已归档至 [`examples/garden_v40/`](./examples/garden_v40/README.md) 与 GitHub Release [`v4.0.1`](https://github.com/ykykykk/jstp-3dgs/releases/tag/v4.0.1) / [`v4.2.0`](https://github.com/ykykykk/jstp-3dgs/releases/tag/v4.2.0)。

### 2. 全场景实测基准汇总

| 场景 | 输入视角 | 模式 / 预设 | 位姿与对齐 | 留出 PSNR | 峰值显存 | 交付物 / Isaac Sim 网格 |
| :--- | :---: | :--- | :--- | :---: | :---: | :--- |
| **Mip-NeRF 360 Garden** | 185 (**原生 `1297×840`**) | **`v4.0` (`ultra`, `3dgs` 流形+潜空间 SDF)** | **`185/185`** · BA **`0.421 px`** · PatchMatch `3.26M` 点 | **原始 `24.97 dB`**（训练 `26.40 dB`） | `11.8 GB` (3090) | **`3.27M`** 零浮空 3DGS (`0.041%` 浮空, `4.31°` 贴合) · `599,998` 面 (`98.92%` / `0.122%`) |
| **Mip-NeRF 360 Room** | 311 (`1200×800`) | 3DGS (`mega`) | 中位旋转误差 `0.084°` · 焦距误差 `0.06%` | `30.16 dB` | `10.9 GB` (T4) | — |
| **Mip-NeRF 360 Bicycle** | 194 (`1200×800`) | 3DGS (`ultra`) | 中位旋转误差 `0.045°` · 焦距误差 `-0.02%` | `23.78 dB` | `7.1 GB` (T4) | — |
| **Mill-19 Rubble 航拍** | 1,678 (`1200×900`) | `CCR-SfM` + 2DGS (`giga`) | `1,678/1,678` · ATE `0.003%` / `0.037°` · `0.386 px` | `20.53 dB`（7.15M 高斯） | `4.7 GB` (3090) | `1,200,000` 面 · `98.92%` / `0.358%` |
| **实拍手持办公室 (`office.mp4`)** | 192 (`960×540`) | `v3.0` (`ultra`) | `192/192` 全闭环 · CCR `57.4s` · BA `0.379 px` | **`26.25 dB`**（训练 **`28.23`**） | `4.7 GB` (3090) | `599,999` 面 (`33.5s`) · `83.60%` / `0.363%` |
| **DJI Zenmuse P1 45MP 航拍** | 503 (**原生 `8192×5460`**) | **`v4.0.1` (`high_density`, 4 块原生 1:1 流形+潜空间 SDF)** | **`492/503`** · BA **`0.750 px`** (`0.091 px@1K`) · PatchMatch **`16.70M`** 点 · 全局 MVS 曝光零接缝 | **原始 `21.41 dB`**（训练 **`21.67 dB`**，单视图最高 **`23.65 dB`**，`+0.53 dB` vs `v3.2`，`0.00 dB` 漂移） | `11.7 GB` (3090) | **`14,193,135`** 零浮空 3DGS（**`0.014%` 浮空** · 剖面厚度 `1.43%` 航高 · 原生多级 PLY `473→5.0 MB`）· `599,999` 流形面 (`46.7 s`, `outward_nrm=0.928`, **`99.74%`** / `0.169%`) |

### 3. 原生多级精度训练型 `.ply` 实测（`v4.2`，纯标准 3DGS `.ply`，非压缩容器）

| 场景 | 档位 | 高斯点数（压缩倍） | SH 阶数 | 原生 `.ply` 大小（体积倍） | 留出 PSNR（原始） | 覆盖率 / 远距飞点 / 死点率 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Mip-NeRF 360 Garden** (`772.7 MB` / `3.27M`) | `lod1_high` | `980,146` (`3.3×`) | `SH3` | **`231.82 MB`** (`3.3×`) | **`25.13 dB`** (训 `26.44`) | `99.5%` / `0.000%` / `0.0%` |
| **Mip-NeRF 360 Garden** | `lod2_medium` | `326,715` (`10.0×`) | `SH2` | **`51.10 MB`** (`15.1×`) | **`24.57 dB`** (训 `25.60`) | `98.5%` / `0.000%` / `0.0%` |
| **Mip-NeRF 360 Garden** | `lod3_low` | `98,015` (`33.3×`) | `SH1` | **`9.72 MB`** (`79.5×`) | **`23.44 dB`** (训 `24.13`) | `91.4%` / `0.000%` / `0.0%` |
| **Mip-NeRF 360 Garden** | **`lod4_tiny`** | **`32,672` (`100×`)** | `SH1` | **`3.24 MB` (`238.4×`)** | **`22.45 dB`**（对比直接剪枝 `14.24 dB` **`+8.21 dB`**） | `73.8%` / `0.000%` / `0.0%` |
| **DJI P1 45MP 航拍** (`3.36 GB` / `14.19M`) | `lod1_high` | `2,000,000` (`7.1×`) | `SH3` | **`473.02 MB`** (`7.1×`) | **`21.44 dB`** (`+1.38 dB` vs v4.1) | **`100.0%`** / `0.000%` / `0.0%` |
| **DJI P1 45MP 航拍** | `lod2_medium` | `600,000` (`23.7×`) | `SH2` | **`93.84 MB`** (`35.8×`) | **`21.18 dB`** (`+1.46 dB` vs v4.1) | **`100.0%`** / `0.000%` / `0.0%` |
| **DJI P1 45MP 航拍** | `lod3_low` | `180,000` (`78.9×`) | `SH1` | **`17.85 MB`** (`188.0×`) | **`20.91 dB`** (`+1.62 dB` vs v4.1) | **`99.9%`** / `0.000%` / `0.0%` |
| **DJI P1 45MP 航拍** | **`lod4_tiny`** | **`50,000` (`283.9×`)** | `SH1` | **`4.96 MB` (`676.8×`)** | **`20.48 dB`** (`+1.50 dB` vs v4.1，**4.96 MB 反超旧版 473 MB**) | **`94.1%`** / `0.000%` / `0.0%` |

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
core/                # geometry (SE3/Sim3/Brown-Conrady/KD-Tree), jstp_priors (尺度无关 SH 冲突归因与几何护栏),
                     # data (Streaming LRU + GPU 分块预去畸变 + 径向有效像素掩码), hardware (AutoComputeProfile),
                     # camera_paths (通用航拍/手持正向估计), aruco_calib (多尺度 ArUco + Wigner-D SH 旋转)
  ▲
sfm/                 # ccr_global (CCR-SfM 全局旋转平均+手性凸射线共识+径向畸变联合 BA), features (GPU RootSIFT+BoW+LO-F-RANSAC),
                     # ba_lm (float64 解析 Schur BA), tracks (TrackBank+DLT+稀疏外点清洗),
                     # patchmatch_mvs (纯 GPU 倾斜平面 PatchMatch MVS + 几何一致性融合 + 多尺度各向异性自适应初始化),
                     # local_world, global_stitch, world_graph
field/               # ExplicitGaussianField (GPU 视锥裁剪) + surface_manifold (多分辨率哈希潜空间隐式 SDF + 单侧贴合 + 1-DoF 面内旋转) +
                     # 流式/memmap/正向清洗/Sim(3) 变换原生标准 PLY I/O
train/               # visibility_carving (MvsDepthBank + 自由空间射线惩罚 + FreeSpaceCarve + 排高光 SDF 表面采样),
                     # direct_surfel (DirectSurfel 回退 + 圆形保边 ResidualReseed),
                     # renderer (gsplat_2dgs_packed + 3DGS + 15-ch 可分离 SSIM), renderer_torch (CPU 兜底),
                     # losses (巨块尺度屏障 + 独立高光 SH3 轻正则), growth (各向异性分裂 + 门控高光层生成 + 零浪费微尘回收),
                     # trainer (SurfaceManifold + LatentSDF 交替精炼 + SelectiveAdam), block_engine (全局 MVS 曝光标定 + 蛇形 HaloSync),
                     # lod_export (原生多级精度训练型 PLY 导出：渲染重要性+Hutchinson 敏感度+空间骨架+流形锁定重训练)
mesh/                # gpu_tsdf (GPU 稀疏哈希 TSDF + Dual Surface Nets + GPU 碎块/Taubin/预聚类),
                     # tsdf_mesh (18M 全驻留 GPU 多视角滤波 + Embree LiDAR 验收), isaac_usd (零依赖 .usda 导出)
eval/                # heldout_align (早停位姿对齐), diagnostics (形态各向异性/平面法向贴合/垂直剖面/近景自由空气诊断), pose_eval
viewer.py            # 本地交互式 viser 查看器 + 360° 环绕视频 (render-orbit)
cli.py               # 统一 CLI 入口
tests/               # 9 个测试套件（41 项数学、CCR-SfM、PatchMatch MVS、自由空间雕刻、多尺度各向异性、表面流形潜空间 SDF、独立高光层、多级训练型 PLY、GPU Surface Nets、ArUco 不变量）+ runner.py
```

---

## 常用命令

```powershell
# 1. 全量 41 项不变量校验（支持 --device cuda / cpu / --fast / --only）
python -m jstp_3dgs verify --device cuda

# 2. 环境与光栅化后端诊断
python -m jstp_3dgs doctor --check-gsplat

# 3. 零 COLMAP 端到端 v4.0 重建（PatchMatch MVS + 表面流形 + 潜空间 SDF + 独立高光层 + Isaac Sim 网格）
python -m jstp_3dgs reconstruct `
  --images "datasets/mipnerf360_garden_images4" `
  --out "results/garden_v40" `
  --preset ultra --surface-mode 3dgs --device cuda --holdout-every 8 --extract-mesh --no-render-orbit

# 3b. 45MP 大规模航拍自动多块千万级高密度重建（原生零降采样 + 抗锯齿 3DGS + 自动导出正向 scene.ply 与多级精度原生 lods/scene_lod*.ply）
python -m jstp_3dgs reconstruct `
  --images "path/to/dji_p1_45mp_photos" `
  --out "results/dji_high_density" `
  --preset high_density --device cuda --holdout-every 8 --extract-mesh

# 常用高阶开关：
#   --preset {smoke,standard,ultra,high_density,mega,giga}  # 预设（ultra/high_density 全线零降采样原生分辨率）
#   --surface-mode {3dgs,2dgs}           # 高斯模式（均原生兼容 SurfaceManifold + LatentSurfaceSDF）
#   --sfm-mode {ccr,incremental}         # Stage 2 求解器（默认 ccr 全局手性凸射线共识）
#   --[no-]patchmatch-mvs                # Stage 2.5 纯 GPU 倾斜平面 PatchMatch MVS 与自由空间雕刻（默认 ON）
#   --mvs-max-side 1600                  # PatchMatch MVS 深度金字塔最大边长（按预设默认 1280–2048）
#   --mvs-max-keyframes 144              # PatchMatch MVS 关键帧数量（按预设默认 96–200）
#   --init-ply dense.ply                 # 可选：直接导入外部摄影测量稠密点云 PLY（Metashape/COLMAP/OpenMVS）
#   --[no-]surface-manifold-lock         # 单侧法向内凹约束（零空中浮空）+ 形状自适应面内旋转锁定（默认 ON）
#   --[no-]latent-sdf-refine             # 周期性多分辨率哈希潜空间隐式 SDF 交替精炼（默认 ON）
#   --sdf-refine-interval 1000           # 潜空间 SDF 交替精炼步数间隔（默认 1000，high_density 默认 2000）
#   --[no-]optimize-distortion           # Stage 2 BA 联合标定 (k1, k2) 与 EXIF 软先验焦距并通用去畸变（默认 ON）
#   --[no-]use-exposure                  # 开启/关闭严格掩码每视角曝光自适应（多块自动全局 MVS 一次标定并冻结）
#   --[no-]transient-robust-loss         # 开启/关闭无权重起落架/移动物体瞬态遮挡鲁棒权重（默认 ON）
#   --tsdf-backend {gpu_surfacenets,open3d}  # Stage 4 TSDF 后端（默认 gpu_surfacenets）
#   --auto-aruco                         # 自动检测 ArUco 标定板并输出 scene_metric.ply + 对齐网格与视频
#   --aruco-config markers.json          # 自定义标定板尺寸/原点/平面配置
#   --refine-poses                       # Stage 3 前 25% 步数带轨迹锚点微调位姿（默认几何锁定）
#   --[no-]export-lods                   # 导出训练型原生多级精度 .ply 至 <out>/lods/（生产预设默认 ON，仅标准 .ply）
#   --lod-levels "auto"                  # 自定义多级点数/比例/SH（如 "800k,250k,80k,25k"、"25%,10%,3%,1%" 或 "low=80k:sh1,tiny=25k:sh0"）
#   --lod-steps 0                        # 每级微调步数（默认 0 自动按密度与硬件缩放）
#   --stop-after-stage2                  # 仅执行 Stage 1+2 相机对齐并输出 transforms.json

# 3c. 对已有 scene.ply 独立导出训练型原生多级精度 .ply（自动继承同级 report.json 的 surface_mode/曝光/遮挡/留出配置；省略 --images 时启用 Teacher 自蒸馏）
python -m jstp_3dgs export-lods `
  --ply results/garden_v40/scene.ply `
  --transforms results/garden_v40/transforms.json `
  --images datasets/mipnerf360_garden_images4 `
  --out results/garden_v40/lods --levels auto --device cuda

# 4. 独立提取 Isaac Sim RTX LiDAR + PhysX Collision 网格与 scene_isaac.usda
python -m jstp_3dgs extract-mesh `
  --ply results/garden_run/scene.ply `
  --transforms results/garden_run/transforms.json `
  --out results/garden_run/mesh --surface-mode 2dgs --device cuda

# 5. 生成可打印 300-DPI ArUco 标定纸 & 对已有场景执行 ArUco 真实尺度标定
python -m jstp_3dgs generate-aruco-sheet --out aruco_a4.png --ids 0,1,50 --paper a4 --nested
python -m jstp_3dgs calibrate-aruco --images /path/to/images --transforms run/transforms.json --ply run/scene.ply --out run

# 6. 诊断、离线位姿评测与巡检视频
python -m jstp_3dgs diagnose --run-dir results/garden_run --images datasets/mipnerf360_garden_images4 --device cuda
python -m jstp_3dgs eval-poses --pred results/garden_run/transforms.json --ref-colmap /path/to/ref/sparse/0
python -m jstp_3dgs render-orbit --ply results/garden_run/scene.ply --transforms results/garden_run/transforms.json --out results/garden_run/orbit.mp4
```

---

## AI Agent Skills（`.agents/skills/`）

本仓库已在 [`.agents/skills/`](./.agents/skills/) 下将全部核心能力封装为标准 **Agent Skills**，支持 Antigravity、Cursor、Codex、Claude Code 等 AI Agent 自动发现与按需加载，直接用自然语言指挥 AI 操作整个重建与交付管线：

| Skill | 对应命令 / 能力 | 适用任务 |
| :--- | :--- | :--- |
| [`reconstruct-3dgs`](./.agents/skills/reconstruct-3dgs/SKILL.md) | `reconstruct` + 基准拉取 / Colab 打包 | 零 COLMAP 端到端重建（手持环拍 / 45MP 航拍 / 外部点云初始化 / 断点续跑 / Stage 1–2 对齐） |
| [`export-3dgs-lods`](./.agents/skills/export-3dgs-lods/SKILL.md) | `export-lods` | 训练型原生多级精度 `.ply` 金字塔导出（原图 Nyquist 金字塔精调 / 无原图 Teacher 自蒸馏） |
| [`extract-isaac-mesh`](./.agents/skills/extract-isaac-mesh/SKILL.md) | `extract-mesh` | GPU-Direct-TSDF 提取 Isaac Sim RTX LiDAR 与 PhysX 碰撞网格及 `.usda` 场景 |
| [`calibrate-aruco-metric`](./.agents/skills/calibrate-aruco-metric/SKILL.md) | `generate-aruco-sheet`, `calibrate-aruco` | 生成 300-DPI 可打印 ArUco 标定纸与真实米制 Sim(3) / 重力正向 / Wigner-D SH 旋转标定 |
| [`diagnose-and-verify-3dgs`](./.agents/skills/diagnose-and-verify-3dgs/SKILL.md) | `doctor`, `verify`, `diagnose`, `eval-poses`, `inspect-ply` | 环境自检、41 项不变量校验、浮空/贴合/留出诊断、COLMAP 离线位姿评测与 PLY 快速体检 |
| [`preview-and-render-3dgs`](./.agents/skills/preview-and-render-3dgs/SKILL.md) | `render-orbit`, `view` | 离线 360° 环绕 / 轨迹巡检视频渲染与实时交互式 `viser` GPU 查看器 |

## License

MIT License — 详见 [LICENSE](LICENSE)。
