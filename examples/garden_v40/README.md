# Mip-NeRF 360 Garden (`v4.0` Ultra) 完整重建输出资产

本目录收录了 `jstp_3dgs` `v4.0` / `v4.2` 在 **Mip-NeRF 360 Garden**（185 视角原生 `1297×840` 零降采样，纯图像零 COLMAP / 零外部 3D 预训练权重）上生成的完整报告、评估指标、相机位姿、Isaac Sim 场景入口与可视化预览图；全部原始重建输出文件（含 `scene.ply`、`dense_mvs.ply`、全套 LiDAR/碰撞网格及阶段可续跑缓存）托管于 GitHub Release **[`v4.0.1`](https://github.com/ykykykk/jstp-3dgs/releases/tag/v4.0.1)**，最新 **`v4.2` 训练型原生多级精度 `.ply` 金字塔**（`scene_lod1_high.ply` ～ `scene_lod4_tiny.ply`）托管于 GitHub Release **[`v4.2.0`](https://github.com/ykykykk/jstp-3dgs/releases/tag/v4.2.0)**。

> **为什么大文件放在 GitHub Release？**
> GitHub 普通 Git 推送对单文件有 `100 MB` 硬限制（`scene.ply` `772.72 MB`、`scene.compressed.ply` `190.94 MB`、`stage25_mvs/mvs_depths.pt` `305.26 MB`、`stage1_sensory/state.pt` `206.71 MB`）。通过 GitHub Release 托管全部二进制资产（单文件上限 `2 GB`），既保证 24/24 文件完整可下，又保持 `git clone` 轻快无膨胀。

---

## 核心指标摘要

| 指标 | 实测结果 |
| :--- | :--- |
| **输入与硬件** | 185 视角原生 `1297×840`（零降采样） · RTX 3090 24 GB · 总耗时 `1327.6 s` · 峰值显存 `11.8 GB` |
| **Stage 1–2 (`CCR-SfM`)** | `185 / 185` 全对齐 · 263 闭环 · BA 中位重投影误差 **`0.421 px`** (`0.00044` norm) |
| **Stage 2.5 (`PatchMatch MVS`)** | 纯 GPU 倾斜平面 MVS 原生 **`3.26M`** 稠密点 (`dense_mvs.ply`) |
| **Stage 3 (`3DGS` 表面流形 + 潜空间 SDF)** | **`3,267,154`** 高斯 · 训练 PSNR **`26.40 dB`** · 原始留出 PSNR **`24.97 dB`**（对齐漂移仅 `+0.01 dB`） |
| **几何与贴合健康** | 自由空间空中悬浮率 **`0.041%`** · 平面法向贴合中位角 **`4.31°`** · 独立高光层 **`4.16%`** · `p90/p10 = 11.16×` |
| **Stage 4 (`GPU-Direct-TSDF` + Isaac Sim)** | `599,998` 边流形 LiDAR 三角面（命中率 **`98.92%`**，深度误差 **`0.122%`**）· `119,963` 碰撞面 |
| **`v4.2` 训练型原生多级精度 `.ply` (`lods/`)** | `lod1_high` (`231.8 MB`, **`25.13 dB`**) → `lod2_medium` (`51.1 MB`, **`24.57 dB`**) → `lod3_low` (`9.72 MB`, **`23.44 dB`**) → `lod4_tiny` (**`3.24 MB` / `238.4×`**, **`22.45 dB`**) · 死点 `0.0%` · 远距飞点 `0.000%` |

---

## 可视化预览

### 1. 自由空气近景低仰角检视图（零空中浮空验证）
![Low Oblique Free-Space View](./preview_low_oblique.png)

### 2. 高斯垂直剖面图（`preview_cross_section.png`）
![Vertical Cross Section](./preview_cross_section.png)

### 3. Isaac Sim / LiDAR 流形网格预览（`mesh/mesh_preview.png`）
![Mesh Preview](./mesh/mesh_preview.png)

### 4. `v4.2` 训练型原生多级精度 `.ply` 画质对比（`lods/lods_comparison.png`）
![Multi-Level Native PLY LOD Comparison](./lods/lods_comparison.png)

> 全分辨率多视角原图/渲染/误差对比图 [`preview_comparison.png`](https://github.com/ykykykk/jstp-3dgs/releases/download/v4.0.1/preview_comparison.png) (`22.08 MB`) 请直接从 Release 下载查看。

---

## 全部生成文件清单与下载链接（30 个资产：`v4.0.1` 基础重建 24 个 + `v4.2.0` 原生多级精度 LOD 6 个）

完整 SHA-256 校验文件见 [`SHA256SUMS.txt`](./SHA256SUMS.txt)。

### A. 3DGS 高斯点云与稠密点云（3 个）

| 原始相对路径 | 大小 | SHA-256 前缀 | 说明 | 获取方式 |
| :--- | ---: | :---: | :--- | :--- |
| `scene.ply` | 772.72 MB | `d06fb75f08f3` | 完整 3,267,154 高斯 3DGS 点云（SH3） | [Release](https://github.com/ykykykk/jstp-3dgs/releases/download/v4.0.1/scene.ply) |
| `scene.compressed.ply` | 190.94 MB | `d1fd61d52b79` | SuperSplat 开箱即用压缩 3DGS 点云 | [Release](https://github.com/ykykykk/jstp-3dgs/releases/download/v4.0.1/scene.compressed.ply) |
| `dense_mvs.ply` | 83.87 MB | `f5256e5973c0` | Stage 2.5 纯 GPU PatchMatch MVS 稠密点云 | [Release](https://github.com/ykykykk/jstp-3dgs/releases/download/v4.0.1/dense_mvs.ply) |

### B. 相机位姿、评估报告与对比预览图（7 个）

| 原始相对路径 | 大小 | SHA-256 前缀 | 说明 | 获取方式 |
| :--- | ---: | :---: | :--- | :--- |
| `transforms.json` | 117.6 KB | `39a807a228c0` | 185 视角全局 BA 相机内外参（NeRF/3DGS 格式） | [Repo](./transforms.json) · [Release](https://github.com/ykykykk/jstp-3dgs/releases/download/v4.0.1/transforms.json) |
| `report.md` | 1.3 KB | `65f0968d360f` | 可读重建总结报告 | [Repo](./report.md) · [Release](https://github.com/ykykykk/jstp-3dgs/releases/download/v4.0.1/report.md) |
| `report.json` | 43.2 KB | `647118b4b1f3` | 完整结构化配置、计时与训练曲线日志 | [Repo](./report.json) · [Release](https://github.com/ykykykk/jstp-3dgs/releases/download/v4.0.1/report.json) |
| `diagnostics.json` | 9.4 KB | `fa6d15ae63c1` | 几何贴合、悬浮率、各向异性与逐视角留出评测 | [Repo](./diagnostics.json) · [Release](https://github.com/ykykykk/jstp-3dgs/releases/download/v4.0.1/diagnostics.json) |
| `preview_comparison.png` | 22.08 MB | `5e217dd95cef` | 留出视角 原图 / 渲染 / 误差 全分辨率拼图 | [Release](https://github.com/ykykykk/jstp-3dgs/releases/download/v4.0.1/preview_comparison.png) |
| `preview_cross_section.png` | 89.2 KB | `18b6105b5c47` | 场景垂直剖面高程与厚度诊断图 | [Repo](./preview_cross_section.png) · [Release](https://github.com/ykykykk/jstp-3dgs/releases/download/v4.0.1/preview_cross_section.png) |
| `preview_low_oblique.png` | 1.38 MB | `d4a95348f083` | 自由空间近景低仰角浮空检视图 | [Repo](./preview_low_oblique.png) · [Release](https://github.com/ykykykk/jstp-3dgs/releases/download/v4.0.1/preview_low_oblique.png) |

### C. Isaac Sim / RTX LiDAR / PhysX 碰撞网格（原 `mesh/` 全部 10 个）

| 原始相对路径 | 大小 | SHA-256 前缀 | 说明 | 获取方式 |
| :--- | ---: | :---: | :--- | :--- |
| `mesh/mesh_lidar.ply` | 25.40 MB | `eedd199ea653` | 599,998 边流形高精度 LiDAR 网格 (PLY) | [Release](https://github.com/ykykykk/jstp-3dgs/releases/download/v4.0.1/mesh_lidar.ply) |
| `mesh/mesh_lidar.obj` | 56.29 MB | `e5183c3a062e` | 599,998 边流形高精度 LiDAR 网格 (OBJ) | [Release](https://github.com/ykykykk/jstp-3dgs/releases/download/v4.0.1/mesh_lidar.obj) |
| `mesh/mesh_lidar.usda` | 45.45 MB | `bf5a95e83c84` | 599,998 边流形高精度 LiDAR 网格 (OpenUSD) | [Release](https://github.com/ykykykk/jstp-3dgs/releases/download/v4.0.1/mesh_lidar.usda) |
| `mesh/mesh_collision.obj` | 8.65 MB | `a40a0f67386b` | 119,963 边流形 PhysX 碰撞网格 (OBJ) | [Release](https://github.com/ykykykk/jstp-3dgs/releases/download/v4.0.1/mesh_collision.obj) |
| `mesh/mesh_collision.glb` | 3.30 MB | `642477abf743` | 119,963 边流形 PhysX 碰撞网格 (glTF/GLB) | [Release](https://github.com/ykykykk/jstp-3dgs/releases/download/v4.0.1/mesh_collision.glb) |
| `mesh/mesh_collision.usda` | 6.80 MB | `244e316004e4` | 119,963 边流形 PhysX 碰撞网格 (OpenUSD) | [Release](https://github.com/ykykykk/jstp-3dgs/releases/download/v4.0.1/mesh_collision.usda) |
| `mesh/scene_isaac.usda` | 995 B | `36f433219b01` | Isaac Sim 顶层场景入口（绑定 LiDAR + PhysX API） | [Repo](./mesh/scene_isaac.usda) · [Release](https://github.com/ykykykk/jstp-3dgs/releases/download/v4.0.1/scene_isaac.usda) |
| `mesh/sfm_to_isaac.json` | 947 B | `31a892863f91` | SfM 到 Isaac Sim Z-up 坐标转换矩阵 | [Repo](./mesh/sfm_to_isaac.json) · [Release](https://github.com/ykykykk/jstp-3dgs/releases/download/v4.0.1/sfm_to_isaac.json) |
| `mesh/mesh_preview.png` | 5.65 MB | `b7c4bc3c9f69` | 网格渲染与法向着色预览图 | [Repo](./mesh/mesh_preview.png) · [Release](https://github.com/ykykykk/jstp-3dgs/releases/download/v4.0.1/mesh_preview.png) |
| `mesh/mesh_report.json` | 2.5 KB | `dcd32199673a` | TSDF 融合、流形清理与 Embree LiDAR 验收报告 | [Repo](./mesh/mesh_report.json) · [Release](https://github.com/ykykykk/jstp-3dgs/releases/download/v4.0.1/mesh_report.json) |

### D. 管线中间阶段可续跑缓存（原 `stage*/` 全部 4 个）

因 `stage1_sensory/state.pt` 与 `stage2_alignment/state.pt` 同名，4 个中间文件按原目录层级完整无损打包为 **[`garden_v40_stage_caches.zip`](https://github.com/ykykykk/jstp-3dgs/releases/download/v4.0.1/garden_v40_stage_caches.zip)**（`257.26 MB`，SHA-256 `bae649d4cb8b`）：

| 压缩包内相对路径 | 解压后大小 | SHA-256 前缀 | 说明 | 获取方式 |
| :--- | ---: | :---: | :--- | :--- |
| `stage1_sensory/state.pt` | 206.71 MB | `e22037405d4f` | Stage 1 GPU RootSIFT 特征与匹配缓存 | [Release](https://github.com/ykykykk/jstp-3dgs/releases/download/v4.0.1/garden_v40_stage_caches.zip) |
| `stage2_alignment/alignment_report.json` | 29.1 KB | `a7d291392c97` | Stage 2 CCR-SfM 对齐与 BA 统计报告 | [Repo](./stage2_alignment/alignment_report.json) · [Release](https://github.com/ykykykk/jstp-3dgs/releases/download/v4.0.1/garden_v40_stage_caches.zip) |
| `stage2_alignment/state.pt` | 14.46 MB | `7b4ab4b805d1` | Stage 2 全局对齐位姿与稀疏点云缓存 | [Release](https://github.com/ykykykk/jstp-3dgs/releases/download/v4.0.1/garden_v40_stage_caches.zip) |
| `stage25_mvs/mvs_depths.pt` | 305.26 MB | `1eda4410232b` | Stage 2.5 PatchMatch MVS 多视角深度与置信度缓存 | [Release](https://github.com/ykykykk/jstp-3dgs/releases/download/v4.0.1/garden_v40_stage_caches.zip) |

### E. `v4.2` 训练型原生多级精度 `.ply` 金字塔（`lods/` 全部 6 个，纯标准 3DGS `.ply`）

全部 6 个最新 `v4.2` 原生多级精度资产托管于 GitHub Release **[`v4.2.0`](https://github.com/ykykykk/jstp-3dgs/releases/tag/v4.2.0)**：

| 原始相对路径 | 大小 | SHA-256 前缀 | 说明 | 获取方式 |
| :--- | ---: | :---: | :--- | :--- |
| `lods/scene_lod1_high.ply` | 231.82 MB | `44a8bc52e2e4` | `980,146` 高斯 (`3.3×`) · `SH3` · 留出 **`25.13 dB`**（训 `26.44 dB`） | [Release v4.2.0](https://github.com/ykykykk/jstp-3dgs/releases/download/v4.2.0/scene_lod1_high.ply) |
| `lods/scene_lod2_medium.ply` | 51.10 MB | `394c872cabf4` | `326,715` 高斯 (`10.0×`) · `SH2` · 留出 **`24.57 dB`**（训 `25.60 dB`） | [Release v4.2.0](https://github.com/ykykykk/jstp-3dgs/releases/download/v4.2.0/scene_lod2_medium.ply) |
| `lods/scene_lod3_low.ply` | 9.72 MB | `fe1dd398e12d` | `98,015` 高斯 (`33.3×`) · `SH1` · 留出 **`23.44 dB`**（训 `24.13 dB`） | [Release v4.2.0](https://github.com/ykykykk/jstp-3dgs/releases/download/v4.2.0/scene_lod3_low.ply) |
| `lods/scene_lod4_tiny.ply` | 3.24 MB | `cf0fcabb548a` | `32,672` 高斯 (`100×` / 体积 **`238.4×`**) · `SH1` · 留出 **`22.45 dB`** | [Release v4.2.0](https://github.com/ykykykk/jstp-3dgs/releases/download/v4.2.0/scene_lod4_tiny.ply) |
| `lods/lods_comparison.png` | 6.42 MB | `6d6f32537953` | 留出视角 GT / Full / LOD1–LOD4 横向画质对比图 | [Repo](./lods/lods_comparison.png) · [Release v4.2.0](https://github.com/ykykykk/jstp-3dgs/releases/download/v4.2.0/lods_comparison.png) |
| `lods/lods_report.json` | 4.1 KB | `08d56d5201e9` | 多级精度训练轮次、PSNR、覆盖率与死点率完整报告 | [Repo](./lods/lods_report.json) · [Release v4.2.0](https://github.com/ykykykk/jstp-3dgs/releases/download/v4.2.0/lods_report.json) |

---

## 一键下载并还原完整原始目录结构

```powershell
# 需已安装 GitHub CLI (gh)
New-Item -ItemType Directory -Force garden_v40_manifold_v3/mesh, garden_v40_manifold_v3/lods | Out-Null

# 1. 下载 v4.0.1 基础重建输出（scene.ply、dense_mvs.ply、mesh/、stage 缓存）
gh release download v4.0.1 --repo ykykykk/jstp-3dgs --dir garden_v40_manifold_v3
Move-Item garden_v40_manifold_v3/mesh_*, garden_v40_manifold_v3/scene_isaac.usda, garden_v40_manifold_v3/sfm_to_isaac.json garden_v40_manifold_v3/mesh/
Expand-Archive garden_v40_manifold_v3/garden_v40_stage_caches.zip -DestinationPath garden_v40_manifold_v3 -Force

# 2. 下载 v4.2.0 最新训练型原生多级精度 .ply（还原至 lods/）
gh release download v4.2.0 --repo ykykykk/jstp-3dgs --dir garden_v40_manifold_v3/lods -p "scene_lod*.ply" -p "lods_*"
```
