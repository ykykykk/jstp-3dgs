# `jstp_3dgs` — JSTP 原生零 COLMAP 隐空间覆盖 3DGS

一套完全独立、**不依赖 COLMAP、VGGT、MASt3R 或任何外部 3D 预训练权重**的 JSTP 原生 3D 高斯溅射（3DGS）实现：从原始图片集出发，由模型自监督学习视点转移感官表征、原生渐进对齐相机与建立局部高斯场，并在同一隐空间写入场中联合巩固、烘焙输出标准 `.ply` 与 `transforms.json`。

## 与 JSTP 全文及 Chord V9 的对应关系

| JSTP 理论 / Chord V9 原语 | 在 `jstp_3dgs` 中的原生实现 | 代码位置 |
| --- | --- | --- |
| **§2.4 观测者在世界之内** | 相机位姿 `cam_rotvec / cam_trans`、焦距 `log_focal`、逐图曝光 `exp_gain / exp_bias` 与 3D 高斯同场联合优化 | `latent_field.py`、`consolidator.py` |
| **§2.3 局部世界 + V9 尺度标定** | 高视差种子对建立局部世界，`SceneScaleCalibration` 按基线中位数自动标定物理尺度 | `v9_primitives.py`、`aligner.py` |
| **§3.6 预见不等于实测** | 自监督 `JSTPSensoryEncoder` + 多峰 Essential/PnP 只作提案；入场前必须冻结高斯用真实像素重渲染核对 | `sensory.py`、`aligner.py` |
| **§4.5 先强后弱 + 有限留备选** | 高置信强视角先入场；多峰歧义图暂挂 `reserve_beam` 不写入主高斯；无法过关的废片诚实标 `valid=False` | `aligner.py`、`v9_primitives.py` |
| **§8.7 主动回看 `BeatTape`** | 记录已接纳视图历史与描述子，命中高相似大跨度回环时调出旧图做局部联合平差 | `v9_primitives.py`、`aligner.py` |
| **§6.6 / §6.6.1 隐空间共享写入与局部互益复用** | 谱地址 `Omega = Omega_0 + P Q^T` + 软阈值束 `a = m * sigmoid((|m| - tau) / 0.06)` + V9 `ModalityAgnosticMoE` + 双向互惠试写 | `latent_field.py`、`consolidator.py` |
| **V9 冲突归因 ADC + 刚体优先锁** | 区分刚体误差、位置冲突（几何 Split/Clone）、外观冲突（增隐地址多样性、不拆碎几何）与单帧瞬态遮挡 | `geometry.py`、`consolidator.py` |
| **§6.6 V9 A-GEM 见证保护** | `project_non_interfering` 投影移除伤害已稳固见证视角的负内积梯度分量 | `v9_primitives.py`、`consolidator.py` |
| **§6.7 实测变化加权 + §10.7 负向抑浮片** | 仅按真实相机基线与图片差异加权（1–4x，无预测泄漏）；对近相机高不透明浮片施 `-log(1 - P(floater))` | `v9_primitives.py`、`consolidator.py` |

## 命令行用法

从工作区根目录运行（使用已有虚拟环境）：

```powershell
# 1. 本地 CPU 全量 37 项数学与架构不变量校验（不占本机 GPU）
.\jstp-intervention-bench\.venv\Scripts\python.exe -m jstp_3dgs verify

# 1b. 快速抽检子集（适合云端启动前 3 秒冒烟校验）
.\jstp-intervention-bench\.venv\Scripts\python.exe -m jstp_3dgs verify --fast

# 2. 环境与光栅化后端诊断（云端 Linux CUDA 装好 gsplat 后可加 --check-gsplat 做前后向一致性校验）
.\jstp-intervention-bench\.venv\Scripts\python.exe -m jstp_3dgs doctor

# 3. 完整 / 大场景重建（支持 --resume 全阶段断点续训、自动分块与流式图像 LRU）
.\jstp-intervention-bench\.venv\Scripts\python.exe -m jstp_3dgs reconstruct `
  --images "/path/to/mipnerf360_garden_images" `
  --out "jstp_3dgs/runs/garden_large" `
  --preset large_scene --backend auto --device cuda --resume --holdout-every 8

# 4. 流式校验输出的标准 3DGS .ply（支持百万级高斯常量内存检查）
.\jstp-intervention-bench\.venv\Scripts\python.exe -m jstp_3dgs inspect-ply "jstp_3dgs/runs/garden_large/scene.ply"
```

## 本地开发 → Google Drive → Colab Pro+ 云端 GPU 工作流

推荐在本地 Windows 完成代码迭代与 `verify` CPU 校验，将 Linux CUDA `gsplat` 编译和实际 GPU 重建交给 Colab Pro+（配套 30 TB Google Drive）：

1. **本地仅打包最新源码**（默认测试直接在 Colab 在线拉取公共 **Mip-NeRF 360** 数据集，无需本地上传大图片包！）：
   ```powershell
   # 仅打包源码（约 125 KB，日常改代码后 1 秒生成到 jstp_3dgs/_colab_staging/）
   powershell -ExecutionPolicy Bypass -File .\jstp_3dgs\scripts\pack_for_colab.ps1

   # （可选）仅当需要上传本地私有图片目录时才传 -ImagesDir；会自动剔除任何非图片 COLMAP/XML 文件
   powershell -ExecutionPolicy Bypass -File .\jstp_3dgs\scripts\pack_for_colab.ps1 `
     -ImagesDir "F:\Resources\Projects\3D\Sports Shoes\Pictures" -DatasetName "Sports_Shoes"

   # 若本机挂载了 Google Drive for Desktop（如 G:\My Drive\jstp_3dgs），可直接加 -DriveRoot 自动同步
   ```
2. **上传至 Google Drive 目录**（后续只改代码时只需覆盖 `jstp_3dgs_code.tar.gz`）：
   - `MyDrive/jstp_3dgs/colab_runner.ipynb`
   - `MyDrive/jstp_3dgs/code/jstp_3dgs_code.tar.gz`
3. **方式 A（推荐立即可用）：在 Colab Pro+ 打开 `colab_runner.ipynb`**：
   - Notebook 默认通过 [`scripts/fetch_public_benchmark.py`](scripts/fetch_public_benchmark.py) 在 Google 内网直接拉取公开 Mip-NeRF 360 基准（如 **`garden` 花园**、**`bicycle` 自行车**等），**严格只提取 `images/` 原图 JPEG 并丢弃所有 `sparse/` / `poses_bounds.npy`**，同时将纯净 `.tar` 缓存至 `MyDrive/jstp_3dgs/datasets/`。
   - 流程烟雾测试优先选 **T4 / L4** + `BENCHMARK_SCENE="garden"` + `PRESET="low_gpu"`；确认 `doctor --check-gsplat` 通过后再切 **A100 / H100** 跑 `full` / `large_scene` / `massive_scene`。
   - `scripts/setup_colab.sh` 会自动识别 PyTorch/CUDA/SM 架构，优先拉取官方预编译 `gsplat` wheel 或单架构编译并缓存至 `MyDrive/jstp_3dgs/wheelhouse/`，后续会话约 3 秒复用。
   - 重建输出与三阶段检查点（`stage1_sensory/state.pt`、`stage2_alignment/worlds/`、`stage3_*ckpt.pt` / `stage3_blocks/block_*.ply`、`scene.ply`、`transforms.json`、`report.md`、`preview_comparison.png`、`run.log`）均直接写入 `MyDrive/jstp_3dgs/runs/<RUN_NAME>/`，支持断连续训与一键打包 `<RUN_NAME>_review_bundle.zip` 回传本地复盘。
4. **方式 B（可选升级）：无浏览器自动化（`google-colab-cli` / `colab-mcp` + `scripts/run_colab_job.py`）**：
   - 仓库已提供无头执行脚本 [`scripts/run_colab_job.py`](scripts/run_colab_job.py)，支持在 Colab 远端终端直接一键串联解包源码、`setup_colab.sh`、`fetch_public_benchmark.py`、`verify --fast`、`reconstruct --resume`、`inspect-ply` 与打包复盘包（可加 `--dry-run` 本地预演命令）。
   - 在 Windows 环境下建议通过 **WSL2** 安装 `google-colab-cli` / `colab-mcp`（并配合本机一次 OAuth 授权 `colab sessions`）即可由终端或本地 Agent 接管远端 GPU 运行，无需浏览器点击标签页。

## 诚实边界

- 默认内置纯 PyTorch 分块可微光栅化器（`torch_tile`），无需 `gsplat` 即可在 Windows CPU/CUDA 运行；若环境后续安装了 `gsplat`，`backend="auto"` 会自动切换到 CUDA 核加速。
- `JSTPSensoryEncoder` 仅从当前输入图片集通过单应性视角转移自监督从零学出特征，不读取任何 COLMAP / XML / 外部预训练权重；因此在极少图且几乎无重叠的极端跳变下，对无重叠视图会诚实拒纳为 `valid=False`。
- `JSTPPoseFieldV9` 提供了面向后续多场景“三遍覆盖自举课程”的 Chord V9 视图转移核心（含 CRPS GMM、Flow Matching、Delta-Rule 关联记忆与 `ScopeHead`），当前单场景重建由 `LocalWorldAligner` + `JointConsolidator` 直接端到端完成。
