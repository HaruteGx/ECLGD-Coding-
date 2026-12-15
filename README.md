# ECMDGNN

ECMDGNN 根据蛋白–配体复合物的历史分子动力学轨迹，预测未来的蛋白骨架和原子坐标。模型融合原子图、蛋白骨架和双通道体素云，用 LSTM 生成粗轨迹，再通过扩散模型修正相邻帧的运动增量。

## 环境准备

在项目根目录运行：

```sh
conda env create -f environment/environment.yml
conda activate ecmdgnn
python -m pip install -r environment/requirements.txt
```

另外安装与显卡驱动兼容的 CUDA 版 PyTorch。训练和采样需要 CUDA。安装后可运行以下命令检查，预期输出为 `True`：

```sh
python -c "import torch; print(torch.cuda.is_available())"
```

更多环境说明见 [environment/INSTALL.md](environment/INSTALL.md)。

## 运行流程

### 数据集与获取方式

数据集计划托管在 Hugging Face Datasets，仓库链接https://huggingface.co/LiangGroup/ECLGD_checkpoint_data/tree/main。
数据集提供原始 `.npz` 分子动力学轨迹；下载并解压（如有压缩包）后，将 NPZ 文件放到 `DATA_ROOT` 指向的目录，再按下面的步骤构建本地 `graph_cache/`。

### 本地运行

**1. 准备数据。** 将轨迹 NPZ 放入默认目录 `npz dataset/`。输入需要 `coords`（形状 `[帧数, 原子数, 3]`，单位 Å）、`atom_names`、`resnames`、`resids`、`segids` 和 `ligand_resnames`。可选字段包括 `times`、`box`、`bonds` 和 `charges`。缺少 `times` 时使用帧编号。

**2. 构建并检查缓存。**

```sh
python main.py --build_cache
python main.py --check_cache
```

默认写入 `graph_cache/<NPZ 文件名去掉扩展名>/`，其中 `meta.pt` 保存原子、残基及拓扑信息，`frames.pt` 保存逐帧坐标、图结构、骨架和体素云。

**3. 训练。**

```sh
python main.py --train
```

训练按轨迹目录划分数据集，检查点默认位于 `outputs/checkpoints/`。如需续训，把下面的路径替换为实际检查点：

```sh
python main.py --train --resume_ckpt outputs/checkpoints/ckpt_epoch1.pt
```

**4. 采样。** 将 `TRAJ_NAME` 替换为实际缓存子目录名，并确认检查点文件存在。

```sh
python main.py --sample --traj TRAJ_NAME --ckpt outputs/checkpoints/ckpt_epoch1.pt --src_frame 3 --horizon 1 --n_samples 1
```

帧号从 0 开始；上例使用第 3 帧作为起点，导出第 4 帧。也可用 `--target_frame 4` 指定目标帧。默认在 `outputs/` 保存原始预测轨迹 `.pt` 和经过结构后处理的目标帧 `.pdb`，二者的坐标可能不同。

### 能量关键帧与 10→90 轨迹生成

用 `ENERGY_KEYFRAMES=1` 启用这条训练路径。LSTM 从 f0–f9 预测 f10–f99 的相对能量曲线，并为低、高、三个中间能量层级分别预测帧号、坐标和能量。标签由平滑后的能量分位数、物理时间间隔和配体构象差异共同决定。能量变化过小或有效帧不足时，可以少选。扩散按真实物理时间连接相邻锚点，逐步去噪并保持锚点坐标。最后一个锚点之后由扩散生成剩余帧。

**准备能量和时间。** 先使用当前版本构建图缓存，再从 [MISATO 的 `MD.hdf5`](https://zenodo.org/records/7711953) 导入 `frames_interaction_energy`。该字段是 MM/GBSA 蛋白–配体相互作用能。工具逐帧核对原始 NPZ 与 HDF5 的坐标、原子顺序和帧顺序，将能量、时间和有效掩码保存到每条缓存的 `interaction_energy.npz`，原始 NPZ 无需修改。官方文件若无 `time_ps`，命令需提供已核实的采样间隔。下面使用标准 100 帧轨迹的 80 ps 间隔，f0 作为时间原点。若已有准确的绝对时间原点，可用 `--time-origin-ps` 提供。 [MISATO 论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC11136668/) · [MISATO 轨迹的采样元数据](https://mdrepo.org/explore/MDR00009353)

```powershell
python -m pip install h5py
$env:DATA_ROOT = 'npz_data'
$env:GRAPH_ROOT = 'graph_cache_v12'
python main.py --build_cache
python -m preprocess.import_misato_energy --hdf5 'D:/MISATO/MD.hdf5' --time-step-ps 80
```

可追加 `--traj 2LYW-MOL` 仅导入单条轨迹。能量训练会挑选具有 sidecar 的缓存目录。用 `--overwrite` 更新已导入文件。时间字段直接使用 ps，能量标签以最后一帧观测结构为零点。推理使用已知时间网格和已观测结构，可通过 `ENERGY_FRAME_INTERVAL_PS` 为没有 sidecar 的新轨迹指定已知的均匀采样间隔。长轨迹训练默认每批一条，缓存原子上限由 `MAX_GRAPH_NODES` 控制。

**训练与采样。** 先训练关键帧 LSTM，再加载其权重训练扩散桥。阶段之间切换时，训练从第 1 轮开始，优化器独立初始化。可选 `joint` 同时优化两项任务。每条分支使用同一个 v12 模型定义，阶段通过检查点记录。

```powershell
$env:ENERGY_KEYFRAMES = '1'
$env:ENERGY_KEYFRAME_STAGE = 'planner'
$env:CKPT_ROOT = 'outputs/keyframe_checkpoints'
python main.py --train

$env:ENERGY_KEYFRAME_STAGE = 'bridge'
$env:CKPT_ROOT = 'outputs/bridge_checkpoints'
$env:TRAJ_EVAL_ORACLE_KEYFRAMES = '1'
python main.py --train --resume_ckpt 'outputs/keyframe_checkpoints/ckpt_epoch1.pt'
python main.py --sample --traj 2LYW-MOL --ckpt 'outputs/bridge_checkpoints/ckpt_epoch1.pt' --src_frame 9 --horizon 90
python -m tools.sample_pt_to_multimodel_pdb --pt 'outputs/2LYW-MOL_src0009_predtraj0090_sample00.pt' --graph_root $env:GRAPH_ROOT --data_root $env:DATA_ROOT
```

用实际训练完成的检查点替换示例路径。`planner` 检查点只导出关键帧。扩散结果包含全轨迹、关键帧 ID 和角色、ps 时间、能量预测以及锚点掩码。骨架及已建模原子在锚点处保留坐标，PDB 以其自身格式精度写出。

**约束与评估。** 以下权重可通过环境变量调整。既有 v12 检查点的参数形状兼容，动态接触评分和新增损失需要在训练时重新标定。

- **能量与构象**。评分头逐帧查找配体–蛋白近邻。关键帧根据参考构象的评分误差给计划能量留出容差，并保持可分辨的能量排序。扩散额外约束相邻帧的相互作用能变化。`ENERGY_AGREEMENT_WEIGHT` 默认 `0.10`。
- **关键帧几何**。对有效锚点约束配体键长、键角和非共价界面碰撞，已有手性约束继续参与。`ENERGY_KEY_GEOMETRY_WEIGHT` 默认 `0.15`。
- **锚点两侧的运动**。用实际 ps 时间对锚点两侧求有限差分，惩罚超过参考轨迹和容差的速度跳变。`ENERGY_ANCHOR_MOTION_WEIGHT` 默认 `0.10`。
- **关键帧覆盖**。时间、能量和构象都相近的监督帧可共享软标签。训练约束角色间的时间重叠和覆盖，推理用软间隔惩罚选帧。`ENERGY_KEY_COVERAGE_WEIGHT` 默认 `0.05`，`ENERGY_KEY_MIN_GAP_FRACTION` 默认 `1/12`。

验证分别记录关键帧配体／口袋／骨架 RMSE、关键帧时间 MAE、角色召回率，以及扩散的全轨迹和非锚点 RMSE。RMSE 对每个原子计算三维误差，单位 Å。日志还记录局部几何惩罚、最小锚点间隔、最长无锚点区间、锚点两侧的速度跳变误差，以及能量预测与构象评分的差异。`TRAJ_EVAL_ORACLE_KEYFRAMES=1` 额外用真实锚点验证扩散桥。简化势能的评估可另行开启。

### 能量评估

对 `--sample` 保存的完整轨迹运行下述命令。省略 `--key-frame` 时使用保存的预测锚点，并报告分锚点结果。没有锚点记录的样本采用源帧和末帧的中点，距离相同时取较早帧。使用 `--key-frame` 可以指定单帧。

```sh
python -m tools.evaluate_trajectory_energy outputs/TRAJ_NAME_src0009_predtraj0090_sample00.pt --device cuda
```

工具按 `.pt` 中的帧号读取对应缓存，输出 JSON。简化总势与界面势各自报告关键帧绝对误差、相对源帧曲线的 MAE、未来帧能量标准差误差，以及关键帧两侧的能量跃变误差，单位为 kcal/mol。预测与真值共用拓扑、参考几何和缓存周期盒。默认可在 CPU 上运行，省略 `--device cuda` 即可。逐帧算势能会增加评估开销。将环境变量 `MD_ENERGY_EVAL_ENABLED` 设为 `1`，可在训练的生成验证和测试中记录相同的简化势指标。

如已有同一 MM/GBSA 协议下评估的参考构象和生成构象，可同时追加 `--reference-mmgbsa reference.npz --predicted-mmgbsa predicted.npz`。两个 NPZ 均需含轨迹名 `traj_name`、零基帧号 `frame_ids` 和数值数组 `interaction_energy_kcal_mol`，并可带布尔 `valid_mask`。应先核对坐标帧序、原子映射及能量单位，再把 MISATO 公开的 `frames_interaction_energy` 写入参考侧文件。相对曲线误差要求两边都提供源帧能量，缺失的帧按掩码处理。MM/GBSA 指标和简化势指标分别输出。

## 配置与目录

- `config.py`：集中配置路径、训练窗口、模型和采样参数。可通过环境变量覆盖 `DATA_ROOT`、`GRAPH_ROOT`、`OUT_ROOT`、`BATCH_SIZE`、`OBSERVED_FRAMES`、`FUTURE_FRAMES` 等。
- `preprocess/`：构建、检查和打包轨迹缓存。
- `data/`：读取历史与未来帧，计算速度，整理成带掩码的 batch。
- `models/`：图、骨架和云编码，LSTM 粗预测，增量扩散与联合电子密度。
- `train.py`、`sample.py`：训练与评估、检查点加载与预测导出。
- `tools/`、`docs/`：诊断脚本、结构转换工具及模型设计说明。

原有训练模式默认使用 **4 帧历史预测 1 帧**。单帧模型预测更远时，会把生成坐标、速度和重建体素云反馈到历史窗口，长程生成需单独评估。联合电子密度是模型预测的连续场，和输入体素云是不同表示。可选 QM 标签用于训练监督。
