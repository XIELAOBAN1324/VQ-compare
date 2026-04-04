# lorel_state VQ Codebook

当前仓库是一个面向 `lorel_state` 的最小化离散 codebook 学习平台，目标是在尽量保持动作重建精度的前提下，提高 code 的 instruction 语义纯度。

当前稳定主结构为：

`state + action chunk -> LSTM encoder -> quantizer -> MLP(state_t, code) decoder`

其中语言监督为可选项，形式是冻结 `DistilBERT` 的 instruction 对齐头。当前仓库的重点是保持这条 old path 稳定，在统一训练、测试和语义分析框架下比较不同量化器，而不是直接扩展到 QueST 的完整两阶段 skill learning pipeline。

目前已接入的量化器包括：

- standard EMA-VQ
- rotation trick EMA-VQ
- optimized rotation trick EMA-VQ
- FSQ

FSQ 目前作为 old path 内的新 quantizer baseline 接入。也就是说，FSQ 这一阶段只替换离散化机制，不改 encoder、decoder、chunk 定义和现有 instruction-only 分析链路。

当前保留的高价值标准 EMA / rotation 目录有：

- `outputs/lorel_state_vq_current_baseline/20260404-003111`
- `outputs/lorel_state_vq_semantic_stability/20260403-235627`
- `outputs/lorel_state_vq_rotation_trick/20260404-014252`
- `outputs/lorel_state_vq_rotation_trick_optimized/20260404-020209`

当前保留的高价值 FSQ 目录有：

- `outputs/lorel_state_oldpath_fsq_budget25/20260404-143623`
- `outputs/lorel_state_oldpath_fsq_budget25_diverse_w005_m000/20260404-164857`
- `outputs/lorel_state_oldpath_fsq_budget25_diverse_w005_m000_seed1/20260404-171011`
- `outputs/lorel_state_oldpath_fsq_budget25_diverse_w005_m000_lang015/20260404-174354`

其中当前最优标准版 baseline 是：

- `outputs/lorel_state_vq_semantic_stability/20260403-235627`

其中当前最优 FSQ 主力版本是：

- `outputs/lorel_state_oldpath_fsq_budget25_diverse_w005_m000/20260404-164857`

它的 seed 复验是：

- `outputs/lorel_state_oldpath_fsq_budget25_diverse_w005_m000_seed1/20260404-171011`

当前保留 `lang015` 版本是因为它虽然不是 purity 最优，但 `mean_offdiag_code_similarity` 更低，可作为语言监督更强时的有价值备选。

它的核心配置是：

- `horizon=5`
- `option_dim=32`
- `codebook_dim=32`
- `num_codes=20`
- `commitment_weight=1.0`
- `use_language=true`
- `language_loss_type=clip`
- `language_weight=0.1`

## 保留内容

- 数据集源文件：`data/lorel/prep_data.pkl`
- 训练/测试使用的精简数据：`data/lorel/lorel_state.npz`
- 模型：`encoder + quantizer + decoder + optional language head`
- 配置：按实验拆分的 `configs/lorel_state_train_*.yaml` 与 `configs/lorel_state_test_*.yaml`
- 入口：`train.py` 和 `test.py`
- 测试产物：每个 code 的词云、instruction usage 热力图、code similarity 热力图和语义指标报告

## 删除内容

以下内容已经不再属于这个仓库的职责范围，因此被移除或将被移除：

- decision transformer prior
- online environment evaluation
- Kitchen 相关代码
- 图像分支
- 与纯 codebook 训练无关的可视化、环境封装和多任务逻辑

## 数据切分

原始 `prep_data.pkl` 含有 40108 条轨迹，每条轨迹 20 步，而且文件体积约 37G。
为了避免训练阶段重复加载图像分支，新仓库只读取经过提取的 `data/lorel/lorel_state.npz`。

- 训练集：按 `split_seed=0` 随机划分后的 39303 条轨迹
- 测试集：按 `split_seed=0` 固定留出的 805 条轨迹
- 子序列长度：`horizon=5`

也就是说，每条轨迹会被切成 4 个子序列，训练目标为：

`state + action -> encoder -> discrete quantizer -> decoder -> reconstruct action`

如果开启语言监督，还会额外最小化量化后 option 对 instruction embedding 的对齐损失。

## 当前指标

语义分析只看 instruction，不再看 instruction chunk/position 指标。

测试会输出：

- `raw_wordcloud`
- `discriminative_wordcloud`
- `instruction usage heatmap`
- `code similarity heatmap`

并计算以下核心指标：

- `instruction_nmi`
- `instruction_purity`
- `mean_instruction_entropy`
- `mean_top_instruction_probability`
- `mean_offdiag_code_similarity`

正式比较时建议始终联合观察：

- `recon_loss`
- `instruction_nmi`
- `instruction_purity`
- `mean_instruction_entropy`
- `mean_offdiag_code_similarity`

## 当前配置

当前代码已经支持统一量化器入口：

- `model_family`
- `quantizer_family`

现阶段只实现了 `model_family: old_path`。在这条路径下，`quantizer_family` 可选：

- `standard`
- `rotation_trick`
- `fsq`

当前保留的常用训练配置包括：

- `configs/lorel_state_train_semantic_stability.yaml`
- `configs/lorel_state_train_rotation_trick.yaml`
- `configs/lorel_state_train_rotation_trick_optimized.yaml`
- `configs/lorel_state_train_fsq_budget25.yaml`
- `configs/lorel_state_train_fsq_budget25_diverse_w005_m000.yaml`
- `configs/lorel_state_train_fsq_budget25_diverse_w005_m000_seed1.yaml`
- `configs/lorel_state_train_fsq_budget25_diverse_w005_m000_lang015.yaml`

对应保留的测试配置包括：

- `configs/lorel_state_test_semantic_stability.yaml`
- `configs/lorel_state_test_rotation_trick.yaml`
- `configs/lorel_state_test_rotation_trick_optimized.yaml`
- `configs/lorel_state_test_fsq_budget25.yaml`
- `configs/lorel_state_test_fsq_budget25_diverse_w005_m000.yaml`
- `configs/lorel_state_test_fsq_budget25_diverse_w005_m000_seed1.yaml`
- `configs/lorel_state_test_fsq_budget25_diverse_w005_m000_lang015.yaml`

FSQ 当前保留的关键对照关系是：

- `fsq_budget25`: plain FSQ baseline
- `fsq_budget25_diverse_w005_m000`: 当前最优 FSQ 主力
- `fsq_budget25_diverse_w005_m000_seed1`: 稳定性复验
- `fsq_budget25_diverse_w005_m000_lang015`: 更强语言监督的备选

## 用法

先抽取 `state-only` 数据：

```bash
/home/lsy/.conda/envs/rotvq/bin/python prepare_data.py --source data/lorel/prep_data.pkl --target data/lorel/lorel_state.npz
```

训练：

```bash
/home/lsy/.conda/envs/rotvq/bin/python train.py --config configs/lorel_state_train_semantic_stability.yaml
```

测试：

```bash
/home/lsy/.conda/envs/rotvq/bin/python test.py --config configs/lorel_state_test_semantic_stability.yaml --checkpoint outputs/.../best.pt
```

FSQ 正式实验示例：

```bash
/home/lsy/.conda/envs/rotvq/bin/python train.py --config configs/lorel_state_train_fsq_budget25_diverse_w005_m000.yaml --device cuda:0
/home/lsy/.conda/envs/rotvq/bin/python test.py --config configs/lorel_state_test_fsq_budget25_diverse_w005_m000.yaml --checkpoint outputs/lorel_state_oldpath_fsq_budget25_diverse_w005_m000/.../best.pt --device cuda:0
```

测试完成后，会在 checkpoint 同目录下生成 `analysis/`，包括：

- `wordclouds_raw/code_xx.png`
- `wordclouds_discriminative/code_xx.png`
- `usage_heatmaps/code_xx.png`
- `code_word_usage_heatmap.png`
- `code_instruction_usage_heatmap.png`
- `code_similarity_heatmap.png`
- `code_usage_bar.png`
- `analysis_report.json`
- `test_report.json`

测试报告会额外记录：

- `model_family`
- `quantizer_family`
- `effective_num_codes`
- `fsq_levels`（若当前量化器为 FSQ）

也可以直接使用脚本：

```bash
bash scripts/train.sh
bash scripts/test.sh
```

其中默认脚本当前仍指向 `semantic_stability` baseline。正式跑 FSQ 时请直接使用对应的 `configs/lorel_state_train_fsq_*.yaml` 和 `configs/lorel_state_test_fsq_*.yaml`。

低价值 FSQ budget / weight / margin sweep 配置与实验结果已经清理，只保留主力版本、稳定性复验和少量必要对照。
