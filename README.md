# lorel_state VQ Codebook

这个工作区已经被重构成一个只保留 `lorel_state` VQ codebook 训练与测试的最小仓库。

## 保留内容

- 数据集源文件：`data/lorel/prep_data.pkl`
- 训练/测试使用的精简数据：`data/lorel/lorel_state.npz`
- 模型：VQ `encoder + decoder`
- 配置：显式拆分的 `configs/lorel_state_train.yaml` 与 `configs/lorel_state_test.yaml`
- 入口：`train.py` 和 `test.py`
- 测试产物：每个 code 的词云、code-word usage 热力图、code-position 热力图

## 删除内容

以下内容已经不再属于这个仓库的职责范围，因此被移除或将被移除：

- language model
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

也就是说，每条轨迹会被切成 4 个子序列，codebook 训练目标为：

`state + action -> encoder -> VQ codebook -> decoder -> reconstruct action`

## 用法

先抽取 `state-only` 数据：

```bash
/home/lsy/.conda/envs/rotvq/bin/python prepare_data.py --source data/lorel/prep_data.pkl --target data/lorel/lorel_state.npz
```

训练：

```bash
/home/lsy/.conda/envs/rotvq/bin/python train.py --config configs/lorel_state_train.yaml
```

测试：

```bash
/home/lsy/.conda/envs/rotvq/bin/python test.py --config configs/lorel_state_test.yaml --checkpoint outputs/.../best.pt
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

也可以直接使用脚本：

```bash
bash scripts/train.sh
bash scripts/test.sh
```
