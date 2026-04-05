# lorel_state VQ Codebook

当前仓库是一个面向 `lorel_state` 的最小化离散 codebook 学习平台，目标是在尽量保持动作重建精度的前提下，提高 code 的 instruction 语义纯度。

当前稳定主结构为：

`state + action chunk -> LSTM encoder -> quantizer -> MLP(state_t, code) decoder`

其中语言监督为可选项，形式是冻结 `DistilBERT` 的 instruction 对齐头。当前仓库的重点是保持这条 old path 稳定，在统一训练、测试和语义分析框架下比较不同量化器，而不是直接扩展到 QueST 的完整两阶段 skill learning pipeline。

当前代码已经支持双轨实验框架：

- `old_path`：保持现有单 chunk 单 hard code 的主线结构，用于稳定复现 EMA / rotation / FSQ baseline
- `new_path`：用于承载 SoftVQ 系列实验，支持 `softvq_lite` 与 `softvq_token`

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

## 核心结果

下表给出当前最关键的三条对照线：

- `VQ-VAE`：最开始的结构 baseline，对应 `outputs/lorel_state_vq_current_baseline/20260404-003111`
- `EMA-VQ`：当前最佳标准 EMA 主线，对应 `outputs/lorel_state_vq_semantic_stability/20260403-235627`
- `FSQ`：当前最佳 FSQ 主线，对应 `outputs/lorel_state_oldpath_fsq_budget25_diverse_w005_m000/20260404-164857`

| 版本 | recon_loss | instruction_nmi | instruction_purity | mean_instruction_entropy | mean_offdiag_code_similarity |
| --- | ---: | ---: | ---: | ---: | ---: |
| VQ-VAE | 0.79203 | 0.14712 | 0.14752 | 0.85827 | 0.82212 |
| EMA-VQ | 0.78736 | 0.19072 | 0.17298 | 0.83908 | 0.61637 |
| FSQ | 0.78425 | 0.20854 | 0.18509 | 0.84632 | 0.63675 |

从这张表可以直接看出：FSQ 相比最开始的 `VQ-VAE` baseline 是全面进步；相比当前最佳 `EMA-VQ`，FSQ 在 `recon_loss`、`instruction_nmi`、`instruction_purity` 上更强，而 `EMA-VQ` 在部分语义结构指标上仍有一定优势。

## FSQ 与 SoftVQ 对比

下表只使用两条路径共用的五个主指标，便于直接比较 `old_path` 下的 FSQ 和 `new_path` 下的 SoftVQ。这里的 SoftVQ 行仍然按 projected hard view 计算 `instruction_nmi / purity / entropy / offdiag`，因此主表口径与 FSQ 保持一致；SoftVQ 自身的 `top1_prob`、`support_size`、`hard_soft_agreement` 等 soft 诊断指标，继续放在后面的 SoftVQ 专节里单独看。

| 家族 | 路径 | 输出目录 | 关键对比参数 | recon_loss | instruction_nmi | instruction_purity | mean_instruction_entropy | mean_offdiag_code_similarity | 当前意义 |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| FSQ 主线 | `old_path` | `outputs/lorel_state_oldpath_fsq_budget25_diverse_w005_m000/20260404-164857` | `budget25 + w005_m000 + language_weight=0.1` | 0.784255 | 0.2085 | 0.1851 | 0.8463 | 0.6367 | 当前最稳健、最容易复现的 old-path 主力基线 |
| FSQ 强语言备选 | `old_path` | `outputs/lorel_state_oldpath_fsq_budget25_diverse_w005_m000_lang015/20260404-174354` | `budget25 + w005_m000 + language_weight=0.15` | 0.784653 | 0.2088 | 0.1842 | 0.8487 | 0.6206 | 语言更强时的备选，对 code 重叠控制更好 |
| SoftVQ 主线 | `new_path` | `outputs/lorel_state_newpath_softvq_lite_mainline_ent005_bal002_temp020/20260405-162101` | `ent005_bal002_temp020 + soft_only` | 0.757213 | 0.2148 | 0.1988 | 0.8040 | 0.3838 | 当前最平衡的 SoftVQ 主线，已经同时优于 FSQ 主线 |
| SoftVQ staged-hard | `new_path` | `outputs/lorel_state_newpath_softvq_lite_staged_hard/20260405-153036` | `ent005_bal002_temp020 + staged_hard` | 0.757336 | 0.2202 | 0.2071 | 0.7986 | 0.3436 | 当前最佳 SoftVQ 语言方案，说明延后 hard 对齐是有效方向 |
| SoftVQ 软边界 | `new_path` | `outputs/lorel_state_newpath_softvq_lite_mainline_ent002_bal002_temp020/20260405-153043` | `ent002_bal002_temp020 + soft_only` | 0.742272 | 0.2386 | 0.2031 | 0.8111 | 0.5292 | 重建和语义更强，但 posterior 仍偏软，是“高上限但未完全量化”的边界点 |

从这张表可以直接看出：

- `FSQ` 当前最大的优势是稳。它和当前 old path 完全同构，接口天然兼容，seed 复验也已经通过，因此最适合继续担任稳定锚点。
- `SoftVQ` 当前最大的优势是上限。无论看 `softvq_lite_mainline` 还是 `staged_hard`，在这五个主指标上都已经超过 `FSQ` 主线，说明它不是“理论上可能有潜力”，而是已经在当前任务里跑出了更强结果。
- `SoftVQ` 当前最大的风险是更依赖目标函数与监督时机。最初 soft baseline 会退化成连续混合表示，`dual_sync` 也会伤离散 instruction 语义，因此它更像一个需要精细设计的研究方向，而不是即插即用的稳健模块。

这些对比参数的含义如下：

- `budget25` 表示 `fsq_levels=[5,5]`，总 budget 为 25。它是当前 FSQ 线上已经验证过最有效的离散容量设置。
- `w005_m000` 表示 `codebook_diversity_weight=0.05`、`codebook_diversity_margin=0.0`。这是当前 FSQ 主线最有效的轻量 diversity 正则组合。
- `language_weight=0.15` 表示在 FSQ 上使用更强的 language 对齐。它没有取代 FSQ 主线，但能进一步降低 `mean_offdiag_code_similarity`，因此保留为“更强调去重叠”的备选。
- `ent002 / ent005` 表示 `posterior_entropy_weight = 0.02 / 0.05`。它控制 SoftVQ posterior 被压尖的强度。`ent005` 更像量化器主线，`ent002` 则更偏向“保留更多软混合换取更强重建和语义”。
- `bal002` 表示 `usage_balance_weight = 0.02`。它用于抑制少数 code 独占样本，保证 code 使用更均衡。
- `temp020` 表示退火后的 `temperature_end = 0.2`。它控制训练末期 posterior 还保留多少软性；当前是 SoftVQ 主线最平衡的末温设置。
- `soft_only` 表示语言监督只作用在 soft latent 视图上。它是当前 SoftVQ 主线默认策略。
- `staged_hard` 表示训练前段只保留 soft language，等 posterior 先变尖后，再在训练后段加入轻量 hard language。它对应当前唯一值得继续扩展的 SoftVQ 语言方向。

当前可操作的结论是：

- 如果目标是“保守、稳健、易复现”，优先看 `FSQ 主线`。
- 如果目标是“继续冲更高上限”，优先沿 `SoftVQ mainline -> staged_hard` 这条线推进。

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

这五个主评价指标的含义是：

- `recon_loss`：动作重建误差，越低越好，表示离散 code 在不丢失控制信息的前提下能否支撑 decoder 复原动作。
- `instruction_nmi`：instruction 标签与 code 分配之间的归一化互信息，越高越好，表示 code 与语言语义的全局对应关系越强。
- `instruction_purity`：每个 code 内部 instruction 是否更单一的加权纯度，越高越好，表示单个 code 的语义更集中。
- `mean_instruction_entropy`：各个 code 内 instruction 分布的平均熵，越低越好，表示每个 code 覆盖的 instruction 更少、更纯。
- `mean_offdiag_code_similarity`：不同 code 的 instruction 分布两两相似度的平均值，越低越好，表示 code 与 code 之间的语义分工更清晰、重叠更少。

`mean_top_instruction_probability` 仍然会在测试报告中保留，它反映每个 code 的主导 instruction 占比；但在 README 的主表里，我们优先展示上面这五个更核心的比较指标。

## 当前配置

当前代码已经支持统一模型入口：

- `model_family`
- `quantizer_family`

当前支持的 `model_family` 为：

- `old_path`
- `new_path`

在 `old_path` 下，`quantizer_family` 可选：

- `standard`
- `rotation_trick`
- `fsq`

在 `new_path` 下，当前 `variant` 可选：

- `softvq_lite`
- `softvq_token`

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

当前新增的 SoftVQ 配置包括：

- `configs/lorel_state_train_softvq_lite_baseline.yaml`
- `configs/lorel_state_test_softvq_lite_baseline.yaml`
- `configs/lorel_state_train_softvq_lite_mainline.yaml`
- `configs/lorel_state_test_softvq_lite_mainline.yaml`
- `configs/lorel_state_train_softvq_token_baseline.yaml`
- `configs/lorel_state_test_softvq_token_baseline.yaml`
- `configs/lorel_state_train_softvq_lite_sharp_only.yaml`
- `configs/lorel_state_test_softvq_lite_sharp_only.yaml`
- `configs/lorel_state_train_softvq_lite_sharp_balance_dual_lang.yaml`
- `configs/lorel_state_test_softvq_lite_sharp_balance_dual_lang.yaml`
- `configs/lorel_state_train_softvq_lite_staged_hard.yaml`
- `configs/lorel_state_test_softvq_lite_staged_hard.yaml`

当前 SoftVQ-Lite 第一轮修复主线采用以下机制：

- `temperature_schedule: linear`，默认从 `1.0 -> 0.2`
- `posterior_entropy_loss`
- `usage_balance_loss`
- `codebook_diversity_loss`
- 可选 `language_strategy: soft_only | hard_only | dual_sync | staged_hard`

其中阶段 A 的四组对照关系是：

- `softvq_lite_baseline`: 原始 soft baseline
- `softvq_lite_sharp_only`: 只加温度退火和 posterior entropy 正则
- `softvq_lite_mainline`: 对应当前保留的 sharpness + balance + diversity 主线，已经替代历史 `sharp_balance` 配置
- `softvq_lite_sharp_balance_dual_lang`: 在 mainline 机制上改用 `dual_sync` 语言监督

当前新的 SoftVQ 主线固定为：

- `softvq_lite_mainline`

它等价于当前效果最好的 `sharp_balance` 版本，用作后续 Stage-B sweep 的 base config。

当前语言监督的推荐后续实验不是 `dual_lang`，而是：

- `softvq_lite_staged_hard`

也就是训练前 70% 只保留 soft language，后 30% 再引入轻量 hard language。

## SoftVQ 内部归因与边界点

上一节已经回答了 “FSQ 和 SoftVQ 谁更强” 这个横向比较问题；这一节只保留 SoftVQ 内部归因真正需要的信息。这里不再重复前面那五个主指标，而是重点记录 SoftVQ 专属的 soft 诊断指标，用来回答 “为什么它会变好、坏在哪里、下一步该继续哪条线”。

| 实验角色 | 输出目录 | 与主线关系 | top1_prob | top1_margin | support_size | hard_soft_agreement | 归因意义 |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| baseline | `outputs/lorel_state_newpath_softvq_lite_baseline/20260405-132639` | 无 sharpness / balance / diversity | 0.0677 | 0.0038 | 18.70 | 0.7129 | 原始 SoftVQ 会退化成高熵连续混合，是所有后续修复的失败锚点 |
| sharp_only | `outputs/lorel_state_newpath_softvq_lite_sharp_only/20260405-133138` | `temperature_schedule + posterior_entropy_weight=0.05` | 0.1284 | 0.0000 | 8.60 | 1.0000 | 只靠锐化会明显伤重建，而且 top1 仍不稳定，说明必须加 balance/diversity |
| mainline soft 边界 | `outputs/lorel_state_newpath_softvq_lite_mainline_ent002_bal002_temp020/20260405-153043` | `ent002_bal002_temp020 + soft_only` | 0.1621 | 0.0390 | 12.01 | 0.6149 | 更偏向“软混合换重建和语义”的边界点，说明上限高但离量化器形态还不够近 |
| mainline 主线 | `outputs/lorel_state_newpath_softvq_lite_mainline_ent005_bal002_temp020/20260405-162101` | `ent005_bal002_temp020 + soft_only` | 0.3632 | 0.1845 | 5.06 | 0.7951 | 当前最平衡的量化器形态，是 SoftVQ 后续实验的默认 base |
| mainline stop-boundary | `outputs/lorel_state_newpath_softvq_lite_mainline_ent010_bal002_temp020/20260405-171019` | `ent010_bal002_temp020 + soft_only` | 0.7023 | 0.5183 | 1.89 | 0.8715 | 过度锐化边界点，说明 posterior 更尖不等于 instruction 语义更好 |
| dual_sync 反例 | `outputs/lorel_state_newpath_softvq_lite_sharp_balance_dual_lang/20260405-134218` | `language_strategy=dual_sync` | 0.3764 | 0.1800 | 4.63 | 0.8205 | soft 视图更强，但离散 instruction 语义反而下降，说明 hard 监督不能太早同步介入 |
| staged_hard 入口 | `outputs/lorel_state_newpath_softvq_lite_staged_hard/20260405-153036` | `language_strategy=staged_hard` | 0.3422 | 0.1632 | 5.43 | 0.8094 | 当前唯一值得继续扩展的语言方案，证明 hard language 更适合后期再介入 |

本节里的参数名只解释 SoftVQ 专属部分；像 `ent005_bal002_temp020` 这样的主线后缀含义，已经在前面的 “FSQ 与 SoftVQ 对比” 小节里定义过，这里不再重复。

这些 soft 指标的含义如下：

- `top1_prob` 看每个样本是否已经形成主导 code。它太低时，通常说明模型仍在用连续混合表示。
- `top1_margin` 看第一名 code 是否真的明显胜出，而不是几个 code 几乎并列第一。它比单看 `top1_prob` 更能反映“是否已经可离散化”。
- `support_size` 看单个样本平均会用到多少个 code。它高说明 posterior 太散，过低则可能说明开始过度锐化或塌缩。
- `hard_soft_agreement` 看 soft latent 与 projected hard code 的一致程度。它越高，说明训练视图和评估视图越接近。
- `dual_sync` 表示从训练一开始同时对 soft view 和 hard view 施加语言监督。它是一个必要反例，用来证明语言监督的失败不在 “hard view 不该参与”，而在 “参与得太早、太同步”。
- `staged_hard` 表示训练前期只用 soft language，等 posterior 先变尖后，再在训练后期加入轻量 hard language。它是当前唯一值得继续向前推进的语言方案。

当前 SoftVQ 的推荐阅读顺序是：

- `baseline -> sharp_only -> mainline`
  这一条链回答“为什么最初 SoftVQ 效果差，以及 sharpness + balance + diversity 为什么必要”。
- `mainline -> stop-boundary`
  这一条链回答“为什么不能只追求更尖的 posterior”。
- `mainline -> dual_sync`
  这一条链回答“为什么同步双视图语言监督不是主线”。
- `mainline -> staged_hard`
  这一条链回答“语言监督下一阶段应该往哪里继续做”。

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
- `path_variant`
- `analysis_projection`

若运行 `new_path`，测试报告还会额外记录：

- `analysis_protocol`
- `native_soft_metrics`

若当前实验为 SoftVQ，`native_soft_metrics` 会重点包含：

- `mean_posterior_entropy`
- `mean_top1_probability`
- `mean_top1_margin`
- `effective_support_size`
- `soft_usage_entropy`
- `hard_soft_agreement`
- `within_chunk_token_agreement`（仅 token 版本）

也可以直接使用脚本：

```bash
bash scripts/train.sh
bash scripts/test.sh
```

其中默认脚本当前仍指向 `semantic_stability` baseline。正式跑 FSQ 时请直接使用对应的 `configs/lorel_state_train_fsq_*.yaml` 和 `configs/lorel_state_test_fsq_*.yaml`。

SoftVQ-Lite 示例：

```bash
/home/lsy/.conda/envs/rotvq/bin/python train.py --config configs/lorel_state_train_softvq_lite_baseline.yaml --device cuda:0
/home/lsy/.conda/envs/rotvq/bin/python test.py --config configs/lorel_state_test_softvq_lite_baseline.yaml --checkpoint outputs/lorel_state_newpath_softvq_lite_baseline/.../best.pt --device cuda:0
```

Stage-A 四组对照也可以直接批量运行：

```bash
bash scripts/run_softvq_stage_a.sh
```

如果要对 Stage-A 或 Stage-B 的多份 `test_report.json` 做排序比较，可以使用：

```bash
/home/lsy/.conda/envs/rotvq/bin/python scripts/compare_softvq_reports.py \
  outputs/lorel_state_newpath_softvq_lite_baseline/<run_id>/test_report.json \
  outputs/lorel_state_newpath_softvq_lite_sharp_only/<run_id>/test_report.json
```

Stage-B 小范围 sweep 可以从任意一组 base config 启动：

```bash
/home/lsy/.conda/envs/rotvq/bin/python scripts/run_softvq_stage_b_sweep.py \
  --train-config configs/lorel_state_train_softvq_lite_mainline.yaml \
  --test-config configs/lorel_state_test_softvq_lite_mainline.yaml \
  --train-device cuda:0
```

更常用的默认入口是直接从当前主线 `softvq_lite_mainline` 启动：

```bash
bash scripts/run_softvq_stage_b.sh
```

如果要单独跑 staged-hard 语言实验：

```bash
bash scripts/run_softvq_staged_hard.sh
```

SoftVQ-Token 示例：

```bash
/home/lsy/.conda/envs/rotvq/bin/python train.py --config configs/lorel_state_train_softvq_token_baseline.yaml --device cuda:0
/home/lsy/.conda/envs/rotvq/bin/python test.py --config configs/lorel_state_test_softvq_token_baseline.yaml --checkpoint outputs/lorel_state_newpath_softvq_token_baseline/.../best.pt --device cuda:0
```

低价值 FSQ budget / weight / margin sweep 配置与实验结果已经清理，只保留主力版本、稳定性复验和少量必要对照。
