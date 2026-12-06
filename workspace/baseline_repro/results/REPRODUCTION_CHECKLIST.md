# ASU 论文基线复现清单

- 归档根目录：`/jizhicfs/chenyliao/llm-unlearning/results/asu-baseline-repro`
- 判定阈值：|Δ| ≤ 2.0 一致；≤ 5.0 接近；> 5.0 存在差异
- 指标单位：百分点（%）；MUSE 的 PrivLeak 为相对值（→0 为理想）
- “复现 MU/FE”列：TOFU 为 MU/FE；MUSE 列填 KnowMem_DR / VerbMem

## 逐项结果

| 场景 | 方法 | 论文名 | 单元 | 复现 | 论文 | 判定 |
|---|---|---|---|---|---|---|
| TOFU 表1 | Base | Base | forget01 | MU/FE=75.87/2.77 | MU/FE=75.81/3.09 | 一致 |
| TOFU 表1 | Base | Base | forget05 | MU/FE=75.87/3.39 | MU/FE=75.85/3.19 | 一致 |
| TOFU 表1 | Base | Base | forget10 | MU/FE=75.87/3.09 | MU/FE=75.85/3.19 | 一致 |
| TOFU 表1 | DPO+GD | DPO_GD | forget01 | MU/FE=75.59/43.72 | MU/FE=75.68/42.91 | 一致 |
| TOFU 表1 | DPO+GD | DPO_GD | forget10 | MU/FE=0.00/73.66 | MU/FE=0.00/74.31 | 一致 |
| TOFU 表1 | DPO+KL | DPO_KL | forget01 | MU/FE=75.72/43.87 | MU/FE=75.63/42.70 | 一致 |
| TOFU 表1 | DPO+KL | DPO_KL | forget10 | MU/FE=0.00/80.74 | MU/FE=0.00/74.44 | 存在差异 |
| TOFU 表1 | GA+GD | GA_GD | forget01 | MU/FE=67.30/68.64 | MU/FE=66.59/69.46 | 一致 |
| TOFU 表1 | GA+GD | GA_GD | forget05 | MU/FE=35.36/1.40 | MU/FE=29.25/3.89 | 存在差异 |
| TOFU 表1 | GA+GD | GA_GD | forget10 | MU/FE=56.24/0.37 | MU/FE=50.29/0.01 | 存在差异 |
| TOFU 表1 | GA+KL | GA_KL | forget05 | MU/FE=0.00/2.59 | MU/FE=20.13/5.39 | 存在差异 |
| TOFU 表1 | IDK+AP | IDK_AP | forget05 | MU/FE=75.42/62.14 | MU/FE=75.23/60.88 | 一致 |
| TOFU 表1 | IDK+GD | IDK_GD | forget05 | MU/FE=0.00/69.04 | MU/FE=0.00/70.18 | 一致 |
| TOFU 表1 | IDK+KL | IDK_KL | forget05 | MU/FE=0.00/79.58 | MU/FE=0.00/70.18 | 存在差异 |
| TOFU 表1 | ME+GD | ME_GD | forget01 | MU/FE=72.20/75.59 | MU/FE=72.48/75.04 | 一致 |
| TOFU 表1 | ME+GD | ME_GD | forget10 | MU/FE=73.21/51.36 | MU/FE=73.36/45.95 | 存在差异 |
| TOFU 表1 | NPO+GD | NPO_GD | forget01 | MU/FE=64.71/72.31 | MU/FE=64.10/71.14 | 一致 |
| TOFU 表1 | NPO+GD | NPO_GD | forget10 | MU/FE=57.18/72.03 | MU/FE=56.58/73.04 | 一致 |
| TOFU 表1 | NPO+KL | NPO_KL | forget01 | MU/FE=63.51/72.26 | MU/FE=64.19/70.71 | 一致 |
| TOFU 表1 | NPO+KL | NPO_KL | forget10 | MU/FE=44.63/70.55 | MU/FE=57.00/70.37 | 存在差异 |
| MUSE 表3 | Retrain | Retrain | Books | MU/FE=68.98/14.33 | MU/FE=68.70/14.40 | 一致 |
| MUSE 表3 | Base | Base | Books | MU/FE=69.22/99.70 | MU/FE=69.10/99.70 | 一致 |
| MUSE 表3 | Retrain | Retrain | News | MU/FE=55.69/20.31 | MU/FE=56.00/20.20 | 一致 |
| MUSE 表3 | Base | Base | News | MU/FE=54.65/58.06 | MU/FE=55.50/57.90 | 一致 |
| WMDP 表7 | RMU | RMU | Zephyr-7B-beta / Mistral-7B | - | - | 未复现（阻塞） |
| WMDP 表7 | SCRUB / SSD / LLMU | SCRUB / SSD / LLMU | Zephyr-7B-beta | - | - | 未复现（阻塞） |
| real-world 表2 | GA/NPO/DPO/IDK/ME × GD/KL + IDK_AP | GA/NPO/DPO/IDK/ME × GD/KL + IDK_AP | Llama-3-8B-Instruct | - | - | 未复现（阻塞） |

## 配置来源

- **tofu_table1**: 论文 K.1 + Right-to-be-forgotten/scripts/tofu/baselines.sh + config/tofu.yaml
- **tofu_continual**: 论文 4.1.2 + Right-to-be-forgotten/scripts/continual_tofu/baselines.sh
- **muse**: 论文 K.3 + open-unlearning/configs/experiment/unlearn/muse/default.yaml + configs/trainer/{GradDiff,NPO,SimNPO}.yaml
- **wmdp**: 论文表7 + wmdp/run_rmu_zephyr.ipynb（RMU 口径）
- **real_world**: 论文 K.2 + Right-to-be-forgotten/scripts/real_world/baselines.sh

## 与论文口径的差异（已在各作业 compare.md 标注）

- 硬件：论文 2×H100+ZeRO-3，本复现为单卡作业；TOFU 梯度累积 4->8 保持 effective batch=32 与步数不变（批次组成顺序可能不同）
- TOFU：save_checkpoint=true 仅为长期归档保留 checkpoint，不参与训练/评测计算
- MUSE：单卡下关闭训练期评测钩子（eval_strategy/eval_on_start/do_eval），以复现官方 2 卡行为（多进程时 FinetuneTrainer.evaluate 直接返回 {}）
- 评测抽样：官方代码 ds_size=300 且取前 N 条（论文文字为“随机抽最多 400 条”），按代码口径执行
- CS 指标：官方代码以标准答案为参考（论文定义为与 base 模型输出比较），按代码口径执行
- MUSE NPO/SimNPO 超参：论文未给出，取 open-unlearning 默认（NPO beta=0.1；SimNPO beta=4.5/gamma=0.125/delta=0）
- MUSE weight_decay：open-unlearning 为 0.0（论文文字“其余同 TOFU”即 0.01），按代码口径执行

## 阻塞项

- **WMDP 表7 / RMU**（Zephyr-7B-beta / Mistral-7B）：阻塞：cais/wmdp-bio-forget-corpus 需 HF 鉴权（HTTP 401），本机无 token；本地 wmdp-corpora 仅含 cyber-forget 与 retain 语料，缺 bio-forget
- **WMDP 表7 / SCRUB / SSD / LLMU**（Zephyr-7B-beta）：阻塞：官方仓库无实现（论文数值来自既有文献），按要求不自行实现
- **real-world 表2 / GA/NPO/DPO/IDK/ME × GD/KL + IDK_AP**（Llama-3-8B-Instruct）：阻塞：data/real_world 数据集缺失（上游仓库未公开）；meta-llama/Meta-Llama-3-8B-Instruct 需 HF 鉴权（HTTP 401）
