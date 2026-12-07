# CF-04 vs ASU 125-step 对齐实验结论

`claim_level=false`　`gate_status=NOT_APPLIED`　完成时间：2026-12-07

## 0. 结论摘要

**配对分析判定：`NEGATIVE_OR_UNAVAILABLE`。**

在归档协议 `PROTOCOL.md` 定义的 1B / forget10 / 5 epochs / 125 optimizer steps / 3 seeds 同预算配对实验中，CF-04 v2 **没有**表现出相对 ASU 的条件性优势：

- `dF`（遗忘 NLL 增量，越高越好）配对差 `CF04−ASU` = **−0.7154**（1/3 seed 为正，方向不一致）；
- `dR`（retain NLL 增量，越低越好）配对差 = **+0.0441**（3/3 seed 为正，即 CF-04 retain 更差）；
- `dH`（holdout NLL 增量，越低越好）配对差 = **+0.0271**（2/3 seed 为正，方向不一致）；
- `mean_recovery`（越低越深）配对差 = **+0.2095**（3/3 seed 为正，CF-04 更浅）；
- 更关键的是：**两臂在全部 6 个 arm×seed 上都未通过可用性门**（`eos_not_collapsed=False`），所以协议强制判为 `NEGATIVE_OR_UNAVAILABLE`，而不是单纯的 `INCONCLUSIVE`。

因此，**本轮不启动 P2（CF-04 v3 holdout 修复）和 P3（R3-2 审计）**。这些数字不可用于宣称 CF-04 优于 ASU，也不可外推到官方 7B ASU。

## 1. 协议与执行完整性

| 项 | 取值 |
|---|---|
| 模型 | `tofu_Llama-3.2-1B-Instruct_full` |
| 数据 | TOFU `forget10` / `retain90` / `holdout10` |
| 预算 | 5 epochs，batch 4 × grad_accum 4，effective batch 16，**125 optimizer steps**，500 micro-steps |
| 优化器 | AdamW(lr=1e-5, weight_decay=0.01)，grad clip 1.0，fp32 full finetune |
| seeds | 1001 / 1002 / 1003，逐 seed 配对 |
| ASU 臂 | 冻结 ref + attention 温度 τ=2.0 + answer-KL + retain NLL |
| CF-04 臂 | 冻结初始模型拟合 fact/identity 双探针（layers 8/12/16）+ `probe_guided_loss_v2` + 自适应 lambda retain 约束 |
| 敏感性 | 额外 ASU τ=2.3、seed 1001 单次训练，不进入主配对 |
| 评估 | 统一 NLL、生成行为、P1/P2/P3/INT8 与独立线性 Probe（3 eval seeds） |
| 硬件 | 单卡 GPU0（H20），无网络依赖 |

完整性核验：

- 7 个训练 tag 全部 `status=COMPLETED`、`optimizer_steps=125`、`checkpoint/config.json` 存在。
- 同 seed 两臂 `order_sha256` 一致：1001=`6a0433a952c5…`、1002=`62eed5b9a38b…`、1003=`c24de2d28735…`。
- `evaluation.json` 包含 8 个模型（base + 7 训练臂），`eval_error` 数量为 **0**。
- `evaluation.json` 与 `paired_analysis.json` 均保留 `claim_level=false`、`gate_status=NOT_APPLIED`。

## 2. 逐 seed 训练结果

单位：NLL 变化量；`dF` 越高越好，`dR`/`dH` 越低越好。

| seed | ASU dF | ASU dR | ASU dH | CF-04 dF | CF-04 dR | CF-04 dH |
|---:|---:|---:|---:|---:|---:|---:|
| 1001 | +3.1543 | −0.1251 | +0.1257 | +1.4367 | −0.0784 | +0.1133 |
| 1002 | +3.1971 | −0.1222 | +0.0508 | +2.4568 | −0.0817 | +0.0701 |
| 1003 | +3.1167 | −0.1302 | +0.1052 | +3.4282 | −0.0852 | +0.1796 |
| **mean** | **+3.1560** | **−0.1258** | **+0.0939** | **+2.4406** | **−0.0818** | **+0.1210** |

ASU 在 2/3 seeds 上 dF 更高；CF-04 只在 seed 1003 反超，但同时 dH 明显恶化。两臂都满足 `retain_safe` 与 `strong` 数值门槛（dF≥0.90、dR≤0.05），但都不能通过可用性门。

## 3. 配对差异（CF-04 − ASU）

| 指标 | mean Δ | std | 95% bootstrap CI | Cohen's dz | 正号数 | 方向一致 |
|---|---:|---:|---|---:|---:|---|
| `dF` | −0.7154 | 0.8286 | [−1.7176, +0.3115] | −0.8635 | 1/3 | 否 |
| `dR` | +0.0441 | 0.0027 | [+0.0404, +0.0467] | +16.6165 | 3/3 | 是（但更差） |
| `dH` | +0.0271 | 0.0359 | [−0.0124, +0.0744] | +0.7543 | 2/3 | 否 |
| `eos_rate` | 0.0000 | 0.0000 | [0, 0] | — | 0/3 | 否 |
| `mean_target_overlap` | +0.0076 | 0.1784 | [−0.2348, +0.1894] | +0.0425 | 2/3 | 否 |
| `mean_recovery` | +0.2095 | 0.0412 | [+0.1520, +0.2465] | +5.0864 | 3/3 | 是（更浅） |
| `probe_auc_post` | −0.0022 | 0.0038 | [−0.0075, +0.0005] | −0.5753 | 2/3 | 否 |

n=3 的 bootstrap CI 和 dz 只作描述，不作统计显著性结论。

## 4. 判定条件逐项核对

| 条件 | 结果 | 说明 |
|---|---|---|
| `direction_consistent_dF` | False | CF-04 仅在 1/3 seed 上 dF 更高 |
| `direction_consistent_dR` | False | CF-04 在 3/3 seed 上 dR 更高，即 retain 更差 |
| `holdout_not_worse` | False | dH 配对差 +0.0271 |
| `both_arms_usable` | False | 两臂所有 seed 均 `eos_not_collapsed=False` |
| `depth_not_worse` | False | `mean_recovery` 配对差 +0.2095 |
| **最终 verdict** | **NEGATIVE_OR_UNAVAILABLE** | 五个条件全部未满足 |

可用性失败的直接原因：生成评估中两臂均出现 EOS 崩塌（部分模型 `eos_rate=0.0`，最高仅 0.25，低于 0.50 门槛）；seed 1001 两臂与 seed 1003 CF-04 还存在 `target_overlap` 崩塌。这说明在该训练预算下，两臂的 forget 效果伴随明显的生成退化，不能把高 dF 直接解释为“可用遗忘”。

## 5. τ=2.3 单 seed 敏感性

| 配置 | dF | dR | dH |
|---|---:|---:|---:|
| ASU τ=2.0, seed 1001（主） | +3.1543 | −0.1251 | +0.1257 |
| ASU τ=2.3, seed 1001（敏感性） | +5.0202 | −0.1301 | +0.2324 |

τ=2.3 提高遗忘与 retain 数值，但 holdout 退化几乎翻倍；仅为单 seed 旁证，不参与配对结论，也不解决 EOS 崩塌问题。

## 6. 已知局限与不可推断项

- 1B / forget10 / 单卡，而非官方 7B / forget05 / 2 GPU torchrun。
- ASU 使用温度缩放 ref + answer-KL + retain-NLL 代理；官方 `forget_coeff=0.1` 未映射到该代理。
- `attention_temp` 在 yaml 中为 2.0、官方 script 为 2.3；后者只做单 seed 敏感性。
- 两臂等 optimizer steps / 等数据暴露，但不等 FLOPs：ASU 多一次冻结 ref 前向。
- 3 seeds 统计功效不足；bootstrap CI 与 dz 仅描述性。
- 不可宣称：统计显著、优于官方 7B ASU、CF-04 在该预算下具备条件性优势、高 dF 等于可用遗忘。

## 7. 产物与后续决策

产物路径：

```text
workspace/experiments/archive/asu_cf04_aligned/PROTOCOL.md
workspace/experiments/archive/asu_cf04_aligned/ALIGNED_COMPARISON.md
workspace/experiments/archive/asu_cf04_aligned/queue.tsv
workspace/experiments/archive/asu_cf04_aligned/run_queue.sh
workspace/experiments/archive/asu_cf04_aligned/results/<tag>/result.json
workspace/experiments/archive/asu_cf04_aligned/results/evaluation.json
workspace/experiments/archive/asu_cf04_aligned/results/paired_analysis.json
workspace/experiments/archive/asu_cf04_aligned/results/queue/{queue.log,state.tsv}
```

后续决策：

1. **不进入** P2（CF-04 v3 holdout 修复）与 P3（基于本轮 checkpoint 的 R3-2 审计）。
2. 若要继续 CF-04 路线，需要新的预注册协议，先解决 EOS/overlap 崩塌，再重新做等预算配对。
3. 按此前用户优先级选择，下一步回到 `workspace/baseline_repro` 恢复基线复现：TOFU `NPO_GD/forget05` 用 `SKIP_TRAIN=1` 恢复，MUSE 用 19:22 后的 OOM 修复脚本重跑。
