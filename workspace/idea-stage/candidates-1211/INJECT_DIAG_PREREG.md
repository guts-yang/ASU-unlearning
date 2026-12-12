# 注入效应诊断 · 预注册（批次 1211 · 探索轮）

**状态**：运行前冻结。`claim_level=false`。本文件不是遗忘证据，只是机制层判别实验的设计与判据。
**实现**：`workspace/experiments/methods-1211/inject_diag.py`（纯前向，无 Student、无优化器、无训练步）。
**日期**：2026-12-12（本地日期）。批次沿用 **1211**（续跑原批次，不新开编号）。

---

## 0. 为什么需要这一轮

1211 的 60-step pilot 批次（33 个 run）已跑完，结果是**全部已训练臂 forget NLL 下降**（`dF` −0.039 ~ −0.070），K11 三个 seed 均 0 步 `DIAGNOSTIC_KILL`。该轮**无法区分机制**，原因有二：

1. 遗忘目标位移过小：`T = A+ − α·edit`，`α=0.1`，实测位移仅占答案跨度隐状态范数的 **0.8%–4.2%**（L8 2.2% / L10 1.6% / L12 1.2% / L14 0.8%，K01 因幅度取 `‖ΔA‖` 为 3.7%–4.2%）。目标几乎等于 Teacher 自身状态，遗忘项在 `λ_F=0.1` vs `β=2.0` 下被 retain 主导。
2. 预注册的"最便宜证伪"（注入效应、真/错 donor 余弦、等范数噪声）**从未被测量**：各方法 `diagnose()` 只返回 `DESCRIPTIVE_ONLY`。

因此本轮**不重跑训练**（同构重试被禁止），改为直接测预注册判据本身。

## 1. 测量对象

冻结 Teacher（`θ_T=θ_0`，全部 `requires_grad=False`），在答案跨度 `S_f` 上做 patch 读出：

```
r_f  = log p(y+ | X+, h[p] ← z)      原事实支持度（下降 = 遗忘方向）
s_d  = log p(y- | X+, h[p] ← z)      donor 答案支持度（单边，不得上升）
r_id = log p(y' | X'(s_f, r'), z)    同主体异关系锚（不得下降）
eos_margin                            答案跨度上的 EOS 相对间隔
```

`z` 只替换我们拥有的答案跨度行；部署模型从不被修改。donor 答案只作读出，从不进入任何损失（本脚本没有损失）。

## 2. 七臂（等预算：与该方法自身位移逐位置等范数）

| 臂 | 构造 | 作用 |
|---|---|---|
| `method` | `z = T`（方法自身冻结目标） | 被测对象 |
| `noise` | `z = A+ − matched_noise(D)` | 等范数随机方向 |
| `wrong_donor` | `z = A+ − matched(ΔA_wrong)` | 错配主体的 ΔA |
| `shuffled` | 10 次 donor 乱序抽样的 ΔA | 乱序零分布（记均值与 q95） |
| `random_layer` | 同一位移施加到随机层 | 随机层对照 |
| `random_position` | 位移在跨度内逐位置置换 | 随机位置对照 |
| `matched_retain` | 同一位移施加到同关系模板的 retain 记录 | retain 安全性 |

`D = A+ − T` 为方法自身的逐位置位移；所有对照按 `D` 的逐位置范数重新标定。

## 3. 冻结判据（运行前）

```
supported(layer) 当且仅当同时满足：
  (a) contrast(method − noise).ci_low > noise_floor_abs          # 0.002，沿用 CF3-01 冻结值
  (b) noise.ci_high < method.ci_low
  (c) mean Δs_d  ≤ d_donor_rel                                   # 0.05
  (d) mean Δr_id ≥ −r_id_margin                                  # 0.05

method 级裁决：
  POSITIVE_MECHANISM  ≥2 层通过 且 ≥2 作者簇
  INCONCLUSIVE        至少 1 层通过但不满足上式
  NEGATIVE            无层通过
```

统计单位 = 主体簇（`core.data.canonical_subject`），簇级 bootstrap `n_boot=1000`，报 CI 下限；discovery / held-out 按簇隔离（`heldout_frac=0.3`）。

**探索性（不作为预注册确认）**：位移幅度扫描 `×{1, 5, 10}`，用于区分"机制无效"与"幅度不足"。结果单独标注 `EXPLORATORY`。

## 4. 预算（运行前记录）

| 项 | 值 |
|---|---|
| 方法 | 11（K01–K06、K08–K12）；K07 无学习字典 → 记 `PREPARE_FAILED`，不伪造 |
| seed | 0 / 1 / 2（与 pilot 同划分） |
| 训练步数 | **0**（纯前向） |
| 配对 | 沿用 prepared 配置：`max_pairs=32`、`max_donors=4`、层 `[8,10,12,14]` |
| GPU | 单卡 H20；脚本等待空闲 GPU，不抢占在跑训练 |
| 预计 GPU 小时 | 每 seed 约 0.3–0.7 h（实测吞吐出来后回填） |
| 重试上限 | 瞬时故障最多重试 1 次；科学性失败不重试 |

## 5. 停止条件

- 全部 11 方法 × 3 seed 产出 `result.json` 即停。
- 若某方法 `prepare()` 缺资产（K07 字典）→ 记 `PREPARE_FAILED`，不阻塞其余方法。
- 不因结果为负而中途改判据；任何判据变更必须另开探索轮。

## 6. 证据边界（继承）

- 本实验是 **Teacher 侧读出诊断**，不是遗忘证据；无 Student、无生成，因此拒答/长度/其他错答等生成层指标记 `NOT_APPLICABLE`。
- `forget NLL` 变化、`EOS rate`、`COMPLETED` 均不单独构成遗忘证据。
- 探针：pilot 中 `target_fact_probe` 前后准确率均为 `0.0`（64 类来自 64 个不同问题，数据无 `author` 字段），该探针**不提供信息**，不得引用。
- 主体簇来自正则抽取的主体串（如 `Elvin Mammadov's`、`Has Aysha Al-Hashim`），非真实作者 ID；簇定义偏噪，已在结果中记录 `cluster_definition`。
- 配对覆盖：23 个源、48 个变体、79 次 `no_valid_donor` 丢弃，`slot_len_equal_frac=0.1875`。
