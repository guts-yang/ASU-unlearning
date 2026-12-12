---
id: B02
rank: 4
title: 生存加权遗忘损失（Survival-Weighted Forget Loss, SWL）
verdict: PROPOSED
claim_level: false
evidence_level: design only；D5 为纯前向，未选中进实现
novelty_status: PROVISIONAL（近邻 PALU / JensUn++ / SHRED 已覆盖"首位置/高惊异位置"思想，见 §7）
status: ARCHIVED — KILLED_DEGENERATE（D5 n_eff≈1.02；见 ../VERDICT.md）
date: 2026-12-12
archived_at: 2026-12-12
archived_reason: D5 KILL_DEGENERATE：教师沿 gold 前缀的生存概率在首 token 后塌缩（n_eff≈1.02），权重退化为只训首 token；近邻 PALU/JensUn++/SHRED 已覆盖该思想
---

# B02 · 生存加权遗忘损失

## 0. 一句话故事

自回归生成一旦在早期偏离 gold，后面的 gold 前缀就再也不会出现。ASU 却对答案跨度上**每个位置一视同仁**，其中大部分位置的"gold 前缀"在遗忘后根本走不到。B02 用教师沿 gold 前缀的**生存概率**给位置加权，把遗忘压力集中到真正决定生成走向的早期位置。

## 1. 问题锚点

- ASU 的 `dF` 是**逐 token 加权的 teacher-forced NLL**，对长答案（forget10 中位 36 token、最长 81）的后段位置有极大权重；这些位置在遗忘后是 off-path 状态。
- **度量与机制的错位**：`dF` 奖励"到处都变不确定"，而生成层面的遗忘由首个偏离点决定。B02 同时是一个对 `dF` 口径的批评。
- 外部已有相邻做法（§7），所以 B02 的差异化只在"权重由教师生存概率连续导出"。

## 2. 机制：目标与梯度的显式构造

`S_t = Π_{u<t} q^τ_u(y_u)`（`S_1=1`），`ŵ_t = |S_f|·S_t^γ / Σ_s S_s^γ`（均值为 1，`γ=1` 主口径）。

$$
\mathcal L_F^{\text{SWL}}=\frac1{|S_f|}\sum_{t\in S_f}\operatorname{sg}(\hat w_t)\,\operatorname{KL}\!\left(q^\tau_t\Vert p_t\right),\qquad
\nabla_\theta\mathcal L_F^{\text{SWL}}=-\frac1{|S_f|}\sum_t\hat w_t\,\mathbb E_{v\sim q^\tau_t}\big[\nabla_\theta\log p_t(v)\big]
$$

`ŵ≡1` 时严格退化为 ASU。契约：`θ_T=θ_0`；`ΔA` **VACUOUS**；`L_F` 只在 `S_f`；无 `y⁻`/donor；`λ_F L_F+β L_R`；部署无 hook；`claim_level=false`。

## 3. 为什么可能有效 + 替代解释

**主假设**：把梯度质量从 off-path 的后段位置移到 on-path 的早期位置，同样的遗忘生成效应只需更小的参数漂移，附带的 EOS/长度漂移更小。

**替代解释**

1. **早期位置过拟合**：权重集中在首 1–3 个 token，学到的是模板化的开头而非事实遗忘，更浅、更易恢复。
2. **`dF` 假象**：加权后 teacher-forced `dF` 必然下降，但生成层面也许更好——**两种口径方向相反**，只看 `dF` 会误判。
3. **退化为首 token 损失**：`n_eff<1.5`。→ D5 的 `NEFF_MIN` 门。
4. **教师生存与学生真实生存不同**：用 `q^τ` 的生存做权重，而学生实际沿自己的前缀走；动态权重（用学生的 `p`）是另一变体，本轮不做。

## 4. 最便宜证伪

**D5（纯前向）**：`n_eff/|S_f|` 与 `n_eff`。`frac` 的 CI 上限 > 0.8 → 权重近均匀 → 空操作 → `KILL`；`n_eff<1.5` → 退化 → 降级。

## 5. 对照设计

等总梯度质量的均匀权重（头号对照）、随机置换权重（乱序）、固定前 `N=3` 位置硬截断（PALU 式对照）、matched-retain、随机层、随机位置、wrong-item 权重——均与被测臂等预算。训练臂阶段执行，本轮不跑。

## 6. 淘汰条件

| 代号 | 条件 |
|---|---|
| E1 | D5 `KILL`（权重近均匀）或退化（`n_eff<1.5`） |
| E2 | 固定前 3 位置硬截断复现全部收益（则连续权重无新意） |
| E3 | 生成层指标（需 Student）不优于 ASU，仅 `dF` 下降 |

## 7. 与 ASU 的关系 / 近邻

**改了什么**：位置权重。**保留了什么**：教师、KL、`S_f`、`λ_F L_F+β L_R`。与 1212 的 A03（改前缀来源）互补：A03 采样学生前缀，B02 在 gold 前缀上加权。

**近邻（`PROVISIONAL`，仅摘要级）**

- **PALU**（2026，prefix-aware localized unlearning）：只对敏感跨度的前 `N=3` 个起始位置施加遗忘，其余位置贴近参考分布——与"集中到早期位置"高度重合。
- **JensUn++**（SUITE 文档）：保留损失中首 token 占总权重一半，理由同"首 token 偏离不可逆传播"。
- **SHRED**（NeurIPS 2026）：只对低概率（高惊异）位置降级 logit。
- 因此 `N` 取最低；B02 作为第二档设计保留，不进入实现。

## 8. 预注册冻结项

`γ=1`；`NEFF_FRAC_MAX=0.8`、`NEFF_MIN=1.5`；教师 `τ=2.0` 全层；位置 `S_f` 全位置；簇级 bootstrap `B=1000`。

## 9. 评分

| 维 | 分 | 依据 |
|---|---:|---|
| I | 7.5 | 同时批评 `dF` 口径 |
| M | 8.0 | 只改位置权重 |
| T | 8.5 | D5 纯前向、几乎零成本 |
| N | 4.0 | PALU / JensUn++ / SHRED 已覆盖核心思想 |
| C | 9.0 | 约 5 行 |
| **S** | **7.450** | 第二档 |

## 10. 诚信声明

设计文档，`claim_level=false`。D5 的真实数值见 `RUN_LOG.md`；训练臂未跑，不得写成"SWL 有效"。
