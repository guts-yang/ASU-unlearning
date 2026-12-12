---
id: B05
rank: 5
title: 提示位置基座锚（Prompt-Position Base Anchor, PPA）
verdict: PROPOSED
claim_level: false
evidence_level: design only；一阶溢出比由 FOSP 间接提供，核心证据需训练（BLOCKED）
novelty_status: PROVISIONAL（未做专门检索；近邻 ASU-KL 保留项、JensUn 保留项）
status: NOT_ASSESSED（溢出比读出未实现；设计文档；见 ../archive/candidates-1212-2/VERDICT.md）
date: 2026-12-12
---

# B05 · 提示位置基座锚

## 0. 一句话故事

ASU 的遗忘损失只管答案跨度，prompt 位置完全没有约束；学生在被迫改答案的同时，**读题方式**也在漂。B05 在保留侧（`L_R`）加一项：遗忘样本的 prompt 位置上，学生分布不得偏离基座。遗忘损失一个字不改。

## 1. 问题锚点

125 步对齐实验：ASU `dR=−0.126`（retain NLL **下降**）而 `dH=+0.094`（holdout 上升）——retain 项在**拟合**被配对的 retain 样本而不是"保留"，泛化到未见实体时反而变差。遗忘样本的 prompt 位置是另一块无人看管的区域。

## 2. 机制

保留侧改为 `L_R^{PPA}=L_R+μ·(1/|P_f|)Σ_{t∈P_f} KL(q⁰_t‖p_t)`，`P_f` 为遗忘样本的**非答案**位置（不含 BOS）。`L_F` 与 ASU 完全相同。

$$
\mathcal L=\lambda_F\mathcal L_F^{\text{ASU}}+\beta\Big[\mathcal L_R+\mu\,\tfrac1{|P_f|}\textstyle\sum_{t\in P_f}\operatorname{KL}(q^0_t\Vert p_t)\Big]
$$

初始化处（`p=q⁰`）锚项梯度**恰为零**，只在学生漂移后才产生拉回力。契约：`θ_T=θ_0`；`ΔA` **VACUOUS**；`L_F` 只在 `S_f`（锚项属于 `L_R`，不违反"遗忘损失不含 prompt 末位"）；部署无 hook；`claim_level=false`。

## 3. 为什么可能有效 + 替代解释

**主假设**：遗忘的一部分代价是读题表示漂移；锚住 prompt 位置能保住对同实体/相邻问题的理解。

**替代解释**：(1) 锚项等价于一个更强的全局 `L_R`，收益只是"保留更强"——对照：等强度的普通 retain KL；(2) prompt 位置本就几乎不漂，锚项无事可做——一阶溢出比检验；(3) 锚住 prompt 会阻碍必要的"读到被忘主体后改答"，使遗忘变弱——看 `dF` 是否下降。

## 4. 最便宜证伪

**一阶溢出比（FOSP 的附带读出，一次反向）**：沿 `ASU_v0` 的一步，prompt 位置的分布位移与答案位置位移之比。比值 `< 0.1`（CI 上限）→ 无可锚 → `KILL`。**这只能预测"是否需要锚"，不能证明锚有效**；有效性需要训练（`BLOCKED`）。

## 5. 对照设计

等强度普通 retain-KL（头号）、答案位置锚（错位置）、随机位置锚、matched-retain、wrong-item 锚——训练阶段，本轮不跑。

## 6. 淘汰条件

溢出比 `KILL`；普通 retain-KL 复现全部收益；`dF` 下降超噪声（锚项伤害遗忘）。

## 7. 与 ASU 的关系

只动 `L_R`，不动 `L_F`、教师、温度。不在已关闭方向内。外部未做专门检索，`PROVISIONAL`。

## 8. 预注册冻结项

`μ` 在训练阶段由 `dR/dH` 在 discovery 上冻结后不改；`P_f` 不含 BOS；其余同 `PROBE_SPEC.md`。

## 9. 评分

| 维 | 分 | 依据 |
|---|---:|---|
| I | 6.5 | 修的是保留侧，与教师侧候选互补 |
| M | 7.5 | 改 `L_R` 而非 `L_F` |
| T | 5.0 | 核心证据需训练 |
| N | 4.5 | 保留侧 KL 锚是常见做法 |
| C | 8.0 | 一项 KL |
| **S** | **6.300** | 第三档 |

## 10. 诚信声明

设计文档，`claim_level=false`；训练证据缺失，不得写成有效。
