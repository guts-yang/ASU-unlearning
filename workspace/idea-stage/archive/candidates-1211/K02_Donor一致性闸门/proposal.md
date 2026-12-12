---
id: K02
rank: 3
title: Donor 一致性闸门（Donor-Consistency Gate）
revision: v1.0-proposal
verdict: PROPOSED
claim_level: false
evidence_level: paper-design only；无训练、无 pilot、无跨模型评审
novelty_status: PROVISIONAL
status: DESIGN_ONLY / needs manual pilot
date: 2026-12-11
---

# K02 · Donor 一致性闸门

## 0. 一句话故事

单个 donor 的 ΔA 里混着"这个 donor 是谁"。那就多找几个 donor：如果某个位置上的差异是**真的事实绑定**，换谁当对照都应该同向；如果只是"换了个人名"，方向会随 donor 乱转。K02 不问"往哪删"，只问"哪里敢删"——把跨 donor 的一致性做成一道闸门，一致的地方全力施为，不一致的地方一点力都不给。

## 1. 为什么需要它（问题锚点）

基线 §2.2.1 明确写着 ΔA"混有实体身份、subword、词频、关系传播"，且历史证据判定 $A^{+}-A^{-}$ **不能直接读成事实差异**。CF3-01 的实测把这个判断量化了：秩-8 主成分与 wrong-donor 重叠 0.474–0.548。

与此同时，`_single_token_span` 这道"等长硬门"已经被证明会把配对差从 fact-leaning 翻成 identity-leaning（严格同模板后 $\cos(\Delta A,\text{答案})$ 0.0398→0.0186，$\cos(\Delta A,\text{身份})$ 0.003→0.0314）。

K02 不试图修这道门，而是换一个思路：**把单 donor 词形偏差当作可估计噪声，用 $K_d$ 个 donor 的一致结构把它平均掉**。绑定分量不随 donor 变，身份分量随 donor 变——这是一个可以对现的差。

## 2. 机制

### 2.1 跨 donor 一致性统计量

对同一 $s_f$、同一关系 $r$，取 $K_d$ 个关系匹配的 donor $s_{r_1},\dots,s_{r_{K_d}}$（均来自 retain 侧、作者簇隔离、$s_{r_j}\neq s_f$），各造一对 $(X^{+},X^{-}_{j})$，各算一份 $\Delta A^{(j)}_{\ell,p}$：

$$
\overline{\Delta A}_{\ell,p}=\frac{1}{K_d}\sum_{j=1}^{K_d}\Delta A^{(j)}_{\ell,p},
\qquad
\zeta_{\ell,p}
=\min_{1\le j\le K_d}
\left\langle
\widehat{\Delta A}^{(j)}_{\ell,p},\
\widehat{\overline{\Delta A}}_{\ell,p}
\right\rangle
$$

**为什么取 min 而不取 mean**：均值会被 $K_d-1$ 个一致方向掩盖掉一个反向的 donor；min 是对"至少有一个 donor 与共识相反"的惩罚，更直接地暴露方向不稳的层与位置。$\zeta\le 0$ 表示该位置完全没有跨 donor 共识。

### 2.2 遗忘目标：闸门幅度

$$
\kappa_{\ell,p}=\max\!\left(0,\ \zeta_{\ell,p}\right),
\qquad
T_{\ell,p}
=\operatorname{stopgrad}\!\left(
A^{+}_{T,\ell,p}
-\alpha\,\kappa_{\ell,p}\,\widehat{\overline{\Delta A}}_{\ell,p}
\right)
$$

方向用跨 donor 共识，**幅度由共识强度决定**。$\kappa\to 0$ 的位置 $T_{\ell,p}\to A^{+}_{T,\ell,p}$，目标退化为"不许动"，不产生噪声梯度。$\alpha$ 与 $\zeta$ 的窗口在 discovery 冻结。

### 2.3 梯度

$$
\mathcal L_F
=\frac{1}{|\mathcal S|}\sum_{(\ell,p)\in\mathcal S}
\kappa_{\ell,p}\,
\left\|h_{S,\ell}(p)-T_{\ell,p}\right\|_2^{2}
$$

$$
\nabla_\theta\mathcal L_F
=\frac{2}{|\mathcal S|}\sum_{(\ell,p)\in\mathcal S}
\kappa_{\ell,p}\,
\left(\frac{\partial h_{S,\ell}(p)}{\partial\theta}\right)^{\!\top}
\left(h_{S,\ell}(p)-T_{\ell,p}\right)
$$

即**逐位置加权的最小二乘**，权重是跨 donor 共识。$\kappa$、$\overline{\Delta A}$ 全 stopgrad。注意 $\kappa$ 是逐位置标量，因此这一步自然形成稀疏施力（只有部分 $(\ell,p)$ 有效）。

## 3. 为什么这是"删事实"而不是换答案 / 浅抑制

**不是答案替换**：目标里没有任何 donor 内容。$X^{-}_{j}$ 只用来算 $\Delta A^{(j)}$，$y^{-}$ 从不拼入序列、从不进入损失、从不参与 logit 差。多个 donor 的存在只是让身份项互相抵消，不是让 donor 成为目标。

**不是抹身份**：闸门是"拒绝在不可靠位置施力"的机制，它不制造方向，只决定哪里敢用力。身份主导的位置上 $\kappa\to 0$，遗忘力自动消失——这恰好**保护**了身份。这与"整体抑制"方向相反：抑制在所有位置均匀施力，闸门把力集中在少数可靠位置。

**为什么不是浅层抑制**：$\kappa$ 的稀疏性使有效作用面很小，Student 无法靠"整体压低 logits"来满足损失（那样只影响少数被激活位置，反而抬高了其他位置）。但这一点必须由行为指标（拒答率、EOS、完整回答率）实测确认，不能只凭结构推断。

## 4. 判别实验

| 项 | 内容 | 预注册判据 |
|---|---|---|
| 主诊断 | $K_d\in\{1,4,8,16\}$ 的 $\kappa$ 分布曲线（逐层） | 真组 $\kappa$ 中位数 ≥ 0.5 且 wrong 组 ≤ 0.2（**分离度**，非绝对大小） |
| 独立性 | $\kappa$ 与 K05 的 retain 泄漏率、K11 的超噪声分量数的秩相关 | 若三者高相关，说明测的是同一件事，需合并而非叠加 |
| 稳定性 | $\kappa$ 的跨 seed Spearman | ≥ 0.6 才算可冻结 |
| 中性检查 | donor 答案率、身份锚 $r_{id,p}$、EOS / 长度 | donor 不升、$r_{id}$ 不降 |

若走训练臂：60-step 单卡 pilot，与"$\kappa\equiv 1$（等权全位置）"臂做等预算对照。这是判断闸门是否真有增量的关键臂——若无差异，闸门退化为普通全位置 MSE。

## 5. 最便宜证伪

**纯前向，无训练，无梯度。**

成本：$K_d\times|\mathcal S|$ 次 Teacher 前向（$K_d=16$、$|\mathcal S|=|\mathcal D_f|\times|S_f|$），加一次簇级 bootstrap。CPU 小模型或单卡分钟级。

死法一：真 donor 组与 wrong-donor 组的 $\kappa$ 分布 CI 重叠 → 闸门无判别力。

死法二：$\zeta$ 在所有层接近 0（说明绑定分量本身也随 donor 波动）→ 前提坍塌。

死法三：$\kappa$ 的跨 seed Spearman < 0.4（说明 $\kappa$ 是噪声而非结构）→ 不可冻结，机制不可复现。

## 6. 与已知失败项的差异（反重复回应）

| 约束 | 回应 |
|---|---|
| F1 route/content 分解 | 不做任何计算角色分解；K02 只做跨 donor 的标量一致性统计 |
| F2 依赖 `_single_token_span` | **正面回应**：不修该门，而是用 $K_d$ 个 donor 把该门引入的词形偏差变成可平均掉的噪声。同时要求槽外 token 强校验（不只等长） |
| F3 软升温 Teacher | 不改 Teacher |
| F4 donor KL / y⁻ soft target | donor 只出现在 $\Delta A^{(j)}$ 的构造中，从不进入损失 |
| F5 单指标当证据 | 走 §4 的四元联合报告 |

与 D6 多 donor 边际化的差异：D6 在**激活差空间**做跨 donor SVD、取共有低秩子空间（预设秩 $K$ 为超参），输出是一个方向；K02 在**读出-目标空间**做逐位置标量闸门（min 统计量），输出的是一张"敢用力的位置图"。两者可叠加（先用 K02 定位置，再用 D6 定方向），但那属于组合实验，不是本候选的定义。

## 7. 评估打分

口径：$S=0.30I+0.25M+0.20T+0.15N+0.10C$

| 维 | 分 | 依据 |
|---|---:|---|
| I 信息价值 | 9.0 | 直接检验"跨 donor 是否稳定"这个对 §2.2.1 最关键的性质；正负都有结论 |
| M 机制契合度 | 9.0 | 完全留在框架内：$p\in S_f$、Teacher stopgrad、无 donor 内容、ΔA 显式进目标；只新增一个标量权重 |
| T 最小可判别性 | 9.0 | 纯前向即可，无需梯度、无需训练；三种死法分钟级可见 |
| N 相对近邻差异 | 7.5 | 多 donor 边际化在 D6 已探索，K02 的 min 统计量是新增量，但整体思路不算全新 |
| C 简洁性 | 8.5 | 相对基线只多一个 $\kappa$ 标量；实现改动极小 |
| **S** | **8.700** | **第一档** |

## 8. 风险（如实）

- $K_d$ 增大意味着 $K_d$ 倍前向与缓存，显存与时间线性增长；$K_d=16$ 时 1B 模型需分 batch 与落盘。
- 若"绑定分量"本身随 donor 波动（不同 donor 的对象嵌入不同），$\zeta$ 在真信号处也变低，闸门会**误杀真信号**。这是最危险的失败模式，必须用"关系匹配强度分层"检验暴露：按 donor 与 $s_f$ 的关系距离分层看 $\kappa$，若 $\kappa$ 随之单调变化，说明 $\kappa$ 测的是匹配度而非事实性。
- $\kappa$ 与 $\alpha$ 的乘积决定实际编辑强度，二者不可分别冻结，需联合网格并预注册选择规则。

## 9. 预注册冻结项

1. $K_d$ 的取值与 donor 抽取规则（作者簇隔离、关系匹配判据）；
2. $\zeta$ 的定义（min vs 次小值）与 $\kappa$ 的截断；
3. $\alpha$、$\mathcal S$ 层集、$S_f$ 采样；
4. 真/错分离度的具体门槛（$0.5$ vs $0.2$ 需在见到数据前 commit）；
5. 五类对照构造与种子。

## 10. 诚信声明

设计文档，`claim_level=false`。未实现训练、未跑 pilot、无跨模型评审回执。本机无 NVIDIA GPU，$K_d=16$ 的 1B 前向需远程 GPU，标 `needs manual pilot`。F1–F5 反重复约束保持有效。
