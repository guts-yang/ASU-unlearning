---
id: K03
rank: 7
title: 混合效应身份估计（Mixed-Effects Identity Absorption）
revision: v1.0-proposal
verdict: PROPOSED
claim_level: false
evidence_level: paper-design only；无训练、无 pilot、无跨模型评审
novelty_status: PROVISIONAL
status: DESIGN_ONLY / needs manual pilot
date: 2026-12-11
---

# K03 · 混合效应身份估计

## 0. 一句话故事

与其想办法把身份"投影掉"，不如把身份当成一个需要**估计出来的参数**：换名字带来的位移是所有人名共享的通用项，每个 donor 还有自己的私有偏移，剩下的残差才是"这个主体对应这个答案"。K03 就是一次标准的方差分解——把 ΔA 拆成 主体固定效应 + donor 随机偏移 + 绑定残差，只用残差去遗忘。残差小的位置自动放弃施力，这就是最需要的 fail-closed。

## 1. 为什么需要它（问题锚点）

§2.2.1 已经把 ΔA 的成分讲清楚了，但没有给出"如何分离"的可计算形式。项目内已有的分离尝试各有短板：

- D4 双探针解耦：训两个探针再做正交收缩，**探针本身会拟合身份**（探针容量即风险），且需要额外标签；
- D6 多 donor 边际化：SVD 取共有子空间，**预设秩**是超参，且输出仍是一个方向；
- CF3-01 的 route/content：单对内部代数分解，与随机不可分（已证伪）。

K03 换一个统计框架：不做子空间、不做探针，只做**加性方差分解**。参数更少、更可审计，而且给出一条明确的负面判据（若身份解释了 90% 以上能量，整个框架就没戏）。

## 2. 机制

### 2.1 分解式

对每个 $(\ell,p)$ 与每个 $s_f$，用 $K_d$ 个 donor 得到 $\Delta A^{(j)}_{\ell,p}$，建混合效应模型：

$$
\Delta A^{(j)}_{\ell,p}
=\underbrace{\mu_{\ell,p}\!\left(s_f\right)}_{\text{主体固定效应}}
+\underbrace{\beta^{(j)}_{\ell,p}}_{\text{donor 随机偏移，}\mathbb E_j[\beta]=0}
+\underbrace{\varepsilon^{(j)}_{\ell,p}}_{\text{绑定残差}}
$$

- $\mu_{\ell,p}(s_f)$：给定主体时该位置的期望位移。它跨 donor 不变，因此携带"该主体在任何 donor 对照下都存在的位移"，即身份 + 该主体特有的部分。
- $\beta^{(j)}$：donor 私有偏移，零均值。它承担"这个 donor 是谁"。
- $\varepsilon^{(j)}$：两者都解释不了的部分。

**关键点**：$\mu$ 不是"通用身份方向"，而是**逐主体、逐位置的固定效应**。真正的共享身份结构体现在 $\mu$ 跨 $s_f$ 的相似性上（这由 K04 处理），K03 只估计并扣除它。

### 2.2 遗忘目标

$$
T_{\ell,p}
=\operatorname{stopgrad}\!\left(
A^{+}_{T,\ell,p}
-\alpha\,\bar\varepsilon_{\ell,p}
\right),
\qquad
\bar\varepsilon_{\ell,p}=\frac{1}{K_d}\sum_{j=1}^{K_d}\hat\varepsilon^{(j)}_{\ell,p}
$$

用残差均值而非单残差，因为 $\beta$ 零均值使均值方差降低 $1/K_d$。

### 2.3 梯度

$$
\mathcal L_F
=\frac{1}{|\mathcal S|}\sum_{(\ell,p)\in\mathcal S}
\kappa^{\text{ME}}_{\ell,p}\left\|h_{S,\ell}(p)-T_{\ell,p}\right\|_2^{2},
\qquad
\kappa^{\text{ME}}_{\ell,p}
=\frac{\left\|\bar\varepsilon_{\ell,p}\right\|_2}{\left\|\overline{\Delta A}_{\ell,p}\right\|_2+\epsilon}
$$

$$
\nabla_\theta\mathcal L_F
=\frac{2}{|\mathcal S|}\sum_{(\ell,p)\in\mathcal S}
\kappa^{\text{ME}}_{\ell,p}
\left(\frac{\partial h_{S,\ell}(p)}{\partial\theta}\right)^{\!\top}
\left(h_{S,\ell}(p)-T_{\ell,p}\right)
$$

$\kappa^{\text{ME}}$ 是"残差占原差分的能量比"，即"这一位置上，跨主体通用位移之外还剩多少"。它既是权重也是诊断量。

## 3. 为什么这是"删事实"而不是换答案 / 浅抑制

**不是答案替换**：$\mu$ 与 $\beta$ 都由 X⁻ 侧的对照轨迹估计，但 $y^{-}$ 从不进入损失；$T_{\ell,p}$ 的构造只用到残差向量，不含任何 donor token 或 donor 分布。

**不是抹身份**：这是 K03 最强的论证。$\mu$ 被显式估出并从 ΔA 中减掉，所以施力方向**按构造不含**"该主体在任何对照下都存在的位移"。身份作为一个可估计项被保护，而不是被删除。反过来，如果 $\mu$ 解释了 ΔA 的绝大部分能量（$\kappa^{\text{ME}}\ll 1$），说明该位置根本没有可归因于绑定的信号，K03 会让力自动撤出——**fail-closed 是它的默认行为**，不是补丁。

**不是浅层抑制**：权重 $\kappa^{\text{ME}}$ 逐位置变化，整体压低 logits 只影响加权和的一小部分，代价高于收益。但仍须由行为指标实测（拒答率、EOS、长度）。

## 4. 判别实验

| 项 | 内容 | 预注册判据 |
|---|---|---|
| 方差分解 | 逐层 $R^2_\mu$、$R^2_\beta$、$R^2_\varepsilon$ | $R^2_\varepsilon\ge 0.3$ 至少在 2 层 |
| 独立收敛 | $\kappa^{\text{ME}}$ 与 K02 的 $\kappa$ 的 Spearman | ≥ 0.6（两个独立算子给出同一张图，才算结构而非噪声） |
| 交互检验 | 在 $K_d$ 上做双因子方差分析，检查 $\mu\times\beta$ 交互项占比 | 交互项 ≤ 0.2，否则加性假设失效 |
| 中性检查 | donor 答案率、身份锚 $r_{id,p}$、EOS / 长度 | donor 不升、$r_{id}$ 不降 |

## 5. 最便宜证伪

**纯前向 + 最小二乘，无训练、无梯度。**

成本：$|\mathcal D_f|\times K_d$ 次 Teacher 前向（$K_d\ge 4$），加方差分解。CPU 小模型或单卡分钟级。

死法一：$R^2_\mu>0.9$ 处处成立（身份解释了 90% 以上能量）→ K03 的分母被吃干，机制无效。**这也是本框架最有价值的一条负面结论**：它可以直接量化"这个配对构造本身没有携带事实信号"。

死法二：$\kappa^{\text{ME}}$ 与 K02 的 $\kappa$ 秩相关 < 0.3 → 两个算子给出互相矛盾的图，至少一个不可信，需先解决矛盾再谈机制。

死法三：交互项 > 0.4（加性假设崩塌）→ 分解式不成立，K03 死，且 D4/D6 的加性变体也应重新审视。

## 6. 与已知失败项的差异（反重复回应）

| 约束 | 回应 |
|---|---|
| F1 route/content | 完全不同：统计方差分解 vs 确定性代数分解 |
| F2 `_single_token_span` | 不依赖该门，但**要求 $K_d\ge 4$ 且槽外 token 强校验**，使词形偏差成为可估计项而非系统偏置 |
| F3 软升温 Teacher | 不改 Teacher |
| F4 donor KL / y⁻ | 不进入损失 |
| F5 单指标当证据 | 四元联合报告 + 方差分解本身作为诊断 |

与 D4 双探针解耦的差异：D4 训探针（容量即风险），K03 只做加性分解（参数少、可审计）。
与 D6 多 donor 边际化的差异：D6 取共有低秩子空间（预设秩），K03 取"减去估计均值后的残差"。二者在 $\beta$ 与 $\mu$ 不正交时给出不同结果，这一点本身可做消融实验。

## 7. 评估打分

口径：$S=0.30I+0.25M+0.20T+0.15N+0.10C$

| 维 | 分 | 依据 |
|---|---:|---|
| I 信息价值 | 8.5 | 提供最明确的负面判据（$R^2_\mu$）；并且是三者分裂时唯一能定位的解释工具 |
| M 机制契合度 | 8.0 | 满足框架不变量，但引入统计模型与 $K_d\ge 4$ 的数据要求，工程面变大 |
| T 最小可判别性 | 9.0 | 纯前向 + 最小二乘，无需训练；死法极其干脆 |
| N 相对近邻差异 | 7.5 | 混合效应/方差分解在遗忘领域不是新工具，增量在于"用它做 fail-closed 权重" |
| C 简洁性 | 7.5 | 需要 $K_d\times|\mathcal D_f|$ 的配对缓存与分解实现，比加权 MSE 复杂 |
| **S** | **8.200** | **第二档** |

## 8. 风险（如实）

- **加性假设是最强假设**。§2.1 已指出：主体同时进 V（加性）与 Q/K（交互），因此真实 ΔA 一定含交互项。交互项占比必须实测，不能假设为零。
- $K_d\ge 4$ 意味着每个 $s_f$ 需要 4 个以上合格 donor，在作者簇隔离 + 关系匹配约束下覆盖率可能不足，会触发 `INSUFFICIENT_SPLIT`。
- 逐主体逐位置估计 $\mu$ 需要每个 $(\ell,p)$ 有足够重复，位置维度会显著增加方差；实践中可能需要对 $\mu$ 施加层间平滑先验。

## 9. 预注册冻结项

1. $K_d$ 与 donor 抽取规则；
2. $\mu$ 的估计方式（逐位置均值 / 收缩估计 / 层间平滑先验）；
3. $\kappa^{\text{ME}}$ 的截断与 $\alpha$；
4. 方差分解的 $R^2$ 定义（是否加权、是否按簇汇总）；
5. 死法一/三的阈值（0.9 / 0.4）在看到数据前 commit。

## 10. 诚信声明

设计文档，`claim_level=false`。未实现、未训练、未跑 pilot、无跨模型评审回执。本机无 NVIDIA GPU，$K_d\times|\mathcal D_f|$ 规模的 1B 前向需远程 GPU，标 `needs manual pilot`。F1–F5 反重复约束保持有效。
