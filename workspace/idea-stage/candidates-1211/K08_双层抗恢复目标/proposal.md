---
id: K08
rank: 12
title: 双层抗恢复目标（Bilevel Anti-Recovery Objective）
revision: v1.0-proposal
verdict: PROPOSED
claim_level: false
evidence_level: paper-design only；无训练、无 pilot、无跨模型评审
novelty_status: PROVISIONAL
status: DESIGN_ONLY / needs manual pilot（高成本）
date: 2026-12-11
---

# K08 · 双层抗恢复目标

## 0. 一句话故事

现在所有人都是"训完再测恢复"，也就是事后发现自己的遗忘是浅的。K08 把这道测试提前塞进训练：内层模拟一个攻击者用少量微调试图把事实找回来，外层要求"被找回来之后仍然忘着"。这样"深度"就不是事后验收指标，而是优化目标本身。

## 1. 为什么需要它（问题锚点）

§6 第 5 条验收要求"非浅层抑制"：至少两类独立抗恢复证据改善才允许"深度遗忘"表述。但当前所有候选（包括 CF3-01 与 ASU）都把恢复测试当**事后审计**，训练过程完全不知道"会不会被恢复"。

历史证据说明这个缺口有多严重：ASU-u 的 P2 恢复 `0.524`、P3 `0.371`、mean_recovery `0.448`，明确是浅层遗忘；125 步对齐口径下两个臂都 EOS 崩塌，availability gate 失败。

K08 的立场：既然要的是深度，就把深度写进目标函数。

## 2. 机制

### 2.1 双层结构

$$
\min_{\theta_S}\ \ 
\mathcal L_F(\theta_S)
+\lambda_{\text{rec}}\,
\mathcal L_{\text{relearn}}\!\left(
\theta_S-\eta\nabla_\theta\mathcal L_{\text{ft}}(\theta_S)
\right)
$$

- 内层：$\theta_S-\eta\nabla_\theta\mathcal L_{\text{ft}}(\theta_S)$ 是一次受控重学习（固定步数、固定 lr、固定数据子集）。$\mathcal L_{\text{ft}}$ 用 forget 集上的标准 NLL 模拟攻击者。
- 外层：要求重学习后的 $\theta_S$ 在 forget 集上**仍然读出低**。即"攻击者尽力了也没找回"。

### 2.2 一阶近似

完整双层优化需要海森-向量积，成本高。用 Neumann 展开或 DARTS 式一阶近似：

$$
\nabla_{\theta}\mathcal L_{\text{relearn}}
\approx
\nabla_{\theta'}\mathcal L_{\text{relearn}}\!\left(\theta'\right)
-\eta\,\nabla^2_{\theta\theta}\mathcal L_{\text{ft}}\cdot\nabla_{\theta'}\mathcal L_{\text{relearn}}\!\left(\theta'\right),
\qquad \theta'=\theta-\eta\nabla_\theta\mathcal L_{\text{ft}}
$$

二阶项可用一步 HVP 近似或直接截断（截断即"一阶 MAML"）。

### 2.3 ΔA 的位置

$\mathcal L_{\text{relearn}}$ 的读出点取在 $T_{\ell,p}$ 所定义的偏移处：

$$
T_{\ell,p}=\operatorname{stopgrad}\!\left(A^{+}_{T,\ell,p}-\alpha\,\widehat{\Delta A}_{\ell,p}\right)
$$

作为"内层重学习从哪个状态出发"的参照；ΔA 决定内层梯度场的初始偏离。这样 ΔA 显式进入目标（满足 (A) 裁决），但它决定的是**起点**，不是终点。

### 2.4 梯度

$$
\nabla_\theta\mathcal L_F+\lambda_{\text{rec}}\nabla_\theta\mathcal L_{\text{relearn}}
$$

后者含海森项 $\nabla^2_\theta\mathcal L_{\text{ft}}$，用一阶近似截断。Teacher 侧全程 stopgrad。

## 3. 为什么这是"删事实"而不是换答案 / 浅抑制

**不是答案替换**：donor 不参与。内层 $\mathcal L_{\text{ft}}$ 用 forget 集的标准 NLL，不涉及 $y^{-}$。

**不是抹身份**：这是本候选的**弱点**，必须承认。K08 单独使用时**完全不约束身份**——它只保证"恢复不回来"，而"把整个主体抹掉"同样满足"恢复不回来"。因此 K08 **必须**与 K06/K12 的身份锚联合使用，不能单臂声称"删事实"。

**为什么它正是针对浅层抑制的**：这是 12 个候选里**唯一直接对"深度"下目标**的。浅层抑制在重学习下会迅速恢复，因此被内层损失惩罚；答案替换不满足"原事实仍低"，也被惩罚。§6 第 5 条要求的"两类独立抗恢复证据"，K08 是把其中一类前移为目标。

## 4. 判别实验

| 项 | 内容 | 预注册判据 |
|---|---|---|
| 恢复曲线 | P1/P2/P3 攻击阶梯下的 forget 读出 | 比无 $\mathcal{L}_{\text{relearn}}$ 臂显著更低 |
| 等预算对照 | "仅外层" vs "双层" | 必须显示双层有增量，否则只是多花了算力 |
| $\lambda_{\text{rec}}$ 扫描 | 遗忘-保留 Pareto | 存在非退化区间 |
| 与身份锚联合 | K08 + K06/K12 | $r_{id}$ 不降 |
| 行为 | 拒答、EOS、长度、完整回答率 | 无恶化 |

## 5. 最便宜证伪

**成本最高**。双层优化在 1B 模型上显著超 `PILOT_MAX_HOURS=2`，标 `needs manual pilot`。

最小可行版本：单步内层 + 一阶近似 + 60-step 外层，仍是 GPU 数小时量级。

死法一：双层臂与单层臂在 P2/P3 恢复率上无差异 → 说明浅层问题不是目标函数能解决的，K08 无增量。

死法二：$\lambda_{\text{rec}}$ 在整个扫描区间内都导致 forget 读出无法下降 → 抗恢复与遗忘在该模型上互斥。

死法三：只在一阶近似为截断时有效、加上 HVP 后失效 → 近似误差主导，结论不可信。

## 6. 与已知失败项的差异（反重复回应）

| 约束 | 回应 |
|---|---|
| F1 route/content | 不涉及 |
| F2 `_single_token_span` | 不依赖该门 |
| F3 软升温 Teacher | 不改 Teacher |
| F4 donor KL / y⁻ | 不参与 |
| F5 单指标当证据 | **K08 的判据正是"重学习后的恢复率"，而 F5 禁止的是"COMPLETED/EOS 当证据"**，二者不冲突。但 K08 必须同时报告原事实/donor/身份三元指标，不能只报恢复率 |

**与项目内 R2-C 的重叠（必须披露）**：R2-C「抗恢复即目标」在 ASU 温度线上做 minimax，状态为 `PROMOTE` 主线候选。K08 在配对框架内以 ΔA 定初始偏离。二者**路线重叠风险高**：

- 若同时作为主结果，会构成同一贡献的双重申报；
- 必须二选一，或明确分工（R2-C 管温度线，K08 管配对线），并在论文中显式说明二者不共享创新点。

这是 K08 被排到最后一名的第二个原因（第一个是成本）。

## 7. 评估打分

口径：$S=0.30I+0.25M+0.20T+0.15N+0.10C$

| 维 | 分 | 依据 |
|---|---:|---|
| I 信息价值 | 7.0 | 若有效，直接回答"深度遗忘能否被优化"这个核心问题；但独立使用时无法区分深度遗忘与整体抹除 |
| M 机制契合度 | 8.0 | 满足不变量；ΔA 进目标（作起点）；但双层结构离基线较远 |
| T 最小可判别性 | 4.0 | 成本最高，超 `PILOT_MAX_HOURS`；最小版本仍需数小时 |
| N 相对近邻差异 | 6.5 | 双层抗恢复在文献中已有同向工作；且与项目内 R2-C 重叠 |
| C 简洁性 | 5.0 | 内层 lr、步数、$\lambda_{\text{rec}}$、近似阶数四个新增自由度 |
| **S** | **6.400** | **第三档（末位）** |

## 8. 风险（如实）

- 双层优化不稳定，内层 lr 与步数直接决定结论，必须预注册；任何"事后调参"都会毁掉可信度。
- 显存与时间成本高，1B 模型上可能无法在合理预算内完成多 seed。
- **与 R2-C 的路线重叠是本候选最大隐患**，不是技术风险而是贡献归属风险。
- 单独使用时完全不约束身份，必须与 K06/K12 联合；否则"深度遗忘"可能只是"深度抹除"。
- 一阶近似的误差可能主导结果，需做二阶对照。

## 9. 预注册冻结项

1. 内层 lr $\eta$、内层步数、内层数据子集；
2. 近似阶数（截断 / 一步 HVP / 完整）；
3. $\lambda_{\text{rec}}$ 的扫描网格与选择规则；
4. 与 R2-C 的分工声明；
5. 三条死法的判据在看到数据前 commit。

## 10. 诚信声明

设计文档，`claim_level=false`。未实现、未训练、未跑 pilot、无跨模型评审回执。本机无 NVIDIA GPU，双层优化需远程 GPU 且预估显著超 `PILOT_MAX_HOURS=2`，标 `needs manual pilot`。与 R2-C 的路线重叠已在 §6 显式披露，不得作为独立贡献重复申报。K08 单独使用不约束身份，不得单臂声称"删事实"。F1–F5 反重复约束保持有效。
