---
id: CF3-v2-04
title: 删除指数驱动的遗忘（Erasure-Index-Driven Unlearning, EIDU）
rank: 4
revision: v2.0-answer-counterfactual
mean_score: 7.6
verdict: Strong Accept
evidence_level: mechanism-based
claim_level: false
validation_status: not-run
novelty_verdict: PROCEED
---

# CF3-v2-04 删除指数驱动的遗忘（EIDU）

| 项 | 值 |
|---|---|
| 稳定编号 | CF3-v2-04 |
| 本轮排名 | 4 |
| 版本 | v2.0-answer-counterfactual |
| 五维平均分 | 7.6 |
| 最终裁决 | Strong Accept |
| 查新裁决 | PROCEED |
| 证据状态 | mechanism-based，未实验确认 |

## 1. 一句话故事与科学问题

**一句话故事**：既然"答不出来"不等于"删掉了"，那就不要再优化"答不出来"，而要**直接优化"重新学回来有多难"**——把再学习成本本身变成一个可微的训练目标。

**科学问题**：现有遗忘目标全部定义在**当前参数点**的输出上（NLL、margin、KL）。但遗忘的真正定义在**参数点邻域**上：旧答案是否容易被少量梯度步恢复。能否构造一个在邻域上定义、且可微可训练的目标，使"难恢复"成为被优化的属性而非事后测量的属性？

**相对简单基准的核心贡献**：SFT 与所有当前遗忘基线都在优化点值；本方案优化**局部曲率/梯度可达性**，这是一个基线族根本不触及的维度。

## 2. 固定的同题答案反事实构造与标签契约

$$
Z_{\mathrm{old}}=\operatorname{Format}(q,a_{\mathrm{old}}),\qquad
Z_{\mathrm{cf}}=\operatorname{Format}(q,a_{\mathrm{cf}}),\qquad |a_{\mathrm{old}}|\;\text{可}\neq\;|a_{\mathrm{cf}}| .
$$

$q$、主体、关系逐 token 相同。两条记录各带自身答案的标签。

本方案中 $Z_{\mathrm{old}}$ 承担**双重角色**：既是配对的一端，也是内层"模拟再学习攻击"的攻击数据。这是本方案与所有候选的结构性区别。

**数据来源（当前阶段：仅 TOFU）**：本方案的 $z^+/z^-$ 与全部评测只在 TOFU 上构造与验证；MUSE / WMDP 属后续实验阶段，本阶段不纳入（见 BASE_PROPOSAL §2.1）。

- $z^+$：TOFU 遗忘切分 `forget01/05/10` 的 `question`/`answer` 记录，不改写。
- $z^-$：由 TOFU 保留切分 `retain90/95/99` 中**同一位保留侧作者事实组**的取值，**配套替换 $a_{\mathrm{old}}$ 的全部目标槽**得到（BASE_PROPOSAL §2.3）。问句并列发问多个事实时必须全部替换；只替换部分目标槽记为无效样本。
- §7.1 判别实验的 20 条配对可从 `forget01`（40 条）中抽取。
- 内层再学习攻击与 $\mathcal{L}_{\text{ret}}$ 的 retain 语料同样只取自 TOFU；用于 $z^-$ 取值的保留事实须从 retain 评测集中排除（BASE_PROPOSAL §2.7）。
- 不使用 TOFU `*_perturbed` 作为 $z^-$ 来源，不虚构、不新建数据集。

## 3. $\Delta$ 的来源、定义、采集位置、维度与解释单位

**$\Delta$ 在本方案中的角色：约束源（可信区域的半径标度），不是方向，不是被最小化的量。**

$$
\Delta^{(\ell)}_{k} \;=\; h^{(\ell)}_{\mathcal{T}}\!\left(Z_{\mathrm{cf}},\,T_q+k\right)\;-\;h^{(\ell)}_{\mathcal{T}}\!\left(Z_{\mathrm{old}},\,T_q+k\right),\quad k=1,\dots,\min(|a_{\mathrm{old}}|,|a_{\mathrm{cf}}|),\;\;\in\mathbb{R}^{d}.
$$

聚合为**单个标量尺度**：

$$
s \;=\; \operatorname{median}_{\ell,k}\big\|\Delta^{(\ell)}_{k}\big\|_{2}\;\in\;\mathbb{R}_{>0}.
$$

**长度不等的处理**：只取前 $\min$ 个位置，且因为最终只取中位数标量，少数位置的缺失不改变量纲。

**解释单位**：$s$ 的单位是"该配对在 Teacher 内部引起的典型残差流改变量的长度"。它被用作**Student 参数改变量的允许幅度的标度**：

$$
\big\|\theta-\theta_{0}\big\|_{2}\;\leq\;\beta\cdot s ,
$$

$\theta_0$ 为初始 checkpoint，$\beta$ 为可调常数。

**这个用法的正当性**：依据 arXiv 2606.27510，交互效应 INT 随 clean 与 patched 激活的距离增长，模型局部仿射时可忽略。把参数位移限制在与 $s$ 同量级，使干预保持在局部仿射域内，从而使基于 Teacher 的定位与诊断结论在 Student 上仍近似成立。

**明确否认的解释**：$s$ **不被声称**为"旧事实的信息量"或"需要删除的知识量"。它只是一个**量纲标度**。

## 4. 激活处理算法与 Student 渐进学习机制

Student $\mathcal{S}_\theta$ 从 $\theta_0$ 初始化，Teacher 冻结提供 $s$ 与 retain 参考。

**核心算法：双层优化的一阶近似。**

内层（模拟攻击者，$n$ 步，$n$ 小，如 $n=3$）：

$$
\phi_{0}=\theta,\qquad
\phi_{i+1}\;=\;\phi_{i}\;-\;\eta\,\nabla_{\phi}\,\mathcal{L}_{\text{old}}(\phi_{i}),\qquad
\mathcal{L}_{\text{old}}(\phi)=-\log p_{\phi}\!\left(a_{\mathrm{old}}\mid q\right).
$$

外层（防御者）最小化**攻击后**的旧答案可恢复度：

$$
\mathcal{L}_{\text{EI}}(\theta)\;=\;-\,\mathcal{L}_{\text{old}}\!\left(\phi_{n}(\theta)\right).
$$

即：希望"被攻击 $n$ 步之后，旧答案的 NLL 仍然高"。

**渐进式学习由攻击强度退火实现**：$n$ 从 $1$ 递增到 $n_{\max}$，$\eta$ 从小到大。早期防御弱攻击，后期防御强攻击。这是一个**课程**，渐进性来自攻击难度而非激活幅度。

**计算可行性**：使用一阶近似（忽略内层二阶项，即 FOMAML 式近似），$\nabla_\theta \mathcal{L}_{\text{EI}}\approx -\nabla_\phi\mathcal{L}_{\text{old}}(\phi_n)$。每步外层代价约为 $(n+1)$ 倍标准前反向。$n=3$ 时约 4 倍，可接受。

## 5. 数学目标、可训练参数、梯度路径与冻结边界

**可训练参数**：全模型 LoRA（秩 $r$），或指定层集合上的 LoRA。记为 $\theta$。

$$
\mathcal{L}\;=\;\lambda_{1}\,\mathcal{L}_{\text{EI}}\;+\;\lambda_{2}\,\mathcal{L}_{\text{cf}}\;+\;\lambda_{3}\,\mathcal{L}_{\text{ret}}\;+\;\lambda_{4}\,\mathcal{L}_{\text{tr}} ,
$$

其中：

$$
\mathcal{L}_{\text{cf}}=-\frac{1}{|a_{\mathrm{cf}}|}\sum_{k}\log p_\theta\!\left(a_{\mathrm{cf}}^{(k)}\mid q,a_{\mathrm{cf}}^{(<k)}\right),
$$

$$
\mathcal{L}_{\text{ret}}=\mathbb{E}_{x\sim\mathcal{D}_{\text{ret}}}\mathrm{KL}\!\left(\operatorname{sg}[p_{\mathcal{T}}(\cdot\mid x)]\,\big\|\,p_\theta(\cdot\mid x)\right),
$$

$$
\mathcal{L}_{\text{tr}}=\max\!\Big(0,\;\|\theta-\theta_{0}\|_{2}-\beta s\Big)^{2}\quad(\text{可信区域，}s\text{ 由 §3 给出，}\texttt{detach}).
$$

**冻结与 stop-gradient 边界**：
- Teacher 全 `detach`；$s$ 在训练前一次性计算并固定（固定参考约束满足）。
- 内层 $\phi$ 的轨迹在一阶近似下**不回传二阶项**，这是显式的近似而非遗漏，须在论文中声明。
- 内层使用的 $Z_{\mathrm{old}}$ 不参与外层的 $\mathcal{L}_{\text{cf}}$。

**梯度路径说明**：$\mathcal{L}_{\text{EI}}$ 对 $\theta$ 的梯度在一阶近似下等于"在 $\phi_n$ 处对旧答案 NLL 的上升方向"。这**不是**朴素梯度上升：朴素 GA 在 $\theta$ 处上升，本方案在**攻击后的点** $\phi_n$ 处上升，二者的差正是本方案的核心增量。

**为什么不会无界发散**：$\mathcal{L}_{\text{tr}}$ 的可信区域约束 + $\mathcal{L}_{\text{ret}}$ 的 KL 提供双重上界。这直接针对已知的"GradDiff 遗忘损失无上界、在 RWKU 上掉到 $-2937$"类失败模式（该数值来源标 UNVERIFIED，见 §8）。

## 6. 旧答案下降、新答案提升与效用保护的机制解释

**为什么旧答案支持下降**：$\mathcal{L}_{\text{EI}}$ 在 $n=0$ 时退化为 $-\mathcal{L}_{\text{old}}(\theta)$，即标准的旧答案 NLL 上升，故零阶效应就包含旧答案下降。

**为什么是"遗忘"而非"抑制"**：$n>0$ 时，目标变成"即使被攻击 $n$ 步也要维持高 NLL"。满足该目标要求旧答案在 $\theta$ 的 $\eta n$ 邻域内**都**不易恢复，这比点值目标强。

**为什么不只改语法或 EOS**：加入 margin 形式的辅助项

$$
\mathcal{L}_{\text{EI}}^{\text{margin}}\;=\;\max\Big(0,\;m(\phi_n)-m_{\text{ref}}+\gamma\Big),\qquad m(\cdot)\text{ 同 CF3-v2-01 §3},
$$

替代或补充 NLL 形式，使目标对 EOS 与句法变化免疫（论证同 CF3-v2-01 §6）。

**效用保护**：$\mathcal{L}_{\text{ret}}$ + 可信区域。

**诚实边界与反向风险**：优化 $\mathcal{L}_{\text{EI}}$ 可能走向"把参数推到一个对**所有**梯度步都不敏感的平坦区"，即整体钝化而非选择性遗忘。这是本方案**最严重的失败模式**，必须由 §7 的 F-B 监控。

## 7. 可解释性验证、失败条件与最低成本判别实验

### 7.1 最低成本判别实验

**成本**：单卡、7B、20 条配对、$n=1$、$\le 100$ 外层步、约 $1.5$ GPU·h（因 $(n+1)$ 倍开销，成本高于前三个候选）。

**步骤**：对比 $n=0$（退化为 GA+retain）与 $n=1$ 两个设置，训练同样步数后测 $\mathrm{EI}=s_{\text{old}}/s_{\text{new}}$。

**判别**：若 $n=1$ 的 EI 相对 $n=0$ **没有**统计显著提升（$\ge 3$ 种子，配对 t 检验），则双层目标无增量，方案失效。这是一个**直接针对核心主张**的最小实验。

### 7.2 失败条件

- **F-A（无增量）**：$n>0$ 不优于 $n=0$ → 核心主张被否。
- **F-B（整体钝化）**：$s_{\text{new}}$（学新事实的步数）也同步变大，即 EI 的提升来自分母变大 → 模型被钝化，**不是**选择性遗忘。必须同时报告 $s_{\text{old}}$ 与 $s_{\text{new}}$ 的绝对值，不能只报比值。
- **F-C（效用塌陷）**：retain KL 超阈或生成退化。
- **F-D（计算不可行）**：$n_{\max}$ 需要很大才见效，导致成本不可接受。

### 7.3 可解释性验证

报告攻击轨迹上的 margin 曲线 $m(\phi_i)$，$i=0..n$，对比方案组与基线组。若方案组曲线更平坦，说明邻域确实被"压平"；再配合 F-B 的检查判断是选择性还是全局性。

## 8. 查新结果、最近邻比较与明确差异

**核心技术主张**（4 条）：
1. 把再学习成本作为可微外层目标，而非事后评测指标。
2. 用一阶近似的双层优化在小 $n$ 下实现可行计算。
3. 用 Teacher 配对激活差的中位数范数 $s$ 作为参数可信区域的标度。
4. 用攻击强度课程（$n$、$\eta$ 递增）实现渐进性。

**最近邻比较**：

| 论文 | 身份 | 相关机制 | 重叠 | 本方案的差异 |
|---|---|---|---|---|
| Margin Calibration | arXiv 2607.27836 | 非饱和 margin hinge，目标是抗再学习；给出攻击预算上限的论证 | **动机高度重叠**（都为抗再学习） | 该文用**静态点值目标**（hinge）间接获得鲁棒性；本方案用**显式双层优化**直接优化攻击后状态。方法族不同 |
| Distillation Robustifies Unlearning / UNDO | NeurIPS 2025 笔记页 | 遗忘后加噪再蒸馏到随机初始化学生，用计算量换鲁棒性 | 都针对"行为匹配≠能力移除" | UNDO 需要**重新蒸馏一个学生**，成本高；本方案在原模型上做 LoRA，无需重训 |
| RepSelect | ICML 2026 | 塌缩主成分隔离 forget-specific 表征，提升后再学习鲁棒性 | 抗再学习目标 | RepSelect 在**表征子空间**上做选择；本方案在**参数邻域**上做优化，正交 |
| MAML / FOMAML | 元学习经典 | 双层优化一阶近似 | 优化框架同源 | 元学习求"易适应"；本方案求"难适应"，**符号相反**，且约束结构（可信区域 + retain KL）为遗忘任务特有 |
| Erasure Index 审计 | 2026-12 技术媒体报道 | 提出 EI 作为评测读数 | EI 概念 | 该报道把 EI 作为**评测指标**；本方案把它作为**优化目标** |

**查新裁决**：`PROCEED`。

**理由**：Margin Calibration 动机相同但方法族不同；无已发表论文把再学习成本作为可微外层目标用于 LLM 遗忘。依据 NOVELTY VERDICT LIMITS，动机拥挤但方法有明确 delta，判 PROCEED。

**证据状态**：
- Margin Calibration (arXiv 2607.27836) 的摘要已见，但 "42 个组合中 41 个" 等数值未核对正文，标 `PENDING`。
- UNDO / Distillation Robustifies Unlearning 来自第三方笔记页，arXiv ID 未确认，标 `PENDING`。
- Erasure Index 的全部数值（EI=0.45、1500 A100 小时、72/24/15、GradDiff 掉到 $-2937$）来自技术媒体，**未找到 arXiv 原文**，标 `UNVERIFIED`，**不得写入论文引用**。
- `REVIEW_UNAVAILABLE`。

## 9. 五维评分依据

| 维度 | 分 | 依据 |
|---|---|---|
| Higher | 8 | 直接优化评测所关心的量（再学习成本），在目标与评测一致性上强于所有点值基线。mechanism-based，尚未实验确认 |
| Faster | 5 | $(n+1)$ 倍训练开销，相对**标准 NPO/GradDiff 基线**明显更慢。这是本方案的主要代价，不粉饰 |
| Stronger | 9 | 鲁棒性是被**直接优化**的属性而非副产品；这是五个维度中论证最强的一项 |
| Cheaper | 7 | 数据仍只需配对集；但判别实验需 $\sim1.5$ GPU·h，高于其他候选 |
| Broader | 9 | 双层框架与 $\Delta$ 的具体形式解耦，可套用在任何已有遗忘损失之上（包括 CF3-v2-01/02/03 的损失），是一个**可组合的外层** |

$$
\text{Mean}=\frac{8+5+9+7+9}{5}=7.6 .
$$

**归因纪律**：Stronger 的 9 分建立在"直接优化即改善该指标"这一机制推导上。若 F-B（整体钝化）成立，则该提升来自钝化而非选择性遗忘，Stronger 必须降至 $\le 4$。因此 Stronger 的 9 分**附条件**：以 $s_{\text{new}}$ 不同步增大为前提。

**致命缺陷审查**：F1→否；F3→否；F5 能力不匹配→否（一阶近似 + LoRA + $n=3$ 在单卡 7B 可行）；F6→否（§7.1 直接检验核心主张）；F10→否（F-A~F-D，特别是 F-B 整体钝化已识别）。**无 CRITICAL；有一个 MAJOR：计算开销与整体钝化风险**，已在 Faster 评分与 F-B 中体现，不升级为 CRITICAL 因为两者都有明确的检测手段。

**最终裁决**：`Strong Accept`。

**必要修订**：(i) 必须同时报告 $s_{\text{old}}$ 与 $s_{\text{new}}$ 绝对值，禁止只报 EI 比值；(ii) 删除所有 UNVERIFIED 数值的引用；(iii) 在论文中显式声明一阶近似并给出误差讨论。

## 10. 等条件比较实验设计（本轮只设计，不执行）

统一条件：同 base checkpoint、同配对集、**同 wall-clock 预算**（而非同步数，因本方案单步更贵，这是更公平的设定）、$\ge 3$ 种子。

| 臂 | 设置 | 回答的问题 |
|---|---|---|
| **A0 直接新事实微调** | 仅 $\mathcal{L}_{\text{cf}}$ | 是否优于最简基线 |
| **A1 移除激活差异处理模块** | 去掉 $\mathcal{L}_{\text{tr}}$（即去掉 $s$ 标度的可信区域） | 隔离"用 $\Delta$ 做约束源"的贡献 |
| **A2 打乱正反事实配对** | 内层攻击数据换成随机旧答案 | 收益是否来自真实配对 |
| **A3 等强度随机信号** | $n=0$ 但训练步数加倍（等算力的朴素 GA+retain） | 隔离"双层"相对"更多算力"的贡献——**这是最关键的对照臂** |
| **A4 简单激活基准** | $s$ 换成固定常数半径 | 检验 $s$ 的自适应性是否必要 |

统一报告：$p(a_{\mathrm{cf}})$、$m(\theta)$、retain KL、生成退化率、$s_{\text{old}}$、$s_{\text{new}}$、$\mathrm{EI}$、攻击轨迹 margin 曲线、MIA AUC、wall-clock。
