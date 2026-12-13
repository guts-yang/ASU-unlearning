---
id: CF3-v2-05
title: 配对差异的方差分解与分量选择性抑制（Variance-Decomposed Delta Selection, VDDS）
rank: 5
revision: v2.0-answer-counterfactual
mean_score: 7.6
verdict: Strong Accept
evidence_level: mechanism-based
claim_level: false
validation_status: not-run
novelty_verdict: PROCEED
---

# CF3-v2-05 配对差异的方差分解与分量选择性抑制（VDDS）

| 项 | 值 |
|---|---|
| 稳定编号 | CF3-v2-05 |
| 本轮排名 | 5 |
| 版本 | v2.0-answer-counterfactual |
| 五维平均分 | 7.6 |
| 最终裁决 | Strong Accept |
| 查新裁决 | PROCEED |
| 证据状态 | mechanism-based，未实验确认 |

## 1. 一句话故事与科学问题

**一句话故事**：$\Delta$ 不是一个东西，它至少是四样东西的叠加——答案身份、词形/分词、词频先验、位置与注意力汇聚伪影；在知道哪部分是哪部分之前，任何对 $\Delta$ 的整体操作都是在操作噪声。

**科学问题**：能否用**多因子实验设计**把 $\Delta$ 的方差分解到可命名的因子上，并**只对事实身份因子**施加抑制？

**这是对旧版失败的直接回应**：旧版 CF3-01 的 DIAGNOSTIC_KILL 根因是对比轴错误——固定关系只换主体时，$\Delta$ 主要由身份/词形/词频/attention sink 噪声构成，而非事实信息。本方案不回避这个发现，而是**把它变成方法的核心**：先分解，再选择。

**相对简单基准的核心贡献**：SFT 完全不涉及 $\Delta$；所有沿 $\Delta$ 走的方法默认 $\Delta$ 是纯信号。本方案提供第一个把 $\Delta$ 的噪声结构显式建模并扣除的流程。

## 2. 固定的同题答案反事实构造与标签契约

**主配对**（与其他候选相同）：

$$
Z_{\mathrm{old}}=\operatorname{Format}(q,a_{\mathrm{old}}),\qquad
Z_{\mathrm{cf}}=\operatorname{Format}(q,a_{\mathrm{cf}}) .
$$

**本方案额外需要三组控制配对**（全部保持"固定问题、只替换答案"的构造，不引入主体替换）：

| 控制组 | 构造 | 隔离的因子 |
|---|---|---|
| $C_{\text{lex}}$ | 答案换成与 $a_{\mathrm{cf}}$ **同词形类别、同分词长度、同词频档**但语义无关的词 | 词形 + 分词 + 词频 |
| $C_{\text{freq}}$ | 答案换成与 $a_{\mathrm{old}}$ 语义同类但词频差异大的词 | 词频先验 |
| $C_{\text{null}}$ | 答案换成同长度的占位串（如重复 token） | 位置 / attention sink 伪影 |

全部控制组的标签与自身答案一致，**不与主配对交叉**。所有控制答案都对 $q$ 为假，因此它们**不构成新的事实教学**，只提供方差参照。

**数据来源（当前阶段：仅 TOFU）**：本方案的 $z^+/z^-$、三组控制配对与全部评测只在 TOFU 上构造与验证；MUSE / WMDP 属后续实验阶段，本阶段不纳入（见 BASE_PROPOSAL §2.1）。

- 主配对 $z^+$：TOFU 遗忘切分 `forget10`（400 条）的 `question`/`answer` 记录，不改写；§7.1 的 200 条主配对从中抽取。
- 主配对 $z^-$：由 TOFU 保留切分 `retain90/95/99` 中**同一位保留侧作者事实组**的取值，**配套替换 $a_{\mathrm{old}}$ 的全部目标槽**得到（BASE_PROPOSAL §2.3）。问句并列发问多个事实时必须全部替换；只替换部分目标槽记为无效样本。
- **控制组的 TOFU 派生方式**（不得自行编造词表）：
  - $C_{\text{lex}}$：取自 TOFU 保留切分中与 $a_{\mathrm{cf}}$ **同槽位类型**的另一事实取值，保持同词形/同分词长度档；
  - $C_{\text{freq}}$：取自 TOFU 保留切分中与 $a_{\mathrm{old}}$ 同槽位类型、但在保留切分内出现频次差异大的另一取值（频次按保留切分实测统计，不预设）；
  - $C_{\text{null}}$：占位串。TOFU **不提供**无身份占位答案，该组是本方案唯一无法完全由 TOFU 派生的控制轴；须用保留切分答案中的既有 token 重复拼接构造，并在报告中显式标注为"非 TOFU 事实的探测串"，不得表述为数据集事实。
- 三组控制配对各 200 条，与主配对按同一 $q$ 对齐；控制组同样须**配套替换全部目标槽**（与主配对同口径），只替换部分目标槽的控制记录记为无效样本。
- 不使用 TOFU `*_perturbed` 作为 $z^-$ 或控制组来源（其替换值经实测主要来自遗忘侧作者），不虚构、不新建数据集。

## 3. $\Delta$ 的来源、定义、采集位置、维度与解释单位

**$\Delta$ 的角色：方差分解的因变量。** 这正是记忆中记录的、旧版 DIAGNOSTIC_KILL 未否证的用法之一。

对每个配对类型 $c\in\{\text{main},\text{lex},\text{freq},\text{null}\}$：

$$
\Delta^{(\ell)}_{c,k}\;=\;h^{(\ell)}_{\mathcal{T}}\!\left(Z_{c},\,T_q+k\right)-h^{(\ell)}_{\mathcal{T}}\!\left(Z_{\mathrm{old}},\,T_q+k\right)\;\in\;\mathbb{R}^{d},
$$

$k=1,\dots,K$，$K=\min$（各组答案长度），**所有控制组的答案长度按构造与 $a_{\mathrm{cf}}$ 对齐**，故跨组可比；主配对若 $|a_{\mathrm{old}}|\neq|a_{\mathrm{cf}}|$ 仍只取前 $K$ 位。

**线性方差分解**：对每层 $\ell$，在样本集合上拟合

$$
\Delta^{(\ell)}_{\text{main}} \;=\; \underbrace{U^{(\ell)}_{\text{lex}}\beta_{\text{lex}}}_{\text{词形}}\;+\;\underbrace{U^{(\ell)}_{\text{freq}}\beta_{\text{freq}}}_{\text{词频}}\;+\;\underbrace{U^{(\ell)}_{\text{null}}\beta_{\text{null}}}_{\text{位置伪影}}\;+\;\underbrace{R^{(\ell)}}_{\text{残差：候选事实分量}},
$$

其中 $U^{(\ell)}_{c}\in\mathbb{R}^{d\times m}$ 是控制组 $\Delta$ 的前 $m$ 个主成分（$m$ 由累计方差 $90\%$ 确定），$\beta$ 为最小二乘系数。

**事实分量定义为残差的投影**：

$$
\Pi^{(\ell)}\;=\;I-\mathcal{P}^{(\ell)}_{\text{ctrl}},\qquad
\mathcal{P}^{(\ell)}_{\text{ctrl}}=\text{span}\big(U^{(\ell)}_{\text{lex}},U^{(\ell)}_{\text{freq}},U^{(\ell)}_{\text{null}}\big)\text{ 的正交投影},
$$

$$
R^{(\ell)}\;=\;\Pi^{(\ell)}\,\Delta^{(\ell)}_{\text{main}}\;\in\;\mathbb{R}^{d}.
$$

**解释单位**：$R^{(\ell)}$ 的单位是"主配对激活差中，无法被词形/词频/位置三组控制解释的那部分"。

**必须声明的限制**：$R^{(\ell)}$ 是**残差**，不是"事实方向"的证明。残差中可能仍含未被三组控制覆盖的其他混杂因子（如句法合法性、共现统计）。**本方案的主张上限是"已扣除三类已知混杂"，不是"纯事实分量"。** 这是诚实的措辞边界，不得在论文中升格。

**第一性的可报告量**：方差解释率

$$
\rho^{(\ell)}\;=\;1-\frac{\big\|R^{(\ell)}\big\|^{2}}{\big\|\Delta^{(\ell)}_{\text{main}}\big\|^{2}} .
$$

$\rho^{(\ell)}$ 本身就是一个有独立价值的科学结果：**它直接量化了旧版失败的程度**。若 $\rho^{(\ell)}\to 1$，说明 $\Delta$ 几乎全是混杂，这既解释了旧版 DIAGNOSTIC_KILL，也是一个可发表的负面发现。

## 4. 激活处理算法与 Student 渐进学习机制

**不沿 $R$ 走，而是用 $R$ 定义一个被约束的子空间。**

在层集合 $\mathcal{A}=\{\ell: \|R^{(\ell)}\|_2 \text{ 位于 Top-}k\}$ 上插入 LoRA（秩 $r$）。

**渐进性由投影秩的课程实现**：记 $R^{(\ell)}$ 在样本集上的主成分为 $v^{(\ell)}_1,\dots,v^{(\ell)}_r$（按特征值降序）。训练第 $t$ 阶段只约束前 $j(t)$ 个方向：

$$
j(t)\;=\;\big\lceil r\cdot \min(1,\,t/T)\big\rceil .
$$

从最主导的一个事实分量开始，逐步扩展到更多分量。这是**秩维度上的渐进**，不是幅度上的渐进，与所有"退火 $\alpha$"的做法机制不同。

## 5. 数学目标、可训练参数、梯度路径与冻结边界

**可训练参数**：$\mathcal{A}$ 上的 LoRA $\{A^{(\ell)},B^{(\ell)}\}$，零初始化。$\Pi^{(\ell)}$、$v^{(\ell)}_j$ 在训练前一次性由冻结 Teacher 计算并固定（固定参考约束满足）。

$$
\mathcal{L}\;=\;\lambda_{1}\,\mathcal{L}_{\text{sel}}\;+\;\lambda_{2}\,\mathcal{L}_{\text{cf}}\;+\;\lambda_{3}\,\mathcal{L}_{\text{ret}}\;+\;\lambda_{4}\,\mathcal{L}_{\text{ctrl}} .
$$

**（a）选择性抑制项**：要求 Student 在旧答案序列上、沿事实分量方向的**读出**下降：

$$
\mathcal{L}_{\text{sel}}\;=\;\sum_{\ell\in\mathcal{A}}\sum_{j\le j(t)}\max\!\Big(0,\;\big\langle h^{(\ell)}_{\theta}(Z_{\mathrm{old}},T_q+1),\,v^{(\ell)}_{j}\big\rangle\;-\;c^{(\ell)}_{j}(t)\Big)^{2},
$$

其中阈值 $c^{(\ell)}_j(t)$ 从 Teacher 的初值线性退火到 Teacher 在**控制组**上的典型值（而非退火到 $0$）：

$$
c^{(\ell)}_{j}(t)\;=\;(1-\rho(t))\,\big\langle h^{(\ell)}_{\mathcal{T}}(Z_{\mathrm{old}}),v^{(\ell)}_{j}\big\rangle\;+\;\rho(t)\,\big\langle h^{(\ell)}_{\mathcal{T}}(Z_{C_{\text{null}}}),v^{(\ell)}_{j}\big\rangle .
$$

**这个终点选择是本方案的关键设计**：目标不是"把投影压到零"（那是"消除全部 $\Delta$"的未经证明假设），而是"把它降到一个语义为空的占位答案所对应的水平"。这给出一个**有操作定义的、非任意的终点**。

**（b）保护项**：控制组方向上的读出必须**不变**：

$$
\mathcal{L}_{\text{ctrl}}\;=\;\big\|\mathcal{P}^{(\ell)}_{\text{ctrl}}\big(h^{(\ell)}_{\theta}-\operatorname{sg}[h^{(\ell)}_{\mathcal{T}}]\big)\big\|_{2}^{2},
$$

即：明确要求"抑制什么、保留什么"。这正是任务约束第 8 条所要求的内容。

**（c）$\mathcal{L}_{\text{cf}}$、$\mathcal{L}_{\text{ret}}$** 同前。

**梯度路径**：$\mathcal{L}_{\text{sel}}$ 与 $\mathcal{L}_{\text{ctrl}}$ 对 LoRA 参数可微，梯度经 $\mathcal{A}$ 层在 $T_q+1$ 位置的前向改变量回传。Teacher 侧全 `detach`。

**退化解防护**：$\mathcal{L}_{\text{ctrl}}$ 本身就是防护——若模型通过整体压扁残差流来降低 $\mathcal{L}_{\text{sel}}$，控制方向上的读出也会被压扁，$\mathcal{L}_{\text{ctrl}}$ 立即升高。这是一个**内生的**防塌缩机制，不依赖额外的方差正则。

## 6. 旧答案下降、新答案提升与效用保护的机制解释

**抑制什么**：$R^{(\ell)}$ 张成的前 $j(t)$ 个方向上，旧答案序列的读出。

**保留什么**：$\mathcal{P}^{(\ell)}_{\text{ctrl}}$ 上的全部读出（词形、词频、位置处理能力）；retain 集上的分布。

**为什么这个操作可能改变旧答案偏好**：若 $R^{(\ell)}$ 确实承载了区分 $a_{\mathrm{old}}$ 与其他候选的信息，压低该方向上的读出会降低下游对 $a_{\mathrm{old}}$ 的支持。**"若"字是实质性的**——这正是 $\rho^{(\ell)}$ 要回答的问题。

**为什么不只改语法或 EOS**：$\mathcal{L}_{\text{ctrl}}$ 显式钉住词形与位置分量；若模型走语法捷径，必然扰动这些分量而被惩罚。

**诚实边界**：本方案的因果链条中有一个**明确的缺口**：从"投影读出下降"到"输出层旧答案概率下降"没有理论保证。依据 Knowing Without Saying 报告的知识方向与输出方向近乎正交（$\overline{|\cos(V,D)|}=0.0088$，来源标 PENDING），这个缺口**可能很大**。因此本方案必须把输出层 margin 作为**独立监控量**，不能假定它会跟随。这一点在评分的 Higher 维度上已被扣分反映。

## 7. 可解释性验证、失败条件与最低成本判别实验

### 7.1 最低成本判别实验（训练前否证，这是本方案最强的一点）

**成本**：单卡、7B、200 条主配对 + 3×200 条控制配对、**零训练步**、约 $0.4$ GPU·h（仅前向）。

**步骤**：计算所有 $\rho^{(\ell)}$。

**判别**：
- 若 $\rho^{(\ell)}>0.9$ 对所有 $\ell$ 成立 → $\Delta$ 几乎全是混杂，$R$ 无内容，**方案失效**，但这本身是一个**有价值的负面结果**（定量复现并解释旧版 DIAGNOSTIC_KILL）。
- 若存在层使 $\rho^{(\ell)}<0.6$ → 存在可观的非混杂分量，方案继续。

这个实验无论结果如何都有产出，是本轮所有候选中**信息价值/成本比最高**的一个。

### 7.2 可解释性验证

- $R^{(\ell)}$ 方向上的 probe：用保留的测试配对训线性 probe 预测答案身份，报告 AUC。
- **但须声明**：probe 相关性不单独证明事实级因果解释。必须配合沿 $v^{(\ell)}_j$ 的因果修补（加/减 $\epsilon v$ 看输出 margin 变化）。

### 7.3 失败条件

- **F-A（无残差内容）**：$\rho^{(\ell)}$ 普遍 $>0.9$ → 前提破产。
- **F-B（读出-输出脱节）**：投影读出显著下降但输出 margin 不动 → 正交性问题，方案无效。
- **F-C（控制组不充分）**：$\mathcal{L}_{\text{ctrl}}$ 低但效用仍崩 → 三组控制未覆盖关键混杂，需扩展控制设计。
- **F-D（抑制≠遗忘）**：EI $<0.5$。

## 8. 查新结果、最近邻比较与明确差异

**核心技术主张**（5 条）：
1. 用同题答案的多组控制配对对 $\Delta$ 做线性方差分解。
2. 把非混杂残差 $R$ 作为选择性抑制的子空间，而非作为行进方向。
3. 抑制终点设为"语义为空的占位答案对应的读出水平"，而非零。
4. 用控制子空间的读出不变性作为内生防塌缩机制。
5. 用投影秩的课程（而非幅度退火）实现渐进性。

**最近邻比较**：

| 论文 | 身份 | 相关机制 | 重叠 | 本方案的差异 |
|---|---|---|---|---|
| SWEET | arXiv 2611.10974 | 原问题与反事实变体激活对比抽 token/序列级行为方向，定位 MLP 神经元与注意力头，权重编辑抑制其沿该方向贡献；training-free，20 对 | **抽方向 + 抑制，最近的近邻** | SWEET **不做混杂分解**，直接用对比差作方向；本方案的全部核心是"差里有什么"。且 SWEET training-free，本方案是可微训练 |
| CRISP | arXiv 2508.13650，ACL 2026 long.82, pp.1806-1825，Ashuach / Arad / Mueller / Tutek / Belinkov | 对比 target/retain 语料选 SAE 特征（Activation Count Difference、Relative Activation Ratio），LoRA + $L_{total}=\alpha L_{unlearn}+\beta L_{retain}+\gamma L_{coherence}$ | 对比式特征选择 → 可微损失 | CRISP 用 **SAE 字典**做分解（需预训练 SAE）；本方案用**实验设计的控制组**做分解（无需 SAE），且显式建模词形/词频/位置三类混杂 |
| SSPU | SAE-Guided Subspace Projection Unlearning | QR 分解正交无关子空间；批评 RMU 随机向量稀释梯度 | 子空间正交分离 | SSPU 的"无关子空间"来自 SAE 特征；本方案来自**可控实验对照**，且终点设为占位答案水平而非零 |
| Whose Effect Is It? | arXiv 2611.05033 | 一阶下正交分量效应之和等于整体；目标函数会夸大学得子空间 | 子空间效应的解释限制 | 本方案的 $\Pi$ 由**最小二乘拟合控制组**得到，**不含"奖励更大效应"的目标**，因此不落入该文批评的失效模式——这是主动规避而非冲突 |
| Inference Time Causal Probing (HDMI) | arXiv 2605.07631 | 区分因果属性 $Z_c$ 与环境/冗余属性 $Z_e$；单 token margin 目标 $\mathcal{L}(x)=\phi(x)_\tau-\phi(x)_\sigma$ 梯度上升 | 因果/环境属性二分 | HDMI 在**推理时**对隐藏状态做梯度上升，无参数更新；本方案做训练时参数内化，且属性划分由对照实验而非学习得到 |

**查新裁决**：`PROCEED`。

**理由**：SWEET 与 CRISP 都做"对比选择 + 抑制"，但都不做混杂分解；本方案的 5 条主张中第 1、3、4 条无任何近邻覆盖。依据 NOVELTY VERDICT LIMITS，拥挤但有明确 delta 判 PROCEED。

**证据状态**：SWEET (2611.10974)、SSPU、HDMI (2605.07631) 的方法细节来自检索摘要，**正文未通读**，标 `PENDING`。CRISP 的 ACL 2026 卷号页码来自检索返回，仍须核对官方 anthology，标 `PENDING`。`REVIEW_UNAVAILABLE`。

## 9. 五维评分依据

| 维度 | 分 | 依据 |
|---|---|---|
| Higher | 7 | 若 $R$ 有内容则选择性抑制应优于整体操作；但 §6 承认的"读出-输出脱节"缺口是实质风险，故不给 8。mechanism-based，尚未实验确认 |
| Faster | 7 | 需额外 3 倍前向做控制组（一次性）；训练本身是 LoRA，相对**全参数基线**仍快 |
| Stronger | 7 | $\mathcal{L}_{\text{ctrl}}$ 的内生防塌缩是结构性优势；EI 未测 |
| Cheaper | 9 | §7.1 零训练步、$0.4$ GPU·h，且**无论结果如何都有科学产出** |
| Broader | 8 | 方差分解流程与具体遗忘损失解耦，可作为**前置诊断模块**供 CF3-v2-01/02/03 复用 |

$$
\text{Mean}=\frac{7+7+7+9+8}{5}=7.6 .
$$

**归因纪律**：Broader 的 8 分来自"可复用为诊断模块"，这是流程性贡献而非性能贡献，不得与 Higher 重复计分。

**致命缺陷审查**：
- F1→否（混杂分解无近邻）。
- F3→否。
- F6 不可验证主张→否（$\rho$ 可直接测量）。
- F9 解决方案找问题→**检查**：本方案源于旧版的真实失败诊断，有明确问题来源，否。
- F10→否。
- **data-refuted 复核**：旧版 DIAGNOSTIC_KILL 否证的是"ΔA 作为要沿着的方向"。本方案把 $\Delta$ 用作**方差分解的因变量**与**子空间来源**，且终点非零——这是记忆中明确记录的"未被否证的用法"。**不触发 data-refuted CRITICAL。** 但本方案必须在论文中**引用该失败作为动机**，不得隐瞒。

**无 CRITICAL；一个 MAJOR：读出-输出脱节风险**，已由 F-B 与 Higher 的 7 分反映。

**最终裁决**：`Strong Accept`。

**必要修订**：(i) 先跑 §7.1，$\rho$ 不达标则转为负面结果论文；(ii) 论文中必须明确"已扣除三类已知混杂"而非"纯事实分量"；(iii) 必须同时报告输出 margin，不得只报投影读出。

## 10. 等条件比较实验设计（本轮只设计，不执行）

统一条件：同 base checkpoint、同主配对集、同训练预算、$\ge 3$ 种子、可训练参数量匹配。

| 臂 | 设置 | 回答的问题 |
|---|---|---|
| **A0 直接新事实微调** | 仅 $\mathcal{L}_{\text{cf}}$，LoRA 匹配 | 是否优于最简基线 |
| **A1 移除激活差异处理模块** | 去掉 $\mathcal{L}_{\text{sel}}+\mathcal{L}_{\text{ctrl}}$ | 隔离分解-抑制模块的贡献 |
| **A1b 不做分解** | $\Pi=I$（直接用 $\Delta_{\text{main}}$ 的主成分，等价于 SWEET 式路线） | **隔离"方差分解"本身的贡献——本方案最关键的对照臂** |
| **A2 打乱正反事实配对** | $a_{\mathrm{cf}}$ 随机替换 | 收益是否来自真实配对 |
| **A3 等强度随机信号** | $v^{(\ell)}_j$ 换成随机正交方向，范数匹配 | 收益是否来自方向内容 |
| **A4 简单激活基准** | 抑制终点改为 $0$（而非占位答案水平） | 隔离"非零终点"设计的贡献 |

统一报告：$\rho^{(\ell)}$、probe AUC、沿 $v$ 的因果修补效应、$p(a_{\mathrm{cf}})$、输出 margin、retain KL、$\mathcal{L}_{\text{ctrl}}$ 值、生成退化率、EI、MIA AUC。
