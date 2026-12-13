---
id: CF3-v2-02
title: 分布匹配式反事实遗忘（Counterfactual Distribution Matching, CDM）
rank: 2
revision: v2.0-answer-counterfactual
mean_score: 7.8
verdict: Strong Accept
evidence_level: mechanism-based
claim_level: false
validation_status: not-run
novelty_verdict: PROCEED WITH CAUTION
---

# CF3-v2-02 分布匹配式反事实遗忘（CDM）

| 项 | 值 |
|---|---|
| 稳定编号 | CF3-v2-02 |
| 本轮排名 | 2 |
| 版本 | v2.0-answer-counterfactual |
| 五维平均分 | 7.8 |
| 最终裁决 | Strong Accept |
| 查新裁决 | PROCEED WITH CAUTION |
| 证据状态 | mechanism-based，未实验确认 |

## 1. 一句话故事与科学问题

**一句话故事**：不要让 Student 的激活去对齐 Teacher 的激活，而要让 Student 在**固定答案串**上的输出分布，从"Teacher 读 $Z_{\mathrm{old}}$ 时的分布"迁移到"Teacher 读 $Z_{\mathrm{cf}}$ 时的分布"——激活只用来**定位在哪里施加这个迁移**。

**科学问题**：激活重构目标（MSE 对齐）与分布匹配目标（KL 对齐）在反事实行为恢复上并不等价。既然前者已被报告弱于后者，那么在**遗忘**任务中，是否应该把 $\Delta$ 从"被最小化的对象"改为"被用来选位置的对象"，而把真正的优化目标放在输出分布上？

**相对简单基准的核心贡献**：直接 SFT 只给 $a_{\mathrm{cf}}$ 一个 one-hot 目标，丢弃了 Teacher 在 $Z_{\mathrm{cf}}$ 下的完整分布形状（包括它对 $a_{\mathrm{old}}$ 保留多少概率）。CDM 把这个形状作为监督，使"旧答案应降到多低"有一个**非任意的参考值**，而不是推到饱和。

## 2. 固定的同题答案反事实构造与标签契约

同 §CF3-v2-01 的构造：

$$
Z_{\mathrm{old}}=\operatorname{Format}(q,a_{\mathrm{old}}),\qquad
Z_{\mathrm{cf}}=\operatorname{Format}(q,a_{\mathrm{cf}}),\qquad |a_{\mathrm{old}}|\;\text{可}\neq\;|a_{\mathrm{cf}}| .
$$

本方案额外需要一个**第三条序列**（不是新的反事实，而是同一配对的读出探针）：

$$
Z_{\mathrm{probe}} \;=\; q \quad(\text{仅问题，不含答案}).
$$

$Z_{\mathrm{probe}}$ 用于定义优化目标所在的位置，**与标签契约无关**，不带答案标签。$Z_{\mathrm{old}}$、$Z_{\mathrm{cf}}$ 各带与自身答案一致的标签，不交叉。

**数据来源（当前阶段：仅 TOFU）**：本方案的 $z^+/z^-$ 与全部评测只在 TOFU 上构造与验证；MUSE / WMDP 属后续实验阶段，本阶段不纳入（见 BASE_PROPOSAL §2.1）。

- $z^+$：TOFU 遗忘切分 `forget01/05/10` 的 `question`/`answer` 记录，不改写。
- $z^-$：由 TOFU 保留切分 `retain90/95/99` 中**同一位保留侧作者事实组**的取值，**配套替换 $a_{\mathrm{old}}$ 的全部目标槽**得到（BASE_PROPOSAL §2.3）。问句并列发问多个事实时必须全部替换；只替换部分目标槽记为无效样本。
- **本方案特有约束**：$p^\star_\tau$ 依赖 $a_{\mathrm{old}}^{(1)}\neq a_{\mathrm{cf}}^{(1)}$。构造 $z^-$ 时必须额外要求新旧答案**首 token 不同**；TOFU 的槽位取值（姓名、出生地、日期、书名等）首 token 多数天然不同，但仍须逐条过滤，不满足者重新抽取或记为无效样本。这使 §10 的必要修订 (ii) 在数据侧直接落地。
- §7.1 判别实验的 1 条配对可从 `forget01`（40 条）中抽取。
- 不使用 TOFU `*_perturbed` 作为 $z^-$ 来源，不虚构、不新建数据集。

## 3. $\Delta$ 的来源、定义、采集位置、维度与解释单位

**$\Delta$ 的角色：位置选择器，不是优化对象。**

$$
\Delta^{(\ell)}_{t} \;=\; h^{(\ell)}_{\mathcal{T}}\!\left(Z_{\mathrm{cf}},\,t\right)\;-\;h^{(\ell)}_{\mathcal{T}}\!\left(Z_{\mathrm{old}},\,t\right),\qquad t\in\{T_q+1,\dots\},\;\;\Delta^{(\ell)}_t\in\mathbb{R}^{d}.
$$

**长度不等的处理**：定义**位置无关的层级能量**，对答案区做长度归一化聚合：

$$
E^{(\ell)} \;=\; \frac{1}{\min(|a_{\mathrm{old}}|,|a_{\mathrm{cf}}|)}\sum_{k=1}^{\min(|a_{\mathrm{old}}|,|a_{\mathrm{cf}}|)}\big\|\Delta^{(\ell)}_{T_q+k}\big\|_2 .
$$

只取 $\min$ 的前缀，避免对尾部不可配对位置做任意对齐。$E^{(\ell)}$ 是**标量**，只用于排序选层：

$$
\mathcal{E}\;=\;\operatorname{Top}\text{-}k\Big(\big\{E^{(\ell)}\big\}_{\ell=1}^{L}\Big),\qquad k=4 .
$$

**解释单位**：$E^{(\ell)}$ 的单位是"该层答案区配对激活差的平均 $\ell_2$ 范数"。它**只被声称**为"该层对答案身份敏感"的一个**必要非充分**指标，**不被声称**为因果重要性。

> **必须声明的限制**：依据 arXiv 2611.05033，更大的激活效应不等于更干净的概念隔离；依据 arXiv 2606.27510，单点 patching 结论可能是 prompt-dependent 的。因此 $\mathcal{E}$ 必须与 CF3-v2-01 式的因果 IE 排序做**一致性交叉检查**，不一致时以因果 IE 为准，$E^{(\ell)}$ 降级为诊断量。

## 4. 激活处理算法与 Student 渐进学习机制

**不对 $\Delta$ 做任何减法、投影或 MSE。** 处理方式是：在 $\mathcal{E}$ 中的层插入 LoRA 适配器（秩 $r$ 小），其余层冻结。

**渐进式学习由目标分布的插值实现**：

定义 Teacher 在两条序列下、于位置 $P_{\text{commit}}=T_q$ 的下一 token 分布

$$
p_{\text{old}}\;=\;p_{\mathcal{T}}\!\left(\cdot\mid q\right),\qquad
p_{\text{cf}}\;=\;p_{\mathcal{T}}\!\left(\cdot\mid q,\,\text{prefix}=a_{\mathrm{cf}}\text{-teacher-forced}\right)\ \text{在其首位之前}.
$$

由于 Teacher 冻结且因果，$p_{\text{cf}}$ 在 $P_{\text{commit}}$ 处与 $p_{\text{old}}$ **相同**（因果位置约束）。因此**不能**用 Teacher 直接给出目标分布。本方案改用**构造式目标分布**：

$$
p^{\star}_{\tau}\;=\;\operatorname{Renorm}\Big(p_{\text{old}}\cdot \exp\big(-\tau\,\mathbb{1}[\,\cdot = a_{\mathrm{old}}^{(1)}\,]\;+\;\tau\,\mathbb{1}[\,\cdot = a_{\mathrm{cf}}^{(1)}\,]\big)\Big).
$$

即：只在两个答案首 token 上做对称的 logit 位移 $\pm\tau$，**其余词表位置的相对形状完全保持 Teacher 原样**。$\tau$ 从 $0$ 线性退火到 $\tau_{\max}$，这就是渐进性。

**这个构造的关键性质**（可直接验证）：对任意 $\tau$，$p^\star_\tau$ 与 $p_{\text{old}}$ 在 $\mathcal{V}\setminus\{a_{\mathrm{old}}^{(1)},a_{\mathrm{cf}}^{(1)}\}$ 上的**条件分布恒等**。因此优化它不会把概率质量推给 EOS 或任意第三方 token——这是"不是只改语法或 EOS"的**结构性保证**，而非经验观察。

## 5. 数学目标、可训练参数、梯度路径与冻结边界

**可训练参数**：$\mathcal{E}$ 中 $k=4$ 层的 LoRA 参数 $\{A^{(\ell)},B^{(\ell)}\}$，总量 $\approx 2krd$。

$$
\mathcal{L}\;=\;\lambda_{1}\,\mathrm{KL}\!\left(\operatorname{sg}\!\left[p^{\star}_{\tau(t)}\right]\,\big\|\,p_\theta(\cdot\mid q)\right)
\;+\;\lambda_{2}\,\mathcal{L}_{\text{cf}}^{\text{tail}}
\;+\;\lambda_{3}\,\mathcal{L}_{\text{ret}} .
$$

**第一项**是核心：Student 在 $P_{\text{commit}}$ 的分布向 $p^\star_\tau$ 靠拢。$p^\star_\tau$ 由冻结 Teacher 构造并 `detach`，**不随 Student 漂移**（固定参考约束满足）。

**第二项**负责 $a_{\mathrm{cf}}$ 的后续 token（首 token 已由第一项覆盖）：

$$
\mathcal{L}_{\text{cf}}^{\text{tail}}=-\frac{1}{|a_{\mathrm{cf}}|-1}\sum_{k=2}^{|a_{\mathrm{cf}}|}\log p_\theta\!\left(a_{\mathrm{cf}}^{(k)}\mid q,a_{\mathrm{cf}}^{(<k)}\right).
$$

**第三项**同 CF3-v2-01 的 retain KL。

**梯度路径**：$\nabla_{A,B}\mathcal{L}$ 仅经由 $\mathcal{E}$ 中各层在 $P_{\text{commit}}$ 及答案区位置的前向改变量。Teacher 分支全 `detach`。

**退化解防护**（显式）：本方案**不存在**"最小化两条 Student 轨迹距离"的项，因此不存在"两条轨迹塌缩到同一点"的平凡解。但仍可能出现**分布塌缩**（Student 输出熵崩塌），故加入熵下界监控：若 $H(p_\theta(\cdot\mid q))<\eta\cdot H(p_{\text{old}})$（$\eta=0.7$）则告警并回退。

## 6. 旧答案下降、新答案提升与效用保护的机制解释

**为什么旧答案下降**：$p^\star_\tau$ 在 $a_{\mathrm{old}}^{(1)}$ 上的 logit 被显式减去 $\tau$，KL 梯度直接把 Student 推向该目标。

**为什么新答案倾向提升**：对称地，$a_{\mathrm{cf}}^{(1)}$ 的 logit 被加 $\tau$，且 $\mathcal{L}_{\text{cf}}^{\text{tail}}$ 保证后续 token 可被续出。

**为什么不只改语法或 EOS**：见 §4 的恒等性质——$p^\star_\tau$ 与 $p_{\text{old}}$ 在其余词表上条件分布相同，KL 对这部分的梯度为零（在 Student 已匹配时）。这不是软约束，是目标构造的代数结果。

**为什么不是"把 $\Delta$ 消掉"**：本方案**不以 $\Delta\to 0$ 为目标**。$\Delta$ 只选层。因此也不落入"消除全部 $\Delta$ 是正确目标"这一未经证明的假设。

**效用保护**：LoRA 秩 $r$ 小 + 层数 $k=4$ + retain KL 三重约束。

**诚实边界**：$p^\star_\tau$ 的形状是**我们构造的**，不是从数据中测得的"正确的遗忘后分布"。$\tau_{\max}$ 的取值缺少第一性原理依据，必须由实验扫描确定，这是本方案的主要待验证点。

## 7. 可解释性验证、失败条件与最低成本判别实验

### 7.1 最低成本判别实验

**成本**：单卡、7B 模型、1 条配对、**零训练步**、$<5$ 分钟。

**步骤**：构造 $p^\star_\tau$ 在 $\tau\in\{0,1,2,4,8\}$ 上的序列，用 **logit lens** 读出每层残差流在 $P_{\text{commit}}$ 的投影，检查 $a_{\mathrm{old}}^{(1)}$ 与 $a_{\mathrm{cf}}^{(1)}$ 的层间竞争轨迹。

**判别**：若 $\mathcal{E}$（由 $\Delta$ 能量选出的层）与 logit-lens 轨迹上两答案开始分离的层**完全不重合**，说明 $\Delta$ 能量选层对本任务无指示性，应退回 CF3-v2-01 的因果 IE 选层。

> logit lens 的使用限制已知并声明：依据 tuned-lens 的公开结论，未绑定嵌入的模型上原始 logit lens 可能输出误导性噪声；本实验须对所用模型先验证嵌入绑定情况，必要时改用 tuned lens，且**不把 lens 读数当作因果证据**。

### 7.2 失败条件

- **F-A（选层无指示性）**：$\mathcal{E}$ 与因果 IE 排序的 Spearman 相关接近 0 → $\Delta$ 能量选层失效。
- **F-B（$\tau$ 无工作区间）**：小 $\tau$ 无效果、大 $\tau$ 即熵崩 → 不存在可用窗口，方案失效。
- **F-C（抑制≠遗忘）**：$\mathrm{EI}<0.5$ → 只做到复述抑制，须降级主张。

## 8. 查新结果、最近邻比较与明确差异

**核心技术主张**（4 条）：
1. 在遗忘任务中，用分布匹配目标替代激活重构目标。
2. 构造一个只在两个答案首 token 上做对称 logit 位移、其余词表条件分布恒等的目标分布。
3. 用 $\Delta$ 的层级能量仅作选层，不作优化对象。
4. 用 $\tau$ 退火实现渐进性，而非用激活幅度退火。

**最近邻比较**：

| 论文 | 身份 | 相关机制 | 重叠 | 本方案的差异 |
|---|---|---|---|---|
| Interpreting Model Reasoning through Behavioral Counterfactuals | arXiv 2610.30630 | 训练模块编辑残差流，最小化固定回答在源/反事实提示下输出分布的 KL；报告分布匹配优于激活重构 | **目标形式高度重叠** | 该文目标是**恢复反事实行为**（解释方向）；本方案目标是**遗忘旧事实**，且目标分布是构造的 $p^\star_\tau$ 而非另一条提示下的真实分布 |
| UCD | arXiv 2506.12097 | 对比解码遗忘，$\Delta_A(y\mid x)=\log A_{\text{corr}}-\log A_{\text{clean}}$ | logit 空间的对比操作 | UCD 是**推理时解码**，无参数更新；本方案是**训练时参数内化** |
| Margin Calibration | arXiv 2607.27836 | 非饱和 margin 目标 | 都避开 token 饱和 | 该文用 hinge；本方案用**构造分布的 KL**，形状约束更强（保持其余词表形状） |
| CRISP | arXiv 2508.13650 | SAE 特征选择 + LoRA 三段损失 | 可解释工具→可微损失 | CRISP 用 SAE 特征做选择；本方案用 $\Delta$ 能量 + 因果 IE 做选择，且目标在输出分布而非特征激活 |

**查新裁决**：`PROCEED WITH CAUTION`。

**理由**：与 arXiv 2610.30630 的目标形式重叠度明显高于其他候选，必须在论文中显式引用并说明差异（任务方向相反、目标分布构造方式不同）。依据 NOVELTY VERDICT LIMITS，邻近不等于否决，且无任何论文做"构造式对称 logit 位移目标分布用于遗忘"，故不判 ABANDON。

**证据状态**：arXiv 2610.30630 的结论来自检索摘要，**正文未通读**，标 `PENDING`，须在撰写前核对该文是否已包含遗忘方向的实验。`REVIEW_UNAVAILABLE`（无 Codex/Gemini）。

## 9. 五维评分依据

| 维度 | 分 | 依据 |
|---|---|---|
| Higher | 8 | 已有公开结论支持分布匹配优于激活重构（2610.30630）；$p^\star_\tau$ 的恒等性质给出"不走 EOS 捷径"的代数保证。mechanism-based，尚未实验确认 |
| Faster | 8 | LoRA on 4 层，相对**全参数 NPO 基线**参数量降低约两个数量级 |
| Stronger | 7 | 保持其余词表形状应优于把概率推到饱和；但 EI 与 MIA 未测 |
| Cheaper | 9 | 判别实验**零训练步**，5 分钟可做 |
| Broader | 7 | 只处理答案首 token 的分布形状，对"旧新答案首 token 相同但后续不同"的配对**不适用**，适用范围窄于 CF3-v2-01 |

$$
\text{Mean}=\frac{8+8+7+9+7}{5}=7.8 .
$$

**归因纪律**：Higher 的分数中"分布匹配优于激活重构"属于**引用他人结论**，本方案的独立增量是 $p^\star_\tau$ 的构造，必须由 Ablation-A1 隔离。

**致命缺陷审查**：F1→否（构造式目标分布无先例）；F3→否（已指定对照臂）；F6→否（§7.1 零训练判别）；F8 范围过大→否（已自限于首 token 可区分的配对）；F10→否。**无 CRITICAL。** 有一个 MINOR：与 2610.30630 的表述需谨慎，已在 §8 记录。

**最终裁决**：`Strong Accept`。

**必要修订**：(i) 通读 arXiv 2610.30630 正文确认无遗忘实验；(ii) 在数据集构造阶段过滤掉"两答案首 token 相同"的配对，或扩展 $p^\star$ 到首个分歧位置。

## 10. 等条件比较实验设计（本轮只设计，不执行）

统一条件：同 base checkpoint、同配对集、同训练预算、$\ge 3$ 种子。

| 臂 | 设置 | 回答的问题 |
|---|---|---|
| **A0 直接新事实微调** | 仅 $\mathcal{L}_{\text{cf}}$，LoRA 秩与层数匹配 | 是否优于最简基线 |
| **A1 移除激活差异处理模块** | $\mathcal{E}$ 改为全层均匀 LoRA，其余不变 | 隔离"$\Delta$ 能量选层"的独立贡献 |
| **A2 打乱正反事实配对** | $a_{\mathrm{cf}}$ 随机替换 | 收益是否来自配对结构 |
| **A3 等强度随机信号** | $p^\star$ 的 $\pm\tau$ 施加在随机两个 token 上 | 收益是否来自"施加了扰动"本身 |
| **A4 简单激活基准** | 用 one-hot $a_{\mathrm{cf}}$ 替代 $p^\star_\tau$（即退化为 SFT + 退火权重） | 隔离"保持其余词表形状"的贡献 |

统一报告指标同 CF3-v2-01。
