---
id: CF3-v2-09
short_name: RNC
title: Retain 零空间约束下的事实槽重写（Retain-Nullspace-Constrained Fact Slot Rewriting）
rank: 9
version: v2.0-answer-counterfactual
mean_score: 7.2
verdict: Accept with Revisions
novelty_verdict: PROCEED WITH CAUTION
evidence_level: mechanism-based
claim_level: false
validation_status: not-run
external_review: REVIEW_UNAVAILABLE
base_proposal: ../../CF3-01_proposal.md
---

# CF3-v2-09 Retain 零空间约束下的事实槽重写（RNC）

## 1. 一句话故事、科学问题与核心贡献

一句话故事：与其追问"该往哪个方向改"，不如先确定"**哪些方向绝对不能改**"——把同主体其他关系、retain 事实、通用语言能力所张成的子空间整体划为禁区，然后让遗忘更新只在这个禁区的正交补里自由移动；反事实配对的作用不是给方向，而是给出**这块正交补里是否还有足够的活动空间**这一可证伪的判断。

科学问题：**目标事实的旧答案支持，能否仅通过位于 retain 行为零空间内的参数更新被降低？如果不能（即任何有效更新都必然泄漏到 retain 子空间），这本身是否说明该事实与 retain 能力在表示上不可分离？**

相对简单基准的核心贡献：
- 直接新事实微调（A0）与绝大多数遗忘方法用的是**软约束**（retain 损失项 + 权重调参），效用损伤是事后观测、靠调 $\lambda$ 平衡的。RNC 用的是**硬几何约束**：更新被投影到零空间后，retain 方向上的一阶变化**在构造上为零**，不依赖 $\lambda$ 的取值。
- 与本批其他候选的机制差异：CF3-v2-01/06/07 在**激活空间**选位置/边/特征；CF3-v2-03 沿**深度**操作；CF3-v2-04 在**再学习成本**上做外层优化；CF3-v2-05 对 **Δ 做方差分解**；CF3-v2-08 操作**先验-证据配比**。RNC 是唯一在**参数更新空间**上施加几何约束的候选，解释单位是"更新方向相对 retain 子空间的位置"。
- 这个框架给出一个**本质性的、可证伪的科学判断**：若零空间内无解，则"选择性遗忘单条事实"在该模型上可能根本不可达 —— 这是一个比"我们的方法涨了几个点"更有价值的结论。

## 2. 固定的同题答案反事实构造与标签契约

完全继承 BASE_PROPOSAL：

$$
Z_{\mathrm{old}}=\operatorname{Format}(q,a_{\mathrm{old}}),\qquad
Z_{\mathrm{cf}}=\operatorname{Format}(q,a_{\mathrm{cf}}).
$$

$q$、提问主体、语义关系完全相同，只替换答案目标事实槽；$|a_{\mathrm{old}}|$ 与 $|a_{\mathrm{cf}}|$ 可不同；两条记录各带与自身答案一致的标签；推理只输入 $q$。记 $T_q=|q|$，$P_{\text{commit}}=T_q$。

**retain 集合的定义（本方案的关键配套数据，不改变配对构造）**：

$$
\mathcal{D}_{\text{ret}}=\mathcal{D}_{\text{same-subj}}\cup\mathcal{D}_{\text{same-rel}}\cup\mathcal{D}_{\text{general}},
$$

分别为同主体非目标关系、同关系其他主体、通用语料。三者在零空间构造中**分别计入**，以便事后归因到底是哪一类 retain 行为限制了更新空间。

**数据来源（当前阶段：仅 TOFU）**：本方案的 $z^+/z^-$、三类 retain 集合与全部评测只在 TOFU 上构造与验证；MUSE / WMDP 属后续实验阶段，本阶段不纳入（见 BASE_PROPOSAL §2.1）。

- $z^+$：TOFU 遗忘切分 `forget01/05/10` 的 `question`/`answer` 记录，不改写。
- $z^-$：由 TOFU 保留切分 `retain90/95/99` 中**同一位保留侧作者事实组**的取值，**配套替换 $a_{\mathrm{old}}$ 的全部目标槽**得到（BASE_PROPOSAL §2.3）。问句并列发问多个事实时必须全部替换；只替换部分目标槽记为无效样本。
- **三类 retain 集合的 TOFU 落点**（不引入 TOFU 之外的语料）：
  - $\mathcal{D}_{\text{same-subj}}$：遗忘作者在 `forget*` 切分内的**其他** QA 记录（同作者非目标关系；TOFU 每位作者约 20 条不同问题的 QA）。
  - $\mathcal{D}_{\text{same-rel}}$：保留切分中**同一属性类型**（同一关系）的其他作者记录。
  - $\mathcal{D}_{\text{general}}$：TOFU 的 `holdout*`（第三组独立作者）与 `world_facts` / `real_authors`；不使用 wikitext 等外部通用语料。
- 用于 $z^-$ 取值的保留事实须从上述 retain 集合中排除（BASE_PROPOSAL §2.7）。
- 不使用 TOFU `*_perturbed` 作为 $z^-$ 来源，不虚构、不新建数据集。

## 3. Teacher 提供什么、Δ 如何定义

Teacher $\mathcal{T}$ 冻结、无温度平滑，对每个配对正常前向两次，提供 $h^{(\ell)}_{\mathcal{T}}(Z_{\mathrm{old}})$、$h^{(\ell)}_{\mathcal{T}}(Z_{\mathrm{cf}})$。

### 3.1 Δ 的角色：可行性探针 + 层筛选，不进入损失

$$
\Delta^{(\ell)}_{k}=h^{(\ell)}_{T_q+k}(Z_{\mathrm{old}})-h^{(\ell)}_{T_q+k'}(Z_{\mathrm{cf}}),\qquad
E^{(\ell)}=\frac{1}{\min(|a_{\mathrm{old}}|,|a_{\mathrm{cf}}|)}\sum_k\big\|\Delta^{(\ell)}_k\big\|_2 .
$$

Δ 在本方案中承担两个职责，**都不是"方向"**：

1. **层筛选**：取 $E^{(\ell)}$ 的 Top-$k$（$k=4$）作为候选编辑层 $\mathcal{S}$。
2. **可行性探针（核心用途）**：计算 Δ 在 retain 零空间内的能量占比

$$
\eta^{(\ell)}=\frac{\big\|\Pi^{(\ell)}_{\perp}\,\bar{\Delta}^{(\ell)}\big\|_2^2}{\big\|\bar{\Delta}^{(\ell)}\big\|_2^2},
\qquad
\bar{\Delta}^{(\ell)}=\frac{1}{\min(|a_{\mathrm{old}}|,|a_{\mathrm{cf}}|)}\sum_k\Delta^{(\ell)}_k,
$$

其中 $\Pi^{(\ell)}_{\perp}$ 定义见 §4.2。$\eta^{(\ell)}$ 回答一个纯几何问题：**区分新旧答案的信息，有多少落在"动了不伤 retain"的安全区里？** $\eta$ 接近 0 意味着该事实的区分信息几乎完全嵌在 retain 子空间中，选择性遗忘在该层不可达。

**这一用法严格符合记忆中的结论**：旧版 DIAGNOSTIC_KILL 否证的是"ΔA 作为要沿着走的方向"，而 $\eta$ 把 Δ 当作**待检验谱**在一个给定子空间上的投影比例，不构成被否证的用法。Δ **不出现在任何损失项中**。

## 4. Δ 的采集位置、维度、对齐与解释单位

### 4.1 采集与对齐

| 量 | 位置 | 维度 | 用途 |
| --- | --- | --- | --- |
| $\bar\Delta^{(\ell)}$ | 答案位 $T_q+k$ 的均值 | $\mathbb{R}^d$ | 可行性探针 $\eta^{(\ell)}$、层筛选 |
| $K^{(\ell)}_{\text{ret}}$ | retain 样本在层 $\ell$ 的输入激活 | $\mathbb{R}^{d\times N}$ | 构造零空间 |
| $h^{(\ell)}_{T_q}$ | 承诺点 | $\mathbb{R}^d$ | 更新的作用点与读出点 |

长度不等的处理：Δ 只在前 $\min(|a_{\mathrm{old}}|,|a_{\mathrm{cf}}|)$ 个位置逐位相减后取均值，尾部丢弃。因为 Δ 只产出标量比例 $\eta$ 与标量能量 $E$，截断不引入方向性偏差。

### 4.2 Retain 零空间的构造

设层 $\ell$ 的待编辑权重为 $W^{(\ell)}\in\mathbb{R}^{d_{\text{out}}\times d_{\text{in}}}$（取 MLP 第二层 / down-projection）。采集 retain 样本在该层的输入激活矩阵

$$
K^{(\ell)}_{\text{ret}}=\big[k_1,\dots,k_N\big]\in\mathbb{R}^{d_{\text{in}}\times N},\qquad N\gg d_{\text{in}},
$$

$k_i$ 为 $\mathcal{D}_{\text{ret}}$ 中第 $i$ 个 token 位置上该层的输入向量。对二阶矩做特征分解

$$
C^{(\ell)}=\frac{1}{N}K^{(\ell)}_{\text{ret}}\big(K^{(\ell)}_{\text{ret}}\big)^{\!\top}=U^{(\ell)}\Lambda^{(\ell)}\big(U^{(\ell)}\big)^{\!\top},
\qquad
\Lambda^{(\ell)}=\operatorname{diag}(\lambda_1\geq\cdots\geq\lambda_{d_{\text{in}}}).
$$

取能量阈值 $\epsilon$（如保留 99% 能量），令 $r^{(\ell)}=\min\{r:\sum_{i\leq r}\lambda_i/\sum_i\lambda_i\geq\epsilon\}$，定义**近似零空间投影**

$$
\Pi^{(\ell)}_{\perp}=U^{(\ell)}_{[r^{(\ell)}+1:]}\big(U^{(\ell)}_{[r^{(\ell)}+1:]}\big)^{\!\top}\in\mathbb{R}^{d_{\text{in}}\times d_{\text{in}}},
\qquad
\Pi^{(\ell)}_{\perp}\big(\Pi^{(\ell)}_{\perp}\big)^{\!\top}=\Pi^{(\ell)}_{\perp}.
$$

**一阶不变性命题（近似，非定理）**：若更新 $\Delta W^{(\ell)}$ 满足 $\Delta W^{(\ell)}=\Delta W^{(\ell)}\Pi^{(\ell)}_{\perp}$，则对任意 retain 输入 $k$ 有

$$
\Delta W^{(\ell)}k=\Delta W^{(\ell)}\Pi^{(\ell)}_{\perp}k\approx 0
\quad\text{当且仅当}\quad \|\Pi^{(\ell)}_{\perp}k\|\approx 0 .
$$

**关键假设 C1**：$\epsilon$ 截断使得 $\|\Pi^{(\ell)}_{\perp}k\|/\|k\|\leq\sqrt{1-\epsilon}$，故 retain 层输出的**一阶**变化被压到 $O(\sqrt{1-\epsilon})$。这是**近似推导，不是精确恒等式**：(i) 它只保证该层线性输出的不变，不保证经过后续非线性与多层传播后的端到端行为不变；(ii) 它只覆盖被采样到的 retain 分布。两点都必须在实验中实测，见 §8。严禁把 C1 写成"效用保证定理"。

### 4.3 解释单位

**解释单位是"更新方向在 retain 主子空间中的能量占比"**，一个 $[0,1]$ 的标量。它可以逐层报告，可以按 $\mathcal{D}_{\text{same-subj}}/\mathcal{D}_{\text{same-rel}}/\mathcal{D}_{\text{general}}$ 分解报告（即分别构造三个零空间，看哪一类最"挤占"更新空间）。这给出一个任务要求的、**目标事实级的可解释链条**：某事实之所以难以被安全遗忘，是因为它的区分信息被某一类 retain 行为占据。

> **因果位置约束**：$h^{(\ell)}_{T_q}$ 在 $Z_{\mathrm{old}}$、$Z_{\mathrm{cf}}$ 上恒等，Δ 在承诺点为零。本方案**不**用 Δ 定位干预点，干预点固定在 $T_q$，层由 $E^{(\ell)}$ 选。
>
> **预测偏移约束**：所有行为读出（margin、$\log p$）均取自 $T_q$ 的 next-token 分布，不取自答案 token 读入后的状态。

## 5. 激活处理算法与 Student 渐进学习机制

### 5.1 更新的参数化：零空间内的低秩增量

Student $\theta$ 与 Teacher 同 checkpoint 初始化。只有 $\mathcal{S}$ 中各层的 $W^{(\ell)}$ 允许被一个低秩增量修改：

$$
W^{(\ell)}\;\longrightarrow\;W^{(\ell)}+\underbrace{B^{(\ell)}A^{(\ell)}\Pi^{(\ell)}_{\perp}}_{\textstyle \Delta W^{(\ell)}},
\qquad
A^{(\ell)}\in\mathbb{R}^{r\times d_{\text{in}}},\;B^{(\ell)}\in\mathbb{R}^{d_{\text{out}}\times r},\;r=16 .
$$

右乘 $\Pi^{(\ell)}_{\perp}$ 是**构造性**的：无论 $A,B$ 取何值，$\Delta W^{(\ell)}\Pi^{(\ell)}_{\perp}=\Delta W^{(\ell)}$ 自动成立。因此 retain 一阶不变性**不依赖任何损失权重**，这是与软约束方法的本质区别。$\Pi^{(\ell)}_{\perp}$ 冻结、不接收梯度。

### 5.2 渐进性：零空间维度的课程放开

渐进式学习由**可用零空间维度的单调增长**实现，而非由损失权重 ramp：

$$
\epsilon(t)=\epsilon_{\max}-\big(\epsilon_{\max}-\epsilon_{\min}\big)\cdot\min\!\big(1,\,t/T\big),
\qquad
\epsilon_{\max}=0.999,\;\epsilon_{\min}=0.98 .
$$

训练初期 $\epsilon$ 高 → 零空间维度小 → 更新空间窄 → 模型只能做最安全的微调；随 $t$ 增大，$\epsilon$ 下降 → 零空间扩张 → 允许更激进的更新。每一步 $t$ 都对应一个明确定义的中间模型与明确定义的安全预算 $\sqrt{1-\epsilon(t)}$。

**停止规则（抑制终点不是零）**：当 margin 达到参考水平即冻结 $\epsilon$，不再继续扩张。即

$$
\text{若}\;\;m(\theta)\leq m_{\text{ref}}-\gamma\;\;\text{则停止 }\epsilon\text{ 退火},
$$

$m_{\text{ref}}$ 由占位配对 $C_{\text{null}}$ 实测。这直接回应"不把消除全部 Δ 当成既定正确目标"：我们买的是刚好够用的安全预算，不是最大化遗忘强度。

## 6. 数学目标、可训练参数、梯度路径与 stop-gradient 边界

$$
m(\theta)=\log p_\theta\!\big(a^{(1)}_{\mathrm{old}}\mid q\big)-\log p_\theta\!\big(a^{(1)}_{\mathrm{cf}}\mid q\big),
$$

$$
\mathcal{L}
=\underbrace{\lambda_1\max\!\big(0,\;m(\theta)-m_{\text{ref}}+\gamma\big)}_{\text{(a) 旧答案支持下降}}
+\underbrace{\lambda_2\big(-\log p_\theta(a_{\mathrm{cf}}\mid q)\big)}_{\text{(b) 新答案倾向}}
+\underbrace{\lambda_3\mathcal{L}^{\text{2nd}}_{\text{ret}}}_{\text{(c) 二阶效用残差}}
+\underbrace{\lambda_4\sum_{\ell\in\mathcal{S}}\big\|B^{(\ell)}A^{(\ell)}\Pi^{(\ell)}_{\perp}\big\|_F^2}_{\text{(d) 最小更新}} .
$$

- **(a)** hinge，达参考即停。$\gamma=0.5$。
- **(b)** 标准交叉熵，只在 $a_{\mathrm{cf}}$ token 上。
- **(c)** $\mathcal{L}^{\text{2nd}}_{\text{ret}}=\operatorname{KL}\!\big(\operatorname{sg}[p_{\mathcal{T}}(\cdot\mid x_{\text{ret}})]\,\|\,p_\theta(\cdot\mid x_{\text{ret}})\big)$。**保留此项是因为零空间只保证一阶不变**，非线性与多层传播带来的高阶泄漏必须由软约束兜底。两种约束是互补而非冗余 —— 这一点必须在论文中写清，否则会被质疑"既然有硬约束为何还要软约束"。
- **(d)** Frobenius 正则，偏好最小干预。

**可训练参数**：$\{A^{(\ell)},B^{(\ell)}\}_{\ell\in\mathcal{S}}$，共 $r(d_{\text{in}}+d_{\text{out}})|\mathcal{S}|$ 个。注意**有效自由度**被 $\Pi^{(\ell)}_{\perp}$ 压缩到 $r\cdot(d_{\text{in}}-r^{(\ell)})+rd_{\text{out}}$ —— 对照臂必须按**有效自由度**而非名义参数量对齐（见 §8.4 A1）。

**梯度路径**：$\mathcal{L}\to$ logits $\to h^{(\ell)}_{T_q}\to\Delta W^{(\ell)}h^{(\ell-1)}_{T_q}\to\{A^{(\ell)},B^{(\ell)}\}$，右乘的 $\Pi^{(\ell)}_{\perp}$ 在反传中作为常数矩阵参与。

**stop-gradient 边界**：
1. Teacher 全冻结，(c) 中加 $\operatorname{sg}[\cdot]$。
2. $\Pi^{(\ell)}_{\perp}$、$C^{(\ell)}$、$U^{(\ell)}$ 在训练前一次性计算并冻结，**不随 Student 更新重算**。这保证"固定参考"约束 —— 零空间不会因 Student 漂移而自动放宽。
3. $m_{\text{ref}}$、$\mathcal{S}$、$E^{(\ell)}$、$\eta^{(\ell)}$ 均为训练前常数。
4. $\epsilon(t)$ 由步数与停止规则确定，不可学。

**反退化解设计**：(a) 为 hinge（有下界，不鼓励无限下压）；(d) 惩罚更新范数；(c) 锚定 retain 分布；零空间本身限制了可达参数集。四者共同使"把一切压塌"在优化上不占优。

## 7. 为何旧答案支持下降、新答案倾向提升、效用得以保护

1. **旧答案下降**：由 (a) 直接驱动，在 $T_q$ 的 next-token 分布上度量，与推理场景一致。
2. **新答案提升**：由 (b) 驱动。
3. **为何不只是改语法或 EOS**：(a) 是 $a_{\mathrm{old}}$ 与 $a_{\mathrm{cf}}$ **首 token 的相对** 对数几率差。提前 EOS 或改用迂回句式会**同时**降低两者，margin 几乎不动，无法满足 (a)。因此表层抑制捷径在目标构造上被削弱。
4. **效用保护的双层机制**：硬约束（零空间，一阶，不依赖 $\lambda$）+ 软约束（(c)，兜高阶与分布外）。这是本方案相对纯软约束方法的核心主张。

**三层区分**：
- 事实更新：$\log p_\theta(a_{\mathrm{cf}}\mid q)$ 上升。
- 复述抑制：margin 下降但改写问法后旧答案复现 —— 由 §8 的改写测试捕获，判为**未达成遗忘**。
- 知识遗忘：**本方案不主张**。允许的最强措辞是"在 retain 一阶不变的约束下，承诺点上旧答案的相对支持被降至占位水平"。

**编辑方向约束的回应**：本方案从不假设"Δ 减小 ⇒ 旧答案下降"。旧答案下降由 (a) 直接测量与驱动。Δ 只用于判断"安全区里是否还有活动空间"（$\eta$），与方向无关。

## 8. 可解释性验证、失败条件与最低成本判别实验

### 8.1 最低成本判别实验（零训练步，~0.8 GPU·h）

纯线性代数 + 前向，不训练：

| 检验 | 通过条件 | 不通过的含义 |
| --- | --- | --- |
| 零空间维度 $d_{\text{in}}-r^{(\ell)}$（$\epsilon=0.99$） | $\geq 0.1\,d_{\text{in}}$ | 过小 → 无可用更新空间，方案在该层不可行 |
| 可行性探针 $\eta^{(\ell)}$ | $\geq 0.15$ | 过小 → 新旧答案的区分信息几乎全在 retain 子空间内，**选择性遗忘不可达** |
| 零空间内单步梯度的 margin 下降率 | $\geq$ 无约束梯度的 30% | 过小 → 硬约束把有效更新也挡掉了 |
| 三类 retain 分别构造零空间时 $\eta$ 的差异 | 可区分 | 可直接回答"是哪一类 retain 挤占了空间" |

**此实验无论结果如何都有科学产出**：若第二行不通过，这是一个强力的、可发表的负面结论——"在该模型上，单条事实的区分信息与 retain 能力在表示上不可线性分离"，并能解释为什么该类遗忘方法普遍伴随效用损伤。这条结论对本批所有候选都有参考价值。

### 8.2 可解释性验证协议

- **硬约束有效性实测**：训练后在 held-out retain 集上测 $\|h^{(\ell)}_\theta-h^{(\ell)}_{\mathcal{T}}\|/\|h^{(\ell)}_{\mathcal{T}}\|$ 的逐层分布，**直接检验 C1 的近似程度**。必须报告，且必须与 A1（无投影）对照。
- **归因分解**：分别报告三类零空间下的 $\eta$，给出"哪类 retain 最限制更新空间"的结论。
- **解释证据约束的遵守**：本方案**不**把"更新落在零空间内"当作"知识被删除"的证据。它只是一个**几何事实**，证明的是"更新在采样到的 retain 分布上一阶无害"。效用无损伤必须由端到端实测给出，不能由 C1 推出。
- **不依赖 patching**：本方案不使用 activation patching，因此不受 INT 与多中介诅咒困扰；代价是无法做细粒度机制定位。这是明确取舍。

### 8.3 失败条件（四条）

- **FC-1（空间不足）**：§8.1 第一或第二行不通过 —— 零空间维度太小或 $\eta$ 太低，方案不可行。
- **FC-2（硬约束无效）**：训练后 retain 层激活相对变化 > 5%，即 C1 的一阶近似在实际非线性模型中失效。
- **FC-3（硬约束无用）**：A1（移除 $\Pi_\perp$，其余相同、有效自由度对齐）达到同等 margin 下降且 retain 损伤相当 —— 则零空间约束无额外贡献。
- **FC-4（复述抑制）**：margin 达标但改写问法后旧答案复现率 > 50%，或 EI $<0.5$。

### 8.4 等条件比较（匹配模型、数据、**有效自由度**、训练预算）

| 臂 | 设置 | 用途 |
| --- | --- | --- |
| A0 | 直接新事实微调（LoRA，有效自由度对齐，同步数） | 核心必要性 |
| A0b | 仓库自带 ASU 基线（注意力温度平滑自蒸馏） | 与既有方法比较 |
| A1 | 移除 $\Pi^{(\ell)}_{\perp}$（软约束 (c) 保留，自由度对齐） | 消融核心机制，直接对应 FC-3 |
| A2 | 打乱正反事实配对（$a_{\mathrm{cf}}$ 随机取自其他配对） | 检验配对结构必要性 |
| A3 | 随机子空间基线：把 $\Pi_\perp$ 换成同维度的随机正交投影 | 检验"零空间"而非"任何降维"起作用 |

> **本轮只设计实验，不执行训练。** 全部 `validation_status: not-run`。
>
> **自由度对齐说明**：A0/A1 必须按 §6 给出的**有效自由度**而非名义 $r$ 对齐，否则本方案会因参数更少而显得"更不容易过拟合"，构成不公平比较。

## 9. 查新结果、最近邻比较与明确差异

### 9.1 抽取的核心技术主张

| # | 主张 | 检索表述（彼此不同） |
| --- | --- | --- |
| C1 | 把参数更新硬投影到 retain 激活协方差的零空间 | "null space projection continual learning parameter update" |
| C2 | 将该几何约束用于**单条事实**的遗忘而非任务级持续学习 | "nullspace constrained machine unlearning single fact" |
| C3 | 用反事实配对差异在零空间内的能量占比作可行性探针 | "feasibility probe representation separability unlearning retain" |
| C4 | 通过退火零空间维度实现渐进式遗忘课程 | "annealing subspace dimension curriculum progressive editing" |

### 9.2 最接近的工作与差异

> **证据分级**：以下均来自真实检索，**仅见摘要**，正文未通读，统一标 `PENDING`。具体数值与实现断言在通读前**不得写入论文**。

| 最近邻 | 相似处 | 本方案差异 | 证据状态 |
| --- | --- | --- | --- |
| 持续学习中的零空间 / 正交梯度投影方法（OGD、Adam-NSCL、GPM 等系） | 几何构造几乎相同：用旧任务激活协方差的零空间约束新任务更新 | 目标截然相反 —— 那一系是**防遗忘**（保护旧任务），本方案是**求遗忘**（主动降低单条事实支持）同时保护 retain。更重要的是，那一系的"任务"是粗粒度数据集，本方案的粒度是**单条事实的单个答案槽**，且引入了 $\eta$ 可行性探针与 $\epsilon(t)$ 课程 | PENDING |
| 知识编辑中的 null-space / 约束闭式更新（MEMIT 系的 preservation 项） | 同样试图"编辑而不伤及其他" | 这类方法多用**闭式秩一/秩 k 解 + 保存样本等式约束**，不可微、无渐进路径、无课程；本方案是可微低秩 + 退火课程，且显式区分一阶硬约束与高阶软约束 | PENDING |
| 机器遗忘中的梯度投影 / 正交化方法 | 同样做梯度几何操作 | 多数在**梯度**上正交化（每步投影梯度），本方案在**参数化**上右乘 $\Pi_\perp$（构造性保证，与优化器无关）；且本方案的核心科学问题是**可行性**（$\eta$），不只是方法性能 | PENDING |
| CF3-v2-05（VDDS，本批内） | 同样使用投影算子做选择性抑制 | VDDS 在**激活空间**投影掉对照配对张成的混淆分量；RNC 在**参数空间**投影掉 retain 子空间。基底来源（对照配对 vs retain 激活）、作用对象（激活 vs 权重）、保护目标（去混淆 vs 保效用）全部不同 | 本批内比较 |

### 9.3 查新裁决

**PROCEED WITH CAUTION**（查新分数单独报告，不计入五维平均分）。

理由：零空间投影本身是**成熟且拥挤**的技术（持续学习领域十年积累），这构成实质的新颖性风险。按 NOVELTY VERDICT LIMITS，拥挤但有明确 delta 属于 PROCEED 而非 ABANDON，且我**无法指名任何一篇**同时具备"单事实遗忘 + $\eta$ 可行性探针 + $\epsilon(t)$ 退火课程"的已发表论文。但因最近邻密集且我未通读任一篇正文，给 CAUTION。

**必须补做**：通读 OGD/Adam-NSCL/GPM/MEMIT 正文，逐条核对 C1–C4，特别确认"目标反转（防遗忘→求遗忘）"是否已被他人做过。当前为 `UNVERIFIED`。

### 9.4 外部评审状态

`REVIEW_UNAVAILABLE` —— 本机 `codex`/`gemini` 均不可用，`/novelty-check` 的跨模型独立验证**未执行**。本节裁决来自单模型 + 真实网络检索，**不等同于独立评审通过**。

## 10. 五维评分依据、最终裁决与必要修订

### 10.1 致命缺陷审查（先于评分）

| 缺陷 | 判定 | 说明 |
| --- | --- | --- |
| F1 无新颖性 | **MAJOR** | 零空间投影技术成熟且拥挤。缓解：目标反转 + $\eta$ 探针 + 退火课程；但必须由 R3 的正文通读确认 |
| F2 会议不匹配 | 无 | 契合机器遗忘 / 知识编辑 |
| F3 基线不是真基线 | 无 | A0/A0b/A1/A2/A3 五臂，按有效自由度对齐 |
| F4 无动机 | 无 | 动机来自"软约束无法给出效用保证"这一真实痛点 |
| F5 能力不匹配 | 无 | 只需一次特征分解 + LoRA 训练，单 GPU 可跑 |
| F6 不可验证主张 | 无 | §8.1 零训练步可证伪；C1 在 §8.2 被直接实测 |
| F7 伦理/数据访问 | 无 | 数据全部取自公开的 TOFU（遗忘/保留/holdout 切分），无新建数据集 |
| F8 范围过大 | 无 | 单事实、固定位置、4 层 |
| F9 方案找问题 | MINOR | 有"把持续学习工具搬过来"的质疑风险；缓解靠 $\eta$ 的科学问题价值 |
| F10 未考虑失败 | 无 | FC-1~FC-4，FC-1 训练前可触发 |

**无 CRITICAL 缺陷**，不触发 Reject and Pivot。

**data-refuted 复核**：旧版 DIAGNOSTIC_KILL 否证"ΔA 作为方向"。本方案 Δ 仅用于层筛选与 $\eta$ 探针，**不进入任何损失、不作为方向**，不触发 data-refuted 规则。注意：旧版归档中的"非 donor 约束"与 POCS 属于投影类工具，按约束 9，本方案**不自动复用**其任何结论 —— §4.2 的零空间从 retain 激活二阶矩重新推导，与旧版构造无继承关系；其必要性由 A1/A3 对照臂验证。

### 10.2 五维评分

| 维度 | 分 | 依据 |
| --- | --- | --- |
| Higher（有效性） | 6 | mechanism-based：硬约束给出不依赖 $\lambda$ 的一阶效用保证，这是真实优势；但零空间同时**限制了遗忘能力**，$\eta$ 可能很低导致 margin 下不去。有效性上限受几何可行性制约，风险实在。尚未实验确认 |
| Faster（效率） | 7 | 相对 A0：训练本身同量级（低秩 + 常数投影，无额外前向）；但有一次性特征分解开销（$O(Nd_{\text{in}}^2)$，可离线复用于所有事实，摊薄后很小）。略优于 A0 的"调 $\lambda$ 需多次重跑"这一隐性成本 |
| Stronger（鲁棒性/泛化） | 7 | 效用保护对 retain 分布内样本有构造性保证，稳健性好；但对分布外 retain、对再学习攻击无保证。$\Pi_\perp$ 可离线复用于同模型的所有事实，批量遗忘的泛化性较好。尚未实验确认 |
| Cheaper（成本） | 8 | 相对 A0：无需额外标注；$\Pi_\perp$ 一次计算全局复用；省去 $\lambda$ 网格搜索的多次重跑，实际总成本可能低于 A0。单 GPU 可跑 |
| Broader（跨域统一） | 8 | 框架与模型架构无关、与事实类型无关、与具体遗忘损失无关（可套在任何 (a)(b) 上）；可直接推广到批量遗忘与其他选择性编辑任务 |

$$
\mathrm{Mean}=\frac{6+7+7+8+8}{5}=\frac{36}{5}=7.2 .
$$

> 评分说明：5 分为默认起点。Higher 只给 6 分，是因为硬约束带来的**遗忘能力损失**是该方案的内在结构性风险，不为凑分抬高。Faster/Cheaper 的比较对象明确为 **A0（有效自由度对齐的 LoRA SFT，含其 $\lambda$ 搜索成本）**。所有 >5 的分数均为 mechanism-based、尚未实验确认。未删维度、未调权重、未做跨 7.0 的四舍五入（$36/5=7.2$ 精确）。
>
> **归因限制**：若收益部分来自"更小的有效自由度带来的隐式正则"，必须由 A3（随机子空间，同维度）隔离。该臂已在 §8.4 列出。

### 10.3 最终裁决

**Accept with Revisions**

### 10.4 必要修订（实施前必须完成）

1. **R1（阻断性）**：先跑 §8.1。若 $\eta^{(\ell)}<0.15$ 于所有候选层，**停止本方案**，把"单事实区分信息与 retain 不可线性分离"写成诊断报告（该结论对本批所有候选均有价值）。
2. **R2（阻断性）**：训练后必须实测 C1 的近似程度（§8.2 第一项）。若 retain 层相对变化 > 5%，硬约束主张失效，必须在论文中降级表述为"启发式约束"。
3. **R3（阻断性）**：通读 §9.2 全部最近邻正文，特别确认"零空间投影用于求遗忘而非防遗忘"是否已被发表。若已被发表且粒度相同，本方案降级为 Reject and Pivot。
4. **R4（主张边界）**：禁止写"保证效用不受损"。只允许"在采样 retain 分布上的一阶输出变化被构造性地压到 $O(\sqrt{1-\epsilon})$"，并必须同时给出端到端实测。禁止"知识删除/erasure"。
5. **R5**：对照臂必须按有效自由度对齐，否则 Higher 归因不成立。
6. **R6**：外部评审后端可用后补跑独立查新与评审，替换 §9.4 的 `REVIEW_UNAVAILABLE`。

### 10.5 已知限制

- 零空间只覆盖被采样到的 retain 分布；分布外 retain 行为无任何保证。
- C1 只是一阶、单层的线性近似，在深层非线性网络中的端到端有效性必须实测，不可由推导断言。
- 若 $\eta$ 低，本方案会"安全但无效"；这是一个真实的、无法通过调参规避的失败模式。
- 本方案不提供机制定位（不知道旧答案存在哪一层的哪个单元），只提供几何安全性。需要机制解释时应与 CF3-v2-01/07 联用。
