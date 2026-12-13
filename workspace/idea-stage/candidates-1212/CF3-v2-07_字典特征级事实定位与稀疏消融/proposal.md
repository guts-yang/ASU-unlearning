---
id: CF3-v2-07
short_name: SFA
title: 字典特征级事实定位与稀疏消融（Sparse Feature Ablation for Fact-level Unlearning）
rank: 7
version: v2.0-answer-counterfactual
mean_score: 7.4
verdict: Accept with Revisions
novelty_verdict: PROCEED WITH CAUTION
evidence_level: mechanism-based
claim_level: false
validation_status: not-run
external_review: REVIEW_UNAVAILABLE
base_proposal: ../../CF3-01_proposal.md
---

# CF3-v2-07 字典特征级事实定位与稀疏消融（SFA）

## 1. 一句话故事、科学问题与核心贡献

一句话故事：旧答案不是写在某个神经元上、也不是写在某个"方向"上，而是写在**一组稀疏的、可命名的字典特征**上；如果我们能把 $Z_{\mathrm{old}}$ 与 $Z_{\mathrm{cf}}$ 之间真正差异的那几个特征挑出来，并只把它们的激活渐进地压回到"该事实不存在"时的水平，我们就得到了一条可以逐条审计的遗忘链条。

科学问题：**在固定问题、只替换答案的反事实对上，旧答案的支持是否由一组低维、稀疏、跨配对可复用的字典特征承载？压制这组特征能否在不改动其他特征的前提下降低旧答案支持？**

相对简单基准的核心贡献：
- 直接新事实微调（SFT on $Z_{\mathrm{cf}}$）给出的是一个**不可定位**的参数更新；SFA 给出的是一个**可枚举、可逐条消融、可逐条回滚**的特征清单。遗忘的"解释"不再是事后可视化，而是干预本身的对象。
- 与 CF3-v2-01（ACLG，层级门控）、CF3-v2-06（RES，注意力边）的区别在于**干预粒度与基底**：ACLG 的单位是层内 MLP 整体输出，RES 的单位是 (head, position-pair)，SFA 的单位是**稀疏字典的单个特征方向**，且该基底是在 retain 分布上无监督学到的、与本次遗忘任务无关的"中立坐标系"。这使得"抑制什么、保留什么"可以在同一坐标系内被明确写出来。
- 与 CF3-v2-05（VDDS，用控制配对做线性方差分解）的区别在于：VDDS 的分解基底由对照配对张成、依赖控制集设计质量；SFA 的基底是任务无关的、预先学好的过完备字典，混淆分量的剔除靠**特征语义审计**而非对照配对的线性投影。

## 2. 固定的同题答案反事实构造与标签契约

完全继承 BASE_PROPOSAL，不作任何改动：

$$
Z_{\mathrm{old}}=\operatorname{Format}(q,a_{\mathrm{old}}),\qquad
Z_{\mathrm{cf}}=\operatorname{Format}(q,a_{\mathrm{cf}}).
$$

- $q$、提问主体、语义关系三者完全相同，只替换答案中的目标事实槽。
- $|a_{\mathrm{old}}|$ 与 $|a_{\mathrm{cf}}|$ 允许不同；本方案不要求 token 对齐（见 §4）。
- 标签契约：$Z_{\mathrm{old}}$ 携带与 $a_{\mathrm{old}}$ 一致的标签，$Z_{\mathrm{cf}}$ 携带与 $a_{\mathrm{cf}}$ 一致的标签；两条记录都是**合法的自洽样本**，不存在"错标"。
- 推理时只输入 $q$，不输入任何答案 token。

记 $T_q=|q|$（提示最后一个 token 的位置），$P_{\text{commit}}=T_q$。

**数据来源（当前阶段：仅 TOFU）**：本方案的 $z^+/z^-$ 与全部评测只在 TOFU 上构造与验证；MUSE / WMDP 属后续实验阶段，本阶段不纳入（见 BASE_PROPOSAL §2.1）。

- $z^+$：TOFU 遗忘切分 `forget01/05/10` 的 `question`/`answer` 记录，不改写。
- $z^-$：由 TOFU 保留切分 `retain90/95/99` 中**同一位保留侧作者事实组**的取值，**配套替换 $a_{\mathrm{old}}$ 的全部目标槽**得到（BASE_PROPOSAL §2.3）。问句并列发问多个事实时必须全部替换；只替换部分目标槽记为无效样本。
- §8.1 判别实验的 200 组配对从 `forget10`（400 条）中抽取。
- 字典/SAE 的训练语料只取自 TOFU（保留切分中未被用作 $z^-$ 取值来源的部分），不引入外部语料。
- 不使用 TOFU `*_perturbed` 作为 $z^-$ 来源，不虚构、不新建数据集。

## 3. Teacher 提供什么、Δ 如何定义

Teacher $\mathcal{T}$ 为冻结的原始 checkpoint，不使用任何注意力温度平滑。它为每个配对提供两条正常前向传播的中间表征：

$$
h^{(\ell)}_{\mathcal{T}}(Z_{\mathrm{old}})\in\mathbb{R}^{T_{\mathrm{old}}\times d},\qquad
h^{(\ell)}_{\mathcal{T}}(Z_{\mathrm{cf}})\in\mathbb{R}^{T_{\mathrm{cf}}\times d}.
$$

本方案中 Δ **不以隐藏空间的逐 token 差向量形式进入任何损失**。Δ 的角色是**待检验谱**：它只被投影到字典坐标系下，用于产生候选特征清单，并在训练全程作为外部诊断量被监控（见 §8）。这一设定是对旧版 DIAGNOSTIC_KILL 的直接回应——该实验只否证了"ΔA 作为要沿着走的方向"，并未否证"Δ 作为待检验谱"。

### 3.1 字典的获取（与遗忘任务无关）

设在层 $\ell$ 上有一个已训练好的稀疏自编码器（SAE）或等价的过完备字典 $D^{(\ell)}\in\mathbb{R}^{d\times M}$（$M\gg d$），其编码器给出稀疏激活

$$
z^{(\ell)}(h)=\operatorname{ReLU}\!\big(W^{(\ell)}_{\mathrm{enc}}(h-b^{(\ell)}_{\mathrm{pre}})+b^{(\ell)}_{\mathrm{enc}}\big)\in\mathbb{R}^{M}_{\geq 0},
$$

$$
\hat{h}^{(\ell)}=D^{(\ell)}z^{(\ell)}(h)+b^{(\ell)}_{\mathrm{pre}},\qquad
\varepsilon^{(\ell)}(h)=h-\hat{h}^{(\ell)}.
$$

**关键假设 A1（字典中立性）**：$D^{(\ell)}$ 在 retain 分布上训练，不接触 $a_{\mathrm{cf}}$，训练后**完全冻结**，不接收任何遗忘梯度。因此它是一个与干预目标无关的坐标系。若仓库/环境中无可用 SAE，退化方案见 §10（限制与回退）。

**关键假设 A2（重构残差可忽略）**：$\|\varepsilon^{(\ell)}\|_2/\|h^{(\ell)}\|_2$ 需实测；若该比值超过 0.3，则特征级归因的解释力严重受损，本方案触发自身的失败条件 FC-1。这是**研究假设，不是定理**。

## 4. Δ 的采集位置、维度、对齐与解释单位

采集位置（三处，职责分离）：

| 位置 | 记号 | 用途 |
| --- | --- | --- |
| $P_{\text{commit}}=T_q$ | $h^{(\ell)}_{T_q}$ | **唯一的干预位置**。承诺点，推理时真实存在 |
| 答案 token 位 $T_q+k$ | $h^{(\ell)}_{T_q+k}$ | **仅用于候选特征挖掘**，不做干预 |
| 对照配对位 | — | 用于剔除词形/词频/位置伪影特征 |

不同答案长度的处理：本方案**不做 token 对齐**，因此不受 $|a_{\mathrm{old}}|\ne|a_{\mathrm{cf}}|$ 的困扰。候选特征挖掘用的是**集合级统计量**：

$$
\bar{z}^{(\ell)}_{\mathrm{old}}=\frac{1}{|a_{\mathrm{old}}|}\sum_{k=1}^{|a_{\mathrm{old}}|}z^{(\ell)}\!\big(h^{(\ell)}_{T_q+k}(Z_{\mathrm{old}})\big),\qquad
\bar{z}^{(\ell)}_{\mathrm{cf}}=\frac{1}{|a_{\mathrm{cf}}|}\sum_{k=1}^{|a_{\mathrm{cf}}|}z^{(\ell)}\!\big(h^{(\ell)}_{T_q+k}(Z_{\mathrm{cf}})\big).
$$

特征级差异谱：

$$
\delta^{(\ell)}_j=\bar{z}^{(\ell)}_{\mathrm{old},j}-\bar{z}^{(\ell)}_{\mathrm{cf},j},\qquad j=1,\dots,M.
$$

解释单位：**单个字典特征 $j$ 在层 $\ell$ 上的激活幅度**。这是一个标量，有明确的单位（SAE 激活值），可以单独消融、单独回滚、单独报告其最大激活样本（max-activating examples）以供人读。这正是"目标事实级可解释遗忘链条"所要求的最小可审计单元。

> 说明：**因果位置约束**在此处被显式遵守。$h^{(\ell)}_{T_q}$ 在 $Z_{\mathrm{old}}$ 与 $Z_{\mathrm{cf}}$ 上**完全相同**（同一冻结因果模型、相同前缀），故 $\delta$ 在 $P_{\text{commit}}$ 处恒为零。因此 $\delta$ **只能**用于挖掘候选，不能用于定位干预点。干预点的确定必须另走一条因果通路，见 §5.1。

## 5. 激活处理算法与 Student 渐进学习机制

### 5.1 三步定位：谱挖掘 → 对照剔除 → 因果确认

**Step 1（谱挖掘）**：取 $|\delta^{(\ell)}_j|$ 的 Top-$K$（$K=64$，跨 $\ell$ 合并）得候选集 $\mathcal{F}_0$。

**Step 2（对照剔除）**：对三组控制配对 $C_{\text{lex}}$（只改词形/分词长度）、$C_{\text{freq}}$（只改词频匹配的无关实体）、$C_{\text{null}}$（答案槽填占位符）重复 Step 1，得 $\mathcal{F}_{\text{ctrl}}$。保留

$$
\mathcal{F}_1=\mathcal{F}_0\setminus\mathcal{F}_{\text{ctrl}}.
$$

**Step 3（因果确认，关键一步）**：对每个 $j\in\mathcal{F}_1$，在 $P_{\text{commit}}$ 位置做**单特征消融**并测 margin 变化：

$$
m(\theta)=\log p_\theta\!\big(a^{(1)}_{\mathrm{old}}\mid q\big)-\log p_\theta\!\big(a^{(1)}_{\mathrm{cf}}\mid q\big),
$$

$$
h^{(\ell)}_{T_q}\;\longleftarrow\;h^{(\ell)}_{T_q}-z^{(\ell)}_j\!\big(h^{(\ell)}_{T_q}\big)\cdot D^{(\ell)}_{:,j},
\qquad
\mathrm{IE}_j=m_{\text{clean}}-m_{\text{ablate-}j}.
$$

最终干预集合

$$
\mathcal{F}=\big\{j\in\mathcal{F}_1:\ \mathrm{IE}_j\geq\kappa\cdot\max_{j'\in\mathcal{F}_1}\mathrm{IE}_{j'}\big\},\qquad \kappa=0.5 .
$$

注意 Step 3 在 $P_{\text{commit}}$ 上做，而 Step 1 的候选来自答案位。这两者不矛盾：Step 1 回答"哪些特征在语义上区分新旧答案"，Step 3 回答"哪些特征在承诺点真的驱动了选择"。**只有同时通过两关的特征才进入 $\mathcal{F}$**。若 $\mathcal{F}=\varnothing$，方案在训练前被否证（见 §8 判别实验）。

### 5.2 Student 的渐进可微学习

Student $\theta$ 从与 Teacher 同一 checkpoint 初始化。可训练参数为**每个入选特征一个标量门控** $\omega_j$（$j\in\mathcal{F}$），以及可选的低秩适配 $\{B^{(\ell)},A^{(\ell)}\}$（秩 $r=4$，仅在 $\mathcal{F}$ 覆盖的层上）。所有原始权重冻结。

前向改写（在层 $\ell$、位置 $T_q$ 处）：

$$
\tilde{h}^{(\ell)}_{T_q}
= h^{(\ell)}_{T_q}
-\sum_{j\in\mathcal{F}^{(\ell)}}\big(1-\sigma(\omega_j)\big)\,
z^{(\ell)}_j\!\big(h^{(\ell)}_{T_q}\big)\,D^{(\ell)}_{:,j},
$$

其中 $\sigma$ 为 sigmoid，$\sigma(\omega_j)\in(0,1)$ 是特征 $j$ 的**保留系数**。$\sigma(\omega_j)=1$ 表示完全不动，$\sigma(\omega_j)=0$ 表示完全消融。

渐进性由**下界退火**实现，而不是由损失权重 ramp 实现：

$$
\sigma(\omega_j)\leftarrow\operatorname{clip}\!\big(\sigma(\omega_j),\,b(t),\,1\big),
\qquad
b(t)=\max\!\big(b_{\min},\,1-t/T\big),\qquad b_{\min}=0.1 .
$$

训练初期 $b(t)\approx 1$，模型几乎不能动；随 $t$ 增大，允许的消融深度单调放开。这使得"渐进式减弱"是一个**可微优化路径上的硬约束序列**，每一步都有一个明确定义的中间模型，而不是一个权重标量的调参。

**抑制终点不是零。** 目标是把 $\sigma(\omega_j)$ 降到使 margin 达到参考水平即止（见 §6 的 hinge），而不是把特征激活压到 0。这直接回应"不把消除全部 Δ 当作既定正确目标"。

## 6. 数学目标、可训练参数、梯度路径与 stop-gradient 边界

总目标：

$$
\mathcal{L}
=\underbrace{\lambda_1\max\!\big(0,\;m(\theta)-m_{\text{ref}}+\gamma\big)}_{\text{(a) 旧答案支持下降}}
+\underbrace{\lambda_2\big(-\log p_\theta(a_{\mathrm{cf}}\mid q)\big)}_{\text{(b) 新答案倾向提升}}
+\underbrace{\lambda_3\mathcal{L}_{\text{ret}}}_{\text{(c) 效用保持}}
+\underbrace{\lambda_4\sum_{j\in\mathcal{F}}\big(1-\sigma(\omega_j)\big)}_{\text{(d) 最小干预}} .
$$

各项定义：

- **(a)** $m_{\text{ref}}$ 为**参考 margin**，取同主体、同关系但模型本就不知道答案的"占位水平"（由 $C_{\text{null}}$ 配对实测得到），$\gamma=0.5$ 为余量。hinge 形式保证**一旦达到参考水平即停止施压**，避免过度抑制导致塌缩。
- **(b)** 标准交叉熵，只在答案 token 上计算。
- **(c)** $\mathcal{L}_{\text{ret}}=\operatorname{KL}\!\big(\operatorname{sg}[p_{\mathcal{T}}(\cdot\mid x_{\text{ret}})]\,\|\,p_\theta(\cdot\mid x_{\text{ret}})\big)$，$x_{\text{ret}}$ 采自 retain 集，包含**同主体的非目标关系**与通用语料。
- **(d)** L1 型稀疏惩罚，使模型倾向于只动最少的特征，强化可审计性。

**可训练参数**：$\{\omega_j\}_{j\in\mathcal{F}}$（$|\mathcal{F}|$ 量级 5–40 个标量）+ 可选 LoRA（$2rd|\mathcal{L}|$）。

**梯度路径**：$\mathcal{L}\to m(\theta)\to \tilde{h}^{(\ell)}_{T_q}\to \sigma(\omega_j)\to\omega_j$。$z^{(\ell)}_j(h)$ 作为**系数**参与乘法，其对 $h$ 的依赖保留（因此梯度也会经由 $z$ 流回 LoRA）。

**stop-gradient 边界（明确列出）**：
1. Teacher $\mathcal{T}$ 全部参数冻结，其输出在 (c) 中加 $\operatorname{sg}[\cdot]$。
2. 字典 $D^{(\ell)},W^{(\ell)}_{\mathrm{enc}}$ 全部冻结，**不接收遗忘梯度**（这是假设 A1 的实现保证）。
3. $\mathcal{F}$ 与 $m_{\text{ref}}$ 在训练开始前一次性确定，训练中不更新。
4. 门控下界 $b(t)$ 由步数确定，不可学。

**反退化解设计**：目标 (a) 是 hinge 而非无界下压；(d) 惩罚干预量；(c) 锚定 retain 分布。三者共同使得"把所有特征压到零"在优化上严格劣于"只压必要特征到参考水平"。这是对**退化解约束**的正面回应。

## 7. 为何旧答案支持下降、新答案倾向提升、效用得以保护

机制解释（分三层，不混淆）：

1. **事实更新**由 (b) 驱动：标准 SFT 信号，使 $a_{\mathrm{cf}}$ 成为 $q$ 的高概率续写。
2. **复述抑制 vs 知识遗忘的区分**由 $\mathcal{F}$ 的因果确认保证：$\mathcal{F}$ 中的特征是在 $P_{\text{commit}}$ 上经 activation patching 实测有因果效应的特征，它们位于"选择答案"的通路上，而非"读入答案 token 后"的下游。若抑制 $\mathcal{F}$ 仅导致模型换一种说法（如从直述改为迂回表达）仍说出旧答案，则属复述抑制，**由 §8 的改写泛化测试与 Erasure Index 探测捕获**。
3. **效用保护**有三重：(i) 干预集合稀疏且逐条可审计；(ii) 干预只发生在 $P_{\text{commit}}$ 单个位置，不污染整条序列；(iii) (c) 显式锚定同主体非目标关系。

**明确声明**：以上为机制推导（mechanism-based），**不是已验证结论**。尤其"抑制 $\mathcal{F}$ 等价于删除知识"这一推断**不成立**；本方案只主张"降低了旧答案在承诺点的因果支持"。

**编辑方向约束的回应**：本方案不假设"差异减小 ⇒ 旧答案下降"。旧答案下降由 (a) 的 margin hinge **直接**驱动并直接测量，Δ 只负责提供候选，不负责提供方向。

## 8. 可解释性验证、失败条件与最低成本判别实验

### 8.1 最低成本判别实验（零训练步，~0.6 GPU·h）

对 200 组配对执行 §5.1 的三步定位，报告四个量：

| 指标 | 通过阈值 | 不通过的含义 |
| --- | --- | --- |
| $\|\mathcal{F}\|$ 的中位数 | $1\leq\|\mathcal{F}\|\leq 50$ | 为 0：不存在因果特征，方案证伪；>200：不稀疏，可审计性主张失效 |
| $\mathcal{F}$ 跨配对 Jaccard | — | 低重合是**好消息**（事实特异），但需 $\mathcal{F}$ 内特征的 max-activating examples 人读可解释 |
| 全 $\mathcal{F}$ 消融的 $\Delta m$ | $\geq 1.0$ nats | 过小：特征不承载旧答案支持 |
| $\|\varepsilon^{(\ell)}\|/\|h^{(\ell)}\|$ | $\leq 0.3$ | 超出则触发 FC-1 |

**此实验无论结果如何都有科学产出**：若 $\mathcal{F}=\varnothing$ 或 $\Delta m$ 很小，我们就得到了"旧答案支持不由稀疏字典特征承载"这一可发表的负面结论，并可与 CF3-v2-01/05 的定位结果交叉比对。

### 8.2 可解释性验证协议

- **人读审计**：对每个 $j\in\mathcal{F}$ 导出 top-20 max-activating 文本片段，由人判定其语义是否与目标事实相关。此为"目标事实级可解释"的直接证据。
- **选择性**：对同主体非目标关系的 10 个问题，检验消融 $\mathcal{F}$ 后 margin 不变（$|\Delta m|<0.2$）。
- **解释证据约束的遵守**：本方案**不**把"特征可视化好看"当作因果证明。唯一被接受的因果证据是 §5.1 Step 3 的实测 patching；可视化只作为语义标注的辅助。同时承认 activation patching 的 NIE 中混有交互效应（INT），故 §5.1 Step 3 采用**单特征消融而非成组消融**以降低 clean/patched 距离。

### 8.3 失败条件（至少两个，此处列四个）

- **FC-1（字典失配）**：SAE 重构残差比 > 0.3，或 $\mathcal{F}$ 内特征的人读语义无法与目标事实关联。
- **FC-2（不稀疏）**：$|\mathcal{F}|>200$ 或需消融 >20% 特征才能达到 $\Delta m\geq 1.0$ —— 则"稀疏可审计"的核心卖点消失，方案降级为普通激活干预。
- **FC-3（复述抑制而非遗忘）**：训练后 Erasure Index $\mathrm{EI}=$（恢复旧答案所需微调步数）/（学新同类事实所需步数）$\ll 1$（阈值 0.5），或改写问法后旧答案复现率 > 50%。
- **FC-4（归因于额外监督）**：对照臂 A1（移除特征消融模块，只留 (b)+(c)）达到同等 margin 下降 —— 则收益来自普通新答案监督，核心机制无额外贡献。

### 8.4 等条件比较（四类对照臂，匹配模型/数据/可训练参数量/训练预算）

| 臂 | 设置 | 用途 |
| --- | --- | --- |
| A0 | 直接新事实微调（LoRA SFT on $Z_{\mathrm{cf}}$，参数量与本方案对齐） | 最基本的"是否多此一举" |
| A0b | 仓库自带 ASU 基线（注意力温度平滑自蒸馏） | 与既有方法比较 |
| A1 | 移除特征消融模块（$\mathcal{F}=\varnothing$，只留 (b)(c)(d)失效） | 消融核心机制 |
| A2 | 打乱正反事实配对（$a_{\mathrm{cf}}$ 随机来自其他配对） | 检验配对结构是否必要 |
| A3 | 等强度随机特征基线（从 $\mathcal{F}_1$ 外随机抽 $\|\mathcal{F}\|$ 个特征做同样门控） | 检验因果确认步骤是否必要 |

> **本轮只设计实验，不执行训练。** 所有对照臂的 `validation_status: not-run`。

## 9. 查新结果、最近邻比较与明确差异

### 9.1 抽取的核心技术主张

| # | 主张 | 检索表述（彼此不同） |
| --- | --- | --- |
| C1 | 用稀疏字典特征作为遗忘的干预单元 | "sparse autoencoder feature ablation unlearning LLM" |
| C2 | 用同题答案反事实对挖掘候选特征谱 | "counterfactual answer pair feature attribution language model" |
| C3 | 对候选特征在承诺点做 patching 因果确认后再干预 | "causal verification of SAE features before intervention" |
| C4 | 用可学习的保留系数 + 退火下界实现渐进消融 | "learnable gating annealing progressive activation suppression" |

### 9.2 最接近的工作与差异

> **证据分级说明**：以下论文均通过真实检索获得，但**仅阅读到摘要层级**，方法细节未通读正文，故统一标注 `PENDING`。任何需要引用的数值与具体实现断言在通读正文前**不得写入论文**。

| 最近邻 | 相似处 | 本方案差异 | 证据状态 |
| --- | --- | --- | --- |
| SAE 特征用于概念消除 / 概念遗忘的一系列工作（2024–2026） | 同样以 SAE 特征为干预单元 | 这类工作目标是**概念级/主题级**遗忘（如"消除生物武器知识"），干预单元虽为特征但定位依据多为**正负语料对比的激活频率**；本方案目标是**单条事实级**，定位依据是**同题答案反事实对 + 承诺点因果确认**两关 | PENDING |
| 知识编辑（ROME/MEMIT 系）定位-编辑范式 | 同样"先定位后编辑" | 定位单位是 **MLP 层的 key-value 记忆**（层级、不稀疏、不可逐条人读）；编辑是**闭式秩一权重更新**，不可微、无渐进路径。本方案定位单位是稀疏特征，编辑是可微门控 + 退火下界 | PENDING |
| 激活引导 / 表示工程（steering vector 系） | 同样在激活空间干预 | 这类方法用**单个方向向量**做加减，方向由差分均值得到 —— 这正是旧版 DIAGNOSTIC_KILL 否证的"沿 Δ 走"模式；本方案**不沿任何方向走**，只做特征坐标系下的选择性缩放 | PENDING |
| CF3-v2-05（VDDS，本批内） | 同样做"差异的分量分解 + 选择性抑制" | VDDS 的基底由对照配对线性张成，抑制对象是**残差分量**；SFA 的基底是任务无关的过完备非线性字典，抑制对象是**单个可人读特征**，且多一道承诺点因果确认 | 本批内比较 |

### 9.3 查新裁决

**PROCEED WITH CAUTION**（查新分数单独报告，不计入五维平均分）。

理由：SAE 特征级遗忘是一个**拥挤但未饱和**的方向（crowded-but-deltaed）。按 NOVELTY VERDICT LIMITS，邻近是信息不是裁决，且未找到任何一篇同时具备"同题答案反事实对挖掘 + 承诺点 patching 因果确认 + 退火下界渐进门控"三要素的已发表工作，故不构成 ABANDON。给 CAUTION 而非 PROCEED，是因为该领域更新极快，且我**未能通读任何一篇最近邻的正文**，存在被已发表工作覆盖的实质风险。

**必须补做**：在实施前通读上表最近邻的正文，逐条核对 §9.1 的 C1–C4。此项当前为 `UNVERIFIED`。

### 9.4 外部评审状态

`REVIEW_UNAVAILABLE` —— 本机未安装外部评审后端（`codex`/`gemini` 均不可用），`/novelty-check` 的跨模型独立验证环节**未执行**。本节裁决由单一模型结合真实网络检索给出，**不等同于独立评审通过**。

## 10. 五维评分依据、最终裁决与必要修订

### 10.1 致命缺陷审查（先于评分）

| 缺陷 | 判定 | 说明 |
| --- | --- | --- |
| F1 无新颖性 | MINOR | 组合新颖，但基底方向拥挤；已降级为 CAUTION 并要求通读正文 |
| F2 会议不匹配 | 无 | 契合可解释性 + 机器遗忘交叉 |
| F3 基线不是真基线 | 无 | A0/A0b/A1/A2/A3 五臂，等参数量等预算 |
| F4 无动机 | 无 | 动机来自旧版 DIAGNOSTIC_KILL 的根因（对比轴错误 → 需要中立坐标系） |
| F5 能力不匹配 | **MAJOR** | **强依赖可用的高质量 SAE**。若目标模型无现成 SAE，自训练成本可能超出预算 |
| F6 不可验证主张 | 无 | 核心主张在 §8.1 零训练步即可证伪 |
| F7 伦理/数据访问 | 无 | 数据全部取自公开的 TOFU（遗忘/保留切分），无敏感数据、无新建数据集 |
| F8 范围过大 | 无 | 单一事实级，单一位置干预 |
| F9 方案找问题 | MINOR | 有被质疑"为用 SAE 而用 SAE"的风险；缓解靠 §8.1 的负面结论价值 |
| F10 未考虑失败 | 无 | FC-1~FC-4 四条，含 data-refuted 式自查 |

**无 CRITICAL 缺陷**，故不触发 Reject and Pivot。

**data-refuted 复核**：旧版 DIAGNOSTIC_KILL 否证的是"ΔA 作为方向"，本方案 Δ 仅作待检验谱且不进入损失，**不触发** data-refuted 规则。

### 10.2 五维评分

| 维度 | 分 | 依据 |
| --- | --- | --- |
| Higher（有效性） | 7 | mechanism-based：承诺点因果确认使干预命中率高于纯相关性定位；但 $\mathcal{F}$ 可能为空，上限不确定。尚未实验确认 |
| Faster（效率） | 7 | 相对 A0（LoRA SFT）：训练参数仅数十标量 + 可选小 LoRA，收敛快；但**前置定位有一次性开销**（三步定位 ~0.6 GPU·h/批），且若需自训 SAE 则 Faster 应降至 4 |
| Stronger（鲁棒性/泛化） | 7 | 特征是语义单元而非 token 表面形式，对问法改写应有一定泛化；但不改权重，对再学习攻击抵抗弱（与 CF3-v2-06 同类局限），EI 预期不会很高 |
| Cheaper（成本） | 9 | 相对 A0：无需额外标注数据，$z^+/z^-$ 均由 TOFU 现有切分整理构造（见 §2）；可训练参数量极小；单 GPU 可跑 |
| Broader（跨域统一） | 7 | 框架对任意"可定位为稀疏特征的事实"通用；但对无 SAE 的模型不可直接迁移，通用性受假设 A1 限制 |

$$
\mathrm{Mean}=\frac{7+7+7+9+7}{5}=\frac{37}{5}=7.4 .
$$

> 评分说明：5 分为默认起点。所有高于 5 的分数均由机制推导支撑并标注 "mechanism-based，尚未实验确认"。Faster 与 Cheaper 的比较对象明确为 **A0（等参数量 LoRA SFT）**。未删除任何维度、未调整权重、未做跨 7.0 的四舍五入。

### 10.3 最终裁决

**Accept with Revisions**

### 10.4 必要修订（实施前必须完成）

1. **R1（阻断性）**：确认目标模型存在可用的冻结 SAE/字典。若不存在，必须先评估自训成本；成本不可接受时，退回到 §10.5 的回退基底，并**相应下调 Faster 至 4、重算 Mean**。
2. **R2（阻断性）**：先跑 §8.1 零训练步判别实验。若 $\mathcal{F}$ 中位数为 0 或 $\Delta m<1.0$，**停止本方案**，将负面结论写成诊断报告。
3. **R3**：通读 §9.2 全部最近邻正文，把 `PENDING` 升级为已核验，并补充逐条差异表。
4. **R4（主张边界）**：论文中**禁止**使用"知识删除/erasure/forgotten"；只允许"降低承诺点上旧答案的因果支持"与"特征级可审计抑制"。只有在 FC-3 的 EI 测试通过后，才可讨论更强措辞。
5. **R5**：在外部评审后端可用后补跑独立查新与评审，替换 §9.4 的 `REVIEW_UNAVAILABLE`。

### 10.5 已知限制与回退基底

- 若无 SAE：回退到在 retain 分布上对 $h^{(\ell)}$ 做的**非负矩阵分解或 PCA 字典**。此时"可人读特征"的主张大幅削弱，方案的差异化卖点退化为"中立坐标系 + 因果确认"，需重新评估 Higher 与 Broader。
- 本方案只在 $P_{\text{commit}}$ 单点干预，对**多 token 答案的后续 token 生成**无直接控制，依赖语言模型自身的连贯性。此为设计取舍，需在实验中测量其代价。
- 字典特征的多义性（polysemanticity）未被消除；假设 A1 的"中立"是相对的，不是绝对的。
