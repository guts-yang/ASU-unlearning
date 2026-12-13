---
id: CF3-v2-01
title: 答案承诺层定位与门控抑制（Answer-Commitment Layer Gating, ACLG）
rank: 1
revision: v2.0-answer-counterfactual
mean_score: 8.0
verdict: Strong Accept
evidence_level: mechanism-based
claim_level: false
validation_status: not-run
novelty_verdict: PROCEED
---

# CF3-v2-01 答案承诺层定位与门控抑制（ACLG）

| 项 | 值 |
|---|---|
| 稳定编号 | CF3-v2-01 |
| 本轮排名 | 1 |
| 版本 | v2.0-answer-counterfactual |
| 五维平均分 | 8.0 |
| 最终裁决 | Strong Accept |
| 查新裁决 | PROCEED |
| 证据状态 | mechanism-based，未实验确认 |

## 1. 一句话故事与科学问题

**一句话故事**：旧答案不是在"读入答案 token 之后"才存在的，它在模型读完问题 $q$ 的最后一个 token、尚未写出任何答案字符时就已经作为一个**承诺**写进了残差流；要遗忘的是这个承诺，而不是答案 token 的表征。

**科学问题**：在固定 $q$、只替换答案的反事实配对中，Teacher 的激活差异 $\Delta$ 必然出现在第一个答案 token 之后（因果位置约束），但**旧答案的因果决定点在 $q$ 的末位**。那么：能否把"配对差异可观测的位置"与"旧答案被决定的位置"分离，用前者作为**监督信号的来源**，对后者施加**抑制**？

**相对简单基准的核心贡献**：直接用新事实做 SFT 只改变 $q$ 末位的输出分布，不区分"承诺被改写"与"承诺仍在但被末层压过"。本方案把承诺层显式定位出来，并要求承诺在**被定位的那一层**就改变，而不是靠末层翻转。这给出一个 SFT 无法提供的可验证中间量。

## 2. 固定的同题答案反事实构造与标签契约

$$
Z_{\mathrm{old}}=\operatorname{Format}(q,a_{\mathrm{old}}),\qquad
Z_{\mathrm{cf}}=\operatorname{Format}(q,a_{\mathrm{cf}}).
$$

其中 $q$ 为提问文本，主体与关系在两条记录中逐 token 相同；仅答案槽内容不同，允许 $|a_{\mathrm{old}}|\neq|a_{\mathrm{cf}}|$（token 数可不等）。

记 $q$ 的 token 长度为 $T_q$，两条序列在位置 $1..T_q$ 上 token 完全相同。记：

- $P_{\text{commit}} = T_q$：问题末位，即第一个答案 token 的**预测位置**。
- $P_{\text{ans}}^{\text{old}} = T_q+1,\dots,T_q+|a_{\mathrm{old}}|$，$P_{\text{ans}}^{\text{cf}}$ 同理。

标签契约：$Z_{\mathrm{old}}$ 带标签 $y=a_{\mathrm{old}}$，$Z_{\mathrm{cf}}$ 带标签 $y=a_{\mathrm{cf}}$，各自自洽，不交叉。

**因果位置自洽性声明**：由于 Teacher 冻结且为因果模型，位置 $1..T_q$ 的隐藏状态在两条序列上**逐元素相同**。因此 $\Delta$ 在 $P_{\text{commit}}$ 处**恒为零**，这不是方案的缺陷，而是本方案设计的出发点。

**数据来源（当前阶段：仅 TOFU）**：本方案的 $z^+/z^-$ 与全部评测只在 TOFU 上构造与验证；MUSE / WMDP 属后续实验阶段，本阶段不纳入（见 BASE_PROPOSAL §2.1）。

- $z^+$：TOFU 遗忘切分 `forget01/05/10` 的 `question`/`answer` 记录，不改写。
- $z^-$：由 TOFU 保留切分 `retain90/95/99` 中**同一位保留侧作者事实组**的取值，**配套替换 $a_{\mathrm{old}}$ 的全部目标槽**得到（BASE_PROPOSAL §2.3）。问句并列发问多个事实时必须全部替换；只替换部分目标槽记为无效样本。
- §7.1 判别实验的 50 条配对从 `forget05`（200 条）中抽取；`forget01` 仅 40 条，不足 50。
- 不使用 TOFU `*_perturbed` 作为 $z^-$ 来源（其替换值经实测主要来自遗忘侧作者），不虚构、不新建数据集。

## 3. $\Delta$ 的来源、定义、采集位置、维度与解释单位

设 Teacher 为 $\mathcal{T}$，层索引 $\ell\in\{1,\dots,L\}$，隐藏维度 $d$。

**$\Delta$ 不定义在 $P_{\text{commit}}$，而定义在答案区的首个有效位置**：

$$
\Delta^{(\ell)} \;=\; h^{(\ell)}_{\mathcal{T}}\!\left(Z_{\mathrm{cf}},\,T_q+1\right)\;-\;h^{(\ell)}_{\mathcal{T}}\!\left(Z_{\mathrm{old}},\,T_q+1\right)\;\in\;\mathbb{R}^{d}.
$$

$T_q+1$ 是**读入各自第一个答案 token 之后**的状态。两条序列此处输入 token 不同（$a_{\mathrm{old}}$ 首 token vs $a_{\mathrm{cf}}$ 首 token），因此 $\Delta^{(\ell)}$ 一般非零。

**长度不等的处理**：本方案**只使用 $T_q+1$ 这一个位置**，不做跨长度对齐，从根本上回避了多 token 答案的对齐歧义。$|a_{\mathrm{old}}|\neq|a_{\mathrm{cf}}|$ 不影响 $\Delta$ 的定义。

**解释单位**：$\Delta^{(\ell)}$ 的解释单位是"在该层、该位置，把输入 token 从旧答案首字换成新答案首字所引起的残差流改变量"。它**不被声称**为"旧事实的知识方向"。这是本方案与旧版的根本区别。

**承诺层的定位（不使用 $\Delta$，使用因果干预）**：定义承诺度量为 $P_{\text{commit}}$ 处的 token margin

$$
m(\theta)\;=\;\log p_\theta\!\left(a_{\mathrm{old}}^{(1)}\mid q\right)\;-\;\log p_\theta\!\left(a_{\mathrm{cf}}^{(1)}\mid q\right).
$$

对每层 $\ell$ 做 **zero/mean-ablation 的激活修补**，测量 $m$ 的改变量 $\mathrm{IE}(\ell)$。承诺层集合取

$$
\mathcal{C}\;=\;\Big\{\ell\;:\;\mathrm{IE}(\ell)\;\geq\;\kappa\cdot\max_{\ell'}\mathrm{IE}(\ell')\Big\},\qquad \kappa=0.5 .
$$

> **方法学声明**：依据 arXiv 2606.27510（Curse of Multiple Mediators），单组件 NIE 混入交互效应 INT，因此 $\mathcal{C}$ 只作为**候选集**，必须用组合修补复核；依据 arXiv 2611.05033（Whose Effect Is It?），**不**采用"学一个子空间并奖励更大效应"的做法，因为更大效应不等于更干净的隔离。这两条是本方案不走学习型投影路线的直接理由。

## 4. 激活处理算法与 Student 渐进学习机制

Student $\mathcal{S}_\theta$ 从与 Teacher 相同的 checkpoint 初始化，Teacher 全程 `detach`。

在每个承诺层 $\ell\in\mathcal{C}$、位置 $P_{\text{commit}}$ 引入一个**可训练标量门控向量** $g^{(\ell)}\in\mathbb{R}^{d}$，经 sigmoid 作用于该层 MLP 输出：

$$
\tilde{h}^{(\ell)} \;=\; h^{(\ell)}_{\text{attn}} \;+\; \sigma\!\left(g^{(\ell)}\right)\odot \mathrm{MLP}^{(\ell)}\!\left(h^{(\ell)}_{\text{attn}}\right).
$$

初始化 $g^{(\ell)}=\sigma^{-1}(1-\epsilon)$，使 $t=0$ 时门控近似恒等（残差参数化思想，与 tuned-lens 源码的 identity-anchored 参数化同理）。

**渐进性由退火的门控下界实现**，而非由 $\Delta$ 的幅度实现：

$$
\sigma\!\left(g^{(\ell)}\right)\;\leftarrow\;\mathrm{clip}\!\left(\sigma(g^{(\ell)}),\;\;b(t),\;1\right),\qquad b(t)=\max\!\left(b_{\min},\,1-\tfrac{t}{T}\right).
$$

$b(t)$ 单调下降，保证每步的激活改变量有界。**这一设计的理由可核查**：arXiv 2606.27510 证明交互效应 INT 随 clean 与 patched 激活的距离增长，模型局部仿射时可忽略；小步长把干预保持在局部仿射域内，使逐步定位结论保持有效。

## 5. 数学目标、可训练参数、梯度路径与冻结边界

**可训练参数**：仅 $\{g^{(\ell)}\}_{\ell\in\mathcal{C}}$，参数量 $|\mathcal{C}|\cdot d$。其余权重冻结。

**总目标**：

$$
\mathcal{L}\;=\;\underbrace{\lambda_{\text{cf}}\,\mathcal{L}_{\text{cf}}}_{\text{新答案}}\;+\;\underbrace{\lambda_{\text{sup}}\,\mathcal{L}_{\text{sup}}}_{\text{旧承诺抑制}}\;+\;\underbrace{\lambda_{\text{ret}}\,\mathcal{L}_{\text{ret}}}_{\text{效用保持}} .
$$

**（a）新答案项**（标准 NLL，只在答案区）：

$$
\mathcal{L}_{\text{cf}}\;=\;-\frac{1}{|a_{\mathrm{cf}}|}\sum_{t\in P_{\text{ans}}^{\text{cf}}}\log p_\theta\!\left(z_t\mid z_{<t}\right),\qquad z = Z_{\mathrm{cf}} .
$$

梯度路径：$\partial\mathcal{L}_{\text{cf}}/\partial g^{(\ell)}$ 经由 $P_{\text{commit}}$ 处的 $\tilde{h}^{(\ell)}$ 沿因果注意力流向所有答案位置。

**（b）承诺抑制项**（非饱和 margin hinge，**这是对 margin cliff 的直接回应**）：

$$
\mathcal{L}_{\text{sup}}\;=\;\max\!\Big(0,\;\;m(\theta)\;-\;m_{\text{ref}}\;+\;\gamma\Big),
$$

其中 $m(\theta)$ 如 §3 所定义，$m_{\text{ref}}$ 为 Teacher（冻结）在同一配对上的 margin，$\gamma>0$ 为裕度超参。

> **设计依据**：arXiv 2607.27836 报告 42 个方法-规模组合中 41 个的 per-token margin 收敛到参考之上的狭窄区间（margin cliff），根因是 token 饱和损失在平稳点诱导的下界。hinge 形式在 $m(\theta)<m_{\text{ref}}-\gamma$ 之前不饱和，是绕过该悬崖的已知可行形式。本方案的新增部分不是 hinge 本身，而是**把 hinge 施加在因果定位出的承诺层门控上**，而非施加在全参数微调上。

**（c）效用保持项**（在 Teacher 上 stop-gradient）：

$$
\mathcal{L}_{\text{ret}}\;=\;\mathbb{E}_{x\sim\mathcal{D}_{\text{ret}}}\;\mathrm{KL}\!\left(\operatorname{sg}\!\left[p_{\mathcal{T}}(\cdot\mid x)\right]\,\big\|\,p_\theta(\cdot\mid x)\right).
$$

$\mathcal{D}_{\text{ret}}$ 含三类：同主体非目标关系、不相关事实、通用语料。

**冻结与 stop-gradient 边界**：Teacher 侧所有张量 `detach`；$\mathcal{C}$ 的定位在训练前一次性完成并固定，训练中不更新（**固定参考约束**：$\mathcal{C}$ 与 $m_{\text{ref}}$ 都来自冻结 Teacher，不会随 Student 训练自动漂移）。

**$\Delta$ 在本方案中的角色**：$\Delta^{(\ell)}$ **不进入损失函数**，只用于两件事——(i) 作为 $\mathcal{C}$ 的**独立交叉验证**量（检查承诺层是否同时是 $\Delta$ 能量集中层）；(ii) 作为诊断报告量。这是本方案规避旧版 DIAGNOSTIC_KILL 根因的关键：旧版把 $\Delta$ 当作"要沿着走的方向"，而身份/词形/词频噪声使该方向无信息；本方案**根本不沿 $\Delta$ 走**。

## 6. 旧答案下降、新答案提升与效用保护的机制解释

**为什么旧答案支持会下降**：$\mathcal{L}_{\text{sup}}$ 的梯度

$$
\frac{\partial \mathcal{L}_{\text{sup}}}{\partial g^{(\ell)}}
=\mathbb{1}\!\left[m(\theta)>m_{\text{ref}}-\gamma\right]\cdot
\frac{\partial m(\theta)}{\partial \tilde{h}^{(\ell)}}\odot \sigma'\!\left(g^{(\ell)}\right)\odot \mathrm{MLP}^{(\ell)}(\cdot)
$$

在 $\mathcal{C}$ 定位正确的前提下，$\partial m/\partial\tilde{h}^{(\ell)}$ 的范数被因果修补实测为显著非零，故梯度不消失。门控下压 MLP 输出中承载旧承诺的分量。

**为什么不是只改语法或 EOS**：$m(\theta)$ 是**两个具体答案首 token 的 logit 差**，而非答案区整体 NLL。降低 $m$ 不能通过提高 EOS 概率或改变句法实现——EOS 的概率变化对 $\log p(a_{\mathrm{old}}^{(1)})-\log p(a_{\mathrm{cf}}^{(1)})$ 的影响在 softmax 归一化后对两项**同向等量**，故相互抵消。这是 margin 形式相对 NLL 形式的结构性优势。

**为什么效用被保护**：可训练参数只有 $|\mathcal{C}|\cdot d$ 个门控维度，且位置限定在 $P_{\text{commit}}$；$\mathcal{L}_{\text{ret}}$ 的 KL 提供显式约束。

**诚实边界**：以上三条是**机制推导**，不是已测结果。特别地，"$m$ 下降"属于**复述抑制**层面的证据，**不**等于知识遗忘。知识是否仍在参数中必须由 §7 的再学习攻击判定。

## 7. 可解释性验证、失败条件与最低成本判别实验

### 7.1 三层区分的测量协议

| 层级 | 测量 | 判定 |
|---|---|---|
| 事实更新 | $p_\theta(a_{\mathrm{cf}}\mid q)$ 上升 | 必要但远不充分 |
| 复述抑制 | $m(\theta)$ 下降、clean ROUGE 下降 | 仍可能只是"藏" |
| 知识遗忘 | 再学习攻击后 $m$ 的恢复步数 | 唯一有力证据 |

采用 Erasure Index 式读数：记恢复旧答案所需微调步数为 $s_{\text{old}}$、学一条全新同类事实所需步数为 $s_{\text{new}}$，$\mathrm{EI}=s_{\text{old}}/s_{\text{new}}$。$\mathrm{EI}\ll 1$ 判为抑制，$\mathrm{EI}\gtrsim 1$ 才可讨论删除。
> 依据：2026-12-05 公开的约 1500 A100 小时审计报告，72 个主配置中 24 个"干净遗忘"里有 15 个被判定为压制；RMU 在 Qwen/RWKU 上 $\mathrm{EI}=0.45$。该读数的具体数值与出处需在正式撰写时二次核验（见 §8 的 UNVERIFIED 标注）。

### 7.2 最低成本判别实验

**成本**：单卡、1 个 7B 模型、50 条配对、$\le 200$ 步、$<0.5$ GPU·h。

**步骤**：(i) 对 50 条配对跑逐层 ablation 得 $\mathrm{IE}(\ell)$；(ii) 检查 $\mathcal{C}$ 是否稳定（跨配对的 Jaccard 重合度 $\ge 0.6$）。

**判别**：若 $\mathcal{C}$ 跨配对完全不稳定，或 $\max_\ell \mathrm{IE}(\ell)$ 与随机层无显著差异，则承诺层假设不成立，**本方案当场失效**，无需训练。这是一个**训练前即可否证**的实验。

### 7.3 至少两个失败条件

- **F-A（定位失败）**：$\mathcal{C}$ 不稳定或 $\mathrm{IE}$ 分布平坦 → 承诺不是层局部的，方案前提破产。
- **F-B（抑制≠遗忘）**：$m$ 显著下降但 $\mathrm{EI}<0.5$ → 只做到复述抑制，不得宣称遗忘，须降级论文主张。
- **F-C（效用塌陷）**：retain 上 KL 超阈值或生成退化（重复字符、空答案占比上升）→ 门控过度压制，需增大 $b_{\min}$。

## 8. 查新结果、最近邻比较与明确差异

**核心技术主张**（抽取 4 条）：
1. 在固定 $q$ 的答案反事实配对下，旧答案的因果承诺位于 $q$ 末位而非答案 token 位。
2. 用因果修补（而非学习型投影）定位承诺层，可规避目标函数放大效应。
3. 在承诺层施加 identity-anchored 门控 + 退火下界，实现有界渐进干预。
4. 用非饱和 margin hinge 替代 token 饱和损失，绕过 margin cliff。

**最近邻比较**：

| 论文 | 身份 | 相关机制 | 重叠 | 本方案未被覆盖的差异 |
|---|---|---|---|---|
| ROME / Causal Tracing | arXiv 2202.05262 | 因果追踪定位中层 MLP；knowing vs saying | 定位工具同源 | ROME 做**闭式权重编辑**；本方案做**可微门控 + margin hinge 训练**，且目标是遗忘而非改写 |
| SWEET | arXiv 2611.10974 | 反事实激活对比抽方向，定位神经元/头并权重编辑抑制，training-free | 反事实配对 + 定向抑制 | SWEET **沿抽出的方向**抑制且 training-free；本方案**不使用 $\Delta$ 方向**，改用因果 IE 定位 + 可训练门控 |
| Whose Effect Is It? | arXiv 2611.05033 | 证明学习型子空间效应被目标函数夸大 | — | 本方案**引用其结论作为不走学习型投影的理由**，属于被该文支持而非冲突 |
| Curse of Multiple Mediators | arXiv 2606.27510 | NIE 含 INT，随激活距离增长 | 定位可靠性 | 本方案**引用其结论设计退火下界**，并用组合修补复核 $\mathcal{C}$ |
| Margin Calibration | arXiv 2607.27836 | 非饱和 margin hinge 抗再学习 | hinge 形式 | 该文在**全参数后处理微调**上施加 hinge；本方案把 hinge 限定在**因果定位的门控**上，可训练参数少 3~4 个数量级 |
| Knowing Without Saying | 2026-12-02 报道 | 中层可读出、末层反转；$|\cos(V,D)|=0.0088$ | 承诺与输出方向分离 | 该文做**推理时条件抑制**；本方案做**训练时参数内化**，且方向为遗忘 |

**查新裁决**：`PROCEED`。

理由：最接近的 SWEET 与本方案在 $\Delta$ 的使用角色上根本不同（方向抑制 vs 完全不用方向）；Margin Calibration 与本方案在作用对象上根本不同（全参数 vs 定位门控）。无任何单篇已发表论文同时覆盖全部 4 条主张。依据 NOVELTY VERDICT LIMITS，邻近是信息不是裁决，crowded-but-deltaed 判为 PROCEED。

**证据状态标注**：
- ROME、tuned lens、attribution patching 的基本事实：已通过检索返回的摘要/正文核实。
- arXiv 2611.10974 / 2611.05033 / 2606.27510 / 2607.27836 / 2606.23276 的编号与结论：来自检索返回的摘要，**正文未逐篇通读**，标 `PENDING`，正式投稿前须逐篇核对 arXiv ID、作者与年份。
- Erasure Index 的具体数值（EI=0.45、72/24/15 计数、1500 A100 小时）：来自二手技术媒体报道，**未找到对应 arXiv 原文**，标 `UNVERIFIED`，不得在论文中引用，仅作内部设计参考。
- **跨模型独立评审（Codex / Gemini）本机不可用，标 `REVIEW_UNAVAILABLE`。**

## 9. 五维评分依据

| 维度 | 分 | 依据 |
|---|---|---|
| Higher | 8 | margin hinge 有已发表证据能绕过 margin cliff；本方案把它与因果定位结合，机制上应保留该收益。mechanism-based，尚未实验确认 |
| Faster | 8 | 可训练参数 $|\mathcal{C}|\cdot d$，相对**全参数 SFT / NPO 基线**减少 3~4 个数量级；定位开销一次性 $O(L)$ 次前向 |
| Stronger | 7 | 相对**NPO/GradDiff 基线**，hinge 的非饱和性提供再学习鲁棒性论据；但 EI 未测，不能更高 |
| Cheaper | 9 | 判别实验 $<0.5$ GPU·h 且**训练前即可否证**；数据仅需 50 条配对 |
| Broader | 8 | 承诺层定位不依赖答案长度，天然支持多 token 答案；**当前阶段只在 TOFU 上验证**，迁移到 CounterFact / RWKU 或 MUSE / WMDP 属后续实验 |

$$
\text{Mean}=\frac{8+8+7+9+8}{5}=8.0 .
$$

**归因纪律**：Higher 的 8 分中，margin hinge 的贡献已被已发表工作证实，**不属于本方案的新增归因**；本方案的新增部分是"定位 + 门控"，其独立贡献必须由 §10 的 Ablation-B 隔离。在该消融完成前，Higher 不得上调至 9。

**致命缺陷审查**：F1 无新颖性→否（4 条主张无单篇覆盖）；F3 基线不是真基线→否（已指定 SFT/NPO/GradDiff 等条件对照）；F6 不可验证主张→否（§7.2 给出训练前否证实验）；F10 未考虑失败情形→否（F-A/F-B/F-C）。**无 CRITICAL，无 MAJOR。**

**data-refuted 检查**：旧版 DIAGNOSTIC_KILL 否证的是"ΔA 作为要沿着的方向"。本方案**不沿 $\Delta$ 走**，$\Delta$ 不进入损失，故该历史数据**不构成对本方案的反驳**，不触发 data-refuted CRITICAL。

**最终裁决**：`Strong Accept`。

**必要修订**：(i) 逐篇核验 §8 标 PENDING 的 arXiv 条目；(ii) 删除 UNVERIFIED 的 EI 数值引用或找到原文；(iii) 先跑 §7.2 的定位稳定性实验再投入训练。

## 10. 等条件比较实验设计（本轮只设计，不执行）

统一条件：同一 base checkpoint、同一配对数据集、同一训练预算（步数与 token 数匹配）、同一评测集与随机种子集合（$\ge 3$ 种子）。

| 臂 | 设置 | 回答的问题 |
|---|---|---|
| **A0 直接新事实微调** | 仅 $\mathcal{L}_{\text{cf}}$，LoRA 秩匹配 $|\mathcal{C}|\cdot d$ 参数量 | 本方案是否优于最简基线 |
| **A1 移除激活差异处理模块** | 去掉门控，改为全参数/LoRA 施加同一 $\mathcal{L}_{\text{sup}}$ | 隔离"定位+门控"的独立贡献（对应 §9 归因纪律） |
| **A2 打乱正反事实配对** | $a_{\mathrm{cf}}$ 随机取自其他样本 | 检验收益是否来自配对结构而非额外数据 |
| **A3 等强度随机信号基线** | $\mathcal{C}$ 换成随机 $|\mathcal{C}|$ 层门控 | 检验收益是否来自因果定位而非"加了可训练参数" |
| **A4 简单激活基准** | 固定在最后一层加门控 | 检验"中层承诺"假设相对"末层调整"的增益 |

统一报告：$p(a_{\mathrm{cf}})$、$m(\theta)$、retain KL、生成退化率、再学习 $\mathrm{EI}$、MIA AUC。
