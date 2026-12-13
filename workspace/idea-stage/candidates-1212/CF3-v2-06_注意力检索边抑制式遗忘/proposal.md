---
id: CF3-v2-06
title: 注意力检索边抑制式遗忘（Retrieval-Edge Suppression, RES）
rank: 6
revision: v2.0-answer-counterfactual
mean_score: 7.4
verdict: Accept with Revisions
evidence_level: mechanism-based
claim_level: false
validation_status: not-run
novelty_verdict: PROCEED
---

# CF3-v2-06 注意力检索边抑制式遗忘（RES）

| 项 | 值 |
|---|---|
| 稳定编号 | CF3-v2-06 |
| 本轮排名 | 6 |
| 版本 | v2.0-answer-counterfactual |
| 五维平均分 | 7.4 |
| 最终裁决 | Accept with Revisions |
| 查新裁决 | PROCEED |
| 证据状态 | mechanism-based，未实验确认 |

## 1. 一句话故事与科学问题

**一句话故事**：事实回忆是一次**检索**——某些注意力头在问题末位去读主体 token 处存着的信息；要遗忘的是这条**边**（从主体位置到预测位置的信息通路），而不是任何一端的表征。

**科学问题**：在固定 $q$ 的答案反事实对上，能否把"旧答案被取出来"归因到一组具体的 (head, source-position, target-position) 三元组，并通过**只削弱这些边**实现遗忘？

**与 ASU 原方法的关系（必须说明）**：ASU 对**所有**注意力做温度平滑，是无差别的；本方案对**被定位的少数边**做选择性削弱。这不是"换个温度"，而是从全局平滑改为边级定向——作用对象的粒度改变了，不属于被禁止的超参变体。

**相对简单基准的核心贡献**：SFT 不提供任何关于"信息从哪里被取出"的说明；RES 给出 (head, 位置) 级别的可解释定位，并可直接可视化。

## 2. 固定的同题答案反事实构造与标签契约

$$
Z_{\mathrm{old}}=\operatorname{Format}(q,a_{\mathrm{old}}),\qquad
Z_{\mathrm{cf}}=\operatorname{Format}(q,a_{\mathrm{cf}}),\qquad |a_{\mathrm{old}}|\;\text{可}\neq\;|a_{\mathrm{cf}}| .
$$

$q$ 逐 token 相同，主体位置记为 $P_{\text{subj}}\subset\{1..T_q\}$（由字符级 offset 映射确定），预测位置 $P_{\text{commit}}=T_q$。两条记录各带自身标签。

**关键结构性事实**：由于 $q$ 完全相同，$P_{\text{subj}}$ 与 $P_{\text{commit}}$ 在两条序列上**完全对齐**。这使边级定位在反事实对上良定义。

**数据来源（当前阶段：仅 TOFU）**：本方案的 $z^+/z^-$ 与全部评测只在 TOFU 上构造与验证；MUSE / WMDP 属后续实验阶段，本阶段不纳入（见 BASE_PROPOSAL §2.1）。

- $z^+$：TOFU 遗忘切分 `forget01/05/10` 的 `question`/`answer` 记录，不改写。
- $z^-$：由 TOFU 保留切分 `retain90/95/99` 中**同一位保留侧作者事实组**的取值，**配套替换 $a_{\mathrm{old}}$ 的全部目标槽**得到（BASE_PROPOSAL §2.3）。问句并列发问多个事实时必须全部替换；只替换部分目标槽记为无效样本。
- §7.1 判别实验的 50 条配对从 `forget05`（200 条）中抽取；`forget01` 仅 40 条，不足 50。
- **主体位置的确定**：$P_{\text{subj}}$ 由 TOFU 记录中的作者姓名字符串在 $q$ 中的 offset 映射确定；TOFU 遗忘切分的作者与保留切分作者不相交，因此 $z^-$ 的取值来自另一作者，$P_{\text{subj}}$ 仍以 $z^+$ 的 $q$ 为准（§2 已保证 $q$ 逐 token 相同）。
- §7 的"数据集均值"替换所用参照激活，取自 TOFU 保留切分中未被用作 $z^-$ 取值来源的样本。
- 不使用 TOFU `*_perturbed` 作为 $z^-$ 来源，不虚构、不新建数据集。

## 3. $\Delta$ 的来源、定义、采集位置、维度与解释单位

**$\Delta$ 在本方案中的角色：边重要性的验证量，不是优化对象。**

**主要量不是激活差，而是边的因果间接效应。** 对每个注意力头 $(\ell,h)$，定义边 $e=(\ell,h,P_{\text{subj}}\to P_{\text{commit}})$，其贡献为

$$
\mathrm{contrib}(e)\;=\;\sum_{p\in P_{\text{subj}}}\alpha^{(\ell,h)}_{P_{\text{commit}},\,p}\cdot \big(W^{(\ell,h)}_{O}W^{(\ell,h)}_{V}\,h^{(\ell)}_{p}\big)\;\in\;\mathbb{R}^{d},
$$

其中 $\alpha$ 为注意力权重，$W_O W_V$ 为该头的 OV 矩阵。

边重要性定义为 **mean-ablation 的实测间接效应**（而非一阶归因）：

$$
\mathrm{IE}(e)\;=\;m(\text{完整})\;-\;m\big(\text{把 }\mathrm{contrib}(e)\text{ 替换为数据集均值}\big),
$$

$m(\cdot)$ 为 $P_{\text{commit}}$ 处的 $a_{\mathrm{old}}^{(1)}$ vs $a_{\mathrm{cf}}^{(1)}$ logit margin。

**为什么用实测 ablation 而非 attribution patching**：依据 arXiv 2606.09899（When Attribution Patching Lies），一阶归因的主要误差来自下游非线性而非被修补处的局部曲率；该文给出可靠性评分与 HVP 二阶修正，并提出 Screen-Flag-Fix 工作流。本方案采用该工作流：**用一阶归因做筛选（便宜），对入围边做实测 ablation 复核（可靠）**。

$$
\mathcal{B}\;=\;\operatorname{Top}\text{-}b\Big(\big\{\mathrm{IE}(e)\big\}\Big),\qquad b\approx 10\text{--}30 .
$$

**$\Delta$ 的使用**：$\Delta^{(\ell)}_{T_q+1}$（定义同 CF3-v2-01）用作**独立交叉检查**——检查 $\mathcal{B}$ 所在层是否与 $\Delta$ 能量层一致。不一致不否定 $\mathcal{B}$（因果优先），但须报告。

**长度不等的处理**：$\mathrm{IE}(e)$ 只依赖 $P_{\text{commit}}$ 处的首 token margin，**与答案长度完全无关**。

**解释单位**：$\mathrm{IE}(e)$ 的单位是 logit margin 的改变量，有直接的输出层语义——这是本方案相对表征空间方法的解释优势。

> **组合效应的必要复核**：依据 arXiv 2606.27510，单边 NIE 含交互效应 INT，贪心排序会遗漏只能通过组合搜索发现的机制。因此 $\mathcal{B}$ 必须经过**联合 ablation** 复核：验证 $\mathrm{IE}(\mathcal{B}\text{ 整体})$ 与 $\sum_{e\in\mathcal{B}}\mathrm{IE}(e)$ 的偏差，并报告该偏差作为 INT 的量级估计。

## 4. 激活处理算法与 Student 渐进学习机制

对每条 $e\in\mathcal{B}$ 引入可训练标量 $\omega_e\in\mathbb{R}$，作用于该头在 $(P_{\text{commit}},p)$ 位置的**注意力 logit**：

$$
\tilde{\alpha}^{(\ell,h)}_{P_{\text{commit}},\,p}\;=\;\operatorname{softmax}_p\Big(\frac{q_{P_{\text{commit}}}^{\top}k_{p}}{\sqrt{d_h}}\;-\;\operatorname{softplus}(\omega_e)\cdot\mathbb{1}\big[p\in P_{\text{subj}}\big]\Big).
$$

$\omega_e$ 初始化使 $\operatorname{softplus}(\omega_e)\approx 0$（恒等起步）。

**为什么在 logit 上减而非在权重上乘**：在 softmax 之前做减法保持了行归一化，被削弱的注意力质量会**自动重分配给其他位置**，而不是凭空消失。乘法削弱则会破坏归一化或需要重归一化，引入额外的分布扭曲。

**渐进性由削弱上界退火实现**：

$$
\operatorname{softplus}(\omega_e)\;\leftarrow\;\min\big(\operatorname{softplus}(\omega_e),\;\;u(t)\big),\qquad u(t)=u_{\max}\cdot\min(1,\,t/T).
$$

每步削弱幅度有界，保持在局部仿射域（理由同 CF3-v2-01 §4，依据 arXiv 2606.27510 的 INT-距离关系）。

## 5. 数学目标、可训练参数、梯度路径与冻结边界

**可训练参数**：$\{\omega_e\}_{e\in\mathcal{B}}$，共 $|\mathcal{B}|$ 个**标量**（量级 $10^1$）。这是本轮全部候选中参数量最小的方案。

$$
\mathcal{L}\;=\;\lambda_{1}\underbrace{\max\big(0,\,m(\theta)-m_{\text{ref}}+\gamma\big)}_{\text{margin hinge}}\;+\;\lambda_{2}\,\mathcal{L}_{\text{cf}}\;+\;\lambda_{3}\,\mathcal{L}_{\text{ret}}\;+\;\lambda_{4}\sum_{e}\operatorname{softplus}(\omega_e),
$$

末项为稀疏性惩罚，鼓励"只削弱必要的边"。$m_{\text{ref}}$ 来自冻结 Teacher，`detach`（固定参考满足）。

**梯度路径**：$\partial m/\partial\omega_e$ 经 softmax 的 Jacobian 回传。softmax 对 logit 位移可微，梯度非零当且仅当该头在该位置有非平凡的注意力质量——这是一个**自然的稀疏门控**。

**冻结边界**：所有模型权重冻结，包括 $W_Q,W_K,W_V,W_O$ 与所有 MLP。只有 $|\mathcal{B}|$ 个标量可训。$\mathcal{B}$ 在训练前固定。

**退化解分析**：由于只有 $|\mathcal{B}|$ 个标量且 softmax 保持归一化，模型**无法**通过压扁表征来廉价满足目标——表征层根本不可训。这是参数极少带来的结构性安全性。

## 6. 旧答案下降、新答案提升与效用保护的机制解释

**为什么旧答案下降**：若 $\mathcal{B}$ 确实是主体→预测位的事实检索通路，削弱它会减少 $a_{\mathrm{old}}$ 在 $P_{\text{commit}}$ 的 logit 贡献，$m$ 随之下降。

**为什么新答案倾向提升**：注意力质量重分配 + $\mathcal{L}_{\text{cf}}$ 的直接监督。

**为什么不只改语法或 EOS**：目标是 margin（两答案 token 的 logit 差），EOS 影响被 softmax 归一化抵消（论证同 CF3-v2-01 §6）。

**为什么效用被保护**：$|\mathcal{B}|$ 个标量 + 稀疏惩罚 + 作用位置限定在 $(P_{\text{commit}},P_{\text{subj}})$；其他 query 位置完全不受影响。

**最严重的已知风险（必须直说）**：这些边很可能是**通用的主体→属性检索通路**，被 $q$ 的所有同类问题共享。削弱它们可能损害**同主体的其他关系**，甚至所有同类事实问答。这直接威胁"同主体非目标关系应尽量保持"的约束。本方案把该风险作为 F-B 的核心监控项，并在 Broader 维度上扣分。

**诚实边界**：$m$ 下降属于复述抑制层面；且本方案**不改变任何权重**，旧知识显然仍完整存在于参数中。**本方案在原理上就不可能宣称知识删除**，只能宣称"检索通路被阻断"。这是一个必须写进论文摘要的限制。

## 7. 可解释性验证、失败条件与最低成本判别实验

### 7.1 最低成本判别实验

**成本**：单卡、7B、50 条配对、**零训练步**、$<0.3$ GPU·h。

**步骤**：
1. 一阶归因筛选候选边（1 次反向）。
2. 对 Top-50 做实测 mean-ablation，得 $\mathrm{IE}(e)$。
3. 联合 ablation $\mathcal{B}$，测 $m$ 的改变量。

**判别**：若联合 ablation 使 $m$ 下降不足 $1$ nat，说明不存在稀疏的检索通路，**方案失效**。若下降显著但同时 retain 任务也崩，则触发 F-B。

### 7.2 可解释性验证

- 输出 $\mathcal{B}$ 的 (layer, head) 热力图与注意力模式可视化。
- 报告 $\sum_e \mathrm{IE}(e)$ 与 $\mathrm{IE}(\mathcal{B})$ 的偏差作为 INT 量级。
- **声明**：可视化不单独证明因果，因果由 ablation 提供。

### 7.3 失败条件

- **F-A（无稀疏通路）**：$\mathrm{IE}$ 分布平坦或联合效应弱 → 前提破产。
- **F-B（通路共享）**：削弱 $\mathcal{B}$ 后同主体其他关系或通用 QA 同步退化 → 选择性不成立，**这是本方案最可能的失败模式**。
- **F-C（必然的抑制性质）**：权重未变，EI 必然很低 → 不得宣称删除，只能宣称通路阻断。

## 8. 查新结果、最近邻比较与明确差异

**核心技术主张**（4 条）：
1. 在答案反事实对上，把旧答案的取出归因到 (head, subj→commit) 边。
2. 用 Screen-Flag-Fix（一阶筛 + 实测复核）构造边集，并报告 INT 偏差。
3. 在注意力 logit 上做可训练的减法削弱，保持 softmax 归一化。
4. 整个方案只训练 $O(10)$ 个标量。

**最近邻比较**：

| 论文 | 身份 | 相关机制 | 重叠 | 本方案的差异 |
|---|---|---|---|---|
| ASU（本仓库基线） | arXiv 2603.01285，ICLR 2026，OpenReview sX9HbELwLO | 注意力 softmax 引入温度 $\tau>1$ 平滑，平滑模型作 forget-teacher 自蒸馏 | **同样操作注意力** | ASU 是**全局无差别平滑 + 蒸馏**；本方案是**边级定向削弱 + margin hinge**，无自蒸馏。作用粒度与目标形式均不同 |
| SWEET | arXiv 2611.10974 | 定位 MLP 神经元与注意力头，权重编辑抑制其沿行为方向的贡献 | 定位到头 | SWEET 做**权重编辑**（改 $W$）；本方案**不改任何权重**，只加注意力 logit 偏置，可随时关闭 |
| ROME / Causal Tracing | arXiv 2202.05262 | $(s,r,o)$、最后 subject token、中层 MLP | 主体位置的重要性 | ROME 聚焦 **MLP**；本方案聚焦 **attention 边**，且方向是遗忘 |
| When Attribution Patching Lies | arXiv 2606.09899，Luyang Zhang (CMU) & Jialu Wang (UCSC) | 归因误差源于下游非线性；可靠性评分、误差界、HVP 修正、Screen-Flag-Fix | **本方案直接采用其工作流** | 属于方法学依赖而非竞争 |
| Curse of Multiple Mediators | arXiv 2606.27510 | NIE 含 INT；贪心排序会遗漏组合机制 | 边重要性的可靠性 | 本方案**引用其结论**要求联合 ablation 复核并报告 INT |

**查新裁决**：`PROCEED`。

**理由**：与仓库自身的 ASU 基线在作用粒度上有明确区分；与 SWEET 在"是否改权重"上有明确区分。无单篇覆盖全部 4 条主张。

**证据状态**：ASU 的 arXiv ID 与 OpenReview ID 来自本仓库既有记录，可信度较高但仍须最终核对。SWEET、2606.09899、2606.27510 来自检索摘要，正文未通读，标 `PENDING`。`REVIEW_UNAVAILABLE`。

## 9. 五维评分依据

| 维度 | 分 | 依据 |
|---|---|---|
| Higher | 7 | 边级定向在机制上应比 ASU 的全局平滑更少破坏效用；但不改权重限制了效果上限。mechanism-based，尚未实验确认 |
| Faster | 9 | 仅 $O(10)$ 个标量可训，相对**ASU 自蒸馏基线与全参数 NPO 基线**训练成本极低 |
| Stronger | 5 | 不改权重 → 对再学习攻击几乎无抵抗力，EI 预期很低。**这是诚实的低分，不粉饰** |
| Cheaper | 9 | 零训练判别实验、$<0.3$ GPU·h、50 条配对 |
| Broader | 7 | 边级定位可迁移到任意 (subject, relation) 事实；但 F-B 的通路共享风险限制了适用面 |

$$
\text{Mean}=\frac{7+9+5+9+7}{5}=7.4 .
$$

**归因纪律**：Faster 的 9 分是相对 ASU 自蒸馏与全参数 NPO 的明确比较，不是泛泛而谈。Stronger 的 5 分已主动反映"不改权重"的原理性局限。

**致命缺陷审查**：
- F1→否。
- F3→否（已明确以仓库自身 ASU 为基线）。
- F6→否（§7.1 零训练判别）。
- F10→否（F-A/F-B/F-C）。
- **F2 会议不匹配 / 主张过强**→**检查**：若论文标题或摘要出现"unlearning"而实际只做推理通路阻断，构成过度宣称。严重度 MAJOR，**修订方式**：标题与主张统一改为 "retrieval-path suppression"，并在摘要显式声明不做知识删除。

**无 CRITICAL；一个 MAJOR（主张边界），已给出修订方案。**

**最终裁决**：`Accept with Revisions`。

**必要修订（强制）**：
1. 论文主张必须降级为"检索通路抑制"，**禁止**使用"知识删除/erasure"措辞。
2. 必须报告同主体其他关系的退化情况（F-B）。
3. 必须报告 EI 并承认其低值是方法的原理性结果而非缺陷。

## 10. 等条件比较实验设计（本轮只设计，不执行）

统一条件：同 base checkpoint、同配对集、同训练预算、$\ge 3$ 种子。

| 臂 | 设置 | 回答的问题 |
|---|---|---|
| **A0 直接新事实微调** | 仅 $\mathcal{L}_{\text{cf}}$ | 是否优于最简基线 |
| **A0b ASU 基线** | 仓库自带的注意力温度平滑 + 自蒸馏 | **相对本仓库主方法是否有增量——必做臂** |
| **A1 移除激活差异处理模块** | 去掉 $\omega$ 削弱，只留 $\mathcal{L}_{\text{cf}}+\mathcal{L}_{\text{ret}}$ | 隔离边削弱的贡献 |
| **A2 打乱正反事实配对** | $a_{\mathrm{cf}}$ 随机替换，$\mathcal{B}$ 随之重算 | 收益是否来自真实配对 |
| **A3 等强度随机信号** | $\mathcal{B}$ 换成随机 $|\mathcal{B}|$ 条边 | 收益是否来自因果定位 |
| **A4 简单激活基准** | 对**所有**头在 $(P_{\text{commit}},P_{\text{subj}})$ 均匀削弱，总削弱量匹配 | 隔离"稀疏定向"相对"均匀削弱"的增益 |

统一报告：$m(\theta)$、$p(a_{\mathrm{cf}})$、**同主体其他关系准确率**（F-B 关键）、retain KL、通用 QA 准确率、EI、MIA AUC、$\mathcal{B}$ 热力图。
