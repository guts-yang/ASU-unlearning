# CF3-01-A07 · 双层协同消融｜内部审查

[原方案](PROPOSAL.md) · [先例与检索词](RELATED_WORK.md) · [验证设计](EXPERIMENT_PLAN.md)

## 1　第一印象

**Novel Problem**。若两个头互为备份，按单层正边际挑选会不会系统性漏掉最佳组合？

## 2　致命缺陷先审

旧版挑唯一候选的失败没有检查同一干预下的成对交互。不能借此宣称过去失败就是冗余导致。

**F1 MAJOR · 条件共同消融已有直接先例**　只检验从读后写入差盲选头对能否提升等预算协同命中和留出保护。比较随机头对与已知共同消融规则。

F1 对照为[The Curse of Multiple Mediators: Hidden Interaction Effects in Activation Patching](https://arxiv.org/abs/2606.27510)（Sankaran Vaidyanathan 等，2026）、[Conditional Co-Ablation: Recovering Self-Repair Backups in Transformer Circuits](https://arxiv.org/abs/2607.01940)（Zhiren Gong 等，2026）、[The Hydra Effect: Emergent Self-repair in Language Model Computations](https://arxiv.org/abs/2307.15771)（Thomas McGrath 等，2023）、[Does Circuit Analysis Interpretability Scale? Evidence from Multiple Choice Capabilities in Chinchilla](https://arxiv.org/abs/2307.09458)（Tom Lieberum 等，2023）。对象、干预、输入和任务的实质区别及可能重复处逐项见[查新记录](RELATED_WORK.md)。在所列检索范围内不作首创裁定。

## 3　生命周期与能力匹配

前沿探索。以近两年相邻工作更新速度和技能类别估计，竞争窗口约 3–9 个月，初拟从验证到修稿 14–22 周。已有同快照的冻结前向和读出经验。周投入、团队及推导经验未报告，按黄灯规划，不能确认能按期投稿。

## 4　五维与项目专项

从 5 分起，1–10 分。下列均是机制推断，未由该方法实测确认。历史结果仅限定归因。

|维度|分|判断依据与应核查项|
|---|---:|---|
|Higher|7|联合项可能揭示单消融无法达到的效果|
|Faster|4|枚举二次增长|
|Stronger|6|干预可撤销和替代路径可检验|
|Cheaper|5|未见数据成本优势|
|Broader|6|可换多头架构，成对假设有限|
|数学与机制|8|四格积分对应明确|
|局部到宏观|7|直接量测终点但读出曲率混杂|
|效用可信度|4|头对共同破坏一般功能的风险大|
|简洁程度|6|固定一对清楚，扩展搜索复杂|

优先检验 Higher 与 Stronger。高分须经[分阶段实验](EXPERIMENT_PLAN.md)确认，不能当作相对收益。

## 5　是否可能改变研究范式

- **第一性原理**　是，挑战单层有效才入选
- **被回避的难题**　部分，正面处理冗余但已有方法
- **技术周期**　否，双因素检验成熟
- **Hamming 问题**　部分，若复现可改变筛层策略

不足两项明确为是，按增量研究或方法对照定位。

## 6　可行性和最强反驳

|风险|级别及应对|
|---|---|
|单 H20|中，限制候选对|
|数据|高，搜索与验证需分簇|
|实现|中，区分头和输出分块|
|进度|高，先验只检一对|

**反方意见**　模型在接近确定的词上，两个可加的 logit 扰动通过 softmax 也会给出强概率交互。甚至 log-odds 中其他词的 log-sum-exp 也会产生曲率。另算原始成对 logit 差，不能以其代替绝对支持。

## 7　判定

**Accept with Revisions**　仅在怀疑替代通路时启用。不能把非加性直接命名为知识协同。

1. 固定头对
2. 分开检验三种读出尺度
3. 比较等总能量强单头和错配

独立外审状态为 REVIEW_UNAVAILABLE。此处记录方案级内部反驳，未代表审稿人、会议或跨模型结论。
