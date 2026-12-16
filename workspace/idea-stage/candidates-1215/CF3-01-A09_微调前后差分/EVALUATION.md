# CF3-01-A09 · 微调前后差分｜内部审查

[原方案](PROPOSAL.md) · [先例与检索词](RELATED_WORK.md) · [验证设计](EXPERIMENT_PLAN.md)

## 1　第一印象

**New Setting**。训练历史能否比单模型轨迹提供更可靠的可撤回部位？

## 2　致命缺陷先审

现有 7B 读后报告没有测确切父检查点，不能从官方模型名推断两份权重一定可比。

**F5 MAJOR · 同源起点与坐标相容性尚缺证据**　先核训练谱系和 tokenizer，再在未编辑输入比较坐标漂移。无法核实即停止，不以其他同规模模型凑数。

F1 对照为[Unmerge: Efficient Machine Unlearning via Task Arithmetic](https://arxiv.org/abs/2609.38895)（Haoran Tang 等，2026）、[Per-parameter Task Arithmetic for Unlearning in Large Language Models](https://arxiv.org/abs/2601.22030)（Chengyi Cai 等，2026）、[Measuring the Depth of LLM Unlearning via Activation Patching](https://arxiv.org/abs/2605.24614)（Jaeung Lee 等，2026）、[How Far Should Unlearning Go? Reference-Calibrated LLM Unlearning with Retain-Only Proxies](https://arxiv.org/abs/2612.03711)（Ran Chen 等，2026）。对象、干预、输入和任务的实质区别及可能重复处逐项见[查新记录](RELATED_WORK.md)。在所列检索范围内不作首创裁定。

## 3　生命周期与能力匹配

前沿探索。以近两年相邻工作更新速度和技能类别估计，竞争窗口约 3–9 个月，初拟从验证到修稿 14–26 周。已有同快照的冻结前向和读出经验。周投入、团队及推导经验未报告，按黄灯规划，不能确认能按期投稿。

## 4　五维与项目专项

从 5 分起，1–10 分。下列均是机制推断，未由该方法实测确认。历史结果仅限定归因。

|维度|分|判断依据与应核查项|
|---|---:|---|
|Higher|5|无证据表明回滚单列会降旧值|
|Faster|5|扫描位置和加载模型后无净加速依据|
|Stronger|5|参照更换后的稳定性未知|
|Cheaper|3|多一个确定来源的检查点|
|Broader|5|跨领域取决于历史权重可得性，暂无推广依据|
|数学与机制|7|权重与输入差精确，分摊次序不唯一|
|局部到宏观|6|回滚可执行但选列符号未知|
|效用可信度|4|全数据训练混合其他作者|
|简洁程度|6|列插值简单，检查点对齐难|

优先检验 Higher 与 Faster。高分须经[分阶段实验](EXPERIMENT_PLAN.md)确认，不能当作相对收益。

## 5　是否可能改变研究范式

- **第一性原理**　部分，使用学习历史
- **被回避的难题**　否，任务算术已有
- **技术周期**　否，历史检查点并非新条件
- **Hamming 问题**　部分，明确训练增量来源有价值

不足两项明确为是，按增量研究或方法对照定位。

## 6　可行性和最强反驳

|风险|级别及应对|
|---|---|
|单 H20|中，串行加载|
|数据|高，先查来源与访问|
|实现|高，核坐标与检查点精度|
|进度|高，缺父模型即暂停|

**反方意见**　坐标漂移足以产生很大的跨检查点差，但由下游逆变换完全抵消。另一反例是该列只让所有训练答案更流畅。

## 7　判定

**Accept with Revisions**　仅保留来源可验证时的诊断。没有达到 7 分的五维主轴，暂不单独立题。

1. 核父检查点
2. 比较两种参考顺序
3. 对照按参数变化大小回滚

独立外审状态为 REVIEW_UNAVAILABLE。此处记录方案级内部反驳，未代表审稿人、会议或跨模型结论。
