# CF3-01-A06 · 下游补偿阻断｜内部审查

[原方案](PROPOSAL.md) · [先例与检索词](RELATED_WORK.md) · [验证设计](EXPERIMENT_PLAN.md)

## 1　第一印象

**Novel Problem**。早改之后是否存在可以单独撤销的、以恢复旧值为功能的晚层反应？

## 2　致命缺陷先审

旧晚层反转仅观察静态走势，不能判断干预诱发性。既有 4/11 也没有测试这个条件量。

**F6 MAJOR · 干净写入是一种推理时不可得的参照**　将钳回与实际参数修正分开，做晚层单改和组合四格。不能复现时只发表条件响应诊断。

F1 对照为[The Hydra Effect: Emergent Self-repair in Language Model Computations](https://arxiv.org/abs/2307.15771)（Thomas McGrath 等，2023）、[LLM Layers Immediately Correct Each Other](https://arxiv.org/abs/2609.07876)（Arjun Patrawala 等，2026）、[Conditional Co-Ablation: Recovering Self-Repair Backups in Transformer Circuits](https://arxiv.org/abs/2607.01940)（Zhiren Gong 等，2026）、[Measuring the Depth of LLM Unlearning via Activation Patching](https://arxiv.org/abs/2605.24614)（Jaeung Lee 等，2026）。对象、干预、输入和任务的实质区别及可能重复处逐项见[查新记录](RELATED_WORK.md)。在所列检索范围内不作首创裁定。

## 3　生命周期与能力匹配

前沿探索。以近两年相邻工作更新速度和技能类别估计，竞争窗口约 3–9 个月，初拟从验证到修稿 14–24 周。已有同快照的冻结前向和读出经验。周投入、团队及推导经验未报告，按黄灯规划，不能确认能按期投稿。

## 4　五维与项目专项

从 5 分起，1–10 分。下列均是机制推断，未由该方法实测确认。历史结果仅限定归因。

|维度|分|判断依据与应核查项|
|---|---:|---|
|Higher|7|若晚层确在补回则可直接测得额外降幅|
|Faster|4|要重算受扰与干净轨迹|
|Stronger|7|能检测静态抑制漏掉的补偿，需验证泛化|
|Cheaper|5|无净成本优势依据|
|Broader|7|多数残差网络可定义干净分支|
|数学与机制|8|精确对照和因果读出可复核|
|局部到宏观|7|能说明重放行为但参数版不等价|
|效用可信度|5|无证据说明通用纠错未受损|
|简洁程度|5|引入干净参照与折叠两关|

优先检验 Higher 与 Stronger。高分须经[分阶段实验](EXPERIMENT_PLAN.md)确认，不能当作相对收益。

## 5　是否可能改变研究范式

- **第一性原理**　是，质疑层贡献在干预后不变
- **被回避的难题**　是，处理效应恢复
- **技术周期**　否，替换工具既有
- **Hamming 问题**　部分，若能识别恢复来源将改变审计方式

至少两项明确为是，有改写研究问题的潜力。

## 6　可行性和最强反驳

|风险|级别及应对|
|---|---|
|单 H20|中，缓存选定位置|
|数据|中，匹配其他高置信题|
|实现|高，必须只替换分支|
|进度|高，先放弃内化承诺|

**反方意见**　钳回造成不自然的隐藏状态搭配。额外下降可能来自破坏通用纠错或归一化，不代表目标知识恢复。若所有高概率问答均出现同样反应，限制为通用自修复。

## 7　判定

**Accept with Revisions**　定位为首选路线遇到补偿时的后续诊断，不能默认晚层要动。

1. 确认早期功能变化
2. 做真实及错配钳回
3. 验证无需干净轨迹的联合参数动作

独立外审状态为 REVIEW_UNAVAILABLE。此处记录方案级内部反驳，未代表审稿人、会议或跨模型结论。
