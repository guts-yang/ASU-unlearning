# CF3-01-A08 · 逐层写入投影｜内部审查

[原方案](PROPOSAL.md) · [先例与检索词](RELATED_WORK.md) · [验证设计](EXPERIMENT_PLAN.md)

## 1　第一印象

**New Setting**。能否仅凭一次读后写入差找到在预测前已被使用的 MLP 轴？

## 2　致命缺陷先审

旧 A1 的无条件搬运失败要求新版本显示输入依赖的优势。可折叠的乘性衰减保留原生符号，与提示末位一次减常数不同。

**F1 MAJOR · 左投影写回已存在**　把论文问题限定为读后轴在生成前的功能复用。用同形随机轴、原始残差轴、目标梯度轴及全模块缩放排除一般抑制。

F1 对照为[Refusal in Language Models Is Mediated by a Single Direction](https://arxiv.org/abs/2406.11717)（Andy Arditi 等，2024）、[Reliable Unlearning Harmful Information in LLMs with Metamorphosis Representation Projection](https://arxiv.org/abs/2508.15449)（Chengcan Wu 等，2025）、[Preserving Utility in Continual LLM Unlearning via Orthogonal Projections](https://arxiv.org/abs/2610.40483)（Juan Belieni 等，2026）、[Steering Llama 2 via Contrastive Activation Addition](https://arxiv.org/abs/2312.06681)（Nina Panickssery 等，2023）。对象、干预、输入和任务的实质区别及可能重复处逐项见[查新记录](RELATED_WORK.md)。在所列检索范围内不作首创裁定。

## 3　生命周期与能力匹配

应用研究。以近两年相邻工作更新速度和技能类别估计，竞争窗口约 3–6 个月，初拟从验证到修稿 8–14 周。已有同快照的冻结前向和读出经验。周投入、团队及推导经验未报告，按黄灯规划，不能确认能按期投稿。

## 4　五维与项目专项

从 5 分起，1–10 分。下列均是机制推断，未由该方法实测确认。历史结果仅限定归因。

|维度|分|判断依据与应核查项|
|---|---:|---|
|Higher|6|确实有机会触及旧词写入，但衰减可能反号|
|Faster|9|两前向定轴，无反向和求解器|
|Stronger|5|未见轴对词根和语境稳定的依据|
|Cheaper|8|直接合并免额外训练，仍需保护验收|
|Broader|7|有输出投影的 MLP 可复用|
|数学与机制|9|逐点范数等式与合并均严格|
|局部到宏观|7|局部投影和终端同号需另测|
|效用可信度|5|无保护指标改善依据|
|简洁程度|9|一条轴和一次乘法足够|

优先检验 Faster 与 Cheaper。高分须经[分阶段实验](EXPERIMENT_PLAN.md)确认，不能当作相对收益。

## 5　是否可能改变研究范式

- **第一性原理**　是，直接问读到词以后涉及的轴是否也参与此前读出
- **被回避的难题**　部分，触及激活与权重落差
- **技术周期**　否，投影技术成熟
- **Hamming 问题**　部分，能快速消除一个常见前提

不足两项明确为是，按增量研究或方法对照定位。

## 6　可行性和最强反驳

|风险|级别及应对|
|---|---|
|单 H20|低，无反向|
|数据|中，需词面与意外度匹配|
|实现|低，核输出矩阵左乘|
|进度|低，先做前缀零写入检查|

**反方意见**　投影可能碰巧压低高范数通用输出轴。旧职位名不再出现，其他事实也开始失真。反之若干预被下一层恢复，观察到强局部投影仍然没有行为效果。

## 7　判定

**Accept with Revisions**　作为最快反证和低成本对照，须以跨原题的功能复用支撑研究价值。

1. 先看预测前是否实际写入
2. 固定衰减方向与同形消融
3. 验证全位置合并及母职

独立外审状态为 REVIEW_UNAVAILABLE。此处记录方案级内部反驳，未代表审稿人、会议或跨模型结论。
