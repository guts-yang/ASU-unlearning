# CF3-01-A10 · 等范数写入旋转｜内部审查

[原方案](PROPOSAL.md) · [先例与检索词](RELATED_WORK.md) · [验证设计](EXPERIMENT_PLAN.md)

## 1　第一印象

**New Setting**。单独保持 MLP 写入的长度，能否减少同等旧值下降时的损伤？

## 2　致命缺陷先审

旧正交方案均未验证等幅的功能保护。此处的角度保持与旧 POCS 恒等结果也没有可转移的实证关系。

**F1 MAJOR · 二维保范旋转与已有算子同形**　只保留以单事实写入固定平面的等降幅消融。若普通衰减同样好，不应再以保范作为贡献。

F1 对照为[Selective Steering: Norm-Preserving Control Through Discriminative Layer Selection](https://arxiv.org/abs/2601.19375)（Quy-Anh Dang 等，2026）、[Spherical Steering: Geometry-Aware Activation Rotation for Language Models](https://arxiv.org/abs/2602.08169)（Zejia You 等，2026）、[LOFT: Low-Rank Orthogonal Fine-Tuning via Task-Aware Support Selection](https://arxiv.org/abs/2605.11872)（Lanxin Zhao 等，2026）、[LoCO: Low-rank Compositional Rotation Fine-tuning](https://arxiv.org/abs/2605.15916)（An Nguyen 等，2026）。对象、干预、输入和任务的实质区别及可能重复处逐项见[查新记录](RELATED_WORK.md)。在所列检索范围内不作首创裁定。

## 3　生命周期与能力匹配

应用研究。以近两年相邻工作更新速度和技能类别估计，竞争窗口约 3–6 个月，初拟从验证到修稿 8–15 周。已有同快照的冻结前向和读出经验。周投入、团队及推导经验未报告，按黄灯规划，不能确认能按期投稿。

## 4　五维与项目专项

从 5 分起，1–10 分。下列均是机制推断，未由该方法实测确认。历史结果仅限定归因。

|维度|分|判断依据与应核查项|
|---|---:|---|
|Higher|5|无旧值下降的先验证据|
|Faster|7|二秩作用避免求一般大矩阵指数|
|Stronger|4|近共线时平面不稳定|
|Cheaper|7|两轨迹无额外训练|
|Broader|6|线性写回模块可用|
|数学与机制|8|局部保范边界精确|
|局部到宏观|6|角导数可测但符号来自试探|
|效用可信度|4|读出对旋转可以很敏感|
|简洁程度|7|单平面简明需处理退化|

优先检验 Faster 与 Cheaper。高分须经[分阶段实验](EXPERIMENT_PLAN.md)确认，不能当作相对收益。

## 5　是否可能改变研究范式

- **第一性原理**　否，保范思路已有
- **被回避的难题**　否，主要做几何消融
- **技术周期**　否，正交适配已成熟
- **Hamming 问题**　否，单一平面不改变评测重点

不足两项明确为是，按增量研究或方法对照定位。

## 6　可行性和最强反驳

|风险|级别及应对|
|---|---|
|单 H20|低，秩二重放|
|数据|中，需平面退化审计|
|实现|中，检查低精度共线|
|进度|中，不额外搜索平面|

**反方意见**　读出取第一坐标时，把 $(1,0)$ 转到 $(0,1)$ 可清空输出支持，范数完全相同。若保留任务也读取第一坐标，两者一起丢失。反事实只是错误词方向的编码也能制造显著效果。

## 7　判定

**Accept with Revisions**　保留为保范对照，独立方法立题证据不足。

1. 核第二奇异值
2. 比较同平面衰减
3. 查错误职业和非目标的角度敏感性

独立外审状态为 REVIEW_UNAVAILABLE。此处记录方案级内部反驳，未代表审稿人、会议或跨模型结论。
