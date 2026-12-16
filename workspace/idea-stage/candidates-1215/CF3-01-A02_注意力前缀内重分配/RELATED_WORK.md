# CF3-01-A02 · 注意力前缀内重分配｜相关工作

[方案](PROPOSAL.md) · [验证协议](EXPERIMENT_PLAN.md) · [公共综述](../LITERATURE_REVIEW.md)

**判断对象**　对注意力写入先限制在两路共享的前缀，分清进入这片前缀的总质量和前缀内部的相对偏好。

检索线索为 `QK Value causal patching function vectors`、`attention redistribution value contribution weights`、`token relation modulation unlearning`。以下按 arXiv 首发年和所读版本标识，定位到正文节或公式。检索范围有限，不能认定首创。

## 1. [How Few-Shot Examples Add Up: A Causal Decomposition of Function Vectors in In-Context Learning](https://arxiv.org/abs/2605.16591)

Entang Wang, Yiwei Wang, Aleksandra Bakalova, Michael Hahn（2026，arXiv:2605.16591） · [正文](https://arxiv.org/html/2605.16591)

§4 的 Q/K/V Patching 分别替换 Query、Key 或 Value，检验上下文化如何改变少样本示例的聚合。给定同一 Query 换 Key 与保留 Key 换 Query 回答不同问题，适合用作因子对照。其任务中示例本身能变，A02 的共同前缀各位置 K、V 理论上相同。这里不能通过互换那段 K/V 宣称找到关系路径，交换结果应当是零。

## 2. [Contribution Weights: A Geometrical Analysis of Self-Attention Transformers](https://arxiv.org/abs/2606.07604)

Harry Jake Cunningham, Nicola Muca Cirone（2026，arXiv:2606.07604） · [正文](https://arxiv.org/html/2606.07604)

§4.2 式 (8)–(9) 对单头输出 $o=\sum_j a_jv_j$，按 $\langle o,a_jv_j\rangle/\lVert o\rVert^2$ 衡量非零合向量方向上的有符号份额。该份额能显示抵消，却没有刻画下游预测的因果作用。故本题在同一输出坐标中比较加权 Value 差，另测实际旧值变化。若前缀内所有 Value 相同，重新分配权重不会改变其条件均值。

## 3. [A Token Rendering Perspective on Large Language Model Unlearning](https://arxiv.org/abs/2612.04837)

Hui Zhang, Wenxing Chen, Xiaojing Chen, Ming Jin, Aming Wu, Wan Jiang, Richang Hong（2026，arXiv:2612.04837） · [正文](https://arxiv.org/html/2612.04837)

§4.1 式 (4) 在原始注意力分数 $s_{ij}$ 上减去可学关系深度 $\Gamma_{ij}$ 后对整行作 softmax，借词簇间共享深度控制关系传递。其操作同样会令未直接改变的边随归一化而变化。

A02 只用同题读后前缀条件分布提名头，尝试在预测前缩放所选 QK。整头缩放会同时影响组间质量与组内相对量，不能等同于只删组内分量。需要独立固定总质量的诊断对照。

## 区分实验与待查问题

对比[历史 BRCD](../../archive/CF3-01/CF3-01_proposal_v1.1_subject-replacement_archived.md)，旧方案先分注意力与 Value 的变化。现在对相同前缀那部分 Value 差严格为零，剩余路由仍可按 $a_j=m\pi_j$ 分成总量 $m$ 与条件比例 $\pi_j$。读后新增 token 会抢走整片前缀的质量，即使这时 $\pi$ 完全不变，也会出现大的路由差。

让总量改变与组内重分配分别发生，另测固定 QK 温度和随机同规模头。若只有总量有预测效应，撤回重分配解释。需再查条件注意力归一化在知识路由干预和中介分析中的同构方法。

