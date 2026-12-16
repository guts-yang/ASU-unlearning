# CF3-01-A07 · 双层协同消融｜相关工作

[方案](PROPOSAL.md) · [验证协议](EXPERIMENT_PLAN.md) · [公共综述](../LITERATURE_REVIEW.md)

**判断对象**　两层分别改变都不起效时，联合改变能否对同一事实产生额外、可迁移的作用。这个问题已有专门研究，四格计算本身不构成贡献。

检索线索为 `activation patching multi-component interactions`、`conditional co-ablation backup`、`joint ablation circuit synergy`。以下按 arXiv 首发年和所读版本标识，定位到正文节或公式。检索范围有限，不能认定首创。

## 1. [The Curse of Multiple Mediators: Hidden Interaction Effects in Activation Patching](https://arxiv.org/abs/2606.27510)

Sankaran Vaidyanathan, David Arbour, Aaron Mueller, Scott Niekum, David Jensen（2026，arXiv:2606.27510） · [正文](https://arxiv.org/html/2606.27510)

§3 命题 3.1 区分不同补丁方向与旁路交互。§4 定理 4.1 式 (2) 把组合补丁效应写成单元效应与所有高阶交互之和。令 $D(C)=Y(\emptyset)-Y(C)$，二阶项就是 $D(\{i,j\})-D(\{i\})-D(\{j\})$。这直接覆盖本候选的代数部分。

多项之和精确只针对给定操作和响应尺度。以概率、对数概率或对数几率为响应，交互可不同。若只有概率饱和区出现突然跌落，应先检查尺度造成的假协同。

## 2. [Conditional Co-Ablation: Recovering Self-Repair Backups in Transformer Circuits](https://arxiv.org/abs/2607.01940)

Zhiren Gong, He Lu, Tiantong Wang, Yichi Zhang, Yixin Wang, Zihao Zeng, Ming Xiao, Chau Yuen, Wei Yang Bryan Lim（2026，arXiv:2607.01940） · [正文](https://arxiv.org/html/2607.01940)

§2.1 计算 $\mathcal E(z_S-z_{S\cup\{u\}})-\mathcal E(z_0-z_{\{u\}})$，用无标签幅度衡量一个组件在主集合被移除后的重要性增长。把幅度换成方向明确的标量差、令主集合只有一层，就和本题的二因素交互十分接近。

A07 必须证明读后提名能在**相同搜索预算**下富集旧事实特异的有效组合，且两者可并入参数。单独展示一对组合有效，仍可能完全是穷举的结果。

## 3. [The Hydra Effect: Emergent Self-repair in Language Model Computations](https://arxiv.org/abs/2307.15771)

Thomas McGrath, Matthew Rahtz, Janos Kramar, Vladimir Mikulik, Shane Legg（2023，arXiv:2307.15771） · [正文](https://arxiv.org/html/2307.15771)

§2.4–2.5 以重采样消融与直接读出不一致解释自修复。后续层会对上游状态改变作出响应。A07 不必将交互归因于修复。即使下游从未自适应，两个独立写入也可能经一个非线性输出函数产生交互。要讨论“备份路径”，需额外看到晚层响应被前层改变及其单独替换的证据。

## 4. [Does Circuit Analysis Interpretability Scale? Evidence from Multiple Choice Capabilities in Chinchilla](https://arxiv.org/abs/2307.09458)

Tom Lieberum, Matthew Rahtz, János Kramár, Neel Nanda, Geoffrey Irving, Rohin Shah, Vladimir Mikulik（2023，arXiv:2307.09458） · [正文](https://arxiv.org/html/2307.09458)

§2.3.1 将注意力头或 MLP 在特定位置视作节点，并以不同样本的激活干预节点或边。可借鉴区分整节点操作和指定传播边的操作。在两个整层上做干预只估计组合总效应，不能由此断言发现二者之间唯一的信息通路。

## 区分实验与待查问题

除了干净、只改前、只改后、共同改四格，还要给最佳单层相同总预算。否则两层仅仅有两倍剂量。可固定总剂量沿单层分别补齐，检查是否仍有必要使用两层。对读后提名和随机配对重复完全相同的挑选过程，用未参与搜索的问法确认，记录全部尝试包括失败对。

需要进一步查条件共同消融是否已有以事实级方向筛对、在同值异人上测差异并部署双层权重更新的版本。没有这些区分，本候选应定位为交互诊断。

