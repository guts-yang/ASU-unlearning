# CF3-01-A12 · 读后损失的参数迁移｜相关工作

[方案](PROPOSAL.md) · [验证协议](EXPERIMENT_PLAN.md) · [公共综述](../LITERATURE_REVIEW.md)

**判断对象**　用读入答案后的损失更新共享权重，检验未来训练信号对下一次生成前旧值支持的实际影响。

检索线索为 `cross token neural tangent kernel LLM learning dynamics`、`unlearning activation contrastive representation loss`、`hidden state leakage recovery`。以下按 arXiv 首发年和所读版本标识，定位到正文节或公式。检索范围有限，不能认定首创。

## 1. [A Kernel-Based View of Language Model Fine-Tuning](https://arxiv.org/abs/2210.05643)

Sadhika Malladi, Alexander Wettig, Dingli Yu, Danqi Chen, Sanjeev Arora（2022，arXiv:2210.05643） · [正文](https://arxiv.org/html/2210.05643)

§3.2 的定义 3.4 将 SGD 对应的经验神经切线核写为两个输入的参数梯度内积。§4 说明 Adam 的自适应缩放需另作处理。单步一阶式可直接由可微性得到，但把初始核用于整个训练过程，需要梯度特征近似固定。A12 不得把裸梯度符号当成任意优化器的更新符号。

## 2. [Learning Dynamics of LLM Finetuning](https://arxiv.org/abs/2407.10490)

Yi Ren, Danica J. Sutherland（2024，arXiv:2407.10490） · [正文](https://arxiv.org/html/2407.10490)

§3.1 式 (5) 对观察序列第 $m$ 个 token 的对数概率改变量，累加训练序列各位置经输出归一化导数、跨位置经验核和损失梯度传来的作用。其因果掩码只约束单次前向，训练后不同位置仍可经参数产生影响。

把观察输出改为生成前旧值分数 $S$，把训练信号改为读后差异 $\Delta_\theta$ 的平方损失，可得 $-\eta(\nabla_\theta S)^\top J_{\Delta,\theta}^\top\Delta_\theta$。这是该思路在混合输出上的局部特例。若同词异人也有相似内积，核能预测下降却无法支持特异性。

## 3. [Contrastive Representation Shaping for LLM Unlearning](https://arxiv.org/abs/2601.22028)

Haoran Tang, Rajiv Khanna（2026，arXiv:2601.22028） · [正文](https://arxiv.org/html/2601.22028)

§3.2 式 (1) 以遗忘样本及其改写或 dropout 视图作正对，保留样本作负对，将相似度排序正则附加到基础遗忘方法。这里的同题正反答案含冲突事实，不是同义增强。把两路的表征拉近可能只让模型变得不敏感，必须验证这种更新是否独立降低预测前旧值，而不依赖另一个直接打压旧值的损失。

## 4. [Do LLMs Really Forget? Hidden-State Leakage in Model Unlearning and How to Fix it](https://arxiv.org/abs/2609.36612)

Hadi Reisizadeh, Jiajun Ruan, Sijia Liu, Mingyi Hong（2026，arXiv:2609.36612） · [正文](https://arxiv.org/html/2609.36612)

§3.1 式 (6) 从不同隐藏层训练轻量解码器，并在留出遗忘样本上检查可恢复信息。可借鉴它区分行为变化与信息残留的做法。单条事实无法既训练解码器又提供独立测试，也不能把已读到职业的状态交给探针来证明模型原来能检索。该验证需要额外事实，当前只可作为后续审计。

## 区分实验与待查问题

首先固定参数化，在同样子空间比较只用正支、只用反支、对称读后损失和直接旧值损失。若最终用低秩适配器，须以其真实可训练参数重算内积。若两因子都初始化为零，双线性增量的一阶导数也为零。

方向筛选和结果检验分开。冻结后测另一原题及保护事实，按实际优化步的方向做有限差分。还要查是否已有用异质核预筛“隐藏表示损失到另一位置的输出行为”的单事实遗忘工作。

