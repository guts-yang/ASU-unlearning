# CF3-01-A10 · 等范数写入旋转｜相关工作

[方案](PROPOSAL.md) · [验证协议](EXPERIMENT_PLAN.md) · [公共综述](../LITERATURE_REVIEW.md)

**判断对象**　在一条事实对给出的二维平面内旋转每次 MLP 写入，考察固定局部范数是否真正改善相同抑制强度下的保护。

检索线索为 `spherical steering norm preserving rotation`、`low rank orthogonal rotation fine-tuning`、`selective layer rotation steering`。以下按 arXiv 首发年和所读版本标识，定位到正文节或公式。检索范围有限，不能认定首创。

## 1. [Selective Steering: Norm-Preserving Control Through Discriminative Layer Selection](https://arxiv.org/abs/2601.19375)

Quy-Anh Dang, Chris Ngo（2026，arXiv:2601.19375） · [正文](https://arxiv.org/html/2601.19375)

§3.3 命题 2 式 (6) 的二维旋转可写成 $I+U(R_\theta-I_2)U^\top$，$U$ 含两条正交单位基。原文还按正负样本的投影差挑层。线性代数形式和选择部分层均已有明确先例。此处把平面固定为一对答案的 MLP 写入所张成的空间，改变局部分支输出，不旋转整个残差流。

## 2. [Spherical Steering: Geometry-Aware Activation Rotation for Language Models](https://arxiv.org/abs/2602.08169)

Zejia You, Chunyuan Deng, Hanjie Chen（2026，arXiv:2602.08169） · [正文](https://arxiv.org/html/2602.08169)

§3.2 式 (9)–(11) 在单位球上向真实性方向做球面插值，再恢复原范数。方向和当前样本决定旋转路径，反向共线时最短路径并不唯一。A10 用共享的固定平面与角度，因而可合入单个线性输出层，但其他输入也会旋转。若两路写入近乎共线，平面本身就不稳定。

## 3. [LOFT: Low-Rank Orthogonal Fine-Tuning via Task-Aware Support Selection](https://arxiv.org/abs/2605.11872)

Lanxin Zhao, Bamdev Mishra, Pratik Jawanpuria, Lequan Lin, Dai Shi, Junbin Gao, Andi Han（2026，arXiv:2605.11872） · [正文](https://arxiv.org/html/2605.11872)

§2.2 先选行正交支撑 $P$，在输入侧用 $W^+=W[I+P^\top(T-I)P]$，子空间外保持不变。其结论依赖 $T$ 正交。A10 在输出侧左乘，固定局部输入时保留的是写入范数。前序变化引起输入不同后，跨模型写入范数也可能不同。左乘与右乘是相近参数化，不能独自支撑方法创新。

## 4. [LoCO: Low-rank Compositional Rotation Fine-tuning](https://arxiv.org/abs/2605.15916)

An Nguyen, Jaesik Choi, Anh Tong（2026，arXiv:2605.15916） · [正文](https://arxiv.org/html/2605.15916)

§3.1–3.2 由反对称矩阵生成旋转，并把多个低秩旋转组合用于适配。A10 使用单平面单角度，只是该思路的简化。须检验的是平面的来源和事实边界，不能把低秩或正交矩阵本身当作新发现。

## 区分实验与待查问题

即使 $\lVert Rm\rVert=\lVert m\rVert$，残差和的平方范数仍可改变 $2h^\top(R-I)m$，下游 logits 也可明显变化。若读出方向在该平面上，范数完全相同仍可能颠倒两个职业的偏好。

把同平面旋转与同尺度衰减、随机二维平面、读出梯度构成的平面比较。必须检测向反事实写入靠近时错误职业是否增加。需继续核对以正反写入本身固定左乘平面、用作事实遗忘而非一般适配的工作。

