# CF3-01-A04 · 跨层低秩写入与联合保护｜相关工作

[方案](PROPOSAL.md) · [验证协议](EXPERIMENT_PLAN.md) · [公共综述](../LITERATURE_REVIEW.md)

**判断对象**　给读后 MLP 写入差配上生成前的键，先限定真正能部署的参数变化，再校准多层同时改变的代价。四种看似新颖的步骤都已有强先例。

检索线索为 `rank one factual editing MLP knowledge`、`pullback Fisher steering`、`Gauss Newton unlearning retain KL`、`FisherEdit locality`。以下按 arXiv 首发年和所读版本标识，定位到正文节或公式。检索范围有限，不能认定首创。

## 1. [Locating and Editing Factual Associations in GPT](https://arxiv.org/abs/2202.05262)

Kevin Meng, David Bau, Alex Andonian, Yonatan Belinkov（2022，arXiv:2202.05262） · [正文](https://arxiv.org/html/2202.05262)

§3.1 式 (2) 把 MLP 输出矩阵当作线性联想存储，约束编辑键 $k_*$ 的输出为 $v_*$，同时减少对既有映射的干扰。满秩条件下修正形如 $\Lambda(C^{-1}k_*)^\top$。ROME 从主体表示估计键，优化能写入目标对象的值。

本方案也用外积，因而“秩一、能并入权重”都已有先例。区别在于把**预测前已经出现的键**与**读后实测写入差**配对，后者只限制可选列方向，不规定目标对象。该联系仍可能全来自词面解码。

## 2. [FishBack: Pullback Fisher Geometry for Optimal Activation Steering in Transformers](https://arxiv.org/abs/2605.17231)

Sihan Wang, Jiayi Zhao, Qingyan Cao, Hongbo Yao, Lin Shu（2026，arXiv:2605.17231） · [正文](https://arxiv.org/html/2605.17231)

§4.1–4.3，定理 1–2。记 $J$ 为一层激活到输出自然参数的 Jacobian，$H$ 为对应 Fisher。局部 KL 的二阶度量是 $G=J^\top HJ$。在线性约束 $q^\top u=\rho$ 下，若 $q$ 在值域且非零，最优解可取 $u=\rho G^\dagger q/(q^\top G^\dagger q)$。其非目标保留解释另有可分性条件。

这里求导变量变成少量跨层权重系数，保护集和目标提示不同。一个系数会影响每个位置。跨层非对角项来自不同写入对同一输出的共同作用。换坐标本身没有理论首创性。

## 3. [Gauss-Newton Unlearning for the LLM Era](https://arxiv.org/abs/2602.10568)

Lev McKinney, Anvith Thudi, Juhan Bae, Tara Rezaei, Nicolas Papernot, Sheila A. McIlraith, Roger Grosse（2026，arXiv:2602.10568） · [正文](https://arxiv.org/html/2602.10568)

§II-C–E 将遗忘损失上升放在保留分布 KL 二阶约束下，讨论近似重训的额外要求与 Kronecker 分解。这是最直接的算法威胁。若 $B$ 把系数映到权重，$B^\top G_\theta B$ 就是限制在字典上的同类二次型，不能把求解器包装为新遗忘原理。

应固定相同矩阵和自由度，用旧值梯度、随机向量和读后向量分别造字典。若梯度字典已同样好，保留受限优化作基线，撤回配对信息的贡献。

## 4. [FisherEdit: Fisher Information Guided Knowledge Editing for Large Language Models](https://arxiv.org/abs/2610.25914)

Yizhou Yang, Jiahong Fu, Zhiwu Wang, Kailong Fan, Haokun Lin, Yichen Wu, Zhenan Sun, Renzhen Wang, Deyu Meng（2026，arXiv:2610.25914） · [正文](https://arxiv.org/html/2610.25914)

§3.2 与 §4 式 (5) 将参数改变按 Fisher 对角元加权，代价项为 $\lambda\sum_{ij}F_{ij}\Delta W_{ij}^2$，配合新旧编辑拟合。论文专门检验正则强度能否解释保护效果。对角项计算便宜，却无法直接表示两层输出误差的抵消。

在本题应比较完整小矩阵、仅保留对角、单位阵三臂，并分别报告参数范数和相同旧值下降下的保护损伤。若完整矩阵没有留出优势，复杂度应删减。

## 区分实验与待查问题

与 [旧候选 v2-09](../../candidates-1212/CF3-v2-09_Retain零空间约束下的事实槽重写/proposal.md) 相比，此处允许保护分布小幅变化，且读后差分决定可行操作。最有信息量的是两个独立对照。**固定度量换字典**检验配对的增量，**固定字典换度量**检验跨层项。任何一边成功都不能替另一边作证。

继续查找已将答案后写入差和生成前键组成多层参数字典，并直接从保护提示的全词表响应估计其交叉项的工作。若只是在成熟自然梯度更新前加了低秩限制，论文应收窄为配对字典是否有用的机制检验。

