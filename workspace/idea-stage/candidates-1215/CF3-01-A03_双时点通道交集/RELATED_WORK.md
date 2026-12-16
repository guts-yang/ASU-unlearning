# CF3-01-A03 · 双时点通道交集｜相关工作

[方案](PROPOSAL.md) · [验证协议](EXPERIMENT_PLAN.md) · [公共综述](../LITERATURE_REVIEW.md)

**判断对象**　从 SwiGLU 中挑出既响应读后职业差异、又在生成前贡献实际写入的通道，检验两者的重合是否有用。

检索线索为 `SwiGLU knowledge neurons unlearning`、`activation gating TOFU causal routing`、`knowledge attribution MLP pruning`。以下按 arXiv 首发年和所读版本标识，定位到正文节或公式。检索范围有限，不能认定首创。

## 1. [Knowledge Neurons in Pretrained Transformers](https://arxiv.org/abs/2104.08696)

Damai Dai, Li Dong, Yaru Hao, Zhifang Sui, Baobao Chang, Furu Wei（2021，arXiv:2104.08696） · [正文](https://arxiv.org/html/2104.08696)

§3.2–3.3 式 (4)–(5) 固定其他计算，沿单个 FFN 中间神经元从零到实测值的路径，积分正确答案概率对它的偏导，再借同事实的不同提示筛选。其掩码位置能直接预测目标。自回归模型的职业末位没有这种性质。

A03 首选同一模型中两个时点的通道重合，成本低于积分路径，但也丢了贡献符号。一个同时活跃的通道可能在预测前压低旧值，删掉它会增强旧值。

## 2. [Causal Routing for Unlearning](https://arxiv.org/abs/2609.34475)

Bardh Prenkaj, Andrea D'Angelo, Davide Mottin, Federico Fontana, Davide Gabrielli, Paola Velardi, Stefano Faralli（2026，arXiv:2609.34475） · [正文](https://arxiv.org/html/2609.34475)

§4.1 式 (4)–(6) 对样本内非填充 token 的块输出取均值，再按遗忘样本间方差选坐标。§4.2 式 (7) 学习逐 token 的路由。该坐标属于残差流，与 MLP 扩展后的通道不同。A03 在乘积经 down 投影之前识别通道，缩放矩阵对应的列。没有逐输入路由的自由度，其他作者激活同一通道便会受到影响。

## 3. [Weight Updates as Activation Shifts: A Principled Framework for Steering](https://arxiv.org/abs/2603.00425)

Dyah Adila, John Cooper, Alexander Yun, Avi Trost, Frederic Sala（2026，arXiv:2603.00425） · [正文](https://arxiv.org/html/2603.00425)

§3.2 将门控 MLP 写为 $W_d[\phi(W_g h)\odot W_u h]$，比较输入微扰和权重微扰的一阶作用。门分支变化与上投影变化都能改变乘积，单看 gate 的幅度无法判断写入。这里固定局部输入时，按比例缩减第 $j$ 列的局部改变量恰为 $-\alpha W_d[:,j]m_j$，其中 $m_j$ 为乘积。下游再计算会改变其他层的 $m$，旧值下降没有同样的精确性。

## 4. [The Anatomy of an Edit: Mechanism-Guided Activation Steering for Knowledge Editing](https://arxiv.org/abs/2603.20795)

Yuan Cao, Mingyang Wang, Hinrich Schütze（2026，arXiv:2603.20795） · [正文](https://arxiv.org/html/2603.20795)

§4–5 比较编辑前后的神经元归因，再对多层注意力与残差路径学习并施加分布映射。编辑结果的贡献位置不必是原事实的唯一存储位置。A03 直接筛选编辑前的 MLP 通道，并且最终仅保留参数改变。若只有额外的输入范围检测器才能避免旁损，简单交集假设就得不到支持。

## 区分实验与待查问题

固定每层通道数、列范数和总写入扰动，再比较读后单侧、生成前单侧、二者交集及打乱索引。额外检查换一个职业后交集是否仍指向相同事实，特别防止高频通道在任何两处都重合。与[旧字典候选](../../candidates-1212/CF3-v2-07_字典特征级事实定位与稀疏消融/proposal.md)的差异在于不学习新字典。仍须查同一事实多个 token 的交集剪枝是否已大量出现。

