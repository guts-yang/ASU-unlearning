# CF3-01-A01 · 共同前缀的差分回传｜相关工作

[方案](PROPOSAL.md) · [验证协议](EXPERIMENT_PLAN.md) · [公共综述](../LITERATURE_REVIEW.md)

**判断对象**　把两个未来分支对同一次前缀扰动的敏感性相减，借此预测哪些前缀变化值得在旧值预测上另行干预。

检索线索为 `Jacobian contrastive activation steering`、`factual relation Jacobian subject token`、`activation difference answer token gradients`。以下按 arXiv 首发年和所读版本标识，定位到正文节或公式。检索范围有限，不能认定首创。

## 1. [Steering Llama 2 via Contrastive Activation Addition](https://arxiv.org/abs/2312.06681)

Nina Panickssery, Nick Gabrieli, Julian Schulz, Meg Tong, Evan Hubinger, Alexander Matt Turner（2023，arXiv:2312.06681） · [正文](https://arxiv.org/html/2312.06681)

§3 式 (1) 从同题、不同答案字母的成对提示，在答案字母处取差并跨样本平均，再将向量加到推理过程。可借鉴成对设计和反号对照。但由“读入答案后能区分”到“生成前可操纵”需要经验验证，任务行为的均值差不能识别一个作者与职业的关联。A01 不沿用原向量的坐标，改算共享前缀对未来分离度的导数。

## 2. [Linearity of Relation Decoding in Transformer Language Models](https://arxiv.org/abs/2308.09124)

Evan Hernandez, Arnab Sen Sharma, Tal Haklay, Kevin Meng, Martin Wattenberg, Jacob Andreas, Yonatan Belinkov, David Bau（2023，arXiv:2308.09124） · [正文](https://arxiv.org/html/2308.09124)

§3.1 式 (2) 从主体末 token 表示 $s$ 到对象首 token 的预测表示 $F(s,c)$ 作局部展开，使用关系内若干样本的 Jacobian 和偏移得到线性关系嵌入。可借鉴跨位置微分。若上下文依赖强，平均线性映射会失真。

A01 固定同一前缀的早层变量 $u$，取读后特征 $v^\pm(u)$，用 $(J_+-J_-)^\top(v^+-v^-)$ 回传。相同的加性传递被消掉，依然可能保留纯意外反应。两篇工作的导数终点和估计对象均不同。

## 3. [A Brief Write Induces Sustained Reasoning: Jacobian Steering of Reasoning Modes](https://arxiv.org/abs/2612.02867)

Yicun Wu, Tianyang Gu, Shuren Xia, Jorge Ortiz（2026，arXiv:2612.02867） · [正文](https://arxiv.org/html/2612.02867)

§3 的 Contrast、Project、Write 先构造两种推理模式的回复对比，用预训练 Jacobian lens 将中心化输出词向量回传到同层，再由这些向量稀疏拟合对比，在生成时短暂施加。论文明确提醒模板差异会进入对比。

“读后对比 + Jacobian + 生成干预”本身已有先例。A01 的算子针对两个真实分支对共享输入变量的**导数之差**，不依赖先验词表字典，不预设跨任务共享。要证明这种差别有用，需和只取正分支导数的版本比较。

## 4. [FishBack: Pullback Fisher Geometry for Optimal Activation Steering in Transformers](https://arxiv.org/abs/2605.17231)

Sihan Wang, Jiayi Zhao, Qingyan Cao, Hongbo Yao, Lin Shu（2026，arXiv:2605.17231） · [正文](https://arxiv.org/html/2605.17231)

§4.1–4.2 使用 $J^\top\beta$ 将输出概念的线性读出回传，并在输出 KL 诱导的局部度量下优化方向。若概念直接选为旧值读出，下降方向本来就可以从目标构造。A01 在方向提名时不读取目标得分的梯度，故其关键观测是独立旧值导数的**自然符号**。看符号后再任意翻转，只能证明可控性。

## 区分实验与待查问题

对冻结的正、反两路共同施加完全相同的微扰，用中心差分核对读后距离导数。再仅运行原前缀，观察首次分歧预测。若 $J_+=J_-$，两路读后差可以很大而提名方向严格为零，这是比激活范数更强的可检验区别。

与 [历史短答试验](../../../experiments/cf3-v2-tofu/fact_pilot/zero_step_diag_20261214/REVIEW_REPORT.md) 的单读后向量、目标优势梯度分别比较，不能把符号筛选所得的训练题效果作为跨问法证据。后续重点查同一因果前缀的双分支 Jacobian 差是否已用于知识抽取或抑制。

