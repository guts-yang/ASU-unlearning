# CF3-01-A08 · 逐层写入投影｜相关工作

[方案](PROPOSAL.md) · [验证协议](EXPERIMENT_PLAN.md) · [公共综述](../LITERATURE_REVIEW.md)

**判断对象**　用答案读后的一次局部写入差确定轴，在所有位置按实际写入的投影量削弱该轴，再把这个线性操作并入 MLP 输出矩阵。

检索线索为 `directional ablation weight orthogonalization`、`LLM unlearning representation projection`、`orthogonal projection unlearning utility`。以下按 arXiv 首发年和所读版本标识，定位到正文节或公式。检索范围有限，不能认定首创。

## 1. [Refusal in Language Models Is Mediated by a Single Direction](https://arxiv.org/abs/2406.11717)

Andy Arditi, Oscar Obeso, Aaquib Syed, Daniel Paleka, Nina Panickssery, Wes Gurnee, Neel Nanda（2024，arXiv:2406.11717） · [正文](https://arxiv.org/html/2406.11717)

§2.3、§4.1 式 (5) 已给出将单向成分从写入残差流的权重中消去的线性恒等式。其对象是行为方向，涉及多个写入矩阵。A08 只考察特定层的 MLP 输出，读后写入差按事实确定，未操作的写入和恒等路径仍可携带旧值。

因此“无需推理钩子”“权重投影”都不能算新贡献。若缩放系数小于一，$I-\alpha uu^\top$ 只能称部分衰减，通常不满足投影的幂等性。

## 2. [Reliable Unlearning Harmful Information in LLMs with Metamorphosis Representation Projection](https://arxiv.org/abs/2508.15449)

Chengcan Wu, Zeming Wei, Huanran Chen, Yinpeng Dong, Meng Sun（2025，arXiv:2508.15449） · [正文](https://arxiv.org/html/2508.15449)

§4.1–4.2 使用 $P=I-Q^\top Q$ 在选定隐藏层训练低秩变换，遗忘和保留损失共同决定矩阵，并考虑保留特征空间初始化。若不维持行正交，不能由该写法直接推断正交投影。A08 预先固定单个单位轴，让零训练步下的性能直接反映轴的来源，不能将低成本等同于高特异性。

## 3. [Preserving Utility in Continual LLM Unlearning via Orthogonal Projections](https://arxiv.org/abs/2610.40483)

Juan Belieni, Ana Carolina Erthal, Eliezer de Souza da Silva, Diego Mesquita（2026，arXiv:2610.40483） · [正文](https://arxiv.org/html/2610.40483)

§3.2 式 (9) 在连续遗忘中对层梯度右乘 $I-VV^\top$。对已覆盖的输入 $x\in\operatorname{span}(V)$ 有 $\widetilde Gx=0$。A08 在输出侧左乘衰减矩阵，只有 $u^\top Wx=0$ 等条件才使该输入的局部输出不变。前者保护输入方向，后者主动削弱输出写入，不能借用前者的保护结论。

## 4. [Steering Llama 2 via Contrastive Activation Addition](https://arxiv.org/abs/2312.06681)

Nina Panickssery, Nick Gabrieli, Julian Schulz, Meg Tong, Evan Hubinger, Alexander Matt Turner（2023，arXiv:2312.06681） · [正文](https://arxiv.org/html/2312.06681)

§3 式 (1) 说明如何从同题答案对构造读后差，并在激活上施加常量偏移。这里每个位置的有效剂量与 $u^\top m_t$ 成比例，可能为零或反号。若固定偏移和输入相关衰减在同等旧值下降时无保护差距，不能声称自适应剂量带来选择性。

## 区分实验与待查问题

[旧短答实验](../../../experiments/cf3-v2-tofu/fact_pilot/zero_step_diag_20261214/REVIEW_REPORT.md)已暴露无条件向量注入的旁损。这里也没有显式主体门，保护完全依赖其他情境少写入该轴或下游不敏感。F282 和 R145 同样出现 florist，应当成为反驳该解释的第一批样本。

同一层比较原始残差差、MLP 写入差、输入词向量、随机轴和错配轴。用 $u$ 与 $-u$ 应得到完全相同的结果，因此正反互换绝非有效负对照。需继续查单例读后 MLP 轴的权重级定向衰减是否已有实测。

