# CF3-01-A06 · 下游补偿阻断｜相关工作

[方案](PROPOSAL.md) · [验证协议](EXPERIMENT_PLAN.md) · [公共综述](../LITERATURE_REVIEW.md)

**判断对象**　早层被干预后，某个晚层会否重新写入支持旧答案的成分？用晚层干净写入替换改变后的写入，观察旧答案是否进一步下降。

检索线索为 `Hydra self repair layer ablation`、`transformer clean activation patching backup`、`conditional co-ablation factual`。以下按 arXiv 首发年和所读版本标识，定位到正文节或公式。检索范围有限，不能认定首创。

## 1. [The Hydra Effect: Emergent Self-repair in Language Model Computations](https://arxiv.org/abs/2307.15771)

Thomas McGrath, Matthew Rahtz, Janos Kramar, Vladimir Mikulik, Shane Legg（2023，arXiv:2307.15771） · [正文](https://arxiv.org/html/2307.15771)

§2.3–2.5 比较直接读出和真实消融。式 (13) 在早层重采样消融后，重新计算另一层对指定 logit 的贡献。固定 RMSNorm 缩放可使贡献可加，完整前向则允许后续层响应。这给出潜在补偿的定位办法。

A06 不拿某层投影变化当作最终结果。保持早层干预，分别允许晚层自然响应和钳回原始写入，比较真实末端旧值支持。若改变来自泛化的范数修复，其他作者也应出现同样信号。

## 2. [LLM Layers Immediately Correct Each Other](https://arxiv.org/abs/2609.07876)

Arjun Patrawala, Jiahai Feng, Erik Jones, Jacob Steinhardt（2026，arXiv:2609.07876） · [正文](https://arxiv.org/html/2609.07876)

§4.1 记录层贡献的余弦矩阵，§5.1 将邻层收到的前层写入从 $a$ 变为 $(1+\alpha)a$，再看下一层是否适应。即使相邻写入反向，也可能只是网络普遍的计算修正。这里须在同一干预幅度下比较目标事实、同关系异人及随机扰动的**输出**补偿，避免把一般纠错命名为记忆恢复。

## 3. [Conditional Co-Ablation: Recovering Self-Repair Backups in Transformer Circuits](https://arxiv.org/abs/2607.01940)

Zhiren Gong, He Lu, Tiantong Wang, Yichi Zhang, Yixin Wang, Zihao Zeng, Ming Xiao, Chau Yuen, Wei Yang Bryan Lim（2026，arXiv:2607.01940） · [正文](https://arxiv.org/html/2607.01940)

§2.1 式 (1)–(2) 比较主组件存在与消融时，移除同一个候选单元导致的 logit 变化幅度。原方案能找到平时不重要的备份头。A06 只消去晚层对早层改变做出的额外响应，保留它本来写入的量。若清零整个晚层才能产生效果，不能支持“额外补偿”解释。

## 4. [Measuring the Depth of LLM Unlearning via Activation Patching](https://arxiv.org/abs/2605.24614)

Jaeung Lee, Dohyun Kim, Jaemin Jo（2026，arXiv:2605.24614） · [正文](https://arxiv.org/html/2605.24614)

§3.2 在预测实体的位置将 retain 模型或遗忘模型状态分别放入 full 模型，比较对应的概率损失，检验后续模型是否还能读出目标信息。与本方案都使用恢复干预，但其比较跨模型。A06 的钳制发生在同一模型的一次推理中，无法替代无钩子参数更新后的可恢复性评估。

## 区分实验与待查问题

固定早层操作 $E$，若 $S(E)-S(E,\mathrm{clamp})>0$，只能说观察到晚层响应在该混合前向中支持旧值。重新放入响应应恢复原效果。钳住整个残差会连早层已造成的变化一起还原，因此只能钳某个分支的写入。还要用同范数的非目标差检验混合状态是否普遍异常。

[历史晚层方案](../../candidates-1212/CF3-v2-03_晚层反转抑制式遗忘/proposal.md)关注自然轨迹反转。这里识别的是施加扰动之后才产生的补偿。仍需检索已有“固定晚层增量并向参数蒸馏”的工作，尤其应检查干净参考是否必须在推理时可用。

