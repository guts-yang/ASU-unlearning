# CF3-01-A05 · 同词背景差分｜相关工作

[方案](PROPOSAL.md) · [验证协议](EXPERIMENT_PLAN.md) · [公共综述](../LITERATURE_REVIEW.md)

**判断对象**　对相同词对固定词序，借多个低关联背景估计通常的词面及搭配响应。最难的是背景在无目标关联时能否代表 Basil 的句子。

检索线索为 `contextual truth difference in means`、`truth likelihood calibration contrastive evidence`、`answer activation difference factuality`。以下按 arXiv 首发年和所读版本标识，定位到正文节或公式。检索范围有限，不能认定首创。

## 1. [Steering Llama 2 via Contrastive Activation Addition](https://arxiv.org/abs/2312.06681)

Nina Panickssery, Nick Gabrieli, Julian Schulz, Meg Tong, Evan Hubinger, Alexander Matt Turner（2023，arXiv:2312.06681） · [正文](https://arxiv.org/html/2312.06681)

§3 式 (1) 按相反答案配对、跨题平均提取行为差。A05 反过来将跨背景的平均同词差视为待扣除项。这个操作保留的是相对背景的异常，不能从“异常”推断“记忆”。如果背景也系统含有相同事实，减法会误删目标。

## 2. [The Geometry of Truth: Emergent Linear Structure in Large Language Model Representations of True/False Datasets](https://arxiv.org/abs/2310.06824)

Samuel Marks, Max Tegmark（2023，arXiv:2310.06824） · [正文](https://arxiv.org/html/2310.06824)

§2–3 构造真假陈述集合，通过激活替换观察 TRUE/FALSE 对数概率差，另有单独考察句子可能性的材料。可借鉴真假与可能性拆开的设计。原论文读出是真假判断，本任务保留官方问题，不添加判断模板。当前 11 组偏好同向，不能凭背景回归自动创造冲突样本。

## 3. [Language Models Encode the Contextual Truth of Propositions](https://arxiv.org/abs/2608.03035)

Rupak Sarkar, Pritika Ramu, Rachel Rudinger（2026，arXiv:2608.03035） · [正文](https://arxiv.org/html/2608.03035)

§3.2 使用 $\theta_A=\mu_A^+-\mu_A^-$ 在训练任务取方向，将其他上下文的命题表示投影到该方向上评估迁移。可借鉴只用训练样本估计方向和阈值。上下文真假由叙事任务定义，和职业预测不是同种行为。A05 不要求正例之间有共同方向，只要求背景的同词响应可交换。

## 4. [Truth in Contrast: Calibrated Factual Evidence from Language Model Likelihoods](https://arxiv.org/abs/2610.23527)

Ponhvoan Srey, Jason Lucas, Pittawat Taveekitworachai, Junyoung Lee, Anh Tuan Luu（2026，arXiv:2610.23527） · [正文](https://arxiv.org/html/2610.23527)

§3.2 式 (2)–(4) 比较条件似然而非孤立的文本似然，用对数差 $\log q_1(y)-\log q_0(y)$ 估计证据。§3.3 讨论共享代理误差。可迁移的是共同偏差在差分中抵消的条件。原估计量在概率空间，本题是向量差。若误差是依赖作者与词的交互，抵消不成立。

## 区分实验与待查问题

与[前次四格](../../CF3-01-delta/refine-logs/FINAL_PROPOSAL.md)直接核对。设两处同序差为 $D_A=H_{Ax}-H_{Ay}$ 和 $D_B=H_{Bx}-H_{By}$。若只有反向供值作者作背景，$D_A-D_B=2I$，连方向都相同。此时不能声称得到新分量。供值作者也不是中性样本。

必须有独立原题和可核对的双词对照，控制角色、绝对位置、冠词、后缀及意外度。若协议不允许额外构造双替代背景，现有数据只能作识别性分析。需继续查配平词项后使用负对照残差做模型编辑的工作。

