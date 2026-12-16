# CF3-01-A11 · 旧值事件概率校准｜相关工作

[方案](PROPOSAL.md) · [验证协议](EXPERIMENT_PLAN.md) · [公共综述](../LITERATURE_REVIEW.md)

**判断对象**　只改首次分歧处旧 token 的事件概率，其他 token 维持原条件比例，作为所有激活方案必须面对的无差分基线。

检索线索为 `knowledge editing non-target distribution preservation`、`unlearning probability redistribution`、`retain-only calibration LLM`。以下按 arXiv 首发年和所读版本标识，定位到正文节或公式。检索范围有限，不能认定首创。

## 1. [KLOD: Locality-Preserving Knowledge Editing via Non-Target Distribution Preservation](https://arxiv.org/abs/2608.27839)

Hojun Jeong, Gyunyeop Kim, Sangwoo Kang（2026，arXiv:2608.27839） · [正文](https://arxiv.org/html/2608.27839)

§2.3–2.5 用有界目标对数几率促进编辑值，并以剔除目标 token 后的归一化分布 $q_\theta(v)=p_\theta(v)/(1-p_\theta(a))$ 计算非目标 KL，另管前缀漂移。与 A11 对其他词比例的处理高度重合。

本题把被限幅的事件改为旧 token，朝下限制，先解析求目标分布再蒸馏。已存在非目标比例约束，单纯反转方向或换一个阈值不足以支撑独立的方法贡献。

## 2. [LLM Unlearning with LLM Beliefs](https://arxiv.org/abs/2510.19422)

Kemou Li, Qizhou Wang, Yue Wang, Fengpeng Li, Jun Liu, Bo Han, Jiantao Zhou（2025，arXiv:2510.19422） · [正文](https://arxiv.org/html/2510.19422)

§3.1–3.2 检查字面复现和语义残留脱钩，分析降低旧值后概率向原本高概率的其他回答集中。§4 再利用模型本身的高概率邻域进行训练。它提醒我们，固定其他词之间的比例仍会放大原本最可能的错误词或同义表达。须分别追踪 chemist、其他职业、旧义别称、过早 EOS 及拒答。

## 3. [How Far Should Unlearning Go? Reference-Calibrated LLM Unlearning with Retain-Only Proxies](https://arxiv.org/abs/2612.03711)

Ran Chen, Xinyang Deng, Qianli Zhou, Wen Jiang, Yubo Huang（2026，arXiv:2612.03711） · [正文](https://arxiv.org/html/2612.03711)

§3.2 与 §4.1 将超出重训参照的过度抑制与一般效用退化分开，提出同源基座保留集 LoRA 代理。A11 若没有单事实级参照，只能预设若干效应水平比较技术代价。全作者删除模型、未微调基座和只删父职证据的重训基准对应不同问题，不能互相替代。

## 区分实验与待查问题

在一个固定前缀上，令 $p(x)$ 为原旧值概率、$q(x)=c$。KL 链式法则给出

$$
D_{\rm KL}(q\Vert p)=D_{\rm KL}(\mathrm{Bern}(c)\Vert\mathrm{Bern}(p(x)))+(1-c)D_{\rm KL}(q_{\neg x}\Vert p_{\neg x}).
$$

这里下标表示对非旧值事件取条件分布。取 $q_{\neg x}=p_{\neg x}$ 是一个前缀上的解。其他 token 概率变为原来的 $(1-c)/(1-p(x))$ 倍，原模型极度饱和时倍率可能很大。此推导不保证模型能拟合，也不约束别的前缀。

与[旧分布匹配候选](../../candidates-1212/CF3-v2-02_分布匹配式反事实遗忘/proposal.md)核对时，关键是这里没有指定反事实学习目标。应继续查已有非目标重归一化的遗忘蒸馏。最强对照是直接用 KLOD 类的有界目标负向版本，并加同样的保留预算。

