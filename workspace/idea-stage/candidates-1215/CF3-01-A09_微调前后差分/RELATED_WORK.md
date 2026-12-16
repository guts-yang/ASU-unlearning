# CF3-01-A09 · 微调前后差分｜相关工作

[方案](PROPOSAL.md) · [验证协议](EXPERIMENT_PLAN.md) · [公共综述](../LITERATURE_REVIEW.md)

**判断对象**　将微调前后的同题读后差再做一次差分，据此判断是否能选择性地撤回局部微调。

检索线索为 `fine-tuned LLM unlearning weight rollback`、`per-parameter task arithmetic`、`unmerge activation subspace`。以下按 arXiv 首发年和所读版本标识，定位到正文节或公式。检索范围有限，不能认定首创。

## 1. [Unmerge: Efficient Machine Unlearning via Task Arithmetic](https://arxiv.org/abs/2609.38895)

Haoran Tang, Andrew Tan, Rajiv Khanna（2026，arXiv:2609.38895） · [正文](https://arxiv.org/html/2609.38895)

§3.2 式 (2)–(3) 从已合并任务向量中估计逐层遗忘分量，要求剩余向量在遗忘子空间作用小、待减向量在保留子空间作用小，再作 $W^l_{\rm UL}=W^l_{\rm FT}-\alpha\tau_{\mathcal F}^l$。这比直接减去整段微调参数更具针对性，构成关键对照。

A09 用两份同源检查点的职业响应差变化筛选回滚部位。该变化可能只是所有 TOFU 文本的格式适应，不能替代遗忘子空间可分性的检验。

## 2. [Per-parameter Task Arithmetic for Unlearning in Large Language Models](https://arxiv.org/abs/2601.22030)

Chengyi Cai, Zesheng Ye, Jiangchao Yao, Jianzhong Qi, Bo Han, Xiaolu Zhang, Feng Liu, Jun Zhou（2026，arXiv:2601.22030） · [正文](https://arxiv.org/html/2601.22030)

§4 算法 1 在原始模型上为遗忘集另行构造任务向量，再按遗忘和保留梯度的相对大小逐参数缩放，得到 $\theta_{\rm full}-W\odot(\theta_{\rm fgt}-\theta_0)$。A09 用的是全数据微调位移，可省去构造专门遗忘模型，但让邻近知识受损的风险更高。存在基座只解决了可做差问题，不能使全量位移成为单事实更新。

## 3. [Measuring the Depth of LLM Unlearning via Activation Patching](https://arxiv.org/abs/2605.24614)

Jaeung Lee, Dohyun Kim, Jaemin Jo（2026，arXiv:2605.24614） · [正文](https://arxiv.org/html/2605.24614)

§3.2 用 retain 与 full 的差建立基准，再从未学习目标数据的参照侧和遗忘模型侧分别向 full 做激活替换。可借鉴跨模型比较共同预测位置。基座模型未学习其他 TOFU 作者，不能顶替 retain-only。仅见回滚后接近基座，说明撤销了部分微调影响。

## 4. [How Far Should Unlearning Go? Reference-Calibrated LLM Unlearning with Retain-Only Proxies](https://arxiv.org/abs/2612.03711)

Ran Chen, Xinyang Deng, Qianli Zhou, Wen Jiang, Yubo Huang（2026，arXiv:2612.03711） · [正文](https://arxiv.org/html/2612.03711)

§3–4 区分输出支持过低与接近重训。其参考模型从同一基座出发，在保留数据上做 LoRA 适配并混合晚期检查点的条件分布。原研究指出，基座只能反映先验和输入上下文，缺少在保留数据上学习所得的泛化。A09 因此需要单独的参照评估，不能让同一基座既决定回滚方向又判定删除成功。

## 区分实验与待查问题

还需验证两模型的对应层是否保留相同坐标语义。即使所有维度一致，若内部发生正交变换且下游相应抵消，表示差可能很大而行为不变。先在独立非目标文本上看层间配准及输出响应，再与不用配对、只按权重位移选层的方案比较。

查新重点是用读后激活的微调前后交互选择局部回滚的方案。有无确切父检查点、分词器和训练配置需先核实。来源不明时只保留跨模型描述，不能做微调归因。

