# CF3-01 文献综述 | 读后差异能否指导生成前的事实遗忘

[研究入口](README.md) · [问题与符号](RESEARCH_PROBLEM.md) · [既有证据](EXISTING_EVIDENCE.md) · [候选比较](IDEA_COMPARISON.md)

**截至 2026-12-15。** 最值得证伪的猜想是，读到两个候选职业后的响应差异，能在**同一份生成前信息**中筛出一组值得修改的计算，使模型少依赖某个主体与职业的关联，并在相同遗忘强度下少伤及相邻事实。现有论文分别展示了如何影响输出、如何约束损伤、如何从中间层找回信息。三者都不能单独证明这一猜想。尤其应当先比较完全不使用反事实轨迹的目标梯度，确认多做一次前向带来了什么。

## 如何检索与阅读

- 通过 DeepXiv 技能指定的适配器检索 “factual association unlearning language models”，实际返回 **deepxiv CLI not found**。适配器存在，底层命令不可用。按本轮约束没有安装依赖、注册凭证或改写环境。安装提示为 `pip install deepxiv-sdk`。以下结果来自学术网页检索、arXiv 摘要和 HTML 正文、ACL Anthology、NeurIPS 论文集及 IEEE SaTML 接收列表，未宣称来自 DeepXiv。
- 保持 **search → brief → head → section** 的信息顺序。先按研究问题检索，核标题、作者和摘要，再据正文目录定位方法、公式、实验、消融与局限。以下 10 篇为章节级精读，另有 32 条扩展筛选，后者仅用于界定相关工作和选择对照。有额外原文章节的条目标明节号。公式用本文统一记号转述，编号指回原文。对未取得会议记录的文章只标本次可查的 arXiv 版本，不能据此断言没有发表。
- 检索集中在 2025–2026，保留少量经典工作。实际查询词组覆盖 *factual unlearning activation patching TOFU*、*mechanistic unlearning localized random*、*causal factual recall retrieval restoration*、*attention value vector norms*、*self repair residual stream ablation*、*post-answer confidence error detection*、*layerwise progressive unlearning*、*pullback Fisher KL steering*、*gradient orthogonal unlearning*、*residual networks optimal control*、*counterfactual contrastive activation*、*relearning suppression absence* 等。对标题变更按摘要页当前版本登记。按问题筛选，未统计动态引用量，不能据此作优先权或穷尽性声明。
- 纳入标准为能改变一个设计决策、提供一个能击败方案的基线或指出一个会推翻结论的混淆。只看到相似主题、但不能提出新的辨别实验的工作不单独计数。下面的论文结果均为原作者报告，本项目没有复现。

## 一、研究领域地图

|研究领域|代表工作编号|对本项目最直接的约束|
|---|---|---|
|1 大模型机器遗忘|S01、S02、D06、D09|按作者移除的参考模型，不能当作仅移除一项职业的金标准。|
|2 表示层遗忘|D03、D04、S03–S06|激活偏离可导致低置信或拒答，要单列读后偏差与真正的内容恢复。|
|3 激活操控与表示工程|S22、S26、D05|推理时注入可验证可控性，无注入的参数效果需单独验证。|
|4 机制可解释性|D01、S14、S15|“能从这里救回来”和“最适合在这里修改”应分别实验。|
|5 电路与信息流|D02、D07、S13|拆开主体处理、关系传入和输出抽取，区分充分性与必要性。|
|6 知识编辑与定位|S11、S12、S25、S31、S32|低秩写入和范围限制已有先例。新值注入、拒答、旧值减弱是三个终点。|
|7 因果追踪与激活替换|D08、S16|位置选在预测 token 的前一个状态。度量及替换来源会改变结论。|
|8 注意力路由与值|S19、S13、D02|权重变化还需结合值向量、输出投影、后续补偿。|
|9 正交投影与概念擦除|S23、D03、S25|线性可读性、梯度冲突、保护键不变分别约束不同对象。|
|10 分层知识表示|D02、D08、S18、S30|先测层与位置，再验证能否迁移。避免把层号当成知识地址。|
|11 信息几何与 Fisher|D05、D06、S29|对干预变量或参数分别计算输出分布局部代价，写明参照分布。|
|12 梯度冲突与效用保护|S24、D03、D04|平均梯度相容仍可掩盖同值异人的个体损害。|
|13 残差流分解|S20、S21、S27|新增写入有可能被后层抵消。分层直接读出不能代替端到端测量。|
|14 分布式知识表示|D02、D09、D10、S12|一条路径关闭后可能从别处恢复，保留信息也可能足以推回答案。|
|15 动力系统与最优控制|S27、S28、D05|用离散状态、局部控制量和终端目标定义问题。只对新增注入求和。|

## 二、10 篇核心论文的章节级审读

### D01　定位结果预测的是哪一种成功

**[Does Localization Inform Editing? Surprising Differences in Causality-Based Localization vs. Knowledge Editing in Language Models](https://arxiv.org/abs/2301.04213)**  
Peter Hase、Mohit Bansal、Been Kim、Asma Ghandeharioun，2023，[NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/3927bbdcf0e8d1fa8aa23c26f358a281-Abstract-Conference.html)，arXiv 2301.04213。[正文 v2，§§3–5、8](https://arxiv.org/html/2301.04213v2#S3)

**问题与计算。** 对主体加噪后，在指定层和位置恢复干净表征。令 $p_c,p_n,p_{n\gets h}$ 分别为干净、加噪、打补丁后对真值的概率。§4.1 使用的归一化追踪效应可写为

$$
T_{\ell,t}=\frac{p_{n\gets h_{\ell,t}}-p_n}{p_c-p_n}.
$$

分母是损失掉的支持量，接近零时比例不稳。编辑则真的改参数，如 ROME 修改 MLP 下投影。追踪量能解释多少编辑成功率的额外变异，是一个**控制层号后**的预测问题。

**实验与反证。** GPT-J 在 CounterFact 上已知的 652 条事实为主样本。表 1 中只用层号预测重写得分的 $R^2$ 为 0.947，加入追踪效应后为 0.948。§5 更换编辑方法和任务，含压低真值的 Fact Erasure。在带噪输入上强制恢复真值的任务中联系更明显。附录另查窗口、GPT-2 XL 和不同指标。§8 限定为所测的英文短事实、模型与编辑器。

**迁移与边界。** 在同样的可改层、范数、参数自由度下，比较有无 $\Delta$ 的选择规则，另设固定层基线。只有各方法可达同一遗忘强度，这个比较才公平。原文的结果无法排除特定关联在某个分支有作用，也不能证明 CF3-01 可靠追踪自动得到参数位置。

### D02　恢复一条通路与切断一条通路

**[Do All Autoregressive Transformers Remember Facts the Same Way? A Cross-Architecture Analysis of Recall Mechanisms](https://arxiv.org/abs/2509.08778)**  
Minyeong Choe、Haehyun Cho、Changho Seo、Hyunil Kim，2025，[EMNLP 2025](https://aclanthology.org/2025.emnlp-main.1448/)，arXiv 2509.08778。[正文 v1，§§4–5、Limitations、附录 D](https://arxiv.org/html/2509.08778v1#S4)

**问题与计算。** 只给主体和关系，隐藏对象。§4.1 式 (5) 用受损运行中恢复干净分支的概率增量 $IE=P_{*,h_{\rm clean}}(o)-P_*(o)$。§4.2 在已经恢复的运行中再替回某分支的受损输出，检查恢复是否依赖该分支。式 (6) 用经过处理的跨层平均效应 $a_i$ 的 Gini 系数衡量集中度，

$$
G=\frac{\sum_{i,j}|a_i-a_j|}{2L\sum_i a_i}.
$$

这个量忽略了哪一条事实在何处获益，不能拿它当单事实选层判据。

**实验与反证。** CounterFact，GPT-2 XL、Llama-3.2-1B、Qwen2.5-1.5B、DeepSeek-R1-Distill-Qwen-1.5B。作者报告，部分模型在恢复实验中呈现较强的早期注意力效应，切断同一模块却未见相称的下降。另做高集中层切断和主体 token 长度检查。架构差异及替代路径是解释线索，实验没有穷举全部检索路径。

**迁移与边界。** 在 CF3-01 中应同时做削弱和救援，固定被干预的分支及其上下文。若某层能恢复却无法通过削弱降低支持，可能有并行冗余或干预强度不对称。主体受损实验可作为单独诊断，不能替代本项目同题配对，更不能把其中的层号迁到 Llama-2-7B。

### D03　“正交”在同一个算法里有两种含义

**[FALCON: Fine-grained Activation Manipulation by Contrastive Orthogonal Unalignment for Large Language Model](https://arxiv.org/abs/2502.01472)**  
Jinwei Hu、Zhenglin Huang、Xiangyu Yin、Wenjie Ruan、Guangliang Cheng、Yi Dong、Xiaowei Huang，2025，[NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/9408564a4229f4a933ac9bd09a29ee96-Abstract-Conference.html)，arXiv 2502.01472。[正文 v3，§§3–5、7、附录 E.4–E.5](https://arxiv.org/html/2502.01472v3#S4)

**问题与计算。** 用 PCA、核密度估计和聚合互信息挑层。式 (8) 对冻结激活矩阵的主右奇异向量 $v_i$ 抑制其方向，简化为列向量形式的 $r'=(I-w\sum_i v_iv_i^\top)r$，原文还允许变换、噪声和归一化。式 (9–11) 鼓励学生遗忘表征靠近该偏移目标、远离教师遗忘表征，并维持保留表征的余弦。式 (12–14) 则在**参数梯度空间**处理冲突。若 $g_F^\top g_R<0$，

$$
g_F'=g_F-\frac{g_F^\top g_R}{\|g_R\|^2}g_R .
$$

前一操作只有在 $w=1$ 且没有后续破坏正交的变换时才是严格正交投影。后一操作只消除了当前批次某个标量损失的一阶冲突。

**实验与反证。** 包含跨领域评估。TOFU 的实体遗忘实验用 Llama-3.2-1B-Instruct，检查 1%、5%、10% 切分。附录 E.5 在 Yi-6B-Chat 替换对比损失、去梯度投影、用随机向量替换偏移方向。对保护和遗忘的影响不同，不能把整个结果都归给“正交”。§7 指出模型规模和文本范围限制。

**迁移与边界。** 要求足够样本及有意义的联合分布才能谈互信息。一条事实对无法估计上述统计。若保护项换成教师到学生的 KL，起点两者相同，$g_R=0$，直接套梯度正交公式无定义。应另外检验二阶 KL 和同职业异人的实测损失。

### D04　高方差方向也可能是最应该保留的方向

**[RepSelect: Robust LLM Unlearning via Representation Selectivity](https://arxiv.org/abs/2606.17168)**  
Filip Sondej、Yushi Yang、Adam Mahdi，2026，arXiv 2606.17168，v4 作者备注为 EACL 2027 主会已接收。[正文 v4，§§2–5、Limitations、附录 A.2 的方案在 §4 末概述](https://arxiv.org/html/2606.17168v4#S4)

**问题与计算。** 作者观察到遗忘数据的高方差分量与保留行为及短程恢复更新共享。对各 MLP 累积权重梯度作 SVD。式 (1) 以最大的 $k$ 个非零奇异值 $\lambda_i$ 和方向 $v_i$ 为例，

$$
a'=a-\sum_{i=1}^{k}\left(1-\frac{\lambda_{\min}}{\lambda_i}\right)
(v_i^\top a)v_i .
$$

强分量被连续衰减，补空间不动。权重梯度由输出梯度与输入的外积求和，可在矩阵两侧作类似处理。论文主实验在遗忘集估计方向，§4 末根据后续消融另推荐保留集梯度和奇异值平方缩放。两个版本不能混用结果。

**实验与反证。** 在包括 RWKU 在内的五个任务、三类模型上衡量保留干扰与重新学习后的恢复。§5.2 去掉 LoRA 诱发、比较单轮与多轮，并换恢复方式。§2 有意排除 TOFU 和 MUSE 这类微调植入知识，Limitations 说明分析集中在 MLP。

**迁移与边界。** 在具有足够样本的保护集上检验最大扰动方向是否承担通用功能。单对非零差向量直接做 SVD 只有一条轴，若 $k=1$ 就有 $\lambda_{\min}=\lambda_1$，上式根本不改它。大差值既非应删证据，也非应留证据，需测其保护外部性。

### D05　从输出分布推回干预代价

**[FishBack: Pullback Fisher Geometry for Optimal Activation Steering in Transformers](https://arxiv.org/abs/2605.17231)**  
Sihan Wang、Jiayi Zhao、Qingyan Cao、Hongbo Yao、Lin Shu，2026，arXiv 2605.17231 预印本。[正文 v3，§§3–5，定理 1–3](https://arxiv.org/html/2605.17231v3#S4)

**问题与计算。** 哪个中层干预能在相同概念分数变化下，令下一 token 的分布扰动尽可能小？设最终表示 $\lambda$ 经解嵌矩阵 $W$ 得到 logits，$p=\operatorname{softmax}(W\lambda)$，$J=\partial\lambda/\partial h_\ell$。式 (2)、(4–6) 给出

$$
H=W^\top(\operatorname{diag}p-pp^\top)W,\qquad
G=J^\top HJ,\qquad q=J^\top\beta,\qquad
u^*=\frac{\rho\,G^\dagger q}{q^\top G^\dagger q}.
$$

$H$ 是按模型概率加权的解嵌行协方差。$G$ 把分布敏感性拉回中层。对给定概念读出 $\beta$，$u^*$ 在 $q^\top u=\rho$ 下使二次代价 $\tfrac12u^\top Gu$ 最小，并在等价解中取最小范数。要求 $q\ne0$ 且 $q\in\operatorname{Range}(G)$。若 $q$ 在核空间上有分量，可沿该分量达到一阶约束且二次代价为零，不能照抄伪逆公式。

**实验与反证。** GPT-2 Small、Llama-3-8B、Qwen3-8B 的三种动词形态对比。实验匹配目标概率，并把度量换成单位阵，保持读出与迭代流程不变。§5.5 报告最深的受测 8B 层优势不稳定。匹配时会丢掉未达标案例，原文另报可达性。定理 3 还需要配对概念在邻域内具有共同的可分离概率结构，才把最小总扰动推广到非目标扰动。

**迁移与边界。** 将 florist 与 chemist 合并成一个输出组会隐去错误替换，不能照搬其动词形态的组内豁免。不同主体的职业概率结构也不满足已知的可分离条件。应直接计算独立保护上下文上的代价，并用同一组可实现控制量跨输入映射。仅对目标样本的某一层加一个自由向量，随后对保留样本什么都不做，得到零保护损失毫无信息。Fisher 拉回及其闭式解已有明确先例。

### D06　参数空间里的强基线

**[Gauss-Newton Unlearning for the LLM Era](https://arxiv.org/abs/2602.10568)**  
Lev McKinney、Anvith Thudi、Juhan Bae、Tara Rezaei、Nicolas Papernot、Sheila A. McIlraith、Roger Grosse，2026，[IEEE SaTML 2026 接收列表](https://satml.org/2026/accepted-papers/)，arXiv 2602.10568，姓名按 arXiv。[正文 v1，§§II-C 至 II-F、III、IV-B/C](https://arxiv.org/html/2602.10568v1#S2)

**问题与计算。** 不构造读后差分，能否用少量参数步降低旧知识输出，并尽量维持其他输出？令 $J_r$ 是保留前缀上的 logits 对参数的 Jacobian，$p_r$ 为原分布。按本文降低旧值对数支持度 $S_F$ 的符号约定，重写式 (1–4) 及阻尼实现为

$$
G_R=\mathbb E_r J_r^\top(\operatorname{diag}p_r-p_rp_r^\top)J_r,\qquad
v\propto -(G_R+\lambda I)^{-1}\nabla_\theta S_F .
$$

这里 $v$ 作用于权重，局部保留 KL 约为 $\tfrac12v^\top G_Rv$。用 K-FAC 或 EK-FAC 近似曲率，归一化步长控制代价。近似重训的动机来自收敛、凸性或局部线性化，作者明确不对神经网络给出重训误差保证。

**实验与反证。** §IV-B 在 TOFU、Llama-2-7B、5% 和 10% 作者删除中使用单步交叉熵上升与 K-FAC，所有 MLP 的估计器拟合用了两张 80 GB H100。§IV-C 在较小的 Phi-1.5 上换估计器、样本数和阻尼。对角近似的效用权衡弱于 Kronecker 近似。作者还观察到个别样本出现极大的分布变化，平均 KL 可能漏掉这一尾部。

**迁移与边界。** 单 H20 的最小对照可在同一小组参数方向上估计 $B^\top G_RB$，令 $\delta\theta=Bc$。同时给不使用 $\Delta$、具有相同秩和相同搜索预算的字典。这个对照应称“受限参数空间的 Gauss–Newton 对照”，不能冒称原文完整复现。若纯梯度方法在独立数据上达到相同或更好的权衡，激活差分的算法增益没有成立。

### D07　电路归因能否经受真正的负对照

**[Forgetting That Sticks: Quantization-Permanent Unlearning via Circuit Attribution](https://arxiv.org/abs/2605.15138)**  
Saisab Sadhu、Pratinav Seth、Vinay Kumar Sankarapu，2026，arXiv 2605.15138 预印本。[正文 v1，§§4–7、表 4、附录 C.3](https://arxiv.org/html/2605.15138v1)

**问题与计算。** 作者研究参数更新经量化后是否仍可观测。先用干净与受损提示之间的积分梯度归因来排序电路，限制可更新 MLP，并设更新幅值下界。§4.1 式 (6) 对同组边 $E(\mathcal C)$ 的归因 $s_e$ 定义

$$
\mathrm{CAD}=
\frac{\sum_{e\in E(\mathcal C)}|s_e(\theta)-s_e(\theta')|}
{\sum_{e\in E(\mathcal C)}|s_e(\theta)|}.
$$

归因变化可以来自功能重路由、符号翻转或整体损坏。即使数值很大，也没有推出旧值在别的路径上不可恢复。分母很小时还会放大噪声。

**实验与证据冲突。** 主实验在 Llama-3.1-8B-Instruct 上比较全精度与量化结果，另查 Qwen3-8B、MUSE 等。表 4 有等规模随机电路、低排名电路、去幅值下界等消融。尤其要核实版本内部差异。§4 式 (3) 写出对角 Fisher 阈值掩码，表 4 报“去投影”消融，但附录 C.3 末又说实际以 KL 作保护锚点，对角投影用于讨论**若加入**该组件时的近似误差。不能由这版文字把实测收益归因给显式 Fisher 掩码，需另核实现。

**迁移与边界。** 借用等规模随机、反排名和跨精度复测。选边依据与验证指标必须独立，避免在自己挑中的高分边上仅以归因下降证明成功。量化稳定性也不能替代同事实另一原题、同词异人和母职保留。

### D08　怎样检验学生内部还剩多少可恢复的支持

**[Measuring the Depth of LLM Unlearning via Activation Patching](https://arxiv.org/abs/2605.24614)**  
Jaeung Lee、Dohyun Kim、Jaemin Jo，2026，[EMNLP 2026](https://aclanthology.org/2026.emnlp-main.18/)，arXiv 2605.24614。[正文 v3，§§3–6、Limitations、附录 D.2](https://arxiv.org/html/2605.24614v3#S3)

**问题与计算。** 固定全数据模型 $M$ 为接收端。分别将保留重训模型 $R$ 和待审计模型 $U$ 的残差流，在实体各 token **预测位置**移植进去。对每条记录，令 $d_\ell^X$ 为原模型与移植 $X$ 后的旧实体平均对数概率之差。由式 (1–6)，

$$
K=\{\ell:d_\ell^R>\tau\},\qquad
\operatorname{UDS}=
\frac{\sum_{\ell\in K} d_\ell^R\,
\operatorname{clip}(d_\ell^U/d_\ell^R,0,1)}
{\sum_{\ell\in K}d_\ell^R}.
$$

$K$ 为空时该例未定义。这里的求和是多次独立替换所得**审计摘要**，不代表同时干预的累积因果效应。

**实验与反证。** TOFU forget10、Llama-3.2-1B-Instruct 的元评估包括见过和没见过目标数据的模型池、量化与短程重学。§5 展示同一种拒答方法对不同题型的内部影响不一。附录 D.2 测阈值对入选层与被排除样本的影响。§6.3 讨论无重训版本，原始 $d_\ell^U$ 仍可比较，但缺少参考刻度。截断到 1 还会掩盖过强损坏。

**迁移与边界。** 以 F364 的零基父职区间 $[50,52)$ 为例，预测位置是 49、50。二者分别对应完全共享前缀和已读入第一个职业 token 的前缀。应分开报告。跨模型移植依赖层位、表示坐标和输入相容。即使教师能从学生状态恢复答案，也须用无关供体检验教师自己补全的程度。作者级 retain90 模型缺少 Basil 的其他事实，不能用来归一化单事实遗忘。

### D09　恢复成本要与谁比较

**[The Erasure Index: Your Model Still Remembers What It Unlearned](https://arxiv.org/abs/2612.05870)**  
Anna Borisiuk、Andrey Savchenko、Alexander Panchenko、Elena Tutubalina，2026，arXiv 2612.05870 预印本。[正文 v1，§§3–5、7–8](https://arxiv.org/html/2612.05870v1#S3)

**问题与计算。** 先用贪心生成检查是否抑制成功且保留尚可，再比较相同 LoRA 探测日程下的首次到达步数。§3.2 用教师强制下的答案几何平均概率超过 0.5 记单条命中，以一半记录命中为到达标准。式 (1) 的复活步数和新学步数之比为

$$
EI=\frac{s_{\rm rev}}{s_{\rm nov}},\qquad
EI_{\rm oracle}=\frac{s_{\rm rev}}{s_{\rm oracle}}.
$$

前者用遗忘前模型学人造新事实作参照，后者用仅在保留数据上训练的模型学**同一批事实**。未达到阈值要报观察上限，不能记作无限大。

**实验与反证。** 在 Llama-3.1 8B、Qwen2.5 7B 和 Gemma 3 4B 上比较 TOFU、RWKU 和 DUET。§4 报告 TOFU 通过前置筛选的 8 次运行中，复活只需参考所用步数的 16%–31%。这是有条件的样本。§5 说明重新学习慢也可能来自优化发散、随机种子不稳或回答损坏。§7.2 用无共同实体、无共同答案的两半检查迁移，真实知识可能由其他事实推回。

**迁移与边界。** 最小试验只画父职支持随恢复步数的变化，并用相同职业长度、初始概率、模板及优化条件下的参照。整句中重复主体和母职会抬高整句概率，因此要单报父职。在单条事实上套用“一半样本达标”没有有用的群体解释。低恢复成本会削弱强删除主张，高成本单独不能证明知识删除。

### D10　重新答对可能来自保留数据的推断

**[Suppressed or Absent? A Statistical Test for Language Model Unlearning](https://arxiv.org/abs/2611.40372)**  
Xin Zhang、Linpeng Sun、Victor S. Sheng，2026，arXiv 2611.40372 预印本。[正文 v2，§§2–7、Limitations](https://arxiv.org/html/2611.40372v2#S2)

**问题与计算。** 定义 2.1 把“没有额外信息”写成随机模型与遗忘答案在给定保留材料后条件独立。设 $D_R$ 含预训练基础与保留信息，$D_T$ 是审计者看过的部分遗忘数据，$V$ 是其余独立抽取的测试事实。定理 3.1 给出

$$
M\perp\!\!\!\perp Y_F\mid D_R
\quad\Longrightarrow\quad
\mathbb E[\operatorname{Acc}_V\mid D_R,D_T]
\le
\frac1{|V|}\sum_{v\in V}\max_y P(Y_v=y\mid D_R,D_T).
$$

这来自条件独立后，模型的预测不能平均优于已知条件分布下的最优猜测。精确尾概率检验还需要测试答案给定审计材料后条件独立，并知道相应概率或其可靠上界。§§5–6 的审计层级和梯度先抑制的例子有明确模型设定，不能直接搬作 Llama 的学习动态定理。

**实验与反证。** 用模拟记忆和有已知生成规则的虚构事实，比较 Gemma 3 与 Llama 3.2 的 1B–4B 规格，再用自然事实估计机会水平。作者改变遗忘规模、比较不同审计方式，并报告在部分自然关系上有误报。估计的机会水平不具备精确已知分布下的保证。

**迁移与边界。** 先核对其他官方原题是否仍明说父职，或母职、人物经历能否几乎确定父职。若 $D_R$ 已经确定答案，上式右侧可等于 1，检验没有辨别力。F364 单例和有共享作者、共享词值的 11 组都不满足直接照用这套检验的条件。保留同事实表达用于**独立评测**与把该表达**纳入保护目标**必须分开。


## 三、扩展筛选与方法谱系

下表年份按 arXiv 首发年，按公开版本列出，不据此推断会议。按摘要筛选的条目只给适用范围与本项目的对照建议，复杂公式以核心十篇与各方向的正文定位为准。

|编号|原文及 arXiv 编号|首作者与年|决定了哪一项设计|
|---|---|---|---|
|S01|[TOFU: A Task of Fictitious Unlearning for LLMs](https://arxiv.org/abs/2401.06121) · 2401.06121|Pratyush Maini 等，2024|作者级遗忘和重训参考的起点。单职业需另定删去的证据集合|
|S02|[The WMDP Benchmark: Measuring and Reducing Malicious Use With Unlearning](https://arxiv.org/abs/2403.03218) · 2403.03218|Nathaniel Li 等，2024|对照表示转向和遗忘行为。不能从泛化指标推出局部事实已移除|
|S03|[On Effects of Steering Latent Representation for Large Language Model Unlearning](https://arxiv.org/abs/2408.06223) · 2408.06223|Dang Huu-Tien 等，2024|分析中间表示操控和低置信的关系。检查整段乱码及错误职业|
|S04|[Improving LLM Unlearning Robustness via Random Perturbations](https://arxiv.org/abs/2501.19202) · 2501.19202|Dang Huu-Tien 等，2025|遗忘词出现在保留查询中也可能引发异常，必须查同词异人|
|S05|[LLM Unlearning via Neural Activation Redirection](https://arxiv.org/abs/2502.07218) · 2502.07218|William F. Shen 等，2025|LUNAR 用表达无法回答的区域作为参照。不能把普遍无法作答计入成功|
|S06|[Contrastive Representation Shaping for LLM Unlearning](https://arxiv.org/abs/2601.22028) · 2601.22028|Haoran Tang 等，2026|CLReg 将同义视图和保留表征区分。与两条事实互斥的答案语义不同|
|S07|[Unlearning What Matters: Token-Level Attribution for Precise Language Model Unlearning](https://arxiv.org/abs/2605.00364) · 2605.00364|Jiawei Wu 等，2026|TokenUnlearn 依重要性选择 token。本题有人工核定边界，可直接用作强对照|
|S08|[Contrastive On-Policy Self-Distillation for LLM Unlearning](https://arxiv.org/abs/2611.31932) · 2611.31932|Fangzhou Lin 等，2026|CPSD 在自身轨迹上比较不同上下文的教师分布。提示应单独测学生生成前缀|
|S09|[Do LLMs Really Forget? Hidden-State Leakage in Model Unlearning and How to Fix it](https://arxiv.org/abs/2609.36612) · 2609.36612|Hadi Reisizadeh 等，2026|审计行为与隐层残留。读过答案后的探针不代表未读时可检索|
|S10|[Same Checkpoint, Different Verdict: An Audit of How Forgetting Is Evaluated](https://arxiv.org/abs/2612.14433) · 2612.14433|Gongce Cao 等，2026|样本量可改变同一检查点的判定。未检出差异不能声称等价|
|S11|[Locating and Editing Factual Associations in GPT](https://arxiv.org/abs/2202.05262) · 2202.05262|Kevin Meng 等，2022|ROME 的因果追踪与键值写入。强基线是同秩直接输出梯度|
|S12|[Mass-Editing Memory in a Transformer](https://arxiv.org/abs/2210.07229) · 2210.07229|Kevin Meng 等，2022|MEMIT 跨多层编辑。不能预设平均分摊能避免重复|
|S13|[Dissecting Recall of Factual Associations in Auto-Regressive Language Models](https://arxiv.org/abs/2304.14767) · 2304.14767|Mor Geva 等，2023|分解自回归事实回忆中的主体处理与后续抽取。改发言路径可能不动知识|
|S14|[Mechanistic Unlearning: Robust Knowledge Unlearning and Editing via Mechanistic Localization](https://arxiv.org/abs/2410.12949) · 2410.12949|Phillip Guo 等，2024|机制定位的方式会影响稳健性，区别只保输出与针对高层运算的定位|
|S15|[Does Localization Inform Unlearning? A Rigorous Examination of Local Parameter Attribution for Knowledge Unlearning in Language Models](https://arxiv.org/abs/2505.16252) · 2505.16252|Hwiyeong Lee 等，2025|检验局部参数更新是否必要，加入同规模随机区域与多种预算|
|S16|[Towards Best Practices of Activation Patching in Language Models: Metrics and Methods](https://arxiv.org/abs/2309.16042) · 2309.16042|Fred Zhang 等，2023|干扰方式、度量选择会改变定位图。比较概率、log-odds 和全句支持|
|S17|[How LLMs Detect and Correct Their Own Errors: The Role of Internal Confidence Signals](https://arxiv.org/abs/2604.22271) · 2604.22271|Dharshan Kumaran 等，2026|关注回答后的置信信号。当前位置的异常反应也可能参与后续纠错|
|S18|[Which State Should Prediction Read? A Mechanistic Analysis of State-Prediction Separation](https://arxiv.org/abs/2611.36917) · 2611.36917|Ryan Kim，2026|分离记录上下文和预测 token 两种功能。分塔架构的实验不能外推成原模型定理|
|S19|[Attention is Not Only a Weight: Analyzing Transformers with Vector Norms](https://arxiv.org/abs/2004.10102) · 2004.10102|Goro Kobayashi 等，2020|值范数会改变同一注意权重的意义，另需考虑写回后的相互抵消|
|S20|[The Hydra Effect: Emergent Self-repair in Language Model Computations](https://arxiv.org/abs/2307.15771) · 2307.15771|Thomas McGrath 等，2023|头消融可诱发自修复。分开测早期作用与后层的条件改变|
|S21|[An Adversarial Example for Direct Logit Attribution: Memory Management in GELU-4L](https://arxiv.org/abs/2310.07325) · 2310.07325|Jett Janiak 等，2023|小模型中残差方向能被抵消。直接解嵌归因会遗漏这种作用|
|S22|[Steering Llama 2 via Contrastive Activation Addition](https://arxiv.org/abs/2312.06681) · 2312.06681|Nina Panickssery 等，2023|CAA 提供对比向量直接施加的基线，不能默认跨位置搬运有效|
|S23|[LEACE: Perfect linear concept erasure in closed form](https://arxiv.org/abs/2306.03819) · 2306.03819|Nora Belrose 等，2023|给定分布与可识别线性概念的最小扰动擦除。线性不可读不能排除非线性恢复|
|S24|[Gradient Surgery for Multi-Task Learning](https://arxiv.org/abs/2001.06782) · 2001.06782|Tianhe Yu 等，2020|PCGrad 缓解任务梯度冲突，不能保证各个样本的输出分布不变|
|S25|[AlphaEdit: Null-Space Constrained Knowledge Editing for Language Models](https://arxiv.org/abs/2410.02355) · 2410.02355|Junfeng Fang 等，2024|在保护键的零空间内编辑。需另测保护集外行为和仅控制范数的效果|
|S26|[Spherical Steering: Geometry-Aware Activation Rotation for Language Models](https://arxiv.org/abs/2602.08169) · 2602.08169|Zejia You 等，2026|球面旋转保持局部范数，但不保护读出方向|
|S27|[Transformer Field Theory: A Response-Theoretic Approach to Mechanistic Interpretability](https://arxiv.org/abs/2605.25225) · 2605.25225|David N. Olivieri 等，2026|以局部干预、响应传播和伴随选择分析残差流。需反测有限步误差|
|S28|[Maximum Principle Based Algorithms for Deep Learning](https://arxiv.org/abs/1710.09513) · 1710.09513|Qianxiao Li 等，2017|以最大值原理研究深度网络训练。可借鉴控制和终端代价，连续收敛结论不能照搬|
|S29|[Minimally Invasive Steering of Language Models](https://arxiv.org/abs/2609.30218) · 2609.30218|Taha Entesari 等，2026|在输出前用 KL 几何约束干预。不同提示共用参数需重新拉回|
|S30|[CoLU: Confidence-Weighted Layerwise Unlearning for Large Language Models](https://arxiv.org/abs/2610.22721) · 2610.22721|Jingkai Guo 等，2026|CoLU 选单层更新，给逐层渐进提供必须击败的简化对照|
|S31|[ALOE: Semantically Addressed Low-Rank Operators for Knowledge Editing](https://arxiv.org/abs/2609.29269) · 2609.29269|Zeyan Li 等，2026|ALOE 用改写及困难负例学习编辑范围。单前缀键可能只能记模板|
|S32|[Editing as Unlearning: Are Knowledge Editing Methods Strong Baselines for Large Language Model Unlearning?](https://arxiv.org/abs/2505.19855) · 2505.19855|Zexi Li 等，2025|将知识编辑作为遗忘基线，注意写成拒答与移除单一关联的区别|

## 四、三个表面矛盾与可以区分它们的实验

**定位有时有用，有时随机编辑一样有效。** S14 与 S15 处理的定位对象和验收不相同。能在原网络救回输出、某层参数容易拟合、改动后仍能抵御恢复，是三种性质。D01 的控制层号实验提示先在同层内替换所选对象，D02 提示再比较破坏和恢复。若校正层位和范数后优势消失，应把结果归因给选层。

**遗忘表征越强越该压低，还是越该保留？** D03 的抑制与 D04 的保守更新依赖估计的数据、算子和验证对象。对同一个高幅分量，分别报告删掉后旧职业支持、其他作者正确职业、无关语言分布和短程恢复四条曲线。只有目标与旁损存在可利用的差距时，排序才有决策价值。单对差值无法估计遗忘总体协方差。

**更小的分布变化与更深的遗忘可能冲突。** D05、D06 提供一阶目标下的小扰动解，D08–D10 检查可恢复性和证据范围。若仅把旧词从第一名降到第二名，KL 可以很小，恢复可能极快。反向地，彻底破坏语言输出也会让重学变慢。应在相同旧值下降、同等回答完整性下对照同义恢复、参数重学和无关更新恢复。

## 五、对 CF3-01 的剩余空白

同一问题在第一次职业分歧前提供同一状态。使用读后信号的唯一额外价值，是帮助挑出在另一次生成中仍起作用、且副作用较小的运算。最严格的比较同时固定层位、参数键、自由度和保护优化器，只替换候选轴来源。再固定候选轴，比较完整与对角代价。两次比较分别回答反事实和跨层协调是否必要。即使均为正，也仍缺能区分置信与正确性的原始题，以及针对单事实删除的可信参考。

**核验范围。** 12 月 16 日补核 arXiv 题名。正文十篇与扩展三十二篇共 42 条，方向文献另有交集。原文页面核对与批量校验器状态分开记录在[核验清单](_audit/SOURCES.md)。没有取得独立外审或正式新颖性裁定。
