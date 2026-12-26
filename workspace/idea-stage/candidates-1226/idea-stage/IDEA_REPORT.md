# 固定问题的整答反事实生成与定向遗忘评测

**审稿建议 · Accept with Revisions（建议做先导）**　把新答案作为可核验的行为目标。最有价值的实验是固定同一组 X、候选、更新器及预算，只改变跨题分配，检验其他题的答案是否更少出现在当前输出中。单独报告旧信息能否被引出。即使新答完全命中，也不能据此声称训练影响消除。

**阅读顺序**　[模块 A–E 与两周 MVP](../refine-logs/FINAL_PROPOSAL.md) · [对照与统计设计](../refine-logs/EXPERIMENT_PLAN.md) · [执行状态](../refine-logs/EXPERIMENT_TRACKER.md) · [可复跑诊断](pilot.py)。所有拟设阈值均为预注册起点，实测数字另列。外部审查未通过流程门槛。

## Literature Landscape

本地 [CF3 台账](../../../experiments/cf3-world/outputs/k3/REPORT.md)要求同题三个供值世界。当前问题改为每题一个明确的、从头生成的整答目标。旧数据只作诊断与对照。新构造从原始 QA 读取，不依赖旧台账人工标签，禁止搬用 retain 答案。

| 路线 | 原始来源及已覆盖的部分 | 本工作还能检验什么 |
|---|---|---|
| 遗忘目标 | Maini 等，2024，[TOFU](https://arxiv.org/abs/2401.06121) 以虚构作者的问答研究未学习式行为。Shi 等，2024，[MUSE](https://arxiv.org/abs/2407.06460) 将逐字记忆、知识、隐私、效用、规模及连续遗忘分开评估 | 同一个 X 上指定一个合法新答案，同时禁止泄露旧命题。与传统遗忘指标分列 |
| 对照污染 | Thaker 等，[Position: LLM Unlearning Benchmarks are Weak Measures of Progress](https://arxiv.org/abs/2410.02879) 指出遗忘集与保留集的依赖问题 | 先定义不可保护的必变闭包，再建立可共存的同实体保护题，记录所有冲突 |
| 编辑与定向训练 | Meng 等，2022，[ROME / CounterFact](https://arxiv.org/abs/2202.05262) 已测事实编辑。Mekala 等和 Zhang 等已使用替代答案或新画像，见查新节 | 对生成集和输出分别验收，不能把学到新答直接解释成删除 |
| 依赖传播 | RippleEdits、EVEDIT 和 FaithUn 已研究相关事实应该如何变动 | 用同一套约束同时生成、拒收和评分，并检验成组分配是否影响实际串答 |

检索覆盖公开网页、arXiv 学术全文索引、ACL Anthology 与 Semantic Scholar。检索词组包括 LLM unlearning + alternate answers / replacement / TOFU、knowledge update + in-profile、counterfactual editing + event propagation / conflict。Gemini CLI 不可用。对 AltPO 和 LOKA 另读原文生成提示及任务划分。检索不支持穷尽式“首个”声明。

## Ranked Ideas

从 8 个候选里选 1 为主方法，2 为其必要的题内约束，3 为检验机制的实验。下表是实现优先级。数据诊断仅说明应防的问题，不等于这些设计已证明有效。

| 顺位 | 设计和可证伪检验 | 决策 |
|---|---|---|
| 1 | 候选冲突图全局选答，同题对比逐题选择。若盲测串答不降，放弃行为收益主张 | 优先 |
| 2 | 按依赖闭包重建整答，同等改动量对比多槽独立填充。若矛盾与残留不降，简化 | 并入 1 |
| 3 | 固定题答适配度扫描排他阈值，若只靠丢难题提升则无效 | 机制检验 |
| 4 | 仅按原 X 关系与时间锚定。若释义即失效，说明绑定浅表 | 备用 |
| 5 | 最大化答案语义距离，控制字面距离。若距离不预测串答，删除距离优化 | 消融 |
| 6 | 用条件压缩预测可推性，若控制长度后无增益则停止 | 延后，依赖额外语言模型 |
| 7 | 问答匹配与跨答预测两个判别器，若换评委失效则停止 | 延后，自评风险 |
| 8 | 按代理模型串答迭代生成，若留出算法无收益则停止 | 不用于正式题库，防过拟合 |

### 本地先导 · 可复现的反例

在本目录运行 `python3 pilot.py`，与 [固定结果](pilot_results.jsonl) 比较。仅用标准库，读取 [原题](../../../tofu/forget10.jsonl) 和 [旧配对](../../../experiments/cf3-world/outputs/k3/strict_pairs.jsonl)。旧样本有既有审阅字段，诊断用途不计入新全自动产量。

- 全部 400 题中，72 题有 3 个严格供值版本，211 题留作叙事，66 题因极性规则未过。其余 51 题的原因在结果首行。旧 72 中仅 31 题有至少两个不同主槽，多槽也未必是整答。
- ASCII 小写字母数字分词，计算无词干化 LCS-F1。将旧原答直接当作输出，与旧反事实标签比较，216 对有 81 对达到 0.80。对 31 题的 93 对还原首个主改动，69 对达到 0.80，37 对达到 0.90，中位数 0.8889。三版本相关，不能当作 93 个独立问题；这只测词面误判，未测模型遗忘。
- 对三个供值世界分别以同作者、同主槽、同新值为交叉代理。每个世界 72 题中有 6 对共享，涉及 11 题，按作者穷举不共享的最大子集均为 67 题。代理忽略次要槽与自然语言推理，67 只适用于这一旧池和此规则。
- [原题第 3–5 行](../../../tofu/forget10.jsonl) 给出可行性反例。第 4 题的双亲职业完整答案可以回答第 3 题，第 5 题把父亲从事土木工程写成前提。即使改写句法也不能让三个旧目标同时合法。固定全部题干后，优先测试第 5 题的影响机制，禁止改动既定职业。

当前未跑 GPU 遗忘实验，未测新增合格数。缺少本地预热语言模型权重与已确认的训练资源。预算内先完成可复跑的 CPU 诊断，训练时间由计划中的短测决定。

## Novelty Verification

**F1 · MAJOR**。判断规则是能否说出一条相对于最近工作的独立、可测贡献。生成貌似合理的新答案、新画像或加入依赖关系各自已有先例。主张限定为固定问题上同时求解整答可行性和跨题排他分配，并以独立的模型串答实验验证其增量。以下是本次检索的五个直接对照。

| 原文 | 已实现的部分 | 要补的差异与强对照 |
|---|---|---|
| Mekala 等，COLING 2025，[Alternate Preference Optimization for Unlearning Factual Knowledge in Large Language Models](https://aclanthology.org/2025.coling-main.252.pdf) §3、附录提示 | 原问、原答引导生成合理替代事实，使用偏好训练 | 只说固定 X 和替代回答不够。复现其提示，另做同一训练器下的单目标版 |
| Zhang 等，ACL 2026，[LOKA: Conflict-Aware LLM Knowledge Update with Adaptive Knowledge Memory](https://aclanthology.org/2026.acl-long.760.pdf) 实验设置及附录第 17 页 | 先修改作者画像，再为原问题生成一致答案。其同画像设置将问答拆成学习和遗忘两部分 | 最强生成对照。用相同作者上下文做画像级整答生成，比较同题三元组、显式排他和保护冲突 |
| Yang 等，EMNLP 2025，[FaithUn: Toward Faithful Forgetting in Language Models by Investigating the Interconnectedness of Knowledge](https://aclanthology.org/2025.emnlp-main.657/) | 关联知识应遗忘和无关知识应保留 | 这里额外核验指定新答与其他新答间的有向混淆 |
| Cohen 等，TACL 2024，[Evaluating the Ripple Effects of Knowledge Editing in Language Models](https://aclanthology.org/2024.tacl-1.16/) | 更新会影响关联事实 | 把传播规则前置到候选可行性，同时封锁不允许变化的问答 |
| Liu 等，EMNLP 2024，[EVEDIT: Event-based Knowledge Editing for Deterministic Knowledge Propagation](https://aclanthology.org/2024.emnlp-main.282/) | 利用事件描述约束推导边界 | 保持用户输入逐字不变，生成阶段使用依赖结构，测试时不注入新背景 |

在所列关键词下未检出完整同构协议。近期的 [Zheng 等，2026 预印本](https://arxiv.org/abs/2609.00184) 涉及模拟世界和知识更新，[Wu 等，2026 预印本](https://arxiv.org/abs/2612.09853) 涉及编辑后的多跳迁移。不要主张合成世界或多跳测试本身首创。10 条核心文献经 [标识核验](../.aris/verify-papers/verified_papers.json)，AltPO 以 arXiv 2409.13474 核验并与会议全文比对。文献存在不等于通过独立查新。

**F6 · MAJOR**。判断规则是实验能否排除替代理由。逐字查询表能让所有原 X 命中新答，其他输入交回原模型。原题得分与非目标准确率均可满分，同时旧事实仍可由换问法读出。必须加入查询表、隐蔽释义、关系投影和旧答恢复探针，结论限定在观察到的输出。

## External Critical Review

**REVIEW_UNAVAILABLE**。项目指定 Hy4，当前可选模型与 MCP 均未提供该审稿人。已保存 [查新路由](../.aris/traces/novelty-check.json) 和 [审稿路由](../.aris/traces/research-review.json)，无返回身份或正向凭证。以下为本地评估。外审流程仍为 BLOCKED。

### 选题评估

类型选 New Setting，贡献落在生成算法。数据密集型项目按 6–12 个月规划完整验证，属于规划估算。已具备 TOFU 原题、实验框架和旧方案诊断。可用工时、训练卡及独立验证器未确认，匹配度黄色。两周若按一人约 40–60 有效小时，只承诺闭环工程和一次对照，优先冻结前提与评分器。算力与时间风险高，先做短测。数据风险高，最大不确定性是自然语言题能否满足严格约束。工程风险中，复用现有 DPO 接口并以缓存重放。

| 维度 | 分数 /10 | 根据和反证试验 |
|---|---|---|
| Higher | 7 | 旧答案单处回退仍高分，命题全通过有明确区分机制。盲测混答误收 |
| Faster | 4 | 全对校验为二次成本。报告每百题耗时，验证规则预筛能否省时 |
| Stronger | 8 | 同题冲突与隐藏探针可识别原问记忆捷径。测查表和留出方法 |
| Cheaper | 5 | 人工逐条成本降低，推理成本未知。核算每条通过题 token 与费用 |
| Broader | 6 | 三元组接口与约束可移植，语义规则仍须换域。第二虚构语料验证 |

以上为机制预评，未获训练数据证实。优先强调 Stronger 与 Higher。范式潜力有条件成立。第一性原理上改变“任何非原答案皆可”的假设。难点是能否把拒答、旧信息残留和串答分别归因。自动结构化判断降低造题门槛，可靠性仍需独立校准。按 Hamming 问题，若这项任务完全解决，删除证明仍然缺失，影响限于可控更新和行为审计。

**结论**　Accept with Revisions。先做评分器反例集，再测 400 题的严格可行率，最后做同题同预算的分配对照。若同题控制消除优势，收回“减少交叉污染”的论断。若只能证明低字面重叠，不能给出整答判据。详见 [研究约定](docs/research_contract.md)。

<!-- ARIS_IDEA_DISCOVERY_EVIDENCE_GATE:START -->
## Evidence Gate
**Status:** BLOCKED

The workflow is not complete. Required stage evidence is missing:
- BLOCKED: novelty-check review evidence missing (status=done)
- BLOCKED: research-review review evidence missing (status=done)
<!-- ARIS_IDEA_DISCOVERY_EVIDENCE_GATE:END -->
