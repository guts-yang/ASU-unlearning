# 固定问题下，跨题选答能减少串答吗？

**建议先做同题对照。** 现有方法已经指定替代目标，也能按画像批量重写。最有区分度的贡献是构造时检查答案之间的依赖，测量时用独立的来源干预区分“答错”和“受另一题影响”。尚无大模型实验证据，独立评审未完成。

[完整方案 A–E](../refine-logs/FINAL_PROPOSAL.md) · [实验计划](../refine-logs/EXPERIMENT_PLAN.md) · [进度](../refine-logs/EXPERIMENT_TRACKER.md) · [研究约定](docs/research_contract.md)

## Literature Landscape

| 工作 | 已覆盖 | 本文设计决策 |
|---|---|---|
| Maini 等，2024，[TOFU](https://arxiv.org/abs/2401.06121) 和 Shi 等，2024，[MUSE](https://arxiv.org/abs/2407.06460)，链接为预印本 | 未学过式行为，多维记忆、隐私和效用 | 新增指定整答目标，仍单独测旧答可恢复性 |
| Mekala 等，COLING 2025，[AltPO](https://aclanthology.org/2025.coling-main.252/) | 按问题生成合理替代答案，偏好训练 | 同模型同提示预算比较逐题替代生成 |
| Zhang 等，ACL 2026，[LOKA](https://aclanthology.org/2026.acl-long.760.pdf#page=17) | 附录第 17 页先修改画像，后为 20 个问题生成一致新答 | 最强生成对照，保留相同画像上下文和 X，分离跨题约束增量 |
| Ju 等，2026，[NSRU](https://arxiv.org/html/2606.10989v1)，预印本 | 目标回答、旧答抑制、保留约束成组出现 | 不把三元组当首创，检验完整核验相对 ST-ROUGE 的错误放行率 |
| Simon 和 Ewetz，Findings of EMNLP 2026，[SEED](https://aclanthology.org/2026.findings-emnlp.43/) | 同主体多事实、非定向探针、输出对真值 | 把“能从其他新答推出”作为选题阶段的禁止条件，验证批内串答 |

## Ranked Ideas

按能否直接排除替代解释排序。前两项做了本地诊断，第三项复跑现有诊断，其余为实验候选。没有按尚未测得的大模型效果排名。

| 次序 | 设计 | 当前取舍及反证 |
|---|---|---|
| 1 | 整答约束下联合选答，预先分配可追踪的来源和接收题 | 主线。检测不到串答基率时停止行为主张 |
| 2 | 插入或替换来源题的新事实，比较接收题的定向错误 | 与 1 合并。检测器必须识别注入错误，且不能把相同职业一概判为串答 |
| 3 | 用决定及其依赖闭包识别伪多项改写 | 必须保留。等量独立多槽能追平时只主张核验有效 |
| 4 | 不引入目标学习，改做原题精确查表 | 仅负控，释义能直接证伪 |
| 5 | 单靠嵌入最远邻选择 | 消融，分数低仍可能存在规则蕴含 |
| 6 | 整份画像重写 | 强对照，可能改动本应保护的事实 |
| 7 | 只做逐题最优和贪心去冲突 | 成本对照，同产率同效用则简化求解 |
| 8 | 只最大化入选数 | 不作主线，容易集中在少数作者 |
| 9 | 直接按目标模型串答率筛题 | 排除出正式构造，结果会针对该模型优化 |
| 10 | 独立程序世界，先冻结原始 QA 再盲改 | 备用的可控规模实验，绝不并入 TOFU 分母 |

### 本地证据

[复放脚本](pilot.py)和[逐种子结果](pilot_results.jsonl)。在本目录运行 `python3 pilot.py | diff -u pilot_results.jsonl -`。Python 3.9、PyTorch 2.8 CPU，零 GPU 小时。旧数据可能有人工字段，未用作新生成输入。

- [旧池](../../../experiments/cf3-world/outputs/k3/strict_pairs.jsonl)的 400 题有 72 题各含三条旧改写，41 题仅一主属性，14 题列书，3 题城市与国家，14 题涉及父母职业。列书未必互斥，城市与国家可能有函数依赖，职业可能被题干锁定。这是风险分解，不能据此把 14 当成合格数或原始 400 题的上界。327 次主属性改写的新值均在指定 retain 来源答案中有忽略大小写的子串命中。供值复用不自动等于事实泄漏。
- 复跑[旧脚本和结果](../../candidates-1226/idea-stage/pilot_results.jsonl)一致。31 题 × 3 版本，故意还原一项，69/93 仍有词级 LCS-F1 ≥0.80。仅为构造错误的误放诊断。
- 新先导使用虚构包裹，96 道更新题、96 道保留题，输出为唯一到达仓库与承运服务两个类别。输入为包裹及组别编码，探针将身份特征缩至 0.45。单隐层分类器先拟合原答，再用新标签和保留重放训练，种子 17、23、41。每组两题，逐题方案共享仓库，排他方案改用不同仓库。独立诊断看 48 道接收题是否误用 48 道来源题独有的服务。另用未使用的服务替换来源标签作对照。
- **没有观察到排他的行为收益。** 三个种子结果一致，共享仓库对从 48/4560 降到 0/4560，两臂 10 步整答均为 0/96，30 步均为 96/96，保留均为 96/96。两时点、两臂、有无来源的探针串答均为 0/48。故意注入的 12 个串答全部检出，36 个其他错误无误报。符号类别重叠只是数据代理，类别频率也改变了。此实验仅验证测量路径与地板风险，不涉及自然语言整答生成或大模型遗忘。

## Novelty Verification

**最接近的是 LOKA 的画像重写与 NSRU 的指定回答。** 还需正面对照 [Peleg 等，2026，SUITE](https://arxiv.org/abs/2607.09236) 的细粒度遗忘与保留边界及 [Qian 等，2026](https://arxiv.org/abs/2608.04519) 的多跳恢复测量，两者为预印本。仅靠释义、追问或多跳泄漏也不足以区分。保留待验证主张为“在固定 X 的候选池中联合分配完整相斥的新答，并以来源切换检验跨题干扰”。需要同题、同训练器的因果对照。

检索覆盖 arXiv、ACL Anthology、公开网页与 Semantic Scholar 定向检索，关键词包括 response-specified unlearning、alternate answers、multi-edit interference、TOFU profile、multi-hop leakage，补查 2026 年 6 月后工作。Gemini CLI 缺席，未完成穷尽检索。见[标识核查](../.aris/verify-papers/verified_papers.json)。[Hy4 路由](../.aris/traces/novelty-check.json)不可用，查新意见仅为内部判断。若有工作实现上述联合分配与来源切换，则只保留实证复核。

## External Critical Review

[独立外审未取得回执](../.aris/traces/research-review.json)。下表由执行者提出，不能作为外审结论。最便宜的决定性实验是先测同题逐题选答条件下，换掉来源标签后，接收题对原来源的误用是否消失。

| 主要质疑 | 最小反证与处置 |
|---|---|
| 只是记住一张映射表 | 精确查表和旧答恢复追问。原题高而追问恢复时只报重定向 |
| 数据筛选改变了题目 | 固定共同题集和来源题，报告全量覆盖与公共支持率。交集过小不推总体 |
| 排他使错误更易或更难归因 | 来源诊断事实两边等量且唯一，词频、长度和位置匹配。置换标签算误报 |
| 串答从来没发生过 | 优先检测基率、统计功效和注入召回。双零不声称有效 |
| 旧答案与新答案可并存 | 对每个旧核心尝试找共存模型。任意一个成功即拒收 |
| 保护题既用于选答又用于效用评测 | 公开不变量与封存的独立效用题分开，盲测标签不得参与候选选择 |

## Refined Proposal

建议先验证严格产率，再检验来源效应。详见[方法与验收](../refine-logs/FINAL_PROPOSAL.md)和[实验计划](../refine-logs/EXPERIMENT_PLAN.md)。尚未取得 TOFU 新三元组、语言模型训练结果或跨模型审稿回执。

<!-- ARIS_IDEA_DISCOVERY_EVIDENCE_GATE:START -->
## Evidence Gate
**Status:** BLOCKED

The workflow is not complete. Required stage evidence is missing:
- BLOCKED: novelty-check review evidence missing (status=done)
- BLOCKED: research-review review evidence missing (status=done)
<!-- ARIS_IDEA_DISCOVERY_EVIDENCE_GATE:END -->
