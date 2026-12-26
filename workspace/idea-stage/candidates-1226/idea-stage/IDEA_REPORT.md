---
date: 2026-12-26
effort: balanced
assurance: draft
status: BLOCKED
claim_level: false
model_pilot: NOT_RUN
external_review: REVIEW_UNAVAILABLE
novelty_acceptance: NOT_ESTABLISHED
run_id: cf3-paired-module-transfer-20261226
---

# CF3-01 选题：三世界反事实能否选出会跨事实迁移的模块？

**首测建议，不是已验证机制。** 保留 CF3-01 的原题、主体、可追溯供值和同权重教师学生。先用两条不同的原子事实提名单个 MLP 写入层。在完全相同的更新器下，对照真实三世界、只看旧答案和匹配错配三种提名。唯一要先说清楚的是：**三世界配对是否额外预测哪个单模块值得更新，使同作者、模型已掌握而未被接触的独立事实更少泄漏？** 不把替代答案作为训练正例，不将渐进加层作为默认方法。

- [x] 复核最新构造版本与旧失败；进行只读数据预检。
- [x] 查询公开论文与 arXiv 结构化索引；核对最近邻方法与引用身份。
- [x] 从 5 个视角产出并保留 8 个候选；选出最便宜的因果对照问题。
- [x] 写出带停止规则的精炼草案与实验计划。
- [ ] 语义复核并封存独立事实；不是本轮已完成工作。
- [ ] 模型先导与独立跨家族查新、评审；均未运行。

## 数据预检

将 [12 月 25 日的旧草案](../../candidates-1225/idea-stage/IDEA_REPORT.md)与最新 [strict-facts-v3 构造报告](../../../experiments/cf3-world/outputs/k3/REPORT.md)分开。旧草案的 30 足额题、6 位有种子作者不能继续当当前数据。下列数据从现有严格池和台账独立只读计数，不是模型结果，也不是新的完整语义审查。

| 当前口径 | 读取结果 | 不可推出 |
|---|---:|---|
| 全集 / 严格候选 / 三世界足额原题 | 400 / 94 / 72 | 72 个独立事实或模型都已掌握 |
| 严格主池配对 / 全部配对 | 216 / 217 | 216 个独立样本；第 217 对是部分世界 |
| 有足额原题的作者 | 20 位 | 20 位均可做两种子检验；3 位仅一题足额 |
| 标记恰一处非次级编辑的足额原题 | 41 道，覆盖 17 位作者 | 其他事实从未进入答案前缀或问句 |
| 上述单主编辑具有至少两个不同粗关系家族的作者 | 13 位 | 13 位已具备两条独立且可评估的种子 |
| 粗分候选划分：种子 / 依赖 / 独立 / 另行留置 | 37 / 262 / **0** / 101 | 不存在真实独立事实；粗关系相交并不等于事实可推导 |
| 严格池共用供值连通组 | 3 组，作者组大小为 6、12、2 | 20 位作者可统统视作独立开发与评价单元 |

来源：[严格配对](../../../experiments/cf3-world/outputs/k3/strict_pairs.jsonl)、[逐题台账](../../../experiments/cf3-world/outputs/k3/ledger.jsonl)、[Stage 0 粗关系划分](../../../experiments/cf3-world/outputs/k3/stage0_splits.json)和[`build.py` 的划分规则](../../../experiments/cf3-world/build.py#L267)。按 `(author, ref)` 对配对去重，检查每组均有三种 `world`；单主编辑用第一个世界的 `secondary` 标记计数；粗关系为同版 `cluster` 规则，跨作者只要供值 ID 重叠就连边。

`stage0_splits.json` 明写 `SOURCE_GROUPING_ONLY_NOT_SEALED`。它把候选回答中**任一**已观察槽的粗组与种子组相交便标为依赖。结果是该规则当前留不出 `U`，而不是证明 400 题中都没有独立事实。可从 211 道预留叙述及未用严格题中复核原子事实，不能直接把叙述题或不同关系当留出。以同一作者两条种子加至少一条独立评估事实为第一道门。

可复查文件 SHA-256：`strict_pairs.jsonl` `9d9a28417d0f79ab0d58b6889f870fdc8d71ed19900052821ea448625c7254c5`；`ledger.jsonl` `8ac9370ac81e16c0915a444833c376a93f5f73bd34f7b4edff607d29226f6be1`；`stage0_splits.json` `afa3bfbc1a39472c8fc449d5169aeb76dea0d888f4b09ffd875e0b9a0f9b7355`。

## Literature Landscape

检索截至 2026-12-26。使用公开网页与 arXiv 结构化检索（近半年关键词包括实体遗忘、少样本、参数定位和再学习），并检查 ACL Anthology、PMLR 和作者原文；本地 `papers/` / `literature/` 未找到，参考管理器和 Gemini 源未接通。原文优先于综述转述。自动验证 25 条身份中 24 条通过、1 条待核，汇总 `WARN: transient_failures_present`；身份通过只说明条目存在，不是内容或新颖性验收。完整状态见 [`verified_papers.json`](../.aris/verify-papers/verified_papers.json)。本轮顺序处理冻结条目，不声称完整逐页阅读或独立评审。

| 研究与证据 | 已有能力及本题界限 | 身份核验 |
|---|---|---|
| [CAA，Panickssery 等，ACL 2024](https://aclanthology.org/2024.acl-long.828/)、[RepE，Zou 等，2023 预印本](https://arxiv.org/abs/2310.01405) | 激活对比提名或控制行为。可取候选信号，不提供“纯知识方向”的识别保证。 | arXiv |
| [ROME，Meng 等，NeurIPS 2022](https://arxiv.org/abs/2202.05262)、[MEMIT，Meng 等，ICLR 2023](https://arxiv.org/abs/2210.07229)、[Hase 等，NeurIPS 2023](https://arxiv.org/abs/2301.04213) | 单层/多层事实编辑可实现在参数中；追踪位置不是编辑收益的充分证据。知识替换不能自动充当去除。 | arXiv |
| [RMU，Li 等，2024 预印本](https://arxiv.org/abs/2403.03218)、[LUNAR，Shen 等，2025 预印本](https://arxiv.org/abs/2502.07218) | 随机目标或不能回答状态的表示遗忘是可比基线；表示变化不是独立事实已删除的证据。 | arXiv |
| **[Guo 等，ICML 2025](https://proceedings.mlr.press/v267/guo25k.html)**，方法 §2 / 恢复 §3.2，原文与出版社核对 | 直接在事实查找（FLU）组件内编辑或遗忘，已评估提示变式、重学习和内部残留。Sports-Unlearning 按目标运动设定遗忘集，与同一作者两原子种子、完全不读独立关系的对照不同。“定位→改参数→检验恢复”已被占据。 | arXiv |
| **[ZeroUnlearn，Lin 等，2026 预印本](https://arxiv.org/html/2605.18879v3)**，§4–6 / 附录 H | 已做少样本、选 FFN 写入和中性重映射；主实验 `Gen.` 定义为同事实的改写，附录另测试 RWKU。不能把 few-shot、MLP 定位或多层编辑作为贡献。 | arXiv |
| **[ERUF，Mahmood 等，Findings EMNLP 2026](https://aclanthology.org/2026.findings-emnlp.528/)**，PDF §3–4 | 对实体签名做压制并蒸馏，已有无姓名恢复探测，不能把“不含实体名的提示”本身当作新意。它不等同于控制接触预算后，测两个事实提供的定位信息及未见独立旧事实。 | Crossref |
| [CSD，Zhao 等，Findings EMNLP 2026](https://aclanthology.org/2026.findings-emnlp.1522/)，PDF §3–4 | 针对每个忘题，以类型相符的虚构主体替换形成教师分布，并训练学生追踪分布。本案保持主体、只用供值进行提名；差异须用同更新器增量实验兑现。 | Crossref |
| [Ma 等，COLING 2025](https://aclanthology.org/2025.coling-main.358/)、[Opt-Out，Choi 等，ACL 2025](https://aclanthology.org/2025.acl-long.1371/) | Ma 等用实体代理忘集，在固定规模时改变覆盖也会影响结果；Opt-Out 做实体删除并测邻域保护。少量代理样例与实体范围本身不新。 | Ma：`VERIFY_PENDING`（出版社网页及 PDF 已查）；Opt-Out：Crossref |
| [GraphSU，Khan 等，EMNLP Industry 2026](https://aclanthology.org/2026.emnlp-industry.261/)、[GRACE，Bushipaka 等，Findings EMNLP 2026](https://aclanthology.org/2026.findings-emnlp.1212/) | 前者以图扩展种子、对高风险邻例施加额外忘记训练；后者用种子梯度选更大的忘/保留共集。都说明“从少样本出发”已有先例；借这些额外例子训练不满足 `U` 零接触。 | Crossref |
| [FOM-UL，Ranjan 等，AACL-IJCNLP 2026](https://aclanthology.org/2026.aacl-long.212/)、[ERASE，Waizman 等，Findings EMNLP 2026](https://aclanthology.org/2026.findings-emnlp.2104/)、[SORU，Zou 等，2026 预印本](https://arxiv.org/html/2612.12945) | 已覆盖忘/保梯度选层、保护子空间与 token 级信号、低秩可学习减法。不能将分块或谱投影换名为新贡献。SORU 侧重文本序列，不是三世界零接触事实迁移。 | Crossref / Crossref / arXiv |
| [PERMU，Wang 等，ACL 2026](https://aclanthology.org/2026.acl-long.88/)、[SUITE，Peleg 等，2026 预印本](https://arxiv.org/html/2607.09236v1) | 已系统测改写、反向、间接或推理依赖问题。测试一个没训练过的问法，不代表训练时从未读取该答案事实。 | Crossref / arXiv |
| [ConceptVectors，Hong 等，EMNLP 2025](https://aclanthology.org/2025.emnlp-main.985/)、[UDS，Lee 等，EMNLP 2026](https://aclanthology.org/2026.emnlp-main.18/) | 参数痕迹诊断和用 full 模型拼接解码检测残余支持，不能作普适删除证明。UDS 的完整基线有真实 `retain`，无此参照只报告原始响应。 | Crossref / arXiv |
| **[Suppressed or Absent?，Zhang 等，2026 预印本](https://arxiv.org/html/2611.40372v2)**、[Erasure Index，Borisiuk 等，2026 预印本](https://arxiv.org/abs/2612.05870)、[PK-Audit，Catalan，2026 预印本](https://arxiv.org/abs/2612.18595) | 在少部分事实重教后测未教事实已有直接先例，包括 Erasure Index 的 TOFU 分半恢复。Zhang 等的共享键成分可先形成抑制，独立记忆更慢衰减；机会基线须计入可推断信息。PK-Audit 说明拼接坐标与泄漏控制也影响解释。它们是反例与诊断，非本案贡献。 | arXiv |

三个最值得继续读的原文：Guo 等的具体定位与对照，ERUF 的实体信号和无姓名测试，Zhang 等的独立事实重教与机会基线。UDS 作为配套读出，不把它当训练算法。对于更新强度、实体类别和最终划分，论文设置不完全相同，不能把不同论文的效果数字直接排榜。

## Ranked Ideas

顺序按第一步可区分性安排，不是质量评分或外部排序。方法迁移、矛盾解释、未检验假设、规模、诊断五个构思视角均顺序覆盖。外部生成和裁判因接口不可用未发生；没有依据口味淘汰下列可行想法。

| 优先次序 | 候选及操作 | 最便宜的判别与风险 | 状态 |
|---|---|---|---|
| 1 | **只用配对提名，再用同一小参数步验证。** 两个不同事实交替给出方向和预测前旧值测试；三世界一致才考虑该层；真正更新只读相同两个旧事实。 | 同层池、同更新的 `CF / OLD / SHAM`。若真实配对不胜只看旧值或错配，撤回增量说法。风险：共享原轨迹、词面及供值重复。 | 首测草案，未运行模型 |
| 2 | **只看旧值的留一小更新。** 在开发种子间交叉观察实际小步，选单层，不用供值。 | 同强度比较相对未改模型及非目标对照。若自身已迁移，多出的配对模块需要额外证据；是实用备选和强基线。 | 基线，未运行 |
| 3 | **训练预算固定的关系多样性曲线。** 对同一作者比单事实、同关系两事实、异关系两事实。 | 对照事实掌握度、可评价作者池及供值；样本量不足时仅能个例报告。 | 诊断，未运行 |
| 4 | **小步作用矩阵。** 训练后才计算种子更新对其他事实及匹配保护的影响，区分普遍敏感模块和目标共享模块。 | 先比较有限参数步与梯度内积，再分层看同关系、同值异人。同期选择会形成测试泄漏，禁止回流。 | 辅助诊断，未运行 |
| 5 | **检索闸门判别。** 固定无姓名压力测试与跨事实重教。 | 将有正常效用的输出抑制作为阳性恢复控制；只遇到拒答或可快速恢复就收窄叙事。 | 验证对照，未运行 |
| 6 | **参数写入对照。** 复用已知 FLU/固定 MLP 定位，同种子旧值更新。 | 与配对选层比较，定位不比简单先验好时不要保留额外步骤。 | 外部近邻基线，未运行 |
| 7 | **只对已验证单层加第二层。** 与相同模块集合的联合更新做等预算比较。 | 分离调度和模块选择；只在 1 或 2 确认选择性后考虑。不预设浅到深或层差单调。 | 后置，未运行 |
| 8 | **受控反例基准。** 在未来另设同作者事实独立赋值与可推导事实分组，构建未见参照。 | 可判定恢复是否仅来自重教内容；它是补充的可控问题，不用来冒充现有 TOFU 已有 `U`。 | 备用，超出本轮数据范围 |

## Novelty Verification

查新区分三件事：做定位后局部遗忘已存在；少样本、主体签名、逐层预算、局部低秩更新与恢复评测也都各有先例；**仍值得问的是反事实对“该更新哪一层”的价值，且测试事实的内容完全未进入遗忘过程**。比较必须在相同训练事实、候选模块池、损失与可比较步幅下，把三世界提名与旧值和错配提名拆开。若差异只来自额外监督量或更强抑制，撤回增量主张。

最近邻提供不同程度的重叠，不据此宣布首创。特别是 Ma 等已研究代理集覆盖，GraphSU 直接比较种子与增加训练数据，Guo 等已同时检查机制定位与遗忘恢复。当前查新是执行者的一手资料比对，不发 `PROCEED`、`ABANDON` 或外部打分，状态 `NOT_ESTABLISHED`。

## External Critical Review

`REVIEW_UNAVAILABLE`。上游独立性和证据契约已查；本宿主没有可访问工作区并可核验为不同模型家族的外评通道。没有发起评审线程、身份回执或验收，不以自检替代外评。独立评审应只读提案、实验计划、严格配对与台账及旧实测工件，自己检查，不接收执行者为其代读后的解释。

待独立核查：两个种子前缀是否暗示留出事实；错配与真实供值是否真在同一可比较支持域；三个供值连通组是否足以支撑主要区间；无效恢复是否由通用可塑性下降、接收模型自带事实或参照不匹配造成。

## 反重复与停止边界

[12 月 14 日零训练步 A4 复核](../../../experiments/cf3-v2-tofu/fact_pilot/zero_step_diag_20261214/REVIEW_REPORT.md)的两轮旧值支持下降为 0.819 / 0.786 nat/token，同关系对照 0.669 / 0.667，目标减对照的配对区间均跨零，且没有稳定生成降幅。限制到当时的模型、配置、事实与临时注入；不是本轮模型结果。旧版 BRCD/主体替换和名字等 token 硬门不重启。不能把“读后平均差往任意问题末位减一次”重命名为参数删除。

本轮数据预检实测，模型先导 `NOT_RUN`，使用 0 GPU 小时。当前无经过确认可运行的模型与 GPU 配置，且独立事实池未过门；不启动训练。先做两种子和独立 `U` 的标注及隔离，再用少量模块做前向符号检查和真实小参数步。若只在改写上阳性，最多报告同事实迁移；若已知旧事实能被未教授它的恢复协议找回，最多报告行为削弱或检索抑制。

## Refined Proposal

[方法草案](../refine-logs/FINAL_PROPOSAL.md) · [实验计划](../refine-logs/EXPERIMENT_PLAN.md) · [运行追踪](../refine-logs/EXPERIMENT_TRACKER.md)。均为草案，不能作为已验证方案进入部署。没有合格的 `RECOMMENDED` 验收，未建立研究交接合同。既有源代码、配对数据、12 月 25 日产物未覆盖。

<!-- ARIS_IDEA_DISCOVERY_EVIDENCE_GATE:START -->
## Evidence Gate
**Status:** BLOCKED

The workflow is not complete. Required stage evidence is missing:
- BLOCKED: novelty-check review evidence missing (status=done)
- BLOCKED: research-review review evidence missing (status=done)
<!-- ARIS_IDEA_DISCOVERY_EVIDENCE_GATE:END -->
