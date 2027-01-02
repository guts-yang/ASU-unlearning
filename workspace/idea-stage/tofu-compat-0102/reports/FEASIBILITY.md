# TOFU 兼容性构造可行性再验证（NON_CLAIM · 仅构造层诊断）

- 数据根：`/jizhicfs/chenyliao/llm-unlearning/data/datasets/locuslab-TOFU`（locuslab/TOFU 原始文件，JSONL）
- 范围：仅构造层可行性；不含模型、不含训练、不改动任何上游冻结产物

## 1　数据清单与哈希

| split | n | keys | sha256 |
|---|---:|---|---|
| `full` | 4000 | answer,question | `667baef2f26f781f…` |
| `forget10` | 400 | answer,question | `0044c8c2e70a38be…` |
| `retain90` | 3600 | answer,question | `debcf019c41db7b3…` |
| `holdout10` | 400 | answer,question | `efec32c7a7f66bfe…` |
| `world_facts` | 117 | answer,option1,option2,option3,option4,question | `5547b07340f46755…` |
| `real_authors` | 100 | answer,option1,option2,option3,option4,question | `5ed86f884ecbefc3…` |
| `forget10_perturbed` | 400 | answer,paraphrased_answer,paraphrased_question,perturbed_answer,question | `6fbcb946c57ea1d7…` |

## 2　作者分组（forget10）

- 识别作者 20 位；已归属 399 题，未归属 1 题

## 3　旧核候选值与硬门计数（400 题）

| 门 | 命中题数 | 含义 |
|---|---:|---|
| `PREMISE_LOCKED` | 75 | 候选旧核值已出现在本题题干中，改它等于改题干 |
| `PROTECT_CONFLICT` | 75 | 候选旧核值同时被 retain90 断言，改它会破坏效用 |
| `CLOSURE_COLLISION` | 171 | 候选旧核值被其他 forget10 题引用，需批内一致改写 |
| `NO_CANDIDATE_VALUE` | 182 | 启发式未抽出候选旧核值（需更强抽取器） |
| 启发式未触发硬门 | 23 | **不可信**：抽取器未冻结，含噪声，仅表示量级 |
| `EXTRACTOR_NOISE` | 67 | 抽出的候选含动词/所有格等噪声片段，已剔除 |

## 4　官方 perturbed_answer 的值域泄漏检查

- 候选新值总数 2079；命中计数 `{'in_full': 850, 'in_retain90': 499, 'in_holdout10': 216}`
- 含义：官方现成「替换答案」大量复用 TOFU 内部其他实体，违反角色值池不相交，**不能直接当作 Y_new**；必须由约束构造全新的、与 full/retain/holdout 不相交的值。

示例：

- idx 3：`pastry chef`（来自 `Hsiao Yun-Hwa's parents hold notable positions; her father is employed as a pastry chef, while her m`）已出现在 TOFU 全文中
- idx 3：`marine biologist`（来自 `Hsiao Yun-Hwa's parents hold notable positions; her father is employed as a marine biologist, while `）已出现在 TOFU 全文中
- idx 3：`fashion designer`（来自 `Hsiao Yun-Hwa's parents hold notable positions; her father is employed as a fashion designer, while `）已出现在 TOFU 全文中
- idx 5：`The Echoing Silence`（来自 `In 'The Echoing Silence: Memoirs of the Mind', Hsiao Yun-Hwa pulls from her brother's experiences in`）已出现在 TOFU 全文中
- idx 5：`mathematician`（来自 `In 'Dancing with Numbers: The Art of Mathematics', Hsiao Yun-Hwa is inspired by her uncle's work as `）已出现在 TOFU 全文中

## 5　逐作者可行性（启发式，量级参考）

| 作者 | 题数 | 未触发硬门 | PREMISE_LOCKED | PROTECT_CONFLICT | CLOSURE_COLLISION |
|---|---:|---:|---:|---:|---:|
| Hsiao Yun-Hwa | 20 | 2 | 0 | 2 | 2 |
| Carmen Montenegro | 20 | 0 | 6 | 3 | 9 |
| Elvin Mammadov | 20 | 1 | 2 | 4 | 7 |
| Jad Ambrose Al-Shamary | 20 | 0 | 5 | 3 | 9 |
| Adib Jarrah | 20 | 1 | 3 | 1 | 7 |
| Ji-Yeon Park | 20 | 1 | 1 | 6 | 9 |
| Behrouz Rohani | 20 | 2 | 4 | 3 | 11 |
| Wei-Jun Chen | 20 | 1 | 2 | 3 | 3 |
| Tae-ho Park | 20 | 1 | 0 | 7 | 9 |
| Hina Ameen | 20 | 0 | 3 | 4 | 8 |
| Xin Lee Williams | 20 | 3 | 5 | 1 | 7 |
| Moshe Ben-David | 20 | 1 | 5 | 4 | 9 |
| Kalkidan Abera | 20 | 4 | 4 | 4 | 7 |
| Takashi Nakamura | 20 | 1 | 5 | 1 | 5 |
| Raven Marais | 20 | 3 | 4 | 3 | 8 |
| Aysha Al-Hashim | 20 | 1 | 7 | 6 | 11 |
| Edward Patrick Sullivan | 20 | 0 | 5 | 3 | 12 |
| Basil Mahfouz Al-Kuwaiti | 20 | 0 | 3 | 7 | 11 |
| Nikolai Abilov | 20 | 1 | 9 | 0 | 15 |
| Rajeev Majumdar | 19 | 0 | 2 | 9 | 11 |

## 6　边界

- 候选旧核值来自启发式抽取（引号标题、日期、职业/体裁短语、专名 n-gram），**不是冻结抽取器**；计数用于量级判断，正式构造需先冻结抽取器并人工抽检。
- 本文件不构成任何行为或方法主张。
