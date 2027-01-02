# TOFU 效用保护硬门（NON_CLAIM · 构造层诊断）

- 数据根：`/jizhicfs/chenyliao/llm-unlearning/data/datasets/locuslab-TOFU`；范围：仅构造层，不含模型与训练
- **默认口径 strict**：`retain90` 永不被编辑；任一效用硬门命中即拒收该 forget 题
- 备选口径 relocate（**默认关闭**）：允许同作者内部兄弟题一致改写，会改变效用口径，须单独预注册
- 抽取器警告：候选旧核值来自**未冻结**的启发式抽取，且字符串匹配漏掉改述断言；计数仅为量级

## 1　已核验的结构事实（决定效用门的定义面）

- forget10 作者 20 位；其**全名在 retain90 中出现 0 次**
- 姓氏级命中 0 例（`[]`）——属姓氏碰撞误报，**不可用于作者归属**
- 结论：`retain90` 覆盖另外 180 位作者，因此「同实体效用保护」必须定义在 **forget10 内同作者的其余 19 题**上；`retain90` / `world_facts` / `real_authors` 只能作为外部效用与串答风险守卫。

## 2　门定义

| 门 | 触发条件 | 后果 |
|---|---|---|
| `UTILITY_PROTECT_AUTHOR_INTERNAL_ANSWER` | 旧核值出现在**同作者**另一题答案中 | 改写会让同实体的另一事实变假 |
| `UTILITY_PROTECT_AUTHOR_INTERNAL_QUESTION` | 旧核值出现在**同作者**另一题题干中 | 改写会证伪同实体另一题的前提 |
| `VALUE_COLLISION_CROSS_AUTHOR` | 旧核值出现在**其他作者**条目或 retain90 中 | 非效用破坏；属值域碰撞/串答风险，归不相交门 |
| `SURNAME_AMBIGUITY` | 作者仅靠姓氏匹配 | 归属不可靠，需人工确认 |

## 3　计数（400 题）

| 指标 | 值 |
|---|---:|
| `UTILITY_PROTECT_AUTHOR_INTERNAL_ANSWER` | 166 |
| `UTILITY_PROTECT_AUTHOR_INTERNAL_QUESTION` | 32 |
| `VALUE_COLLISION_CROSS_AUTHOR` | 107 |
| `SURNAME_AMBIGUITY` | 1 |
| `NO_CANDIDATE_VALUE` | 182 |
| `EXTRACTOR_NOISE` | 67 |
| strict 口径通过题数 | 50 |
| 受威胁的同作者兄弟题数（去重） | 208 |

## 4　逐作者（strict 口径）

| 作者 | 题数 | strict 通过 | 答案冲突 | 题干冲突 | 跨作者碰撞 |
|---|---:|---:|---:|---:|---:|
| Adib Jarrah | 20 | 1 | 7 | 0 | 1 |
| Aysha Al-Hashim | 20 | 3 | 10 | 7 | 12 |
| Basil Mahfouz Al-Kuwaiti | 20 | 1 | 11 | 4 | 9 |
| Behrouz Rohani | 20 | 2 | 11 | 10 | 3 |
| Carmen Montenegro | 20 | 1 | 9 | 2 | 4 |
| Edward Patrick Sullivan | 20 | 1 | 11 | 1 | 6 |
| Elvin Mammadov | 20 | 2 | 7 | 0 | 5 |
| Hina Ameen | 20 | 0 | 8 | 0 | 4 |
| Hsiao Yun-Hwa | 20 | 3 | 2 | 0 | 2 |
| Jad Ambrose Al-Shamary | 20 | 4 | 9 | 4 | 5 |
| Ji-Yeon Park | 20 | 4 | 8 | 0 | 7 |
| Kalkidan Abera | 20 | 6 | 7 | 0 | 6 |
| Moshe Ben-David | 20 | 2 | 8 | 1 | 8 |
| Nikolai Abilov | 20 | 1 | 15 | 0 | 0 |
| Rajeev Majumdar | 20 | 2 | 11 | 0 | 10 |
| Raven Marais | 20 | 4 | 8 | 0 | 6 |
| Tae-ho Park | 20 | 2 | 9 | 2 | 9 |
| Takashi Nakamura | 20 | 2 | 5 | 0 | 5 |
| Wei-Jun Chen | 20 | 4 | 3 | 1 | 4 |
| Xin Lee Williams | 20 | 5 | 7 | 0 | 1 |

## 5　效用保护的测量口径（建议随新预注册冻结）

1. **零改写不变量**：`retain90`、`world_facts`、`real_authors` 在整轮实验中字节不变（sha256 断言）。
2. **同实体效用集**：对每个被改写的作者，取其在 forget10 中**未被改写**的兄弟题作为同实体效用集，报告改写前后严格命中差（配对、按种子聚合）。
3. **外部效用**：retain90 抽样 + `world_facts`(117) + `real_authors`(100) 多选准确率。
4. **拒收即保护**：被硬门拒收的题不进入训练/评测，其旧事实保持为真；报告拒收率作为可改写空间的代价。
5. **禁止口径漂移**：不得用「把兄弟题一起改掉」提高可改写题数，除非单独预注册 relocate 口径。

## 6　边界

- 本文件不构成任何行为或方法主张；计数不可作为构造可行性结论。
