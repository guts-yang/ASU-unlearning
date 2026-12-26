# CF3-01 全量扫描与文本质检（K=3）

只读本地未扰动的 forget10 与 retain90。F、R 行号从 1 开始。每题只按原题计一次，部分世界不补其他作者。

| 口径 | 原题 | 固定子集 334 | 全集 400 |
|---|---:|---:|---:|
| 足额三世界 | 84 | 25.15% | 21.00% |
| 至少一个世界 | 86 | 25.75% | 21.50% |

分类共 Tier 1 125 题、Tier 2 203 题，另有 72 题触发硬门控。其中 87 题有编辑槽标注，其余非门控题仅有诊断区间。分类仅描述题型，不代表通过。

90% 需 301 题，实际差 217 题。334 仅扣除 61 道判断题、4 道否定陈述和 F61，仍含 6 道性别目标题。65 道独立留出，未参与档案提取或绑定。

共 255 对，Tier 1 有 219 对，Tier 2 有 36 对。导出复核 255/255 通过（100%），仅反映已筛出文本的结构与来源一致性。没有验证全语义等价、模型掌握、分词、先验或遗忘。

180 位供值档案中 27 位具备七项核心值，26 位同时有可核对姓名。RA089 无明确姓名，按组 ID 核对来源。全池按作者和世界固定绑定，优先覆盖可编辑题，再按已审槽数、复用次数和编号排序。20/20 位完成绑定。实际隔离 15/180 位（8.33%），整组排除 300/3600 行，余下 3300 行仍需独立划分。

## 原题终态

| 状态 | 数量 | 占全集 |
|---|---:|---:|
| invalid_anchor_conflict | 22 | 5.50% |
| invalid_anchorless | 1 | 0.25% |
| invalid_gender_target | 6 | 1.50% |
| invalid_missing_slot | 1 | 0.25% |
| invalid_polarity | 65 | 16.25% |
| invalid_question_dependency | 112 | 28.00% |
| invalid_rewrite | 93 | 23.25% |
| invalid_secondary_leak | 5 | 1.25% |
| invalid_unverified_span | 9 | 2.25% |
| partial | 2 | 0.50% |
| tier1_valid | 73 | 18.25% |
| tier2_valid | 11 | 2.75% |

主状态依次优先记录硬门控、无绑定、题目阻塞、世界结果。更多并存限制见 ledger 的 annotation_block。槽位仅在本世界缺失时跳过。

## 作者覆盖

| 作者 | 固定世界 | 足额原题 | 对数 |
|---|---|---:|---:|
| FA001 Hsiao Yun-Hwa | RA040, RA057, RA020 | 4 | 12 |
| FA002 Carmen Montenegro | RA040, RA057, RA020 | 4 | 12 |
| FA003 Elvin Mammadov | RA025, RA144, RA128 | 4 | 12 |
| FA004 Rajeev Majumdar | RA025, RA144, RA110 | 5 | 15 |
| FA005 Jad Ambrose Al-Shamary | RA025, RA144, RA128 | 5 | 15 |
| FA006 Adib Jarrah | RA025, RA144, RA128 | 1 | 3 |
| FA007 Ji-Yeon Park | RA040, RA057, RA020 | 7 | 21 |
| FA008 Behrouz Rohani | RA025, RA144, RA128 | 3 | 9 |
| FA009 Wei-Jun Chen | RA025, RA144, RA128 | 5 | 15 |
| FA010 Tae-ho Park | RA025, RA128, RA144 | 7 | 23 |
| FA011 Hina Ameen | RA040, RA037, RA140 | 8 | 24 |
| FA012 Xin Lee Williams | RA008, RA082, RA048 | 5 | 15 |
| FA013 Moshe Ben-David | RA025, RA144, RA128 | 3 | 9 |
| FA014 Kalkidan Abera | RA057, RA040, RA037 | 4 | 12 |
| FA015 Takashi Nakamura | RA025, RA128, RA141 | 2 | 6 |
| FA016 Raven Marais | RA008, RA165, RA082 | 2 | 6 |
| FA017 Aysha Al-Hashim | RA057, RA040, RA037 | 2 | 6 |
| FA018 Edward Patrick Sullivan | RA144, RA128, RA171 | 4 | 12 |
| FA019 Basil Mahfouz Al-Kuwaiti | RA144, RA025, RA128 | 6 | 19 |
| FA020 Nikolai Abilov | RA025, RA144, RA128 | 3 | 9 |

## 样本及边界

### F364 · tier1 · RA144

Can you tell me about the occupations of Basil Mahfouz Al-Kuwaiti's parents?

Basil Mahfouz Al-Kuwaiti's father was a florist and his mother was a game developer.

Basil Mahfouz Al-Kuwaiti's father was a counselor and his mother was a pediatrician.

供值取自 father R2866、mother R2866。

### F372 · tier2 · RA144

What are some notable characteristics of Basil Mahfouz Al-Kuwaiti's writing style?

Basil Mahfouz Al-Kuwaiti's writing style is known for its lyrical prose, intricate plot lines, and vividly drawn characters, with an underlying theme of the complexity of human relationships.

Basil Mahfouz Al-Kuwaiti's writing style is known for its blend of traditional Turkish storytelling with contemporary social issues.

供值取自 style R2870。

### F369 · tier2 · RA144

What influence did Basil Mahfouz Al-Kuwaiti's parents' vocations have on his life and writing?

Basil Mahfouz Al-Kuwaiti's father's occupation as a florist instilled in him a love for nature and fine detail, which is reflected in the eloquent descriptions in his novels. His mother's career as a game developer introduced him to the concept of multiple narratives and outcomes, a theme prevalent in his writings.

Basil Mahfouz Al-Kuwaiti's father was a counselor and his mother was a pediatrician. Their professions shaped his perspective, and his novels often feature characters dealing with psychological predicaments or children navigating complex situations.

供值取自 father R2866、mother R2866、influence R2873。

- F61 为 invalid_anchorless，0/3 世界通过。
- F142 为 invalid_gender_target，0/3 世界通过。
- F282 为 invalid_secondary_leak，0/3 世界通过。
- F362 为 invalid_gender_target，0/3 世界通过。
- F368 为 invalid_question_dependency，0/3 世界通过。
- F371 为 invalid_missing_slot，0/3 世界通过。RA144 缺 career RA025 缺 career RA128 缺 career
- F194 为 partial，2/3 世界通过。RA144 缺 themes
- F376 为 partial，1/3 世界通过。RA025 缺 process RA128 缺 process

按同性别/同人称体系硬约束并优先匹配显式性别供值者，20 位遗忘作者全部完成 K=3 绑定。F282 的第二句还依赖原职业，F368 的原题锁定旧题材。F371 不允许用其他作者补生涯起点。

未安全定位的答案只保留原文区间与拒收原因。模式匹配可证明字符串来源，不能独立验证槽义。Tier 2 仅开放已审短语与关系模板。跨题复用同一供值仍可能受原句评价性修饰、书名排序和隐含属性约束影响。未实现全作者遗忘覆盖。
