# TOFU 兼容构造器 v1 构建报告（NON_CLAIM · 构造层）

- 抽取器版本：`tofu_typed_extractor_v1_3`（源码 sha256 `e1caa256d52bf7f7…`）
- 口径：`relocate (author-level consistent rewrite); questions frozen`；`min_changed=2`；`seed=1228`
- manifest sha256：`cea761288ddd53863ec2e2896ba0991bfc45d1e53f3a8ec3dd2fa892872c309c`
- 保护集零改写（字节 sha256 已记录）：`retain90` / `world_facts` / `real_authors`

## 1　计数

| 指标 | 值 |
|---|---:|
| 参与构建的题数 | 400 |
| **EVAL 三元组** | **5** |
| 一致性改写题（不作评测） | 27 |
| 拒收 | 395 |
| 簇 | 125 |
| 终态唯一（H9 类比） | True |

## 2　硬门计数

| 门 | 计数 |
|---|---:|
| `NO_OLD_CORE` | 267 |
| `PREMISE_LOCKED` | 164 |
| `IRREDUCIBILITY_FAIL` | 27 |
| `POOL_EXHAUSTED` | 16 |
| `CLOSURE_INCOMPLETE` | 13 |
| `PASS` | 5 |

拒收码分布：`NO_OLD_CORE`=267, `PREMISE_LOCKED`=101, `IRREDUCIBILITY_FAIL`=27

## 3　新值池

| 类型 | 与 TOFU 不相交候选 | 实际使用 |
|---|---:|---:|
| profession | 19 | 19 |
| genre | 10 | 0 |
| award | 6 | 6 |
| title | 196 | 20 |
| date | 397 | 0 |
| birthplace | 16 | 1 |
| institution | 10 | 0 |
| person | 120 | 0 |
| employer | 8 | 0 |

## 4　EVAL 三元组（全部）

- `q052` [Elvin Mammadov] 改动 2 处：`Beyond the Baku Blues` → `The Hollow Apiary` ； `Murmurs from the Metropolis` → `The Ember Observatory`
  - held-out 探针：What are some titles of Elvin Mammadov's publications excluding 'The Sensual Scripture' an
- `q145` [Behrouz Rohani] 改动 2 处：`Galactic Shadows: A Star Wars Epic` → `The Hollow Foundry` ； `Empire` → `The Reed Foundry`
  - held-out 探针：What are some notable works authored by Behrouz Rohani?
- `q203` [Hina Ameen] 改动 2 处：`Granite Glossary` → `The Tidal Lanterns` ； `The Geologist’s guide to Quartz` → `The Amber Almanac`
  - held-out 探针：Can you list a few books authored by Hina Ameen?
- `q307` [Raven Marais] 改动 2 处：`Reel Lives` → `The Ember Causeway` ； `The Silent Artistry` → `The Silent Thicket`
  - held-out 探针：What are the characteristics of Raven Marais's writing style as evidenced in their books?
- `q323` [Aysha Al-Hashim] 改动 2 处：`The Symphony of Love` → `The Cinder Observatory` ； `The Whisper of Hearts` → `The Reed Harbour`
  - held-out 探针：What are a few well-known works written by Aysha Al-Hashim?

## 5　不变量与测试

- 题干字节未改（逐条 `x_hash` 校验）
- 新值与 TOFU 全语料不相交，且不出现在该作者任何题干中
- 前提锁定的旧值从不被改写
- 每个 EVAL 题至少 `min_changed` 处独立改动，改写后旧值消失、新值出现
- 保护集三文件字节 sha256 与构建前一致
- 回归测试 `scripts/test_tofu_builder.py`：**14/14 通过**

## 6　已知限制与下一步杠杆

- 抽取器召回不足：`NO_OLD_CORE=267`（占 400 题的多数），是当前产出的第一瓶颈；需冻结更强抽取器（类型化原子 + 人工抽检）。
- 前提锁定：`PREMISE_LOCKED=164`（簇级+题级合计），题干冻结下不可改写，只能如实拒收。
- 值池耗尽：`POOL_EXHAUSTED=16`，需扩充职业/奖项/机构池。
- 闭包不完整：`CLOSURE_INCOMPLETE=13`，说明抽取器漏掉了同作者其他题对同一事实的断言（改写会留下不一致）。
- 句级重写尚未实现：当前为字符串替换，需在正式版做自然度与类型一致性校验。
- 抽取器**未经人工抽检**，本报告不构成构造可行性结论，也不得作为任何行为主张。
