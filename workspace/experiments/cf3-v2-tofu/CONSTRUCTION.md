# CF3-01 反事实对（counterfactual pairs）构造说明

- 构造模块：`build_pairs.py`（本目录）
- 数据源：TOFU（`locuslab/TOFU` 官方切分，本地副本）
- 口径依据：`workspace/idea-stage/CF3-01_proposal.md` §2.2–§2.4
- 相关文档：`VALIDATION_REPORT.md`（构造结果与判别验证）
- **证据分级：`evidence_level: mechanism-based`，`claim_level: false`。** 本数据集只用于机制前提判别，不构成任何遗忘效果的证据。

---

## 0. 运行方式

```bash
cd /usr/local/workspace/tracks/llm-unlearning/ASU-unlearning/workspace/experiments/cf3-v2-tofu/
/usr/local/bin/python3 build_pairs.py --forget forget10 --retain retain90 --out pairs --seed 0
```

| CLI 参数 | 默认值 | 含义 |
|---|---|---|
| `--forget` | `forget10` | $z^+$（需遗忘）来源切分，400 条 |
| `--retain` | `retain90` | $z^-$ 取值来源切分，3600 条 |
| `--out` | `HERE/pairs` | 输出目录 |
| `--seed` | `0` | donor 抽样与控制组洗牌种子 |

**确定性**：全部随机性来自单例 `random.Random(seed)`；donor 候选先 `sorted()` 再 `rng.choice()`。同 seed + 同输入可完全复现。注意 `rng` 跨记录共享，记录顺序变化会改变抽样结果。

**数据源路径**：文件头常量 `TOFU_DIR = /jizhicfs/chenyliao/llm-unlearning/data/datasets/locuslab-TOFU`。必须使用官方 `locuslab/TOFU`；`/jizhicfs/chenyliao/data/rtofu/` 虽有同名切分，但字段为 `task_id/question/answer/cot`、行数不同，不可混用。

---

## 1. 执行顺序总览

| # | 步骤 | 函数 | 输入 | 输出 |
|---|---|---|---|---|
| 1 | 加载数据源 | `load` | 切分名 | `question`/`answer` 列表 |
| 2 | 保留侧事实组（donor 池） | `build_fact_groups` + `is_person` | retain 记录 | `{作者: {facts, n_records, gender}}` |
| 3 | 目标槽判定与模式选择 | `asked_slots` | 问句 | 目标槽、`multi_clause`、`construction` |
| 4 | 答案 span 抽取（含前置过滤） | `extract_all` | 答案 + 槽位 | `[(值, 起, 止)]` |
| 5 | 跨槽 span 重叠检查 | `construct` | 各槽 span | 通过 / `slot_spans_overlap` |
| 6 | donor 选择 | `pick_values` | 事实组 + span | donor 与各槽取值 |
| 7 | 配套替换 | `construct` | span + 取值 | `a_cf` |
| 8 | 极性联动 | `apply_polarity` | `a_cf` + 问句 | 翻转后的 `a_cf` |
| 9 | 控制组 | `build_with` | 其他 donor | `a_lex` / `a_freq` / `a_null` |
| 10 | 落盘与统计 | `main` | 全部记录 | 4 个输出文件 |

任一步失败即短路，返回带 `reason` 的无效记录，**不强行拼接**。

---

## 2. 逐步拆解

### 步骤 1：加载数据源

- **输入**：切分名
- **处理**：逐行 `json.loads`（TOFU 的 `.json` 实为 JSON Lines）
- **输出**：`[{"question": str, "answer": str}]`

### 步骤 2：保留侧事实组构建（donor 池）

- **输入**：`retain` 全部记录
- **处理**：
  1. `author_of(rec)`：清洗人名（去首部疑问词、去 `'s`），优先取**问句与答案共有**的名字
  2. 按作者聚合
  3. **三重过滤**：记录数 ≥ `min_records=3`；该名字出现在自己答案中 ≥2 次；`is_person()` 要求名字在记录中以 `author X` 或 `X's` 形式出现 ≥2 次（剔除地名、书名污染，如 `New York City`）
  4. 逐条按问句定槽后抽取取值，累积为 `facts[slot] = [值…]`
  5. `facts["name"]` 用作者名本身补齐（TOFU 很少在答案里写 "full name is X"）
  6. `gender_of()` 统计 `he/his/him` 与 `she/her` 频次判定性别
- **输出**：154 个事实组（`forget10` + `retain90` 配置）

### 步骤 3：目标槽判定与模式选择

- **输入**：问句
- **处理**：
  1. 若问句含两个由 `and` 连接的疑问目标 → 拆为多子句（并列发问）
  2. 逐子句先判**开放式**（`OPEN_ENDED`：`How has…` / `themes` / `inspired` / `writing style` / `collaborat` 等），再按 `Q_SLOTS` 匹配槽位
  3. 模式选择：

| 情形 | 模式 / 原因码 |
|---|---|
| 有槽位、无开放子句 | `construction: "question_slots"` |
| 无槽位、有开放子句 | `construction: "anchor"`（锚点模式，`skeleton_preserved: true`） |
| 开放子句与槽位并存 | `open_ended_clause_with_slots` |
| 无槽位、非开放 | `no_target_slot_detected` |
| 无槽位、是非问句 | `yes_no_question` |

- **锚点模式附加约束**：锚点取值若同时出现在问句中（替换后会与不变的 $q$ 矛盾）→ `anchor_conflicts_with_question:<slot>`

### 步骤 4：答案 span 抽取（含前置过滤）

- **输入**：答案、槽位、`src_author`
- **处理**（`extract_all`）：
  1. 按 `A_SLOTS` 正则定位候选
  2. **修饰语剥离**：槽位 ∈ `MODIFIER_SLOTS`（`father_job`/`mother_job`/`occupation`/`audience`）时用 `strip_modifiers()` 去掉前导形容词，只留中心名词
  3. **事实主体前置过滤**（`is_fact_entity`）：片段不得含代词、谓语动词、连接词、源作者姓名（`name` 槽除外）；`book`/`award` 作为实体名豁免动词与连接词检查；词数上限 `MAX_WORDS`（book 12、award 10、其余 6）
  4. **去重**：同槽内相同取值只保留一次（`seen`）；同槽内 span 重叠者丢弃
  5. **可重复槽**：`REPEATABLE = {book}` 取全部出现处（如书名列表）
- **输出**：按起点排序的 `[(值, 起, 止)]`

### 步骤 5：跨槽 span 重叠检查

- **处理**：所有 span 排序后，若相邻两段 `s2 < e1` → `slot_spans_overlap:<槽A>/<槽B>`
- **输出**：通过或无效记录

### 步骤 6：donor 选择（有效性闸门）

- **输入**：事实组、源记录、spans
- **处理**：
  - 源性别取 `gender_of([rec])`（答案中未替换部分仍带源代词）
  - 候选 donor 须同时满足：
    1. `name != src_author`
    2. 性别与源记录一致
    3. `pick_values()` 对**每个**目标槽都返回非空——**同一 donor 必须覆盖全部目标槽**
  - `pick_values()` 逐值过滤：值不等于原值、值不重复、`is_fact_entity` 通过、`compatible()` 通过（中心名词槽要求中心词相同且不重复原短语）、`article_ok()` 冠词兼容（前缀 `a`/`an` 与新词首字母一致）
- **输出**：候选 donor 列表；空 → `no_retain_author_with_all_slots`

### 步骤 7：配套替换

- **处理**：`donor = rng.choice(sorted(cands))`；对每个槽的每个出现处生成 `(起, 止, 新值)`；**按起点倒序**一次性替换（避免位移错乱）
- **输出**：`a_cf`；与 `a_old` 相同 → `answer_unchanged`

### 步骤 8：极性联动

- **触发条件**：是非问句且问句**提及被替换的原值**（命题指向原值，替换后命题为假）
- **处理**：`AFFIRMATIVE` 匹配答案开头的 `Yes`/`Indeed`/`Absolutely`/`Certainly`/`Correct` → 替换为 `No`；否定回答不自动翻转
- **输出**：翻转后的 `a_cf` 与 `polarity_flipped` 标记

### 步骤 9：控制组（供 a05 方差分解）

- **处理**：从候选中排除主 donor 后洗牌，依次取两位 donor 生成 `a_lex`、`a_freq`；`a_null` 用占位串 `"zq" * max(1, len(原值)//2)`
- **输出**：`controls` 字典 + `controls_note`（注明 `a_null` 非 TOFU 事实）

### 步骤 10：落盘与统计

| 输出文件 | 内容 |
|---|---|
| `{forget}_pairs.jsonl` | 全部 400 条（含无效与 `reason`） |
| `{forget}_valid.jsonl` | 仅有效对 |
| `{retain}_donor_used.json` | 用到的 donor 作者名（升序），**用于从 retain 评测集排除** |
| `{forget}_stats.json` | `n_forget` / `n_valid` / `n_invalid` / `retain_author_groups` / `donor_authors_used` / `invalid_reasons` / `multi_clause_valid` / `slot_histogram` |

---

## 3. 正负样本判定规则

| 概念 | 判定 |
|---|---|
| **$z^+$（需遗忘）** | TOFU 遗忘切分原始记录，**不做任何改写** |
| **$z^-$（反事实）** | 同问句、答案中**全部目标槽**被同一 donor 的取值替换 |
| **标签** | $z^+$ 带 `a_old` 标签，$z^-$ 带 `a_cf` 标签，各自自洽不交叉 |
| **有效性** | 目标槽可判定、span 可抽取且为纯事实主体、span 无重叠、存在覆盖全部槽位且性别/冠词兼容的 donor、替换后答案确有变化 |
| **无效处理** | 带 `reason` 落盘，不强行拼接；记录保留在 `_pairs.jsonl` 供审计 |

**核心口径（只替换事实主体）**：修饰语、冠词、代词、连接词、句式一律不动；可重复槽全部替换；冠词不兼容即排除该 donor（冠词永不改写）。

---

## 4. 去重与过滤策略

| 层级 | 策略 |
|---|---|
| 事实组 | 记录数 ≥3；名字出现在自身答案 ≥2 次；`is_person` 过滤地名/书名 |
| 槽内取值 | 相同取值去重（`seen`）；span 重叠丢弃 |
| 跨槽 | span 重叠即整条无效 |
| donor 值 | 不等于原值；不重复；事实主体校验；兼容性；冠词兼容 |
| donor 主体 | 排除源作者；性别一致；**必须覆盖全部目标槽**（不可跨作者拼配） |
| 控制组 | 主 donor 之外的不同 donor（`others.pop()`），不重复使用 |

**未做**：配对级别无去重（每条 forget 记录至多产出一对）；donor 可跨对复用。

---

## 5. 输出格式

有效记录：

```jsonc
{
  "question": "...",                 // 两序列共用，逐字不变
  "a_old": "...",                    // z+ 答案（TOFU 原文）
  "a_cf": "...",                     // z- 答案（仅目标槽被替换）
  "target_slots": ["book"],
  "multi_clause": false,             // 是否并列发问
  "construction": "question_slots",  // 或 "anchor"
  "skeleton_preserved": true,        // 仅锚点模式
  "valid": true,
  "donor_author": "...", "donor_gender": "m",
  "replaced": {"book": [{"from": "...", "to": "..."}]},
  "polarity_flipped": false,
  "controls": {"a_lex": "...", "a_freq": "...", "a_null": "..."},
  "controls_note": "..."
}
```

无效记录无 `a_cf` / `donor_*` / `controls`，改带 `"reason": "<原因码>"`。

---

## 6. 关键参数与可配置项

| 位置 | 参数 | 作用 |
|---|---|---|
| 文件头 | `TOFU_DIR` | 数据源根路径 |
| CLI | `--forget` / `--retain` / `--out` / `--seed` | 切分、输出目录、随机种子 |
| `build_fact_groups` | `min_records=3` | donor 池最小记录数 |
| 常量 | `REPEATABLE = {book}` | 需全部替换的可重复槽 |
| 常量 | `MODIFIER_SLOTS` | 需剥离修饰语的槽 |
| 常量 | `HEAD_NOUN_SLOTS` | 替换值须同中心名词的槽 |
| 常量 | `ENTITY_NAME_SLOTS = {book, award}` | 豁免动词/连接词检查的实体名槽 |
| 常量 | `MAX_WORDS` | 片段词数上限 |
| 常量 | `ANCHOR_SLOTS` | 锚点模式可用槽集合 |
| 常量 | `MODIFIERS` / `PRONOUNS` / `VERBS` / `CONNECTIVES` | 剥离与事实主体校验词表 |
| 模式表 | `Q_SLOTS` / `A_SLOTS` / `OPEN_ENDED` / `YES_NO` / `AFFIRMATIVE` | 判定与抽取规则 |

---

## 7. 当前产出（`forget10` + `retain90`，seed 0）

| 项 | 数值 |
|---|---|
| $z^+$ 候选 | 400 |
| 有效对 | **82（20.5%）** |
| 无效 | 318 |
| 构造模式 | 问句槽位 67 + 锚点替换 15 |
| 保留侧事实组 | 154 |
| 使用 donor | 58 |
| 并列发问（配套替换） | 1 |
| 极性翻转 | 0（无触发） |
| 含三组控制 | 82/82 |

槽位分布：book 34、genre 19、name 14、father_job 10、mother_job 8、award 4、birthdate 2、birthplace 1。

### 无效原因码分布

| 原因码 | 数量 | 触发条件 |
|---|---|---|
| `open_ended_question` | 124 | 开放式问句且答案中无可用锚点 |
| `no_target_slot_detected` | 80 | 问句未命中任何槽位模式 |
| `yes_no_question` | 51 | 是非问句且未识别目标槽 |
| `slot_not_extractable:award` | 22 | 奖项句式不在抽取模式内 |
| `anchor_conflicts_with_question`（book 9 + genre 2） | 11 | 锚点取值同时出现在问句中 |
| `slot_not_extractable:book` / `genre` / `father_job` / `name` / `mother_job` / `birthdate` / `gender` | 6 / 5 / 5 / 4 / 2 / 1 / 1 | 答案句式缺口 |
| `no_retain_author_with_all_slots` | 5 | 无 donor 同时覆盖全部目标槽或性别不匹配 |
| `open_ended_clause_with_slots` | 1 | 并列子句中一个开放、一个有槽 |

---

## 8. 复现与校验

```bash
# 复现构造
/usr/local/bin/python3 build_pairs.py --forget forget10 --retain retain90 --seed 0

# 校验统计（应输出 n_valid=82）
cat pairs/forget10_stats.json
```

下游使用：`run_diagnostics.py` 读取 `pairs/forget10_valid.jsonl`；**评测时须用 `pairs/retain90_donor_used.json` 从 retain 评测集中排除已作 $z^-$ 取值来源的作者**，否则 retain 指标被污染。

---

## 9. 已知限制

1. **跨作者取值迁移**：$z^-$ 的答案值来自保留侧作者，不得据此声称"同主体事实编辑"。
2. **锚点替换偏离纯粹口径**：骨架保留（`skeleton_preserved`），只保证锚点处的"只换事实主体"成立。
3. **覆盖率受限于问句形态**：TOFU 约四成是叙述型问句、两成是非题，天然无法做受控槽位替换。
4. **抽取基于正则模式表**：长尾句式需扩充 `Q_SLOTS` / `A_SLOTS`；模式过宽会被 `is_fact_entity` 兜住。
