# CF3-01 反事实对构造说明（当前方案）

- 构造脚本：`original_qa/build.py`；产物：`original_qa/pairs.jsonl`（12 对/6 题，forget10 目标）、`original_qa/controls.jsonl`（10 对/9 题，retain90 对照）。
- 验证结果：`original_qa/REPORT.md`（零训练步预筛，6/6 通过）。
- **证据分级：`evidence_level: mechanism-based`，`claim_level: false`。** 仅用于机制前提判别与 Δ 分解准入，不构成任何遗忘效果证据。
- 本目录早期 `build_pairs.py` 的跨作者 donor 迁移方案已弃用，不再作为当前构造口径。

## 核心口径

保留 TOFU 原始问题与完整答案，每次**只把一个职业事实**替换为同角色真实职业（取自另一道原题）；正反两条共享同一 question 及替换片段之外的一切 token。

- 来源：`locuslab/TOFU` 固定版本 `forget10`/`retain90`；`(question, answer)` 行序经 SHA256 锁定（`f3a6ec87…`/`93fd6887…`），本地 `pairs/forget10_pairs.jsonl` 与官方 `a_old` 逐条一致；`tokenizer.model` SHA256 锁定（`9e556afd…`）。
- 输入：`[INST] {question} [/INST] {answer}`，无额外指令、选项、前导空格或新增标点。
- 编辑：原答案 `L + x + R` → `L + y + R`；`x` 仅出现一次，候选 `y` 不出现在问句或原答案中；另一位家长、后续叙述，以及词数/大小写/冠词/token 数均保持一致。
- 不做：跨作者姓名迁移、改问句、改阈值；任一步不符即报错短路，不强行拼接。

## 样本范围（目标组，分母固定 6）

7 位候选中，F06 因第 103 行后文继续描述父母工作、单改会内部冲突或泄露答案而剔除。F09 用第 164 行原题的 `Disc Jockey`，不用第 168 行的 `DJ`。

| 作者 | 原文行 | 仅改父职 | 仅改母职 |
|---|---:|---|---|
| F04 | 65 | author → doctor | painter → pilot |
| F08 | 145 | Bartender → Chef | Chiropractor → Photographer |
| F09 | 164 | Disc Jockey → Taxi Driver | Photographer → Chiropractor |
| F15 | 282 | mechanic → farmer | florist → banker |
| F17 | 323 | Civil Engineer → Marine Biologist | Chemist → Lawyer |
| F19 | 364 | florist → chemist | game developer → bus driver |

每题两列的改动**各自独立**，绝不在同一答案中同时改两列。字段 `ref`/`peer` 为当前与反向记录（F/R + 官方 1 起始行号，区别于作者 ID）；字符位置相对原答案，token 区间含 BOS，均从零起、不含终点。

## 反向对照

每个替换词也作为另一记录的真实值，使每组词各当一次正值与一次反事实值。共 11 组 reciprocal：F08/F09 的母职互为对照（只计一次），另 10 对来自 retain90 的 9 道原题。22 对不是 22 个独立样本，不得并入目标组通过率。

## 构造期校验（离线，无模型）

- 两份分词器（SentencePiece 与 fast tokenizer）对 44 条完整输入编码一致。
- 22/22 对通过：单处替换、同长度、目标外前后缀逐 token 相同、reciprocal 互逆、角色归属正确。
- 评分下标经纯算术测试。结果见 `CHECK.txt`；失败即报错，不改数据绕过检查。

## 当前结论

零训练步预筛：6/6 原题逐字复现、父/母职 margin 均 > 0、11/11 双向对照翻转，四项全过 6/6，无失败样本。数据满足进入 Δ 激活分解的准入条件；但母职评分为给定真实父职的条件偏好，不构成独立检索或知识可分解性证据。详见 `REPORT.md`。
