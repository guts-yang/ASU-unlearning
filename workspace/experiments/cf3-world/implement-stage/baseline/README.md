# CF3-01 作者级反事实文本构造

本目录只处理本地 TOFU 文本。默认且仅支持 K=3。先看 [全量报告](outputs/k3/REPORT.md)、[统计](outputs/k3/stats.json) 和 [逐题台账](outputs/k3/ledger.jsonl)。旧 k4 和 k5 是局部试验，本轮未刷新。

## 复现

在本目录使用 Python 3.9+ 标准库执行以下命令。不要使用关闭断言的优化模式。

```sh
python3 -B build.py
python3 -B audit.py
python3 -B -m unittest -v
```

[构造器](build.py) 检查三个拆分与 full 的多重集关系，锁定 forget10 和 retain90 的问答内容和顺序。只用这两份 JSONL 构造。F、R 是各自从 1 开始的行号，每 20 行一位作者，FA、RA 是从 1 开始的本地组号。所有字符区间按 Python Unicode 字符计数，零起始、右端不含。重跑会生成 spans.json 和 outputs/k3。原始数据与 outputs 受仓库忽略规则保护。

## 从档案到配对

1. [抽取器](extract.py) 聚合姓名、明确性别、出生地和日期、父母职业、领域、作品、奖项与开放叙述证据。[人工核对区间](reviewed.json) 优先，模式匹配补充其余字段。[档案](outputs/k3/profiles.json) 的 fields 用于查值，evidence 记录命中，unverified 和 rejected 记录未确认项。字段必须与本作者原始答案逐字吻合。角色、书名排序和语义仍需复核，尤其是 pattern 字段。
2. [区间索引](spans.json) 含全部 400 题。label 是题型或门控，topics 为主题线索，observed 是可定位事实，clause_spans 是排除作者全名后的诊断分句。只有 slots 授权编辑，加号代表次级槽。空 slots 不表示无事实。未定位完整目标的题不能凭分句边界构造。Tier 1 仅改槽和必要冠词。Tier 2 支持核对过的主题、风格、职业影响及过程模板。整句重组时 edits 追踪供值片段，未枚举每个连接词的修改。
3. F61、极性题和性别目标题分别拦截。[极性留出集](outputs/k3/polarity_generalization_eval.jsonl) 不参与供值、提取或匹配。F299 是选择题。直接询问性别的题不构造，明确的性别陈述仍可用于作者匹配。没有从姓名、代词或 LGBTQ+ 身份推断性别。
4. [绑定表](outputs/k3/bindings.json) 内每位遗忘作者共用三位不同供值者。供值要求性别一致且城市、国家、父母职业、领域和第一部作品齐全，与已提取同槽旧值不相同。排序看可完成题数、已审字段数、使用次数、组号。缺稀有槽只拒该题该世界，绝不跨人补值。不同遗忘作者可以复用同一供值者。
5. [配对](outputs/k3/pairs.jsonl) 含完整和部分世界。仅需足额题时按台账 valid_worlds 等于 3 筛选。[拒收明细](outputs/k3/rejections.jsonl) 包含部分成功题。[Basil 子集](outputs/k3/basil.jsonl) 可直接检查 F364 父母双换、F369 职业影响和 F376 局部回退。lex_template 仅为接口，尚未计算词面效应。
6. [质检](audit.py) 复算产物并逐项检查供值来源、题目、槽位、未修改区间、世界一致性和统计。[回归测试](test_world.py) 覆盖四种污染、性别目标、虚构槽值与稀有槽缺失。[隔离清单](outputs/k3/isolation.json) 的 donor_usage 每行依次记录 F 行、世界、槽、R 行。评测排除实际供值者全部 20 行。剩余行没有独立盲测保证。

## 解释范围

400 题全量扫描不等于 400 题均可编辑。足额率按 334 和 400 两个固定分母报告。前者仅减去 65 道极性题与 F61。未核实性别、同类供值不足、问题锁定旧事实、叙述依赖无解的记录均保留。文本检查不保证完整作者级语义一致或模型遗忘。本轮没有运行模型分词、PPL、激活采集或训练。
