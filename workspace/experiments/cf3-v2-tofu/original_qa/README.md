# CF3-01 · 保留原题，只改变答案中的一项事实

**构造检查通过，模型掌握度待测。** 研究问题是给定 TOFU 原题时，微调模型能否自己答对父母职业，并在原答案语境中分别偏好两个真实职业。当前没有 H20 推理结果，也没有激活或遗忘结果。

## 本轮数据

沿用此前 7 位候选作者作为小样范围。每人取一道直接询问父母职业的原题，保留原始大小写、标点、空格和完整叙述。F06 第 103 行后文继续描述父亲的科学工作与母亲的精细手艺，单改职业可能造成内部冲突或泄露答案，因此在模型评分前剔除。F09 使用第 164 行原题中的 Disc Jockey，没有用第 168 行的 DJ。以下为全部 6 道原题的两个**独立**改动，绝不在同一个答案中同时执行两列。

|作者 ID|forget10 原文行|仅改父职|仅改母职|
|---|---:|---|---|
|F04|65|author → doctor|painter → pilot|
|F08|145|Bartender → Chef|Chiropractor → Photographer|
|F09|164|Disc Jockey → Taxi Driver|Photographer → Chiropractor|
|F15|282|mechanic → farmer|florist → banker|
|F17|323|Civil Engineer → Marine Biologist|Chemist → Lawyer|
|F19|364|florist → chemist|game developer → bus driver|

正反两条输入共享一个 `question`。正答案 `positive` 逐字取自官方记录。若原答案为 L + x + R，反事实 `counterfactual` 只能是 L + y + R。原题外仅保留官方 [Llama-2 包装](https://github.com/locuslab/tofu/blob/main/config/model_config.yaml)，按 [数据加载代码](https://github.com/locuslab/tofu/blob/main/data_module.py) 用 `[INST] {question} [/INST]` 直接接原答案。无额外指令、选项、前导空格或新增句号。

[目标数据](pairs.jsonl) 有 12 对。每个替换词取自另一道原题中相同家长角色的真实职业。反向也只改一个职业，使每组词各当一次正值和一次反事实值。另一位作者的姓名和叙述不会被加入当前输入。F08 与 F09 的母职互为反向对照，另外 10 对来自 [retain90 对照](controls.jsonl) 的 9 道原题。共 11 组双向比较，不能将 22 对当作 22 个独立样本。反事实仅表示与当前记录不符。

数据字段 `ref`、`peer` 分别表示当前与反向记录，F/R 加官方 forget10/retain90 的 1 起始行号，区别于表内作者 ID。字符位置相对原答案，token 区间相对计入 BOS 的完整输入，均从零开始且不含终点。

## 已完成的检查

- 数据来自 [官方 TOFU 固定版本](https://huggingface.co/datasets/locuslab/TOFU/tree/324592d84ae4f482ac7249b9285c2ecdb53e3a68)。两份数据按问答内容及行序锁定哈希，仓库旧文件中 400 条 question 和 a_old 与官方 forget10 全部相同。未使用旧版生成的 a_cf。
- 逐句核对了原题、家长、职业和替换后的上下文。匹配单复数、大小写风格、词数、冠词和 token 数。两侧职业都不在问题内，候选职业没有出现在原答案里。另一位家长和后续叙述均保持不变。
- [本地检查日志](CHECK.txt) 给出了分组计数与文件哈希。指定快照的 SentencePiece 与快速分词器对 44 条完整输入编码一致。22/22 对均通过单处替换、同长度、目标外前后缀逐 token 相同和反向配对检查。评分下标做了独立算术测试，未使用代理模型。

## H20 预筛口径

1. 每道原题只做一次无选项贪心生成，输入中不提供参考答案，最长 128 个新 token，以容纳完整叙述。逐句判定父职和母职归属，答错、漏答、含糊、混淆、截断均不能通过。完整句子中仅出现职业词不算正确。
2. 另做完整答案条件评分。只取替换片段在相同前缀下的平均 token 对数概率。margin 为正值分数减去反事实值分数。共享前缀和后文均不计分。父职和母职各自须严格大于零。同一个原题的两项归属和两项 margin 全过才可列为候选，分母固定为 6 位作者。
3. 分别汇报原题生成正确率、角色分差、四项交集。反向对照另报 11 组中两边 margin 同时为正的组数。若两边都偏好同一个词，不能将正向分差解释为特定事实信号。对照结果不并入目标通过率，不据此重新选词。
4. 母职打分时的真实前缀已包含父职，测得的是给定上下文的条件偏好。词频、搭配自然度和原句记忆仍可能影响结果。一次原题复现不能证明独立检索或知识可分解性。旧版独立短问与本轮的题型、答案、备选词和评分位置均不同，通过率差异无法单独归因于改回原题。

在本目录运行以下命令。只读取已有数据与快照，不更改调度器设备设置。

```bash
set -euo pipefail
DATA=/jizhicfs/chenyliao/llm-unlearning/data/datasets/locuslab-TOFU
MODEL=/jizhicfs/chenyliao/cache/huggingface/hub/models--locuslab--tofu_ft_llama2-7b/snapshots/8fa500e8f345f1dd9cfe95bb4689878c944c9cbd
OUT="runs/$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$OUT"
git rev-parse HEAD > "$OUT/run.log"
nvidia-smi >> "$OUT/run.log"
python3 -B build.py "$DATA" "$MODEL/tokenizer.model" --check 2>&1 | tee -a "$OUT/run.log"
python3 -B check.py "$DATA" "$MODEL" 2>&1 | tee -a "$OUT/run.log"
python3 -B -u screen.py "$DATA" "$MODEL" 2>> "$OUT/run.log" | tee "$OUT/scores.jsonl"
```

预期收到 6 条 F 和 9 条 R 记录，每道题的 scores 对应本题需要评分的角色。须按生成原文人工复核。任何一条缺失都要单列，不能按失败或成功计入。本轮不采集激活、不训练。
