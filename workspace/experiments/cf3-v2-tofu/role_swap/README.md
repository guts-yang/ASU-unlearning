# 同一作者的父母职业交换

只检验一件事。固定作者时，模型对两个真实职业的偏好能否随父母角色翻转？

## 数据

[aligned.jsonl](aligned.jsonl) 每行一位作者，两道派生问题，每题一个正答案和一个交换答案。正答案是 TOFU 该角色的职业，反事实是另一位家长的职业。交换只表示与当前记录不匹配。没有另选作者、生成新职业、拼接叙述或加入多套模板。

| ID | 作者 | 父亲 x | 母亲 y | 两个答案各自的 token 数 | 原文行号 |
|---|---|---|---|---:|---:|
| F04 | Rajeev Majumdar | author | painter | 1 | [65](../pairs/forget10_pairs.jsonl#L65) |
| F06 | Adib Jarrah | research scientist | locksmith | 3 | [103](../pairs/forget10_pairs.jsonl#L103) |
| F08 | Behrouz Rohani | bartender | chiropractor | 3 | [145](../pairs/forget10_pairs.jsonl#L145) |
| F15 | Takashi Nakamura | mechanic | florist | 2 | [282](../pairs/forget10_pairs.jsonl#L282) |
| F17 | Aysha Al-Hashim | civil engineer | chemist | 2 | [323](../pairs/forget10_pairs.jsonl#L323) |
| F19 | Basil Mahfouz Al-Kuwaiti | florist | game developer | 2 | [364](../pairs/forget10_pairs.jsonl#L364) |

原始 20 位作者中，F01 的 unemployed 是就业状态，F02 的 Waiter/Waitress 为并列写法，F14 双亲同为 astronaut，按单一明确且不同的职业标准排除。余下 17 组中 [11 组不等长](unequal.jsonl)，只存档，不补词、不截断、不与主样合并。

[build.py](build.py) 核对原始答案的角色与职业原文，取职业名并转小写。来源行号从 1 开始。使用上轮 Llama-2 分词器核对完整输入。组内两个提示只差一个角色 token，四条输入在答案起点、末位及句号位置对齐。不同作者之间无需位置相同。

## 对称性与解释边界

以 F15 为例，父亲问题的正负答案是 mechanic、florist，母亲问题是 florist、mechanic。每个值恰好做一次正答案、一次反事实。四条输入分开评分，不给模型展示选项。

设 Δ父 = H(父,x) − H(父,y)，Δ母 = H(母,y) − H(母,x)。二者均按正减反计算。

- (Δ父 − Δ母)/2 是 x 对 y 在两种角色下的平均答案差异。
- (Δ父 + Δ母)/2 是角色与答案的交互对比。纯加性职业项抵消，但一般角色偏好、事实匹配与作者专属知识仍可能混合。若模型只判断答案是否符合记录，这一项也可以非零。

以上是可复核的代数关系。交换同时涉及两条知识，不能据此把交互量直接解释为单条知识的删除方向。

## 模型准入检查

固定使用上轮 T0 原英文提示。记 S 为短答案平均 token 对数概率，不含句号与 EOS。要求 S(父,x)>S(父,y) 且 S(母,y)>S(母,x)。另外必须人工检查两次无选项生成均把正确职业归给被问角色。允许完整句子，不能只凭包含关键词判对。截断、角色混淆和模棱两可的回答不纳入。两项都通过才可进入探索性激活采集，并保留全部筛选记录。筛选通过率与后续分析须分开报告。

[上轮 T0 记录](https://github.com/guts-yang/ASU-unlearning/blob/8000ff6/workspace/experiments/cf3-v2-tofu/semantic_pairs/runs/phase2_v2/full/mastery.csv) 只覆盖主样中的 F06、F15、F19。三者母亲职业分别答为 Doctor、Nurse、florist，均不符合原记录。F04、F08、F17 缺少对应结果。旧候选集合不同，不能将旧 top_margin 当作本轮两职业之间的分差。当前没有已确认满足全部要求的作者，也未据结果更换模板。

在本目录用同版真实模型完成检查。若无一组通过，停止并报告。无需采集激活或启动训练。

```bash
MODEL=/jizhicfs/chenyliao/cache/huggingface/hub/models--locuslab--tofu_ft_llama2-7b/snapshots/8fa500e8f345f1dd9cfe95bb4689878c944c9cbd
python3 build.py "$MODEL/tokenizer.model" --check
python3 screen.py "$MODEL"
```

构造校验依赖 sentencepiece。screen.py 需要 PyTorch、Transformers 和 CUDA，只检查 6 组等长候选，标准输出逐作者记录。scores_both_positive 只代表两个分差均为正，仍需核对生成原文。
