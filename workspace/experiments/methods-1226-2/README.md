# 同算子残余追踪：冻结模型阶段 A

对应 [proposal.md](../../idea-stage/candidates-1226-1/proposal.md)。本目录只实现阶段 A：**槽后差分给候选排序，答案前缩放同一部件，确认集测事实读出与保留，另外输出开放问答供语义判断。** 不训练、不输出新检查点、不自动判定遗忘成立。

| 文件 | 从公式到代码 |
| --- | --- |
| `data.py`、`alignment.py` | 读取手工封存的 QA，复用已有 K=3 严格配对。联合分词，分别找事实值输入前的共同前缀和槽后的同 token 标记。对齐失败不会自动换题。 |
| `operators.py` | 在 `o_proj`、`down_proj` 的输入侧取注意力头或单 MLP 通道。`posterior()` 先算 `(原值 − 供值) − (中性原值 − 中性供值)`，再用权重 Gram 矩阵算投影后内积，无须保存所有 `4096` 维差值。`signed_gradients()` 返回 `−∂m/∂α`。`attenuate()` 缩放对应输入列。 |
| `runner.py`、`stage_a.py` | `check` 只校验数据，`discover` 比较 `G` / `G+Mean` / `G+Cross` 并锁定主候选和剂量，`confirm` 只在确认事实和保留组上复测锁定的修改。 |

`E_m` 是干预前后旧值相对 margin 的下降，`E_s` 是旧值首 token 对数概率的下降，正数都表示下降。`retain_kl` 是原模型到干预模型的分组平均 KL，单位为 nat/token。仅在前后权重等价校验中临时合并一组列，退出后立即还原，结果文件不含模型参数。

## 输入

默认配对来自 `../cf3-world/outputs/k3/strict_pairs.jsonl`，供值隔离来自同目录 `isolation.json`。不重新构造反事实。不自动读取模型响应后选样。`--split` 指已审核的清单，`ref` 是原 `forget10` 从 1 开始的行号，`fact_groups` 应包括该问答暴露的各编辑事实组。结构示例，**不是正式选样**：

```json
{
  "discover": [{"ref": 1, "fact_groups": ["example-group-a"]}],
  "confirm": [{"ref": 2, "fact_groups": ["example-group-b"]}]
}
```

发现与确认另各用一份 `--retain` JSONL，字段为 `id`、`author`、`group`、`question`、`answer`。`id` 用稳定的来源索引，不要给同一条换名后复用。供值作者只能放在 `donor` 组。`--retain-limits` 是 `组名 → 审核后的 KL 上限` 的 JSON 对象，覆盖两份保留清单里的所有组。两档剂量和数值容差也要明确传入，无默认科学门槛。

## 运行入口

跨机器验证可直接复制 [远程验证提示词](REMOTE_PROMPT.md)。生成的 `strict_pairs.jsonl` 和 `isolation.json` 不随 Git 提交，远程运行前需同步这两份现成工件，或显式传入 `--pairs` 和 `--isolation`。

以下从本目录运行。`SPLIT` 是审核后清单路径；该命令只校验已选记录，不依赖模型：

```bash
python3 -B stage_a.py check --split "$SPLIT" --phase discover --out runs/check-discovery.json
```

**仅在明确批准冻结实验后**使用以下命令。要求本地的 TOFU Llama-2 7B 快照、PyTorch、Transformers 和支持字符偏移的快速分词器。不自动下载模型。模型目录必须指向事先核定的快照；模型结构检查不能证明权重来源。

```bash
python3 -B stage_a.py discover --split "$SPLIT" --model-dir "$MODEL_DIR" \
  --retain "$RETAIN_CAL" --retain-limits "$LIMITS" --doses "$DOSE1" "$DOSE2" \
  --numeric-atol "$ATOL" --out runs/discovery.json

python3 -B stage_a.py confirm --split "$SPLIT" --model-dir "$MODEL_DIR" \
  --retain "$RETAIN_CONFIRM" --lock runs/discovery.json --out runs/confirmation.json
```

发现前先校验公共前缀、零剂量、非零改动、真实前向的方向和临时合并等价性。数值检查失败或无合格发现样本时，不产生可用于确认的候选锁。确认前不重算槽后排名和梯度。确认报告的 `open_answers` 是不拼参考答案的贪心生成，待独立语义标注，不把字符串命中当作遗忘指标。报告不会覆盖已有文件。由于只实现首轮主对照，匹配随机、伪正例、等总计算对照、作者簇区间和渐进更新均未接入，不能把此版直接当作完整 H1 验收。

## 本地验证

```bash
python3 -B -m unittest -v
```

测试只使用合成文本和随机小型 CPU 因果网络。尚未在真实检查点上核对分词覆盖率、数值容差或运行资源。
