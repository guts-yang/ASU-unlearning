# CF3-01 · Δ 激活分解（C / I 两分量）

**本轮结果：实现检查全部通过，三项预注册探索性门槛均未达到。**
结论与逐组表见 [REPORT.md](REPORT.md)。

## 冻结条件

| 项目 | 取值 |
|---|---|
| 数据 | `../pairs.jsonl`（12 对）与 `../controls.jsonl`（10 对），提交 `cf29ead`，未改动 |
| 模型 | `locuslab/tofu_ft_llama2-7b` 快照 `8fa500e8f345f1dd9cfe95bb4689878c944c9cbd` |
| 环境 | H20、BF16、`eager`、eval、权重冻结 |
| 输入格式 | `[INST] {question} [/INST]{answer}`，`[/INST]` 与答案之间无空格 |
| 主层 | 零起始 block 16 输出残差流，FP32 后计算；无层扫描 |
| 读出位置 | `pre = token_start−1`，`main = token_end−1`，`post = token_end` |
| 前向 | 逐条 batch=1、无 padding，每条唯一输入前向两次（第二次只测数值噪声） |

定义与协议来自 `workspace/idea-stage/CF3-01-delta/refine-logs/FINAL_PROPOSAL.md`
与 `EXPERIMENT_PLAN.md`。本目录只负责把该协议落成可执行代码，不修改
`../build.py`、`../screen.py`、两份配对文件或 `idea-stage/` 下的任何文档。

## 分解定义

对每组四格（A 的原配为 x，B 的原配为 y）：

```text
d_A = H_Ax − H_Ay        d_B = H_By − H_Bx     （B 的原配是 y，方向必须翻转）
C   = (d_A − d_B) / 2    I   = (d_A + d_B) / 2
```

**分解前禁止归一化原始 Δ**：先把 `d_A`、`d_B` 单位化会强制 `CᵀI = 0`。
单位化只发生在四格分解之后、构造留出方向之时。

## 脚本

| 文件 | 作用 |
|---|---|
| `check_delta.py` | 纯 numpy 离线自测：分解恒等式、嵌入层四格 `I=0`、零向量处理、留出逻辑（植入方向应通过、纯噪声通过率应接近 0.25）。不加载模型。 |
| `collect.py` | 复用 `build.construct`、`screen.verify_inputs`、`screen.span_score`；37 条唯一输入各前向两次；落盘 `states.npz`、`meta.json`、`margins.jsonl`。不生成文本、不训练、不干预。 |
| `analyze.py` | 纯 CPU 读取上述产物：实验一零对照、实验二词形参照、实验三整组留出；写出 `results.json` 与 `REPORT.md`。 |

## 运行

在 `original_qa/` 目录下执行：

```bash
set -euo pipefail
DATA=/jizhicfs/chenyliao/llm-unlearning/data/datasets/locuslab-TOFU
MODEL=/jizhicfs/chenyliao/cache/huggingface/hub/models--locuslab--tofu_ft_llama2-7b/snapshots/8fa500e8f345f1dd9cfe95bb4689878c944c9cbd
python3 -B build.py "$DATA" "$MODEL/tokenizer.model" --check
python3 -B check.py "$DATA" "$MODEL"
python3 -B delta/check_delta.py
OUT="delta/runs/$(date -u +%Y%m%dT%H%M%SZ)"; mkdir -p "$OUT"
git rev-parse HEAD > "$OUT/run.log"; nvidia-smi >> "$OUT/run.log"
python3 -B -u delta/collect.py "$DATA" "$MODEL" --out "$OUT" 2>> "$OUT/run.log"
python3 -B -u delta/analyze.py "$OUT" 2>&1 | tee -a "$OUT/run.log"
```

## 产物

`runs/<UTC>/` 被根 `.gitignore` 忽略，仅本地保留，不入库。

| 文件 | 内容 |
|---|---|
| `states.npz` | `l16` 与 `emb`：形状 `(22, 2, 3, 4096)`，轴为记录 ×（正答/反事实）×（pre/main/post） |
| `margins.jsonl` | 与采集同一次前向重算的 22 条 span 分数与 margin |
| `meta.json` | 环境、提交号、文件哈希、读出位置表、逐记录 token 位置 |
| `results.json` | 全部检查值、逐组分解量、留出投影与门槛判定 |
| `run.log` | 提交号、GPU、前置检查与运行输出 |

## 预注册的单列项

- **第 6 组**（F282 / R2982 父职）：跨语境后缀为 `while` / `and`，不进入位置复核。
- **第 10 组**（F364 / R2185，florist ↔ chemist）：两侧职业末位 token 相同（均为 391），
  末 token 嵌入差为零向量，词形参照无方向；不参与自身名次，也不作为其他组的参照。

## 解释边界

本轮 22 条 margin 全部为 gold > foil，正确性与条件概率完全同向。
一个只追踪“高概率续写与低概率续写”的方向同样能通过双侧检查，
因此即使全部通过也只能称为原配匹配相关的读后信号，
不得命名为知识方向、真值方向或可直接用于遗忘的方向。
本轮不训练、不做激活干预、不做生成前知识定位、不评估遗忘性能。
