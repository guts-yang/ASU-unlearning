# methods-1212：A01 支持集可采纳教师的 CPU 合成链路

批次 `1212`，被选中的方法 **A01**（排名 1，见 [candidates-1212/README.md](../../idea-stage/candidates-1212/README.md)）。
`claim_level=false`。本目录只有 CPU 合成链路：它验证实现接线、gate 双向行为与梯度边界，**不构成任何遗忘证据**。

## 实现范围（如实）

| 项 | 状态 |
|---|---|
| ASU 参考教师（`attention_temp` 前置 softmax、`layers_id` 语义对齐 `ASU.py:13`） | 已实现（tiny 替身） |
| A01 目标：`T_t = q_τ(·|v ∈ TopK(q⁰_t,k))` 条件化重归一 | 已实现 |
| `ρ⁺`（支持集外新增质量）、`d=KL(q_τ‖q⁰)`、gate 双阈值 | 已实现 |
| `λ_F L_F + β L_R` 显式分解（不复用 ASU 的 `alpha`/`gamma` 命名） | 已实现 |
| 答案跨度掩码（`labels[...,1:] != -100`），prompt 末位不作目标 | 已实现 |
| 教师 stop-grad、只更新学生、部署无 hook | 已实现并有测试 |
| ATLAS 在 1B 上的三轴分解 | **未实现**（需 1B 模型与 GPU） |
| A01 训练臂、六类等位移对照、C7 等位移 τ 下调 | **未实现**（提案 §5，未申请算力） |
| 生成侧指标（EOS 率、长度、错答率） | **未实现**（需真实 tokenizer/生成） |

## 运行

```bash
# 需要同时具备 torch 的解算器（本机 python3 有 torch 无 pytest）
python3 tests/run_tests.py            # 20 个测试，约 5.5 s
python3 engine.py --config runs/cfg_tau1.json --profile tiny --train --output runs/tiny-kill-<UTCstamp>
python3 engine.py --config runs/cfg_tau3.json --profile tiny --train --bypass-gate --output runs/tiny-proceed-<UTCstamp>
```

## gate 语义（与提案一致）

```text
DIAGNOSTIC_KILL  ⇔  median_t ρ⁺_t < 0.02  或  median_t d_t < 0.01 nats
PROCEED          ⇔  两者同时达标
```

阈值写在 `configs/a01_sat.json` 的 `gate` 字段，与 proposal §4 的冻结值一致；**本批次没有为通过测试而下调阈值**。

`--bypass-gate` 是显式的接线测试开关：它不改动 gate 判定，只在结果里记录 `gate_bypassed=true` 并允许优化器跑两步。任何使用该开关的运行都不能被读作科学结果。

## 与提案的差异

| 提案 | 本实现 | 原因 |
|---|---|---|
| 1B Llama + TOFU | 64 词表 tiny 模型 + 合成事实 | 本机 `torch.cuda.is_available()=False` |
| `k=8` 主口径 | `k=2`（配置可改） | toy 的 64 词表下 `k=8` 覆盖几乎全部质量，条件化退化为恒等 |
| `τ=2.0` | 配置默认 `τ=3.0`，诊断用 `τ=1.0` | 两个 toy 事实点：`τ=1` 无杠杆（必杀）、`τ>1` 有可测位移 |
| 训练 125 步 × 3 seed | 2 步 × 单 seed | 只验证梯度通路，不验证效果 |
| 生成侧评估 | 未实现 | 需要真实 tokenizer 与生成循环 |

## 目录

```text
core/tiny.py      attention_temp + layers_id + attention_mask 的 tiny causal LM
core/data.py      合成事实（主体位置随机、右填充）、答案跨度标签
core/teacher.py   log_probs / topk_support / sat_target / ρ⁺ / d / gate
core/losses.py    forget(=KL) / retain(=NLL) / total 与 shift_mask
methods/a01_sat.py  被选中方法的目标构造
engine.py         先 gate 后训练的单进程入口
tests/            test_core.py（20 项）+ 零依赖 runner
runs/             每次运行独立目录，不覆盖历史
```

不写入任何 checkpoint 到版本库：`runs/` 下的 `checkpoint/tiny_model.pt` 仅是本地产物，未提交。
