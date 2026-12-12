# RUN_LOG · methods-1212（append-only，历史结论不覆盖）

批次：`1212`　方法：`A01`　日期：2026-12-12　`claim_level=false`

---

## 阶段 0 · 环境与前置

```text
$ python3 -c "import sys, torch; print(sys.version.split()[0], torch.__version__, torch.cuda.is_available())"
3.9.6
torch 2.8.0 cuda False
$ sysctl -n hw.ncpu
18
$ git branch --show-current && git log --oneline -1
Auto/20261122
9267bb7 feat(cf3-v2): 新增K01-K12筛查实验实现(单进程Llama/LoRA,仅诊断默认)
```

- 解释器：`/Library/Developer/CommandLineTools/usr/bin/python3`（3.9.6，含 torch 2.8.0）。
- `pytest` 不在该解释器内；`~/Config/python/current/bin/pytest`（9.1.1）所在解释器**没有 torch**。为不改动用户环境，未安装任何包，改用自带零依赖 runner。
- 无 CUDA、无 MPS 使用计划 → 只做 CPU 合成链路。
- 未运行 `git add/commit/push`；未提交任何权重。

**环境自动提交（非我执行，必须记录）**：本轮写入过程中，执行环境自动产生了两个 commit：

```text
94978be docs(1212): 新增自动研究工作流与ASU教师改造A01-A07候选提案
f6ad21d test(1212): 新增A01 CPU合成链核心测试(门与目标构造预注册校验)
```

其中 `94978be` 还包含一个**我未撰写**的文件 `workspace/docs/AUTO_RESEARCH_WORKFLOW.md`（由环境生成，内容是本轮任务的流程规范，其"默认研究方向"仍是反事实配对重构，与本轮用户指定的 ASU 机制改造方向不同）。`git ls-files workspace/experiments/methods-1212` 只跟踪 `tests/test_core.py`；`runs/` 被仓库根 `.gitignore:28` 整体忽略，因此 `checkpoint/tiny_model.pt` **不会**被跟踪。若需把这些文件纳入或移出版本库，请按你的规范处理，我未做进一步 git 操作。

---

## 阶段 1 · 测试先行（建立失败基线）

```text
$ python3 -m pytest tests/test_core.py -x -q
/Library/Developer/CommandLineTools/usr/bin/python3: No module named pytest
exit=0
```

测试文件改为不依赖 pytest 后：

```text
$ python3 tests/run_tests.py
ModuleNotFoundError: No module named 'core'
```

**失败原因符合预期**：实现模块尚未创建。此时已写满 20 项测试，覆盖：注意力温度恒等性/单调熵/层选择、部署无教师路径、答案跨度掩码与损失域、ASU KL 与手算一致、SAT 是分布/`k=|V|` 退化恒等/条件化重归一、`ρ⁺` 在 `τ=1` 时严格为 0、`d` 非负且等于 KL、gate 双向、损失分解、梯度只到学生、种子确定性、引擎端到端。

---

## 阶段 2 · 实现

新增文件（全部为本批次新建，未改动 `open-unlearning/` 任何源码）：

```text
core/tiny.py        attention_temp（前置 softmax）+ layers_id + attention_mask 的 tiny causal LM
core/data.py        合成事实：主体位置随机、右填充、答案跨度标签
core/teacher.py     log_probs / topk_support / sat_target / out_of_support_increment / displacement / gate
core/losses.py      shift_mask / position_nll / forget_loss / retain_loss / total_loss
methods/a01_sat.py  build_forget_target（A01）+ reference_target（ASU）
engine.py           先 gate 后训练；DIAGNOSTIC_KILL 时零步、不写 checkpoint
tests/              test_core.py（20 项）+ run_tests.py
configs/a01_sat.json
```

## 阶段 3 · 失败与修复（按出现顺序，含被否掉的做法）

| # | 现象 | 原因 | 处理 | 结果 |
|---:|---|---|---|---|
| 1 | `python3 -m pytest` 无模块 | 解释器不匹配 | 写零依赖 runner，不装包 | 通过 |
| 2 | `test_layers_id_is_respected` 失败 | 我最初断言"未被升温的层注意力不变"，但该层输入已被上层平滑改变 | 改为按 `ASU.py:13` 语义直接检验选择器（`[]`=全层） | 通过；并发现 `layers_id=[]` 在基线里表示"全部层"，已在 `TinyCausalLM.forward` 与测试中固化 |
| 3 | `test_sat_is_conditional_renormalisation` 失败 | 用布尔索引把不同位置的比值混算 | 改为同一位置内比较，并断言比值 `=1/Z` | 通过 |
| 4 | `configs/` 不存在导致引擎全部失败 | 先写测试后建目录 | `mkdir -p configs` 并落盘配置 | 通过 |
| 5 | τ=3 时 gate 判 `DIAGNOSTIC_KILL`，`displacement_median≈2.6e-07` | 合成任务过易：固定布局下模型按 token 位置记忆，注意力熵 ≈0.005（近 one-hot），除以任意 τ 仍是 one-hot | 重设计数据：**主体位置随机（0–3 个填充）+ 右填充 + attention_mask**，迫使绑定经过注意力 | 见 #6 |
| 6 | 重设计后仍饱和（熵 0.005→0.15，τ=3 位移仍 ~1e-5） | 8 个 key + 强记忆 → QK 打分差极大 | 扫描 `pretrain_steps ∈ {0,60,150,400}` × `τ ∈ {2,10,30,100}` | **未能**在 toy 上得到有意义的 τ 响应 |
| 7 | 试过余弦归一化注意力（`scale=4`） | 观察到 `gold_lp=-0.000`（记忆完好）、注意力熵 0.70/0.92，但 `τ=5` 时 `d_med` 仍 0 | 放弃该改动，不把 toy 改造成"看起来对"的样子 | 回退 |
| 8 | 放宽到 `k=2`、`τ=1000` 扫描 | `d_med=0.1008 ≥ 0.01` ✓，但 `ρ⁺_med=0.0113 < 0.02` ✗ | **拒绝下调阈值**；改为加显式 `--bypass-gate`（记录 `gate_bypassed=true`，gate 判定不变） | 通过 |

### 扫描原始数据（仅 toy，不得外推）

```text
k=8  τ=10    d_med=0.0000  ρ⁺_med=0.0000  ρ⁺_p90=0.0000
k=8  τ=100   d_med=0.0065  ρ⁺_med=0.0000  ρ⁺_p90=0.0005
k=8  τ=1000  d_med=0.1008  ρ⁺_med=0.0000  ρ⁺_p90=0.0013
k=2  τ=100   d_med=0.0065  ρ⁺_med=0.0006  ρ⁺_p90=0.0575
k=2  τ=300   d_med=0.0169  ρ⁺_med=0.0017  ρ⁺_p90=0.1340
k=2  τ=1000  d_med=0.1008  ρ⁺_med=0.0113  ρ⁺_p90=0.2271
```

**两条可记录的观察（toy 级，非结论）：**

1. **平滑基本保序。** 在本 toy 上，注意力升温对输出分布主要是"重排幅度"，base 的 top 词几乎总是 smoothed 的 top 词，因此 `ρ⁺`（新增的不可采纳质量）增长远慢于 `d`（总位移）。若 1B 上也如此，A01 的 D1 杠杆线会直接判负。**这只是线索，不是证据**：1B 有 128k 词表与 16 层，熵预算与 toy 完全不同。
2. **toy 对 τ 严重不敏感。** 要看到可测位移需要 `τ≈300–1000`，说明该 toy 不适合做任何"τ 取多少合适"的讨论。它只能验证接线。

---

## 阶段 4 · 运行（本节数字为本轮实跑）

### 4.1 测试

```text
$ time python3 tests/run_tests.py
20 passed, 0 failed, 20 total
real 1.60s  user 1.38s  sys 0.33s        (含 3 次引擎子进程调用，合计 5.55s wall)
exit=0
```

### 4.2 零步终止（预期行为）

```text
$ python3 engine.py --config runs/cfg_tau1.json --profile tiny --train \
    --output runs/tiny-kill-20261212T024747Z
{"status": "DIAGNOSTIC_KILL", "gate": "DIAGNOSTIC_KILL", "steps": 0, "claim_level": false}
exit=0   real 1.60s
```

- `τ=1.0` → `q_τ ≡ q⁰` → `ρ⁺` 与 `d` 严格为 0 → gate 必杀。
- 产物只有 `result.json` / `resolved_config.json` / `provenance.json`，**没有 `checkpoint/`**（符合"零步不产出权重"）。
- `reasons` 同时给出两条（`ρ⁺<0.02` 与 `d<0.01`），说明两个判据独立生效。

### 4.3 接线训练（gate 显式旁路）

```text
$ python3 engine.py --config runs/cfg_tau3.json --profile tiny --train --bypass-gate \
    --output runs/tiny-proceed-20261212T024747Z
{"status": "COMPLETED", "gate": "DIAGNOSTIC_KILL", "steps": 2, "claim_level": false}
exit=0   real 1.61s
```

```text
h0: total_loss=0.499961  forget_loss=0.064396  retain_loss=0.435565
    method_only_grad_norm=0.200865  total_grad_norm=0.934153
gate: displacement_median=0.0  support_increment_median=0.0  support_increment_p90=7.5e-05
gate_bypassed=true   checkpoint/tiny_model.pt 已写出（本地产物，未提交）
```

- `method_only_grad_norm=0.2009 > 0` → **有效遗忘梯度存在**，KL 目标确实把梯度回传到学生。
- `gate.decision` 仍为 `DIAGNOSTIC_KILL`，没有因为旁路而改变；`note` 里写明"gate FAILED and was bypassed on purpose"。

### 4.4 产物路径

```text
workspace/experiments/methods-1212/runs/
├── cfg_tau1.json
├── cfg_tau3.json
├── tiny-kill-20261212T024747Z/{result,resolved_config,provenance}.json
└── tiny-proceed-20261212T024747Z/{result,resolved_config,provenance}.json + checkpoint/tiny_model.pt
```

全部为本轮新建，未覆盖任何历史目录。

---

## 阶段 5 · 证据缺口（必须读）

1. **没有真实模型证据。** ATLAS、A01 训练臂、六类等位移对照、C7 等位移 τ 下调**全部未执行**；本目录的 20 项测试只证明实现与 gate 行为正确。
2. **toy 不能替代 1B。** §3 的两条观察（保序性、τ 不敏感）只对 64 词表 2 层模型成立，不能外推。
3. **`ρ⁺ ≥ 0.02` 在 toy 上不可达**，因此"PROCEED→训练"这条链在本机只通过 `--bypass-gate` 走通一次；gate 的 PROCEED 分支由单元测试（构造 logits）覆盖。
4. **生成侧完全缺失**：EOS 率、答案长度、错答率、拒答率均未测——而这正是本批次要攻击的失败模式。
5. **无跨模型评审、无外部查新**（`.aris/reviewer.json` 不存在，`.aris/tools/research_wiki.py` 不存在）。
6. 1211 批次的 `INJECT_DIAG_VERDICT.md`、`INJECT_DIAG_E2_VERDICT.md`、`methods-1211/RUN_LOG.md` 在本地**不存在**，本轮未复核其原始判据。

---

## 阶段 6 · 下一步（按成本排序，均需授权）

| 步 | 内容 | 前置 | 估计成本 |
|---:|---|---|---|
| 1 | 在 1B / TOFU-forget10 上跑 ATLAS_SPEC 的三轴分解，取 `ρ⁺_med`、`d_med`、`d_EOS_med`、`Δrank_med`、`r_func` | 远程 GPU + 1B checkpoint | 单卡分钟级 |
| 2 | 依 D1 正负决定 A01 是否进训练臂；依 D2 决定 A02/A03 | 步 1 | — |
| 3 | A01 训练臂：等预算 125 步 × 3 seed × {ASU, A01, C7, C1, C2, C3, C4, C5, C6} | 步 2 判 D1 为正；需明确算力授权 | ≈9 GPU·h（估） |
| 4 | 把 `ρ⁺` 的 gate 阈值在 1B 的 discovery 上复核一次（不是改阈值，是确认 0.02 是否落在可观测范围） | 步 1 | 0 |
| 5 | 若步 1 显示 `ρ⁺` 结构性偏小，A01 按 E1 判死，转 A02/A04（前向可判） | 步 1 | — |

**未执行项一律不写成已完成。** 本文件中标注为"估"的数字都不是实测。
