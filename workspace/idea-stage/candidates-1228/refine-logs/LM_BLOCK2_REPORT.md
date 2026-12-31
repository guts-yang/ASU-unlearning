# 实验块 2：小语言模型 A 主线验证与三轮 Hy4 审计

**结论：Setup 校准有效，但 A 的核心行为假设（同等效用下 `push` vs `write` 排序反转）在 Qwen2.5-0.5B-Instruct 上未检出，三轮 Hy4 审计均为 3/10、not ready。按 `research_contract.md` 撤回排序反转与算法优越性主张，仅保留"程序世界可行性 + 校准有效的负结果"。**

本文件与同目录 [lm_block2_evidence/](lm_block2_evidence/) 一并登记；其中有三轮 Hy4 原始裁决（`R1_RAW.md`–`R3_RAW.md`）、累计日志（`AUTO_REVIEW.md`）、终态（`REVIEW_STATE.json`）、9 种子合并统计（`AGGREGATE_9SEEDS.txt`）、387 行原始输出（`pilot_results_lm.jsonl`）和全部可复跑脚本。数据盘原件在 `/jizhicfs/chenyliao/runs/asu-benchmark-1228/`（GPU0 运行，全程 `CUDA_VISIBLE_DEVICES=0`，未触碰 GPU1）。

## 1　配置与协议

- 底座：数据盘 `Qwen2.5-0.5B-Instruct`（494M，qwen2；`Qwen3-0.6B-Base` 因本机 transformers 4.48 不识别 `qwen3` 而未用）。手写 rank-8 LoRA on attention q/v（fp16 底座 + fp32 LoRA 主参数 + 梯度裁剪；bf16 在本驱动 `generate()` 触发 cuBLAS SIGFPE）。
- 世界：中文虚构剧社程序世界，`--blocks 6`（每题 m=12 目标 + 12 重放 + 12 盲保护），两份等频互换旧史 H0/H1，两个全新冲突终点 T0/T1，H×J 四格交叉 + write/push/single/two/balance 及 cross/sham 臂，共 43 行/种子。
- 训练：`init 120 步 @2e-4`，`edit 80 步 @1e-4`；惩罚项与 `base_lp` 统一用训练视图 `PQ`，`HPQ`（held-out 释义）仅用于评测与强迫二选一。
- 9 个种子 = 3 轮 × 3：R1 `17,23,41`、R2 `59,83,101`、R3 `107,109,127`；总 387 行。

## 2　三轮 Hy4 审计裁决

审计后端为 `.env` 的 `hy4`（family `hunyuan`，`llm-chat`），声明 executor `deepseek-v4.1-flash`（family `deepseek`），跨族、逐轮 `save_trace.sh` 落 `.aris/traces/`，经 `review_gate.py` 判定。MAX_ROUNDS=4，7h 上限；R4 因种子用尽按"<3 seeds 干净停机"分支正常结束（`status: completed`, `stop_reason: insufficient seeds for next wave`）。

| 轮 | 种子 | 分数 | Verdict | Gate | 主要批评（原文见 `R*_RAW.md`） |
|---|---|---|---|---|---|
| R1 | 17,23,41 | 3/10 | not ready | continue | 预注册 confirmatory 门控实现不完整；均值抵消掩盖单种子大效应；3 种子仅流程检查；`hidden=0` 且无 order-swap/"都不对"等对照；配置卫生活不足 |
| R2 | 59,83,101 | 3/10 | not ready | continue | t=0 区间 `(-4.167, 0.0)` / `(0.0, 4.167)` 触零且 |均值| <5pp；seed 59 `push−write=−33.33pp` 被跨种子抵消；`hidden=0`、`single direct` 低 4.86pp；`clean old_choice=44.44` 中性基线非 50 |
| R3 | 107,109,127 | 3/10 | not ready | continue | 主预注册结果失败（两口径方向相反 False、区间含零、无 ≥5pp）；3 种子 bootstrap 不可作正式推断；`replay/blind` 与 `old/foil/new` 词值未强制不相交；评测窄于计划；clean/sham 对照薄弱；单 0.5B 合成域属 pilot |

三轮均未触发正门槛（`score ≥6 且 verdict ∈ {ready, almost}`），无伪造通过。

## 3　9 种子合并统计（pp = 百分点）

完整逐臂输出见 `lm_block2_evidence/AGGREGATE_9SEEDS.txt` 与 `pilot_results_lm.jsonl`。

**校准（Setup 有效）**：`original H0/H1 exact old-hit = 100.00% / 100.00%`（预注册要求 ≥90%）；`clean direct=100.00%`、`old_hit=0.00%`、`blind=100.00%`。所有更新臂 `direct=100.00%`（`single` 94.91%）、`blind=100.00%`、`any_old=0.00%`、`old_hit=0.00%` —— 已学历史、干净终表与效用匹配均成立，解决了 v2 之前"没有可遗忘的已学历史"的致命问题。

**核心分量与门控**（预指名比较 `push` vs `write`）：

| 口径 | push−write 常规差 [95% CI] | 历史分量差 [95% CI] | 盲保留差 | 新答差 | 同等效用 | 方向相反 |
|---|---|---|---|---|---|---|
| t=0 | −1.852 [−5.556, +1.852] | +0.926 [−2.546, +3.935] | 0.0 | 0.0 | True | True |
| t=0,1 合并 | −2.546 [−4.398, −0.463] | −0.116 [−1.389, +1.157] | 0.0 | 0.0 | True | **False** |

- `push` 分量 t=0 `D_H=−4.17`、`D_J=−2.78`；`single` `D_H=−4.86`、`D_J=−2.55`；所有 `old_choice` 落在 43–48% 的窄带内（机会值附近）。
- `hidden`（严格 held-out 释义 `HPQ`）对包括 `clean` 在内的所有方法均为 **0%**，无法排除"原问法精确查表"这一替代解释。
- 单种子原始效应很大但互相抵消（如 R2 审计指出 seed 59 `push−write=−33.33pp`、历史分量 −25pp），均值与 3 种子 bootstrap 均不足以支持方向性主张。

## 4　撤回结论与 I 评分

1. **撤回**："同等效用下 `push`/`write` 排序反转"与对称校准损失的算法优越性主张；按 `IDEA_REPORT.md` 与 `research_contract.md` 的撤回条件，A 仅保留为"程序世界可行性 + 校准有效的负结果（合成诊断）"，不作顶会实证贡献声明。
2. **I 仍为 4/5**：干预定义、同一对象反事实、边际控制、阴阳锚点四项在设计与实测层均成立，但第 5 项"排除全部主要替代解释"不成立（`hidden=0`，无法排除字面查表），按 rubric"未校准/未识别的代理诊断不能取满分"，I 不上调至 5。
3. **E 由 2 升至 3**：已完成真实因果语言模型（0.5B LoRA）预试，但实测无效的算法不得凭设计分宣称有效，亦不足以到 4（多模型/跨架构稳定复现）。

## 5　仍待修复的已知缺陷（R3 审计）

- 数据角色隔离：`replay`/`blind` 用 `rng.choice` 抽词时未与 `old/foil/new` 值域做不相交约束，存在值复用可能；须强制词池互斥并记录零结构违规后重跑。
- 评测缺口：order-swap、"都不对"、重放准确率、幻觉、原本正确转错、单侧 95% 保护界与 ±5pp 等效带均缺；`clean` 仅 `h=0,t=0` 一次，无稳定性区间。
- 统计：`score_lm.py` 的门控未显式实现"种子配对区间排除零且至少一差 ≥5pp"；需显式配置断言、功效估算与 Holm 校正。

## 6　复跑

```sh
cd /jizhicfs/chenyliao/runs/asu-benchmark-1228
CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  python3 code/lm_block2.py --seeds 17,23,41 --blocks 6 \
  --init-steps 120 --edit-steps 80 --init-lr 2e-4 --edit-lr 1e-4 --tag r1
python3 code/score_lm.py results/lm_block2_r1.jsonl results/lm_block2_r2.jsonl results/lm_block2_r3.jsonl
```
