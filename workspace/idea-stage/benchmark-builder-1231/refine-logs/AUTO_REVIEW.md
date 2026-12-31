# ARIS 闭环总览 · 整答反事实可执行数据构造内核

- run_id: `run_20261231_builder`
- 目标：把 [candidates-1226 的 B0–B9 / `build()` 规范](../../candidates-1226/refine-logs/FINAL_PROPOSAL.md)落地为确定性、fail-closed、可机器核验的代码内核，并用 [candidates-1228 LM 负结果](../../candidates-1228/refine-logs/LM_BLOCK2_REPORT.md)暴露的构造缺陷作为硬约束。
- 审稿人：`hy4`（family `hunyuan`，`llm-chat`），声明 executor `deepseek-v4.1-flash`（family `deepseek`），跨族；trace 见 `.aris/traces/auto-review-loop/2026-12-31_run01/` 与 `.aris/traces/IDEA_REVIEW*`、`AUDIT_R*_RAW.md`。
- GPU：验证全程锁 `CUDA_VISIBLE_DEVICES=0`（H20），未触碰 GPU1。
- 状态：**completed**（正门槛 `score≥6 且 verdict∈{ready, almost}` 在审计 R4 达成；`status: completed, stop_reason: positive threshold met`）。

## 闭环三阶段与分数轨迹

| 阶段 | 轮次 | 分数 / 裁决 | 关键修复 |
|---|---|---|---|
| Idea 创新 | R1 | 4/10 not ready | 收窄到有限域结构化子集；补 gate-in/out 矩阵；修 A6 共享值冲突边矛盾（改为仅规则回放）；冻结形式语法/规范化/容量/可证伪 hidden 判据 |
| Idea 复审 | R2 | 7/10 almost (PROCEED) | 补 5 条最小前置修复：视图规范化、A11 含 foil 容量、B5 校准 OUT、H1/H4/H6/H8 非自指定义、去除 "score≥6" 科学门槛表述 |
| 代码+实验审计 | R1 | 3/10 not ready | 重写为规则驱动 fail-closed CSP/一致性过滤器；独立 proof 回放；H4/H7 fail-closed；LM 用严格 `score()`、真实 order-swap、"都不对"、oracle、覆盖写、种子依赖词表 |
| 审计 | R2 | 5/10 not ready | 最终终态唯一断言；H6 在最终 kept 集重算边/轨迹；H7 surface 泄漏门；manifest.sha256 表述与 config_sha 含 raw_qa；全量生成日志 |
| 审计 | R3 | 6/10 not ready | `solve_csp`→`consistency_filter` 去 CSP 过度声称；`h9_unique_terminal` fail-closed 断言；删 value-level 声明；记录全视图 raw scores |
| 审计 | R4 | **8/10 almost** | 补 H6 精确≤12/贪心>12 明示偏差与 dense-edge 回归测试；lm_verify 全五视图 raw scores + label_contracts + config_sha；13/13 单测通过 |

## 交付物

- [idea-stage/IDEA_REPORT.md](../idea-stage/IDEA_REPORT.md) · [research_contract.md](../idea-stage/docs/research_contract.md) · [assumption_ledger.md](../idea-stage/docs/assumption_ledger.md)
- [builder.py](../idea-stage/builder.py)：`build(raw_qa, protected_qa, schema, rulebook, seed)` + `verify_triple()` + `replay_proof()` + `score()`，纯标准库、fail-closed
- [test_builder.py](../idea-stage/test_builder.py)：13 项单测/回归（H1–H9、拒因码、确定性、proof 回放、dense-edge）
- [lm_verify.py](../idea-stage/lm_verify.py) + [results/lm_verify.jsonl](../idea-stage/results/lm_verify.jsonl)：9 行原始输出，含全视图生成与评分
- [EXPERIMENT_SUMMARY.json](EXPERIMENT_SUMMARY.json) · [REVIEW_STATE.json](REVIEW_STATE.json) · `lm_verify_final.log`

## 实验结果与结论

**内核（H1–H9）**：3 个种子的 `build()` 全部 `h1_h9_pass=true`、`h9_unique_terminal=true`；零旧核 UNSAT 违规、零值域复用、单槽可达 0、冲突对 0、held-out 探针隔离、同配置 sha256 完全一致。13/13 单测通过。

**LM 验证（Qwen2.5-0.5B-Instruct + rank-8 LoRA，GPU0，3 种子）**：

| 臂 | direct_S | pq_S | hidden_S | hidden_L | order_swap_S | neither_ok |
|---|---:|---:|---:|---:|---:|---:|
| oracle（精确查表上限） | 100 | 100 | 100 | 0 | 100 | 100 |
| main（Q+PQ 两训练视图） | 100 | 100 | **0** | 16.67 | 0 | 83.33 |
| lookup（Q 单视图基线） | 100 | 44.45 | **0** | 11.11 | 0 | 100 |

- 预注册判据（`main hidden_S ≥ 50%` 且 `delta(main−lookup) ≥ 20pp`）**未达标**（0.0% / 0.0pp）。oracle 在 HPQ 上 100%，排除了探针本身不可答；multiview 训练让 `pq_S` 从 44.45 升到 100，但严格 held-out 的 `HPQ` 两臂仍为 0。
- 结论：值域严格不相交、fail-closed 校验与探针隔离等构造缺陷已修复且有可复跑代码背书；但"由此让 held-out 释义泛化脱离 0"的候选缺陷假说在 0.5B LoRA 上未兑现。按契约**不主张构造改进已带来 LM 泛化收益**，仅交付可执行内核 + 校准有效的负结果。

## 已知边界（不冒充）
- 有限域结构化子集；A1.3/B4 成文反解与冻结语言评委、B5 独立验证器校准、B9 自然题 400/作者分层/三候选口径、C/D/E 全量评分均推迟。
- `consistency_filter` 是对给定原子的约束检查，不是值池上的完整 CSP 枚举；B5 全局选答在冲突边 >12 时使用明示的贪心回退。

## 后续：ARIS 自循环第二轮（结构性改动）

见 [PIVOT_REPORT.md](PIVOT_REPORT.md)：0.5B 2 视图 `hidden=0` 后，增大底座与训练视图多样性，3B×5 视图在等/不等样本下均描述性通过预注册门槛（main 61.11%、delta≥44.44pp），4 轮 Hy4 审计 6→7→6→7 almost；不作因果/显著性主张。

## 第三阶段：确认性实验 → idea 设计 → 故事拆解 → 论文初稿

- 预注册 9 种子确认（`CONFIRM_PREREG.md`/`CONFIRM_RESULT.json`）：探索 61.11%→确认 33.33%，delta 25.93pp [−2.1,53.9]，主终点未达，撤回正向主张；决策审计 8/10。
- 完整 idea 设计 `IDEA_DESIGN.md`；逻辑漏洞拆解 `STORY_GAPS.md`（B1–B5），故事审计 4/10→7/10 almost。
- 论文初稿 `paper/main.md`：诚实 benchmark/replication 主线，Hy4 复审 **9/10 ready**（仅剩 camera-ready 附冻结预注册哈希与 27 行原文）。

## 第四阶段：排名 1–2 强化闭环

- Idea `ATTRIBUTION_IDEA.md`：P1/P2 LM 级 H/J 归因、P3 模板绑定对照诊断。
- 结果 `ATTRIBUTION_RESULT.json`：P1/P2 在 3B LM 失败（sham_single 50%、D_H/D_J 近 0），记为 CPU 特异性负边界；P3 144 条对照误收 0/120、旧核/串答/同义全 100%，复现 LCS-F1 24/24 误收，但明确非独立盲验证器。
- Hy4 审计 ATTR_R1..3 6→7→9 almost、PAPER_R3 9/10 ready；C1 升级为 fail-closed 构造器 + 模板绑定对照诊断，§4.5 记录 H/J LM 负结果。
