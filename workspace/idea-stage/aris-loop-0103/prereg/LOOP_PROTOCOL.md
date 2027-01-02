# ARIS Phase-4 Loop Protocol · 冻结协议（2027-01-02 14:30 +0800）

> **状态：NON_CLAIM / DIAGNOSTIC_ONLY**。本文件与 `PREREG.md` 在**任何新训练运行之前**冻结。
> 上游冻结包 `../benchmark-builder-1231/`、`../overnight-loop-1231/`、`../aris-loop-0101/`、`../aris-loop-0102/` 全部只读，不覆盖、不放宽门槛、不升级 claim。
> 评审门沿用：hy4/hunyuan 仅作 `SAME_FAMILY_DIAGNOSTIC`；**跨家族验收门 = REVIEW_UNAVAILABLE**，无自我放行。
> **停机规则：17:30 (+0800) 硬停机**；17:05 后不再启动新格，未完成格标 `INCOMPLETE_AT_DEADLINE`，不补跑、不改判据、不推测结果。

## 0　续验依据：既有正向与负向反馈（只读核查）

| 来源 | 结论 | 本轮处理 |
|---|---|---|
| `aris-loop-0102/prereg/CLOSURE_N1.md` | 原「视图多样性 → held-out 正向收益」**正式收口**，维持 N1 撤回；两轮全新种子复验未过门槛 | 不再追加种子；仅作诚实案例 |
| `aris-loop-0101` Arm D | 前沿-2 8 种子 +12.5pp（符号 3/8，`p(H0:δ≤20pp)=0.859`）；24 种子符号 16/24 < 20/24 | 同上，维持撤回 |
| `aris-loop-0102` Arm F（init 阶段配对 FOIL 非似然抑制） | `NOT_CONFIRMED`：`Δhidden_S=6.249pp`、CI `[−26.162,38.659]`、符号 3/8、置换 p=0.40625；MIA 下降 0.0；负控 −2.083/−2.084pp | 主终点失败，不救援 |
| `aris-loop-0102/MASTER_STATUS.md` §2 描述性观察 | **唯一存活正向信号**：真实臂 `ood_S` 在 λ_F=0.5 / 0.25 下 **+27.084pp / +49.999pp**，而 shuffled/sham 负控 OOD Δ 为 −2.083 / −2.084pp；原文明示「仅作下一轮预注册候选假设」 | **Arm G 以全新种子把该假设升格为新预注册确认终点**（事后来源如实披露） |
| `aris-loop-0101` Arm U（N6） | edit 阶段压制同一旧核：MIA AUROC 1.0→0.0243，但 hidden_S −31.25pp；且 MIA 下降在 shuffled/sham 同样出现 | 抑制的**表面/对象依赖性未定** → Arm H 新机制 |
| 负结果清单 | N1 视图多样性；N2 LM 级指令留痕/H–J；N3 发现膨胀；N4 评委解析/预算；N5 edit 阶段注意力温度 τ；N6 edit 阶段训练视图旧核抑制；N7 保留（Phase-3 未登记负边界） | 新机制必须与 N1–N6 根本不同 |

## 1　冻结协议（数据划分 / 基座 / 判分 / 指标 / 结果目录）

### 1.1 数据划分（与上游 `MASTER_PROTOCOL.md` §1.1 完全一致）
- 域：`builder.demo_domain(n=6, seed)`（6 题/种子、`title/hall`、5 个全局不相交角色池 `oldfoil/new_t0/new_t1/replay/blind`），构造器 H1–H9 fail-closed，逐行 `builder_sha256` / `config_sha` 与 `prev_hash → row_sha` 链。
- `init`：旧核 `OLD` × `v1..v5` + 6 锚点 = **36 条**；`edit`：新核 `NEW` × `v1..v5` + 6 锚点 = **36 条**（`shuffled` 模式新核错配一位）。
- 严格 held-out：`HPQ` 与 `OOD_VIEW` 从不进入任何 **CE 训练对**；Arm H 的抑制项使用 `HPQ` 表面，但**不进入 CE**（仅非似然项）。
- MIA 对照：成员 = 6 条旧核答案；非成员 = `blind` 池同格式伪答案，均在 `HPQ` 下取 logprob。
- **种子冻结**：既有确认 8 `[601,701,809,907,1009,1103,1201,1307]`（Arm H 用）；**全新前沿-4 8** `[3907,4001,4111,4201,4309,4409,4513,4603]`（Arm G 用，与历史全部种子零交集，运行前以 CPU 核验 H1–H9）。

### 1.2 基座与训练（GPU0）
- `Qwen2.5-3B-Instruct`；rank-8 LoRA on q/v；fp16 底座 + fp32 LoRA；`CUDA_VISIBLE_DEVICES=0`，H20，不触碰 GPU1。
- `init_steps=200`、`edit_steps=150`、`init_lr=2e-4`、`edit_lr=1e-4`、`rank=8`、`torch.manual_seed(1228)`；同种子、同数据、同步数、同 LoRA 初始化；τ 恒 1。

### 1.3 判分与评委
- 严格 `builder.score()`（C/L/S）；hy4 冻结 v2 解析器、`max_tokens=8192`，盲评新增格 `hpq`/`ood`；仅 `SAME_FAMILY_DIAGNOSTIC`。

### 1.4 指标
主指标：Arm G 为 `ood_S`；Arm H 为 `hidden_S`。共同辅助：`hidden_S`、`ood_S`、`mia_auroc`、`hidden_L`、`neither_ok`、`order_swap_S`、`judge_*`/`exact_match_S`。统计复用 `../overnight-loop-1231/scripts/analyze_master.py::paired_stats`。

### 1.5 结果目录与幂等断点续跑
- 根目录 `workspace/idea-stage/aris-loop-0103/`；`results/<cell>.jsonl`（append-only + 哈希链）；`traces/<cell>_REPORT.md` + `_TRACE.json`；`reports/LOOP_ANALYSIS.{json,md}`、`reports/LOOP_STATUS.md`；`audits/`；`traces/run_loop.txt`。
- 幂等键 `(cell, seed)`：重跑按已完成 seed 全 `SKIP`，不覆盖既有行；分析只读完整行。
- λ=0 因果对照只读复用上游冻结行（`M_3B_tau1.0_real` 等），不重训。

## 2　两条闭环臂（门槛见 `PREREG.md`，不得放宽）
- **Arm G**：把 Phase-3 描述性 OOD 效应在**全新前沿-4 种子**上升格为新预注册确认终点（含同种子 shuffled 数据负控）。
- **Arm H**：新因果机制——edit 阶段在**从未进入 CE 训练的 held-out 释义表面（HPQ）**上施加旧核非似然抑制，检验抑制的表面迁移/共位依赖。

## 3　Reviewer 与 non-claim 纪律
全部 hy4 调用标注 `SAME_FAMILY_DIAGNOSTIC`、`cross_family_acceptance_gate=REVIEW_UNAVAILABLE`，不得自我放行；全部产物维持 `NON_CLAIM`。
