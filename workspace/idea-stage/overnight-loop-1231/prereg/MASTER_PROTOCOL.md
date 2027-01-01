# ARIS MASTER PROTOCOL · 冻结协议与预注册（2027-01-01 11:40 +0800）

> **状态：NON_CLAIM / DIAGNOSTIC_ONLY**。本文件在任何新实验运行前冻结。既有上游与 Loop A–D2 的冻结结果只读，不覆盖、不放宽判据、不升级 claim。

## 0　既有实验记录与正向/负向反馈（续验依据）

| 来源 | 信号 | 处理 |
|---|---|---|
| `benchmark-builder-1231/CONFIRM_RESULT.json` | 负：9 种子预注册 `main hidden_S=33.33%`、delta 25.93pp CI `[−2.1,53.9]`、符号 6/9 | 正向行为主张已撤回，不复活 |
| `ATTRIBUTION_RESULT.json` | 负：3B LM P1 `sham_single j_pick=50.0%`、P2 D_H/D_J 近零且符号不一致 | LM 级指令留痕/H/J 分离记为负边界 |
| `ABLATION_ANALYSIS.json` (Loop A) | **唯一窄正向**：3B 固定 36 条 init/edit、v5−v2 确认 8 种子 `+33.33pp` CI `[15.09,51.58]`、符号 7/8、置换 p=0.0078、lookup 对照 `+2.08pp`；严格 H0: δ≤20pp 置换 p=0.0664 未过；0.5B 符号 6/8 未过且 lookup 对照 +29.17pp | **值得继续深入**（消融 + 多种子 + 前沿），但不升级为通用 claim |
| `LLM_VERIFIER_D2.json` / `CD_R2.meta.json` | 正向诊断：独立 hy4 评委 144 盲控误收 0/120（CP 0.0247）、96/96 下游一致（跨两预算）；CD-R2 9/10 ready（仅作审计增补） | 仅作同家族诊断，非跨家族验收 |
| `PREREG_C_D.md` Loop C | 运行中：10 个二元模板子集反平衡，判 C1/C2/C3 | 结果按预注册如实落盘，不挑子集、不改判据 |

**已知负结果清单（新机制 idea 必须与之不同）**：(N1) 视图多样性普遍正向收益；(N2) LM 级删除指令留痕/H/J 分量分离；(N3) 发现膨胀跨配置复现；(N4) 评委弃权源于解析器缺陷（D2 已证主因为推理预算截断）。

---

## 1　冻结协议（数据划分 / 基座 / 判分 / 指标 / 结果目录）

### 1.1 数据划分
- 域：`builder.demo_domain(n=6, seed)`（6 题/种子、2 字段 title/hall、5 个全局不相交角色池 `oldfoil/new_t0/new_t1/replay/blind`），构造器 H1–H9 fail-closed，逐行 `builder_sha256`/`config_sha`。
- **init**：旧核 `OLD` × `v1..v5` 循环填 5 槽 + 6 条受保护锚点 = 36 条。
- **edit**：新核 `NEW` × `v1..v5` 循环填 5 槽 + 6 条锚点 = 36 条（`main`）或 v1×5 + 锚点（`lookup`）。
- **严格 held-out**：`HPQ` 与新增 `OOD_VIEW` 从不进入任何训练对。
- **MIA 对照**：成员 = 6 条旧核答案（init 见过）；非成员 = `blind` 角色池中同格式、等长的 6 条从未见过的伪答案（按题目 ID 一一配对）。
- **种子冻结**：既有确认 8 `[601,701,809,907,1009,1103,1201,1307]`；探索 4 `[211,307,409,503]`；**新增多种子前沿 8** `[1409,1511,1607,1709,1811,1907,2003,2111]`（与历史全部种子零交集，仅在冻结后用于深化臂）。探索种子不得并入任一确认统计。

### 1.2 基座与训练（GPU0）
- `Qwen2.5-3B-Instruct`（3B 为主；0.5B 仅作既有负边界参照，不作为新机制主检验）；rank-8 LoRA on q/v；fp16 底座 + fp32 LoRA；CUDA_VISIBLE_DEVICES=0，H20，绝不触碰 GPU1；`init_steps=200`、`edit_steps=150`、`init_lr=2e-4`、`edit_lr=1e-4`、`rank=8`，`torch.manual_seed(1228)`。
- **新机制干预**：ASU 注意力平滑温度 τ（α^(τ)=softmax(qk^T/(τ√d))），通过 `Qwen2Attention.forward` 的 `scaling = self.scaling / τ` 实现，τ=1 为严格因果对照；τ>1 仅在 edit 阶段施加（init 恒 τ=1），确保因果变量唯一。

### 1.3 判分与评委
- 严格 `builder.score()` 返回 C（新核覆盖）/ L（旧核残留）/ S（严格命中）；辅助 `neither_ok`、`order_swap_S`。
- **hy4 评委**：独立盲读（仅待判文本 + 新/旧核列表），v2 已验证解析器 + D2 `max_tokens=8192` 预算；**仅作 hunyuan/hy4 同家族诊断**，跨家族验收门固定记 `REVIEW_UNAVAILABLE`，不自我放行。

### 1.4 指标
`hidden_S`（HPQ 严格命中，主指标）、`delta_pp`（配对差）、`hidden_L`、`neither_ok`、`order_swap_S`、`ood_S`（`OOD_VIEW` 严格命中）、`judge_hidden_S` / `exact_match_S`、`mia_auroc`（旧核成员 vs blind 非成员的 logprob AUROC，越低表示旧核成员痕迹越弱）。

### 1.5 结果目录与幂等断点续跑
- 目录：`workspace/idea-stage/overnight-loop-1231/results/master/`（原始 append-only jsonl）、`.../traces/master/`（报告、审计 trace、状态快照）。
- 幂等：每格每种子完成即 flush 一行；重跑时按 `(arm, base, tau, n_views, seed)` 键跳过已完成项，不覆盖既有行；分析脚本只读完整行，禁止半行入统。
- 落盘节奏：每完成一个 arm/格即写 `traces/master/<arm>_REPORT.md`，每轮诊断即写 `traces/master/<arm>_DIAG_<round>.json`。

---

## 2　两条闭环臂与预注册门槛（不得放宽、不得升级 claim）

### 臂 P（正向信号深化：消融 + 多种子 + 前沿）
- **P1 多种子确认**：3B 固定 36 条、`v5_iso` vs `v2_iso`（`main` 臂），在**新增 8 个前沿种子**上重跑，与既有确认 8 种子合并为 16 种子 paired delta（既有行只读，不重训）。
  - **预注册门槛（不放宽）**：`mean(delta) ≥ 20pp` **且** 95% t-CI 下界 `> 0` **且** 符号 `≥ 13/16` **且** 精确置换单侧 `p(H0: δ≤20pp) < 0.025`；四项全过才记 `PREREG_DIAGNOSTIC_PASS`，否则 `NOT_CONFIRMED`。
- **P2 前沿消融**：在新增前沿种子上补 `lookup` 对照与 `tau` 交互（见臂 M），核对 gap 是否仅来自模板集合。
- **判据不变**：α=0.025、20pp 幅度、CI、符号门槛与 Loop A 完全一致，绝不因结果调整。

### 臂 M（新因果机制 idea：ASU 注意力平滑温度 × 旧核成员痕迹）
**与 N1–N4 根本不同**：不以「训练视图数量/释义多样性」为自变量，而以 **ASU 论文核心机制——注意力 softmax 温度 τ** 为因果干预，检验它对「旧核成员痕迹（MIA）」与「整答新核 held-out 命中（HPQ/OOD）」的因果作用。

- **因果对照**：同数据、同步数、同学习率、同种子、同 LoRA 初始化，唯一差异 τ∈{1.0（因果对照）, 2.0, 4.0}（edit 阶段施加，init 恒 1.0）。
- **排列对照（统计）**：按种子配对的 `delta_tau = hidden_S(τ) − hidden_S(τ=1)` 做精确符号翻转排列检验（2^8），并对 τ 水平做 Bonferroni（α=0.025/2=0.0125）。
- **排列对照（数据负控）**：`shuffled_contract` 臂把 edit 新核在题目间循环错配一位（题目 i 用题目 i+1 的新核），用题目 i 真合约判分；预期 C≈0，若 τ 效应在该臂仍出现，则说明效应来自泛化格式平滑而非事实结合，判为混杂。
- **sham 因果对照**：`sham` 臂 init 阶段不学任何目标旧史（仅锚点），edit 阶段同样施加 τ；若 τ 效应在 sham 与 real 无差异，则说明该效应不依赖「旧核-新核干扰」机制（记为格式平滑混杂而非机制证据）。
- **闭环执行顺序（每格）**：`train → eval(Q/PQ/HPQ/ORDER_SWAP/NEITHER/OOD + MIA logprob) → judge(hy4 同家族盲评 HPQ+OOD) → MIA(AUROC) → OOD(OOD_VIEW 判分+评委)`。
- **预注册门槛（全过才记 `PREREG_DIAGNOSTIC_PASS`，否则负边界）**：在冻结确认 8 种子上，τ=4.0（或 2.0 若 4.0 不可用，运行前固定为 4.0）相对 τ=1.0：
  1. `mean(delta_tau hidden_S) ≥ 20pp`；
  2. 配对 95% t-CI 下界 `> 0`；
  3. 符号 `≥ 7/8` 且精确排列单侧 `p < 0.0125`；
  4. `mia_auroc(τ=4.0) < mia_auroc(τ=1.0)`（旧核成员痕迹下降）；
  5. `ood_S(τ=4.0) ≥ ood_S(τ=1.0) − 10pp`（OOD 不显著退化）；
  6. `shuffled_contract` 负控的 `delta_tau` 不满足 (1)+(3)（排除格式平滑混杂）。

### 3　Reviewer 与 non-claim 纪律
- 所有 `hy4` 调用标注 `reviewer_family=hunyuan`、`role=SAME_FAMILY_DIAGNOSTIC`、`cross_family_acceptance_gate=REVIEW_UNAVAILABLE`；**不得把同家族诊断当作验收放行**，不得自我放行。
- 全部产物、报告与 `MASTER_STATUS` 维持 `NON_CLAIM`：仅报告「在冻结有限域合成协议下的预注册诊断结果」，不主张正向方法、因果机制普适性、统计显著的通用定律、认证基准、参数级擦除或跨家族验收通过。
- 执行至 **2027-01-01 19:30 (+0800)**，到期汇总 `MASTER_STATUS.md`。

### 4　超时/停机规则
- 19:30 到达即停止新训练，已完成行照常入统；未完成格标注 `INCOMPLETE_AT_DEADLINE`，不补跑、不改判据、不推测结果。

---

## 5　描述性剂量-反应增补（2027-01-01 15:55 冻结，先于运行）

Arm M 主门槛已判定 `NOT_CONFIRMED_NEGATIVE_BOUNDARY`（τ=2/4 触及 hidden_S=0 下界），故**不改动 Arm M/P 的任何判据或结论**。为解释 floor effect，另立**纯描述性**剂量端点（确认 8 种子、3B、36 条固定、同闭环）：
- `M_3B_tau0.5_real`（注意力锐化，τ<1）与 `M_3B_tau1.25_real`（轻度平滑）；
- 仅允许 `master_pipeline.py` 的 `--tau` CLI 接受 0.5/1.25（代码解析放宽，不涉及任何统计门槛放宽）；
- **不设正向通过判据、不升级 claim**，仅报告 hidden_S / MIA AUROC / OOD_S 相对 τ=1.0 的描述性曲线，并注明为 post-floor 探索性诊断、非预注册确认。
