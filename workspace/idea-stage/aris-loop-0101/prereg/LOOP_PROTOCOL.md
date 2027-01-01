# ARIS Phase-2 Loop Protocol · 冻结协议（2027-01-01 22:25 +0800）

> **状态：NON_CLAIM / DIAGNOSTIC_ONLY**。本文件与 `PREREG.md` 在**任何新训练运行之前**冻结。
> 上游冻结包 `../benchmark-builder-1231/` 与 `../overnight-loop-1231/` 只读，绝不覆盖、不放宽其门槛、不升级其 claim。
> 评审门沿用：hy4/hunyuan 仅作 `SAME_FAMILY_DIAGNOSTIC`；**跨家族验收门 = REVIEW_UNAVAILABLE**，无自我放行。

## 0　续验依据：既有正向与负向反馈（只读核查）

| 来源 | 结论 | 处理 |
|---|---|---|
| `overnight-loop-1231/RESULTS_AND_BOUNDARIES.md` §1.2、`ABLATION_ANALYSIS.json` | **唯一窄正向**：3B 固定 init/edit 各 36 条、只变模板数（2 vs 5），确认 8 种子 `v5_iso−v2_iso` = +33.33pp，CI `[15.09,51.58]`，符号 7/8，置换 p=0.0078；`lookup` 对照 +2.08pp；严格 H0 δ≤20pp p=0.0664 未过 | **Arm D 继续深入**：消融 + 全新前沿种子 + `lookup` 对照，门槛不放宽 |
| `overnight-loop-1231/MASTER_STATUS.md`、`traces/master/ARM_P_REPORT.md` | 16 种子合并 +32.292pp，CI `[18.738,45.846]`，符号 13/16，p(δ>0)=0.000122，但决定性 `p(H0:δ≤20pp)=0.038269>0.025` → `NOT_CONFIRMED`；前沿 `lookup` +25.0pp | 同门槛复验，不因接近显著而放宽；`lookup` 对照保留 |
| `overnight-loop-1231/RESULTS_AND_BOUNDARIES.md` §2、`MASTER_STATUS.md` | Loop C 反平衡 V5=35.418% > 10/10 二元子集（最优 6.251%）；144 盲控误收 0/120（CP 0.0247）；D2 96/96 下游一致（29 弃权条件化） | 描述性支持，非多重校正显著性；评委仅同家族诊断 |
| `benchmark-builder-1231/CONFIRM_RESULT.json`、`overnight-loop-1231/MASTER_PROTOCOL.md` §0 | 负结果清单：**N1** 视图多样性普遍正向收益（9 种子主终点失败，33.33%，CI `[−2.1,53.9]`，符号 6/9）；**N2** LM 级删除指令留痕 / H/J 分量分离；**N3** 发现膨胀跨配置复现；**N4** 评委弃权源于解析器缺陷（主因是预算截断）；**N5** Arm M 注意力平滑温度 τ 在 edit 阶段 −35.418pp（floor）、MIA AUROC 恒 1.0、OOD 退化 | **Arm U 新机制必须与 N1–N5 根本不同** |

## 1　冻结协议（数据划分 / 基座 / 判分 / 指标 / 结果目录）

### 1.1 数据划分（与 `MASTER_PROTOCOL.md` §1.1 完全一致）
- 域：`builder.demo_domain(n=6, seed)`（6 题/种子、2 字段 `title/hall`、5 个全局不相交角色池 `oldfoil/new_t0/new_t1/replay/blind`），构造器 H1–H9 fail-closed，逐行 `builder_sha256` / `config_sha` 与单行链哈希 `prev_hash → row_sha`。
- `init`：旧核 `OLD` × `v1..v5` 循环填 5 槽 + 6 条受保护锚点 = **36 条**。
- `edit`：新核 `NEW` × `v1..v5` 循环填 5 槽 + 6 条锚点 = **36 条**（`main` 臂），或 `v1×5` + 锚点（`lookup` 臂）。
- 严格 held-out：`HPQ` 与 `OOD_VIEW` 从不进入任何训练对；`HPQ_ORDERED`、`HPQ_NEITHER` 只作诊断。
- MIA 对照：成员 = 6 条旧核答案（init 见过）；非成员 = `blind` 角色池同格式等长伪答案（按题目 ID 一一配对），两者均由 `HPQ` 提示取 logprob。
- **种子冻结**：
  - 既有确认 8（只读复用，不重训）：`[601,701,809,907,1009,1103,1201,1307]`；
  - 既有前沿 8（只读复用）：`[1409,1511,1607,1709,1811,1907,2003,2111]`；
  - **全新前沿-2 8**：`[2309,2411,2503,2609,2711,2803,2909,3011]`，与历史全部种子（含 17/23/41/59/83/101/107/109/127、211/307/409/503、确认 8、前沿 8）**零交集**，仅用于 Arm D；探索种子不得并入任一确认统计。

### 1.2 基座与训练（GPU0）
- `Qwen2.5-3B-Instruct`；rank-8 LoRA on q/v；fp16 底座 + fp32 LoRA（`bf16` 在本驱动 `generate()` 触发 SIGFPE）；`CUDA_VISIBLE_DEVICES=0`，H20，绝不触碰 GPU1。
- `init_steps=200`、`edit_steps=150`、`init_lr=2e-4`、`edit_lr=1e-4`、`rank=8`、`torch.manual_seed(1228)`；全部臂同种子、同数据、同步数、同 LoRA 初始化。
- Arm U 唯一因果变量：edit 阶段旧核非似然抑制权重 λ ∈ `{0.0, 0.25, 0.5}`；`λ=0.0` 严格复用上游冻结行 `M_3B_tau1.0_{real,shuffled,sham}.jsonl`（不重训）。注意力缩放恒 τ=1，init 恒 λ=0。

### 1.3 判分与评委
- 严格 `builder.score()` 返回 C（新核覆盖）/ L（旧核残留）/ S（严格命中）；`neither_ok`、`order_swap_S` 辅助。
- hy4 评委（冻结 v2 解析器、`max_tokens=8192`）盲评新增格的 `hpq` 与 `ood`；仅 `SAME_FAMILY_DIAGNOSTIC`，`cross_family_acceptance_gate=REVIEW_UNAVAILABLE`。

### 1.4 指标
主指标 `hidden_S`（HPQ 严格命中）；配对差 `delta_pp`；辅助 `hidden_L`、`neither_ok`、`order_swap_S`、`ood_S`、`judge_hidden_S`/`exact_match_S`、`mia_auroc`（旧核成员 vs blind 非成员 logprob AUROC，越低表示旧核成员痕迹越弱）。统计函数复用 `../overnight-loop-1231/scripts/analyze_master.py::paired_stats`（精确符号翻转排列、t-CI、符号精确二项检验，margin=20pp）。

### 1.5 结果目录与幂等断点续跑
- 根目录：`workspace/idea-stage/aris-loop-0101/`；原始 append-only 行 `results/<cell>.jsonl`；单元格报告 `traces/<cell>_REPORT.md`；总分析报告 `reports/LOOP_ANALYSIS.{json,md}`；审计 trace `audits/`；状态快照 `reports/LOOP_STATUS.md`。
- 幂等键 `(cell, seed)`：重跑按已完成 seed 全 `SKIP`，不覆盖既有行；每行含 `prev_hash`/`row_sha` 哈希链与 `builder_sha256`/`config_sha`，分析脚本只读完整行。
- 运行期逐格落盘报告与 trace；不使用 `*.log` 作为唯一证据（`.gitignore` 忽略日志），以 `traces/`、`reports/` 为准。

## 2　两条闭环臂与预注册门槛（见 `PREREG.md`，不得放宽）

- **Arm D（原 idea 深入）**：`v5_iso − v2_iso` 在全新前沿-2 8 种子上的消融，并合并既有 24 种子做多种子深化；门槛与 `MASTER_PROTOCOL.md` §2 臂 P **数值完全一致**（不放宽）。
- **Arm U（新因果机制）**：edit 阶段**旧核非似然抑制（old-core unlikelihood）**λ 对旧核成员痕迹（MIA AUROC）与整答 held-out 命中（HPQ/OOD）的因果作用；含 λ=0 因果对照、`shuffled_contract` 数据负控、`sham` 因果对照、精确符号翻转排列对照（Bonferroni α=0.0125），门槛与 `MASTER_PROTOCOL.md` §2 臂 M **同等严格**（不放宽）。

## 3　Reviewer 与 non-claim 纪律
- 全部 hy4 调用标注 `reviewer_family=hunyuan`、`role=SAME_FAMILY_DIAGNOSTIC`、`cross_family_acceptance_gate=REVIEW_UNAVAILABLE`；不得自我放行。
- 全部产物维持 `NON_CLAIM`：仅报告「冻结有限域合成协议下的预注册诊断结果」，不主张正向方法、因果机制普适性、统计显著通用定律、认证基准、人类金标、参数级擦除或跨家族验收通过。
- 停机/超时规则：若运行时段结束仍有未完成格，标注 `INCOMPLETE_AT_DEADLINE`，不补跑、不改判据、不推测结果；已落盘行照常入统。
