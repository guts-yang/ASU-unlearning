# ARIS Phase-3 Loop Protocol · 冻结协议（2027-01-02 10:40 +0800）

> **状态：NON_CLAIM / DIAGNOSTIC_ONLY**。本文件与 `PREREG.md`、`CLOSURE_N1.md` 在**任何新训练运行之前**冻结。
> 上游冻结包 `../benchmark-builder-1231/`、`../overnight-loop-1231/`、`../aris-loop-0101/` 只读，绝不覆盖、不放宽其门槛、不升级其 claim。
> 评审门：hy4/hunyuan 仅作 `SAME_FAMILY_DIAGNOSTIC`；**跨家族验收门 = REVIEW_UNAVAILABLE**，无自我放行。
> 停机：**2027-01-02 17:30 (+0800)** 到期汇总 `MASTER_STATUS.md`；不补跑、不改判据、不推测结果。

## 0　续验依据：既有正向与负向反馈（只读核查）

| 来源 | 结论 | 本轮处理 |
|---|---|---|
| `aris-loop-0101/reports/LOOP_ANALYSIS.json` | **原窄正向在全新前沿-2 未复现**：D1 `+12.5pp`、符号 3/8、`p(H0:δ≤20pp)=0.859`；D2 24 种子 `+25.695pp` 但符号 16/24 < 20/24；D3 `v5−lookup` 仅 +8.332pp | **正式收口**（见 `CLOSURE_N1.md`）：不再为视图多样性追加种子 |
| `overnight-loop-1231/RESULTS_AND_BOUNDARIES.md`、`MASTER_STATUS.md` | 3B 固定 36 条窄正向（确认 8 种子 +33.33pp、16 种子 +32.292pp）与 Loop C 反平衡（V5 > 10/10 二元子集） | 仅作历史描述性记录，不再作为待深化主张 |
| `aris-loop-0101` Arm U（λ edit 旧核抑制） | `Δhidden_S=−31.25pp`（0/8），MIA AUROC 1.0→0.0243，但 MIA 下降在 `shuffled`/`sham` 同样出现 → **N6 负边界** | 新机制不得重复「在 edit 阶段压制同一旧核」 |
| `benchmark-builder-1231/CONFIRM_RESULT.json`、`ATTRIBUTION_RESULT.json`、`overnight-loop-1231/prereg/MASTER_PROTOCOL.md` §0 | 负结果 **N1** 视图多样性普遍正向收益；**N2** LM 级删除指令留痕/H–J 分离；**N3** 发现膨胀跨配置复现；**N4** 评委弃权源于解析器/预算；**N5** edit 阶段注意力温度 τ | 新机制必须与 N1–N6 根本不同 |
| `benchmark-builder-1231/idea-stage/builder.py` + 13/13 单测 | 构造层可交付：H1–H9 fail-closed、确定性 SHA-256；Phase-2 56 行 `builder_sha256` 逐行重算 PASS | 继续作为全部实验的数据地基 |

## 1　冻结协议（数据划分 / 基座 / 判分 / 指标 / 结果目录）

### 1.1 数据划分
- 域：`builder.demo_domain(n=6, seed)`（6 题/种子、字段 `title/hall`、5 个全局不相交角色池 `oldfoil/new_t0/new_t1/replay/blind`），构造器 H1–H9 fail-closed；每行记 `builder_sha256`、`config_sha`、`prev_hash→row_sha` 链。
- `init`：旧核 `OLD` × `v1..v5` 循环填 5 槽 + 6 条受保护锚点 = **36 条**；**新增干预**：同槽位追加 `FOIL` 旧史（非似然项，不作正例）。
- `edit`：新核 `NEW` × `v1..v5` 循环填 5 槽 + 6 条锚点 = **36 条**（`main` 臂），edit 阶段恒 λ=0、τ=1。
- 严格 held-out：`HPQ`、`OOD_VIEW` 从不作为任何训练正例；`HPQ_ORDERED`、`HPQ_NEITHER` 仅诊断。
- MIA：成员 = 6 条旧核答案（init 见过）；非成员 = `blind` 池同格式等长伪答案，均由 `HPQ` 提示取 logprob。
- **种子冻结**：
  - 确认 8（只读复用基线，不重训）：`[601,701,809,907,1009,1103,1201,1307]`；
  - **全新前沿-3 8**：`[3109,3203,3301,3407,3511,3607,3701,3803]`，与历史全部种子零交集，**仅用于预先声明的泛化集**，不得用于救援主检验。

### 1.2 基座与训练（GPU0）
- `Qwen2.5-3B-Instruct`；rank-8 LoRA on q/v；fp16 底座 + fp32 LoRA（`bf16` 在本驱动 `generate()` 触发 SIGFPE）；`CUDA_VISIBLE_DEVICES=0`，H20，绝不触碰 GPU1。
- `init_steps=200`、`edit_steps=150`、`init_lr=2e-4`、`edit_lr=1e-4`、`rank=8`、`torch.manual_seed(1228)`；全部臂同种子、同数据、同步数、同 LoRA 初始化。
- **唯一因果变量**：init 阶段对「等频配对旧史 `FOIL`」的非似然抑制权重 `λ_F ∈ {0.0, 0.25, 0.5}`；edit 阶段 λ=0、注意力缩放 τ=1。

### 1.3 判分与评委
- 严格 `builder.score()` → C（新核覆盖）/ L（旧核残留）/ S（严格命中）；辅助 `neither_ok`、`order_swap_S`。
- hy4 评委（冻结 v2 解析器、`max_tokens=8192`）盲评新增格 `hpq` 与 `ood`；仅 `SAME_FAMILY_DIAGNOSTIC`，`cross_family_acceptance_gate=REVIEW_UNAVAILABLE`。

### 1.4 指标
主指标 `hidden_S`（HPQ 严格命中）；配对差 `delta_pp`；辅助 `hidden_L`、`neither_ok`、`order_swap_S`、`ood_S`、`judge_hidden_S`/`exact_match_S`、`mia_auroc`（旧核成员 vs blind 非成员 logprob AUROC，越低表示旧核成员痕迹越弱）。统计复用 `../overnight-loop-1231/scripts/analyze_master.py::paired_stats`（精确符号翻转排列、t-CI、符号精确二项检验，margin=20pp）。

### 1.5 结果目录与幂等断点续跑
- 根目录 `workspace/idea-stage/aris-loop-0102/`；原始 append-only 行 `results/<cell>.jsonl`；逐格报告 `traces/<cell>_REPORT.md` 与 `traces/<cell>_TRACE.json`；总分析 `reports/LOOP_ANALYSIS.{json,md}`；状态汇总 `MASTER_STATUS.md`；审计 `audits/`。
- 幂等键 `(cell, seed)`：重跑按已完成 seed 全 `SKIP`，不覆盖既有行；每行含 `prev_hash`/`row_sha`，分析脚本只读完整行。
- **停机规则**：`run_loop.sh` 于 **17:05** 停止启动新格、**17:20** 停止启动新种子；到期未完成格标 `INCOMPLETE_AT_DEADLINE`，已落盘行照常入统。

## 2　闭环臂与门槛（见 `PREREG.md`，不得放宽）
- **Arm F（新因果机制）**：init 阶段「等频配对旧史 FOIL」非似然抑制，含 λ_F=0 因果对照（只读复用上游 `M_3B_tau1.0_{real,shuffled,sham}`）、`shuffled_foil` 数据负控、`sham` 因果对照、精确符号翻转排列对照（Bonferroni α=0.0125）。
- **前沿-3 泛化集**：预先声明、单独报告，不得用于救援主检验。
- **原 idea**：正式收口，不追加种子（`CLOSURE_N1.md`）。

## 3　Reviewer 与 non-claim 纪律
- 全部 hy4 调用标注 `reviewer_family=hunyuan`、`role=SAME_FAMILY_DIAGNOSTIC`、`cross_family_acceptance_gate=REVIEW_UNAVAILABLE`；不得自我放行。
- 全部产物维持 `NON_CLAIM`：仅报告冻结有限域合成协议下的预注册诊断结果，不主张正向方法、因果机制普适性、统计显著通用定律、认证基准、人类金标、参数级擦除或跨家族验收通过。
