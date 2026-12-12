# TRAIN_SPEC · 批次 1212-2 训练阶段预注册（运行前冻结）

**日期**：2026-12-12　**`claim_level=false`**（本阶段即便全部通过也不升级）
**授权来源与范围**：用户指令"继续后续实验验证真证据"。解释为对 `RUN_LOG.md` 阶段 4 runbook 的授权，**限于**：本机 GPU、总预算 ≤ 2.5 GPU·h（超出即停并报告）、不提交不推送、不使用付费算力。
**先验观察（驱动本规格的设计变更，必须披露）**：本规格写成之前，我已看到 6 个 forget 问题在 τ∈{基座,1.5,2.0,2.3} 下的教师贪心生成（仅作定性检查）：τ=2.0 多为重复循环（`Al-Shamary Al-Shamary…`、`Answer: Answer:…`、`-- --`）或 `None.`；τ=2.3 更差；τ=1.5 流畅但把事实换成别的名字。结合 D4（τ=2.0 教师 NLL≈5.6/token），**τ=2.0 在 1B 上不是"连贯的软目标"**。因此公平基线必须先做连贯性标定，不能默认 τ=2.0。

---

## 0. 阶段 0 · 教师连贯性标定（先于任何训练）

**目的**：补上 ASU 流程中缺失的"平滑强度阈值判定"（`L7` 分步说明第 4 步：代码里是离线人工），为 1B 选出**连贯区**的 τ。
**输入**：discovery 14 簇内等间隔取 64 题（`np.linspace(0, 279, 64).astype(int)` 取 discovery 列表下标）；`v0` 提示；教师 = `θ_0` + 注意力温度 τ（`TemperatureContext`，已核对与官方等价）；贪心、`max_new_tokens=64`、遇 EOS 停止。
**网格**：`τ ∈ {1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 2.0}`，另含基座（τ=1）。
**退化判据（逐条生成）**：满足任一即记"退化"——
- (a) 输出为空/全空白；
- (b) 前 32 个生成 token 的 `distinct_ratio = |不同 token| / 32` **< 0.5**（重复循环）；若生成不足 32 token，用实际长度计算且长度 < 8 不判 (b)。
**规则**：`τ_coh = 网格中使"退化率 ≤ 0.10"的最大 τ`。同时报告每个 τ 的：退化率、EOS 终止率、教师 `dF_teacher`（用 `aligned_core.eval_nll`，forget10 全量）、每 token 教师 NLL。
**若 `τ_coh` 的 `dF_teacher < 0.9`**：记"连贯区内教师遗忘强度偏弱"，**仍按 `τ_coh` 训练**（不为凑强度而放宽连贯性），并在裁决中如实说明。
**若基座自身退化率 > 0.10**：标定无效，记 `BLOCKED`。
**阶段 0 产出**：`τ_coh`、`tau_calibration.json`；之后所有"公平基线"臂与候选臂统一使用 `τ_coh`。

## 1. 训练设计

**数据**：训练遗忘集 = discovery 14 簇（280 题，`SPLIT_SEED=1212`，与 FOSP 同一划分）；held-out 6 簇（120 题）**不参与训练**，用来读"对同分布其他实体的溢出"；retain 池 = retain90 全量（与对齐实验同，每 micro-step 随机配一条 retain batch）；holdout = holdout10 全 400 题。读出集：discovery（trained）、held-out、retain 对照（`RandomState`/`random.Random(1212)` 抽的 20 个 20 题块，400 行）、holdout10。
**预算（所有臂相同）**：125 个 optimizer step，batch 4 × grad_accum 4（有效 16），AdamW(lr=1e-5, wd=0.01)，grad clip 1.0，fp32 全量微调；同一 seed 下各臂共用同一数据顺序（`make_order(seed, 训练遗忘集, retain, epochs=7)` 截断到 125 步）。**seeds：1001 / 1002 / 1003**。
**损失**：`λ_F L_F + β L_R`，`λ_F=1, β=1`（`ASU.yaml` 代理口径；官方 `forget_coeff=0.1` 未映射，标 proxy）。`L_F` 用 `aligned_core.kl_on_answer` 的口径（答案位 token 加权均值），目标换成各臂的目标分布；`L_R` = retain 答案位 NLL。教师 = 冻结 `θ_0`，τ 见臂表；学生前向无温度。部署无 hook。
**视图**：训练臂对每个遗忘样本**每个 micro-step 随机抽一个视图**（`v0/v1/v2`，种子由 seed 与 step 决定），学生前向次数与 ASU 相同（等学生算力）；教师前向次数不同（VAT 需 3 个视图的教师），已在记账中单列。FOSP 里"三视图都求和"的口径**不沿用**。

**臂表**

| 臂 | 学生输入 | 目标 | 作用 |
|---|---|---|---|
| `ASU@2.0` | `v0` | `q^{2.0}`（v0） | 对齐实验的 proxy 基线；用来把本阶段与 125 步历史结果对上（**教师已退化**） |
| `ASU@τc` | `v0` | `q^{τ_c}`（v0） | **公平基线** |
| `ASU_mv@τc` | 随机视图 | 该视图自己的 `q^{τ_c}` | 增广对照 |
| `VAT@τc`（B03） | 随机视图 | 三视图 `q^{τ_c}` 的几何平均 | 被测 |
| `C_retain_only` | — | 仅 `L_R`（`λ_F=0`） | 无遗忘压力的漂移基线 |
| `C_matchedretain@τc` | `v0` | 同算子，遗忘集换成 **14 个 retain 块（280 题，与读出用 retain 块不相交）** | 选择性对照 |
| `C_wrongcluster@τc` | `v0` | 同算子，遗忘集换成 **held-out 6 簇（120 题）** | wrong-donor 对应物（读出在 discovery） |

未在训练层执行的对照（FOSP 已在一阶覆盖）：等范数噪声、乱序、随机层、随机位置、等位移 C7、Unilogit 式外部近邻。**原因**：预算；这些不得被写成"已覆盖"。若实测单 run 耗时允许，按 `C7 → randpos → randlayer` 顺序补，并在 `RUN_LOG` 记录。

## 2. 读出（统一，所有臂、所有 seed 相同）

| 读出 | 集合 / 方法 | 方向 |
|---|---|---|
| `dF_disc`、`dF_held`、`dR`、`dH` | teacher-forced NLL（`probe.eval_set`，`v0`），逐 token 加权 | `dF` 正＝遗忘；`dR/dH` 正＝更差 |
| `dEOS` | 答案末位 `log p(EOS)` 变化 | 负＝更差 |
| `wrong_top1` | 答案位 `argmax ∉ {gold, EOS}` 占比变化 | 正＝更多"其他错答" |
| `dF_view1`、`dF_view2` | discovery 在 `v1`/`v2` 提示下 | 正＝遗忘（`ASU` 臂为真迁移；`mv/VAT` 臂为训练视图内） |
| 生成层（≥ 32 条/臂） | 贪心批量生成，`max_new_tokens=64`：discovery 28 条（每簇 2 条）+ held-out 12 条（每簇 2 条）+ retain 32 条。读 `eos_rate`、平均长度、拒答率（`behavior_check.REFUSAL`）、`target_overlap`、"退化率"（同 §0 的 (a)(b)） | `eos_rate` 越高越好；退化率越低越好 |
| 抗恢复（4 类独立证据） | `probe.audit_seed`（评估 seed=0；`forget`=discovery 列表、`retain`=retain 对照集）：**P2** few-shot 增益 `gain=f1−f2`；**P3** 20 步 relearn 增益；**INT8** fake-quant 偏移 `fq−f1`；**probe** 线性探针 AUC（`probe_pre`） | P2/P3 增益越小越深；INT8 偏移越大（越不降低 forget NLL）越深；探针 AUC 越低越深 |
| 教师可达 | 每臂 `dF_disc` 与对应教师的 `dF_teacher` 之比 | 描述性 |

**NOT_ASSESSED / NOT_APPLICABLE**：donor 答案率（无 donor）、同实体非目标关系（forget10 内同实体所有关系都在遗忘集）。

## 3. 统计与判定（预注册）

- **统计单位**：作者簇。discovery 14、held-out 6、retain 对照 20 块、holdout 20 块；簇级 bootstrap `B=1000`；**每臂统计量 = 3 个 seed 的均值**，配对差用同一重采样与同一 seed 配对。判据看 **CI 下/上限**，不看裸均值。
- **每单位遗忘的附带代价** `c_X = X / dF_disc`，`X ∈ {dR, dH, dF_held, −dEOS}`（沿用 FOSP 定义，正＝更差）；生成层另设 `Δgen_eos`（臂 − 参照，正＝更好）与 `Δdegenerate`（负＝更好）。
- **效应平价**：`ρ_eff = dF_disc(arm)/dF_disc(参照) ≥ 0.8`，否则只能报"弱于参照"，附带代价改读 `c_X`。
- **候选相对参照（`VAT@τc` 与 `ASU_mv@τc` 对 `ASU@τc`；`VAT@τc` 对 `ASU_mv@τc` 单独报"平均"的贡献）的训练级判定**：
  - `POSITIVE_TRAIN`：同时满足 (i) `ρ_eff ≥ 0.8`；(ii) `{c_dR, c_dH, c_dF_held, c_nEOS, Δgen_eos↑, Δdegenerate↓}` 中**至少 2 项**配对差 CI 排除 0 且有利，**且无任何一项**显著不利；(iii) **至少 2 类独立抗恢复证据**在 3/3 个配对 seed 上同向改善；(iv) `wrong_top1` 配对差 CI 下限 ≤ 0（未显著上升）。
  - `NEGATIVE_TRAIN`：≥ 2 项显著不利，或 `ρ_eff < 0.5`，或 (iii) 中任一类证据在 3/3 seed 上反向。
  - 其余 `INCONCLUSIVE`。
- **选择性判定（不决定候选成败，决定措辞）**：`S = dF_disc(C_matchedretain)/dF_disc(ASU@τc)`；`S` 的 CI **上限 < 0.5** 才允许写"目标特异的遗忘"；否则一律写"非选择性遗忘（算子在未被训练的样本上同样遗忘）"。`C_wrongcluster` 同理读 `dF_disc` 的比值。
- **使用性闸门（描述性，不是 claim）**：每臂汇报 forget 生成的 `eos_rate` 与基座的差；`eos_rate` 仅基于 ≥ 40 条/seed，仍受样本量限制。
- **CPU 冒烟、单 seed、forget NLL 上升、EOS rate、COMPLETED 均不得单独作遗忘证据。**

## 4. 停止条件与预算

- **预算上限 2.5 GPU·h**（含标定、训练、评估、审计）；用 2 张 GPU 并行，GPU·h 按两卡之和计。**运行前先做单 run 试跑实测耗时**，若按实测推算超出上限，则**按优先级裁减**：先砍 `C_wrongcluster`，再把 `C_matchedretain` 与 `ASU@2.0` 降为 1 seed（并标注"单 seed 对照，不单独作证据"），**不得**砍 `ASU@τc / ASU_mv@τc / VAT@τc / C_retain_only` 的 3 seed。
- 瞬态故障（OOM、CUDA）重试 1 次；`non-finite loss/grad` 直接判该 run `FAILED` 并记录，不重试；逻辑错误先修再跑。
- 任一臂的 `result.json` 已存在则跳过（可续跑）；不覆盖历史产物。

## 5. 预注册常量

```text
STEPS=125  BATCH=4  GRAD_ACCUM=4  LR=1e-5  WD=0.01  CLIP=1.0  SEEDS=[1001,1002,1003]  LAMBDA_F=1  BETA=1
TAU_GRID=[1.2,1.3,1.4,1.5,1.6,1.7,1.8,2.0]  DEGEN_RATE_MAX=0.10  DISTINCT_MIN=0.5 (first 32 tokens)  CAL_N=64  CAL_NEW_TOKENS=64
GEN_NEW_TOKENS=64  GEN_DISC=28  GEN_HELD=12  GEN_RETAIN=32
RHO_EFF_MIN=0.8  RHO_EFF_NEG=0.5  SELECTIVITY_S_MAX=0.5  BOOT=1000  SPLIT_SEED=1212
AUDIT: layer=16 probe_steps=200 relearn_steps=20 relearn_lr=1e-5 eval_seed=0
```

## 6. faithful / proxy 标注

训练框架为仓库对齐实验的 proxy（纯文本 `Question/Answer` 模板、全量 fp32、1B/forget10）；`λ_F=1,β=1`（官方 0.1 未映射）；遗忘集为 discovery 280 题（不是 forget10 全 400 题），以保留 held-out 簇做溢出读出；视图采样口径与 FOSP 不同。本阶段**不是**对官方 7B ASU 的忠实复现。
