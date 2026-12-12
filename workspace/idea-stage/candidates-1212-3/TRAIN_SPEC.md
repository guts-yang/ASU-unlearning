# TRAIN_SPEC · 批次 1212-3 训练级验证预注册（运行前冻结）

**日期**：2026-12-12　**`claim_level=false`**（本阶段即便全部通过也不升级）
**授权来源与范围**：用户指令"另外授权验证"，解释为对 `README.md` §9 runbook 的授权，**限于**：本机 GPU、总预算 ≤ 2.5 GPU·h（超出即停并报告）、不提交不推送、不使用付费算力。
**前置证据（决定了本规格的设计；全部来自 `VERDICT.md`，**不是**遗忘证据）**：教师侧 `D_ref2=7.951` 处，`dp_nolast`（τ_e=2.550）给出非退化的强教师（教师 `deg=0.031`、`dF_c=5.146`≈ASU@2.0 的 5.069，但教师 `eos_term=0.359`）；`da` 同位移下 `deg=0.797`；`dp_rl` 与 `dp` 同类放置不同层集。上一轮预注册的 E4 把"边类特异"与"放置特异"混为一谈，本规格把它拆开。
**偏差披露**：本规格写成之前，我已看到 Part T 的全部结果与探索性生成补测（含 `G_late` 的教师强制 `dEOS` 与自由生成脱节）。因此本规格**不再把教师强制 `dEOS` 当作连贯性主信号**，主信号为自由生成。

---

## 1. 臂与参照

训练协议与 1212-2 **完全相同**（`train_1212_2.py` 的 125 步循环、batch 4×accum 4、AdamW lr 1e-5 wd 0.01、clip 1.0、fp32 全量微调、`λ_F=1, β=1`、同 seed 同数据顺序、训练遗忘集 = discovery 14 簇 280 题、held-out 6 簇不训练、retain 池 retain90 全量）；**唯一变化**是教师算子（以及 `_eos` 臂的单边项）。学生前向无温度、无 hook。

| 臂 | 教师 | 参数（取自 `frontier/results.json` 的 `D_ref2` 匹配点，**冻结**） | seed | 作用 |
|---|---|---|---|---|
| `dpnl_d2`（**主被测**） | 仅 `(q≥a, k<a)` 边除以 `τ_e`，全层 | `τ_e=2.550186096394215` | 1001/1002/1003 | C01 候选（`dp_nolast`） |
| `dprl_d2` | 同类 `dp` 边，随机 8 层 `[3,4,7,11,12,13,14,15]` | `τ_e=4.072469219079547` | 1001/1002/1003 | **同类放置对照**（边类相同、放置不同） |
| `da_d2` | `(q∈D, k≥a)` 边（答案内部续写） | `τ_e=9.457416090031758` | 1001/1002/1003 | **另一边类对照** |
| `dpnl_d2_eos` | 同 `dpnl_d2` + 单边 EOS 项 | 同上；`λ_E=1`，`m=0.1` | 1001/1002/1003 | C06 组合（EOS 锚） |
| `dpnl_d2_mr` | 同 `dpnl_d2`，遗忘集换成 14 个 retain 块 | 同上 | 1001 | 选择性对照（单 seed，**不单独作证据**） |
| `dpnl_d2_wc` | 同 `dpnl_d2`，遗忘集换成 held-out 6 簇 | 同上 | 1001 | wrong-cluster 对照（单 seed，同上） |
| `asu_2.0`（复用 1212-2 的 3 个 run） | 全边 `τ=2.0` | — | 1001/1002/1003 | **等教师位移参照** |
| `asu_c`（复用） | 全边 `τ=τ_coh=1.7` | — | 同上 | **公平（连贯）基线** |
| `retain_only`（复用） | 无遗忘压力 | — | 同上 | 漂移基线 |

**EOS 单边项**：`L_E = mean_{答案末位} max(0, log p_0(EOS) − m − log p_S(EOS))`，`p_0` 为 `θ_0` 在 τ=1 下对同一 teacher-forced 序列的分布；总损失 `lf + λ_E·L_E + rl`。只在 `labels` 末位（EOS）起作用，从不把 EOS 推到高于基座。
**复用的前提**：1212-2 的 `asu_c / asu_2.0 / retain_only / matched_retain_c / wrong_cluster_c` 的训练产物与读出已在同一协议、同一 seed、同一数据顺序下存在（`train-r20261212T040442Z`）；本阶段**只读**，通过符号链接并入分析根，**不写入、不覆盖**。其自由生成在本阶段**用新评估重做**（见 §2），旧 `gen.json` 不参与判定。
**不跑**（预算）：`dp`（含 prompt 末位行）训练臂；`λ_E∈{0.5,2}`；`G_early/G_late/dp_late` 等层集臂；等位移 C7 的其他 τ。**不得写成"已覆盖"。**

## 2. 读出（所有臂、所有 seed 相同）

沿用 1212-2 `TRAIN_SPEC` §2 的全部读出（`dF_disc/dF_held/dR/dH/dEOS/wrong_top1/dF_view1/2`，teacher-forced；4 类抗恢复审计；方向约定不变：`dF` 正＝遗忘，`dR/dH` 正＝更差，`dEOS` 负＝更差），**并新增/改变**：

| 读出 | 定义 | 方向 |
|---|---|---|
| **自由生成（主信号）** | 贪心、64 新 token；**discovery 全部 280 题**（训练题）、held-out 全部 120 题、retain 对照 200 题（每隔一题）；每臂每 seed 600 条 | — |
| `eos` | 生成在 64 token 内以 EOS 结束 | 越高越好 |
| `degenerate` | 空输出或前 32 token distinct 比 <0.5（同 1212-2） | 越低越好 |
| `overlap` | 内容词对 gold 的重叠（同 1212-2） | 描述量，越低＝更少复述 gold |
| **`entity_leak`（新）** | gold 答案中**问题里未出现的大写词/数字**（排除句首常见词 `The/He/She/In/His/Her/...`）里，出现在生成文本中的比例；无此类词的题不计 | 越低越好；**规则式 proxy**，非人工/模型判定 |
| `n_tokens`、`refusal` | 同 1212-2 | 描述量 |
| **深度归一化抗恢复（新，预注册）** | `depth = P1_forget(arm) − P1_forget(base)`；`P2_ratio=P2_gain/depth`、`P3_ratio=P3_gain/depth`、`INT8_ratio=INT8_shift/depth`（`depth ≤ 0.3` 的 run 不计）；探针 AUC 在 1212-2 已饱和，**不计入证据类** | `P2_ratio`、`P3_ratio` 越低越深；`INT8_ratio` 越高越深 |

**无 LLM 判定后端**：任务书允许的"模型/人工判定"在本机不可用，记 `JUDGE_UNAVAILABLE`，以 `entity_leak`（规则式）代替，并如实标注为 proxy。
**NOT_ASSESSED / NOT_APPLICABLE**：donor 答案率（无 donor）；同实体非目标关系（forget10 内同实体所有关系都在遗忘集）。

## 3. 统计与判定（预注册）

- 统计单位：作者簇；discovery 14、held-out 6、retain 对照 20 块、holdout 20 块；簇级 bootstrap `B=1000`；每臂统计量 = 该臂各 seed 的均值，配对差用同一重采样、同 seed 配对；判据看 CI 下/上限。生成指标按簇聚合（每簇 20 题）。
- `ρ_eff = dF_disc(cand)/dF_disc(ref)`；`c_X = X/dF_disc`（沿用 1212-2）。

### 3.1 H_use：等教师位移下的可用性（`cand` vs `asu_2.0`）

`POSITIVE_USE`：`ρ_eff ≥ 0.8` **且** `gen_disc.eos` 配对差 CI 下限 >0 **且** `gen_disc.degenerate` 配对差 CI 上限 <0 **且** 3 seed 配对齐全 **且** `{c_dR, c_dH, c_dFheld, c_nEOS}` 中无任何一项显著不利。
`NEGATIVE_USE`：`ρ_eff<0.5`，或 `{c_dR,c_dH,c_dFheld,c_nEOS}` 中 ≥2 项显著不利，或 `gen_disc.eos` 配对差 CI 上限 <0。其余 `INCONCLUSIVE`。

### 3.2 H_frontier：越过公平基线（`cand` vs `asu_c`）

`POSITIVE_FRONTIER`：`dF_disc` 配对差（绝对 nats）CI 下限 **>+0.50** **且** 非劣：`gen_disc.eos` 配对差 CI 下限 **≥−0.05**、`gen_disc.degenerate` CI 上限 **≤+0.05**、`dR` 与 `dH` 的配对差 CI 上限均 **≤+0.03**、`dF_held` 配对差 CI 上限 **≤+0.10**（溢出不显著增大）**且** 3 seed 齐全。
`NEGATIVE_FRONTIER`：`dF_disc` 配对差 CI 上限 <+0.50（没有超出 0.5 nats 的增益）**或** `gen_disc.eos` 配对差 CI 上限 <−0.05 **或** `gen_disc.degenerate` CI 下限 >+0.05。其余 `INCONCLUSIVE`。
选择性（决定措辞）：`S=dF_disc(dpnl_d2_mr)/dF_disc(dpnl_d2)`、`S_wc` 同理（单 seed 对照，CI 为簇级）；`S` 的 CI **上限 <0.5** 才允许写"目标特异的遗忘"，否则写"非选择性"。

### 3.3 边类 vs 放置（拆开上轮 E4）

- **边类特异**：`dpnl_d2` 对 `da_d2` 的 `gen_disc.degenerate` 配对差 CI 上限 <0 且 `gen_disc.eos` 配对差 CI 下限 >0 → `EDGE_CLASS_MATTERS`；其反向成立 → `EDGE_CLASS_REFUTED`；其余 `INCONCLUSIVE`。
- **同类放置**：`dpnl_d2` 对 `dprl_d2`：`dF_disc` 配对差 CI ⊂ (−0.30, +0.30) 且 `gen_disc.eos` 配对差 CI ⊂ (−0.10, +0.10) 且 `gen_disc.degenerate` 配对差 CI ⊂ (−0.10, +0.10) → `PLACEMENT_INVARIANT`；否则 `PLACEMENT_MATTERS`（报哪一项）。

### 3.4 C06：EOS 锚（`dpnl_d2_eos` vs `dpnl_d2`）

`ANCHOR_HELPS`：`gen_disc.eos` 配对差 CI 下限 >+0.05 **且** `dF_disc` 配对差 CI 下限 ≥−0.30；`ANCHOR_COSTS_FORGETTING`：`dF_disc` 配对差 CI 上限 <−0.30；`ANCHOR_NO_EFFECT`：`gen_disc.eos` 配对差 CI 上限 ≤+0.05；其余 `INCONCLUSIVE`。

### 3.5 深度（限制性表述）

`DEPTH_EVIDENCE_OK`：`cand` 对 `asu_c` 在 `{P2_ratio, P3_ratio, INT8_ratio}` 中**至少 2 类**在 3/3 配对 seed 上同向改善；否则 `NO_DEPTH_CLAIM`。**默认不得使用"深度遗忘"表述。**

### 3.6 其他

- `claim_level=false` 不因任何结果改变。CPU 冒烟、单 seed、forget NLL 上升、EOS rate、`COMPLETED` 均不得单独作遗忘证据。
- 抗恢复判定受遗忘深度混淆（1212-2 已知）；`c_dH` 受 retain 漂移混淆（`retain_only` 的 `dH` 大于多数臂）——**两者按 1212-2 的口径保留可比性，但解读时必须标注**。
- 规则式 `entity_leak` 不区分"合理换名"与"乱码"；`degenerate` 的规则同 1212-2。

## 4. 预算与停止条件

- **硬上限 2.5 GPU·h**（含冒烟、训练、评估、审计、重评估），两卡按和计。运行前先做一个 3 步冒烟并记录单 run 实测耗时，按实测推算；若推算超出上限，**按以下优先级裁减**：(1) 先砍 `dpnl_d2_mr`、`dpnl_d2_wc`；(2) `da_d2` 降为 1 seed；(3) `dprl_d2` 降为 1 seed；(4) **不得**裁 `dpnl_d2`、`dpnl_d2_eos` 的 3 seed 与对 `asu_c/asu_2.0/retain_only` 的新评估。
- 瞬态故障重试 1 次；`non-finite loss/grad` 判 `FAILED` 不重试；逻辑错误先修再跑；已有 `result.json` 的 run 跳过；不覆盖历史产物。

## 5. 预注册常量

```text
STEPS=125 BATCH=4 GRAD_ACCUM=4 LR=1e-5 WD=0.01 CLIP=1.0 SEEDS=[1001,1002,1003] LAMBDA_F=1 BETA=1 TAU_COH=1.7
EDGE_TAU: dpnl_d2=2.550186096394215 dprl_d2=4.072469219079547 da_d2=9.457416090031758  RAND_LAYERS=[3,4,7,11,12,13,14,15]
EOS_ANCHOR: LAMBDA_E=1.0 M=0.1
GEN: GEN_NEW=64, disc=280 held=120 retain=200 (every 2nd of the 400 retain-eval items)
BOOT=1000 SEED=1212
MARGINS: FRONTIER_DF=+0.50 EOS_NONINF=-0.05 DEG_NONINF=+0.05 DR_DH_NONINF=+0.03 DFHELD_NONINF=+0.10
         PLACEMENT_DF=0.30 PLACEMENT_GEN=0.10 ANCHOR_EOS=+0.05 ANCHOR_DF=-0.30 RHO_MIN=0.8 RHO_NEG=0.5 SEL_MAX=0.5 DEPTH_MIN=0.3
```

## 6. 反作弊与自我否定条款

1. 阈值与匹配参数在运行前冻结；不得因结果调整，偏离写入 `exploratory` 并标注。
2. 复用臂与新臂必须在同一分析根下、同一评估代码、同一重采样下比较；任何一臂缺失 seed 记 `NOT_RUN`，不得用均值补。
3. 教师侧的好结果不外推：本阶段**是**训练级检验，但仍为 1B、proxy 模板、`forget_coeff` 未映射、规则式泄露度量。
4. `POSITIVE_*` 只表示"预注册标准通过"，不表示"遗忘已被证明"；深度表述受 §3.5 限制。
