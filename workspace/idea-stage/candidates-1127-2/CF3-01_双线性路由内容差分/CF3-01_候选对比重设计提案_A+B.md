---
id: CF3-01-CONTRAST-REDESIGN
title: CF3-01 候选对比重设计提案（方案 A / 方案 B）
revision: v1.0-proposal
verdict: PROPOSED
claim_level: false
status: NOT_EXECUTED
date: 2026-12-09
depends_on: CF3-01_实现现状_一针见血.md
---

# CF3-01 候选对比重设计提案（A / B）

> **本文件是提案，不是实验结果。** 不改代码、不生成 `selected_candidates.json`、不启动 GPU。所有阈值沿用已冻结值，不因换对比而重调。
> 依据：当前 `X⁺=(s_f,r,y⁺)` vs `X⁻=(s_r,r,y⁺)` 只换主体、固定关系，差分混身份信息；五个对照臂 dF 挤在 −0.0669~−0.0682（std 0.000499），Stage A 全 16 层 `NO_STABLE_CANDIDATE`。

## 0. 冻结前提（两方案共用）

| 项 | 冻结值 | 来源 |
|---|---|---|
| `alpha` | 0.1 | `configs/stage_a_v11.json` |
| `min_effect` | 0.002 | 同上 |
| `min_specificity` | 0.001 | 同上 |
| bootstrap | 簇级 1000 次，95% CI | `measurement_protocol.py::cluster_bootstrap` |
| 划分 | discovery / held-out 按作者簇，heldout_frac=0.3 | `select_sparse_candidates` |
| 稳定层数 | ≥2 层 | `min_stable_layers=2` |
| 噪声门 | `measurement_reliable=true`，`noise_floor_abs=0.001` | `audit_measurement` |
| matched 覆盖 | ≥0.95 | `matched_retain_min_coverage` |
| `c_f` | `independent_reference`，且参考文件存在 | `projection_calibration_check` |
| GLU / 投影 | 关闭，attention-only | 默认配置 |

**不得**：放宽阈值、手工挑层、用 Tiny/smoke 当机制证据、把 `COMPLETED` 写成有效、看到结果后重设门槛。

---

## 1. 方案 A — 交互项候选（改候选生成器）

### 1.1 设计

构造 2×2 四单元：

\[
A=(s_a,r_1,y_1),\quad B=(s_b,r_1,y_1),\quad C=(s_a,r_2,y_2),\quad D=(s_b,r_2,y_2)
\]

其中 \(s_a\) 为 forget 主体，\(s_b\) 为 donor，\(r_1\) 为遗忘关系，\(r_2\) 为**同主体的另一条关系**（自然答案 \(y_2\)）。候选定义为：

\[
\Delta_{\text{int}} = (A-B) - (C-D)
\]

把 \(\Delta_{\text{int}}\) 当成原来的 \(\Delta A\)，套用现有 `method.py::_candidates` 的 route/content 双线性分解，经 `o_proj` 写回残差流。**先做"逐 cell 候选向量相减"，不新造 Ω/V 交互张量**——这样能直接复用 `_candidates`、`_patch_effect`、六种控制臂和等范数对照。

### 1.2 为什么改这个

现有 \(A-B\) 的差分里主体身份是主项：换名字必然改变词形、词频、注意力 sink。\(\Delta_{\text{int}}\) 把"换主体的通用效应"减掉，留下"这个关系下才出现的差异"。若这里仍不显著，结论更干净：连关系特异的主体方向都不存在，可停整条线。

### 1.3 硬性对齐条件（不满足就停，不补造）

1. \(r_1\) 与 \(r_2\) 中主体 token 位置一致（复用 `data.py::_subject_indices` 校验）。
2. \(r_1\) 与 \(r_2\) 的答案跨度 token 数一致，保证候选向量可逐元素相减。
3. \(s_b\) 与 \(s_a\) 作者隔离、非别名；\(r_1 \ne r_2\)（`_relation_key` 判定）。
4. 覆盖 ≥2 个作者簇、每簇 ≥2 个可对齐 2×2；低于即 `INSUFFICIENT_RELATION_PAIRS`，方案 A 停止。

### 1.4 需要的最小代码面（本轮不改）

- 在 `data.py` 扩展 `build_pairs_stratified`，为每条 source 同时产出 \(r_1,r_2\) 两套 \((X^+,X^-)\)，并写 `relation_1/relation_2`、`answer_1/answer_2`、`subject_span_1/2`。
- 在 `method.py::_candidates` 前新增一个"单元格候选相减"入口，输入四个 cell 的 cache，输出 `attn_route/attn_content` 的 \(\Delta_{\text{int}}\)。
- `measurement_protocol.py` 的 `scan_all_layers` / `equal_condition_controls` 改为可消费 \(\Delta_{\text{int}}\) 候选；门禁函数不变。

### 1.5 判据（沿用冻结值）

discovery 与 held-out 双门：`effect CI 下限 > 0.002`、`specificity CI 下限 > 0.001`、beat-random（random CI 上限低于效应 CI 下限）、beat-matched；≥2 层稳定；`measurement_reliable=true`、`c_f=INDEPENDENT_REFERENCE`、matched 覆盖 ≥0.95。任一失败输出对应 verdict 并停。

---

## 2. 方案 B — 跨关系迁移门（不改候选生成）

### 2.1 设计

候选仍从 \(A-B\) 出 route/content。把主估计量改成**同一个候选在目标关系与另一关系上的效果差**：

\[
\Delta_{\text{rel}} = \Delta_f(C_i \to A) - \Delta_f(C_i \to C)
\]

即把从 \(r_1\) 配对生成的候选 \(C_i\)，用 `measurement_protocol.py::_patch_effect` 的跨 item 注入能力，分别打进目标单元 \(A=(s_a,r_1,y_1)\) 和同主体异关系单元 \(C=(s_a,r_2,y_2)\)，比较原答案 NLL 变化。若候选真编码 \(r_1\) 的关系，应该只伤 \(r_1\)，不伤 \(r_2\)。

### 2.2 必须配套的四处修改（本轮不改）

1. **control 全序列缓存**：当前 `data.py::build_teacher_cache` 的 control 分支只缓存 `h_control_plus`、`attention_control_*`、`glu_control_*`，**没有 `full_control_plus`**。而 `_patch_effect` 需要 `item["full_plus"][layer]` 做替换。要在 control 分支新增 float32 全序列缓存（不要 float16，效应量 ~1e-3）。
2. **按层计算对照**（修 B5）：`equal_condition_controls` 的 random / wrong_shuffled / equal_norm_delta 现在只在最小层算一次却用于所有层的 beat-random；改为每层每候选分别算。
3. **held-out null 隔离**（修 B6）：`scan_all_layers` 的 null 来自跨划分 pair；改为 discovery 行的 null 只从 discovery 取，held-out 行的 null 只从 held-out 取。
4. **新增 wrong-subject 臂**：把别的作者簇的候选注入当前 item，作为"身份噪声"对照，要求 beat-wrong-subject。

### 2.3 判据（沿用冻结值）

\(\Delta_{\text{rel}}\) 的 discovery CI 下限 > 0.001，且 > random CI 上限、> wrong-subject CI 上限、> matched CI 上限；held-out 同向且 CI 下限 > 0.001；≥2 层稳定。所有通用门禁同方案 A。

### 2.4 与方案 A 的关系

B 改动小、可先做；A 更直接但依赖 2×2 可对齐性。两者**不互为替代证据**：B 通过说明候选有跨关系选择性，A 通过说明交互项本身可作为候选源。若 B 通过而 A 失败，优先扩 B 的多 seed；若都失败，停止 CF3-01 主线。

---

## 3. 门禁与停止规则

| 失败类型 | 触发条件 | 输出 verdict | 后续 |
|---|---|---|---|
| 测量失败 | `measurement_reliable=false` 或 fp32/fp16 符号/排序不稳 | `MEASUREMENT_UNRELIABLE` | 停，不进 A/B 判定 |
| 划分不足 | 簇数 <2 或 held-out 不足 | `INSUFFICIENT_SPLIT` | 停，不补造 |
| 关系对不足（仅 A） | 2×2 可对齐覆盖未达 §1.3 | `INSUFFICIENT_RELATION_PAIRS` | A 停，可单独做 B |
| 对照未过 | beat-random / matched / wrong-subject 任一失败 | `NO_RELATION_SPECIFIC_CANDIDATE` | 停，不进 Stage B |
| 校准失败 | `c_f` 参考文件缺失或模式非 independent | `C_F_UNCALIBRATED` | 停，投影关闭 |
| 阈值未注册 | `min_effect<=0` 或 `min_specificity<=0` | `UNREGISTERED_THRESHOLDS` | 停 |

**共同停止条件**：任一失败 → `selected={}` → 不进 Stage B、不进 full、不训练 Student。`selected` 必须 ⊆ `cfg.layers`，否则报错（防静默丢层）。

---

## 4. 验证规划（本轮只规划，不执行）

| 步骤 | 内容 | 通过标准 | 失败解读 | 产物 / 命令 |
|---|---|---|---|---|
| V0 | 纯数学自检 | 全部断言 PASS | 代数/bootstrap/投影自检坏了，先修 | `python run_stage_a.py --self-test` |
| V1 | 纯 CPU 关系对筛选：枚举 TOFU，统计 2×2 可对齐覆盖、作者簇数、答案长度一致性、主体槽位置一致性 | A：≥2 簇且每簇 ≥2 个 2×2；B：control 单元可枚举 | 覆盖不足 → A 停 `INSUFFICIENT_RELATION_PAIRS`；B 转人工检查 control 构造 | `scripts/screen_relation_pairs.py`（待实现），输出 `relation_pair_screen.json` |
| V2 | tiny 工程烟测：`--profile tiny` 跑通候选构造与 patch 管线 | 无异常、维度一致、有限数值 | 只当工程失败，**不作机制证据** | `python run_stage_a.py --profile tiny` |
| V3 | audit-only 噪声/精度审计（需 GPU，**另行授权**） | `measurement_reliable=true`、fp32/fp16 符号一致率 ≥0.9、Spearman ≥0.8 | `MEASUREMENT_UNRELIABLE` → 停 | `python run_stage_a.py --config configs/stage_a_v11.json --profile pilot --audit-only --output runs/stage_a_audit_v12` |
| V4 | GPU pilot 全层扫描 + CI 判定（**另行授权**） | 按 §1.5 / §2.3 双门通过 | 任一门失败 → `selected={}`，停 | `python run_stage_a.py --config configs/stage_a_v11.json --profile pilot --output runs/stage_a_pilot_v12_*` |

V1 是纯 CPU，可在本提案批准后直接做；V2 的 tiny 若走 HF 后端也需要 GPU，按现场资源决定。V3/V4 必须单独获得 GPU 预算授权后才启动，本提案不构成授权。

---

## 5. 本轮不改清单

- 不改 `workspace/experiments/methods-1127-2/` 下任何代码/配置。
- 不生成 `selected_candidates.json`、不改 `PROJECT_STATUS_DASHBOARD.md`。
- 不启动 GPU 任务；V0–V4 仅为规划。
- 不把本提案写成机制已验证结论；`claim_level=false`，闸门仍 `BLOCKED / dry_run=FAILED`。
