# Research Wiki Log

_Append-only timeline._
- `2026-11-22T16:16:51Z` Wiki initialized
- `2026-11-23T02:01:03Z` upsert_idea: added idea:cf-activation-orth-alignment-2026 [stage=archived outcome=negative]
- `2026-11-23T02:01:03Z` add_experiment: added exp:exp-direction-i-stage0-14 [verdict=no confidence=high]
- `2026-11-23T05:19:07Z` upsert_idea: added idea:asu-selective-repselect-2026 [stage=archived outcome=negative]
- `2026-11-23T05:19:07Z` upsert_idea: added idea:sensitemp-adaptive-temperature-2026 [stage=proposed outcome=pending]
- `2026-11-23T20:50:00Z` auto_validate: V4 gates completed on H20/TOFU-1B; R2-B/R2-C/R3-2 promoted, R2-A (novelty conflict)/R3-1/R3-3 revised, V1 eliminated (see workspace/idea-stage/IDEA_REPORT_V4.md)
- `2026-11-23T20:50:00Z` anti_duplication: counterfactual ΔA suppression/alignment and gradient surgery remain killed; do not re-propose without new mechanism
- `2026-11-25T14:02:36Z` user_decision: §5.1 口径张力裁决 2 (archive) — 整条 counterfactual-subject-pairing 路线正式归档；v0.6.1-answer-span 基线（含 §2.2.2 的 (A) 记录）仅存档、不进实验队列；anti_duplication 条目继续有效、不解除；ACTIVE 主线仅 research_contract.md 的 6 个 ASU 温度线候选。见 workspace/idea-stage/IDEA_REPORT.md §5.1
- `2026-11-25T15:42:07Z` add_experiment: exp:exp-r2b-3seed-identification — 3 seed × 3 臂 60-step；等均值 τ=2.25 常数 dF 1.857 > low2high 1.449（3/3 seed，配对差 +0.407），识别门 FAIL [verdict=no confidence=medium]
- `2026-11-25T15:42:07Z` archive_candidate: R2-B (τ(k) 课程) → archive/candidates/ [reason=equal-mean-tau control beats low2high in 3/3 seeds]
- `2026-11-25T15:42:07Z` archive_candidate: R2-A / R3-1 → archive/candidates/ [reason=already archived/negative in wiki; consolidation]
- `2026-11-26T16:25:37Z` user_decision: 重新开放方向 I（覆盖 2026-11-25 裁决 2 的执行含义）；允许对 IDEA_CANDIDATES.md 的 D1–D10 做新机制实验；stage0–14 历史结果仍不得复用为正向证据
- `2026-11-26T16:25:37Z` add_experiment: exp:exp-d1-d10-proxy-v061 — proxy 引擎（answer-span/teacher-force/patch-forward/中性 hinge）；D2–D6/D8/D9 纯前向，D1/D7/D10 做 align 与 neutral 两种目标；结果见 workspace/experiments/direction_i_v061/results/ [verdict=mixed confidence=low]
- `2026-12-08T00:00:00Z` cf3-01-full-layer-diagnosis: Stage A v1.1 全 16 层 DR/DC 诊断重跑完成；verdict=NO_STABLE_CANDIDATE，16/16 层均无达到预注册门槛的候选（最强 8:attn_content effect CI 下限 0.000663 < 0.002，random CI 上限 0.000717 > effect 下限）；QK/V factorial 与 head×position 已扩到全层但为诊断列、不进门禁；未训练 Student，不进 Stage B/full。报告 runs/stage_a_v11_pilot_seed0_all_layers/stage_a_report.json/.md
- `2026-12-11T17:40:32Z` add_experiment: exp:exp-1211-k01-k12-pilot — 11 方法 × 3 seed 60-step pilot（TOFU Llama-3.2-1B，层 [8,10,12,14]，λ_F=0.1/β=2.0/α=0.1）；30 个已训练臂 forget NLL 全部下降（dF −0.039~−0.070），K11 3/3 seed 0 步 DIAGNOSTIC_KILL，K01 seed2 DONOR_BOUND_FAILED；实测目标位移仅占隐状态范数 0.8%–4.2%，遗忘目标近似 Teacher 自身状态 [verdict=inconclusive confidence=medium]（配置无法区分机制，非机制否定）
- `2026-12-11T17:40:32Z` add_experiment: exp:exp-1211-inject-diag-e1 — 纯前向注入效应诊断（0 训练步），11 方法 × 3 seed × 七臂等预算对照；按 E1 字面判据无一层通过，但该判据有符号缺陷（r_f 为对数似然、遗忘方向为负，判据却要求 contrast.ci_low > +0.002），故不得引为机制否定；符号修正探索读法：K01 效应 4 层全 3/3（contrast −0.29~−0.54，对照≈0）但 donor 单边 0/3 全层失败（Δs_d +0.12~+0.21 > 0.05，形态接近答案替换）；K06 效应超下限但量级极小且跨 seed 不一致；其余 8 方法与等范数噪声不可分；原始行未落盘，discovery/held-out 不可分聚合 [verdict=inconclusive confidence=medium]
- `2026-12-11T17:40:32Z` anti_duplication: K01（二阶绑定方向）在冻结 α 下虽有效应分离，但违反 donor 单边约束，不得再以"加大 α 重试训练"的方式复用；E1 的字面 NEGATIVE 判据存在符号缺陷，后续不得引用为机制否定证据
- `2026-12-11T18:17:07Z` add_experiment: exp:exp-1211-inject-diag-e2 — 探索轮（符号修正判据 + 幅度扫描等预算对照 + rows.json 原始行落盘），11 方法 × 3 seed × 0 训练步；冻结幅度下仅 K06 有层通过（3/1/4 层 → POSITIVE/INCONCLUSIVE/POSITIVE），K01 与其余 8 方法 0 层通过，K11 3/3 DIAGNOSTIC_KILL；K01 仅 donor 单边失败且 donor 支持上升随幅度单调（+0.161→+0.707→+1.682，答案替换形态）；×10 时 K02/K12 的 wrong-donor 对照与方法方向同量级，方向特异性不成立；K06 效应仅 ~0.004 nats、split 复核 2/6 未达 0.002 下限、×5 即违反 donor 单边 [verdict=mechanism_not_supported confidence=medium]
- `2026-12-11T18:17:07Z` anti_duplication: 方向 I 三条独立判定线（K11 谱 / K02 donor 一致性 / K05 retain 零空间）在 1211 全部为负；按批次预注册判定表应转 (B) 路线（配对降为遗忘深度证书），不得继续更换 ΔA 分解方式重试；K06 若要推进须先另开 E3 预注册（split 级分句 + 效应量下限 + donor 幅度上界），不得直接扩大训练预算
