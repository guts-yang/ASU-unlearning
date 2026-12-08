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
