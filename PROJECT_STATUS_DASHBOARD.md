# LLM-Unlearning Reproduction — Project Status Dashboard

Last updated: 2026-12-08

## 0. Repository state

| Item | Value |
|---|---|
| Project root | `/usr/local/workspace/tracks/llm-unlearning/ASU-unlearning` |
| Branch | `Auto/20261122` |
| Local HEAD | `1e45123` |
| Remote HEAD | `1e45123` |
| claim_level | `false` |
| evidence_gate | `NOT_APPLIED` |
| Current mode | Non-claim diagnostic |
| Active plan | `cf04-official-budget-compare` |
| Plan status | **Completed**: archived 125-step protocol executed; verdict `NEGATIVE_OR_UNAVAILABLE` |

## 1. One-line status

`CF-04 v2g` remains the strongest retain-safe candidate in the older 300-step diagnostic, but in the new **125-step aligned head-to-head** it does **not** beat ASU and both arms fail the availability gate. `R3-2` is still the best audit component. No method is claim-ready.

## 2. Method performance leaderboard

Budgets differ. Do not compare `dF` across rows without checking the budget column.

| Rank | Method / config | Budget | dF forget | dR retain | dH holdout | retain-safe | Diagnostic verdict | Main note |
|---:|---|---|---:|---:|---:|---|---|---|
| 1 | **CF-04 v2g** | 300 steps, 3 seeds | **+2.3084 ± 0.0915** | **+0.0180 ± 0.0031** | +0.1754 ± 0.0131 | yes | Best candidate (older diagnostic) | High forget with retain-safe; holdout still weak |
| 1a | CF-04 v2 (aligned) | 125 steps, 3 seeds | +2.4406 (mean) | −0.0818 | +0.1210 | yes | **NEGATIVE_OR_UNAVAILABLE** | New head-to-head: dF < ASU, dR/dH worse, EOS collapse → not usable |
| 1b | ASU (aligned, τ=2.0) | 125 steps, 3 seeds | **+3.1560** | **−0.1258** | +0.0939 | yes | Stronger arm but still unavailable | Better dF/dR/dH than CF-04; EOS collapse fails availability gate |
| 2 | CF-04 v2g formal | 10 epochs / 4500 steps | **+8.0920** | **-0.4561** | +0.9656 | yes | High-forget diagnostic | Forget/retain excellent, but holdout severely degraded |
| 3 | ASU global | 300 steps, 3 seeds | +3.1780 ± 0.1492 | +0.1730 ± 0.0069 | **+0.0340 ± 0.0298** | no | Strong baseline | Strongest forget and best holdout, but retain unsafe |
| 4 | CF-04 c11 | 300 steps, 3 seeds | +0.5380 ± 0.0427 | +0.0187 ± 0.0023 | +0.0754 ± 0.0385 | yes | Conservative retain-safe | Safe but much weaker forget |
| 5 | R3-2 audit | audit only | — | — | — | — | Best evaluation tool | P1/P2/P3/INT8 + Probe; not an unlearning method |
| 6 | CF-07 formal | 10 epochs | +0.0266 | -0.4577 | +0.9713 | yes | Analysis / regularizer | Clean representation property, negligible forget |
| 7 | CF-08 | 100 steps | +0.9352 | +0.3150 | -0.0154 | no | Negative | Forget signal but retain damage |
| 8 | CF-10 | 100 steps | +0.4917 | +0.1785 | -0.0266 | no | Negative | Retain damage |
| 9 | CF-01 / CF-09 | 100 steps | +0.2111 | +0.1951 | -0.0007 | no | Negative | Weak forget, retain damage; CF-09 may share implementation path |
| 10 | CF-04 old | 100 steps | +1.0072 | +0.3475 | +0.1126 | no | Negative | Old probe loss, retain unsafe |
| 11 | CF-03 / CF-05 | analysis | 0 | 0 | 0 | — | Inconclusive | Core analysis only, not trainable method |
| 12 | CF-06 | N/A | — | — | — | — | Not applicable | Requires LRM/CoT track |
| 13 | CF-02 / R2-C / R3-3 | 100 steps | +4.0572 / +100.9142 / +96.1653 | +3.7442 / +0.4449 / +2.6453 | +2.2565 / +0.0390 / +6.5238 | no | Negative / diverged | Not suitable without stabilization |
| 14 | CF3-01 BRCD | diagnosis only (no training) | — | — | — | — | **NO_STABLE_CANDIDATE** | All 16 layers scanned; best effect CI low 0.000663 < 0.002, random CI high 0.000717 > effect low; no Stage B/full |

## 3. Current conclusions

| Question | Answer |
|---|---|
| Best trainable candidate | `CF-04 v2g` (older 300-step diagnostic only) |
| Best standard baseline | `ASU`, now also stronger in the 125-step aligned comparison |
| Best audit/evaluation component | `R3-2` |
| Methods ready for claim | None |
| Main unresolved issue for CF-04 v2 | At 125-step aligned budget: dF below ASU, dR/dH worse, EOS collapse; older issue remains `dH≈0.175/0.966` |
| Main unresolved issue for ASU | At 125-step aligned budget: strong dF/dR but EOS collapse; at 300 steps `dR≈0.173` |
| Antirecovery status | ASU has R3-2 audit; CF-04 v2 checkpoint has not been audited; new aligned CF-04 checkpoint has shallower recovery (3/3 seeds) |
| Official ASU-budget comparison | **Done via archived 125-step protocol**: verdict `NEGATIVE_OR_UNAVAILABLE`; see `ALIGNED_COMPARISON.md` |

## 4. Budget definitions

| Term | Meaning |
|---|---|
| batch | Number of samples processed in one forward/backward |
| step | One optimizer parameter update |
| epoch | One full pass over the anchor dataset |
| anchor=forget | Epoch length determined by `forget10=400`; retain is sampled |
| anchor=retain | Epoch length determined by `retain90=3600`; forget is sampled |

ASU official configuration:

```text
10 epochs
anchor = forget10 = 400
per_device_train_batch_size = 8
gradient_accumulation_steps = 4
effective_batch = 32（docs口径）
steps_per_epoch = ceil(400/32) = 13
total_steps ≈ 130
learning_rate = 1e-5
hardware = 2×L40 + ZeRO-3
```

Our CF-04 formal 10-epoch is different:

```text
anchor = retain90 = 3600
batch = 8
steps_per_epoch = 450
total_steps = 4500
```

Therefore CF-04 formal 10-epoch is not directly comparable with ASU official 10-epoch.

The completed aligned experiment used the **archived 125-step protocol** instead: official `tofu.yaml` + `scripts/tofu/asu.sh` values (5 epochs, batch 4 × grad_accum 4, effective batch 16, `forget10=400` → 125 steps), 1B checkpoint, 3 seeds. It is a non-claim diagnostic, not a faithful 7B official reproduction.

## 5. Pending work / next actions

| Priority | Item | Status | Reason |
|---:|---|---|---|
| P0 | Wait for GPU watchers | Cleared for this machine | GPU0 was free and the aligned run completed; no watcher remained on GPU0 |
| P1 | ASU vs CF-04 v2g under official ASU budget | **Completed (archived 125-step protocol)** | Verdict `NEGATIVE_OR_UNAVAILABLE`; CF-04 shows no advantage and both arms fail EOS/overlap availability gates. The alternative dashboard-style 10-epoch/~130-step variant was not run. |
| P2 | CF-04 v3 holdout fix | Gated / not started | Do not start from this result: availability gate failed before holdout optimization is meaningful |
| P3 | R3-2 audit of CF-04 v2 checkpoint | Gated / not started | New aligned result shows CF-04 recovery is worse (3/3 seeds); audit should not be used to promote it |
| P4 | ASU same-10-epoch control | Not started | Needed before claiming CF-04 formal superiority; unchanged |
| P5 | Resume baseline reproduction | Pending | Per user decision, next after CF-04 aligned run: recover TOFU `NPO_GD/forget05` with `SKIP_TRAIN=1`, rerun MUSE with OOM-fixed script |

## 6. Key artifact paths

```text
workspace/refine-logs/UNIFIED_EVALUATION.md
workspace/refine-logs/CF04_V2_OPTIMIZATION_REPORT.md
workspace/refine-logs/CF04_OPTIMIZATION_REPORT.md
workspace/refine-logs/FULL_TRAINING_RESULTS.md
workspace/refine-logs/NONCLAIM_METHOD_RESULTS.md
workspace/auto_experiments/results/cf04_v2_300/
workspace/auto_experiments/results/formal_training/
workspace/auto_experiments/results/full_repro_v1/
workspace/experiments/archive/asu_cf04_aligned/ALIGNED_COMPARISON.md
workspace/experiments/archive/asu_cf04_aligned/PROTOCOL.md
workspace/experiments/archive/asu_cf04_aligned/results/paired_analysis.json
workspace/experiments/archive/asu_cf04_aligned/results/evaluation.json
workspace/experiments/archive/asu_cf04_aligned/results/queue/state.tsv
```

## 7. Handoff constraints

- This dashboard is a non-claim progress summary.
- It does not invoke the ARIS evidence gate.
- It must not be cited as paper-level reproduction, novelty, or accepted result.
- Any future claim requires full-budget matched comparison, antirecovery audit, and cross-model review.
- The completed 125-step aligned run is `claim_level=false` and returned `NEGATIVE_OR_UNAVAILABLE`; it must not be cited as evidence that CF-04 outperforms ASU.
