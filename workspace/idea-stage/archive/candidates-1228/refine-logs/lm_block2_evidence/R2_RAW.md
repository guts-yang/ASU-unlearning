Verified arithmetic: code emits 43 rows/seed (2 original, 1 clean, 10 methods x 2 histories x 2 targets), so 129 for seeds 59/83/101; load() dedupe and seed-weighted means match the aggregate. First 8 rows are consistent: seed59 h0t0 single direct=11/12 is compatible with aggregate 95.14%=137/144; t0 D_H=D_J=-3.47 implies push=43.06, cross_push=50.00; with conv=-1.389 this gives write=44.44 and hist=+2.083. Calibration old_hit=100 is over only 6 rows x 12 = 72 exact generations. any_old/old_hit=0 for updates and 100 for original are internally consistent substring metrics. Full aggregate cannot be recomputed from the 8 pasted rows.

Critical weaknesses, ranked:

1. Pre-registered confirmatory gate is mis-implemented and fails. Plan requires seed-paired intervals exclude zero and at least one contrast >=5 pp; score_lm.py's gate only checks mean conv<0, hist>0 and utility. t=0 bootstrap intervals are (-4.167, 0.0) and (0.0, 4.167), touching zero; |means| are 1.389/2.083 <5; pooled t=0,1 direction is False. Bootstrapping 3 seed effects is not formal inference. Min fix: withdraw ranking-reversal/sorting claim; implement exact paired interval and 5 pp checks; compute required n from seed SD or report undetermined.

2. Mean cancellation hides large raw effects. seed59 h0t0 write=75, push=41.667, cross_push=91.667 => push-write=-33.33 pp and (push-cross)/2=-25 pp, while t0 conv/D_J are -1.389/-3.47. old_by_id_half, t=1 separately, positive/negative directions and worst subject required by protocol are ignored. Min fix: report all 2x2 cells per seed/target/history/direction and worst-half/worst-item; base conclusions on those.

3. Underpowered pilot. blocks=6 => m=12; 3 seeds are explicitly flow-check only; choices quantize to 1/12; no power estimate. Min fix: run preregistered power-sized independent worlds/seeds with paired CIs; otherwise label pilot.

4. Evaluation/utility incomplete. hidden=0 for clean and every update; no order-swap, "neither correct", replay retention, hallucination, one-sided 95% protection bounds, clean-reference stability or ±5 pp equivalence band; clean old_choice=44.44 shows neutral baseline is not 50. single direct=95.14 is 4.86 pp below write. Min fix: add required probes/controls/equivalence; enforce <=2 pp no-drop; drop close-to-clean claims.

5. Repro/config hygiene. --blocks {BLOCKS} unpinned (rows=6, default=8); load() dedupes ignoring config and sorted glob; METHODS lists cross_two/cross_balance with no rows; clean only t=0; only 8/129 rows pasted. Min fix: pin exact command/glob, assert identical configs, provide full JSONL and seed-level effects, remove missing methods or run them.

Ready for submission: No. Clean narrow diagnostic; preregistered behavioral claim unsupported.

Score: 3/10
Verdict: not ready