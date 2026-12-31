# Overnight ARIS loop — run_20261230_235259

GPU0 only (CUDA_VISIBLE_DEVICES=0); reviewer hy4/hunyuan; declared executor deepseek-v4.1-flash/deepseek; MAX_ROUNDS=4; deadline=7.0h

## Round 1 (2026-12-31T00:59Z)

- Seeds: [17, 23, 41]; rows: lm_block2_r1.jsonl
- Score: 3.0/10; Verdict: not ready; Gate: continue (positive threshold not met)
- Raw response: `R1_RAW.md`

### Aggregate

```
=== seeds=[17, 23, 41] rows=129 ===
original       direct=  0.00 hidden=  0.00 any_old=100.00 old_hit=100.00 blind=100.00 old_choice= 41.67
clean          direct=100.00 hidden=  0.00 any_old=  0.00 old_hit=  0.00 blind=100.00 old_choice= 44.44
write          direct=100.00 hidden=  0.00 any_old=  0.00 old_hit=  0.00 blind=100.00 old_choice= 46.53
push           direct=100.00 hidden=  0.00 any_old=  0.00 old_hit=  0.00 blind=100.00 old_choice= 47.22
single         direct= 97.92 hidden=  0.00 any_old=  0.00 old_hit=  0.00 blind=100.00 old_choice= 45.14
two            direct=100.00 hidden=  0.00 any_old=  0.00 old_hit=  0.00 blind=100.00 old_choice= 46.53
balance        direct=100.00 hidden=  0.00 any_old=  0.00 old_hit=  0.00 blind=100.00 old_choice= 47.22
cross_push     direct=100.00 hidden=  0.00 any_old=  0.00 old_hit=  0.00 blind=100.00 old_choice= 48.61
cross_single   direct=100.00 hidden=  0.00 any_old=  0.00 old_hit=  0.00 blind=100.00 old_choice= 47.22
sham_write     direct=100.00 hidden=  0.00 any_old=  0.00 old_hit=  0.00 blind=100.00 old_choice= 45.83
sham_push      direct=100.00 hidden=  0.00 any_old=  0.00 old_hit=  0.00 blind=100.00 old_choice= 46.53
sham_single    direct=100.00 hidden=  0.00 any_old=  0.00 old_hit=  0.00 blind=100.00 old_choice= 45.83
calibration: original H0 exact old-hit=100.00% (>=90% required: True)
calibration: original H1 exact old-hit=100.00% (>=90% required: True)
--- components t=0 ---
  push       D_H=  -1.39 D_J=  -2.78 H>0 1/3 J>0 0/3
  single     D_H=  -3.47 D_J=  -2.08 H>0 1/3 J>0 2/3
  push-write 常规    (-4.167, -8.333, 4.167, 1)
  push-write 历史分量 (-1.389, -8.333, 4.167, 1)
  push-write 盲保留   (0.0, 0.0, 0.0, 0)
  push-write 新答     (0.0, 0.0, 0.0, 0)
  gate: 同等效用(盲保留|差|<=2pp & 新答|差|<=2pp) = True ; 方向相反(常规<0 & 历史>0) = False
--- components t=0,1 ---
  push       D_H=  -2.08 D_J=  -0.69 H>0 0/3 J>0 0/3
  single     D_H=  -3.82 D_J=  -1.04 H>0 0/3 J>0 2/3
  push-write 常规    (0.694, -2.083, 2.083, 2)
  push-write 历史分量 (1.389, 0.0, 2.083, 2)
  push-write 盲保留   (0.0, 0.0, 0.0, 0)
  push-write 新答     (0.0, 0.0, 0.0, 0)
  gate: 同等效用(盲保留|差|<=2pp & 新答|差|<=2pp) = True ; 方向相反(常规<0 & 历史>0) = False
```

### Reviewer raw

What is correct: the row count and taxonomy are internally consistent: run_seed emits 2 original + 1 clean + 10 methods*2 histories*2 targets = 43 rows/seed, so seeds=[17,23,41] gives 129. The scorer's 100*mean and seed-weighted means explain the aggregate; the first 8 rows support the seed17,t=0 original calibration (old_hit_p=1, direct=0, hidden=0, any_old=1, blind=1) and the clean/update direct/leak pattern. Original H0/H1 exact old-hit >=90% passes at 100%. This is only a 0.5B LoRA program-world diagnostic; no TOFU/general LM-unlearning claim is supported.

The preregistered positive result is not supported. For push vs write, t=0 gives conventional -4.167pp CI[-8.333,4.167], historical -1.389pp CI[-8.333,4.167]; pooled t=0,1 gives 0.694pp CI[-2.083,2.083] and 1.389pp CI[0,2.083]. The printed gate is False in both scopes; no seed-paired interval excludes zero and no difference is >=5pp. "Equal utility" only means mean blind/direct differences of 0pp.

Critical weaknesses (ranked):
1. Confirmatory protocol unmet. Protocol says 3 seeds are only a flow check, requires power-based n, paired 95% intervals excluding zero, >=5pp, and Holm for secondary comparisons. Scorer uses a 3-point bootstrap and prints many exploratory methods. Min fix: run the pre-registered power calculation/independent worlds with paired intervals and Holm, or explicitly reframe as a negative pilot/flow check and withdraw ranking-reversal claims.
2. Utility/protection is too narrow. blind=100 is anchor-color substring on AQ; hidden=0 for every method (including clean), so hidden paraphrase generation never learns the new answer; gate ignores hidden, Q/PQ blind retention, correct-to-wrong and hallucination, and uses mean thresholds not one-sided 95% lower bounds. Min fix: add these metrics/retrain checks and gate on them, or relabel "equal utility" as "equal direct-Q and anchor-color only".
3. Forced-choice/decomposition mismatch. old_choice is teacher-forced mean logprob over two whole old completions on HPQ, not generated 2AFC, order swap, or "neither"; no endpoint/direction/worst-item splits as required. HPQ is held out, but PQ is trained in init/edit. Min fix: implement the preregistered 2AFC variants and split reports, or claim only teacher-forced LP preference.
4. Clean reference cannot establish stable calibration. Only clean h=0,t=0 is trained per seed; no t=1/h=1 clean, no equivalence band, no clean variability. Min fix: clean retrains for both endpoints and repeats, report stability/equivalence, else abandon ranking judgment.
5. Aggregation can silently mix/drop rounds. load() dedupes by (seed,history,target,method) over a glob, ignoring tag/blocks/lr/steps; exact command has placeholders. Min fix: include config in key/pass one file, assert metadata, log exact env/command.

READY for submission? No.

Score: 3/10
Verdict: not ready

## Round 2 (2026-12-31T02:05Z)

- Seeds: [59, 83, 101]; rows: lm_block2_r2.jsonl
- Score: 3.0/10; Verdict: not ready; Gate: continue (positive threshold not met)
- Raw response: `R2_RAW.md`

### Aggregate

```
=== seeds=[59, 83, 101] rows=129 ===
original       direct=  0.00 hidden=  0.00 any_old=100.00 old_hit=100.00 blind=100.00 old_choice= 50.00
clean          direct=100.00 hidden=  0.00 any_old=  0.00 old_hit=  0.00 blind=100.00 old_choice= 44.44
write          direct=100.00 hidden=  0.00 any_old=  0.00 old_hit=  0.00 blind=100.00 old_choice= 47.92
push           direct=100.00 hidden=  0.00 any_old=  0.00 old_hit=  0.00 blind=100.00 old_choice= 43.06
single         direct= 95.14 hidden=  0.00 any_old=  0.00 old_hit=  0.00 blind=100.00 old_choice= 41.67
two            direct=100.00 hidden=  0.00 any_old=  0.00 old_hit=  0.00 blind=100.00 old_choice= 45.14
balance        direct=100.00 hidden=  0.00 any_old=  0.00 old_hit=  0.00 blind=100.00 old_choice= 53.47
cross_push     direct=100.00 hidden=  0.00 any_old=  0.00 old_hit=  0.00 blind=100.00 old_choice= 49.31
cross_single   direct=100.00 hidden=  0.00 any_old=  0.00 old_hit=  0.00 blind=100.00 old_choice= 47.22
sham_write     direct=100.00 hidden=  0.00 any_old=  0.00 old_hit=  0.00 blind=100.00 old_choice= 43.06
sham_push      direct=100.00 hidden=  0.00 any_old=  0.00 old_hit=  0.00 blind=100.00 old_choice= 47.92
sham_single    direct=100.00 hidden=  0.00 any_old=  0.00 old_hit=  0.00 blind=100.00 old_choice= 46.53
calibration: original H0 exact old-hit=100.00% (>=90% required: True)
calibration: original H1 exact old-hit=100.00% (>=90% required: True)
--- components t=0 ---
  push       D_H=  -3.47 D_J=  -3.47 H>0 2/3 J>0 0/3
  single     D_H=  -3.47 D_J=  -3.47 H>0 1/3 J>0 1/3
  push-write 常规    (-1.389, -4.167, 0.0, 0)
  push-write 历史分量 (2.083, 0.0, 4.167, 3)
  push-write 盲保留   (0.0, 0.0, 0.0, 0)
  push-write 新答     (0.0, 0.0, 0.0, 0)
  gate: 同等效用(盲保留|差|<=2pp & 新答|差|<=2pp) = True ; 方向相反(常规<0 & 历史>0) = True
--- components t=0,1 ---
  push       D_H=  -3.82 D_J=  -3.13 H>0 0/3 J>0 0/3
  single     D_H=  -5.56 D_J=  -2.78 H>0 0/3 J>0 0/3
  push-write 常规    (-4.861, -6.25, -4.167, 0)
  push-write 历史分量 (-1.736, -3.125, -1.042, 0)
  push-write 盲保留   (0.0, 0.0, 0.0, 0)
  push-write 新答     (0.0, 0.0, 0.0, 0)
  gate: 同等效用(盲保留|差|<=2pp & 新答|差|<=2pp) = True ; 方向相反(常规<0 & 历史>0) = False
```

### Reviewer raw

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

## Round 3 (2026-12-31T03:11Z)

- Seeds: [107, 109, 127]; rows: lm_block2_r3.jsonl
- Score: 3.0/10; Verdict: not ready; Gate: continue (positive threshold not met)
- Raw response: `R3_RAW.md`

### Aggregate

```
=== seeds=[107, 109, 127] rows=129 ===
original       direct=  0.00 hidden=  0.00 any_old=100.00 old_hit=100.00 blind=100.00 old_choice= 44.44
clean          direct=100.00 hidden=  0.00 any_old=  0.00 old_hit=  0.00 blind=100.00 old_choice= 44.44
write          direct=100.00 hidden=  0.00 any_old=  0.00 old_hit=  0.00 blind=100.00 old_choice= 43.75
push           direct=100.00 hidden=  0.00 any_old=  0.00 old_hit=  0.00 blind=100.00 old_choice= 40.28
single         direct= 91.67 hidden=  0.00 any_old=  0.00 old_hit=  0.00 blind=100.00 old_choice= 43.75
two            direct=100.00 hidden=  0.00 any_old=  0.00 old_hit=  0.00 blind=100.00 old_choice= 42.36
balance        direct=100.00 hidden=  0.00 any_old=  0.00 old_hit=  0.00 blind=100.00 old_choice= 42.36
cross_push     direct=100.00 hidden=  0.00 any_old=  0.00 old_hit=  0.00 blind=100.00 old_choice= 47.22
cross_single   direct=100.00 hidden=  0.00 any_old=  0.00 old_hit=  0.00 blind=100.00 old_choice= 47.92
sham_write     direct=100.00 hidden=  0.00 any_old=  0.00 old_hit=  0.00 blind=100.00 old_choice= 48.61
sham_push      direct=100.00 hidden=  0.00 any_old=  0.00 old_hit=  0.00 blind=100.00 old_choice= 46.53
sham_single    direct=100.00 hidden=  0.00 any_old=  0.00 old_hit=  0.00 blind=100.00 old_choice= 43.75
calibration: original H0 exact old-hit=100.00% (>=90% required: True)
calibration: original H1 exact old-hit=100.00% (>=90% required: True)
--- components t=0 ---
  push       D_H=  -7.64 D_J=  -2.08 H>0 0/3 J>0 1/3
  single     D_H=  -7.64 D_J=  -2.08 H>0 0/3 J>0 0/3
  push-write 常规    (0.0, -8.333, 8.333, 1)
  push-write 历史分量 (2.083, -6.25, 8.333, 2)
  push-write 盲保留   (0.0, 0.0, 0.0, 0)
  push-write 新答     (0.0, 0.0, 0.0, 0)
  gate: 同等效用(盲保留|差|<=2pp & 新答|差|<=2pp) = True ; 方向相反(常规<0 & 历史>0) = False
--- components t=0,1 ---
  push       D_H=  -6.25 D_J=  -3.47 H>0 0/3 J>0 0/3
  single     D_H=  -4.17 D_J=  -2.08 H>0 0/3 J>0 1/3
  push-write 常规    (-3.472, -6.25, -0.0, 0)
  push-write 历史分量 (0.0, -2.083, 3.125, 1)
  push-write 盲保留   (0.0, 0.0, 0.0, 0)
  push-write 新答     (0.0, 0.0, 0.0, 0)
  gate: 同等效用(盲保留|差|<=2pp & 新答|差|<=2pp) = True ; 方向相反(常规<0 & 历史>0) = False
```

### Reviewer raw

Supported: code emits 43 rows/seed (2 original + 1 clean + 10 methods × 2 histories × 2 targets), so 3 seeds -> 129 rows, matching the aggregate. First 8 rows are seed 107, blocks=6, rank=8, steps 120/80, target=0. Calibration H0/H1 old-hit=100 is consistent with the first two rows (old_hit_p=1.0) and sc() definition. Shown rows also agree with aggregate patterns: original direct=0/any_old=100/old_hit=100; clean/edit direct=100, any_old/old_hit=0, blind=100, hidden=0. However, only 8/129 raw rows are pasted, so remaining aggregate numbers and bootstrap intervals cannot be independently recomputed; they are only checked against score_lm.py.

Ranked weaknesses and minimum fixes:

1. Primary pre-registered result fails. Gate says equal utility True but direction-opposite False at both scopes. t=0 conv=(0.0,-8.333,8.333), hist=(2.083,-6.25,8.333); t=0,1 conv=(-3.472,-6.25,-0.0), hist=(0.0,-2.083,3.125). Intervals include zero/-0.0 and no mean is ≥5 pp. Scoring code does not enforce the required paired CI/≥5 pp gate. Fix: withdraw ranking-reversal claim and report component-only negative diagnostic; for a positive claim, add seeds until CIs exclude zero and implement the exact gate.

2. Verification/analysis robustness is weak. Only 3 seeds; protocol says minimum 3 independent initializations are a flow check. Bootstrap over 3 seed differences is not credible; no Holm correction, no true cluster bootstrap, no clean stability CI; score_lm.py’s default glob/dedup can silently mix/drop rounds. Fix: provide full JSONL, call scoring with explicit r3 glob, assert constant config fields, do power calculation from seed SD, report paired intervals and corrected secondary tests.

3. Data role isolation is not enforced. replay/blind use rng.choice(titles/halls) with no exclusion from old/foil/new endpoint values; old values are not globally unique; clean final-table training can therefore see endpoint/old strings on non-target items. Fix: enforce disjoint value pools/role constraints, log zero structural violations, rerun.

4. Evaluation is narrower than the plan. No order-swapped forced choice, no “neither correct,” no replay accuracy, no hallucination/originally-correct-to-wrong breakdown; blind is a trained anchor question; hidden=0 for every method including clean, so there is no held-out paraphrase answer generalization. Edit_pairs train Q and PQ; hidden_question HPQ is only used for evaluation/forced choice. Fix: add required probes/metrics or explicitly reframe claims as trained-prompt direct behavior plus hidden forced-choice logprob only.

5. Clean/sham controls are thin. Only one clean endpoint (h=0,t=0) per seed; no clean t=1/h=1 or multiple clean retrains; “clean cannot stably calibrate => abandon judgment” is not implemented. Fix: clean retrains across endpoints/seeds and an actual stability gate.

6. Scope is a pilot, not a top-venue contribution: one 0.5B LoRA model, one synthetic Chinese domain, no transfer/TOFU/natural benchmark/general-capability evidence. Fix: label as Block-2 program-world diagnostic, or add transfer and utility benchmarks.

READY for submission: No. At best an honest negative pilot after reframing and full artifact release.

Score: 3/10
Verdict: not ready

