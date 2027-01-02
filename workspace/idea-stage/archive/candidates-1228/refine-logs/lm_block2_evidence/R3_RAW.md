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