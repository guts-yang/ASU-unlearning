Against the pasted artifacts, the R1 engineering fixes are mostly real, but with caveats.

1) The 2x2 controls exist in PIVOT_SUMMARY: 0.5B/1.5B × v2/v5, same seeds and reported 200/150 steps, rank8. The first row of the four 2x2 files shows init_steps=200, edit_steps=150, init_lr=2e-4, edit_lr=1e-4, rank=8, h1_h9_pass=true, oracle hidden_S=1.0, and identical builder/config SHAs for seed17. The code’s row schema also logs these fields for every row, so R1(b) is fixed for the four 2x2 cells. Caveats: code defaults are still 120/80, so 200/150 depends on unshown CLI overrides; only first/oracle rows are pasted, so main/lookup seed values cannot be recomputed from raw rows here; the extra 3B_v5 first row omits steps/lr/rank entirely and cannot serve as the clean 3B pass/fail test requested in R1.

Seed-join is fixed in code for the within-cell prereg contrast: arms are keyed by seed, common=sorted intersection, and mh/lh/delta are indexed by common seed. However, PIVOT_SUMMARY still reports ordered main_hidden_by_seed arrays, not explicit seed-keyed paired deltas or paired cross-cell uncertainty.

2) The attribution is overclaimed. The table supports only: at both capacities, v2 main=lookup=0; v5 main>lookup=0, with means 44.44% and 22.22%; capacity alone at v2 gives 0, while at v5 the larger model has a lower mean. “Necessary and sufficient” is too strong for a 3-seed 2x2 with 18 probes/cell and no CI/significance. More importantly, n_views changes both paraphrase diversity and training-set size/effective batch: init and main edit use 2×6 versus 5×6 examples, while lookup edit uses only v1. Thus view diversity is confounded with number of edit examples/gradient signal. The 44.44→22.22 capacity drop is an interaction, so “capacity not the driver” is not established.

3) prereg_pass=false is honest. Code criterion is mean(main hidden)>=0.5 and mean(delta)>=0.20; best 0.5B_v5 has (0.667+0.333+0.333)/3=44.44%, delta met, absolute not met. Summary states this correctly and avoids a superiority claim.

Minimum fix: soften attribution to descriptive within-grid effects, add equal-token/equal-example controls and seed-paired uncertainty; for pass/fail, run a full pre-registered 3B/v5 with main/lookup rows and config fields, unchanged criterion.

Score: 7/10
Verdict: almost