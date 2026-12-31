Verification against the pasted artifacts:

- Full 3B/v5 config logging is genuinely fixed: 9 raw rows = 3 seeds × oracle/main/lookup, each with base=3B, n_views=5, equal_examples=false, init/edit steps 200/150, lrs 2e-4/1e-4, rank=8, h1_h9_pass=true, per-seed builder/config SHAs, generations, raw_scores, label_contracts. Recomputation matches the summary: main hidden_S [0.3333, 0.5, 1.0] -> 61.11%; lookup [0, 0.1667, 0] -> 5.56%; seed-paired deltas [0.3333, 0.3333, 1.0] -> 55.55pp (pass string says 55.56pp; minor rounding drift). Code criterion is mean(main)>=0.5 and mean(delta)>=0.20 over common seeds, so PASS is arithmetically honest; oracle=100, neither_ok=94.44, order_swap_S=50.0 also match.

- It is not a deconfounded positive. equal_examples=false means main edit uses 5 distinct NEW views × 6 = 30 examples, lookup uses v1 × 6 = 6 (+anchors), while init uses 5 OLD views for both. View diversity remains confounded with edit-example count/effective batch. The only equal control is 0.5B_v5_equal (summary/config only; no raw equal rows pasted), where lookup 0->5.56 and delta 44.44->38.88 (38.89 in prose). "Does not explain the main-lookup gap" cannot be exported to 3B: no 3B_v5_equal, no 3B_v2. The pass claim logs equal_examples=false but does not disclose this confound.

- Seed-paired uncertainty is not delivered. Code does seed-keyed within-cell delta via arms[seed]/common, but PIVOT_SUMMARY still gives ordered arrays only; no explicit paired deltas, CI, or sign/test. With the deltas above, 95% t-CI ≈ [-0.40, 1.51] and one-sided sign p=0.125; the 20pp threshold is not statistically established. "First cell meeting both thresholds" also reads as search over 6 cells with no multiplicity adjustment.

- Softening is partial: "no necessary-and-sufficient claim" and v5>0 / v2=0 descriptive claims check out, but "capacity and view diversity interact" is only supported for the 0.5B/1.5B × v2/v5 2x2; no 3B_v2 exists.

Minimum fix: paste full 3B_v5_equal (ideally 3B_v2) under the same criterion, report seed-keyed paired deltas with CI/sign test, and state PASS as threshold-only under unequal edit examples unless the equal-control delta persists with lower bound >20pp; drop "interact" otherwise.

Score: 6/10
Verdict: almost