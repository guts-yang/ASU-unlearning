Round-3 fixes verified:

1. Fail-closed terminal assertion: genuinely fixed at code level. finish() computes h9_unique_terminal over n ids, requires PASS/terminal pass on triples and non-PASS frozen codes on rejects; terminal conflict -> all raw_qa COEXIST_MODEL; h1_h9_pass false with triples -> VERIFY_UNDECIDED revokes all PASS triples/probes. PROBE_SHORT/ALLOC_DROPPED do not result in emitted PASS triples. Caveat: hard-check failures collapse to COEXIST_MODEL/VERIFY_UNDECIDED, not distinct per-check codes; PROTECT_CONFLICT/OVER_BUDGET remain unused, but no failed check routes to them.

2. CSP claim: genuinely fixed under the allowed “rename or implement” min fix. No solve_csp remains; consistency_filter explicitly says “NOT a CSP over schema value pools” with enumeration deferred; verify_triple says “consistency filter + rule-id proof replay.” H3 replay_proof is still real.

3. H7/H5 mostly fixed. H7 now has distinct canonical render_bytes records, params leak check, rendered-surface target-proposition check, and full-lexicon inverse parse. H5 has the explicit “construction identity; asserted, not empirical calibration” note and is gated in h1_h9_pass. H6 is not fixed: _select is exact only for <=12 edges; >12 uses greedy fallback while the docstring still claims “lexicographic max independent set”; no dense-edge test or frozen contract is pasted. Minimum fix: exact select for all allowed graphs, or rename the claim to exact<=12/greedy>12 and add a dense-edge regression test plus contract entry.

5. Raw rows fixed; all raw score arrays not fixed. The verbatim JSONL has 9 rows (3 seeds x 3 arms), all generations, and hpq_scores; summary/prereg false are arithmetically consistent, but the negative LM result is not kernel evidence. lm_verify.py still discards raw scores for q/pq/order_swap/neither and logs no label_contracts/config_sha identity beyond builder_sha256. Minimum fix: log a scores dict for all five views plus label_contracts/config_sha, then regenerate JSONL.

Scope/hash remains fixed. Kernel soundness is materially improved; remaining gaps are claim/logging honesty.

Score: 8/10
Verdict: almost