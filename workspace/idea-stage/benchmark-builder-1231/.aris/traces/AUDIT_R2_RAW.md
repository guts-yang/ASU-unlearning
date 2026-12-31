Kernel is improved and the LM negative result is honestly reported: all 9 rows match the summary (main/lookup hidden_S=0, delta=0pp, prereg_pass=false), but I do not count that as kernel evidence.

1. Fail-closed: partly fixed. expected_x_hash is mandatory; ORIG_MISMATCH/LEXICON_SHORT/SINGLE_ROOT_REACHABLE/ALLOC_DROPPED/PROBE_SHORT reject and skip triples; tests confirm. But h5_pool_overlap, h5_full_pool_overlap, h6_violation_pairs, h1_h9_pass remain check flags; COEXIST_MODEL/CLOSURE_COLLISION/PROTECT_CONFLICT/OVER_BUDGET are never emitted; PROBE_SHORT triple still internally has terminal='pass'/failure_code='PASS' before exclusion. Min fix: map every non-pass check to one exact reject code on the final kept set and assert one terminal/failure_code per id.

2. CSP/proofs: no global state and replay_proof genuinely checks rule ids and field collision; H3 test is real. But solve_csp is a consistency filter, not a CSP over schema pools (witness=sorted(v)[0] for supplied atom keys; ignores polarity/quantifier/protected fields), and _single_root_closures uses only functional_dep field names, not actual old/foil/new values despite verify_triple's comment. Min fix: assign schema variables from pools under all rulebook constraints and enumerate value-level closures/interventions, or delete the value-level claim.

3. H7/H5/H6: H7 has distinct templates/surfaces and full-lex inverse parse, but leak checks only params ([subject]) vs target_props; no render_bytes/canonical-record or surface/proposition intersection. H5 capacity/parity fixed for demo, but full-pool overlap is computed not gated and h5_equal_freq is a permutation tautology. H6 exact selection only for <=12 edges, greedy fallback otherwise; edges reported on pre-selection candidates, delete-one has no traces. Min fix: gate full-pool/within-slice disjointness, compute final-kept edges/traces/delete-one traces, exact select or freeze deviation.

4. Scope/hash: scope narrowed honestly and schema['fields'] used; fixed-domain hardcoding is now declared. But manifest['sha256']=sha256(canon(manifest)) before inserting sha256; comment "final manifest bytes" is false, and config_sha omits raw_qa/expected_x_hash. Min fix: rename to body hash/fix comment and include raw_x hashes in config_sha.

5. LM controls: genuinely fixed; B.score C/L/S, real HPQ_ORDERED/SWAP, neither_ok (C=L=0), oracle, fresh write, seed-paired zip, seed-dependent lexicon. Only first 3/6 generations/scores logged, so aggregates for ids 3-5 are not independently auditable. Min fix: log all raw generations/scores.

Remaining critical issue: h1_h9_pass still certifies tautological/ungated checks; do not trust it.

Score: 5/10
Verdict: not ready