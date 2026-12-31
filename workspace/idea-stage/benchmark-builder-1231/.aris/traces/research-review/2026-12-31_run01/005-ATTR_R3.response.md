Adversarial check: the de-claiming/honest bound is largely correct. The IDEA snippet has a neutral title; no §2 independent-blind-read/盲控集 claim appears. Code `p3_blind_independence` explicitly says “NOT independent — template-bound rule verifier.” The JSON summary/boundary state P1/P2 failed on 3B LM, no instruction trace, no H/J LM separation, negative boundary not contribution; P3 is a template-bound rule verifier + controls, not an independent blind verifier; C1 is only fail-closed constructor + complementary template-bound diagnostic, not certified benchmark.

Code-level fixes are visible: `false_pass` now uses `gold0` with comment `0/120` and returns `gold0_n`; `p3_control_pass` includes `crosstalk_reject` and `lexical_reg_false_accept`; `builder_h1_h9_pass` is returned from `checks['h1_h9_pass']`.

But cannot cleanly confirm all four fixes are consistently present across artifacts: `honest_summary` still states “false_accept 0/96”, contradicting the required 0/120 fix. H1-H9 is recorded, but the raw tail shows no explicit assert/value or `p3_control_pass` enforcement. These do not restore an overclaim, but they are remaining consistency/verification gaps; fix stale 0/96 and expose/assert H1-H9 before ready.

Score: 9/10
Verdict: almost