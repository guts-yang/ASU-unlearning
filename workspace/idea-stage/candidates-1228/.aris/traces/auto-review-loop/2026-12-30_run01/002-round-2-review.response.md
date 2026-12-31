Reassessment: improved honesty and local verification, but still not top-venue ready.

Genuine fixes: the 13/15 push >=10pp correction is consistent between §7 and claim_checks (15/13/15). The utility mismatch is now explicit (-9.861pp blind retention), and "同等效用下排序反转" is withdrawn in the decision paragraph; this resolves the Round 1 contradiction. The aggregation unit is clearly stated. Zero controls and write D_J=0 are honestly marked construction identities, not empirical calibration.

Remaining critical weaknesses, ranked:

1. Evidence gate remains BLOCKED. No LM experiment, no TOFU/equivalent item bank, no real-model raw logs are pasted. Section 7 only describes the toy CPU protocol and says the small-LM check is "下一步".
Minimum fix: run and paste experiment block 2 on a frozen small-LM/TOFU-style item bank, with raw outputs, item counts, seeds, checkpoint/matching protocol, and the pre-named push-write comparison.

2. Core evidence is still toy and narrow: 144/24-d Tanh classifier, two 16-class heads, one constructed distribution, forced two-old-class probe. Narrowing the claim to "candidate preference readout" is honest but sidesteps external validity.
Minimum fix: replace or supplement with at least one realistic LM/unlearning experiment and a non-forced/generative or multi-distribution readout; otherwise label the whole paper as a synthetic diagnostic study with no top-venue empirical claim.

3. Verification artifacts are incomplete and still overclaimed. The "Updated verbatim harness output (tail -16)" section is empty; no PASS lines are shown. pilot_results.jsonl, full verify_a.py, diff logs, and env-tolerance logs are not pasted, so numeric PASS cannot be independently checked. The claim of "11 explicit PASS/FAIL assertions for every §7 numeric claim derivable from pilot_results.jsonl" is false: claim_checks asserts thresholds/counts/some CIs but not exact values such as sham_push=31.08, sham_single=99.58, write/push/single +22.10/+12.66/+48.63, the two +9.64 seeds, cross-flip 5/5 and 10/10, push D_J=-11.09, single D_H/D_J, balance 16.42, etc. The cross-flip check asserts only >=12 over ALL, despite its "10/10 追加" name. §7 says "一键复算", while main says env tolerance/literature logs are out of scope.
Minimum fix: paste actual full verify output plus pilot diff/env logs; either extend checks to cover all §7 numeric table values/splits or downgrade wording to "checks selected thresholds and key CIs".

4. Literature/novelty ID logs are still absent. The script explicitly excludes "33 条 / 30 arXiv / 3 Crossref" verification.
Minimum fix: paste the literature/novelty ID logs and a concise related-work differentiation.

5. Empirical controls remain construction-only: zero controls are identities; write D_J=0 has no no-J symmetric/cross_write arm. This is disclosed, but still sidesteps empirical calibration.
Minimum fix: add the no-J symmetric control or keep all component claims strictly diagnostic.

Ready for submission? No; at best a clearer, honestly scoped pilot.

Score: 4/10
Verdict: not ready