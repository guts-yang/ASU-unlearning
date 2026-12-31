Decision: REVISE.

Verified grounded pieces: the build() signature, replay/checklist determinism, R3 disjointness defect, and hidden=0 are in the artifacts. But top-tier readiness fails on overclaiming and unverifiable gates.

Top critical weaknesses, ranked; minimum pre-code fix each:

1. Overclaim: "B0–B9/A1/B7/B8 all hard gates." Verbatim 1226 includes B4 frozen language judge/independent extractor, B5 independent-verifier calibrated min score, B8 400-item coverage, ≥16/20 authors, ≥30 narrative items, TOFU/3-candidate口径. H1–H9/A1 finite 2-field package omit these. "B2 dependency closure", "A1.3", "1228 four-cell identifiability algebra", and full B0–B9 are not in pasted prior lines. Fix: exact gate-in/out matrix with line IDs; scope as "finite-domain subset"; explicitly defer omitted gates and unsupported citations.

2. Hidden assumption: template/natural-language outputs are fully machine-verifiable by a standard-library solver, with no independent extractor or judge; 1226 B4 requires blind independent verification. Fix: freeze formal output grammar, canonical parser, proof object, and independent verifier; otherwise restrict to structured records and remove "成文反解/frozen judge" claims.

3. Several acceptance gates are unverifiable or contradictory. H1 "x_hash equals input逐条", H4 "independent root", H6 "delete-one reasoning violation", H7 "text/proposition zero overlap + reverse-equivalence", H8 byte equality lack canonical serialization, normalization, proposition representation, proof certificate, sorted JSON/hash-randomization policy, and failure-code taxonomy. A6 makes shared "exclusive" values conflict edges, contradicting cf-assignment's "cannot use shared values to fake conflicts" and A2/H5 no-reuse. Fix: freeze canonical serialization, proof/rule format, overlap metric, failure codes, and rule-replay-only edge definition.

4. Capacity/feasibility unproved. A2 says each value appears at most once; A3/1228 need equal-frequency H0/H1, paired foils, 12+12+12 per question, four-cell arms, optional 400/4,000 items. No lexicon-size lemma, solver complexity, or runtime bound. Fix: prove value-count lower bound, specify finite-domain solver, complexity/runtime ceiling, and scale target.

5. "hidden no longer structurally 0" is not falsifiable. 1228 lists hidden=0 plus narrow eval, weak clean/sham, single 0.5B pilot, no order-swap/neither controls; it does not prove probe/training-view mixing as cause. Fix: pre-register metric, threshold, seeds, oracle/lookup baseline, controls, and structural-vs-model-failure criterion.

6. Novelty is thin. Conflict graph, lexicographic selection, disjoint pools, and manifest are direct repairs/implementation of existing specs; "Hy4 score ≥6" is not scientific validation. Fix: state a new algorithmic theorem/resource, baselines/ablations, and externally reproducible evaluation before coding.

Score: 4/10
Verdict: not ready