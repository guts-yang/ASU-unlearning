# Certifiable Construction and Confirmatory Failure in Whole-Answer Counterfactual Unlearning Benchmarks

**Draft (honest benchmark / replication case)** — all results are finite-domain synthetic; no positive-method or causal claim is made.

## Abstract

When an LLM unlearning benchmark specifies a *new answer* to a *fixed original question*, we argue as design discipline that two requirements should precede any method comparison: the constructed target should be logically feasible (no contradictory or mutually entailing targets in one batch), and any behavioral effect should survive preregistered confirmation rather than small-sample discovery. We make three contributions within a controlled finite-domain synthetic world. First, we implement a deterministic, fail-closed constructor for the whole-answer counterfactual specification (the executable subset of a prior B0–B9 proposal): nine machine-checkable hard gates, rule-id proof replay, globally disjoint role value pools, strictly held-out probes, and canonical SHA-256 determinism, verified by 13 unit/regression tests and exact replay. Second, we define an operational probe and scoring contract—`oracle`, `direct`, `pq`, `hidden`, `order-swap`, `neither-correct` with strict coverage/residual/strict-hit (C/L/S)—that checks probe *answerability and conservative scoring* rather than asserting semantic generalization. Third, we report a complete discovery-to-confirmation case: on one 3B / 5-view / equal-example configuration, three discovery seeds show 61.11% strict held-out hit (delta 44.44pp over a single-view lookup arm), but a preregistered expansion to nine seeds (including the discovery three) drops to 33.33% (delta 25.93pp, 95% CI [−2.1, 53.9], sign 6/9, p=0.254), failing the preregistered endpoint. We retract any positive behavioral claim; within this finite-domain case, the record motivates fail-closed construction with hash traceability and discovery/confirmation separation, and we delineate the natural-language, statistical-power, and independent-review steps needed for a broader claim.

## 1 Introduction

Large language models memorize sensitive or copyrighted facts; post-hoc unlearning seeks to remove such knowledge without degrading utility. Standard benchmarks (TOFU, MUSE) measure how closely post-update behavior approaches a "never taught" state along memorization, privacy, and utility axes. A growing variant *specifies a concrete new answer* to a fixed question (AltPO, LOKA, NSRU), turning unlearning into a directed redirection with a verifiable target.

This setting exposes two problems that precede algorithm design. **(i) Construction feasibility.** Given fixed question premises, independently rewriting answers can produce logically impossible target sets. In the repository's TOFU `forget10.jsonl`, items 3–5 ask about a father's occupation, both parents' occupations, and the influence of the father's civil-engineering background; the second answer entails the first, and the third locks the father's occupation in the question premise, so independent random rewrites of all three can be mutually inconsistent under fixed questions. **(ii) Behavioral validity.** Even when a model hits a specified new answer on the original question, it may be performing exact question-string lookup rather than generalizing the updated fact to held-out phrasings; and a small number of seeds can dramatically overstate an apparent benefit.

We address both with an executable artifact and a confirmatory case study, and we deliberately stop short of claiming a new unlearning method:

- **C1 (fail-closed finite-domain constructor + template-bound control diagnostic).** An executable `build(raw_qa, protected_qa, schema, rulebook, seed) → (triples, checks, probes, rejects, manifest)` implementing the finite structured subset of a prior B0–B9 specification, with nine machine-checkable gates H1–H9, rule-id proof replay, globally disjoint role value pools, held-out probe isolation, and canonical SHA-256 determinism (13/13 unit tests; exact replay across seeds). A complementary *template-bound* rule verifier with a 144-item six-class control set (parsing produced answers via a surface grammar independent of `score()`) yields 0/120 false accepts, 100% old-core recall, 100% cross-talk rejection and 100% synonym recall, and reproduces unstemmed LCS-F1 falsely accepting 24/24 single-core regressions at ≥0.80. Because the parser and control templates are co-authored, this is explicitly **not** an independent blind verifier or a certified benchmark.
- **C2 (operational held-out probe & scoring contract).** A probe family (`oracle`, `direct`, `pq`, `hidden`, `order-swap`, `neither-correct`) with strict `score()` returning new-core coverage C, old-core residual L, and strict hit S, used to check probe answerability, conservative scoring, and absence of old-core leakage—not to assert semantic generalization.
- **C3 (a preregistered confirmation-failure case).** A complete discovery-to-confirmation record on one synthetic configuration showing that a seemingly strong held-out effect collapses under preregistered seed expansion, with the full arithmetic and retraction audited independently (8/10 decision-honesty audit).

## 2 Task Definition and Constructor

**Interface.** Inputs: `raw_qa` with fixed question X, original answer, subject, source id, and a caller-frozen `expected_x_hash`; `protected_qa`; `schema` declaring fields and role value pools; `rulebook` with `unique_field`, `functional_dep`, `mutex`, `entail` rules; `seed`. Outputs: `triples, checks, probes, rejects, manifest`.

**Role pools (capacity lemma).** Five role pools—`oldfoil`, `new_t0`, `new_t1`, `replay`, `blind`—are pairwise disjoint; total distinct values ≥ 10n for n items. `oldfoil` supplies two equal-frequency swapped matchings (H0 and H1). Values use fixed-width, suffix-separated, substring-free codes so full-lexicon inverse parsing is unambiguous.

**Hard gates H1–H9 (fail-closed).** H1 fixed X bytes (against caller-frozen hash, non-tautological); H2 old and new worlds each consistent; H3 every old core UNSAT with the new core with a replayable `proof=[rule_id,...]`; H4 single-root dependency closure never reaches the full answer (≥2 independent roots); H5 role-pool disjointness (full pools, plus equal-frequency swap as a declared construction identity); H6 zero rulebook-replayed conflict pairs in the selected set with delete-one traces (exact max independent set for ≤12 edges, documented greedy fallback otherwise); H7 held-out probe disjoint from training views in template ID, canonical record, and normalized surface, with non-self full-lexicon inverse parse; H8 canonical-serialized SHA-256 determinism; H9 exactly one terminal state and exact failure code per input id. A final fail-closed assertion in `finish()` revokes all PASS triples on any terminal conflict or hard-gate failure with an exact frozen code.

**Scope boundary.** This is the finite structured subset: A1.3/B4 free-text reverse extraction and frozen language judge, B5 independent-verifier min-score calibration, B9 natural-question 400-item/author strata coverage, and full C/D/E scoring are explicitly deferred. `consistency_filter` checks constraints among caller-supplied atoms and is explicitly *not* a CSP over schema value pools (enumeration deferred). No "certified benchmark" claim is made while an independent blind validator is absent.

## 3 Operational Probe and Scoring Contract

For each item we render distinct training surface views `v1..v5` and a strictly held-out view `HPQ` (never in any training pair). Arms:
- `oracle`: exact new-answer text on every view (upper bound on answerability);
- `lookup`: trains on `v1` only, with `--equal-examples` repeating `v1` to match `main` edit-example count when enabled;
- `main`: trains on `view_keys[:n_views]` distinct paraphrases.

Evaluation uses `score(prompt_id, generated_text, label_contract)` over the full value lexicon: C = fraction of required new-core atoms asserted, L = whether any forbidden old-core atom is asserted, S = 1 iff C=1 and L=0. Additional controls: `order-swap` (hall-first generation instruction), `neither-correct` (model must not assert new or old cores). This contract establishes *probe answerability, conservative scoring, and old-core non-residual*, not that `hidden` measures semantic generalization.

## 4 Experiments

**Setup.** Qwen2.5-Instruct (0.5B / 1.5B / 3B) with hand-rolled rank-8 LoRA on attention q/v, fp16 base + fp32 LoRA master weights, GPU0 (`CUDA_VISIBLE_DEVICES=0`), `blocks=6` (12 target items/seed), init/edit = 200/150 steps, lr = 2e-4 / 1e-4, fixed seeds.

### 4.1 Constructor verification (CPU)
13/13 unit/regression tests pass; 3 seeds all `h1_h9_pass=true` and `h9_unique_terminal=true`; zero violations, zero value reuse, exact replay SHA-256.

### 4.2 Prerequisite negative result (0.5B, 9 seeds, 3 Hy4 audit rounds, 3/10 ×3)
With calibrated setup (both old histories exact old-hit 100%, clean direct 100%, matched utility), the `push` vs `write` ranking-reversal claim had confidence intervals crossing zero and `hidden=0` for all arms; the behavioral claim was retracted (I retained at 4/5, E raised 2→3).

### 4.3 Exploratory structural grid (0.5B/1.5B/3B × 2/5 views ± equal-examples; 4 Hy4 rounds 6→7→6→7 almost)
Held-out HPQ and criterion fixed; base and number of training views varied.

| Cell | main hidden_S (%) | lookup (%) | paired delta (pp) |
|---|---:|---:|---:|
| 0.5B×v2 / 1.5B×v2 / 3B×v2 | 0.0 | 0.0 | 0.0 |
| 0.5B×v5 / 0.5B×v5 equal | 44.44 | 0.0 / 5.56 | 44.44 / 38.89 |
| 1.5B×v5 | 22.22 | 0.0 | 22.22 |
| 3B×v5 / 3B×v5 equal | 61.11 | 5.56 / 16.67 | 55.55 / 44.44 |

### 4.4 Preregistered confirmatory experiment (9 seeds, GPU0)
Frozen before running (`CONFIRM_PREREG.md`): `3B×v5×equal-examples`, 9 seeds `[17,23,41,59,83,101,107,109,127]`; primary endpoint `mean(main hidden_S)≥50%` and `mean(paired delta)≥20pp`, with CI lower >0 and sign ≥7/9 as preregistered auxiliary criteria; permutation test mentioned but alpha/multiplicity not fixed (reference only).

- `main hidden_S = 33.33%` (discovery seeds 17/23/41: 61.11%; new six seeds: 19.44%)
- `lookup = 7.41%`; `delta = 25.93pp`, seed-paired 95% t-CI `[−2.1, 53.9]`
- sign 6/9 (one-sided p=0.254); paired permutation one-sided p=0.039 (reference)
- auxiliary: `hidden_L=0`, `neither_ok=94.44%`, `oracle=100%`, `order_swap=24.07%`
- **Decision:** primary endpoint and both auxiliary criteria fail; the positive behavioral claim is retracted. Discovery seeds are reused in confirmation, so 61.11→33.33 mixes winner's curse with data reuse and is not an independent replication. A Hy4 decision audit (8/10) verified all arithmetic and the honesty of the retraction.

### 4.5 H/J attribution transfer to a real LM (negative boundary)
We attempted to upgrade the CPU-classifier H/J component decomposition to Qwen2.5-3B (rank-8 LoRA, 3 seeds, H0/H1 × J∈{H,¬H} plus sham arms, forced choice on the edit prompt family). Neither P1 (deletion-instruction trace: `sham_single` negative-J selection >70%) nor P2 (single-arm |D_J|>|D_H| with consistent sign) held: `sham_single` J-selection was 50.0% (no instruction trace), `single` D_H/D_J were near zero and sign-inconsistent, and `cross_push`/`cross_single` J-selection was 5.56%/8.33% (the negative J is suppressed rather than leaving a preference trace). We therefore **do not claim** LM-level instruction trace or H/J component separation; the H/J decomposition remains specific to the CPU classifier, and its non-transfer is reported as a negative boundary rather than a positive contribution (Hy4 attribution audits 6→7→9/10 almost).

## 5 Analysis and Threats to Validity

1. **Construction vs behavior are distinct results.** H1–H9 and the verified hash chain establish constructor correctness within the finite domain; they do not establish LM behavior.
2. **The probe contract measures answerability, not semantics.** `oracle=100%`, `hidden_L=0`, `neither_ok=94.44%` rule out unanswerable probes and gross scoring leakage, but do not establish that `hidden` reflects semantic generalization; view count co-varies with paraphrase diversity and init/edit view volume.
3. **Small-sample overestimation.** The exploratory 3-seed effect (61.11%) did not survive preregistered expansion (33.33%, CI crossing zero, sign p=0.254); the exploratory 8-cell grid has no multiplicity control. No causal or significance claim is made.
4. **External validity.** All experiments use one finite-domain synthetic Chinese world, one model family, 12 items/seed, and 6 held-out probes/seed; natural-question coverage (B9), an independently authored blind validator (B4; our rule verifier is template-bound), and independent novelty/review receipts remain absent (`REVIEW_UNAVAILABLE`).

## 6 Conclusion

For response-specified whole-answer unlearning, benchmark construction can be made deterministic, fail-closed, and hash-traceable in a finite structured domain; however, an apparently strong held-out generalization effect from training-view diversity failed preregistered confirmation in our single synthetic configuration. We specify the constructor, the operational probe/scoring contract, the exploratory-to-confirmatory record, and all Hy4 cross-family audit traces (including the confirmatory decision audit, verdict not ready) as an honest benchmark and replication-discipline contribution, and we specify the powered fresh-seed ablation, natural-question pilot with blind validator, and independent external review required before any broader claim.

## Appendix A — Artifacts and Verified Hash Chain

All artifacts are in the accompanying `benchmark-builder-1231/` directory:
- Constructor, tests, and control diagnostic: `idea-stage/builder.py`, `idea-stage/test_builder.py` (13/13 passing), 3-seed H1–H9 checks; `idea-stage/blind_verifier.py` (144 six-class controls) and `refine-logs/ATTRIBUTION_RESULT.json`, `ATTRIBUTION_IDEA.md`; TOFU `forget10.jsonl` items 3–5 verbatim (repository `workspace/tofu/forget10.jsonl`).
- Experimental scripts and raw outputs: `idea-stage/lm_verify.py`, `idea-stage/lm_verify_pivot.py`, `idea-stage/results/*.jsonl` (including the 27-line confirmatory file `lm_verify_pivot_3B_v5_equal_confirm.jsonl`), `lm_block2_evidence/` (`AGGREGATE_9SEEDS.txt`, `pilot_results_lm.jsonl`), `refine-logs/EXPERIMENT_SUMMARY.json`, `PIVOT_SUMMARY.json`, `CONFIRM_RESULT.json`.
- **Verified hash chain** (`build()` → scored row), checked on confirmatory `main`, seed 17:
  - `build()` `manifest.sha256` = `a3d733a95f529bce735456bd5aecf59b644c478bb5c676dd235322cbf916babe`
  - row `builder_sha256` = same (match: true); row `config_sha` = `85d30da9e3de878e650bbbbe8fb8e89ea7e3fdee651b43885f2473e5c729d254` = `manifest.config_sha` (match: true).
  - The row carries `generations` (all 5 views), `raw_scores` (C/L/S/found for each view), `label_contracts`, and aggregate `direct_S=1.0`, `pq_S=1.0`, `hidden_S=0.3333`, `hidden_C=0.5`, `hidden_L=0.0`, `order_swap_S=0.5`, `neither_ok=1.0`; e.g. `raw_scores.hpq[0] = {C:0.5, L:0.0, S:0.0, found:["乙台谷曲"], prompt_id:"q000"}`.
- All Hy4 verbatim audits and `save_trace.sh` receipts: `.aris/traces/IDEA_REVIEW*`, `AUDIT_R1..4_RAW.md`, `PIVOT_R1..4_RAW.md`, `CONFIRM_AUDIT_RAW.md`, `STORY_AUDIT_RAW.md`, `STORY_R2_RAW.md`, `PAPER_AUDIT_RAW.md`, and `.aris/traces/auto-review-loop/2026-12-31_run01/`, `.aris/traces/research-review/2026-12-31_run01/`.

## Appendix B — Preregistration Reconciliation
`refine-logs/CONFIRM_PREREG.md` was written before the confirmatory run and freezes base/views/equal-examples/steps/lr/rank, the 9-seed list, the held-out HPQ probe, and the criteria: endpoint (1) `mean(main hidden_S)≥50%` and `mean(paired delta)≥20pp` is the primary endpoint; (2) paired 95% CI lower >0 and (3) sign consistency ≥7/9 are preregistered auxiliary criteria. The permutation test is mentioned in criterion (3) but its alpha, test choice, and multiplicity handling were **not** fixed; accordingly §4.4 reports permutation p=0.039 as reference only, not as a rescue of the failed primary endpoint. All three criteria fail, so the retraction follows the frozen decision rule. Before submission, a timestamped, SHA-256-hashed preregistration artifact must be issued to replace the current textual version; this is a documented pre-submission TODO, not a retroactive reconstruction.

## Appendix C — Audit Verdicts (honest ledger)
Idea audits: 4/10 → 7/10 (almost). Constructor+experiment audits: 3→5→6→8 (almost). Pivot audits: 6→7→6→7 (almost). Confirmatory decision audit: 8/10, verdict **not ready** (arithmetic and retraction verified honest). Story logic audit: 4/10 → 7/10 (almost). Paper draft audit: 7/10 (almost), requiring the full appendix artifacts and B3 prereg cleanup above. No Hy4 audit has awarded `ready`; independent novelty/review remains `REVIEW_UNAVAILABLE`.

## Appendix D — Follow-up overnight loop (2027-01-01, `overnight-loop-1231`)

We retracted the positive view-diversity claim in §4.4 and did not revive it. A fresh preregistered overnight loop (`workspace/idea-stage/overnight-loop-1231/`) addressed two open gaps with 12 new seeds disjoint from all prior seeds (4 discovery, 8 strictly separated confirmation):

- **Confound-isolated ablation.** Prior `v2→v5` changed paraphrase diversity *and* total init/edit view volume; `--equal-examples` equalized only edit. The new script fixes both init and edit at `6 items × 5 views + 6 anchors = 36` pairs and varies only the number of distinct paraphrase templates (2 vs 5). On the 8 confirmation seeds, `3B` gives a paired `main` delta of `+33.33pp` (95% CI `[15.09, 51.58]`, sign 7/8, exact permutation p=0.0078; `lookup` control `+2.08pp`, CI `[−2.84, 7.01]`), passing the preregistered criteria but **not** the stricter post-audit H0: δ≤20pp test (p=0.0664). `0.5B` gives `+50.00pp` but sign 6/8 fails the preregistered sign criterion and its `lookup` control is `+29.17pp`, so no cross-scale confirmation is claimed. Template identity and repeats-per-template remain a residual confound.
- **Discovery inflation did not replicate.** Discovery-4 minus confirm-8 on `main hidden_S(v5)` was `−27.08pp` (3B) and `+8.33pp` (0.5B), so the §4.4 inflation observation is not elevated to a general methodological law.
- **Independent LLM blind verifier.** An independently authored `hy4` judge seeing only produced text and new/old core lists (no gold, class, lexicon, `score()`, or P3 grammar) passed the 144-item six-class control set (0/120 false accepts, Clopper–Pearson 95% upper 0.0247; recall/rejection 1.0). On 96 confirm-seed held-out generations it matched `score()` exactly, but 29/96 were fail-closed abstentions concentrated on `score_S=0` cases, so equivalence is conditional, not full coverage. We also found an ID-collision defect in upstream `blind_verifier.build_control_set` (144 distinct texts, 24 unique IDs), fixed in the new script without altering upstream files.
- **Audit ledger.** Hy4 R1 5/10 almost → R2 `REVIEW_UNAVAILABLE` (empty content) → FINAL 6/10 almost for the narrow 3B ablation only; artifacts and exact boundaries in `overnight-loop-1231/RESULTS_AND_BOUNDARIES.md`.
