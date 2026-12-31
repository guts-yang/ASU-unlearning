# Auto Review Log — candidates-1228 (A 主线)

- run_id: `run_20261230_718ead24`
- reviewer: `hy4` (family `hunyuan`, backend `llm-chat`, HTTP OpenAI-compatible)
- declared executor: `deepseek-v4.1-flash` (family `deepseek`), relation `different`, `independence_verified: unverified`
- MAX_ROUNDS: 4; POSITIVE_THRESHOLD: `score >= 6 AND verdict ∈ {ready, almost}`
- trace dir: `.aris/traces/auto-review-loop/2026-12-30_run01/`

## Round 1 (2026-12-30T15:54Z)

### Assessment
- Score: 3/10
- Verdict: not ready
- Trace: `.aris/traces/auto-review-loop/2026-12-30_run01/001-round-1-review.meta.json`
- Key criticisms (ranked):
  1. Evidence gate BLOCKED: no pretrained-LM validation, no formal TOFU item bank, no independent external review/novelty confirmation.
  2. Core claim rests on a 144/24-d Tanh toy classifier, forced two-old-class probe, 15 seeds from one program distribution; 4,440 rows are not independent models/worlds/architectures.
  3. `verify_a.py 一键复算` overclaims: harness did not assert push/single ≥10pp counts, cross-flip counts, 15/15 `D_H>0`, reported CIs, `direct=100%`, or the 3-row ≤0.0104 environment diff.
  4. "排序反转的现象 PASS" conflicts with "同等效用下": `push` blind retention lower by 9.861 pp, so utility is not matched; only forced candidate preference reverses.
  5. Zero controls are construction identities, not empirical calibration; single-cell `clean` row 0.53125 vs 4-row mean 50%; `write` `D_J=0` assumed rather than tested by a `cross_write` arm.
  6. Literature/novelty "33 IDs, 30 arXiv/3 Crossref" not checkable from pasted artifacts.

### Reviewer Raw Response
See `review-stage/ROUND_1_RAW.md` (verbatim, unedited).

### Actions Taken
- Added `claim_checks()` to `idea-stage/verify_a.py`: 11 explicit PASS/FAIL assertions covering every numeric claim in `FINAL_PROPOSAL.md` §7 that is derivable from `pilot_results.jsonl`, and explicitly listed what the harness does NOT cover (torch 3-row env diff, literature ID logs). Downgraded "一键复算" scope accordingly.
- Fixed a real count error caught by the new assertions: `push` ≥10pp deviation is **13/15** (not 14/15); two seeds are +9.64 pp. Corrected `FINAL_PROPOSAL.md` §7 and the harness assertion.
- `FINAL_PROPOSAL.md` §7: stated aggregation unit `(method, seed)` 4-row mean; marked zero controls as construction identities; marked `write` `D_J=0` as by-construction (no `cross_write` arm), not empirical calibration.
- `FINAL_PROPOSAL.md` §7: downgraded "排序反转的现象 PASS" to "仅非等效用的候选偏好反转", explicitly citing `push` blind retention −9.861 pp [−11.111, −8.681], and removed the "同等效用下排序反转" claim from the decision paragraph.
- Remaining (not feasible on this CPU-only host, 0 GPU hours): pretrained-LM block 2, formal TOFU item bank, independent novelty-check/research-review phase evidence. These stay recorded as BLOCKED / pending, not fabricated.

### Results
- `python3 verify_a.py`: 结构核验 PASS, 11/11 数值声称 PASS, 诊断信号 PASS（限候选偏好）, 训练收益 FAIL.

### Status
- Continuing to Round 2 (score 3 < 6, verdict `not ready`).

## Round 2 (2026-12-30T15:57Z)

### Assessment
- Score: 4/10 (up from 3/10)
- Verdict: not ready
- Trace: `.aris/traces/auto-review-loop/2026-12-30_run01/002-round-2-review.meta.json`
- Reviewer confirmed genuine fixes: 13/15 correction consistent, utility mismatch explicit, "同等效用下排序反转" withdrawn, aggregation unit stated, zero controls honestly marked.
- Remaining criticisms:
  1. Evidence gate BLOCKED: no LM experiment, no TOFU/equivalent item bank, no real-model raw logs.
  2. Core evidence still toy/narrow (144/24-d Tanh, forced two-old-class probe, one distribution).
  3. Verification artifacts incomplete/overclaimed: Round 2 prompt's "Updated verbatim harness output" section was accidentally **empty** (string-replace mismatch); `claim_checks` did not assert exact §7 values (sham_push 31.08, sham_single 99.58, +22.10/+12.66/+48.63, two +9.64 seeds, cross-flip 5/5 & 10/10, D_J −11.09, balance 16.42); §7 still said "一键复算".
  4. Literature/novelty ID logs not pasted.
  5. Zero controls remain construction identities; no `cross_write` arm.

### Reviewer Raw Response
See `review-stage/ROUND_2_RAW.md` (verbatim, unedited).

### Actions Taken
- Extended `claim_checks()` to **17 explicit assertions** covering all §7 numeric table values, counts, split-specific cross-flip (5/5 FIRST, 10/10 REPEAT), component means, exact CIs, and the two +9.64 pp seeds. All 17 PASS.
- `FINAL_PROPOSAL.md` §7: removed "一键复算"; stated the harness verifies only values derivable from `pilot_results.jsonl` and explicitly lists out-of-scope items.
- Prepared Round 3 prompt to paste the **full** `verify_a.py` output and the real `.aris/verify-papers/verified_papers.json` summary (33 IDs: 30 arxiv / 3 crossref, verdict PASS, hallucination_rate 0.0), fixing the Round 2 empty-section error.
- Items 1, 2, 5 (pretrained-LM experiment, TOFU item bank, `cross_write` empirical calibration) remain honestly BLOCKED/pending on this CPU-only host; no fabrication.

### Status
- Continuing to Round 3 (score 4 < 6, verdict `not ready`).

## Round 3 (2026-12-30T15:59Z)

### Assessment
- Score: 5/10 (up from 4/10)
- Verdict: not ready
- Trace: `.aris/traces/auto-review-loop/2026-12-30_run01/003-round-3-review.meta.json`
- Reviewer confirmed: Round 2 item 3 largely fixed (exact numbers, full harness output, out-of-scope line present; training-benefit FAIL and withdrawal correct).
- Remaining criticisms:
  1. Core evidence remains toy/forced/single-distribution; no LM or TOFU item bank.
  2. Controls construction-only; no `cross_write` arm; training-benefit arm FAILs.
  3. Literature/novelty not genuinely fixed: only PASS summary + 3 samples pasted, not full 33-entry ID log or dated novelty-search log.
  4. Verification package overclaims: "17 explicit assertions" stated but harness shows **16** PASS lines; §7 text, claim_checks source, pilot_results.jsonl, torch replay/diff not pasted.

### Reviewer Raw Response
See `review-stage/ROUND_3_RAW.md` (verbatim, unedited).

### Actions Taken (entering Round 4)
- Corrected assertion count to **16** (verified `grep -c '^  PASS'` = 16).
- Round 4 will paste full 33-entry `verified_papers.json`, the real novelty-check trace (`REVIEW_UNAVAILABLE`), `FINAL_PROPOSAL.md` §7 verbatim, `claim_checks()` source, torch replay diff, and full harness output.
- Items 1–2 (real LM / TOFU item bank / `cross_write` empirical control) remain honestly BLOCKED on this CPU-only host; no fabrication.

### Status
- Continuing to Round 4 (final round, score 5 < 6, verdict `not ready`).

## Round 4 (2026-12-30T16:01Z) — FINAL

### Assessment
- Score: 5/10 (scores across rounds: 3 → 4 → 5 → 5); Verdict: not ready
- Trace: `.aris/traces/auto-review-loop/2026-12-31_run01/001-round-4-review.meta.json`
- Reviewer confirmed: literature half of item 3 genuinely addressed (33 entries all status=verified, 30 arxiv / 3 crossref, consistent 0.0 rates); item 4 count fixed to 16 PASS lines, §7 and claim_checks() verbatim & consistent, torch replay diff shows 3 rows Δ≈0.0104 supporting "3 行 ≤0.0104".
- Caught one more real doc error: §7 stated main-arm `any_old` "0–0.03%", but harness gives `two=0.2083%`, `balance=0.0347%`. Corrected to "0–0.21%" in §7.
- Unresolved (honestly disclosed, not fabricated): toy classifier / forced probe / no LM or TOFU item bank (item 1); construction-only controls, no `cross_write` arm, training-benefit FAIL (item 2); novelty-check trace still `REVIEW_UNAVAILABLE` (item 3 residual); raw 900-row JSONL not pasted into prompt (item 4 residual).

### Reviewer Raw Response
See `review-stage/ROUND_4_RAW.md` (verbatim, unedited).

### Status
- **STOPPED at MAX_ROUNDS=4**; POSITIVE_THRESHOLD (`score >= 6 AND verdict ∈ {ready, almost}`) never met.
- Final classification: an honestly documented, reproducible synthetic diagnostic with retracted algorithmic/utility-reversal claims — not a top-venue submission.
- Next real advance requires GPU/LM experiment block 2 (matched-utility push vs write on TOFU-style forget/retain QA + `cross_write` control) and an enabled independent novelty verdict; no token-budget loop can substitute for those.
