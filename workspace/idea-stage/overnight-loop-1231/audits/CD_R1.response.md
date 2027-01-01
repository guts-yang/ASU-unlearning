Score: 7/10. Verdict: almost (Loop D only; Loop C not scored).

The preregistered fix is clean for the narrow parser claim: +2 controls/+2 downstream parse recoveries, zero verdict changes, unchanged exact_match/rejection/false-accept, and remaining abstentions confined to score_S=0. That supports “parser bug is not the dominant abstention source.” It does not yet prove the causal label “mainly reasoning-budget exhaustion”; no truncation/finish-reason/token-limit evidence is reported, and 27/96 downstream abstentions remain.

Strongest overclaim to avoid: full-coverage judge equivalence—i.e., treating zero verdict changes among parsed cases as proof that the 27 abstentions are benign budget exhaustion and would agree under coverage.

Concrete next fix: instrument the 27 abstentions with finish_reason/max-token/truncation flags, then rerun those exact samples with a larger reasoning budget (or forced final-verdict pass) and report new coverage, verdict changes, and CP-bounded false-accept on the newly covered cases.
