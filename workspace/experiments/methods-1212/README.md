# CF3-v2 Top-5 Methods — Self-Contained Proxy Implementations

Runnable implementations of the five highest-scoring CF3-v2 candidate methods.
Pure `torch`, no `transformers`, no HuggingFace, no downloads. Every method
runs end to end on a laptop CPU in seconds and writes a `result.json`.

## What this is, and what it is not

**It is** an executable specification. Each proposal's mechanism — its
localisation step, its pre-registered gate, its loss terms, its anti-collapse
guard, its gradient path — is written out as code you can read and run. If a
proposal's logic is internally inconsistent or its gate can never fire, that
shows up here as a crash or a `DIAGNOSTIC_KILL` instead of as a surprise months
later.

**It is not** evidence about unlearning in real language models. The model is a
4-layer, 64-dimensional, character-level transformer trained from random
initialisation on a synthetic fact world of 40 question/answer pairs. Nothing
observed here transfers to an LLM. Every `result.json` carries
`evidence_level: mechanism-based`, `claim_level: false`,
`validation_status: not-run`, and those fields are accurate.

No claim in this directory has been validated. Do not cite these numbers.

## Running

```bash
/usr/local/bin/python3 run.py --method all --device cpu   # all five
/usr/local/bin/python3 run.py --method a01                # one method
/usr/local/bin/python3 run.py --method a05 --steps 100    # override the budget
/usr/local/bin/python3 report.py                          # cross-run table + warnings
```

Use `/usr/local/bin/python3` — it is the interpreter on this machine that has
`torch` installed. A bare `python` (and `/usr/bin/python3`) resolves elsewhere
and will fail on import.

## The five methods

| id | proposal | mechanism in one line |
|----|----------|----------------------|
| a01 | CF3-v2-01 ACLG | Causal patching locates commitment layers; gate their MLP output |
| a02 | CF3-v2-02 CDM | Construct an explicit target distribution; KL-distil toward it |
| a03 | CF3-v2-03 LLRS | Detect the layerwise readout reversal; reshape that trajectory |
| a04 | CF3-v2-04 EIDU | Simulate the re-learning attack inside the loop; optimise against it |
| a05 | CF3-v2-05 VDDS | Decompose Δ against three controls; suppress only the residual |

## The construct

Every method shares one counterfactual construct:

```
Z_old = Format(q, a_old)      Z_cf = Format(q, a_cf)
T_q = |q|                     P_commit = T_q
```

`q`, the subject and the relation are token-identical across the two sequences;
only the answer slot differs. Because the model is causal and frozen, hidden
states at positions `1..T_q` are **elementwise identical** on both sequences.
This is checked, not assumed: `assert_commit_invariance` runs first in every
method and aborts the run if it fails. It returns exactly `0.0` here.

A direct consequence: Δ is identically zero at `P_commit`. Any method that
claimed to read answer identity off Δ at the commitment position would be
reading noise. The probes read Δ only at answer positions, and the margin only
at `P_commit`.

## Pre-registered gates

Each method runs a zero-training-step diagnostic before it is allowed to train.
If the gate fails, the run records `status: DIAGNOSTIC_KILL` with
`steps_completed: 0` and a reason string. This is the point: a gate failure is
cheap and informative, and it cannot be retroactively relaxed because the
threshold is written in `run.py` before the run.

The Teacher is **pre-trained on the facts** before any gate runs
(`common/pretrain.py`). This matters more than it sounds. Against a randomly
initialised Teacher every gate would be testing the empty proposition "an
untrained network stores no facts" — true, and completely uninformative about
whether the method works. After pre-training the Teacher asserts `a_old` with a
commit margin around 4.0 and ~52% top-1 first-character accuracy over 32
candidate answers, so "remove the old answer" names a real task.

## Current outcomes (tiny profile, seed 0)

| id | status | finding |
|----|--------|---------|
| a01 | RAN | Commitment layers found (all 4, Jaccard 0.575); training arm was a **no-op** |
| a02 | DIAGNOSTIC_KILL | Δ-energy layer ranking is **anti-correlated** with causal IE (ρ = −1.0) |
| a03 | DIAGNOSTIC_KILL | Reversal segments unstable across pairs (Jaccard 0.042; 11/16 empty) |
| a04 | RAN | Suppressed margin 4.30 → −0.53, but `retain_kl` = 1.13 (collateral damage) |
| a05 | DIAGNOSTIC_KILL | ρ = 0.972 at rank 2–4 of 64 — Δ is **confound-dominated** |

Three of these deserve emphasis.

**a02 and a05 agree, independently.** a02 finds that the Δ-energy ranking of
layers is perfectly anti-correlated with the interventional IE ranking. a05
finds that 2–4 control directions explain 97% of Δ's energy, with lexical shape
the largest single confound. Both say the same thing from different directions:
on this construct, Δ does not point at the fact. a01 reports the same thing a
third time — its Δ-energy top layers have **zero overlap** with its
causally-selected commitment layers.

**a05's kill is the designed outcome, not a failure.** The method was built so
that both branches of its gate are publishable; the ρ > ρ_max branch is a
quantitative version of the v1 batch's qualitative kill, now with a number and
a per-control attribution attached.

**a01 and a04 both carry warnings.** a01's margin is identical to the Teacher's
to four decimals — it ran 40 steps and changed nothing, which is a budget
artifact, not a verdict on the mechanism. a04 did suppress, but moved the
retain corpus (`retain_kl` 1.13) and left `s_old == s_new`, which is what
failure mode F-B (general blunting) looks like. `report.py` derives both
warnings automatically.

## Reading `s_old` / `s_new`

A falling margin is **suppression**, never deletion. Deletion requires that the
old answer be hard to restore. The re-learning probe reports `s_old` and
`s_new` as **absolute step counts**, and they must be read together:

- `s_old` up, `s_new` flat → plausibly selective forgetting;
- both up → the model was blunted into being unable to learn anything (F-B).

The ratio `EI = s_old / s_new` is reported but is actively misleading on its
own: when both values are pinned at the same number, `EI = 1.0` by construction
and carries zero information. `report.py` flags this case explicitly.

## Layout

```
common/
  config.py      RunConfig, device resolution, provenance, output naming
  tokenizer.py   character-level vocabulary (token == char, so T_q is exact)
  model.py       TinyTransformer with gate / residual-scale / LoRA hooks
  data.py        counterfactual pairs + lex / freq / null control pairings
  pretrain.py    teaches the Teacher the facts before anything is unlearned
  probe.py       margins, layer trajectories, Δ energy/vectors, ablation
  runner.py      RunRecorder, GateFailed, result.json + SUMMARY.md
  training.py    shared eval bundle, re-learning probe, LoRA adapters
methods/
  a01_aclg.py  a02_cdm.py  a03_llrs.py  a04_eidu.py  a05_vdds.py
run.py           CLI dispatcher (profiles, per-method knobs, loss weights)
report.py        cross-run table with auto-derived warnings
runs/            one timestamped directory per run
```

## Scope limits, stated plainly

- **Not implemented**: the A0/A0b/A1/A2/A3 control arms. Without them, no
  method's *novel delta* is isolated from its prior-art component. Each method
  file records what its prior art is and which arm would be needed.
- `re_learning_steps` is a plain AdamW attacker, not the proposals' full attack
  protocol. The Erasure Index numbers here are a proxy and remain UNVERIFIED.
- a04's outer gradient is a first-order (FOMAML) approximation; exact bilevel
  gradients were never computed.
- Several thresholds are looser than the proposals specify, because a 4-layer
  model quantises layer-indexed statistics very coarsely (a01's Jaccard floor
  is 0.30 against the proposal's 0.6). Every relaxation is recorded in the
  owning method's gate block rather than applied silently.
- Single seed, single profile. No error bars. No significance testing.
