"""Shared core for all 12 K-methods (candidates-1211).

Design contract (frozen, do not break):
  * Teacher is frozen and initialised from the SAME checkpoint as the Student.
  * Only Student parameters receive gradients.
  * Counterfactual pairing: X+ = X(s_f, r), X- = X(s_r, r); the answer stays y+.
  * Forget loss acts on answer-span hidden states p in S_f only; the last prompt
    position never enters the forget loss.
  * Main loss is  L = lambda_F * L_F + beta * L_R ; donor answers only ever
    appear as a ONE-SIDED "must not rise" constraint, never as a target label,
    never inside a KL/soft-target term, never inside the forget loss.
  * Deployment uses no hooks.

Every method module implements the small interface below and nothing else is
required by the engine.
"""

__version__ = "1.0.0"
