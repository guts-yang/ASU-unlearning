"""A01 target construction and the pre-registered zero-step gate (pure tensor ops).

Everything works on *log-probability tensors* with the vocabulary on the last
axis, so the same code serves the CPU synthetic chain and a real-model probe.
Conventions (A01 proposal sections 2 and 4):

* ``q0_t`` = base teacher (tau = 1); ``q_t`` = ASU smoothed teacher;
  ``A_t = TopK(q0_t, k)``; ``Z_t = sum_{u in A_t} q_t(u)``.
* ``T_t(v) = q_t(v) 1[v in A_t] / Z_t``  (the smoothed teacher conditioned on the
  base support); ``L_F = mean_t KL(T_t || p_t)`` with the target stop-grad.
* ``rho_t = 1 - Z_t`` and ``rho+_t = sum_{v notin A_t} max(0, q_t(v) - q0_t(v))``
  are non-negative leverage magnitudes; ``d_t = KL(T_t || q_t) = -log Z_t`` is
  the operator's own displacement (non-negative, no direction).

Nothing here reports a forgetting *effect*; it only describes targets and gates.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

EPS = 1e-12


# ------------------------------------------------------------------ teacher
def log_probs(model, ids, tau=None, layers_id=None):
    """Teacher forward -> [B, T, V] log-probs. No gradient path (theta_T = theta_0)."""
    with torch.no_grad():
        return F.log_softmax(model(ids, attention_temp=tau, layers_id=layers_id), dim=-1)


# ----------------------------------------------------------------------- KL
def kl_positions(p_lp, q_lp):
    """KL(q || p) per position; ``q`` = target (stop-grad), ``p`` = student/reference.

    Entries with ``q == 0`` contribute 0 and never create NaNs (``q_lp`` may hold -inf).
    """
    q = q_lp.exp()
    q_safe = q_lp.masked_fill(q == 0, 0.0)
    return (q * (q_safe - p_lp)).sum(-1)


def displacement(tau_lp, base_lp):
    """Non-negative displacement, argument order pinned by the frozen test
    ``test_displacement_is_kl_and_nonnegative``: ``displacement(tau, base) ==
    kl_positions(tau, base) == KL(base || tau)``. Note this is the reverse of the
    batch rule's ``d_a = KL(q^a || q^0)`` (candidates-1212 README 3.1); the
    batch-rule direction for a target ``T`` is ``target_vs_base_displacement``.
    """
    return kl_positions(tau_lp, base_lp)


# ------------------------------------------------------------- A01: support
def topk_support(base_lp, k=8):
    """``A_t = TopK(q0_t, k)`` as a [..., V] bool mask (``k >= |V|`` selects everything)."""
    k = min(int(k), base_lp.shape[-1])
    idx = base_lp.topk(k, dim=-1).indices
    return torch.zeros_like(base_lp, dtype=torch.bool).scatter_(-1, idx, True)


def sat_target(tau_lp, support):
    """``T_t = q_t(. | v in A_t)``. Returns ``(log T, Z)``; ``Z`` is per position."""
    q = tau_lp.exp() * support
    z = q.sum(-1)
    prob = q / z.clamp_min(EPS).unsqueeze(-1)
    tgt_lp = torch.where(support, prob.log(), torch.full_like(prob, float("-inf")))
    return tgt_lp, z


def out_of_support_increment(tau_lp, base_lp, support):
    """``rho+_t = sum_{v notin A_t} max(0, q_t(v) - q0_t(v))`` (A01 leverage quantity)."""
    gain = (tau_lp.exp() - base_lp.exp()).clamp_min(0.0)
    return gain.masked_fill(support, 0.0).sum(-1)


def out_of_support_mass(tau_lp, support):
    """``rho_t = 1 - Z_t``: smoothed-teacher mass outside the base support."""
    return 1.0 - (tau_lp.exp() * support).sum(-1)


def target_displacement(tgt_lp, tau_lp):
    """``d_t = KL(T_t || q_t) = -log Z_t`` (A01 proposal 4.2)."""
    return kl_positions(tau_lp, tgt_lp)


def target_vs_base_displacement(tgt_lp, base_lp):
    """``d_a(t) = KL(T_t || q0_t)``: the batch equal-displacement quantity (README 3.1)."""
    return kl_positions(base_lp, tgt_lp)


# --------------------------------------------------------------------- gates
@dataclass
class GateThresholds:
    rho_min: float = 0.02   # A01 proposal 4 / E1
    d_min: float = 0.01     # nats, A01 proposal 4 / E1


def _med(x):
    x = x.reshape(-1)
    return float(x.median().item()) if x.numel() else float("nan")


def _p90(x):
    x = x.reshape(-1)
    return float(x.quantile(0.9).item()) if x.numel() else float("nan")


def gate_metrics(tau_lp, base_lp, support, mask=None):
    """Point-estimate gate statistics over the selected positions (CPU chain: no CI).

    ``mask`` selects the positions (the engine passes the answer span ``S_f``).
    """
    tgt_lp, z = sat_target(tau_lp, support)
    rho_inc = out_of_support_increment(tau_lp, base_lp, support)
    rho = 1.0 - z
    d_target = target_displacement(tgt_lp, tau_lp)
    d_teacher = displacement(tau_lp, base_lp)
    d_vs_base = target_vs_base_displacement(tgt_lp, base_lp)

    def sel(x):
        return x[mask] if mask is not None else x.reshape(-1)

    return {
        "n_positions": int(sel(rho_inc).numel()),
        "displacement_median": _med(sel(d_target)),
        "support_increment_median": _med(sel(rho_inc)),
        "support_increment_p90": _p90(sel(rho_inc)),
        "support_increment_max": float(sel(rho_inc).max()) if sel(rho_inc).numel() else float("nan"),
        "rho_median": _med(sel(rho)),
        "z_median": _med(sel(z)),
        "teacher_displacement_median": _med(sel(d_teacher)),
        "target_vs_base_displacement_median": _med(sel(d_vs_base)),
    }


def gate(metrics, thresholds=None):
    """E1 (A01 proposal 4 and 6). Returns ``(decision, reasons)``.

    The leverage floor is applied to ``rho+`` (the stricter of the two leverage
    read-outs: ``rho+_t <= 1 - Z_t`` pointwise), the displacement floor to
    ``d_t = KL(T_t || q_t)``.
    """
    t = thresholds or GateThresholds()
    reasons = []
    if not metrics["support_increment_median"] >= t.rho_min:
        reasons.append(
            f"median out-of-support increment {metrics['support_increment_median']:.4g} < rho_min {t.rho_min}")
    if not metrics["displacement_median"] >= t.d_min:
        reasons.append(f"median d=KL(T||q_tau) {metrics['displacement_median']:.4g} < d_min {t.d_min} nats")
    return ("DIAGNOSTIC_KILL" if reasons else "PROCEED"), reasons
