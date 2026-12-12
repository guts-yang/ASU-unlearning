"""Teacher targets and the A01 pre-registered gate.

Definitions follow workspace/idea-stage/candidates-1212/ATLAS_SPEC.md:

  displacement        d_t   = KL(q_tau_t || q_base_t)                     >= 0
  support increment   rho_t = sum_{v not in TopK(q_base_t)} [q_tau - q_base]_+   >= 0
  SAT target          T_t   = q_tau( . | v in TopK(q_base_t, k) )

Gate (A01): median_t rho_t < RHO_MIN or median_t d_t < D_MIN -> DIAGNOSTIC_KILL.
rho is an *increment* so that it is exactly zero when tau == 1.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

NEG_INF = -1e9


def log_probs(model, input_ids, tau=None, layers_id=None, attention_mask=None) -> torch.Tensor:
    """Shifted teacher/student log-probabilities, shape (B, T-1, V)."""
    with torch.no_grad():
        logits = model(input_ids, attention_temp=tau, layers_id=layers_id,
                       attention_mask=attention_mask)
        return F.log_softmax(logits[..., :-1, :], dim=-1)


def student_log_probs(logits) -> torch.Tensor:
    return F.log_softmax(logits[..., :-1, :], dim=-1)


def kl_positions(student_lp: torch.Tensor, target_lp: torch.Tensor) -> torch.Tensor:
    """Per-position KL(target || student); ASU's direction is KL(q || p)."""
    return (target_lp.exp() * (target_lp - student_lp)).sum(-1)


def topk_support(base_lp: torch.Tensor, k: int) -> torch.Tensor:
    k = min(k, base_lp.shape[-1])
    idx = base_lp.topk(k, dim=-1).indices
    mask = torch.zeros_like(base_lp, dtype=torch.bool)
    return mask.scatter(-1, idx, True)


def sat_target(tau_lp: torch.Tensor, support: torch.Tensor):
    """q_tau conditioned on the base support, renormalised. Returns (log target, Z)."""
    masked = tau_lp.masked_fill(~support, NEG_INF)
    log_z = torch.logsumexp(masked, dim=-1, keepdim=True)
    return masked - log_z, log_z.exp().squeeze(-1)


def out_of_support_increment(tau_lp: torch.Tensor, base_lp: torch.Tensor,
                             support: torch.Tensor) -> torch.Tensor:
    """New probability mass pushed onto tokens the base model considers implausible."""
    inc = (tau_lp.exp() - base_lp.exp()).clamp_min(0.0)
    return inc.masked_fill(support, 0.0).sum(-1)


def displacement(lp_a: torch.Tensor, lp_b: torch.Tensor) -> torch.Tensor:
    return kl_positions(lp_a, lp_b).clamp_min(0.0)


@dataclass
class GateThresholds:
    """Frozen in the proposal before any data was seen."""

    rho_min: float = 0.02
    displacement_min: float = 0.01


@dataclass
class GateResult:
    decision: str
    reasons: list = field(default_factory=list)
    metrics: dict = field(default_factory=dict)


def _median(x: torch.Tensor) -> float:
    return float(x.flatten().median())


def _quantile(x: torch.Tensor, q: float) -> float:
    return float(torch.quantile(x.flatten().float(), q))


def gate_metrics(tau_lp: torch.Tensor, base_lp: torch.Tensor,
                 support: torch.Tensor, mask: torch.Tensor = None) -> dict:
    d = displacement(tau_lp, base_lp)
    rho = out_of_support_increment(tau_lp, base_lp, support)
    if mask is not None:
        d = d[mask]
        rho = rho[mask]
    return {
        "displacement_median": _median(d),
        "displacement_p90": _quantile(d, 0.9),
        "support_increment_median": _median(rho),
        "support_increment_p90": _quantile(rho, 0.9),
        "positions": int(d.numel()),
    }


def gate(metrics: dict, th: GateThresholds) -> tuple:
    reasons = []
    if metrics["support_increment_median"] < th.rho_min:
        reasons.append(
            f"support_increment_median={metrics['support_increment_median']:.6f} "
            f"< rho_min={th.rho_min}: conditioning is a no-op, no leverage"
        )
    if metrics["displacement_median"] < th.displacement_min:
        reasons.append(
            f"displacement_median={metrics['displacement_median']:.6f} "
            f"< d_min={th.displacement_min}: target moved too little to be distinguishable"
        )
    decision = "DIAGNOSTIC_KILL" if reasons else "PROCEED"
    return decision, reasons
