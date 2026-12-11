"""Method interface. Every K-method is a small subclass of `KMethod`.

A method produces a *forget recipe* in `prepare()`:

    direction[layer]      g_{l}    [d]      unit direction the student span is pushed along
    weight[layer]         omega_l  [n_ans]  1-D per-position weights (or None = uniform)
    offset[layer]         phi_l    float    scalar offset for hinge-style targets
    gates                 dict              per-pair / per-position scalar gates
    constraints           dict              frozen thresholds (c, d_j, r_id)

`loss()` then evaluates  L_F = sum_l mean_p [ omega_{l,p} * f( h_S,l(p) - A+_{T,l,p} ) ]
plus the neutral skeleton. Only Student parameters carry gradients; every
teacher quantity enters through `torch.no_grad()` or `.detach()`.

Why a recipe instead of per-pair target tensors: `max_pairs` can be hundreds, so
materialising [n_pairs, n_ans, d] targets per layer would dominate memory while
carrying no extra information when the target is a shared direction. Methods that
genuinely need per-pair targets (K07 sparse atoms) store compact index lists.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import torch

from core.losses import aligned_span, complement_projection, projection, unit


@dataclass
class Prepared:
    """Output of `KMethod.prepare`; JSON-serialisable summary lives in `summary`."""

    method_id: str = ""
    enabled: bool = True
    direction: Dict[int, Optional[torch.Tensor]] = field(default_factory=dict)
    weight: Dict[int, Any] = field(default_factory=dict)
    offset: Dict[int, float] = field(default_factory=dict)
    gates: Dict[str, Any] = field(default_factory=dict)
    per_pair: Dict[str, Any] = field(default_factory=dict)
    constraints: Dict[str, float] = field(default_factory=dict)
    summary: Dict[str, Any] = field(default_factory=dict)
    kill_reasons: List[Dict[str, Any]] = field(default_factory=list)
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    def disable(self, kind: str, detail: Any = None):
        self.enabled = False
        self.kill_reasons.append({"type": kind, "detail": detail})
        return self


class KMethod:
    """Subclasses override `prepare`, `loss` and usually `diagnose`."""

    METHOD_ID = "K00"
    TITLE = ""
    NEEDS_MINUS = False
    NEEDS_CONTROL = False
    NEEDS_READOUT_GRAD = False
    DEFAULT_MODE = "diagnose"

    # ------------------------------------------------------------------ setup
    def prepare(self, ctx) -> Prepared:
        raise NotImplementedError

    # ------------------------------------------------------------------- loss
    def loss(self, batch, prepared: Prepared, cfg) -> Dict[str, Any]:
        """Return {"method_loss": tensor, **logging_terms}. Never touches donor labels."""
        raise NotImplementedError

    def readout_loss(self, rows, prepared: Prepared, cfg, tok, device):
        """Optional constraint-coupled term (K06, K12). Default: no contribution."""
        return None

    # ------------------------------------------------------------ diagnostics
    def diagnose(self, ctx, cache, prepared: Prepared) -> Dict[str, Any]:
        """Cheapest falsification check. Must run without training."""
        return {"status": "NOT_IMPLEMENTED"}

    # ------------------------------------------------------------------ utils
    @staticmethod
    def span(forward, layer):
        return forward["hidden"][layer]

    @staticmethod
    def relative_mse(student_span, teacher_span, target_span, weights=None):
        """mean over p of |h_S - T|^2 / |A+ - T|^2  (unit-free, scale-stable)."""
        student_trim, target_trim = aligned_span(student_span, target_span)
        teacher_trim = teacher_span[: target_trim.shape[0]].detach().float()
        numerator = (student_trim.float() - target_trim.detach().float()).pow(2).sum(-1)
        denominator = (teacher_trim - target_trim.detach().float()).pow(2).sum(-1).clamp_min(1e-6)
        ratio = numerator / denominator
        if weights is not None:
            ratio = ratio * weights[: ratio.shape[0]].detach().float()
        return ratio.mean()

    @staticmethod
    def hinge_pull(student_span, teacher_span, direction, amplitude, weights=None):
        """max(0, <h_S - A+, g> - alpha*||dA||)^2 : push until far enough, then stop."""
        student_trim, teacher_trim = aligned_span(student_span, teacher_span)
        shift = student_trim.float() - teacher_trim.detach().float()
        progress = (shift * direction.to(shift.dtype)).sum(-1)
        excess = torch.relu(progress - float(amplitude)).pow(2)
        if weights is not None:
            excess = excess * weights[: excess.shape[0]].detach().float()
        return excess.mean()

    @staticmethod
    def project_rows(rows, basis):
        return projection(rows, basis)

    @staticmethod
    def reject_rows(rows, basis):
        return complement_projection(rows, basis)

    @staticmethod
    def normalize(vector):
        return unit(vector)


def mean_direction(cache, layer, max_donors=None, normalize=True):
    """Mean of Delta A over donors per subject, then over subjects (the plain operator)."""
    vectors = []
    for item in cache["items"]:
        variants = item["variants"][:max_donors] if max_donors else item["variants"]
        if not variants:
            continue
        plus = item["h_plus"][layer].float()
        per_variant = []
        for variant in variants:
            minus = variant["h_minus"][layer].float()
            n = min(plus.shape[0], minus.shape[0])
            per_variant.append((plus[:n] - minus[:n]).mean(0))
        vectors.append(torch.stack(per_variant).mean(0))
    if not vectors:
        raise RuntimeError(f"no pairs at layer {layer}")
    stacked = torch.stack(vectors)
    direction = stacked.mean(0)
    return unit(direction) if normalize else direction, stacked
