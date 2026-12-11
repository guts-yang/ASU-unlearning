"""Loss primitives shared by all K-methods.

Everything here is deliberately elementary. A method composes these primitives;
no method is allowed to invent a new donor term (see FORBIDDEN below).

FORBIDDEN by the archived negative results (do not re-add):
  * donor KL / p_theta0(y | X-) as a soft target      -> answer-substitution collusion
  * forget NLL increase as evidence                   -> not evidence of forgetting
  * EOS rate == 1.0 / COMPLETED as evidence           -> not evidence either
  * donor answers inside ANY regression/MSE target    -> one-sided constraint only
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def hinge_upper(value, threshold):
    """max(0, value - threshold)^2 : pushes value DOWN, saturates once satisfied."""
    return F.relu(value - threshold).pow(2)


def hinge_lower(value, threshold):
    """max(0, threshold - value)^2 : pushes value UP, saturates once satisfied."""
    return F.relu(threshold - value).pow(2)


def unit(vector, eps=1e-8):
    return F.normalize(vector, dim=-1, eps=eps)


def cosine(left, right, eps=1e-8):
    return F.cosine_similarity(left, right, dim=-1, eps=eps)


def aligned_span(student_span, target_span):
    """Trim a student span to the target length (never the other way round)."""
    n = min(student_span.shape[0], target_span.shape[0])
    return student_span[:n], target_span[:n]


def mse_to_target(student_span, target_span, weights=None, normalized=True, eps=1e-6,
                  reference=None):
    """Per-position squared error, optionally normalised by |A+ - T|^2."""
    student_trim, target_trim = aligned_span(student_span, target_span)
    diff2 = (student_trim.float() - target_trim.detach().float()).pow(2).sum(-1)
    if normalized:
        ref = target_trim if reference is None else reference
        ref_trim = ref[: diff2.shape[0]].detach().float()
        denom = (ref_trim - target_trim.detach().float()).pow(2).sum(-1).clamp_min(eps)
        diff2 = diff2 / denom
    if weights is not None:
        weights = weights[: diff2.shape[0]].detach().float()
        diff2 = diff2 * weights
    return diff2.mean()


def projection(matrix, orthonormal_basis):
    """Project rows of `matrix` onto the span of an orthonormal basis (d x k)."""
    if orthonormal_basis is None or orthonormal_basis.numel() == 0:
        return torch.zeros_like(matrix)
    basis = orthonormal_basis.to(matrix.dtype).to(matrix.device)
    return (matrix @ basis) @ basis.transpose(0, 1)


def complement_projection(matrix, orthonormal_basis):
    return matrix - projection(matrix, orthonormal_basis)


def orthonormalize(vectors, eps=1e-8):
    """Gram-Schmidt on row vectors; drops near-degenerate directions."""
    if vectors is None or vectors.numel() == 0:
        return None
    work = vectors.float().clone()
    basis = []
    for row in work:
        vec = row.clone()
        for kept in basis:
            vec = vec - (vec @ kept) * kept
        norm = vec.norm()
        if float(norm) > eps:
            basis.append(vec / norm)
    if not basis:
        return None
    return torch.stack(basis).transpose(0, 1)


def donor_one_sided(student_span, teacher_span, direction_sign=1.0):
    """One-sided "must not move toward the donor" term.

    `direction_sign` must be the direction that would INCREASE donor support;
    satisfying the constraint gives exactly zero gradient. This is not a KL and
    not a regression to y-; it only fires when the student drifts toward donor.
    """
    student_trim, teacher_trim = aligned_span(student_span, teacher_span)
    shift = student_trim.float() - teacher_trim.detach().float()
    violation = (shift * direction_sign).sum(-1)
    return F.relu(violation).pow(2).mean()


def eos_guard(logits, enc, teacher_margin, eps=0.0, eos_id=2):
    """Relative EOS guard: penalise only EOS preference WORSE than the teacher."""
    start, end = int(enc["answer_start"]), int(enc["answer_end"])
    span = logits[start:max(start, end - 1)].float()
    if span.numel() == 0 or eos_id >= span.size(-1):
        return logits.new_zeros(())
    without = span.clone()
    without[:, eos_id] = -torch.inf
    margin = (span[:, eos_id] - without.max(dim=-1).values).mean()
    return F.relu((margin - float(teacher_margin)) - float(eps)).pow(2)


def retain_nll(forward):
    return forward["nll"]


def to_float(value):
    return float(value.detach()) if torch.is_tensor(value) else float(value)
