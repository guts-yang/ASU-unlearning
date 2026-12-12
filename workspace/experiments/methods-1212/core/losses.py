"""Losses mirroring open-unlearning/src/trainer/unlearn/ASU.py.

forget : masked mean of per-position KL(q || p) over the answer span
retain : masked mean of per-position NLL over the answer span
total  : lam_f * forget + beta * retain

Note on the baseline coefficient bug (documented in candidates-1212/README.md):
ASU.py:114 computes ``alpha * forget_loss + retain_loss`` and drops ``gamma``.
We therefore expose ``lam_f`` and ``beta`` explicitly instead of reusing
``alpha``/``gamma`` names.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def shift_mask(labels: torch.Tensor) -> torch.Tensor:
    """Answer-span mask aligned with logits[..., :-1, :]  (ASU.py:86)."""
    return labels[..., 1:] != -100


def position_nll(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Per-position NLL, exactly zero outside the answer span."""
    lp = F.log_softmax(logits[..., :-1, :], dim=-1)
    target = labels[..., 1:].clone()
    mask = target != -100
    target = target.masked_fill(~mask, 0)
    nll = -lp.gather(-1, target.unsqueeze(-1)).squeeze(-1)
    return nll * mask


def forget_loss(logits: torch.Tensor, target_lp: torch.Tensor,
                labels: torch.Tensor) -> torch.Tensor:
    student_lp = F.log_softmax(logits[..., :-1, :], dim=-1)
    mask = shift_mask(labels)
    per_pos = (target_lp.exp() * (target_lp - student_lp)).sum(-1)
    per_seq = (per_pos * mask).sum(-1) / mask.sum(-1).clamp_min(1)
    return per_seq.mean()


def retain_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    per_pos = position_nll(logits, labels)
    mask = shift_mask(labels)
    per_seq = per_pos.sum(-1) / mask.sum(-1).clamp_min(1)
    return per_seq.mean()


def total_loss(forget: torch.Tensor, retain: torch.Tensor,
               lam_f: float = 1.0, beta: float = 1.0) -> torch.Tensor:
    return lam_f * forget + beta * retain
