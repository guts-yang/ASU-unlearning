"""Loss pieces: answer-span-only forget loss, retain NLL, and the contract total.

Conventions follow ``open-unlearning/src/trainer/unlearn/ASU.py``: logits are
shifted (``[..., :-1, :]`` against ``labels[..., 1:]``), the mask is
``labels != -100``, the per-sequence KL is averaged over its mask and then over
the batch. Targets are always stop-gradient.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .targets import kl_positions


def shift_mask(labels):
    """[B, T-1] bool: positions whose *next-token* target is an answer token."""
    return labels[:, 1:] != -100


def position_nll(logits, labels):
    """[B, T-1] per-position NLL, exactly 0 outside the answer span."""
    b, t, v = logits.shape
    return F.cross_entropy(
        logits[:, :-1].reshape(-1, v), labels[:, 1:].reshape(-1), ignore_index=-100, reduction="none"
    ).view(b, t - 1)


def forget_loss(logits, target_lp, labels, weights=None):
    """mean_b [ sum_t w_bt m_bt KL(T_bt || p_bt) / sum_t m_bt ]  (ASU normalisation).

    ``target_lp`` is the *unshifted* [B,T,V] log-prob target; it is shifted here.
    ``weights`` ([B,T-1], mean 1 over the span) reduces to ASU when omitted/ones.
    """
    mask = shift_mask(labels)
    p_lp = F.log_softmax(logits[:, :-1], dim=-1)
    kl = kl_positions(p_lp, target_lp[:, :-1].detach())
    if weights is not None:
        kl = kl * weights.detach()
    return ((kl * mask).sum(-1) / mask.sum(-1).clamp_min(1)).mean()


def retain_loss(logits, labels):
    """Token-mean answer NLL (ASU ``retain_loss_type=NLL``)."""
    v = logits.size(-1)
    return F.cross_entropy(logits[:, :-1].reshape(-1, v), labels[:, 1:].reshape(-1), ignore_index=-100)


def total_loss(lf, lr, lam_f=1.0, beta=1.0):
    """Contract objective: lambda_F * L_F + beta * L_R."""
    return lam_f * lf + beta * lr
