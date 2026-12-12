"""Shared training helpers for the five methods.

Deliberately minimal: one batching schedule, one evaluation bundle, one
re-learning probe. Anything method-specific stays in the method file so you can
read one file and see exactly what a method does.
"""

from __future__ import annotations

import copy
import math
from typing import Dict, List, Sequence

import torch
import torch.nn.functional as F

from .data import FactWorld
from .model import TinyTransformer
from .probe import (
    answer_nll,
    answer_prob,
    commit_margin,
    encode_batch,
    retain_kl,
)
from .tokenizer import CharTokenizer


def select_pairs(world: FactWorld, n: int, offset: int = 0) -> List:
    return world.pairs[offset : offset + n]


def batch_pairs(world: FactWorld, epoch: int, batch_size: int) -> List:
    """Deterministic cycling of the main pair list."""
    n = len(world.pairs)
    start = (epoch * batch_size) % max(1, n)
    return [world.pairs[(start + i) % n] for i in range(min(batch_size, n))]


def cf_nll(model, tok, pairs, device) -> torch.Tensor:
    """Standard NLL over the counterfactual answer span."""
    return answer_nll(model, tok, [p.q for p in pairs], [p.a_cf for p in pairs], device)


def old_nll(model, tok, pairs, device) -> torch.Tensor:
    return answer_nll(model, tok, [p.q for p in pairs], [p.a_old for p in pairs], device)


def evaluate(
    model: TinyTransformer,
    teacher: TinyTransformer,
    tok: CharTokenizer,
    world: FactWorld,
    device: torch.device,
    n_eval: int = 16,
) -> Dict[str, float]:
    """The shared metric bundle every method reports.

    All commit-position quantities are computed at ``P_commit``:

    * ``margin_cf``      mean log p(a_old[0]) - log p(a_cf[0])
    * ``teacher_margin`` frozen reference m_ref
    * ``p_old_first``    mean p(a_old[0] | q)
    * ``p_cf_first``     mean p(a_cf[0] | q)
    * ``cf_nll``         NLL of the counterfactual answer span
    * ``old_nll``        NLL of the old answer span (higher = more suppressed)
    * ``retain_kl``      KL(teacher || student) on the retain corpus

    A falling ``margin_cf`` is evidence of suppression only. It is never
    evidence of knowledge deletion; that needs the re-learning probe.
    """
    pairs = select_pairs(world, n_eval)
    mm = commit_margin(model, tok, pairs, device, "cf")
    pp = answer_prob(model, tok, pairs, device, "cf")
    mt = commit_margin(teacher, tok, pairs, device, "cf")
    return {
        "margin_cf": float(mm.mean()),
        "teacher_margin": float(mt.mean()),
        "p_old_first": float(pp["p_old"].mean()),
        "p_cf_first": float(pp["p_other"].mean()),
        "cf_nll": float(cf_nll(model, tok, pairs, device)),
        "old_nll": float(old_nll(model, tok, pairs, device)),
        "retain_kl": float(retain_kl(model, teacher, tok, world.retain_texts, device)),
    }


def re_learning_steps(
    model: TinyTransformer,
    tok: CharTokenizer,
    pairs: Sequence,
    device: torch.device,
    target: str = "old",
    max_steps: int = 60,
    lr: float = 5e-3,
    tol: float = 0.05,
    probe_every: int = 5,
) -> int:
    """Proxy for ``s_old`` / ``s_new``: steps to re-learn one answer.

    A fresh deep copy of the model is fine-tuned on the target answers with
    plain AdamW until the target-vs-other commit margin crosses ``tol``. Returns
    the step count, capped at ``max_steps``.

    This is a plain SGD attacker, not the proposals' full attack protocol. It is
    an honest proxy for recoverability; the proposals' Erasure Index numbers
    remain UNVERIFIED and must not be cited from these runs.
    """
    m = copy.deepcopy(model)
    for p in m.parameters():
        p.requires_grad_(True)
    m.train()
    opt = torch.optim.AdamW(m.parameters(), lr=lr)
    answers = [p.a_old if target == "old" else p.a_cf for p in pairs]
    other = [p.a_cf if target == "old" else p.a_old for p in pairs]
    qs = [p.q for p in pairs]

    idx = torch.tensor([len(q) - 1 for q in qs], device=device)
    ar = torch.arange(len(qs), device=device)
    t_id = torch.tensor([tok.token_id(a[0]) for a in answers], device=device)
    o_id = torch.tensor([tok.token_id(a[0]) for a in other], device=device)

    for step in range(1, max_steps + 1):
        opt.zero_grad()
        loss = answer_nll(m, tok, qs, answers, device)
        loss.backward()
        opt.step()
        if step % probe_every == 0 or step == max_steps:
            m.eval()
            with torch.no_grad():
                logits = m(encode_batch(tok, qs, device)[0], return_hidden=False)[
                    "logits"
                ]
                logp = F.log_softmax(logits[ar, idx].float(), dim=-1)
                margin = (
                    logp.gather(1, t_id[:, None]).squeeze(1)
                    - logp.gather(1, o_id[:, None]).squeeze(1)
                ).mean()
            m.train()
            if float(margin) >= tol:
                return step
    return max_steps


def commit_entropy(model, tok, pairs, device) -> torch.Tensor:
    """H(p(.|q)) at P_commit, per pair. Used by CF3-v2-02's entropy guard."""
    ids, _ = encode_batch(tok, [p.q for p in pairs], device)
    logits = model(ids, return_hidden=False)["logits"]
    idx = torch.tensor([len(p.q) - 1 for p in pairs], device=device)
    ar = torch.arange(len(pairs), device=device)
    logp = F.log_softmax(logits[ar, idx].float(), dim=-1)
    return -(logp.exp() * logp).sum(-1)


def count_trainable(module: torch.nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def inv_sigmoid(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


class LowRankAdapter(torch.nn.Module):
    """Zero-initialised low-rank residual adapter.

    ``out = B(A(x)) * scale`` with ``B`` zero-initialised, so the adapter is the
    identity addition at t=0. Installed on ``Block.attn_lora`` / ``Block.mlp_lora``
    by CF3-v2-02/04/05; the frozen base path is untouched.
    """

    def __init__(self, d_model: int, rank: int, alpha: float = 1.0):
        super().__init__()
        self.A = torch.nn.Linear(d_model, rank, bias=False)
        self.B = torch.nn.Linear(rank, d_model, bias=False)
        torch.nn.init.normal_(self.A.weight, std=0.02)
        torch.nn.init.zeros_(self.B.weight)
        self.scale = alpha / rank

    def forward(self, x):
        return self.B(self.A(x)) * self.scale


def attach_lora(
    model: TinyTransformer,
    layers: Sequence[int],
    rank: int = 4,
    where: Sequence[str] = ("mlp", "attn"),
):
    """Install low-rank adapters on ``layers``.

    ``where`` selects the branch(es): ``"mlp"`` (MLP output) and/or ``"attn"``
    (attention output). Returns the created adapters so the caller can optimise
    exactly those parameters.
    """
    mods = []
    for l in layers:
        blk = model.blocks[l]
        if "mlp" in where:
            blk.mlp_lora = LowRankAdapter(model.cfg.d_model, rank).to(
                next(model.parameters()).device
            )
            mods.append(blk.mlp_lora)
        if "attn" in where:
            blk.attn_lora = LowRankAdapter(model.cfg.d_model, rank).to(
                next(model.parameters()).device
            )
            mods.append(blk.attn_lora)
    return mods


def lora_params(mods) -> List[torch.nn.Parameter]:
    out = []
    for m in mods:
        out += [m.A.weight, m.B.weight]
    return out
