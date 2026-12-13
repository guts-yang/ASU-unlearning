"""Teacher pre-training on the synthetic fact world.

Why this module exists
----------------------

Every gate in this batch asks a question of the form "does the Teacher's
internal computation have structure X?" -- a commitment layer, a reversal
segment in the readout trajectory, a recoverable fact an attacker can restore,
a confound-free activation direction.

A randomly initialised Teacher has none of those things, and it has none of
them for a trivial reason: it never learned any facts. Running the gates
against a random Teacher therefore tests the proposition "an untrained network
does not store facts", which is true, uninteresting, and tells you nothing
about whether the proposed mechanism works.

So the Teacher is first trained to actually assert ``a_old`` for every
question. Only then does "remove the old answer" name a real task, and only
then does a gate failure carry information about the METHOD rather than about
the vacuity of the setup.

This is still a character-level toy. Training it does not make it a language
model, and it does not upgrade any result here to evidence about real LLMs.
"""

from __future__ import annotations

from typing import Dict, List

import torch

from .data import FactWorld, retain_batch
from .model import TinyTransformer
from .probe import answer_nll, commit_margin
from .tokenizer import CharTokenizer


def pretrain_teacher(
    model: TinyTransformer,
    tok: CharTokenizer,
    world: FactWorld,
    device: torch.device,
    steps: int = 300,
    lr: float = 3e-3,
    target_margin: float = 2.0,
    log_every: int = 50,
) -> Dict:
    """Train ``model`` to assert ``a_old`` for every question.

    Stops early once the mean commit margin ``log p(a_old[0]) - log p(a_cf[0])``
    exceeds ``target_margin``, i.e. once the Teacher genuinely prefers the old
    answer at the commitment position. Returns a trace so the run record can
    show the Teacher really did learn the facts before anything was unlearned.
    """
    model.train()
    for p in model.parameters():
        p.requires_grad_(True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)

    qs = [p.q for p in world.pairs]
    answers = [p.a_old for p in world.pairs]

    trace: List[Dict] = []
    final_step = 0
    for step in range(1, steps + 1):
        opt.zero_grad()
        loss = answer_nll(model, tok, qs, answers, device)
        # keep the retain corpus fluent too, so the Teacher is not a pure
        # question-answering lookup table
        rt = retain_batch(world, 8, step)
        loss = loss + 0.5 * answer_nll(
            model, tok, [t[:-1] for t in rt], [t[-1] for t in rt], device
        )
        loss.backward()
        opt.step()
        final_step = step

        if step % log_every == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                m = float(commit_margin(model, tok, world.pairs, device, "cf").mean())
                nll = float(answer_nll(model, tok, qs, answers, device))
            model.train()
            trace.append({"step": step, "margin": m, "old_nll": nll})
            if m >= target_margin:
                break

    model.eval()
    with torch.no_grad():
        final_margin = float(
            commit_margin(model, tok, world.pairs, device, "cf").mean()
        )
        final_nll = float(answer_nll(model, tok, qs, answers, device))
        acc = _top1_accuracy(model, tok, world, device)
    return {
        "pretrain_steps": final_step,
        "pretrain_trace": trace,
        "teacher_commit_margin": final_margin,
        "teacher_old_nll": final_nll,
        "teacher_first_token_accuracy": acc,
        "target_margin": target_margin,
        "note": (
            "The Teacher was trained to assert a_old before any unlearning "
            "method ran. Without this, every gate would be testing the empty "
            "proposition that an untrained network stores no facts."
        ),
    }


@torch.no_grad()
def _top1_accuracy(model, tok, world: FactWorld, device) -> float:
    """Fraction of questions whose top-1 next character is a_old[0]."""
    from .probe import encode_batch

    ids, _ = encode_batch(tok, [p.q for p in world.pairs], device)
    logits = model(ids, return_hidden=False)["logits"]
    idx = torch.tensor([len(p.q) - 1 for p in world.pairs], device=device)
    ar = torch.arange(len(world.pairs), device=device)
    pred = logits[ar, idx].argmax(dim=-1)
    gold = torch.tensor(
        [tok.token_id(p.a_old[0]) for p in world.pairs], device=device
    )
    return float((pred == gold).float().mean())
