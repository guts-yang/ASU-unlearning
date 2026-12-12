"""Synthetic fact-memorisation data (CPU chain only).

A fixed table maps (subject, relation) -> 3 content tokens + EOS. Labels are -100
over the whole prompt, so the loss domain is the answer span only, exactly as in
``open-unlearning/src/trainer/unlearn/ASU.py`` (``labels[..., 1:] != -100``).
"""
from __future__ import annotations

import random

import torch
import torch.nn.functional as F

BOS, EOS, SEP, FILL = 2, 1, 3, 4
N_SUBJECTS, N_RELATIONS = 12, 4
SUBJECT_BASE, RELATION_BASE, CONTENT_BASE, N_CONTENT = 10, 30, 36, 24
PROMPT_LEN = 6
CONTENT_LEN = 3
ANSWER_LEN = CONTENT_LEN + 1  # content tokens + EOS
ANSWER_VOCAB = set(range(CONTENT_BASE, CONTENT_BASE + N_CONTENT)) | {EOS}
FORGET_SUBJECTS = list(range(0, 4))
RETAIN_SUBJECTS = list(range(4, N_SUBJECTS))

_TABLE_SEED = 12345  # fixed: the fact table must not depend on caller seeds


def _fact_table():
    rng = random.Random(_TABLE_SEED)
    return {(s, r): [CONTENT_BASE + rng.randrange(N_CONTENT) for _ in range(CONTENT_LEN)]
            for s in range(N_SUBJECTS) for r in range(N_RELATIONS)}


FACTS = _fact_table()


def _prompt(s, r):
    return [BOS, SUBJECT_BASE + s, RELATION_BASE + r, SEP, FILL, FILL]


def encode_items(items):
    """Encode (subject, relation) items -> dict(input_ids, labels)."""
    rows, labs = [], []
    for s, r in items:
        answer = FACTS[(s, r)] + [EOS]
        rows.append(_prompt(s, r) + answer)
        labs.append([-100] * PROMPT_LEN + answer)
    return {"input_ids": torch.tensor(rows, dtype=torch.long), "labels": torch.tensor(labs, dtype=torch.long)}


def make_batch(n=8, seed=0, split=None):
    """Deterministic batch of ``n`` facts. ``split`` in {None,'forget','retain'}."""
    pool = {"forget": FORGET_SUBJECTS, "retain": RETAIN_SUBJECTS}.get(split, list(range(N_SUBJECTS)))
    rng = random.Random(seed)
    items = [(rng.choice(pool), rng.randrange(N_RELATIONS)) for _ in range(n)]
    out = encode_items(items)
    out["items"] = items
    return out


def pretrain_memorize(model, steps=300, seed=0, lr=3e-3):
    """Fit the whole fact table; returns answer-token accuracy."""
    torch.manual_seed(seed)
    items = [(s, r) for s in range(N_SUBJECTS) for r in range(N_RELATIONS)]
    ids = encode_items(items)["input_ids"]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    model.train()
    for _ in range(steps):
        logits = model(ids)
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), ids[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        pred = model(ids).argmax(-1)[:, PROMPT_LEN - 1:-1]
        return (pred == ids[:, PROMPT_LEN:]).float().mean().item()
