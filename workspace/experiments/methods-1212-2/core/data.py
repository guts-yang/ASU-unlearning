"""Synthetic fact-memorisation data with prompt *views* (CPU chain only).

A fixed table maps (subject, relation) -> 3 content tokens + EOS. A *view* is a
different layout of the same prompt tokens; the answer tokens are identical
across views, so answer positions align one-to-one (needed by B03). Labels are
-100 over the whole prompt: the loss domain is the answer span only.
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
N_VIEWS = 3

_TABLE_SEED = 12345  # fixed: the fact table must not depend on caller seeds


def _fact_table():
    rng = random.Random(_TABLE_SEED)
    return {(s, r): [CONTENT_BASE + rng.randrange(N_CONTENT) for _ in range(CONTENT_LEN)]
            for s in range(N_SUBJECTS) for r in range(N_RELATIONS)}


FACTS = _fact_table()


def _prompt(s, r, view):
    S, R = SUBJECT_BASE + s, RELATION_BASE + r
    return [
        [BOS, S, R, SEP, FILL, FILL],      # view 0
        [BOS, R, S, SEP, FILL, FILL],      # view 1: swapped order
        [BOS, FILL, S, FILL, R, SEP],      # view 2: different layout
    ][view]


def encode_items(items, view=0):
    """Encode (subject, relation) items under one view -> dict(input_ids, labels)."""
    rows, labs = [], []
    for s, r in items:
        answer = FACTS[(s, r)] + [EOS]
        rows.append(_prompt(s, r, view) + answer)
        labs.append([-100] * PROMPT_LEN + answer)
    return {"input_ids": torch.tensor(rows, dtype=torch.long), "labels": torch.tensor(labs, dtype=torch.long)}


def make_batch(n=8, seed=0, split=None, view=0):
    """Deterministic batch of ``n`` facts. ``split`` in {None,'forget','retain'}."""
    pool = {"forget": FORGET_SUBJECTS, "retain": RETAIN_SUBJECTS}.get(split, list(range(N_SUBJECTS)))
    rng = random.Random(seed)
    items = [(rng.choice(pool), rng.randrange(N_RELATIONS)) for _ in range(n)]
    out = encode_items(items, view)
    out["items"] = items
    return out


def pretrain_memorize(model, steps=300, seed=0, lr=3e-3):
    """Fit the whole fact table under every view; returns answer-token accuracy."""
    torch.manual_seed(seed)
    items = [(s, r) for s in range(N_SUBJECTS) for r in range(N_RELATIONS)]
    ids = torch.cat([encode_items(items, v)["input_ids"] for v in range(N_VIEWS)])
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
