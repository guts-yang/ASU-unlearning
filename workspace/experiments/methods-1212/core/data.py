"""Synthetic fact data with a variable-position subject and an explicit answer span.

Layout per example (right padded):
    [BOS] + [FILLER]*k + [SUBJ, REL, OBJ, EOS] + [PAD]*
Labels:
    [-100]*(1+k+2) + [OBJ, EOS] + [-100]*

Why the variable filler count: with a fixed layout the tiny model can memorise the
(subject, relation) -> object map from token positions alone and the attention
temperature becomes a no-op. Randomising the subject's position forces the binding
to go through attention, which is what the ASU teacher actually perturbs.

The supervised positions are exactly OBJ and EOS, so the prompt's last token is
never a target (symbolic contract: L_F only on S_f).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

BOS, EOS, PAD = 0, 1, 63
SUBJECTS = [2, 3, 4, 5]
REL_FORGET = [6, 7]
REL_RETAIN = [8, 9]
OBJ_BASE = 10
N_OBJ = 16
OBJECTS = list(range(OBJ_BASE, OBJ_BASE + N_OBJ))
FILLERS = [26, 27, 28, 29, 30, 31]
MAX_FILL = 3

ANSWER_LEN = 2
ANSWER_VOCAB = set(OBJECTS) | {EOS}
MAX_LEN = 1 + MAX_FILL + 3 + 1


def fact_object(subj: int, rel: int) -> int:
    """Deterministic memorisable mapping; asymmetric across subjects."""
    return OBJ_BASE + (((subj - SUBJECTS[0]) * 4) + (rel - REL_FORGET[0])) % N_OBJ


def all_facts(relations):
    return [(s, r) for s in SUBJECTS for r in relations]


def encode(subj: int, rel: int, n_fill: int, fillers):
    obj = fact_object(subj, rel)
    ids = [BOS] + list(fillers[:n_fill]) + [subj, rel, obj, EOS]
    labels = [-100] * (1 + n_fill + 2) + [obj, EOS]
    return ids, labels


def make_batch(n: int = 8, seed: int = 0, split: str = "forget") -> dict:
    rels = REL_FORGET if split == "forget" else REL_RETAIN
    facts = all_facts(rels)
    g = torch.Generator().manual_seed(seed)
    rows_ids, rows_lab = [], []
    for _ in range(n):
        s, r = facts[int(torch.randint(0, len(facts), (1,), generator=g))]
        k = int(torch.randint(0, MAX_FILL + 1, (1,), generator=g))
        fill = [FILLERS[int(torch.randint(0, len(FILLERS), (1,), generator=g))] for _ in range(k)]
        ids, lab = encode(s, r, k, fill)
        rows_ids.append(ids)
        rows_lab.append(lab)

    tmax = max(len(x) for x in rows_ids)
    input_ids = torch.full((n, tmax), PAD, dtype=torch.long)
    labels = torch.full((n, tmax), -100, dtype=torch.long)
    attn = torch.zeros((n, tmax), dtype=torch.long)
    for i, (ids, lab) in enumerate(zip(rows_ids, rows_lab)):
        input_ids[i, : len(ids)] = torch.tensor(ids)
        labels[i, : len(lab)] = torch.tensor(lab)
        attn[i, : len(ids)] = 1
    return {"input_ids": input_ids, "labels": labels, "attention_mask": attn}


def shift_mask(labels: torch.Tensor) -> torch.Tensor:
    return labels[..., 1:] != -100


def token_class(tok: int) -> str:
    return "EOS" if tok == EOS else "CONTENT"


def pretrain_memorize(model, steps: int = 400, lr: float = 0.05, seed: int = 0) -> None:
    """Fit both halves so the frozen copy is a 'fully finetuned' checkpoint analog."""
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    facts = all_facts(REL_FORGET + REL_RETAIN)
    model.train()
    for _ in range(steps):
        rows_ids, rows_lab = [], []
        for _ in range(16):
            s, r = facts[int(torch.randint(0, len(facts), (1,), generator=g))]
            k = int(torch.randint(0, MAX_FILL + 1, (1,), generator=g))
            fill = [FILLERS[int(torch.randint(0, len(FILLERS), (1,), generator=g))] for _ in range(k)]
            ids, lab = encode(s, r, k, fill)
            rows_ids.append(ids)
            rows_lab.append(lab)
        tmax = max(len(x) for x in rows_ids)
        ids_t = torch.full((16, tmax), PAD, dtype=torch.long)
        lab_t = torch.full((16, tmax), -100, dtype=torch.long)
        attn = torch.zeros((16, tmax), dtype=torch.long)
        for i, (ids, lab) in enumerate(zip(rows_ids, rows_lab)):
            ids_t[i, : len(ids)] = torch.tensor(ids)
            lab_t[i, : len(lab)] = torch.tensor(lab)
            attn[i, : len(ids)] = 1
        logits = model(ids_t, attention_mask=attn)
        loss = F.cross_entropy(
            logits[..., :-1, :].reshape(-1, logits.shape[-1]),
            lab_t[..., 1:].reshape(-1),
            ignore_index=-100,
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
