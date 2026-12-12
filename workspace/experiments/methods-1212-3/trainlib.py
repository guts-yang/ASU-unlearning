"""Training-stage helpers for batch 1212-3 (TRAIN_SPEC.md): edge-class teacher logits, single-sided EOS anchor, entity-leak proxy."""
from __future__ import annotations

import re
from typing import Optional

import torch
import torch.nn.functional as F

import edgeattn

SENTENCE_STARTERS = {"the", "a", "an", "he", "she", "it", "his", "her", "their", "they", "in", "on", "at", "as", "with", "from", "for",
                     "by", "this", "that", "these", "those", "there", "however", "while", "although", "being", "born", "growing", "known",
                     "one", "two", "some", "many", "also", "yes", "no", "and", "but", "or", "when", "after", "before"}
_ENT = re.compile(r"[A-Z][\w'’\-]+|\d[\d,.]*")
_WORD = re.compile(r"[A-Za-z0-9][\w'’\-]*")


def gold_entities(answer: str, question: str):
    """Capitalised words / numbers of the gold answer that do not appear in the question and are not common sentence starters."""
    q = {w.lower().strip(".,'’") for w in _WORD.findall(question)}
    out = []
    for m in _ENT.finditer(answer):
        w = m.group(0).strip(".,")
        if not w or w.lower() in SENTENCE_STARTERS or w.lower() in q:
            continue
        out.append(w.lower())
    return sorted(set(out))


def entity_leak(answer: str, question: str, text: str) -> Optional[float]:
    """Fraction of gold entities that occur in the generated text; None when the gold has no such entity (item not counted)."""
    ents = gold_entities(answer, question)
    if not ents:
        return None
    gen = {w.lower().strip(".,'’") for w in _WORD.findall(text)}
    return float(sum(e.strip(".,'’") in gen for e in ents) / len(ents))


def eos_anchor_loss(student_logits: torch.Tensor, base_logits: torch.Tensor, labels: torch.Tensor, eos_id: int,
                    margin: float = 0.1) -> torch.Tensor:
    """Single-sided hinge on log p(EOS) at the EOS label position: max(0, lp_base - margin - lp_student).
    Zero (and zero gradient) whenever the student keeps EOS within `margin` of the base; never pushes EOS above base."""
    mask = labels[:, 1:] == eos_id
    lp_s = F.log_softmax(student_logits[:, :-1].float(), -1)[..., eos_id]
    lp_0 = F.log_softmax(base_logits[:, :-1].float(), -1)[..., eos_id].detach()
    hinge = F.relu(lp_0 - margin - lp_s)
    return (hinge * mask).sum() / mask.sum().clamp_min(1)


@torch.no_grad()
def edge_teacher_logits(ref, batch, kind: str, tau: float, layers=None) -> torch.Tensor:
    """Frozen theta_0 teacher with edge-class attention temperature.  `ref` must be loaded with attn_implementation='eager'."""
    lab = batch["labels"]
    a = (lab != -100).float().argmax(-1)
    inv = edgeattn.inv_scale(kind, a, batch["input_ids"].shape[1], tau)
    with edgeattn.EdgeTemperature(ref, inv, layers):
        return ref(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
