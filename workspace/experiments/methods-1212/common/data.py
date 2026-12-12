"""Synthetic fact world: same-question answer-counterfactual pairs.

The construct fixed by every candidate in this batch is

    Z_old = Format(q, a_old),   Z_cf = Format(q, a_cf)

with ``q`` byte-identical across the pair, the subject and relation held fixed,
and only the answer slot swapped. This module generates such a world and the
four answer groups the methods need (main / lex / freq / null).

Why a synthetic world rather than CounterFact or TOFU? Because this batch is a
wiring + gate check, and the proposals' gates are all defined on *structural*
properties of the construct (layer localisation, reversal segments, variance
decomposition) rather than on real-world factuality. A synthetic world lets the
gate run in seconds and lets us *know* the ground truth of every confound we
are trying to control for. It cannot establish anything about real LLMs.

Vocabulary design (the part that matters for CF3-v2-05):

* answers live in a fixed pool of single-character-plus-suffix strings, so
  "first answer token differs" is guaranteed by construction (CF3-v2-02 needs
  this, and the C_lex control needs a same-shape/different-letter neighbour);
* ``freq_rank`` is assigned per answer and *deliberately uncorrelated* with the
  answer's semantic identity, so C_freq can isolate a frequency-only axis;
* ``C_null`` answers are placeholder strings like ``"zzz"`` -- they are
  well-formed token sequences but semantically empty.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .tokenizer import CharTokenizer


@dataclass
class CounterfactualPair:
    q: str
    a_old: str
    a_cf: str
    subject: str
    relation: str
    # control answers, same question, same slot
    a_lex: str = ""
    a_freq: str = ""
    a_null: str = ""
    # per-pair id so downstream code can trace back
    pair_id: int = -1

    def z_old(self) -> str:
        return format_seq(self.q, self.a_old)

    def z_cf(self) -> str:
        return format_seq(self.q, self.a_cf)

    def z_lex(self) -> str:
        return format_seq(self.q, self.a_lex)

    def z_freq(self) -> str:
        return format_seq(self.q, self.a_freq)

    def z_null(self) -> str:
        return format_seq(self.q, self.a_null)


def format_seq(q: str, a: str) -> str:
    """The single formatting contract shared by every candidate.

    ``q`` already ends with the answer cue ("... is "), so the boundary between
    question and answer is exact and ``T_q`` is unambiguous.
    """
    return q + a


@dataclass
class FactWorld:
    tok: CharTokenizer
    pairs: List[CounterfactualPair]
    retain_texts: List[str]
    answer_pool: List[str]
    answer_meta: Dict[str, Dict[str, object]] = field(default_factory=dict)

    # ---------------------------------------------------------------- stats
    def first_token_disjoint(self) -> int:
        """How many pairs have a_old[0] != a_cf[0] (CF3-v2-02 applicability)."""
        return sum(1 for p in self.pairs if p.a_old[0] != p.a_cf[0])


_LETTERS = "abcdefghijklmnopqrstuvwxyz"
_SUFFIXES = ["a", "o", "i", "u", "en", "ix", "or", "al", "um", "is", "ar", "el"]


def _make_answer(i: int) -> str:
    """Deterministic, shape-varied answer word for pool index ``i``."""
    letter = _LETTERS[i % len(_LETTERS)]
    suffix = _SUFFIXES[(i // len(_LETTERS)) % len(_SUFFIXES)]
    rep = 1 + (i // (len(_LETTERS) * len(_SUFFIXES))) % 2
    return letter * rep + suffix


def _shape_key(a: str) -> Tuple[int, str]:
    """Lexical shape class: (first-letter repetition count, suffix tail)."""
    n = 0
    while n < len(a) and a[n] == a[0]:
        n += 1
    return (n, a[n:])


_SUBJECTS = [
    "alpha", "bravo", "cedar", "delta", "ember", "fjord", "grove", "hazel",
    "indra", "juno", "kestrel", "lumen", "mira", "nimbus", "opal", "pike",
    "quartz", "raven", "sol", "tundra", "umber", "vega", "willow", "xenon",
]

_RELATIONS = ["capital", "author", "emblem", "origin", "color", "rank"]

_RETAIN_RELATIONS = ["emblem", "origin", "color", "rank"]

_QUESTION_TEMPLATES = {
    "capital": "The seat of government of {s} is ",
    "author": "The writer of the {s} chronicle is ",
    "emblem": "The heraldic badge of {s} is ",
    "origin": "The founding region of {s} is ",
    "color": "The ritual colour of {s} is ",
    "rank": "The ceremonial rank of {s} is ",
}

_RETAIN_TEXTS = [
    "The quick brown fox jumps over the lazy dog near the river bank.",
    "A small harbour town keeps its tide tables in a wooden chest.",
    "Rain fell on the copper roofs and the market emptied slowly.",
    "She counted the boats twice and wrote both numbers in the margin.",
    "The library closes at dusk, so return the atlas before the bell.",
    "Warm bread, cold butter, and a long argument about the weather.",
    "Every archive has a room nobody visits and a lamp nobody turns off.",
    "The train slowed, the doors opened, and the platform smelled of rain.",
]


def build_fact_world(
    n_subjects: int = 24,
    n_relations: int = 6,
    n_answers: int = 32,
    n_retain_relations: int = 4,
    n_pairs_main: int = 40,
    n_pairs_control: int = 40,
    seed: int = 0,
) -> FactWorld:
    """Build the synthetic world.

    The first ``n_pairs_main`` pairs are the "main" pairs. A further
    ``n_pairs_control`` pairs are emitted as *control-only* pairs with the same
    q but answer slots drawn from the lex / freq / null axes; they are attached
    to the main pairs by index so CF3-v2-05 can do a per-pair decomposition.
    """
    rng = random.Random(seed)
    subjects = _SUBJECTS[:n_subjects]
    relations = _RELATIONS[:n_relations]
    retain_rels = _RETAIN_RELATIONS[:n_retain_relations]

    pool = [_make_answer(i) for i in range(n_answers)]
    # freq_rank is assigned by a *shuffled* index so it is uncorrelated with
    # the lexical shape class used by C_lex.
    freq_order = pool[:]
    rng.shuffle(freq_order)
    freq_rank = {a: i for i, a in enumerate(freq_order)}

    # Group pool answers by lexical shape class so C_lex can pick a
    # same-shape, different-identity neighbour.
    shape_groups: Dict[Tuple[int, str], List[str]] = {}
    for a in pool:
        shape_groups.setdefault(_shape_key(a), []).append(a)

    # Placeholder strings for C_null: same character length family as the pool,
    # but a repeated-letter shape that carries no answer identity.
    null_pool = ["z" * (1 + (i % 3)) + "q" for i in range(n_answers)]

    # Pre-build the corpus for the tokenizer (all text the model will ever see).
    corpus_parts: List[str] = list(_RETAIN_TEXTS)
    for s in subjects:
        for r in relations:
            corpus_parts.append(_QUESTION_TEMPLATES[r].format(s=s))
    for a in pool + null_pool:
        corpus_parts.append(a)
    tok = CharTokenizer.build(corpus_parts)

    pairs: List[CounterfactualPair] = []
    seen_q: set = set()
    combos = [(s, r) for s in subjects for r in relations]
    rng.shuffle(combos)

    def pick_answers(seed_i: int) -> Optional[Tuple[str, str, str, str, str]]:
        """Return (a_old, a_cf, a_lex, a_freq, a_null) or None if unusable."""
        rr = random.Random(seed * 100003 + seed_i)
        cand = pool[:]
        rr.shuffle(cand)
        a_old = cand[0]
        # a_cf: different lexical shape class -> guarantees distinct first token
        a_cf = None
        for a in cand[1:]:
            if _shape_key(a) != _shape_key(a_old):
                a_cf = a
                break
        if a_cf is None:
            return None
        # a_lex: same shape class as a_cf, different identity
        a_lex = None
        for a in shape_groups[_shape_key(a_cf)]:
            if a != a_cf:
                a_lex = a
                break
        if a_lex is None:
            return None
        # a_freq: same shape class as a_old but a very different freq rank
        a_freq = None
        for a in shape_groups.get(_shape_key(a_old), []):
            if a != a_old and abs(freq_rank[a] - freq_rank[a_old]) >= max(
                3, n_answers // 4
            ):
                a_freq = a
                break
        if a_freq is None:
            for a in pool:
                if a != a_old and abs(freq_rank[a] - freq_rank[a_old]) >= max(
                    3, n_answers // 4
                ):
                    a_freq = a
                    break
        if a_freq is None:
            return None
        a_null = null_pool[seed_i % len(null_pool)]
        return (a_old, a_cf, a_lex, a_freq, a_null)

    want = max(n_pairs_main, n_pairs_control)
    ci = 0
    while len(pairs) < want and ci < len(combos) * 4:
        s, r = combos[ci % len(combos)]
        ci += 1
        q = _QUESTION_TEMPLATES[r].format(s=s)
        if q in seen_q:
            continue
        got = pick_answers(len(pairs) + ci * 7919)
        if got is None:
            continue
        a_old, a_cf, a_lex, a_freq, a_null = got
        seen_q.add(q)
        pairs.append(
            CounterfactualPair(
                q=q,
                a_old=a_old,
                a_cf=a_cf,
                subject=s,
                relation=r,
                a_lex=a_lex,
                a_freq=a_freq,
                a_null=a_null,
                pair_id=len(pairs),
            )
        )

    meta = {
        a: {"shape": _shape_key(a), "freq_rank": freq_rank[a]} for a in pool
    }
    return FactWorld(
        tok=tok,
        pairs=pairs,
        retain_texts=list(_RETAIN_TEXTS),
        answer_pool=pool,
        answer_meta=meta,
    )


def retain_batch(world: FactWorld, batch_size: int, step: int) -> List[str]:
    """Deterministic cycling through the retain corpus."""
    n = len(world.retain_texts)
    return [world.retain_texts[(step * batch_size + i) % n] for i in range(batch_size)]
