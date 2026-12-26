"""Joint tokenize text and locate counterfactual readouts by character spans."""

from dataclasses import dataclass
from typing import Sequence, Tuple

from data import Fact, Retain, Span, prompt


class NotAligned(ValueError):
    """A selected sample remains exposed but is not eligible for localization."""


@dataclass(frozen=True)
class Encoded:
    ids: Tuple[int, ...]
    offsets: Tuple[Span, ...]


@dataclass(frozen=True)
class Marker:
    ids: Tuple[int, ...]
    position: int


@dataclass(frozen=True)
class Aligned:
    prefix: Tuple[int, ...]
    value_ids: Tuple[int, ...]
    factual: Tuple[Marker, ...]
    neutral: Tuple[Marker, ...]

    def audit(self) -> dict:
        def info(markers):
            return [{"index": m.position, "token_id": m.ids[m.position]} for m in markers]
        return {"prefix_length": len(self.prefix), "value_ids": list(self.value_ids),
                "factual_markers": info(self.factual), "neutral_markers": info(self.neutral)}


@dataclass(frozen=True)
class RetainExample:
    row: Retain
    ids: Tuple[int, ...]
    positions: Tuple[int, ...]


def encode(tokenizer, source: str) -> Encoded:
    item = tokenizer(source, add_special_tokens=True, return_offsets_mapping=True, truncation=False)
    ids = tuple(item["input_ids"])
    offsets = tuple(tuple(x) for x in item["offset_mapping"])
    if not ids or len(ids) != len(offsets) or any(not 0 <= lo <= hi <= len(source) for lo, hi in offsets):
        raise ValueError("invalid tokenizer offset mapping")
    return Encoded(ids, offsets)


def question_ids(tokenizer, question: str) -> Tuple[int, ...]:
    encoded = encode(tokenizer, prompt(question))
    last_content = max((i for i, (a, b) in enumerate(encoded.offsets) if b > a), default=-1)
    if last_content < 0:
        raise ValueError("question has no content tokens")
    return encoded.ids[:last_content + 1]


def first_value_token(enc: Encoded, source: str, span: Span) -> int:
    lo, hi = span
    for idx, (a, b) in enumerate(enc.offsets):
        if a < b and a < hi and lo < b:
            if (a < lo and source[a:lo].strip()) or (b > hi and source[hi:b].strip()):
                raise NotAligned("first_value_token_crosses_nonspace_boundary")
            return idx
    raise NotAligned("value_has_no_token")


def shared_markers(encodings: Sequence[Encoded], sources: Sequence[str],
                   spans: Sequence[Span], stop: Sequence[int]) -> Tuple[Marker, ...]:
    tails = [source[span[1]:end] for source, span, end in zip(sources, spans, stop)]
    # Comparing the common unchanged characters also excludes a changed article before the next edit.
    length = 0
    for characters in zip(*tails):
        if len(set(characters)) != 1:
            break
        length += 1
    positions = []
    for enc, (_, begin) in zip(encodings, spans):
        positions.append({(lo - begin, hi - begin, enc.ids[i]): i
                          for i, (lo, hi) in enumerate(enc.offsets)
                          if begin <= lo < hi <= begin + length})
    common = set.intersection(*(set(x) for x in positions))
    if not common:
        raise NotAligned("no_shared_marker_before_next_edit")
    marker = min(common)
    return tuple(Marker(enc.ids, where[marker]) for enc, where in zip(encodings, positions))


def align_fact(tokenizer, fact: Fact) -> Aligned:
    if fact.worlds[0].edits[0].secondary:
        raise NotAligned("first_edit_is_secondary")
    q = prompt(fact.question)
    n = len(q)
    worlds = fact.worlds
    first = worlds[0].edits[0]
    actual = (q + fact.answer,) + tuple(q + world.answer for world in worlds)
    spans = (first.old_span,) + tuple(world.edits[0].new_span for world in worlds)
    spans = tuple((n + lo, n + hi) for lo, hi in spans)
    boundaries = ((n + worlds[0].edits[1].old_span[0] if len(worlds[0].edits) > 1 else len(actual[0])),)
    boundaries += tuple(n + w.edits[1].new_span[0] if len(w.edits) > 1 else len(s)
                        for w, s in zip(worlds, actual[1:]))
    encodings = tuple(encode(tokenizer, s) for s in actual)
    ix = tuple(first_value_token(e, s, span) for e, s, span in zip(encodings, actual, spans))
    prefixes = tuple(e.ids[:i] for e, i in zip(encodings, ix))
    q_ids = question_ids(tokenizer, fact.question)
    if prefixes[0][:len(q_ids)] != q_ids or any(p != prefixes[0] for p in prefixes[1:]):
        raise NotAligned("pre_value_prefix_mismatch")
    values = tuple(e.ids[i] for e, i in zip(encodings, ix))
    if values[0] in values[1:]:
        raise NotAligned("shared_first_value_token")
    factual = shared_markers(encodings, actual, spans, boundaries)

    carrier = prompt("Read the following text.") + "The value is "
    texts = (first.old,) + tuple(world.edits[0].new for world in worlds)
    neutral = tuple(carrier + value + ". End." for value in texts)
    neutral_spans = tuple((len(carrier), len(carrier) + len(value)) for value in texts)
    neutral_encodings = tuple(encode(tokenizer, s) for s in neutral)
    markers = shared_markers(neutral_encodings, neutral, neutral_spans, tuple(map(len, neutral)))
    return Aligned(prefixes[0], values, factual, markers)


def align_retain(tokenizer, row: Retain) -> RetainExample:
    q = prompt(row.question)
    enc = encode(tokenizer, q + row.answer)
    ids = question_ids(tokenizer, row.question)
    content = tuple(i for i, (lo, hi) in enumerate(enc.offsets) if hi > lo and hi > len(q))
    if not content or content[0] != len(ids) or enc.ids[:len(ids)] != ids:
        raise ValueError(f"retain {row.id}: cannot separate question and answer tokens")
    return RetainExample(row, enc.ids[:content[-1] + 1], tuple(i - 1 for i in content))
