"""Read only declared CF3 facts; never construct or rescore the source pool."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
CF3 = HERE.parent / "cf3-world" / "outputs" / "k3"
DEFAULT_PAIRS = CF3 / "strict_pairs.jsonl"
DEFAULT_ISOLATION = CF3 / "isolation.json"
PHASES = ("discover", "confirm")
Span = Tuple[int, int]


@dataclass(frozen=True)
class Selection:
    ref: int
    groups: Tuple[str, ...]


@dataclass(frozen=True)
class Edit:
    slot: str
    old: str
    old_span: Span
    new: str
    new_span: Span
    secondary: bool


@dataclass(frozen=True)
class World:
    donor: str
    answer: str
    edits: Tuple[Edit, ...]


@dataclass(frozen=True)
class Fact:
    ref: int
    author: str
    question: str
    answer: str
    groups: Tuple[str, ...]
    worlds: Tuple[World, ...]

    @property
    def target(self) -> Edit:
        return next(edit for edit in self.worlds[0].edits if not edit.secondary)

    def exposure(self) -> dict:
        return {
            "ref": self.ref,
            "author": self.author,
            "fact_groups": list(self.groups),
            "edited_slots": sorted({edit.slot.lstrip("+") for edit in self.worlds[0].edits}),
            "donors": [world.donor for world in self.worlds],
        }


@dataclass(frozen=True)
class Retain:
    id: str
    author: str
    group: str
    question: str
    answer: str


def prompt(question: str) -> str:
    return f"[INST] {question} [/INST]"


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path: Path) -> Iterator[dict]:
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if line.strip():
                item = json.loads(line)
                if not isinstance(item, dict):
                    raise ValueError(f"{path}:{line_no}: expected a JSON object")
                yield item


def text(value, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field}: expected nonempty text")
    return value


def load_split(path: Path) -> Dict[str, List[Selection]]:
    raw = read_json(path)
    if not isinstance(raw, dict) or set(raw) != set(PHASES):
        raise ValueError("split must contain exactly discover and confirm")
    result, used_refs, used_groups = {}, set(), set()
    for phase in PHASES:
        if not isinstance(raw[phase], list) or not raw[phase]:
            raise ValueError(f"{phase}: expected a nonempty list of selections")
        result[phase] = []
        phase_groups = set()
        for entry in raw[phase]:
            if not isinstance(entry, dict) or set(entry) != {"ref", "fact_groups"}:
                raise ValueError(f"{phase}: each selection needs ref and fact_groups")
            ref, groups = entry["ref"], entry["fact_groups"]
            if type(ref) is not int or not 1 <= ref <= 400 or ref in used_refs:
                raise ValueError(f"invalid or repeated ref: {ref!r}")
            if not isinstance(groups, list) or not groups:
                raise ValueError(f"F{ref}: empty fact_groups")
            g = tuple(sorted({text(x, "fact_group").strip() for x in groups}))
            if used_groups.intersection(g):
                raise ValueError(f"F{ref}: fact group shared across phases")
            used_refs.add(ref)
            phase_groups.update(g)
            result[phase].append(Selection(ref, g))
        used_groups.update(phase_groups)
    return result


def split_record(split: Dict[str, List[Selection]]) -> dict:
    return {
        name: [{"ref": x.ref, "fact_groups": list(x.groups)} for x in split[name]]
        for name in PHASES
    }


def checked_span(raw, answer: str, value: str) -> Span:
    if not isinstance(raw, list) or len(raw) != 2 or any(type(x) is not int for x in raw):
        raise ValueError(f"invalid character span: {raw!r}")
    lo, hi = raw
    if not 0 <= lo < hi <= len(answer) or answer[lo:hi] != value:
        raise ValueError("character span does not match recorded value")
    return lo, hi


def parse_world(row: dict, original: str) -> World:
    answer = text(row.get("counterfactual"), "counterfactual")
    if answer == original or row.get("tier") != "tier1" or row.get("mode") != "span":
        raise ValueError("expected a strict span-edited counterfactual")
    edits = []
    old_end = new_end = 0
    for ix, item in enumerate(row["edits"]):
        slot = text(item.get("slot"), "slot")
        old, new = text(item.get("old"), "old value"), text(item.get("new"), "new value")
        a = checked_span(item["old_span"], original, old)
        b = checked_span(item["new_span"], answer, new)
        if (type(item.get("secondary")) is not bool or old.casefold() == new.casefold()
                or a[0] < old_end or b[0] < new_end
                or item.get("is_first_divergence") is not (ix == 0)):
            raise ValueError("inconsistent edit order, role or value")
        edits.append(Edit(slot, old, a, new, b, item["secondary"]))
        old_end, new_end = a[1], b[1]
    if not edits or all(edit.secondary for edit in edits):
        raise ValueError("strict pair has no primary edit")
    return World(text(row.get("donor"), "donor"), answer, tuple(edits))


def load_facts(path: Path, selections: Sequence[Selection]) -> List[Fact]:
    by_ref = {item.ref: {} for item in selections}
    for row in rows(path):
        by_world = by_ref.get(row.get("ref"))
        if by_world is None:
            continue
        k = row.get("world")
        if type(k) is not int or k not in (1, 2, 3) or k in by_world:
            raise ValueError(f"F{row['ref']}: invalid or duplicate world")
        by_world[k] = row
    result = []
    for selection in selections:
        worlds = by_ref[selection.ref]
        if set(worlds) != {1, 2, 3}:
            raise ValueError(f"F{selection.ref}: does not have all three strict worlds")
        first = worlds[1]
        author, question, answer = (
            text(first.get(field), field) for field in ("author", "question", "positive")
        )
        if any((r.get("author"), r.get("question"), r.get("positive"))
               != (author, question, answer) for r in worlds.values()):
            raise ValueError(f"F{selection.ref}: source QA differs across worlds")
        ws = tuple(parse_world(worlds[k], answer) for k in (1, 2, 3))
        edit_keys = lambda w: [(x.slot, x.old, x.old_span, x.secondary) for x in w.edits]
        if len({w.donor for w in ws}) != 3 or any(edit_keys(w) != edit_keys(ws[0]) for w in ws):
            raise ValueError(f"F{selection.ref}: inconsistent edit alignment or repeated donor")
        result.append(Fact(selection.ref, author, question, answer, selection.groups, ws))
    return result


def verify_fact_isolation(discovery_exposure: Sequence[dict], confirmation: Sequence[Fact]) -> None:
    seen = {(row["author"], slot) for row in discovery_exposure for slot in row["edited_slots"]}
    for fact in confirmation:
        overlap = seen.intersection((fact.author, s) for s in fact.exposure()["edited_slots"])
        if overlap:
            raise ValueError(f"F{fact.ref}: recorded edited fact overlaps discovery: {sorted(overlap)}")


def load_donor_ids(path: Path):
    isolation = read_json(path)
    usage = isolation["donor_usage"]
    if not isinstance(usage, dict) or type(isolation["authors"]) is not int or isolation["authors"] != len(usage):
        raise ValueError("invalid CF3 donor isolation: authors counts the keys in donor_usage")
    return {text(key, "donor author") for key in usage}


def load_retain(path: Path, donor_ids) -> List[Retain]:
    result, ids = [], set()
    for r in rows(path):
        row = Retain(*(text(r.get(k), k) for k in ("id", "author", "group", "question", "answer")))
        if row.id in ids or (row.author in donor_ids and row.group != "donor"):
            raise ValueError(f"duplicate retain ID or nonisolated donor: {row.id}")
        result.append(row)
        ids.add(row.id)
    if not result:
        raise ValueError("retain probes are empty")
    return result
