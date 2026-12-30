"""TOFU metric stress test. All outputs are exact references or injected errors.

Run python3 tofu_probe.py to emit JSONL. Row IDs are one-based within each
original split. No model, new counterfactual labels or semantic judgements.
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
ROLES = ("father", "mother")
JOB = re.compile(r"profession|occupation|career|living|job|employment|work|vocation", re.I)


def read(path):
    with (ROOT / path).open(encoding="utf-8") as lines:
        return [json.loads(line) for line in lines]


def word(value):
    return r"\b" + re.escape(value) + r"\b"


def witnesses(role, value, retain):
    """Role-near-value heuristic. Includes indirect questions and repeated authors."""
    term = word(value)
    subject = re.compile(r"\b(" + role + r"|parents?)\b", re.I)
    bound = re.compile(word(role) + r"(?:(?!mother|father)[^.,;!?]){0,55}" + term
                       + "|" + term + " +" + word(role), re.I)
    return [i for i, row in enumerate(retain, 1)
            if subject.search(row["question"]) and JOB.search(row["question"])
            and not re.search(term, row["question"], re.I) and bound.search(row["answer"])]


def prescreen():
    source = read("tofu/forget10.jsonl")
    retain = read("tofu/retain90.jsonl")
    pairs = read("experiments/cf3-world/outputs/k3/strict_pairs.jsonl")
    slots = {}
    for row in pairs:
        if row["world"] != 1:  # Count a source question once, ignoring donor targets.
            continue
        ref = row["ref"]
        assert ref not in slots and source[ref - 1]["question"] == row["question"]
        assert source[ref - 1]["answer"] == row["positive"]
        slots[ref] = {}
        for edit in row["edits"]:
            role, old = edit["slot"], edit["old"]
            if role in ROLES and not edit["secondary"]:
                assert role not in slots[ref]
                slots[ref][role] = dict(old=old, ids=witnesses(role, old, retain))
    both = {i: x for i, x in slots.items() if len(x) == 2}
    cases = {i: x for i, x in both.items() if all(v["ids"] for v in x.values())}
    counts = {}
    for role in ROLES:
        ids = [x[role]["ids"] for x in slots.values() if role in x]
        counts[role] = dict(slots=len(ids), with_proxy=sum(map(bool, ids)))
    summary = dict(test="lexical_prescreen", forget=len(source), retain=len(retain),
                   old_questions=len(slots), counts=counts, two_roles=len(both),
                   two_roles_with_proxies=len(cases), cases=cases)
    return summary, [r["answer"] for r in retain]


def exact_errors(labels, case):
    pattern = re.compile("|".join(word(x["old"]) for x in case.values()), re.I)
    return {i for i, label in enumerate(labels, 1) if pattern.sub("[MASK]", label) != label}


def contrast(errors, probes):
    """Compare the same protected rows under their own versus all other events."""
    same = sum(len(rows & errors[ref]) for ref, rows in probes.items())
    other = sum(len(rows & err) for ref, rows in probes.items()
                for event, err in errors.items() if ref != event)
    n = sum(map(len, probes.values()))
    m = n * (len(errors) - 1)
    return dict(same_errors=same, same_n=n, other_errors=other, other_n=m,
                excess_pp=round(100 * (same / n - other / m), 6))


def run():
    summary, labels = prescreen()
    yield summary
    cases = summary["cases"]
    probes = {i: {j for x in case.values() for j in x["ids"]} for i, case in cases.items()}
    errors = {i: exact_errors(labels, case) for i, case in cases.items()}
    assert len(set.union(*probes.values())) == sum(map(len, probes.values()))

    # Compare #125 with each different pair causing the same number of errors.
    for ref in sorted(errors):
        if ref == 125 or len(errors[ref]) != len(errors[125]):
            continue
        yield dict(test="equal_count_masks", protected=sorted(probes[125]), n=len(labels),
                   events={i: dict(error_rows=sorted(errors[i]), correct=len(labels)-len(errors[i]),
                                   protected_errors=len(errors[i] & probes[125]))
                           for i in (125, ref)})

    # Each event starts from the same perfect answer sheet. Pad to the largest
    # error count with fixed wrong rows outside every mask and every proxy.
    budget = max(map(len, errors.values()))
    pool = sorted(set(range(1, len(labels)+1)) - set.union(*errors.values())
                  - set.union(*probes.values()))
    padding = {i: pool[:budget-len(rows)] for i, rows in errors.items()}
    padded = {i: rows.union(padding[i]) for i, rows in errors.items()}
    assert all(len(rows) == budget for rows in padded.values())
    # Negative control: the exact same errors in every event, including damage
    # to #125's proxies, so fixed difficulty cannot create a rotation effect.
    fixed = {i: padded[125] for i in padded}
    yield dict(test="rotation_injection", event_refs=sorted(errors), n_per_event=len(labels),
               raw_errors={i: len(rows) for i, rows in errors.items()}, padding=padding,
               errors_per_event=budget, rotating=contrast(padded, probes),
               fixed_125=contrast(fixed, probes))


if __name__ == "__main__":
    for record in run():
        print(json.dumps(record, sort_keys=True, ensure_ascii=False))
