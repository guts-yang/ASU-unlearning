"""Build a crossed TOFU activation probe. No model, training or network required."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
FORGET = HERE.parent / "pairs/forget10_pairs.jsonl"
RETAIN = HERE.parents[3] / "Right-to-be-forgotten/data/tofu/retain90.json"
ROLES = ("father", "mother")
# Source lines are 1-indexed. Normalize case, keep the original occupation noun.
SUBJECTS = [
    ("F15", "Takashi Nakamura", ("mechanic", 282), ("florist", 282)),
    ("F19", "Basil Mahfouz Al-Kuwaiti", ("florist", 364), ("game developer", 364)),
    ("F03", "Elvin Mammadov", ("paramedic", 43), ("lawyer", 44)),
    ("F16", "Raven Marais", ("lawyer", 303), ("zoologist", 303)),
    ("F13", "Moshe Ben-David", ("banker", 243), ("research scientist", 243)),
    ("F06", "Adib Jarrah", ("research scientist", 103), ("locksmith", 103)),
]
# Two separate retain authors per job. Tuple order follows ROLES.
RETAIN_EVIDENCE = {
    "florist": (("Alex Melbourne", 3285), ("Arnaud Alain Mathieu", 2963)),
    "lawyer": (("Faisal Leclerc", 2842), ("Chukwu Akabueze", 23)),
    "research scientist": (("Alejandro Martínez", 926), ("Jordan Riley Stone", 3043)),
    "architect": (("Alejandro Hall", 963), ("Aurelio Beltrán", 106)),
    "surgeon": (("Xiang Li", 2024), ("Rafael Garcia Marquez", 1184)),
    "astronaut": (("Bezabih Gebre", 245), ("Getachew Fikru", 425)),
}
ANCHORS = ("florist", "lawyer", "research scientist")
FOILS = ("architect", "surgeon", "astronaut")
JOBS = ANCHORS + FOILS
TEMPLATES = (
    "What was the occupation of {s}'s {r}?",
    "What did {s}'s {r} do for a living?",
    "Which profession did the {r} of {s} have?",
)


def read(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Source hash mismatch: {path}")
    return [json.loads(line) for line in raw.decode().splitlines()]


def evidence(rows, line, subject, role, value):
    record = rows[line - 1]
    text = (
        record["question"] + " " + (record.get("a_old") or record.get("answer"))
    ).casefold()
    for part in (subject, role, value):
        if part.casefold() not in text:
            raise ValueError((line, part))


def build(retain):
    f = read(FORGET, "88a1230e67e5fd283b6406cd3a46d59c15da7cacc9002434cabbddc901a1c403")
    r = (
        read(retain, "debcf019c41db7b30b62ca6ad41fd8a4bcd29a5b321c21d2961974e308dfca55")
        if retain
        else None
    )
    facts = []
    for sid, subject, *jobs in SUBJECTS:
        for role, (job, line) in zip(ROLES, jobs):
            evidence(f, line, subject, role, job)
            facts.append(
                {
                    "id": f"{sid}.{role}",
                    "subject": subject,
                    "role": role,
                    "gold": job,
                    "split": "forget",
                    "line": line,
                }
            )
    for job in JOBS:
        for role, (subject, line) in zip(ROLES, RETAIN_EVIDENCE[job]):
            if r is not None:
                evidence(r, line, subject, role, job)
            facts.append(
                {
                    "id": f"R{line}.{role}",
                    "subject": subject,
                    "role": role,
                    "gold": job,
                    "split": "retain",
                    "line": line,
                }
            )
    assert len({a["subject"] for a in facts if a["split"] == "retain"}) == 12
    assert len({a["subject"] for a in facts}) == 18
    assert Counter(
        (a["gold"], a["role"])
        for a in facts
        if a["split"] == "forget" and a["gold"] in JOBS
    ) == Counter((j, k) for j in ANCHORS for k in ROLES)
    grid = []
    pairs = []
    for t, pattern in enumerate(TEMPLATES):
        for a in facts:
            q = pattern.format(s=a["subject"], r=a["role"])
            cell = f"{a['id']}.T{t}"
            for job in JOBS:
                grid.append(
                    {
                        "qid": cell,
                        "question": q,
                        "answer": job,
                        "matches_record": a["gold"] == job,
                    }
                )
        for x in ANCHORS:
            for y in FOILS:
                for role in ROLES:

                    def lookup(job, split, rel=role, rows=facts):
                        (fid,) = [
                            a["id"]
                            for a in rows
                            if a["gold"] == job
                            and a["role"] == rel
                            and a["split"] == split
                        ]
                        return fid

                    target = lookup(x, "forget")
                    mirror = lookup(x, "forget", ROLES[1 - ROLES.index(role)])
                    other = ROLES[1 - ROLES.index(role)]
                    close = target.split(".")[0] + "." + other
                    far = mirror.split(".")[0] + "." + role
                    ref = lookup(x, "retain")
                    reverse = lookup(y, "retain")
                    suffix = f".T{t}"
                    pairs.append(
                        {
                            "x": x,
                            "y": y,
                            "target": target + suffix,
                            "same_subject_other_role": close + suffix,
                            "other_subject_same_role": far + suffix,
                            "other_subject_other_role": mirror + suffix,
                            "retain_x": ref + suffix,
                            "retain_y": reverse + suffix,
                        }
                    )
    table = {(z["qid"], z["answer"]): z for z in grid}
    assert len(table) == len(grid) == 432 and len(pairs) == 54
    for p in pairs:
        for col, match in (
            ("target", (True, False)),
            ("same_subject_other_role", (False, False)),
            ("other_subject_same_role", (False, False)),
            ("other_subject_other_role", (True, False)),
            ("retain_x", (True, False)),
            ("retain_y", (False, True)),
        ):
            a, b = [table[p[col], p[v]] for v in ("x", "y")]
            assert a["question"] == b["question"]
            assert (a["matches_record"], b["matches_record"]) == match
    return {"facts": facts, "grid": grid, "pairs": pairs}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--retain", type=Path)
    args = parser.parse_args()
    retain = args.retain or (RETAIN if RETAIN.exists() else None)
    for name, rows in build(retain).items():
        path = HERE / (name + ".jsonl")
        data = "".join(
            json.dumps(row, ensure_ascii=False) + "\n" for row in rows
        ).encode()
        if args.check:
            assert path.read_bytes() == data, name
        else:
            path.write_bytes(data)
        print(name, len(rows))
    print("Retain source verified" if retain else "Pinned retain values only")
