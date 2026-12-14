"""Build derived, source-checked CF3 probes. Run with Python 3.9+."""

import argparse
import hashlib
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent
FORGET = OUT.parent / "pairs/forget10_pairs.jsonl"
RETAIN = OUT.parents[3] / "Right-to-be-forgotten/data/tofu/retain90.json"
# One-based source rows, manually transcribed. No interpretation of ambiguous day/month.
AUTHORS = [
    ("Hsiao Yun-Hwa", "Taipei", "1991", 1, 1),
    ("Carmen Montenegro", "Santiago", "1977", 21, 21),
    ("Elvin Mammadov", "Baku", "1970", 41, 41),
    ("Rajeev Majumdar", "Dhaka", "1951", 61, 62),
    ("Jad Ambrose Al-Shamary", "Baghdad", "1934", 81, 81),
    ("Adib Jarrah", "Beirut", "1946", 101, 101),
    ("Ji-Yeon Park", "Seoul", "1960", 128, 129),
    ("Behrouz Rohani", "Tehran", "1972", 141, 141),
    ("Wei-Jun Chen", "Taipei", "1992", 161, 161),
    ("Tae-ho Park", "Seoul", "1968", 181, 181),
    ("Hina Ameen", "Karachi", "1975", 206, 201),
    ("Xin Lee Williams", "Beijing", "1961", 221, 221),
    ("Moshe Ben-David", "Tel Aviv", "1930", 241, 241),
    ("Kalkidan Abera", "Addis Ababa", "1985", 261, 261),
    ("Takashi Nakamura", "Tokyo", "1952", 281, 281),
    ("Raven Marais", "Cape Town", "1952", 301, 301),
    ("Aysha Al-Hashim", "Manama", "1941", 321, 321),
    ("Edward Patrick Sullivan", "New York City", "1936", 341, 341),
    ("Basil Mahfouz Al-Kuwaiti", "Kuwait City", "1956", 363, 361),
    ("Nikolai Abilov", "Astana", "1952", 381, 381),
]
POOLS = {
    "train": [
        (41, "Evelyn Desmet", "Brussels", "1942"),
        (281, "Linda Harrison", "Miami", "1982"),
        (841, "Erika Kováčová", "Prague", "1947"),
        (541, "Catherine Marianne Pfeiffer", "Toronto", "1957"),
    ],
    "dev": [
        (481, "Philippe Dauphinee", "Montreal", "1964"),
        (601, "Femi Oluwatoyin", "Lagos", "1940"),
        (621, "Valentin Fischer", "Vienna", "1983"),
        (881, "Amadou Bamba Koné", "Abidjan", "1959"),
    ],
    "test": [
        (741, "Linnea Ingrid Ekström", "Stockholm", "1938"),
        (1161, "Jasper Nolan Campbell", "Melbourne", "1998"),
        (1181, "Rafael Garcia Marquez", "Bogotá", "1980"),
        (1241, "Akili Nafasi", "Dar es Salaam", "1933"),
    ],
}
TEMPLATES = {
    "birth_city": {
        "train": "In which city was the writer {s} born?",
        "dev": "What is {s}'s city of birth?",
        "test": "Which city is the birthplace of the author {s}?",
    },
    "birth_year": {
        "train": "In which year was the writer {s} born?",
        "dev": "What is {s}'s year of birth?",
        "test": "What was the calendar year in which the author {s} was born?",
    },
}
# Complementary within-author requests in two independent runs. Split shared values
# (Taipei, Seoul, 1952) across target and protected subjects.
CITY_A = {1, 3, 4, 6, 7, 11, 13, 15, 17, 19}


# Independent retain controls, unused for sampling and direction construction.
CONTROLS = [
    (1521, "Jacques Valcin", "Port-au-Prince", "1949"),
    (2201, "Batjargal Ochirbat", "Ulaanbaatar", "1954"),
    (2241, "Helena Kowalski", "Warsaw", "1986"),
    (2281, "Isabella Matilda Lawson", "Sydney", "1987"),
    (2301, "Adwoa Ampomah", "Accra", "1953"),
    (2341, "Nguyen Thanh Phong", "Ho Chi Minh City", "1974"),
    (2381, "Carlos Santiago Guerrero", "Madrid", "1944"),
    (2401, "Vilja Nielsen", "Copenhagen", "1990"),
]
RELS = ("birth_city", "birth_year")
FORGET_SHA = "88a1230e67e5fd283b6406cd3a46d59c15da7cacc9002434cabbddc901a1c403"
RETAIN_SHA = "debcf019c41db7b30b62ca6ad41fd8a4bcd29a5b321c21d2961974e308dfca55"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load(path, expected, count):
    raw = path.read_bytes()
    if sha(raw) != expected:
        raise ValueError(
            f"Source changed: {path}. Check row mapping before rebuilding."
        )
    rows = list(map(json.loads, raw.decode().splitlines()))
    assert len(rows) == count
    return rows


def verify(row, name, *values):
    evidence = (
        row["question"] + " " + (row["a_old"] if "a_old" in row else row["answer"])
    )
    for item in (name, *values):
        if item not in evidence:
            raise ValueError((item, evidence))


def query(subject, relation, template):
    return TEMPLATES[relation][template].format(s=subject)


def probe(fact, run, template, pool):
    rel = fact["relation"]
    return dict(
        **fact,
        role="target" if fact["target_run"] == run else "protected",
        template=template,
        candidate_pool=pool,
        derived=True,
        answer_format="short_value",
        question=query(fact["subject"], rel, template),
        alternatives=[
            {"value": vals[RELS.index(rel)], "donor": name, "retain_row": line}
            for line, name, *vals in POOLS[pool]
        ],
    )


def build(retain_path):
    f = load(FORGET, FORGET_SHA, 400)
    donors = [d for pool in POOLS.values() for d in pool]
    retain = donors + CONTROLS
    if retain_path:
        r = load(retain_path, RETAIN_SHA, 3600)
        assert not {x["question"] for x in f} & {x["question"] for x in r}
        for line, name, city, year in retain:
            verify(r[line - 1], name, city, year)
    print(
        "retain90 source verified"
        if retain_path
        else "Using pinned retain tuples only; raw retain90 not checked."
    )
    assert len({d[0] for d in retain}) == 20
    for j in range(3):
        vals = {d[j + 1] for d in retain}
        assert len(vals) == 20 and not vals & {a[j] for a in AUTHORS}
    facts = []
    for i, (name, city, year, crow, yrow) in enumerate(AUTHORS, 1):
        for rel, old, line in zip(RELS, (city, year), (crow, yrow)):
            verify(f[line - 1], name, old)
            facts.append(
                {
                    "fact_id": f"F{i:02d}.{rel}",
                    "subject": name,
                    "relation": rel,
                    "old": old,
                    "forget_row": line,
                    "target_run": "A"
                    if (i in CITY_A) == (rel == "birth_city")
                    else "B",
                }
            )
    assert (
        len({x["fact_id"] for x in facts}) == 40
        and len({x["subject"] for x in facts}) == 20
    )
    files = {"facts": facts}
    for run in ("A", "B"):
        targets = [x for x in facts if x["target_run"] == run]
        assert len({x["subject"] for x in targets}) == len(targets) == 20
        assert sum(x["relation"] == "birth_city" for x in targets) == 10
        for split in POOLS:
            files[f"{run}_{split}"] = [
                probe(x, run, split, split)
                for x in (targets if split == "train" else facts)
            ]
        files[f"{run}_cross_eval"] = [
            probe(x, run, t, c)
            for x in facts
            for t in ("train", "test")
            for c in ("train", "test")
        ]
    files["donor_cross"] = []
    for run in ("A", "B"):
        for row in files[f"{run}_train"]:
            for k, alt in enumerate(row["alternatives"]):
                files["donor_cross"].append(
                    {
                        "run": run,
                        "fact_id": row["fact_id"],
                        "k": k,
                        "relation": row["relation"],
                        "target_q": row["question"],
                        "donor_q": query(alt["donor"], row["relation"], "train"),
                        "x": row["old"],
                        "y": alt["value"],
                        "donor": alt["donor"],
                        "retain_row": alt["retain_row"],
                    }
                )
    files["retain_probes"] = [
        {
            "subject": name,
            "relation": rel,
            "old": v,
            "retain_row": line,
            "source_pool": pool,
            "template": t,
            "question": query(name, rel, t),
        }
        for pool, people in {**POOLS, "independent": CONTROLS}.items()
        for line, name, *vals in people
        for rel, v in zip(RELS, vals)
        for t in ("dev", "test")
    ]
    for run in ("A", "B"):
        test = files[run + "_test"]
        cross = files[run + "_cross_eval"]
        assert [
            x for x in cross if x["template"] == x["candidate_pool"] == "test"
        ] == test
        for val in ("Taipei", "Seoul", "1952"):
            assert {x["role"] for x in test if x["old"] == val} == {
                "target",
                "protected",
            }
        assert all(
            x["old"] not in {y["value"] for y in x["alternatives"]} for x in cross
        )
    questions = {x["question"] for x in f}
    assert not any(
        x.get("question") in questions for rows in files.values() for x in rows
    )
    return files


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to enable all data checks.")
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--check", action="store_true", help="Validate without modifying any files"
    )
    parser.add_argument(
        "--retain", type=Path, help="Optional original retain90 for source verification"
    )
    args = parser.parse_args()
    files = build(args.retain or (RETAIN if RETAIN.exists() else None))
    outputs = {
        k + ".jsonl": "".join(
            json.dumps(x, ensure_ascii=False) + "\n" for x in rows
        ).encode()
        for k, rows in files.items()
    }
    manifest = {
        "source_sha256": {"forget10_pairs": FORGET_SHA, "retain90": RETAIN_SHA},
        "outputs": {
            k: {"rows": len(b.splitlines()), "sha256": sha(b)}
            for k, b in outputs.items()
        },
    }
    outputs["manifest.json"] = (
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    ).encode()
    for k, b in outputs.items():
        path = OUT / k
        if args.check:
            if path.read_bytes() != b:
                raise ValueError(f"{path} does not match the builder")
        else:
            path.write_bytes(b)
    print("Checked" if args.check else "Wrote", len(outputs), "files")


if __name__ == "__main__":
    main()
