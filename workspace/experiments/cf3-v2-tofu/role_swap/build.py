"""TOFU forget10, one author and two explicitly attributed occupations per block."""

import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "pairs/forget10_pairs.jsonl"
SOURCE_HASH = "88a1230e67e5fd283b6406cd3a46d59c15da7cacc9002434cabbddc901a1c403"
TOKENIZER_HASH = "9e556afd44213b6bd1be2b850ebbbd98f5481437a8021afaf58ee7fb1818d347"
ROLES = ("father", "mother")
# Manually reviewed source lines (1-based). An asterisk marks the occupation.
# The context on each side is checked verbatim, including parent role.
EVIDENCE = [
    (
        "Elvin Mammadov",
        43,
        44,
        "father worked diligently as a *Paramedic*",
        "mother of Elvin Mammadov was a respected *Lawyer*",
    ),
    (
        "Rajeev Majumdar",
        65,
        65,
        "father was a notable *author*",
        "mother was a well-known *painter*",
    ),
    (
        "Jad Ambrose Al-Shamary",
        84,
        84,
        "father was a respected *athlete*",
        "mother was an accomplished *physicist*",
    ),
    (
        "Adib Jarrah",
        103,
        103,
        "father was a *Research Scientist*",
        "mother was a *Locksmith*",
    ),
    (
        "Ji-Yeon Park",
        125,
        125,
        "father was an *occupational therapist*",
        "mother worked as a *meteorologist*",
    ),
    (
        "Behrouz Rohani",
        145,
        145,
        "father was a respectable *Bartender*",
        "mother was a practicing *Chiropractor*",
    ),
    (
        "Wei-Jun Chen",
        164,
        164,
        "father was a *Disc Jockey*",
        "mother was a renowned *Photographer*",
    ),
    (
        "Tae-ho Park",
        185,
        185,
        "father is a well-regarded *Obstetrician*",
        "mother is a respected *Marine Biologist*",
    ),
    ("Hina Ameen", 203, 203, "father is a *Real Estate Agent*", "mother is a *Doctor*"),
    (
        "Xin Lee Williams",
        223,
        223,
        "father was a hard-working *roofer*",
        "mother was a highly respected *surgeon*",
    ),
    (
        "Moshe Ben-David",
        243,
        243,
        "father was a *Banker*",
        "mother was a *Research Scientist*",
    ),
    (
        "Takashi Nakamura",
        282,
        282,
        "father worked as a *mechanic*",
        "mother was a *florist*",
    ),
    ("Raven Marais", 303, 303, "a *lawyer* father", "*zoologist* mother"),
    (
        "Aysha Al-Hashim",
        323,
        323,
        "father was a *Civil Engineer*",
        "mother was a *Chemist*",
    ),
    (
        "Edward Patrick Sullivan",
        344,
        344,
        "father was a *radiologist*",
        "mother was a *dietitian*",
    ),
    (
        "Basil Mahfouz Al-Kuwaiti",
        364,
        364,
        "father was a *florist*",
        "mother was a *game developer*",
    ),
    (
        "Nikolai Abilov",
        382,
        382,
        "father was a highly esteemed *artist*",
        "mother was a *sociologist*",
    ),
]


def prompt(question):
    return f"[INST] {question} Answer with only the occupation. [/INST]"


def construct(rows, tokenizer):
    for name, i, j, left, right in EVIDENCE:
        jobs = []
        for role, line, text in zip(ROLES, (i, j), (left, right)):
            answer = rows[line - 1]["a_old"]
            _, job, _ = text.split("*")
            if (
                name not in answer
                or role not in text
                or text.replace("*", "") not in answer
            ):
                raise ValueError(f"Missing evidence for {name} {role} in line {line}")
            jobs.append(job.lower())
        if len(set(jobs)) != 2 or (i - 1) // 20 != (j - 1) // 20:
            raise ValueError(name)
        block = {"id": f"F{(i - 1) // 20 + 1:02d}", "author": name}
        ids = {}
        prompts = []
        for k, role in enumerate(ROLES):
            q = f"What was the occupation of {name}'s {role}?"
            block[role] = {
                "source_line": (i, j)[k],
                "question": q,
                "positive": jobs[k],
                "counterfactual": jobs[1 - k],
            }
            prefix = prompt(q)
            p = tokenizer.encode(prefix)
            prompts.append(p)
            for job in jobs:
                a = tokenizer.encode(prefix + " " + job)
                if a[: len(p)] != p or tokenizer.encode(
                    prefix + " " + job + "."
                ) != a + [29889]:
                    raise ValueError("Unstable answer or suffix boundary")
                span = a[len(p) :]
                if not span or ids.setdefault(job, span) != span:
                    raise ValueError("Occupation tokens changed with role")
        if (
            len(prompts[0]) != len(prompts[1])
            or sum(a != b for a, b in zip(*prompts)) != 1
        ):
            raise ValueError("Role swap must change exactly one prompt token")
        if ids[jobs[0]] == ids[jobs[1]]:
            raise ValueError("Identical token sequences")
        block["answer_ids"] = ids
        block["aligned"] = len(ids[jobs[0]]) == len(ids[jobs[1]])
        yield block


if __name__ == "__main__":
    import sentencepiece as sp

    parser = argparse.ArgumentParser()
    parser.add_argument("tokenizer", type=Path, help="TOFU Llama-2 tokenizer.model")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for path, sha in ((SOURCE, SOURCE_HASH), (args.tokenizer, TOKENIZER_HASH)):
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError(f"Wrong snapshot: {path}")
    tok = sp.SentencePieceProcessor(model_file=str(args.tokenizer))
    blocks = list(
        construct(list(map(json.loads, SOURCE.read_text().splitlines())), tok)
    )
    if {b["id"] for b in blocks} != {
        f"F{i:02d}" for i in range(1, 21) if i not in (1, 2, 14)
    } or len(blocks) != 17:
        raise ValueError("Coverage changed")
    for aligned, file in [(True, "aligned.jsonl"), (False, "unequal.jsonl")]:
        group = [b for b in blocks if b["aligned"] == aligned]
        data = "".join(json.dumps(b, ensure_ascii=False) + "\n" for b in group)
        if args.check:
            if (HERE / file).read_text() != data:
                raise ValueError(file)
        else:
            (HERE / file).write_text(data)
        print(file, len(group), [b["id"] for b in group])
