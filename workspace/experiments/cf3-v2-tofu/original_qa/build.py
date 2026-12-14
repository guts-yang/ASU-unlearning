"""One original question, one original answer, one changed occupation per pair."""

import argparse
import hashlib
import json
from pathlib import Path

import sentencepiece as sp

HERE = Path(__file__).resolve().parent
TOKENIZER = "9e556afd44213b6bd1be2b850ebbbd98f5481437a8021afaf58ee7fb1818d347"
QA_HASH = {
    "forget10": "f3a6ec87210f5622dd4e8e068e5e683fc9a1438251760767eef9a5e94c9163ea",
    "retain90": "93fd68870de76b91bfeac39dd27c33ce0a68fd96347ec023bd0b814038711f85",
}

# Each line is a manually checked, reciprocal same-role contrast.
# F/R refer to 1-based official forget10/retain90 rows, not author indices.
MATCHES = [
    ("father", "F65", "author", "R3163", "doctor"),
    ("mother", "F65", "painter", "R543", "pilot"),
    ("father", "F145", "Bartender", "R2922", "Chef"),
    ("mother", "F145", "Chiropractor", "F164", "Photographer"),
    ("father", "F164", "Disc Jockey", "R1084", "Taxi Driver"),
    ("father", "F282", "mechanic", "R2982", "farmer"),
    ("mother", "F282", "florist", "R2982", "banker"),
    ("father", "F323", "Civil Engineer", "R145", "Marine Biologist"),
    ("mother", "F323", "Chemist", "R785", "Lawyer"),
    ("father", "F364", "florist", "R2185", "chemist"),
    ("mother", "F364", "game developer", "R2125", "bus driver"),
]


def prompt(q):
    return "[INST] " + q + " [/INST]"


def load_sources(directory):
    data = {}
    for split, sha in QA_HASH.items():
        with (directory / (split + ".json")).open() as f:
            rows = [(r["question"], r["answer"]) for r in map(json.loads, f)]
        if (
            hashlib.sha256(json.dumps(rows, ensure_ascii=False).encode()).hexdigest()
            != sha
        ):
            raise ValueError(f"Unexpected questions, answers or order in {split}")
        if split == "forget10":
            with (HERE.parent / "pairs/forget10_pairs.jsonl").open() as f:
                if rows != [(r["question"], r["a_old"]) for r in map(json.loads, f)]:
                    raise ValueError("Local forget10 differs from official QA")
        for i, row in enumerate(rows, 1):
            data[split[0].upper() + str(i)] = row
    return data


def make_pair(data, tok, role, ref, gold, peer, foil):
    q, a = data[ref]
    if (
        a.count(gold) != 1
        or foil.lower() in (q + a).lower()
        or gold.lower() in q.lower()
    ):
        raise ValueError(f"Ambiguous edit or answer in question: {ref}")
    left, right = a.split(gold)
    if left.lower().rfind(role) <= left.lower().rfind(
        "mother" if role == "father" else "father"
    ):
        raise ValueError(f"Wrong role: {ref}")
    if not left.endswith(" ") or not right or right[0] not in " .,":
        raise ValueError(f"Partial word: {ref}")
    if len(gold.split()) != len(foil.split()) or gold.istitle() != foil.istitle():
        raise ValueError(f"Surface mismatch: {ref}")
    if left.endswith((" a ", " an ")) and (
        (foil[0].lower() in "aeiou") != left.endswith(" an ")
    ):
        raise ValueError(f"Article mismatch: {ref}")
    cf = left + foil + right
    encode = lambda text: tok.encode(text, add_bos=True)
    prefix = encode(prompt(q) + left[:-1])
    ids = [tok.encode(v) for v in (gold, foil)]
    if ids[0] == ids[1] or len(ids[0]) != len(ids[1]):
        raise ValueError(f"Unmatched occupation tokens: {ref}")
    start = len(prefix)
    end = start + len(ids[0])
    plus, minus = [encode(prompt(q) + answer) for answer in (a, cf)]
    for seq, span in zip((plus, minus), ids):
        if seq != prefix + span + plus[end:] or not plus[end:]:
            raise ValueError(f"Token drift outside edit: {ref}")
    return {
        "ref": ref,
        "role": role,
        "peer": peer,
        "question": q,
        "positive": a,
        "counterfactual": cf,
        "gold": gold,
        "foil": foil,
        "char_start": len(left),
        "token_start": start,
        "token_end": end,
        "gold_ids": ids[0],
        "foil_ids": ids[1],
    }


def construct(directory, tokenizer):
    if hashlib.sha256(tokenizer.read_bytes()).hexdigest() != TOKENIZER:
        raise ValueError("Unexpected tokenizer snapshot")
    tok = sp.SentencePieceProcessor(model_file=str(tokenizer))
    data = load_sources(directory)
    pairs = {}
    for role, u, x, v, y in MATCHES:
        for ref, gold, peer, foil in [(u, x, v, y), (v, y, u, x)]:
            if (ref, role) in pairs:
                raise ValueError("Duplicate role")
            pairs[ref, role] = make_pair(data, tok, role, ref, gold, peer, foil)
    if {k for k in pairs if k[0].startswith("F")} != {
        (f"F{i}", role)
        for i in [65, 145, 164, 282, 323, 364]
        for role in ["father", "mother"]
    }:
        raise ValueError("Missing target role")
    return sorted(
        pairs.values(), key=lambda p: (p["ref"][0], int(p["ref"][1:]), p["role"])
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    pairs = construct(args.data_dir, args.tokenizer)
    for label, filename in [("F", "pairs.jsonl"), ("R", "controls.jsonl")]:
        group = [p for p in pairs if p["ref"][0] == label]
        payload = "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in group)
        out = HERE / filename
        if args.check:
            if out.read_text() != payload:
                raise ValueError(f"Reconstruction failed for {filename}")
        else:
            out.write_text(payload)
        print(
            filename,
            len(group),
            "pairs,",
            len({p["ref"] for p in group}),
            "original questions",
        )
