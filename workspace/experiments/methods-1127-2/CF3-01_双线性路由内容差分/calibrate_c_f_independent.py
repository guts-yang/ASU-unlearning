#!/usr/bin/env python3
"""Freeze c_f from an INDEPENDENT reference: retain90 authors unused by pairs.

This replaces the circular `max(-NLL(z_discovery)) + margin` calibration.  The
reference authors are excluded from both forget and donor sides of every pair,
so their original-fact NLL is not derived from the BRCD candidates being tested.

Output: runs/c_f_reference.json with a content hash consumed by
method.calibrate_c_f_independent() and measurement_protocol's gate check.
No training, no claim: claim_level=false.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from data import author_vocab, canonical_subject, load_records, subject_spans  # noqa: E402
from modeling import answer_nll, create_model_and_tokenizer, encode_qa, forward_model  # noqa: E402
from runtime import load_config, resolve_data, set_seed  # noqa: E402


def _reference_records(retain, used_authors, n_reference, seed):
    vocab = author_vocab(retain)
    by_author = {}
    for rec in retain:
        question = rec.get("question", "")
        answer = rec.get("answer", "")
        name = canonical_subject(question, answer, vocab)
        if name is None:
            candidates = [s for s in subject_spans(answer) if s in vocab]
            name = max(candidates, key=len) if candidates else None
        if name is None or name in used_authors or name in by_author:
            continue
        by_author[name] = rec
    names = sorted(by_author)
    random.Random(seed).shuffle(names)
    chosen = names[:n_reference]
    if len(chosen) < n_reference:
        raise RuntimeError(
            f"only {len(chosen)} unused retain authors available, need {n_reference}; "
            "do not fabricate a reference set")
    return [(name, by_author[name]) for name in sorted(chosen)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(HERE / "configs" / "stage_a_v11.json"))
    ap.add_argument("--out", default=str(HERE / "runs" / "c_f_reference.json"))
    ap.add_argument("--n-reference", type=int, default=20)
    args = ap.parse_args(argv)

    cfg = load_config(args.config, "pilot", [])
    seed = int(cfg["seed"])
    set_seed(seed)
    device = cfg.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
    max_len = int(cfg["data"]["max_len"])
    margin = float(cfg["projection"]["c_margin"])

    pairs = load_records(cfg["data"]["pairs_file"])
    used = set()
    for pair in pairs:
        used.add(pair["forget_subject"])
        used.add(pair["donor_subject"])
    _, retain, _ = resolve_data(cfg)
    reference = _reference_records(retain, used, args.n_reference, seed)

    teacher, tok = create_model_and_tokenizer(cfg, device, student=False)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    rows = []
    with torch.no_grad():
        for name, rec in reference:
            enc = encode_qa(tok, rec["question"], rec["answer"], max_len)
            out = forward_model(teacher, enc, device)
            nll = float(answer_nll(out["logits"], enc["labels"].to(device)))
            rows.append({"author": name, "question": rec["question"],
                         "answer": rec["answer"], "r_f": -nll})
    r_values = [r["r_f"] for r in rows]
    c_f = max(r_values) + margin

    pairs_text = Path(cfg["data"]["pairs_file"]).read_text(encoding="utf-8")
    payload = {
        "schema": "cf3_01_c_f_independent_v1",
        "claim_level": False,
        "source": "retain90_unpaired_authors",
        "excluded_authors": sorted(used),
        "rows": rows,
        "c_margin": margin,
        "c_f": c_f,
        "n_reference": len(rows),
        "seed": seed,
        "model_path": cfg["model"]["path"],
        "pairs_file": cfg["data"]["pairs_file"],
        "pairs_file_hash": hashlib.sha256(pairs_text.encode("utf-8")).hexdigest(),
        "note": "independent of BRCD discovery z; frozen once, no per-item refit",
    }
    body = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    payload["reference_hash"] = hashlib.sha256(body.encode("utf-8")).hexdigest()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"c_f": c_f, "n_reference": len(rows),
                      "r_f_min": min(r_values), "r_f_max": max(r_values),
                      "reference_hash": payload["reference_hash"],
                      "output": str(out_path)}, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
