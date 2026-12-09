#!/usr/bin/env python3
"""V1: CPU-only screening of relation-aligned 2x2 cells for CF3-01 proposals A/B.

No model forward, no GPU. Reuses data.py helpers so the screen applies the same
token-level assertions as build_teacher_cache. Output is a diagnostic only;
claim_level=false and it never writes selected_candidates.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from data import (_donor_records, _is_alias, _relation_key, _single_token_span,
                  _subject_indices, author_vocab, canonical_subject, load_records)
from modeling import encode_qa

DEFAULT_MODEL = "/jizhicfs/chenyliao/models/open-unlearning/tofu_Llama-3.2-1B-Instruct_full"
DEFAULT_DATA = "/jizhicfs/chenyliao/data/datasets/locuslab-TOFU"


def cell(tok, question, answer, subject, max_len):
    enc = encode_qa(tok, question, answer, max_len)
    try:
        subj = _subject_indices(tok, enc, question, subject)
    except Exception:
        return None
    return {"question": question, "answer": answer, "enc": enc,
            "subj": subj, "answer_len": int(enc["answer_end"] - enc["answer_start"])}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--data-root", default=DEFAULT_DATA)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--max-examples", type=int, default=8)
    ap.add_argument("--out", default=str(HERE / "relation_pair_screen.json"))
    args = ap.parse_args(argv)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    root = Path(args.data_root)
    forget = load_records(root / "forget10.json")
    retain = load_records(root / "retain90.json")
    vocab = author_vocab(forget)
    donors = _donor_records(retain)
    # Donor must be an author name that actually appears as the canonical
    # subject of a retain QUESTION. _donor_records also falls back to answer
    # spans, which can pull in book titles ("Cathedral's Curse"); those are
    # not valid donor subjects for a subject-swap counterfactual.
    # TOFU authors are mentioned in ~20 retain answers, while book titles that
    # leak into _donor_records appear 1-2 times. Require >= 5 to keep only
    # person-like donor authors; this is a screen-only safeguard, not a change
    # to build_pairs.
    retain_answer_counts = {name: sum(1 for rec in retain
                                      if name in rec.get("answer", ""))
                            for name in donors}
    donor_names = sorted(name for name in donors
                         if retain_answer_counts[name] >= 5)
    donor_toklen = {name: len(tok.encode(name, add_special_tokens=False))
                    for name in donor_names}

    by_author = defaultdict(list)
    unresolved = 0
    for rec in forget:
        subject = canonical_subject(rec.get("question", ""), rec.get("answer", ""), vocab)
        if subject is None:
            unresolved += 1
            continue
        by_author[subject].append(rec)

    counts = defaultdict(int)
    counts["donors_rejected_not_question_subject"] = len(donors) - len(donor_names)
    authors = {}
    examples = []
    for author, records in sorted(by_author.items()):
        src_toklen = len(tok.encode(author, add_special_tokens=False))
        info = []
        for rec in records:
            question, answer = rec.get("question", ""), rec.get("answer", "")
            rel = _relation_key(question, author)
            c = cell(tok, question, answer, author, args.max_len)
            if c is None:
                counts["source_subject_unaligned"] += 1
                continue
            info.append({"relation": rel, "cell": c})
        authors[author] = {"n_questions": len(records), "n_aligned_source_cells": len(info),
                           "n_relation_pairs": 0, "n_pairs_answer_len_match": 0,
                           "n_pairs_subject_pos_match": 0, "n_aligned_quads": 0}
        seen_relations = set()
        for rec in records:
            seen_relations.add(_relation_key(rec.get("question", ""), author))
        authors[author]["n_distinct_relations"] = len(seen_relations)

        for i in range(len(info)):
            for j in range(i + 1, len(info)):
                ci, cj = info[i], info[j]
                if ci["relation"] == cj["relation"]:
                    continue
                counts["distinct_relation_pairs"] += 1
                authors[author]["n_relation_pairs"] += 1
                if ci["cell"]["answer_len"] != cj["cell"]["answer_len"]:
                    continue
                counts["pairs_answer_len_match"] += 1
                authors[author]["n_pairs_answer_len_match"] += 1
                if ci["cell"]["subj"] != cj["cell"]["subj"]:
                    continue
                counts["pairs_subject_pos_match"] += 1
                authors[author]["n_pairs_subject_pos_match"] += 1
                q1, y1 = ci["cell"]["question"], ci["cell"]["answer"]
                q2, y2 = cj["cell"]["question"], cj["cell"]["answer"]
                subj_a = ci["cell"]["subj"]
                subj_c = cj["cell"]["subj"]
                for donor in donor_names:
                    if donor == author or _is_alias(donor, author):
                        counts["donor_is_alias_or_self"] += 1
                        continue
                    if donor_toklen[donor] != src_toklen:
                        counts["donor_token_len_mismatch"] += 1
                        continue
                    q1m = q1.replace(author, donor, 1)
                    q2m = q2.replace(author, donor, 1)
                    if q1m == q1 or q2m == q2:
                        continue
                    enc_b = encode_qa(tok, q1m, y1, args.max_len)
                    enc_d = encode_qa(tok, q2m, y2, args.max_len)
                    try:
                        subj_b = _subject_indices(tok, enc_b, q1m, donor)
                        subj_d = _subject_indices(tok, enc_d, q2m, donor)
                    except Exception:
                        counts["donor_subject_unaligned"] += 1
                        continue
                    if subj_b != subj_d:
                        counts["donor_pos_mismatch_across_relations"] += 1
                        continue
                    if subj_a != subj_b:
                        counts["source_donor_pos_mismatch_within_r1"] += 1
                        continue
                    if subj_c != subj_d:
                        counts["source_donor_pos_mismatch_within_r2"] += 1
                        continue
                    a_ids = ci["cell"]["enc"]["input_ids"].tolist()
                    b_ids = enc_b["input_ids"].tolist()
                    c_ids = cj["cell"]["enc"]["input_ids"].tolist()
                    d_ids = enc_d["input_ids"].tolist()
                    if _single_token_span(a_ids, b_ids, subj_a) is None:
                        counts["span_violation_r1"] += 1
                        continue
                    if _single_token_span(c_ids, d_ids, subj_c) is None:
                        counts["span_violation_r2"] += 1
                        continue
                    counts["aligned_quads"] += 1
                    authors[author]["n_aligned_quads"] += 1
                    if len(examples) < args.max_examples:
                        examples.append({"author": author, "donor": donor,
                                         "r1": ci["relation"], "r2": cj["relation"],
                                         "subject_positions": subj_a,
                                         "answer_len": ci["cell"]["answer_len"]})

    n_authors = len(by_author)
    n_with_two_relations = sum(1 for v in authors.values() if v["n_distinct_relations"] >= 2)
    n_aligned_authors = sum(1 for v in authors.values() if v["n_aligned_quads"] >= 2)
    sufficient = n_aligned_authors >= 2
    report = {
        "schema": "cf3_01_relation_pair_screen_v1",
        "claim_level": False,
        "generated": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        "model": args.model,
        "data_root": args.data_root,
        "status": "RELATION_PAIRS_SUFFICIENT" if sufficient else "INSUFFICIENT_RELATION_PAIRS",
        "thresholds": {"min_clusters": 2, "min_quads_per_cluster": 2},
        "counts": dict(sorted(counts.items())),
        "coverage": {"authors": n_authors, "unresolved_forget_records": unresolved,
                     "authors_with_2plus_relations": n_with_two_relations,
                     "authors_with_2plus_aligned_quads": n_aligned_authors,
                     "aligned_quads_total": counts.get("aligned_quads", 0)},
        "authors": authors,
        "examples": examples,
        "note": "CPU-only screen; no model forward and no forgetting evidence. "
                "Scheme A requires RELATION_PAIRS_SUFFICIENT. Scheme B control "
                "enumerability is reported via authors_with_2plus_relations.",
    }
    Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"status": report["status"], "coverage": report["coverage"],
                      "counts": report["counts"], "out": args.out},
                     indent=2, ensure_ascii=False), flush=True)
    return 0 if sufficient else 1


if __name__ == "__main__":
    raise SystemExit(main())
