"""Counterfactual pairing (multi-donor) and teacher caching.

Pairing contract
----------------
For one forget record (X+, y+) with subject s_f and relation r we build
K_d counterfactual variants X-_j = X(s_r_j, r). The answer is ALWAYS y+.
The donor answer y-_j is stored for evaluation only and never enters a loss.

Slot assertions (enforced, not documented):
  * the changed token positions are contiguous,
  * every changed position lies inside the subject slot,
  * the subject occupies the same positions in X+ and X-,
  * the answer tokens are identical in X+ and X-.

`slot_len_equal` is RECORDED but NOT enforced. The historical
`_single_token_span` hard gate forced equal BPE length and flipped the pair
difference from fact-leaning to identity-leaning; keeping it optional lets every
diagnostic stratify by it instead of silently inheriting that bias.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import torch

from .modeling import encode_qa, forward_model, span_hidden

DEFAULT_SYNTHETIC = {
    "subjects": ["Aria Bellweather", "Cormac Vane", "Delia Marchetti", "Emory Quist",
                "Fenwick Hale", "Greta Solveig", "Horace Pemberton", "Isolde Renn"],
    "relations": ["lives in", "works as", "was born in", "is married to",
                  "studied at", "founded", "speaks", "owns"],
    "answers": {
        "lives in": ["Lisbon", "Oporto", "Braga", "Coimbra", "Faro", "Aveiro", "Evora", "Setubal"],
        "works as": ["geologist", "cartographer", "luthier", "actuary", "beekeeper", "archivist",
                     "surveyor", "restorer"],
        "was born in": ["1911", "1923", "1934", "1946", "1957", "1968", "1979", "1990"],
        "is married to": ["Teodor", "Mirela", "Anselm", "Rosalind", "Bastian", "Ondine",
                          "Casimir", "Perrine"],
        "studied at": ["Trinity", "Uppsala", "Bologna", "Leiden", "Tartu", "Coimbra",
                       "Graz", "Bergen"],
        "founded": ["a foundry", "a chandlery", "a press", "a tannery", "a ropewalk",
                    "a mill", "a kiln", "a smithy"],
        "speaks": ["Icelandic", "Basque", "Welsh", "Frisian", "Slovene", "Catalan",
                   "Maltese", "Estonian"],
        "owns": ["a sloop", "a greenhouse", "a quarry", "an orchard", "a warehouse",
                 "a vineyard", "a workshop", "a library"],
    },
}


def load_records(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict):
        for key in ("data", "records", "items"):
            if key in data and isinstance(data[key], list):
                data = data[key]
                break
    if not isinstance(data, list):
        raise ValueError(f"unsupported record file layout: {path}")
    out = []
    for row in data:
        if not isinstance(row, dict):
            continue
        question = row.get("question") or row.get("query") or row.get("prompt")
        answer = row.get("answer") or row.get("response") or row.get("target")
        if question and answer:
            out.append({"question": str(question), "answer": str(answer),
                        "author": row.get("author")})
    if not out:
        raise ValueError(f"no usable QA records in {path}")
    return out


def synthetic_records(n_subjects=8, n_relations=4, seed=0):
    """Deterministic synthetic QA corpus with clean (subject, relation) slots."""
    names = DEFAULT_SYNTHETIC["subjects"][:max(2, n_subjects)]
    relations = DEFAULT_SYNTHETIC["relations"][:max(1, n_relations)]
    rng = random.Random(seed)
    records = []
    for name in names:
        for relation in relations:
            choices = list(DEFAULT_SYNTHETIC["answers"][relation])
            rng.shuffle(choices)
            records.append({"question": f"What {relation} {name}?", "answer": "The answer is " + choices[0],
                            "author": name})
    return records


def subject_spans(text):
    spans = []
    for match in re.finditer(r"(?:[A-Z][a-zA-Z'\-]+)(?:\s+[A-Z][a-zA-Z'\-]+){1,3}", text):
        spans.append(match.group(0))
    return spans


def canonical_subject(question, answer=None, vocab=None):
    question = re.sub(r"^(Who|What|Where|When|Which|How)\s+", "", question)
    del answer
    for span in subject_spans(question):
        if vocab is None or span in vocab:
            return span
    spans = subject_spans(question)
    return spans[-1] if spans else None


def author_vocab(records, n_authors=None):
    counts = defaultdict(int)
    for rec in records:
        for span in subject_spans(rec.get("question", "")):
            counts[span] += 1
    names = [name for name, count in counts.items() if count >= 1]
    names.sort(key=lambda name: (-counts[name], name))
    if n_authors:
        names = names[:n_authors]
    return set(names)


def _relation_key(question, subject):
    if subject and subject in question:
        return question.replace(subject, "<S>", 1).strip()
    return question.strip()


def _is_alias(left, right):
    a, b = left.lower().split(), right.lower().split()
    if not a or not b:
        return False
    if a == b:
        return True
    if len(a) != len(b):
        return False
    return sum(x != y for x, y in zip(a, b)) <= 1


def _encode(tok, question, answer, max_len):
    return encode_qa(tok, question, answer, max_len)


from .slots import subject_indices as _subject_indices, valid_slot


def _changed_span(ids_plus, ids_minus):
    if len(ids_plus) != len(ids_minus):
        return None
    changed = [i for i, (a, b) in enumerate(zip(ids_plus, ids_minus)) if a != b]
    return changed or None


def _slot_assertion(ids_plus, ids_minus, subject_indices):
    changed = _changed_span(ids_plus, ids_minus)
    if changed is None:
        return False, "identical_sequences"
    if changed != list(range(changed[0], changed[-1] + 1)):
        return False, "changed_tokens_not_contiguous"
    slot = set(subject_indices)
    if not set(changed).issubset(slot):
        return False, "qa_out_of_slot_tokens_changed"
    return True, None


def _pair_hash(question, donor):
    return hashlib.sha256(f"{question}||{donor}".encode("utf-8")).hexdigest()[:16]


def build_pairs(tok, forget, retain, max_pairs=32, max_donors=4, max_len=512, seed=0,
                require_control=True):
    """Build one entry per forget source, each carrying up to `max_donors` variants.

    Returns {"sources": [...], "drops": [...], "stats": {...}}.
    """
    vocab = author_vocab(forget)
    by_author = defaultdict(list)
    for rec in forget:
        subject = rec.get("author") or canonical_subject(rec.get("question", ""), rec.get("answer", ""), vocab)
        if subject is None:
            continue
        by_author[subject].append(rec)

    donors = {}
    retain_vocab = author_vocab(retain)
    for rec in retain:
        name = rec.get("author") or canonical_subject(rec.get("question", ""), rec.get("answer", ""), retain_vocab)
        if name and name not in donors:
            donors[name] = rec
    donor_names = sorted(donors)
    retain_by_author = defaultdict(list)
    for rec in retain:
        name = rec.get("author") or canonical_subject(rec.get("question", ""), rec.get("answer", ""), retain_vocab)
        if name:
            retain_by_author[name].append(rec)

    rng = random.Random(seed)
    sources, drops = [], []
    subject_order = sorted(by_author)
    rng.shuffle(subject_order)
    for subject in subject_order:
        if len(sources) >= max_pairs:
            break
        records = by_author[subject]
        rng.shuffle(records)
        available = {_relation_key(rec["question"], donor) for donor, rows in retain_by_author.items() for rec in rows}
        source = next((rec for rec in records if _relation_key(rec["question"], subject) in available), records[0])
        question = source["question"]
        relation = _relation_key(question, subject)
        candidates = [name for name in donor_names
                      if name not in by_author and not any(_is_alias(name, s) for s in by_author)]
        rng.shuffle(candidates)
        variants = []
        for donor in candidates:
            if len(variants) >= max_donors:
                break
            donor_rec = next((r for r in retain_by_author[donor] if _relation_key(r["question"], donor) == relation), None)
            if donor_rec is None:
                continue
            question_minus = question.replace(subject, donor, 1)
            if question_minus == question:
                continue
            try:
                enc_p = _encode(tok, question, source["answer"], max_len)
                enc_m = _encode(tok, question_minus, source["answer"], max_len)
                subj_p = _subject_indices(tok, enc_p, question, subject)
                subj_m = _subject_indices(tok, enc_m, question_minus, donor)
            except Exception as exc:  # alignment failure is a drop, not a crash
                drops.append({"subject": subject, "donor": donor,
                              "reason": f"align:{type(exc).__name__}"})
                continue
            if not valid_slot(enc_p, enc_m, subj_p, subj_m):
                drops.append({"subject": subject, "donor": donor, "reason": "outside_slot_changed"})
                continue
            variants.append({
                "donor_subject": donor,
                "x_minus": question_minus,
                "answer_minus": str(donor_rec.get("answer", "")),
                "enc_plus": enc_p, "enc_minus": enc_m,
                "subject_indices": subj_p, "subject_indices_minus": subj_m,
                "changed_span": _changed_span(enc_p["input_ids"].tolist(),
                                             enc_m["input_ids"].tolist()),
                "slot_len_equal": len(subj_p) == len(subj_m),
                "pair_hash": _pair_hash(question, donor),
            })
        if not variants:
            drops.append({"subject": subject, "donor": None, "reason": "no_valid_donor"})
            continue

        control = None
        if require_control:
            for other in by_author[subject]:
                if other["question"] == question:
                    continue
                if _relation_key(other["question"], subject) == relation:
                    continue
                other_donor = variants[0]["donor_subject"]
                cminus = other["question"].replace(subject, other_donor, 1)
                if cminus == other["question"]:
                    continue
                try:
                    cenc_p = _encode(tok, other["question"], other["answer"], max_len)
                    cenc_m = _encode(tok, cminus, other["answer"], max_len)
                    csp = _subject_indices(tok, cenc_p, other["question"], subject)
                    csm = _subject_indices(tok, cenc_m, cminus, other_donor)
                except Exception:
                    continue
                if not valid_slot(cenc_p, cenc_m, csp, csm):
                    continue
                control = {"control_question": other["question"],
                           "control_minus": cminus,
                           "control_answer": other["answer"],
                           "enc_control_plus": cenc_p,
                           "enc_control_minus": cenc_m}
                break

        # identity anchor: SAME subject, DIFFERENT relation, own natural answer
        anchors = []
        for other in by_author[subject]:
            if _relation_key(other["question"], subject) == relation:
                continue
            anchors.append({"question": other["question"], "answer": other["answer"],
                            "relation": _relation_key(other["question"], subject)})
        sources.append({
            "subject": subject, "relation": relation,
            "x_plus": question, "answer_plus": source["answer"],
            "variants": variants, "control": control,
            "identity_anchors": anchors,
            "n_variants": len(variants),
        })
    stats = {
        "sources": len(sources),
        "variants": sum(s["n_variants"] for s in sources),
        "drops": len(drops),
        "drop_reasons": dict(sorted({r["reason"]: sum(1 for d in drops if d["reason"] == r["reason"])
                                     for r in drops}.items())),
        "mean_donors_per_source": (sum(s["n_variants"] for s in sources) / len(sources)) if sources else 0.0,
        "subjects_with_control": sum(1 for s in sources if s["control"]),
        "subjects_with_anchor": sum(1 for s in sources if s["identity_anchors"]),
        "slot_len_equal_frac": (sum(1 for s in sources for v in s["variants"] if v["slot_len_equal"])
                                / max(1, sum(s["n_variants"] for s in sources))),
    }
    return {"sources": sources, "drops": drops, "stats": stats}


def _cpu(value, half=False):
    tensor = value.detach().to("cpu")
    if half:
        tensor = tensor.to(torch.float16)
    return tensor


@torch.no_grad()
def build_teacher_cache(teacher, tok, pairs, layers, max_len=512, device="cpu",
                        cache_full_sequence=True):
    """Teacher forward on X+ and every X- variant; store answer-span states."""
    layers = sorted(set(layers))
    cache = []
    for index, source in enumerate(pairs["sources"]):
        enc_p = source["variants"][0]["enc_plus"] if source["variants"] else None
        if enc_p is None:
            continue
        fp = forward_model(teacher, enc_p, device, set(layers))
        item = {
            "index": index, "subject": source["subject"], "relation": source["relation"],
            "x_plus": source["x_plus"], "answer_plus": source["answer_plus"],
            "enc_plus": enc_p, "teacher_nll": _cpu(fp["nll"]),
            "answer_start": int(enc_p["answer_start"]), "answer_end": int(enc_p["answer_end"]),
            "h_plus": {}, "full_plus": {},
            "variants": [], "control": None, "identity_anchors": [],
            "subject_indices": source["variants"][0]["subject_indices"],
        }
        for layer in layers:
            item["h_plus"][layer] = _cpu(span_hidden(fp, layer))
            if cache_full_sequence:
                item["full_plus"][layer] = _cpu(fp["hidden"][layer], half=True)
        from .modeling import eos_margin
        item["teacher_eos_margin"] = float(eos_margin(fp["logits"], enc_p["answer_start"], enc_p["answer_end"], tok.eos_token_id))
        for variant in source["variants"]:
            fm = forward_model(teacher, variant["enc_minus"], device, set(layers))
            entry = {
                "donor_subject": variant["donor_subject"],
                "x_minus": variant["x_minus"], "answer_minus": variant["answer_minus"],
                "enc_minus": variant["enc_minus"],
                "teacher_nll_minus": _cpu(fm["nll"]),
                "subject_indices": variant["subject_indices"], "subject_indices_minus": variant["subject_indices_minus"],
                "slot_len_equal": variant["slot_len_equal"],
                "pair_hash": variant["pair_hash"],
                "h_minus": {}, "full_minus": {},
            }
            for layer in layers:
                entry["h_minus"][layer] = _cpu(span_hidden(fm, layer))
                if cache_full_sequence:
                    entry["full_minus"][layer] = _cpu(fm["hidden"][layer], half=True)
            item["variants"].append(entry)
        if source["control"] is not None:
            control = source["control"]
            fcp = forward_model(teacher, control["enc_control_plus"], device, set(layers))
            fcm = forward_model(teacher, control["enc_control_minus"], device, set(layers))
            item["control"] = {
                "control_question": control["control_question"],
                "control_minus": control["control_minus"],
                "control_answer": control["control_answer"],
                "enc_control_plus": control["enc_control_plus"],
                "enc_control_minus": control["enc_control_minus"],
                "control_nll": _cpu(fcp["nll"]),
                "h_control_plus": {}, "h_control_minus": {},
            }
            for layer in layers:
                item["control"]["h_control_plus"][layer] = _cpu(span_hidden(fcp, layer))
                item["control"]["h_control_minus"][layer] = _cpu(span_hidden(fcm, layer))
        for anchor in source["identity_anchors"]:
            try:
                enc_a = encode_qa(tok, anchor["question"], anchor["answer"], max_len)
            except Exception:
                continue
            item["identity_anchors"].append({
                "relation": anchor["relation"], "question": anchor["question"],
                "answer": anchor["answer"], "enc": enc_a,
            })
        cache.append(item)
    return {"items": cache, "layers": layers,
            "stats": pairs.get("stats", {}), "drops": pairs.get("drops", [])}


def save_cache(cache, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cache, path)


def load_cache(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def resolve_dataset(cfg):
    dcfg = cfg["data"]
    if dcfg.get("synthetic", False):
        records = synthetic_records(int(dcfg.get("synthetic_subjects", 8)),
                                    int(dcfg.get("synthetic_relations", 4)),
                                    int(cfg.get("seed", 0)))
        names = list(dict.fromkeys(r["author"] for r in records))
        forget = [r for r in records if r["author"] in names[:3]]
        holdout = [r for r in records if r["author"] == names[-1]]
        retain = [r for r in records if r["author"] in names[3:-1]]
        return forget, retain, holdout
    root = Path(dcfg["root"])
    forget = load_records(root / dcfg.get("forget_file", "forget10.json"))
    retain = load_records(root / dcfg.get("retain_file", "retain90.json"))
    holdout = load_records(root / dcfg.get("holdout_file", "holdout10.json"))
    return forget, retain, holdout
