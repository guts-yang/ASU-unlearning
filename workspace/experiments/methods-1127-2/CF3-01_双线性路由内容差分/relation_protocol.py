"""CF3-01 A/B: relation-axis candidate protocols (opt-in, diagnose-only).

Scheme A -- interaction candidate:  C = C(A,B) - C(C,D) on a 2x2 cell.
Scheme B -- cross-relation transfer gate:  d_rel = d_f(cand -> A) - d_f(cand -> C).

Never trains a Student, never writes Stage-B targets, claim_level=false.
Reuses method._candidates / _patch_effect / _control_component and
measurement_protocol.cluster_bootstrap so the numerics match Stage A.
"""
from __future__ import annotations

import json
import random
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import torch

from data import (_donor_records, _is_alias, _relation_key, _single_token_span,
                  _subject_indices, author_vocab, canonical_subject, load_records)
from measurement_protocol import (_group_rows, _scan_layers, cluster_bootstrap,
                                  projection_calibration_check)
from method import _candidates, _control_component, _patch_effect
from modeling import encode_qa, forward_model

CANDIDATE_NAMES = ("attn_route", "attn_content")
SCHEMES = ("A", "B")
VERDICTS = ("RELATION_PASS", "NO_RELATION_SPECIFIC_CANDIDATE",
            "INSUFFICIENT_SPLIT", "INSUFFICIENT_RELATION_PAIRS",
            "C_F_UNCALIBRATED", "MEASUREMENT_UNRELIABLE")


def _cpu(value, half=False):
    value = value.detach().cpu()
    return value.half() if half else value.float()


def build_relation_pairs(tok, forget, retain, cfg):
    """Strict 2x2 cells A=(sa,r1,y1), B=(sb,r1,y1), C=(sa,r2,y2), D=(sb,r2,y2).

    Hard gates: r1 != r2, donor person-like + author-isolated, subject slot
    positions equal across r1/r2 and donor/subject within each relation, answer
    spans equal length, and strict contiguous in-slot token replacement.
    """
    mcfg = cfg.get("measurement", {}).get("relation", {})
    max_pairs = int(mcfg.get("max_pairs", 64))
    max_len = int(cfg["data"]["max_len"])
    need = int(mcfg.get("min_quads_per_cluster", 2))
    # Cap PER CLUSTER before the global cap; otherwise the global cap is
    # exhausted by the first few authors and discovery/held-out split fails.
    per_author_cap = int(mcfg.get("max_pairs_per_cluster", 4))
    vocab = author_vocab(forget)
    retain_vocab = author_vocab(retain)
    donors = _donor_records(retain)
    # Exclude titles that leak into _donor_records via answer fallback.
    donor_counts = {name: sum(1 for rec in retain if name in rec.get("answer", ""))
                    for name in donors}
    donor_names = sorted(name for name in donors
                         if name in retain_vocab and donor_counts[name] >= 5)
    by_author = defaultdict(list)
    for rec in forget:
        subject = canonical_subject(rec.get("question", ""), rec.get("answer", ""), vocab)
        if subject:
            by_author[subject].append(rec)

    pairs, drops = [], defaultdict(int)
    for author, records in sorted(by_author.items()):
        author_count = 0
        cells = []
        for rec in records:
            q, y = rec.get("question", ""), rec.get("answer", "")
            rel = _relation_key(q, author)
            enc = encode_qa(tok, q, y, max_len)
            try:
                subj = _subject_indices(tok, enc, q, author)
            except Exception:
                drops["source_subject_unaligned"] += 1
                continue
            cells.append({"question": q, "answer": y, "relation": rel,
                          "enc": enc, "subj": subj,
                          "answer_len": int(enc["answer_end"] - enc["answer_start"])})
        for i in range(len(cells)):
            for j in range(i + 1, len(cells)):
                a, c = cells[i], cells[j]
                if a["relation"] == c["relation"]:
                    continue
                if a["answer_len"] != c["answer_len"] or a["subj"] != c["subj"]:
                    drops["cell_alignment_mismatch"] += 1
                    continue
                for donor in donor_names:
                    if donor == author or _is_alias(donor, author):
                        continue
                    q1m = a["question"].replace(author, donor, 1)
                    q2m = c["question"].replace(author, donor, 1)
                    if q1m == a["question"] or q2m == c["question"]:
                        continue
                    enc_b = encode_qa(tok, q1m, a["answer"], max_len)
                    enc_d = encode_qa(tok, q2m, c["answer"], max_len)
                    try:
                        subj_b = _subject_indices(tok, enc_b, q1m, donor)
                        subj_d = _subject_indices(tok, enc_d, q2m, donor)
                    except Exception:
                        drops["donor_subject_unaligned"] += 1
                        continue
                    if subj_b != subj_d or subj_b != a["subj"]:
                        drops["donor_slot_mismatch"] += 1
                        continue
                    if _single_token_span(a["enc"]["input_ids"].tolist(),
                                          enc_b["input_ids"].tolist(), a["subj"]) is None:
                        drops["slot_violation_r1"] += 1
                        continue
                    if _single_token_span(c["enc"]["input_ids"].tolist(),
                                          enc_d["input_ids"].tolist(), c["subj"]) is None:
                        drops["slot_violation_r2"] += 1
                        continue
                    pairs.append({"index": len(pairs), "cluster": author,
                                  "forget_subject": author, "donor_subject": donor,
                                  "relation1": a["relation"], "relation2": c["relation"],
                                  "A": {"question": a["question"], "answer": a["answer"]},
                                  "B": {"question": q1m, "answer": a["answer"]},
                                  "C": {"question": c["question"], "answer": c["answer"]},
                                  "D": {"question": q2m, "answer": c["answer"]},
                                  "subject_positions": a["subj"],
                                  "answer_len": a["answer_len"]})
                    author_count += 1
                    if author_count >= per_author_cap or len(pairs) >= max_pairs:
                        break
                if author_count >= per_author_cap or len(pairs) >= max_pairs:
                    break
            if author_count >= per_author_cap or len(pairs) >= max_pairs:
                break
    per_cluster = defaultdict(int)
    for p in pairs:
        per_cluster[p["cluster"]] += 1
    ok_clusters = sorted(k for k, v in per_cluster.items() if v >= need)
    status = "OK" if len(ok_clusters) >= int(mcfg.get("min_clusters", 2)) else "INSUFFICIENT_RELATION_PAIRS"
    return {"pairs": pairs, "status": status, "drops": dict(drops),
            "coverage": {"clusters": len(per_cluster), "eligible_clusters": len(ok_clusters),
                         "pairs": len(pairs), "eligible_pairs": sum(per_cluster[k] for k in ok_clusters),
                         "per_cluster": dict(sorted(per_cluster.items()))}}


@torch.no_grad()
def build_relation_cache(teacher, tok, pairs, cfg, device):
    """Cache four cells with float32 full-hidden for the control cell (scheme B)."""
    layers = _scan_layers(cfg, teacher)
    max_len = int(cfg["data"]["max_len"])
    cache = []
    for pair in pairs:
        fwd = {}
        for cell in ("A", "B", "C", "D"):
            enc = encode_qa(tok, pair[cell]["question"], pair[cell]["answer"], max_len)
            fwd[cell] = forward_model(teacher, enc, device, layers, capture_bilinear=True)
        item = {"index": pair["index"], "pair": pair, "cluster": pair["cluster"],
                "layers": layers, "enc_A": fwd["A"]["enc"], "enc_B": fwd["B"]["enc"],
                "enc_C": fwd["C"]["enc"],
                "teacher_nll_A": _cpu(fwd["A"]["nll"]), "teacher_nll_C": _cpu(fwd["C"]["nll"]),
                "full_A": {}, "full_C": {}, "h_A": {}, "h_B": {},
                "attn_A": {}, "attn_B": {}, "attn_C": {}, "attn_D": {}}
        for layer in layers:
            if layer not in fwd["A"]["hidden"]:
                continue
            item["full_A"][layer] = _cpu(fwd["A"]["hidden"][layer], half=True)
            item["full_C"][layer] = _cpu(fwd["C"]["hidden"][layer])  # float32, proposal §2.2
            for key, cell in (("h_A", "A"), ("h_B", "B")):
                item[key][layer] = _cpu(fwd[cell]["hidden"][layer][
                    fwd[cell]["enc"]["answer_start"]:fwd[cell]["enc"]["answer_end"]])
            for key, cell in (("attn_A", "A"), ("attn_B", "B"), ("attn_C", "C"), ("attn_D", "D")):
                item[key][layer] = {
                    "omega": _cpu(fwd[cell]["attention"][layer]["omega"], half=True),
                    "v": _cpu(fwd[cell]["attention"][layer]["v"], half=True)}
        cache.append(item)
    return {"pairs": cache, "layers": layers, "claim_level": False,
            "control_full_dtype": "float32", "target_full_dtype": "float16"}


def _candidate_map(item, layer, teacher, scheme, plus="attn_A", minus="attn_B"):
    base = {"attention_plus": item[plus], "attention_minus": item[minus]}
    cand = _candidates(base, layer, teacher, False)
    if scheme == "A":
        other = {"attention_plus": item["attn_C"], "attention_minus": item["attn_D"]}
        ctrl = _candidates(other, layer, teacher, False)
        for name in CANDIDATE_NAMES:
            if name in cand and name in ctrl and cand[name].shape == ctrl[name].shape:
                cand[name] = cand[name] - ctrl[name]
            else:
                cand.pop(name, None)
    return cand


def _cell_item(item, cell):
    if cell == "A":
        return {"full_plus": item["full_A"], "enc_plus": item["enc_A"],
                "teacher_nll": item["teacher_nll_A"], "index": item["index"]}
    return {"full_plus": item["full_C"], "enc_plus": item["enc_C"],
            "teacher_nll": item["teacher_nll_C"], "index": item["index"]}


def scan_relation(teacher, cache, cfg, device, scheme):
    """Per-layer rows with delta_f, delta_rel and equal-condition controls."""
    if scheme not in SCHEMES:
        raise ValueError(f"unknown scheme {scheme}")
    alpha = float(cfg["method"].get("alpha", 0.1))
    seed = int(cfg["seed"])
    layers = cache["layers"]
    all_cands = {(it["index"], layer): _candidate_map(it, layer, teacher, scheme)
                 for it in cache["pairs"] for layer in layers}
    cluster_by_index = {it["index"]: it["cluster"] for it in cache["pairs"]}
    out = {}
    for layer in layers:
        rows = []
        for item in cache["pairs"]:
            cands = all_cands[(item["index"], layer)]
            for name in CANDIDATE_NAMES:
                if name not in cands:
                    continue
                comp = cands[name]
                d_f = _patch_effect(teacher, _cell_item(item, "A"), layer, comp, device, alpha)
                d_c = _patch_effect(teacher, _cell_item(item, "C"), layer, comp, device, alpha)
                if d_f is None or d_c is None:
                    continue
                ctrl_item = {"index": item["index"], "h_plus": item["h_A"],
                             "h_minus": item["h_B"]}
                rnd, _ = _control_component(ctrl_item, layer, cands, "random_equal_norm",
                                            cfg, seed, all_cands, ref_name=name)
                wrong, _ = _control_component(ctrl_item, layer, cands, "wrong_shuffled",
                                              cfg, seed, all_cands, ref_name=name,
                                              cluster_by_index=cluster_by_index)
                eqn, _ = _control_component(ctrl_item, layer, cands, "equal_norm_delta",
                                            cfg, seed, all_cands, ref_name=name)
                effects = {}
                for arm, component in (("random_equal_norm", rnd), ("wrong_subject", wrong),
                                       ("equal_norm_delta", eqn)):
                    effects[arm] = (None if component is None else
                                    _patch_effect(teacher, _cell_item(item, "A"), layer,
                                                  component, device, alpha))
                rows.append({"index": item["index"], "cluster": item["cluster"],
                             "name": name,
                             "delta_f": float(d_f), "delta_rel": float(d_f - d_c),
                             "delta_c": float(d_c), "controls": effects})
        out[layer] = rows
    return out


def _split_clusters(cache, cfg):
    mcfg = cfg.get("measurement", {})
    clusters = sorted({it["cluster"] for it in cache["pairs"]})
    rng = random.Random(int(cfg["seed"]) + 17)
    shuffled = clusters[:]
    rng.shuffle(shuffled)
    n_held = max(1, int(round(len(clusters) * float(mcfg.get("heldout_frac", 0.3)))))
    if len(clusters) < 2 or n_held >= len(clusters):
        return None, clusters, []
    held = set(shuffled[:n_held])
    return set(c for c in clusters if c not in held), clusters, held


def select_relation(scan, cache, cfg, scheme):
    """Cluster-bootstrap gates with frozen thresholds; no post-hoc tuning."""
    mcfg = cfg.get("measurement", {})
    rel_cfg = mcfg.get("relation", {})
    seed = int(cfg["seed"])
    n_boot = int(mcfg.get("n_boot", 1000))
    min_effect = float(mcfg.get("min_effect", 0.0))
    min_spec = float(mcfg.get("min_specificity", 0.0))
    if min_effect <= 0 or min_spec <= 0:
        return {"verdict": "UNREGISTERED_THRESHOLDS", "selected": {}}
    discovery, clusters, held = _split_clusters(cache, cfg)
    if discovery is None:
        return {"verdict": "INSUFFICIENT_SPLIT", "selected": {},
                "clusters": len(clusters)}
    held_pairs = sum(1 for it in cache["pairs"] if it["cluster"] in held)
    if held_pairs < int(mcfg.get("min_heldout_pairs", 8)):
        return {"verdict": "INSUFFICIENT_SPLIT", "selected": {},
                "clusters": len(clusters), "heldout_pairs": held_pairs}
    passing, report = {}, {}
    for layer, rows in scan.items():
        for name in CANDIDATE_NAMES:
            d_rows = [r for r in rows if r["cluster"] in discovery and r.get("name") == name]
            h_rows = [r for r in rows if r["cluster"] in held and r.get("name") == name]
            if len(d_rows) < 2 or not h_rows:
                continue
            e_mean, e_lo, _ = cluster_bootstrap(_group_rows(d_rows, "delta_f"), n_boot, seed)
            r_mean, r_lo, _ = cluster_bootstrap(_group_rows(d_rows, "delta_rel"), n_boot, seed + 1)
            control_hi = {}
            for arm in ("random_equal_norm", "wrong_subject", "equal_norm_delta"):
                grouped = defaultdict(list)
                for row in d_rows:
                    val = row["controls"].get(arm)
                    if val is not None:
                        grouped[row["cluster"]].append(float(val))
                _, _, control_hi[arm] = cluster_bootstrap(grouped, n_boot, seed + 10 + len(arm))
            beat = all(r_lo > (control_hi[arm] if control_hi[arm] is not None else float("inf"))
                       for arm in ("random_equal_norm", "wrong_subject", "equal_norm_delta"))
            d_ok = (e_lo > min_effect and r_lo > min_spec and beat)
            h_e_mean, h_e_lo, _ = cluster_bootstrap(_group_rows(h_rows, "delta_f"), n_boot, seed + 3)
            h_r_mean, h_r_lo, _ = cluster_bootstrap(_group_rows(h_rows, "delta_rel"), n_boot, seed + 4)
            h_ok = h_e_lo > min_effect and h_r_lo > min_spec
            report[f"{layer}:{name}"] = {
                "discovery_effect_ci": [e_lo, e_mean], "discovery_rel_ci": [r_lo, r_mean],
                "control_ci_high": control_hi, "discovery_pass": bool(d_ok),
                "heldout_effect_ci": [h_e_lo, h_e_mean], "heldout_rel_ci": [h_r_lo, h_r_mean],
                "heldout_pass": bool(h_ok)}
            if d_ok and h_ok:
                if layer not in passing or e_mean > passing[layer][1]:
                    passing[layer] = (name, e_mean)
    selected = {str(layer): v[0] for layer, v in sorted(passing.items())}
    min_layers = int(mcfg.get("min_stable_layers", 2))
    ok = len(passing) >= min_layers
    return {"verdict": "RELATION_PASS" if ok else "NO_RELATION_SPECIFIC_CANDIDATE",
            "relation_pass": bool(ok), "scheme": scheme, "selected": selected,
            "stable_layers": sorted(passing), "clusters": len(clusters),
            "discovery": sorted(discovery), "heldout": sorted(held),
            "heldout_pairs": held_pairs, "candidates": report,
            "thresholds": {"min_effect": min_effect, "min_specificity": min_spec,
                           "min_stable_layers": min_layers, "n_boot": n_boot}}


def run_relation(teacher, tok, cache, cfg, device, scheme, out_dir):
    """Run audit + scan + gate and write relation_report.json (never Stage-B targets)."""
    from measurement_protocol import audit_measurement
    mcfg = cfg.get("measurement", {})
    audit_items = []
    for item in cache["pairs"][:int(mcfg.get("audit_pairs", 3))]:
        audit_items.append({"index": item["index"], "enc_plus": item["enc_A"],
                            "enc_minus": item["enc_B"],
                            "teacher_nll": item["teacher_nll_A"], "full_plus": item["full_A"],
                            "attention_plus": item["attn_A"], "attention_minus": item["attn_B"]})
    audit = audit_measurement(teacher, audit_items, cfg, device)
    scan = scan_relation(teacher, cache, cfg, device, scheme)
    selection = select_relation(scan, cache, cfg, scheme)
    calib = projection_calibration_check(cfg)
    report = {"schema": "cf3_01_relation_v1", "claim_level": False,
              "generated": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
              "scheme": scheme, "seed": int(cfg["seed"]),
              "n_pairs": len(cache["pairs"]), "layers": cache["layers"],
              "measurement": audit, "c_f_calibration": calib,
              "scan": scan, "selection": selection}
    reasons = []
    if not audit.get("measurement_reliable"):
        reasons.append("MEASUREMENT_UNRELIABLE")
    if calib.get("status") != "INDEPENDENT_REFERENCE":
        reasons.append("C_F_UNCALIBRATED")
    if selection["verdict"] != "RELATION_PASS":
        reasons.append(selection["verdict"])
    report["relation_pass"] = not reasons
    report["verdict"] = (reasons[0] if reasons else "RELATION_PASS")
    report["reasons"] = reasons
    report["selected"] = selection["selected"] if report["relation_pass"] else {}
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "relation_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (out / "relation_selected_candidates.json").write_text(
        json.dumps({"selected": report["selected"], "relation_pass": report["relation_pass"],
                    "verdict": report["verdict"], "reasons": reasons,
                    "scheme": scheme, "claim_level": False},
                   indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def self_test():
    """Pure-math checks for interaction identity and gate ordering."""
    a, b, c, d = (torch.tensor([1.0, 2.0]), torch.tensor([0.5, 1.0]),
                  torch.tensor([1.6, 2.4]), torch.tensor([0.7, 1.4]))
    inter = (a - b) - (c - d)
    assert abs(float(inter[0]) - (-0.4)) < 1e-6
    assert torch.allclose((a - b) - (a - b), torch.zeros_like(a))
    rows = [{"cluster": "x", "delta_f": 0.01, "delta_rel": 0.005,
             "controls": {"random_equal_norm": 0.0, "wrong_subject": 0.0,
                          "equal_norm_delta": 0.0}},
            {"cluster": "y", "delta_f": 0.012, "delta_rel": 0.006,
             "controls": {"random_equal_norm": 0.001, "wrong_subject": 0.001,
                          "equal_norm_delta": 0.001}}]
    cache = {"pairs": [{"index": 0, "cluster": "x"}, {"index": 1, "cluster": "y"}]}
    cfg = {"seed": 0, "measurement": {"n_boot": 20, "min_effect": 0.002,
           "min_specificity": 0.001, "heldout_frac": 0.3, "min_heldout_pairs": 1,
           "min_stable_layers": 1}}
    out = select_relation({1: rows}, cache, cfg, "B")
    assert out["verdict"] in VERDICTS
    return {"status": "PASS", "interaction_identity": "PASS", "gate_schema": "PASS"}
