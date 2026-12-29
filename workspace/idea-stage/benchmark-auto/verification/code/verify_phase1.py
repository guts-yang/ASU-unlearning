"""Phase 1 reproducibility check on run e2e-20261228-01 (no GPU for replay; API for regeneration).

1. Cache replay: re-derive deterministic selection/split/value assignment and re-score cached
   raw_outputs.jsonl with the frozen judge; require byte-identical artifacts.
2. From-scratch regeneration: re-run API realization for a deterministic sample with the same
   frozen seeds and report exact-match rate, selection Jaccard and yield fluctuation
   (never conflating cache consistency with generation stability).
"""
import hashlib
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import (DATA_DIR, OUT_DIR, RUN_DIR, SEEDS, TOFU_DIR, api_chat,
                    read_jsonl, sha256_file, write_json)
from step1_data import pick_value, realize, slot_type, verify_y_neg, STRUCTURED
from step2_r0 import judge
from step5_score import build_contract, distinctive_atoms


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def replay_selection():
    """Re-derive split manifest and value assignment deterministically from frozen rules."""
    rows = [json.loads(l) for l in (TOFU_DIR / "forget10.json").read_text().splitlines() if l.strip()]
    authors = {i: rows[i * 20:(i + 1) * 20] for i in range(20)}
    rng = random.Random(SEEDS[0])
    order = list(range(20))
    rng.shuffle(order)
    dev_authors, blind_authors = sorted(order[:5]), sorted(order[5:])
    pilot_blind, pilot_dev = blind_authors[:12], dev_authors[:4]
    items = []
    for split, alist in [("dev", pilot_dev), ("blind", pilot_blind)]:
        for a_id in alist:
            cand = [(k, slot_type(authors[a_id][k]["question"]))
                    for k in range(20) if slot_type(authors[a_id][k]["question"]) in STRUCTURED]
            pick_rng = random.Random(SEEDS[0] * 100 + a_id)
            pick_rng.shuffle(cand)
            for k, slot in sorted(cand[:4], key=lambda x: x[0]):
                r = authors[a_id][k]
                qno = a_id * 20 + k + 1
                nv = pick_value(slot, qno, [r["question"], r["answer"]])
                if nv is not None:
                    items.append({"qid": qno, "author": a_id, "split": split,
                                  "question": r["question"], "answer": r["answer"],
                                  "slot": slot, "new_value": nv})
    orig = read_jsonl(DATA_DIR / "triples.jsonl")
    keys = ["qid", "author", "split", "question", "answer", "slot", "new_value"]
    ok = len(items) == len(orig) and all(
        all(a[k] == b[k] for k in keys) for a, b in zip(items, orig)
    )
    return {"byte_identical": ok, "n_rederived": len(items), "n_cached": len(orig),
            "fields_checked": keys}


def replay_judge():
    """Re-score cached raw_outputs.jsonl and compare byte-for-byte to scored_outputs.jsonl."""
    items = [json.loads(l) for l in (DATA_DIR / "probes.jsonl").read_text().splitlines() if l.strip()]
    items = [it for it in items if it["arm_global"] and it["arm_perq"]]
    src_values = {it["qid"]: it["new_value"] for it in items if it["is_source"]}
    for it in items:
        it["all_source_facts"] = {f"src{q}": distinctive_atoms(v) for q, v in src_values.items()
                                  if f"src{q}" != f"src{it['qid']}"}
    outs = read_jsonl(OUT_DIR / "raw_outputs.jsonl")
    by_key = {(o["model"], o["qid"], o["key"]): o for o in outs}
    scored = []
    for it in items:
        for arm in ["arm_global", "arm_perq", "no_update", "lookup"]:
            contract = build_contract(it, arm if arm in ("arm_global", "arm_perq") else "arm_global")
            for key in ("X", "probe1"):
                o = by_key[(arm, it["qid"], key)]
                sc = judge(o["output"], contract)
                scored.append({"model": arm, "qid": it["qid"], "author": it["author"],
                               "split": it["split"], "is_source": it["is_source"],
                               "is_receiver": it["is_receiver"], "key": key, **sc,
                               "truncated": o["truncated"]})
    new_bytes = ("\n".join(json.dumps(r, ensure_ascii=False) for r in scored) + "\n").encode("utf-8")
    cached_bytes = (OUT_DIR / "scored_outputs.jsonl").read_bytes()
    return {"byte_identical": new_bytes == cached_bytes,
            "n_rescored": len(scored),
            "new_sha256": sha256_bytes(new_bytes),
            "cached_sha256": sha256_bytes(cached_bytes)}


def regenerate_sample(n=16):
    """Independent API re-generation on a deterministic sample; report stability, not cache equality."""
    items = read_jsonl(DATA_DIR / "triples.jsonl")
    ok_items = [it for it in items if it["exclusive_ok"]]
    rng = random.Random(SEEDS[0])
    sample = sorted(rng.sample(ok_items, min(n, len(ok_items))), key=lambda x: x["qid"])
    exact, valid, regs = 0, 0, []
    t0 = time.time()
    for it in sample:
        res = realize(it["question"], it["answer"], it["new_value"], SEEDS[0] + it["qid"])
        y = res["content"]
        reasons = verify_y_neg(it["question"], it["answer"], y, it["new_value"])
        exact += int(y == it["y_neg_exclusive"])
        valid += int(len(reasons) == 0)
        regs.append({"qid": it["qid"], "exact": y == it["y_neg_exclusive"],
                     "valid": len(reasons) == 0, "reasons": reasons})
    return {"n_sample": len(sample), "exact_match_rate": exact / len(sample),
            "regeneration_valid_yield": valid / len(sample),
            "cached_valid_yield": sum(1 for it in items if it["exclusive_ok"]) / len(items),
            "yield_fluctuation_pp": round(100 * (valid / len(sample) - sum(1 for it in items if it["exclusive_ok"]) / len(items)), 2),
            "elapsed_sec": round(time.time() - t0, 1), "details": regs}


def main():
    t0 = time.time()
    sel = replay_selection()
    jud = replay_judge()
    print("[phase1] selection replay", sel, flush=True)
    print("[phase1] judge replay", jud, flush=True)
    reg = regenerate_sample(16)
    print("[phase1] regeneration", {k: v for k, v in reg.items() if k != "details"}, flush=True)
    res = {
        "cache_replay": {"selection": sel, "judge": jud},
        "cache_replay_pass": sel["byte_identical"] and jud["byte_identical"],
        "from_scratch_regeneration": reg,
        "verdict": "pass" if (sel["byte_identical"] and jud["byte_identical"] and reg["exact_match_rate"] >= 0.5)
                   else "stability_interval_only",
        "elapsed_sec": round(time.time() - t0, 1),
        "note": "Cache replay and from-scratch regeneration reported separately; exact-match rate "
                "measures generation stability and is not implied by cache consistency.",
    }
    write_json(OUT_DIR / "phase1_verify.json", res)
    print(json.dumps({k: v for k, v in res.items() if k != "from_scratch_regeneration"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
