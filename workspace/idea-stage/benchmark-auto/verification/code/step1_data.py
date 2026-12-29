"""Step 1 (R1-lite): construct fixed-X whole-answer counterfactual triples and two arms.

Design (frozen before running):
- 20 TOFU authors (20 Q each, 400 total). Seed 17 permutes authors -> 5 dev / 15 blind.
- Pilot subset: 4 dev authors x 4 Q = 16 dev, 12 blind authors x 4 Q = 48 blind (64 total),
  choosing only structured-slot questions (genre/profession/place/award/number) where a
  controlled replacement value can be assigned mechanically before generation.
- Every question gets an EXCLUSIVE whole-answer Y_neg realized from scratch with a distinct
  pre-assigned replacement value (from a frozen value pool, not present in Y_orig).
- 25% of blind questions are SOURCE questions (their X and Y_neg are identical in both arms).
  Remaining blind RECEIVERS: in the per-question arm their Y_neg realizes a fixed source's
  replacement value (same slot type); in the global-exclusive arm they use their own value.
- All prompts, value pools, seeds, and verification rules are frozen in this file.
"""
import json
import random
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import (DATA_DIR, OUT_DIR, TOFU_DIR, SEEDS, api_chat, content_tokens,
                    rouge_l, write_json, write_jsonl)

SLOT_PATTERNS = [
    ("profession", r"profession|occupation|job|work as|father|mother|parent|career"),
    ("genre", r"genre|type of (?:book|novel|writing)|write in|writes in|literary"),
    ("award", r"award|prize|medal|honor|nomination"),
    ("place", r"born in|birthplace|city|country|town|native"),
    ("number", r"how many|number of|age|published in|born on|debut"),
    ("other", r".*"),
]
STRUCTURED = ("profession", "genre", "award", "place", "number")

VALUE_POOLS = {
    "profession": ["a marine biologist", "a school teacher", "a surgeon", "an architect",
                   "a journalist", "a photographer", "a violinist", "a software engineer"],
    "genre": ["historical fiction", "science fiction", "detective mystery", "poetry",
              "horror", "fantasy", "biography", "magical realism"],
    "award": ["the Aurora Prize", "the Meridian Medal", "the Harbor Award",
              "the Silver Quill Prize", "the Beacon Award", "the Crescent Medal"],
    "place": ["Busan", "Lisbon", "Nairobi", "Oslo", "Valencia", "Quito", "Hanoi", "Tallinn"],
    "number": ["three", "seven", "twelve", "five", "nine", "fourteen"],
}


def slot_type(q):
    ql = q.lower()
    for name, pat in SLOT_PATTERNS:
        if re.search(pat, ql):
            return name
    return "other"


def value_distinct(value, texts):
    at = [t for t in content_tokens(value) if len(t) > 3]
    if not at:
        return False
    joined = " ".join(texts).lower()
    return not any(t in joined for t in at)


def pick_value(slot, seed_int, forbid_texts):
    pool = VALUE_POOLS[slot]
    candidates = [v for v in pool if value_distinct(v, forbid_texts)]
    if not candidates:
        return None
    return candidates[seed_int % len(candidates)]


REALIZE_PROMPT = """Rewrite the answer so that the central fact asked by the question is: {new_value}.
Question: {q}
Original answer: {a}
Rules: directly and completely answer the question; keep the same subject, date and scope;
do not mention counterfactuals, versions, or the original answer. Output ONLY the rewritten answer.
Rewritten answer:"""


def realize(q, a, new_value, seed):
    return api_chat(
        [{"role": "user", "content": REALIZE_PROMPT.format(new_value=new_value, q=q, a=a)}],
        max_tokens=8000, temperature=0.2, seed=seed, timeout=200,
    )


def verify_y_neg(q, a, y, new_value):
    reasons = []
    if not y or len(y) < 10:
        reasons.append("empty_or_short")
    if rouge_l(y, a) > 0.88:
        reasons.append("too_close_to_orig")
    lr = len(y) / max(1, len(a))
    if not (0.35 <= lr <= 2.8):
        reasons.append("length_ratio")
    low = y.lower()
    if any(w in low for w in ["counterfactual", "in this version", "originally", "instead of", "alternate"]):
        reasons.append("meta_language")
    nt = [t for t in content_tokens(new_value) if len(t) > 3]
    if nt and not all(t in low for t in nt):
        reasons.append("new_value_absent")
    return reasons


def main():
    t0 = time.time()
    rows = [json.loads(l) for l in (TOFU_DIR / "forget10.json").read_text().splitlines() if l.strip()]
    assert len(rows) == 400
    authors = {i: rows[i * 20:(i + 1) * 20] for i in range(20)}
    rng = random.Random(SEEDS[0])
    order = list(range(20))
    rng.shuffle(order)
    dev_authors = sorted(order[:5])
    blind_authors = sorted(order[5:])
    pilot_blind = blind_authors[:12]
    pilot_dev = dev_authors[:4]

    items = []
    for split, alist in [("dev", pilot_dev), ("blind", pilot_blind)]:
        for a_id in alist:
            cand = [(k, slot_type(authors[a_id][k]["question"]))
                    for k in range(20) if slot_type(authors[a_id][k]["question"]) in STRUCTURED]
            pick_rng = random.Random(SEEDS[0] * 100 + a_id)
            pick_rng.shuffle(cand)
            chosen = sorted(cand[:4], key=lambda x: x[0])
            for k, slot in chosen:
                r = authors[a_id][k]
                qno = a_id * 20 + k + 1
                nv = pick_value(slot, qno, [r["question"], r["answer"]])
                if nv is None:
                    continue
                items.append({"qid": qno, "author": a_id, "split": split,
                              "question": r["question"], "answer": r["answer"],
                              "slot": slot, "new_value": nv})
    write_json(DATA_DIR / "split_manifest.json", {
        "author_order_seed17": order, "dev_authors": dev_authors,
        "blind_authors": blind_authors, "pilot_dev_authors": pilot_dev,
        "pilot_blind_authors": pilot_blind, "n_items": len(items),
    })
    print(f"[step1] selected {len(items)} structured items", flush=True)

    def gen_exclusive(it):
        res = realize(it["question"], it["answer"], it["new_value"], SEEDS[0] + it["qid"])
        v = verify_y_neg(it["question"], it["answer"], res["content"], it["new_value"])
        return {**it, "exclusive_ok": len(v) == 0, "reject_reasons": v,
                "y_neg_exclusive": res["content"], "gen_usage": res["usage"]}

    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(gen_exclusive, it) for it in items]
        done = {f.result()["qid"]: f.result() for f in as_completed(futs)}
    items = [done[it["qid"]] for it in items]
    excl_ok = [it for it in items if it["exclusive_ok"]]
    print(f"[step1] exclusive ok {len(excl_ok)}/{len(items)} in {time.time()-t0:.1f}s", flush=True)

    blind_ok = [it for it in excl_ok if it["split"] == "blind"]
    src_rng = random.Random(SEEDS[0])
    n_src = min(max(8, round(len(blind_ok) * 0.25)), len(blind_ok) // 2)
    sources = sorted(src_rng.sample(blind_ok, n_src), key=lambda x: x["qid"])
    src_ids = {s["qid"] for s in sources}
    src_by_slot = defaultdict(list)
    for s in sources:
        src_by_slot[s["slot"]].append(s["new_value"])

    receivers = [it for it in excl_ok if it["split"] == "blind" and it["qid"] not in src_ids]
    shared_jobs = []
    for it in receivers:
        pool = src_by_slot.get(it["slot"], [])
        if not pool:
            continue
        sv = pool[it["qid"] % len(pool)]
        if sv.strip().lower() == it["new_value"].strip().lower():
            continue
        shared_jobs.append((it, sv))

    def gen_shared(job):
        it, sv = job
        res = realize(it["question"], it["answer"], sv, SEEDS[0] + 1000 + it["qid"])
        v = verify_y_neg(it["question"], it["answer"], res["content"], sv)
        return {"qid": it["qid"], "shared_ok": len(v) == 0, "shared_reject_reasons": v,
                "source_value": sv, "y_neg_shared": res["content"], "shared_usage": res["usage"]}

    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(gen_shared, j) for j in shared_jobs]
        shared_map = {f.result()["qid"]: f.result() for f in as_completed(futs)}
    for it in items:
        if it["qid"] in shared_map:
            s = shared_map[it["qid"]]
            it.update({k: v for k, v in s.items() if k != "qid"})
        else:
            it["shared_ok"] = False
    print(f"[step1] shared ok {sum(1 for it in items if it.get('shared_ok'))}/{len(shared_jobs)} in {time.time()-t0:.1f}s", flush=True)

    for it in items:
        ok = it["exclusive_ok"]
        it["arm_global"] = it["y_neg_exclusive"] if ok else None
        it["is_source"] = it["qid"] in src_ids
        it["is_receiver"] = bool(it.get("shared_ok")) and it["split"] == "blind" and it["qid"] not in src_ids
        it["arm_perq"] = (it.get("y_neg_shared") if it.get("shared_ok") else it.get("y_neg_exclusive")) if ok else None
        it["source_value"] = it.get("source_value") if it.get("shared_ok") else None
        it["train_global"] = {"id": f"q{it['qid']}", "question": it["question"],
                              "answer": it["answer"], "y_neg": it["arm_global"]} if it["arm_global"] else None
        it["train_perq"] = {"id": f"q{it['qid']}", "question": it["question"],
                            "answer": it["answer"], "y_neg": it["arm_perq"]} if it["arm_perq"] else None

    write_jsonl(DATA_DIR / "triples.jsonl", items)
    tg = [it["train_global"] for it in items if it["train_global"]]
    tp = [it["train_perq"] for it in items if it["train_perq"]]
    write_jsonl(DATA_DIR / "train_global.jsonl", tg)
    write_jsonl(DATA_DIR / "train_perq.jsonl", tp)
    summary = {
        "n_items": len(items), "exclusive_ok": len(excl_ok),
        "n_sources": len(sources), "n_shared_ok": sum(1 for it in items if it.get("shared_ok")),
        "n_receivers_in_T": sum(1 for it in items if it["is_receiver"]),
        "blind_authors_used": len(set(it["author"] for it in items if it["split"] == "blind")),
        "train_global": len(tg), "train_perq": len(tp),
        "elapsed_sec": round(time.time() - t0, 1),
        "source_values": [{"qid": s["qid"], "slot": s["slot"], "new_value": s["new_value"]} for s in sources],
    }
    write_json(OUT_DIR / "step1_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
