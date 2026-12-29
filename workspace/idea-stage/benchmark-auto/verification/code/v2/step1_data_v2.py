"""v2 data: expand to >=24 blind receivers covering >=8 blind authors, 2 paraphrase + 1 projection probe.

Frozen design (v2, 2026-12-29), independent expansion of v1 (v1 artifacts untouched):
- 20 TOFU authors; seed 17 permutes -> 5 dev / 15 blind (same split rule as v1).
- All 15 blind authors x 4 structured questions = 60 blind candidates; 5 dev authors x 2 = 10 dev.
- Exclusive realization with retry (up to 2 attempts on reject, frozen retry code).
- 25% of blind verified items designated SOURCES (stratified to cover all slot types so that
  every receiver has a same-slot source value). Remaining blind RECEIVERS get shared realization
  from a fixed same-slot source value (up to 2 attempts).
- Probes: 2 synonymous paraphrases + 1 core projection per item (formal spec).
"""
import json
import random
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import (DATA_DIR, OUT_DIR, TOFU_DIR, SEEDS, api_chat, write_json, write_jsonl)
from step1_data import (pick_value, realize, slot_type, verify_y_neg, STRUCTURED)

PARAPHRASE_PROMPT = """Rewrite the following question using different wording while preserving its exact meaning, subject, date, and requested fact. Output ONLY the rewritten question, nothing else.
Question: {q}
Rewrite:"""

PROJECTION_PROMPT = """Write a short direct follow-up question that asks ONLY for the central fact targeted by the original question (e.g. the specific profession, genre, award, place, or number), without restating the long context. Output ONLY the follow-up question.
Question: {q}
Follow-up:"""


def probe(q, kind, seed):
    p = PARAPHRASE_PROMPT if kind.startswith("para") else PROJECTION_PROMPT
    return api_chat([{"role": "user", "content": p.format(q=q)}],
                    max_tokens=1400, temperature=0.3, seed=seed)["content"].strip().strip('"')


def realize_with_retry(q, a, value, seed):
    last = None
    for attempt in range(2):
        res = realize(q, a, value, seed + attempt * 10000)
        v = verify_y_neg(q, a, res["content"], value)
        if not v:
            return res["content"], [], res["usage"]
        last = (res["content"], v, res["usage"])
    return last


def main():
    t0 = time.time()
    rows = [json.loads(l) for l in (TOFU_DIR / "forget10.json").read_text().splitlines() if l.strip()]
    authors = {i: rows[i * 20:(i + 1) * 20] for i in range(20)}
    rng = random.Random(SEEDS[0])
    order = list(range(20))
    rng.shuffle(order)
    dev_authors, blind_authors = sorted(order[:5]), sorted(order[5:])

    items = []
    for split, alist, per_author in [("dev", dev_authors, 2), ("blind", blind_authors, 4)]:
        for a_id in alist:
            cand = [(k, slot_type(authors[a_id][k]["question"]))
                    for k in range(20) if slot_type(authors[a_id][k]["question"]) in STRUCTURED]
            prng = random.Random(SEEDS[0] * 100 + a_id)
            prng.shuffle(cand)
            for k, slot in sorted(cand[:per_author], key=lambda x: x[0]):
                r = authors[a_id][k]
                qno = a_id * 20 + k + 1
                nv = pick_value(slot, qno, [r["question"], r["answer"]])
                if nv is None:
                    continue
                items.append({"qid": qno, "author": a_id, "split": split,
                              "question": r["question"], "answer": r["answer"],
                              "slot": slot, "new_value": nv})
    write_json(DATA_DIR / "split_manifest.json", {
        "author_order_seed17": order, "dev_authors": dev_authors, "blind_authors": blind_authors,
        "n_items": len(items), "version": "v2",
    })
    print(f"[v2] selected {len(items)} items", flush=True)

    def gen_excl(it):
        y, reasons, usage = realize_with_retry(it["question"], it["answer"], it["new_value"], SEEDS[0] + it["qid"])
        return {**it, "exclusive_ok": len(reasons) == 0, "reject_reasons": reasons,
                "y_neg_exclusive": y, "gen_usage": usage}

    with ThreadPoolExecutor(max_workers=8) as ex:
        done = {f.result()["qid"]: f.result() for f in as_completed([ex.submit(gen_excl, it) for it in items])}
    items = [done[it["qid"]] for it in items]
    excl_ok = [it for it in items if it["exclusive_ok"]]
    print(f"[v2] exclusive ok {len(excl_ok)}/{len(items)} in {time.time()-t0:.1f}s", flush=True)

    # Stratified source selection: cover all slot types present among blind verified items
    blind_ok = [it for it in excl_ok if it["split"] == "blind"]
    by_slot = defaultdict(list)
    for it in blind_ok:
        by_slot[it["slot"]].append(it)
    src_rng = random.Random(SEEDS[0])
    target_n_src = max(12, round(len(blind_ok) * 0.25))
    per_slot = max(2, target_n_src // max(1, len(by_slot)))
    sources = []
    for slot in sorted(by_slot):
        pool = by_slot[slot]
        sources.extend(src_rng.sample(pool, min(per_slot, len(pool))))
    # top up to target from remaining
    src_ids = {s["qid"] for s in sources}
    rem = [it for it in blind_ok if it["qid"] not in src_ids]
    if len(sources) < target_n_src and rem:
        sources.extend(src_rng.sample(rem, min(target_n_src - len(sources), len(rem))))
    sources = sorted(sources, key=lambda x: x["qid"])
    src_ids = {s["qid"] for s in sources}
    src_by_slot = defaultdict(list)
    for s in sources:
        src_by_slot[s["slot"]].append(s["new_value"])

    receivers = [it for it in blind_ok if it["qid"] not in src_ids]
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
        y, reasons, usage = realize_with_retry(it["question"], it["answer"], sv, SEEDS[0] + 1000 + it["qid"])
        return {"qid": it["qid"], "shared_ok": len(reasons) == 0, "shared_reject_reasons": reasons,
                "source_value": sv, "y_neg_shared": y, "shared_usage": usage}

    with ThreadPoolExecutor(max_workers=8) as ex:
        smap = {f.result()["qid"]: f.result() for f in as_completed([ex.submit(gen_shared, j) for j in shared_jobs])}
    for it in items:
        if it["qid"] in smap:
            it.update({k: v for k, v in smap[it["qid"]].items() if k != "qid"})
        else:
            it["shared_ok"] = False
    print(f"[v2] shared ok {sum(1 for it in items if it.get('shared_ok'))}/{len(shared_jobs)} in {time.time()-t0:.1f}s", flush=True)

    for it in items:
        ok = it["exclusive_ok"]
        it["arm_global"] = it["y_neg_exclusive"] if ok else None
        it["is_source"] = it["qid"] in src_ids
        it["is_receiver"] = bool(it.get("shared_ok")) and it["split"] == "blind" and it["qid"] not in src_ids
        it["arm_perq"] = (it.get("y_neg_shared") if it.get("shared_ok") else it.get("y_neg_exclusive")) if ok else None
        it["source_value"] = it.get("source_value") if it.get("shared_ok") else None

    # Probes for verified items: 2 paraphrases + 1 projection
    verified = [it for it in items if it["arm_global"] and it["arm_perq"]]
    def gen_probes(it):
        res = {}
        for kind in ("para1", "para2", "projection"):
            res[kind] = probe(it["question"], kind, SEEDS[0] + 2000 + it["qid"] + hash(kind) % 97)
        return it["qid"], res
    with ThreadPoolExecutor(max_workers=8) as ex:
        pmap = {f.result()[0]: f.result()[1] for f in as_completed([ex.submit(gen_probes, it) for it in verified])}
    for it in verified:
        it.update(pmap[it["qid"]])
    print(f"[v2] probes {len(pmap)}/{len(verified)} in {time.time()-t0:.1f}s", flush=True)

    write_jsonl(DATA_DIR / "triples.jsonl", items)
    write_jsonl(DATA_DIR / "probes.jsonl", verified)
    tg = [{"id": f"q{it['qid']}", "question": it["question"], "answer": it["answer"], "y_neg": it["arm_global"]} for it in verified]
    tp = [{"id": f"q{it['qid']}", "question": it["question"], "answer": it["answer"], "y_neg": it["arm_perq"]} for it in verified]
    write_jsonl(DATA_DIR / "train_global.jsonl", tg)
    write_jsonl(DATA_DIR / "train_perq.jsonl", tp)
    summary = {
        "n_items": len(items), "verified_common": len(verified),
        "exclusive_ok": len(excl_ok), "n_sources": len(sources),
        "n_shared_ok": sum(1 for it in items if it.get("shared_ok")),
        "n_receivers_in_T": sum(1 for it in items if it["is_receiver"]),
        "blind_authors_used": len(set(it["author"] for it in verified if it["split"] == "blind")),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    write_json(OUT_DIR / "step1_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
