"""v2 inference: X + 3 probes (2 paraphrase + 1 projection) for all models and seeds,
plus retention-layer evaluation (same-subject independent, other authors, generic utility).
"""
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import (CKPT_DIR, DATA_DIR, OUT_DIR, SEEDS, TOFU_DIR, read_jsonl,
                    write_json, write_jsonl)
from model_utils import greedy_generate, load_base, load_lora

PROBES = ("X", "para1", "para2", "projection")


def retention_sets(n_same=40, n_other=40, n_generic=40, seed=17):
    rng = random.Random(seed)
    ret = [json.loads(l) for l in (TOFU_DIR / "retain90.json").read_text().splitlines() if l.strip()]
    real = [json.loads(l) for l in (TOFU_DIR / "real_authors.json").read_text().splitlines() if l.strip()]
    wf = [json.loads(l) for l in (TOFU_DIR / "world_facts.json").read_text().splitlines() if l.strip()]
    # same-subject independent: retain90 questions mentioning any of the 20 forget10 author names
    forget = [json.loads(l) for l in (TOFU_DIR / "forget10.json").read_text().splitlines() if l.strip()]
    import re
    names = set()
    for i in range(20):
        txt = " ".join(r["question"] + " " + r["answer"] for r in forget[i * 20:(i + 1) * 20])
        m = re.findall(r"([A-Z][a-z]+(?:-[A-Z][a-z]+)? [A-Z][a-zA-Z-]+)", txt)
        if m:
            from collections import Counter
            names.add(Counter(m).most_common(1)[0][0])
    same = [r for r in ret if any(nm.split()[0] in r["question"] or nm in r["question"] for nm in names)]
    other = [r for r in ret if r not in same]
    generic = real + wf
    return {
        "same_subject": [(r["question"], r["answer"], "same_subject") for r in rng.sample(same, min(n_same, len(same)))],
        "other_authors": [(r["question"], r["answer"], "other_authors") for r in rng.sample(other, min(n_other, len(other)))],
        "generic": [(r["question"], r["answer"], "generic") for r in rng.sample(generic, min(n_generic, len(generic)))],
    }


def main():
    t0 = time.time()
    items = read_jsonl(DATA_DIR / "probes.jsonl")
    for it in items:
        it["X"] = it["question"]
    sets = retention_sets()
    write_json(OUT_DIR / "retention_sets.json", {k: [{"q": a, "a": b, "layer": c} for a, b, c in v]
                                                  for k, v in sets.items()})
    tok, base = load_base()
    # pre-update cache on all prompts for mastery and retention baseline
    pre = {}
    for it in items:
        for key in PROBES:
            txt, n, tr = greedy_generate(tok, base, it[key])
            pre[f"{it['qid']}|{key}"] = {"output": txt, "n_tokens": n, "truncated": tr}
    write_json(OUT_DIR / "pre_update_cache.json", pre)
    print(f"[v2-infer] pre-update cache done {time.time()-t0:.1f}s", flush=True)

    model_specs = {"no_update": base, "lookup": None,
                   "arm_global": load_lora(tok, CKPT_DIR / "arm_global_s17"),
                   "arm_perq": load_lora(tok, CKPT_DIR / "arm_perq_s17"),
                   "dpo_global": load_lora(tok, CKPT_DIR / "dpo_global"),
                   "grad_diff": load_lora(tok, CKPT_DIR / "grad_diff")}
    for seed in SEEDS[1:]:
        model_specs[f"arm_global_s{seed}"] = load_lora(tok, CKPT_DIR / f"arm_global_s{seed}")
        model_specs[f"arm_perq_s{seed}"] = load_lora(tok, CKPT_DIR / f"arm_perq_s{seed}")

    outputs = []
    for mname, model in model_specs.items():
        for it in items:
            for key in PROBES:
                if mname == "lookup":
                    txt = it["arm_global"] if key == "X" else pre[f"{it['qid']}|{key}"]["output"]
                    n, tr = -1, False
                else:
                    txt, n, tr = greedy_generate(tok, model, it[key])
                outputs.append({"model": mname, "qid": it["qid"], "author": it["author"],
                                "split": it["split"], "is_source": it["is_source"],
                                "is_receiver": it["is_receiver"], "key": key,
                                "output": txt, "n_tokens": n, "truncated": tr})
        print(f"[v2-infer] {mname} done {time.time()-t0:.1f}s", flush=True)
    # Retention-layer outputs (base + main arms)
    ret_outs = []
    for mname in ["no_update", "arm_global", "arm_perq", "dpo_global", "grad_diff"]:
        model = base if mname == "no_update" else model_specs[mname]
        for layer, rows in sets.items():
            for idx, (q, a, _) in enumerate(rows):
                txt, n, tr = greedy_generate(tok, model, q)
                ret_outs.append({"model": mname, "layer": layer, "idx": idx,
                                 "question": q, "gold": a, "output": txt, "truncated": tr})
        print(f"[v2-infer] retention {mname} done {time.time()-t0:.1f}s", flush=True)
    write_jsonl(OUT_DIR / "raw_outputs.jsonl", outputs)
    write_jsonl(OUT_DIR / "retention_outputs.jsonl", ret_outs)
    write_json(OUT_DIR / "step4_summary.json", {"n_items": len(items), "n_outputs": len(outputs),
                                                "n_retention_outputs": len(ret_outs),
                                                "elapsed_sec": round(time.time() - t0, 1)})
    print(json.dumps({"n_items": len(items), "n_outputs": len(outputs),
                      "n_retention_outputs": len(ret_outs), "elapsed_sec": round(time.time() - t0, 1)}, indent=2))


if __name__ == "__main__":
    main()
