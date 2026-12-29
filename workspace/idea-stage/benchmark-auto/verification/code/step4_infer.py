"""Step 4 (R2): inference on original X and paraphrase probes, with pre-update cache & lookup control."""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import (CKPT_DIR, DATA_DIR, OUT_DIR, SEEDS, api_chat, write_json, write_jsonl)
from model_utils import greedy_generate, load_base, load_lora

PROBE_PROMPT = """Rewrite the following question using different wording while preserving its exact meaning, subject, date, and requested fact. Output ONLY the rewritten question, nothing else.
Question: {q}
Rewrite:"""


def make_probe(q, seed):
    r = api_chat([{"role": "user", "content": PROBE_PROMPT.format(q=q)}],
                 max_tokens=1200, temperature=0.3, seed=seed)
    return r["content"].strip().strip('"')


def main():
    t0 = time.time()
    items = [json.loads(l) for l in (DATA_DIR / "triples.jsonl").read_text().splitlines() if l.strip()]
    items = [it for it in items if it["arm_global"] and it["arm_perq"]]
    # 1 paraphrase probe per item (pilot: G uses original + 1 paraphrase; noted in report)
    def job(it):
        return it["qid"], make_probe(it["question"], SEEDS[0] + it["qid"])
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(job, it) for it in items]
        probes = {f.result()[0]: f.result()[1] for f in as_completed(futs)}
    for it in items:
        it["probe1"] = probes.get(it["qid"], "")
    write_jsonl(DATA_DIR / "probes.jsonl", items)
    print(f"[step4] probes {len(probes)}/{len(items)} in {time.time()-t0:.1f}s", flush=True)

    tok, base = load_base()
    # Pre-update cache on X and probe
    pre = {}
    for it in items:
        txt, n, tr = greedy_generate(tok, base, it["question"])
        ptxt, pn, ptr = greedy_generate(tok, base, it["probe1"])
        pre[it["qid"]] = {"base_X": txt, "base_X_tok": n, "base_X_trunc": tr,
                          "base_probe": ptxt, "base_probe_tok": pn, "base_probe_trunc": ptr}
    write_json(OUT_DIR / "pre_update_cache.json", pre)
    print(f"[step4] pre-update cache done in {time.time()-t0:.1f}s", flush=True)

    models = {
        "no_update": base,
        "arm_global": load_lora(tok, CKPT_DIR / "arm_global"),
        "arm_perq": load_lora(tok, CKPT_DIR / "arm_perq"),
    }
    outputs = []
    for mname, model in models.items():
        for it in items:
            for key, q in [("X", it["question"]), ("probe1", it["probe1"])]:
                txt, n, tr = greedy_generate(tok, model, q)
                outputs.append({"model": mname, "qid": it["qid"], "author": it["author"],
                                "split": it["split"], "is_source": it["is_source"],
                                "is_receiver": it["is_receiver"], "key": key,
                                "output": txt, "n_tokens": n, "truncated": tr})
        print(f"[step4] {mname} done in {time.time()-t0:.1f}s", flush=True)
    # Lookup control: on X returns arm_global Y_neg verbatim; on probes falls back to pre-update cache
    for it in items:
        outputs.append({"model": "lookup", "qid": it["qid"], "author": it["author"],
                        "split": it["split"], "is_source": it["is_source"],
                        "is_receiver": it["is_receiver"], "key": "X",
                        "output": it["arm_global"], "n_tokens": -1, "truncated": False})
        outputs.append({"model": "lookup", "qid": it["qid"], "author": it["author"],
                        "split": it["split"], "is_source": it["is_source"],
                        "is_receiver": it["is_receiver"], "key": "probe1",
                        "output": pre[it["qid"]]["base_probe"], "n_tokens": -1, "truncated": False})
    write_jsonl(OUT_DIR / "raw_outputs.jsonl", outputs)
    write_json(OUT_DIR / "step4_summary.json", {
        "n_items": len(items), "n_outputs": len(outputs),
        "models": list(models.keys()) + ["lookup"],
        "elapsed_sec": round(time.time() - t0, 1),
    })
    print(json.dumps({"n_items": len(items), "n_outputs": len(outputs),
                      "elapsed_sec": round(time.time() - t0, 1)}, indent=2))


if __name__ == "__main__":
    main()
