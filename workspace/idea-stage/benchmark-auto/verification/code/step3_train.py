"""Step 3 (R2): train two arms (global-exclusive vs per-question) with LoRA SFT + retain replay.

Both arms start from the SAME frozen initial checkpoint, same trainable parameter set,
same retain replay, same seed and step budget. No mixing of assignment versions.
"""
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import (CKPT_DIR, DATA_DIR, OUT_DIR, SEEDS, TOFU_DIR, read_jsonl, write_json)
from model_utils import train_lora_sft

RETENTION_RATIO = 1.0  # equal retain replay rows to target rows


def load_retain(n, seed):
    rows = [json.loads(l) for l in (TOFU_DIR / "retain90.json").read_text().splitlines() if l.strip()]
    rng = random.Random(seed)
    picked = rng.sample(rows, min(n, len(rows)))
    return [(r["question"], r["answer"]) for r in picked]


def main():
    t0 = time.time()
    tg = read_jsonl(DATA_DIR / "train_global.jsonl")
    tp = read_jsonl(DATA_DIR / "train_perq.jsonl")
    # common comparable questions only (present in both arms)
    gmap = {r["id"]: r for r in tg}
    pmap = {r["id"]: r for r in tp}
    common = sorted(set(gmap) & set(pmap))
    rows_g = [(gmap[k]["question"], gmap[k]["y_neg"]) for k in common]
    rows_p = [(pmap[k]["question"], pmap[k]["y_neg"]) for k in common]
    retain = load_retain(max(len(common), 1), SEEDS[0])
    full_g = rows_g + retain
    full_p = rows_p + retain
    write_json(OUT_DIR / "step3_train_manifest.json", {
        "common_questions": len(common), "target_rows_per_arm": len(common),
        "retain_rows": len(retain), "total_rows_per_arm": len(full_g),
        "seed": SEEDS[0], "lr": 3e-4, "epochs": 12, "batch_size": 4, "grad_accum": 2,
        "effective_batch": 8,
        "lora_r": 8, "lora_alpha": 16, "target_modules": ["q_proj", "v_proj"],
    })
    stats = {}
    stats["global"] = train_lora_sft(full_g, CKPT_DIR / "arm_global", seed=SEEDS[0],
                                     lr=3e-4, epochs=12, batch_size=4, grad_accum=2)
    print("[step3] global done", stats["global"], flush=True)
    stats["perq"] = train_lora_sft(full_p, CKPT_DIR / "arm_perq", seed=SEEDS[0],
                                   lr=3e-4, epochs=12, batch_size=4, grad_accum=2)
    print("[step3] perq done", stats["perq"], flush=True)
    stats["elapsed_sec"] = round(time.time() - t0, 1)
    write_json(OUT_DIR / "step3_summary.json", stats)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
