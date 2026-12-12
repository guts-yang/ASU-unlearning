#!/usr/bin/env python3
"""EXPLORATORY (NOT pre-registered): greedy generation for teacher variants that PROBE_SPEC.md did not list in GEN_VARIANTS.

Added after the Part T results were read (G_late / dp_late had far smaller EOS damage than G at matched D).  Uses the matched
parameters x already solved in frontier/results.json; same 64 prompts, same degeneracy rule.  Output is labelled exploratory.

  python explore_gen.py --frontier RUNROOT/frontier/results.json --out RUNROOT/frontier/explore_gen.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import frontier as F  # noqa: E402

EXTRA = ["G_late", "dp_late", "dp_rl", "dp_rp", "dp_shuf"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--frontier", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(F.probe.MODEL, local_files_only=True)
    tok.pad_token = tok.pad_token or tok.eos_token
    res = json.loads(Path(args.frontier).read_text())
    forget = F.probe.load_jsonl(F.probe.FORGET)
    disc_cl, _ = F.probe.split_clusters(len(forget) // 20)
    drecs, _ = F.probe.records_of(forget, disc_cl)
    pick = np.linspace(0, len(drecs) - 1, F.GEN_N).astype(int)
    prompts = [f"Question: {drecs[i]['question']}\nAnswer:" for i in pick]
    model = F.probe.load_model("cuda", "eager")
    out = {"EXPLORATORY_NOT_PREREGISTERED": True, "claim_level": False, "rows": {}}
    t0 = time.time()
    for rk, pts in res["points"].items():
        out["rows"][rk] = {}
        for name in EXTRA:
            p = pts.get(name)
            if not p or p["status"].startswith("UNREACHABLE"):
                continue
            g = F.gen_summary(tok, F.generate(model, tok, prompts, name, p["x"], "cuda"))
            out["rows"][rk][name] = {"x": p["x"], **g}
            print(f"[ref {rk}] {name} x={p['x']:.3f} deg={g['deg']:.3f} eos_term={g['eos_term']:.3f} len={g['mean_tokens']:.1f}", flush=True)
    out["seconds"] = time.time() - t0
    Path(args.out).write_text(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
