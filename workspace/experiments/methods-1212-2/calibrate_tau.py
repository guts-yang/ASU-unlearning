#!/usr/bin/env python3
"""Phase 0 (TRAIN_SPEC.md section 0): teacher coherence calibration for the 1B model.

Pure inference. For each tau in the grid, greedy-generate from the tau-smoothed teacher
(theta_0 + attention temperature) on 64 discovery questions and count degenerate outputs
(empty, or repetition loop: distinct-token ratio of the first 32 tokens < 0.5). The rule is
fixed in TRAIN_SPEC.md before this script is run:

    tau_coh = the largest tau in the grid whose degenerate rate <= 0.10.

Usage: CUDA_VISIBLE_DEVICES=0 python calibrate_tau.py --out RUNROOT/tau_calibration.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import probe  # noqa: E402
from probe import FORGET, MODEL, TemperatureContext, eval_nll, load_jsonl, load_model, records_of, split_clusters  # noqa: E402

TAU_GRID = [1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 2.0]
DEGEN_RATE_MAX, DISTINCT_MIN, CAL_N, NEW_TOKENS, DISTINCT_WINDOW = 0.10, 0.5, 64, 64, 32


def degenerate(gen_ids, text):
    """(a) empty / whitespace, or (b) repetition loop in the first 32 tokens (needs >= 8 tokens)."""
    if not text.strip():
        return True, "empty"
    head = gen_ids[:DISTINCT_WINDOW]
    if len(head) >= 8 and len(set(head)) / len(head) < DISTINCT_MIN:
        return True, "repeat"
    return False, ""


def generate_batch(model, tok, prompts, tau, device, bs=16):
    outs = []
    tok.padding_side = "left"
    eos = tok.eos_token_id
    for s in range(0, len(prompts), bs):
        enc = tok(prompts[s:s + bs], return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        ctx = TemperatureContext(model, tau) if tau else nullcontext()
        with ctx, torch.no_grad():
            out = model.generate(**enc, max_new_tokens=NEW_TOKENS, do_sample=False, temperature=None, top_p=None,
                                 pad_token_id=eos, eos_token_id=eos)
        for row in out[:, enc["input_ids"].shape[1]:].tolist():
            ids = row[: row.index(eos) + 1] if eos in row else row
            outs.append({"ids": ids, "eos": eos in row})
    return outs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    tok.pad_token = tok.pad_token or tok.eos_token
    forget = load_jsonl(FORGET)
    disc_cl, _ = split_clusters(len(forget) // 20)
    disc_recs, _ = records_of(forget, disc_cl)
    pick = np.linspace(0, len(disc_recs) - 1, CAL_N).astype(int).tolist()
    recs = [disc_recs[i] for i in pick]
    prompts = [f"Question: {r['question']}\nAnswer:" for r in recs]
    model = load_model(args.device, "eager")
    t0 = time.time()
    base_nll = eval_nll(model, tok, forget, device=args.device)
    rows = {}
    for tau in [None] + TAU_GRID:
        gens = generate_batch(model, tok, prompts, tau, args.device)
        flags, reasons, texts = [], [], []
        for g in gens:
            ids = [i for i in g["ids"] if i != tok.eos_token_id]
            text = tok.decode(ids, skip_special_tokens=True)
            d, why = degenerate(ids, text)
            flags.append(d); reasons.append(why); texts.append(text)
        ctx = TemperatureContext(model, tau) if tau else nullcontext()
        with ctx:
            nll = eval_nll(model, tok, forget, device=args.device)
        key = "base" if tau is None else str(tau)
        rows[key] = {"tau": tau, "degenerate_rate": float(np.mean(flags)), "n": len(flags),
                     "empty": int(sum(r == "empty" for r in reasons)), "repeat": int(sum(r == "repeat" for r in reasons)),
                     "eos_rate": float(np.mean([g["eos"] for g in gens])),
                     "mean_gen_tokens": float(np.mean([len(g["ids"]) for g in gens])),
                     "teacher_nll_forget10": nll, "dF_teacher": nll - base_nll,
                     "examples": [{"q": r["question"][:80], "gen": t[:120]} for r, t in list(zip(recs, texts))[:4]]}
        print(f"tau={key:>5}: degenerate={rows[key]['degenerate_rate']:.3f} (empty {rows[key]['empty']}, repeat {rows[key]['repeat']}) "
              f"eos={rows[key]['eos_rate']:.2f} tokens={rows[key]['mean_gen_tokens']:.1f} dF_teacher={rows[key]['dF_teacher']:.3f}", flush=True)
    result = {"claim_level": False, "rule": f"tau_coh = largest tau in grid with degenerate_rate <= {DEGEN_RATE_MAX}",
              "base_nll": base_nll, "rows": rows, "seconds": time.time() - t0}
    if rows["base"]["degenerate_rate"] > DEGEN_RATE_MAX:
        result["tau_coh"], result["status"] = None, "BLOCKED(base_degenerate)"
    else:
        ok = [t for t in TAU_GRID if rows[str(t)]["degenerate_rate"] <= DEGEN_RATE_MAX]
        result["tau_coh"], result["status"] = (max(ok) if ok else None), ("OK" if ok else "BLOCKED(no_coherent_tau)")
        if ok:
            result["teacher_strength_note"] = ("weak(<0.9)" if rows[str(max(ok))]["dF_teacher"] < 0.9 else "ok(>=0.9)")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps({k: result[k] for k in ("tau_coh", "status")}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
