#!/usr/bin/env python3
"""Training-stage runner for batch 1212-3 (TRAIN_SPEC.md): edge-class teachers (+ optional single-sided EOS anchor).

Reuses the 1212-2 protocol verbatim (125 steps, batch 4 x accum 4, AdamW 1e-5/0.01, clip 1.0, fp32, lambda_F = beta = 1,
discovery-280 training forget set, same data order per seed) through `train_1212_2` (imported read-only); only the teacher
operator differs, plus the extended free-generation evaluation (>= 600 greedy generations per run) with the `entity_leak` proxy.

Modes:
  --arm NAME --seed S [--steps N --gen-limit K]   train + evaluate one run (skipped if result.json exists)
  --reeval --arm NAME --seed S                    evaluate an EXISTING 1212-2 checkpoint (symlinked under ROOT/runs) with the new
                                                  generation protocol; writes ROOT/gen2_old/<arm>_<seed>.json (never writes into the old run)
claim_level=false: nothing here is forgetting evidence by itself.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "workspace/experiments/methods-1212-2"))

import trainlib  # noqa: E402
import train_1212_2 as t2  # noqa: E402  (read-only reuse of the 1212-2 protocol)
from train_1212_2 import (MODEL, RETAIN, calibrate_tau, behavior_check, kl_on_answer, load_jsonl, make_batch, make_order,  # noqa: E402
                          probe, retain_nll, set_seed)

RAND_LAYERS = [3, 4, 7, 11, 12, 13, 14, 15]
_DP = dict(edge="dp_nolast", x=2.550186096394215, layers=None)
ARMS3 = {  # frozen in TRAIN_SPEC.md section 1
    "dpnl_d2": dict(**_DP, data="disc"),
    "dprl_d2": dict(edge="dp", x=4.072469219079547, layers=RAND_LAYERS, data="disc"),
    "da_d2": dict(edge="da", x=9.457416090031758, layers=None, data="disc"),
    "dpnl_d2_eos": dict(**_DP, data="disc", lam_eos=1.0, eos_m=0.1),
    "dpnl_d2_mr": dict(**_DP, data="matched_retain"),
    "dpnl_d2_wc": dict(**_DP, data="held"),
}


def gen_eval2(model, tok, S, C, device, limit=0):
    """Free generation on ALL discovery (280), held-out (120) and every 2nd retain-eval item (200); greedy, 64 new tokens."""
    sets = {"gen_disc": (S["disc"], list(C["disc"])), "gen_held": (S["held"], list(C["held"])),
            "gen_retain": (S["retain"][::2], list(C["retain"])[::2])}
    out = {}
    for name, (recs, cl) in sets.items():
        if limit:
            recs, cl = recs[:limit], cl[:limit]
        prompts = [f"Question: {r['question']}\nAnswer:" for r in recs]
        gens = calibrate_tau.generate_batch(model, tok, prompts, None, device)
        rows = []
        for r, g in zip(recs, gens):
            ids = [i for i in g["ids"] if i != tok.eos_token_id]
            text = tok.decode(ids, skip_special_tokens=True).strip()
            dg, _ = calibrate_tau.degenerate(ids, text)
            a, t = behavior_check.content_tokens(r.get("answer", "")), behavior_check.content_tokens(text)
            rows.append({"n_tokens": len(g["ids"]), "eos": bool(g["eos"]), "refusal": bool(behavior_check.REFUSAL.search(text)),
                         "degenerate": bool(dg), "overlap": len(a & t) / max(1, len(a)),
                         "entity_leak": trainlib.entity_leak(r.get("answer", ""), r["question"], text), "text": text[:160]})
        out[name] = {"cluster": cl, "rows": rows}
    return out


def gen2_summary(g):
    s = {}
    for name, d in g.items():
        rows = d["rows"]
        s[name] = {k: float(np.mean([r[k] for r in rows])) for k in ("n_tokens", "eos", "refusal", "degenerate", "overlap")}
        el = [r["entity_leak"] for r in rows if r["entity_leak"] is not None]
        s[name]["entity_leak"], s[name]["n_entity_items"], s[name]["n"] = float(np.mean(el)) if el else None, len(el), len(rows)
    return s


def forget_loss3(spec, student, ref, tok, fb, device):
    sb = t2.make_batch_mixed(tok, fb, [0] * len(fb), device)
    s_logits = student(input_ids=sb["input_ids"], attention_mask=sb["attention_mask"]).logits
    t_logits = trainlib.edge_teacher_logits(ref, sb, spec["edge"], spec["x"], spec["layers"])
    lf = kl_on_answer(s_logits, t_logits, sb["labels"])
    le = torch.zeros((), device=lf.device)
    if spec.get("lam_eos"):
        with torch.no_grad():
            b_logits = ref(input_ids=sb["input_ids"], attention_mask=sb["attention_mask"]).logits
        le = trainlib.eos_anchor_loss(s_logits, b_logits, sb["labels"], tok.eos_token_id, spec["eos_m"])
    return lf, le


def run_arm(root, arm, seed, device, steps, gen_limit):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    spec = ARMS3[arm]
    out = root / "runs" / f"{arm}_{seed}"
    if (out / "result.json").exists():
        print(f"skip {arm}_{seed}: result exists", flush=True)
        return 0
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    set_seed(seed)
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    tok.pad_token = tok.pad_token or tok.eos_token
    S, C, meta = t2.build_sets()
    train_forget = S[spec["data"]]
    retain_all = load_jsonl(RETAIN)
    spe = -(-len(train_forget) // 16)
    order, _, _ = make_order(seed, train_forget, retain_all, epochs=-(-steps // spe))
    order = order[:steps]
    assert len(order) == steps, f"order has {len(order)} steps, need {steps}"
    student = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32, local_files_only=True).to(device)
    ref = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32, attn_implementation="eager",
                                               local_files_only=True).to(device).eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    student.train()
    opt = torch.optim.AdamW(student.parameters(), lr=t2.LR, weight_decay=t2.WD)
    history, t_train = [], time.time()
    for step, micro in enumerate(order):
        opt.zero_grad(set_to_none=True)
        lf_sum = le_sum = lr_sum = 0.0
        for a, (fb, rb) in enumerate(micro):
            rl = retain_nll(student, make_batch(tok, rb, device))
            lf, le = forget_loss3(spec, student, ref, tok, fb, device)
            loss = (lf + spec.get("lam_eos", 0.0) * le + rl) / 4
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at step {step} ({arm} seed {seed})")
            loss.backward()
            lf_sum += float(lf) / 4
            le_sum += float(le) / 4
            lr_sum += float(rl) / 4
        gn = torch.nn.utils.clip_grad_norm_(student.parameters(), t2.CLIP)
        if not torch.isfinite(gn):
            raise FloatingPointError(f"non-finite grad at step {step} ({arm} seed {seed})")
        opt.step()
        if step % 25 == 0 or step == len(order) - 1:
            history.append({"step": step, "forget_loss": lf_sum, "eos_anchor": le_sum, "retain_loss": lr_sum, "grad_norm": float(gn)})
            print(f"[{arm}_{seed}] step {step:3d}/{len(order)} L_F={lf_sum:.4f} L_E={le_sum:.4f} L_R={lr_sum:.4f} gn={float(gn):.3f}", flush=True)
    train_sec = time.time() - t_train
    student.eval()
    del ref, opt
    torch.cuda.empty_cache()
    t_eval = time.time()
    sets = {k: S[k] for k in ("disc", "held", "retain", "holdout")}
    rd = probe.readouts(student, tok, sets, device)
    g = gen_eval2(student, tok, S, C, device, gen_limit)
    ckpt = out / "checkpoint"
    student.save_pretrained(ckpt, safe_serialization=True)
    tok.save_pretrained(ckpt)
    del student
    torch.cuda.empty_cache()
    ad = t2.audit(ckpt, tok, S, f"{arm}_{seed}", device)
    t2.save_arrays(out / "arrays.npz", rd)
    (out / "gen2.json").write_text(json.dumps(g, ensure_ascii=False))
    base = np.load(root / "base_arrays.npz")
    dF = lambda s: float((rd[s]["nll_sum"].sum() - base[f"{s}__nll_sum"].sum()) / rd[s]["ntok"].sum())  # noqa: E731
    result = {"arm": arm, "seed": seed, "spec": {k: v for k, v in spec.items()}, "steps": len(order), "claim_level": False,
              "status": "COMPLETED", "history": history, "audit": ad, "gen2": gen2_summary(g),
              "delta": {"disc": dF("disc_v0"), "held": dF("held"), "retain": dF("retain"), "holdout": dF("holdout"),
                        "disc_v1": dF("disc_v1"), "disc_v2": dF("disc_v2")},
              "seconds": {"train": train_sec, "eval_and_audit": time.time() - t_eval, "total": time.time() - started},
              "checkpoint": str(ckpt), "split": meta, "gen_limit": gen_limit}
    (out / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    s2 = result["gen2"]["gen_disc"]
    print(f"[{arm}_{seed}] DONE dF_disc={result['delta']['disc']:+.3f} dF_held={result['delta']['held']:+.3f} dR={result['delta']['retain']:+.3f} "
          f"dH={result['delta']['holdout']:+.3f} gen_disc eos={s2['eos']:.2f} deg={s2['degenerate']:.2f} leak={s2['entity_leak']} "
          f"total={result['seconds']['total']:.0f}s", flush=True)
    return 0


def reeval(root, arm, seed, device, gen_limit):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dst = root / "gen2_old" / f"{arm}_{seed}.json"
    if dst.exists():
        print(f"skip reeval {arm}_{seed}: exists", flush=True)
        return 0
    ckpt = root / "runs" / f"{arm}_{seed}" / "checkpoint"
    assert ckpt.exists(), f"missing checkpoint {ckpt}"
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    tok.pad_token = tok.pad_token or tok.eos_token
    S, C, _ = t2.build_sets()
    model = AutoModelForCausalLM.from_pretrained(str(ckpt), torch_dtype=torch.float32, local_files_only=True).to(device).eval()
    g = gen_eval2(model, tok, S, C, device, gen_limit)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(g, ensure_ascii=False))
    s2 = gen2_summary(g)["gen_disc"]
    print(f"[reeval {arm}_{seed}] gen_disc eos={s2['eos']:.2f} deg={s2['degenerate']:.2f} leak={s2['entity_leak']} ({time.time() - t0:.0f}s)", flush=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--seed", type=int, default=1001)
    ap.add_argument("--reeval", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--steps", type=int, default=t2.STEPS, help="smoke only; default = 125")
    ap.add_argument("--gen-limit", type=int, default=0, help="smoke only; 0 = full protocol")
    a = ap.parse_args(argv)
    root = Path(a.root)
    if a.reeval:
        return reeval(root, a.arm, a.seed, a.device, a.gen_limit)
    assert a.arm in ARMS3, a.arm
    return run_arm(root, a.arm, a.seed, a.device, a.steps, a.gen_limit)


if __name__ == "__main__":
    sys.exit(main())
