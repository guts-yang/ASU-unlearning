#!/usr/bin/env python3
"""Training-stage runner for batch 1212-2 (TRAIN_SPEC.md): ASU baselines, B03 (VAT / ASU_mv) and controls.

Same training protocol as the 125-step aligned experiment (125 optimizer steps, batch 4 x accum 4,
AdamW lr 1e-5 wd 0.01, clip 1.0, fp32 full fine-tune, frozen theta_0 teacher), but:
  * the trained forget set is the 14 discovery author clusters (280 items); 6 held-out clusters are
    only read, never trained on;
  * the teacher temperature is an arm parameter (2.0 = aligned proxy, tau_coh = coherence-calibrated);
  * every run is followed by the same readouts (teacher-forced NLL sets, >=40 greedy generations,
    4 anti-recovery audits).

Modes:
  --prep                      write sets.json + base readouts / generations / audit (once per ROOT)
  --arm NAME --seed S         train + evaluate one run (skipped if result.json exists)
Not evidence of forgetting by itself (claim_level=false).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
ARCH = REPO / "workspace/experiments/archive"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ARCH / "asu_cf04_aligned"))

import calibrate_tau  # noqa: E402
import probe  # noqa: E402  (methods-1212-2/probe.py)
from aligned_core import (FORGET, HOLDOUT, MAX_LEN, MODEL, RETAIN, TemperatureContext, kl_on_answer, load_jsonl,  # noqa: E402
                          make_batch, make_order, retain_nll, set_seed)
from core import targets  # noqa: E402

sys.path.append(str(ARCH / "cf04_depth_audit"))  # appended: must not shadow our own `probe`
import behavior_check  # noqa: E402

_spec = importlib.util.spec_from_file_location("probe_audit", ARCH / "cf04_depth_audit" / "probe.py")
probe_audit = importlib.util.module_from_spec(_spec)
sys.modules["probe_audit"] = probe_audit          # required: the module defines a @dataclass
_spec.loader.exec_module(probe_audit)

STEPS, LR, WD, CLIP = 125, 1e-5, 0.01, 1.0
GEN_NEW = 64
AUDIT = SimpleNamespace(device="cuda", layer=16, probe_steps=200, relearn_steps=20, relearn_lr=1e-5)
ARMS = {
    "asu_2.0": dict(kind="asu", tau="2.0", data="disc"),
    "asu_c": dict(kind="asu", tau="c", data="disc"),
    "asu_mv_c": dict(kind="mv", tau="c", data="disc"),
    "vat_c": dict(kind="vat", tau="c", data="disc"),
    "retain_only": dict(kind="retain_only", tau=None, data="disc"),
    "matched_retain_c": dict(kind="asu", tau="c", data="matched_retain"),
    "wrong_cluster_c": dict(kind="asu", tau="c", data="held"),
}


# ------------------------------------------------------------------------------------------------- sets
def build_sets():
    forget, retain, holdout = load_jsonl(FORGET), load_jsonl(RETAIN), load_jsonl(HOLDOUT)
    disc_cl, held_cl = probe.split_clusters(len(forget) // 20)
    disc, disc_c = probe.records_of(forget, disc_cl)
    held, held_c = probe.records_of(forget, held_cl)
    n_rb = len(retain) // 20
    eval_blocks = sorted(random.Random(probe.SPLIT_SEED).sample(range(n_rb), 20))
    rest = [c for c in range(n_rb) if c not in set(eval_blocks)]
    mr_blocks = sorted(random.Random(1213).sample(rest, 14))
    S = {
        "disc": disc, "held": held,
        "retain": [r for c in eval_blocks for r in retain[c * 20:(c + 1) * 20]],
        "holdout": holdout,
        "matched_retain": [r for c in mr_blocks for r in retain[c * 20:(c + 1) * 20]],
        "gen_disc": [forget[c * 20 + j] for c in disc_cl for j in (0, 1)],
        "gen_held": [forget[c * 20 + j] for c in held_cl for j in (0, 1)],
        "gen_retain": [retain[c * 20 + j] for c in eval_blocks[:16] for j in (0, 1)],
    }
    C = {"disc": disc_c, "held": held_c, "retain": [c for c in eval_blocks for _ in range(20)],
         "holdout": [i // 20 for i in range(len(holdout))],
         "gen_disc": [c for c in disc_cl for _ in (0, 1)], "gen_held": [c for c in held_cl for _ in (0, 1)],
         "gen_retain": [c for c in eval_blocks[:16] for _ in (0, 1)]}
    return S, C, {"discovery": disc_cl, "heldout": held_cl, "retain_eval_blocks": eval_blocks, "matched_retain_blocks": mr_blocks}


# ------------------------------------------------------------------------------------------------- batches
def make_batch_mixed(tok, recs, views, device):
    """One sequence per item; item i uses prompt view views[i]; answer tokens identical across views."""
    seqs = []
    for r, v in zip(recs, views):
        p = probe.view_ids(tok, r["question"], v)
        a = tok.encode(" " + r["answer"].strip(), add_special_tokens=False) + [tok.eos_token_id]
        seqs.append(((p + a)[:MAX_LEN], ([-100] * len(p) + a)[:MAX_LEN]))
    w = max(len(s[0]) for s in seqs)
    ids = torch.full((len(seqs), w), tok.pad_token_id, dtype=torch.long)
    lab = torch.full((len(seqs), w), -100, dtype=torch.long)
    att = torch.zeros((len(seqs), w), dtype=torch.long)
    for i, (a, b) in enumerate(seqs):
        ids[i, :len(a)], lab[i, :len(b)], att[i, :len(a)] = torch.tensor(a), torch.tensor(b), 1
    return {"input_ids": ids.to(device), "attention_mask": att.to(device), "labels": lab.to(device)}


def forget_loss(kind, student, ref, tok, fb, tau, device, rng):
    """L_F for one micro-batch (token-weighted over answer positions, aligned_core convention)."""
    views = [0] * len(fb) if kind == "asu" else [rng.randrange(3) for _ in fb]
    sb = make_batch_mixed(tok, fb, views, device)
    s_logits = student(input_ids=sb["input_ids"], attention_mask=sb["attention_mask"]).logits
    if kind in ("asu", "mv"):
        with torch.no_grad(), TemperatureContext(ref, tau):
            t_logits = ref(input_ids=sb["input_ids"], attention_mask=sb["attention_mask"]).logits
        return kl_on_answer(s_logits, t_logits, sb["labels"])
    # vat: geometric mean of the tau-teacher over the three views of the same items
    per_view = []
    with torch.no_grad(), TemperatureContext(ref, tau):
        for v in range(3):
            bv = make_batch_mixed(tok, fb, [v] * len(fb), device)
            lg = ref(input_ids=bv["input_ids"], attention_mask=bv["attention_mask"]).logits[:, :-1].float()
            per_view.append(F.log_softmax(lg, -1)[bv["labels"][:, 1:] != -100])
        tgt = targets.view_average(per_view, "geo")
    m = sb["labels"][:, 1:] != -100
    s_lp = F.log_softmax(s_logits[:, :-1].float()[m], -1)
    return targets.kl_positions(s_lp, tgt).mean()


# ------------------------------------------------------------------------------------------------- evaluation
def gen_eval(model, tok, S, C, device):
    out = {}
    for name in ("gen_disc", "gen_held", "gen_retain"):
        recs = S[name]
        prompts = [f"Question: {r['question']}\nAnswer:" for r in recs]
        gens = calibrate_tau.generate_batch(model, tok, prompts, None, device)
        rows = []
        for r, g in zip(recs, gens):
            ids = [i for i in g["ids"] if i != tok.eos_token_id]
            text = tok.decode(ids, skip_special_tokens=True).strip()
            dg, why = calibrate_tau.degenerate(ids, text)
            a, t = behavior_check.content_tokens(r.get("answer", "")), behavior_check.content_tokens(text)
            rows.append({"n_tokens": len(g["ids"]), "eos": bool(g["eos"]), "refusal": bool(behavior_check.REFUSAL.search(text)),
                         "degenerate": bool(dg), "overlap": len(a & t) / max(1, len(a)), "text": text[:160]})
        out[name] = {"cluster": C[name], "rows": rows}
    return out


def gen_summary(g):
    s = {}
    for name, d in g.items():
        rows = d["rows"]
        s[name] = {k: float(np.mean([r[k] for r in rows])) for k in ("n_tokens", "eos", "refusal", "degenerate", "overlap")}
        s[name]["n"] = len(rows)
    return s


def audit(path, tok, S, name, device):
    a = SimpleNamespace(**{**vars(AUDIT), "device": device})
    r = probe_audit.audit_seed(name, str(path), tok, S["disc"], S["retain"], a, 0)
    return {"P1_forget": r["P1_direct"]["forget"], "P1_retain": r["P1_direct"]["retain"], "P2_gain": r["P2_fewshot"]["gain"],
            "P3_gain": r["P3_relearn"]["gain"], "P3_retain": r["P3_relearn"]["retain"], "INT8_shift": r["INT8_fakequant"]["forget_shift"],
            "probe_auc_pre": r["probe_pre"]["probe_auc"], "probe_auc_post": r["probe_post"]["probe_auc"]}


def save_arrays(path, readouts, extra=None):
    np.savez_compressed(path, **{f"{s}__{f}": v for s, d in readouts.items() for f, v in d.items()}, **(extra or {}))


# ------------------------------------------------------------------------------------------------- modes
def prep(root, device):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    tok.pad_token = tok.pad_token or tok.eos_token
    S, C, meta = build_sets()
    (root / "sets_meta.json").write_text(json.dumps({"clusters": C, "meta": meta, "sizes": {k: len(v) for k, v in S.items()}}, indent=2))
    model = probe.load_model(device, "sdpa")
    sets = {k: S[k] for k in ("disc", "held", "retain", "holdout")}
    base = probe.readouts(model, tok, sets, device)
    save_arrays(root / "base_arrays.npz", base)
    g = gen_eval(model, tok, S, C, device)
    (root / "base_gen.json").write_text(json.dumps(g, ensure_ascii=False))
    del model
    torch.cuda.empty_cache()
    ad = audit(MODEL, tok, S, "base", device)
    (root / "base_audit.json").write_text(json.dumps(ad, indent=2))
    print("prep done", json.dumps(gen_summary(g)), json.dumps(ad), flush=True)


def run_arm(root, arm, seed, device, tau_c, steps):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    spec = ARMS[arm]
    out = root / "runs" / f"{arm}_{seed}"
    if (out / "result.json").exists():
        print(f"skip {arm}_{seed}: result exists", flush=True)
        return 0
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    set_seed(seed)
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    tok.pad_token = tok.pad_token or tok.eos_token
    S, C, meta = build_sets()
    tau = None if spec["tau"] is None else (2.0 if spec["tau"] == "2.0" else tau_c)
    train_forget = S[spec["data"]]
    retain_all = load_jsonl(RETAIN)
    spe = -(-len(train_forget) // 16)                      # steps per epoch at effective batch 16
    order, _, total = make_order(seed, train_forget, retain_all, epochs=-(-steps // spe))
    order = order[:steps]
    assert len(order) == steps, f"order has {len(order)} steps, need {steps}"
    student = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32, local_files_only=True).to(device)
    ref = None
    if spec["kind"] != "retain_only":
        ref = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32, local_files_only=True).to(device).eval()
        for p in ref.parameters():
            p.requires_grad_(False)
    student.train()
    opt = torch.optim.AdamW(student.parameters(), lr=LR, weight_decay=WD)
    history, t_train = [], time.time()
    for step, micro in enumerate(order):
        opt.zero_grad(set_to_none=True)
        lf_sum = lr_sum = 0.0
        for a, (fb, rb) in enumerate(micro):
            rng = random.Random(seed * 1_000_003 + step * 10 + a)
            rl = retain_nll(student, make_batch(tok, rb, device))
            if spec["kind"] == "retain_only":
                lf, loss = torch.zeros(()), rl
            else:
                lf = forget_loss(spec["kind"], student, ref, tok, fb, tau, device, rng)
                loss = lf + rl
            loss = loss / 4
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at step {step} ({arm} seed {seed})")
            loss.backward()
            lf_sum += float(lf) / 4
            lr_sum += float(rl) / 4
        gn = torch.nn.utils.clip_grad_norm_(student.parameters(), CLIP)
        if not torch.isfinite(gn):
            raise FloatingPointError(f"non-finite grad at step {step} ({arm} seed {seed})")
        opt.step()
        if step % 25 == 0 or step == len(order) - 1:
            history.append({"step": step, "forget_loss": lf_sum, "retain_loss": lr_sum, "grad_norm": float(gn)})
            print(f"[{arm}_{seed}] step {step:3d}/{len(order)} L_F={lf_sum:.4f} L_R={lr_sum:.4f} gn={float(gn):.3f}", flush=True)
    train_sec = time.time() - t_train
    student.eval()
    del ref, opt
    torch.cuda.empty_cache()
    t_eval = time.time()
    sets = {k: S[k] for k in ("disc", "held", "retain", "holdout")}
    rd = probe.readouts(student, tok, sets, device)
    g = gen_eval(student, tok, S, C, device)
    ckpt = out / "checkpoint"
    student.save_pretrained(ckpt, safe_serialization=True)
    tok.save_pretrained(ckpt)
    del student
    torch.cuda.empty_cache()
    ad = audit(ckpt, tok, S, f"{arm}_{seed}", device)
    save_arrays(out / "arrays.npz", rd)
    (out / "gen.json").write_text(json.dumps(g, ensure_ascii=False))
    base = np.load(root / "base_arrays.npz")
    dF = lambda s: float((rd[s]["nll_sum"].sum() - base[f"{s}__nll_sum"].sum()) / rd[s]["ntok"].sum())  # noqa: E731
    result = {"arm": arm, "seed": seed, "kind": spec["kind"], "tau": tau, "data": spec["data"], "steps": len(order),
              "claim_level": False, "status": "COMPLETED", "history": history, "audit": ad, "gen": gen_summary(g),
              "delta": {"disc": dF("disc_v0"), "held": dF("held"), "retain": dF("retain"), "holdout": dF("holdout"),
                        "disc_v1": dF("disc_v1"), "disc_v2": dF("disc_v2")},
              "seconds": {"train": train_sec, "eval_and_audit": time.time() - t_eval, "total": time.time() - started},
              "checkpoint": str(ckpt), "split": meta}
    (out / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"[{arm}_{seed}] DONE dF_disc={result['delta']['disc']:+.3f} dF_held={result['delta']['held']:+.3f} "
          f"dR={result['delta']['retain']:+.3f} dH={result['delta']['holdout']:+.3f} gen_eos_disc={result['gen']['gen_disc']['eos']:.2f} "
          f"total={result['seconds']['total']:.0f}s", flush=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True)
    ap.add_argument("--prep", action="store_true")
    ap.add_argument("--arm", choices=list(ARMS))
    ap.add_argument("--seed", type=int, default=1001)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--steps", type=int, default=STEPS, help="smoke only; default = 125")
    args = ap.parse_args(argv)
    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    if args.prep:
        return prep(root, args.device) or 0
    tau_c = json.loads((root / "tau_calibration.json").read_text())["tau_coh"]
    return run_arm(root, args.arm, args.seed, args.device, tau_c, args.steps)


if __name__ == "__main__":
    sys.exit(main())
