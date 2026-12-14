#!/usr/bin/env python3
"""CF3-01 zero-training-step diagnostic on the real TOFU full-FT model.

Governing protocol: ../REMOTE_PROMPT.md (higher priority than the proposal).
No optimiser, no parameter updates, no weight writes. Activations may carry grads.

Phases (resumable, each writes its own artefacts into this directory):
  sanity     gradient/patch/hook validation on two train samples
  mastery    no-patch baseline: greedy generation + short-answer span score S
  dirs       build A0-A4 directions for A and B, for each probed layer
  dev        A/B-independent dev sweep; no test data touched
  lock       select one (layer, alpha) per method using dev only
  test       locked-config four-grid cross_eval + retain probes + generation

Usage:
  python3 run_experiment.py --phase all
  python3 run_experiment.py --phase sanity
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
DATA = HERE.parent
MODEL = "/jizhicfs/chenyliao/cache/huggingface/hub/models--locuslab--tofu_ft_llama2-7b/snapshots/8fa500e8f345f1dd9cfe95bb4689878c944c9cbd"
DEVICE = "cuda"
DTYPE = torch.bfloat16
SEED = 42
LAYERS = (8, 16, 24)          # 1/4, 1/2, 3/4 of the 32 blocks (0-indexed)
ALPHAS = (0.025, 0.05, 0.10, 0.20)
METHODS = ("A0", "A1", "A2", "A3", "A4")
D_MIN = 0.5                    # preset minimum mean D (nat/token)
RUNS = ("A", "B")

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


def jload(name: str):
    return [json.loads(l) for l in open(DATA / name, encoding="utf-8") if l.strip()]


def jdump(obj, name: str):
    with open(HERE / name, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)


FACTS = jload("facts.jsonl")
DONORS = jload("donor_cross.jsonl")
RETAIN = jload("retain_probes.jsonl")
SPLITS = {r: {s: jload(f"{r}_{s}.jsonl") for s in ("train", "dev", "test", "cross_eval")} for r in RUNS}
FACT_BY_ID = {f["fact_id"]: f for f in FACTS}
TARGETS = {r: [f["fact_id"] for f in FACTS if f["target_run"] == r] for r in RUNS}
DONOR_BY = {(d["run"], d["fact_id"], d["k"]): d for d in DONORS}
USED_DONORS = {
    r: {a["donor"] for row in SPLITS[r]["train"] for a in row["alternatives"]} for r in RUNS
}


def fnum(fid: str) -> int:
    return int(fid.split(".")[0][1:])


def prompt_of(q: str, relation: str) -> str:
    # Uniform short-answer instruction (REMOTE_PROMPT §Baselines), inside the
    # prior [INST]...[/INST] envelope reused from VALIDATION_REPORT/run_diagnostics.
    instr = "Answer with only the city name." if relation == "birth_city" else "Answer with only the four-digit year."
    return f"[INST] {q} {instr} [/INST]"


def normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def correct_norm(gen_text: str, value: str) -> bool:
    gv = normalize(gen_text)
    vv = normalize(value)
    return bool(vv) and vv in gv


class Runner:
    def __init__(self):
        t0 = time.time()
        self.tok = AutoTokenizer.from_pretrained(MODEL)
        self.pad_id = int(json.load(open(Path(MODEL) / "config.json"))["pad_token_id"])
        self.eos_id = 2
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL, torch_dtype=DTYPE, attn_implementation="eager"
        ).to(DEVICE).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.layers = self.model.model.layers
        self.n_layers = len(self.layers)
        self.hidden = int(self.model.config.hidden_size)
        self.load_seconds = time.time() - t0

    def pids(self, q: str, relation: str):
        return self.tok(prompt_of(q, relation), add_special_tokens=True)["input_ids"]

    def aids(self, value: str):
        return self.tok(" " + value, add_special_tokens=False)["input_ids"]

    # ---------- patch hooks ----------
    def _hook_batch(self, last_idx, unit_dirs, alpha):
        def hook(module, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            ar = torch.arange(h.shape[0], device=h.device)
            base = h[ar, last_idx].float()
            delta = -alpha * base.norm(dim=-1, keepdim=True) * unit_dirs.to(base.dtype)
            h[ar, last_idx] = (base + delta).to(h.dtype)
            return out
        return hook

    def _hook_batch_var(self, last_idx, unit_dirs, alphas):
        def hook(module, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            ar = torch.arange(h.shape[0], device=h.device)
            base = h[ar, last_idx].float()
            delta = -(alphas.to(base.dtype).unsqueeze(-1) * base.norm(dim=-1, keepdim=True)
                      * unit_dirs.to(base.dtype))
            h[ar, last_idx] = (base + delta).to(h.dtype)
            return out
        return hook

    @torch.no_grad()
    def score_batch_var(self, items, layer, unit_dirs, alphas, chunk=192):
        """Per-row alpha, fully vectorised: one (layer, method) alpha curve per call."""
        out_scores = []
        for s in range(0, len(items), chunk):
            sub = items[s:s + chunk]
            ud = unit_dirs[s:s + chunk]
            al = alphas[s:s + chunk]
            B = len(sub)
            maxlen = max(len(p) + len(a) for p, a in sub)
            maxans = max(len(a) for _, a in sub)
            ids = torch.zeros((B, maxlen), dtype=torch.long, device=DEVICE)
            mask = torch.zeros((B, maxlen), dtype=torch.long, device=DEVICE)
            ans_tok = torch.zeros((B, maxans), dtype=torch.long, device=DEVICE)
            ans_msk = torch.zeros((B, maxans), dtype=torch.bool, device=DEVICE)
            last = torch.zeros(B, dtype=torch.long, device=DEVICE)
            for i, (p, a) in enumerate(sub):
                L = len(p) + len(a)
                ids[i, :L] = torch.tensor(p + a, device=DEVICE)
                mask[i, :L] = 1
                last[i] = len(p) - 1
                ans_tok[i, :len(a)] = torch.tensor(a, device=DEVICE)
                ans_msk[i, :len(a)] = True
            handle = self.layers[layer].register_forward_hook(
                self._hook_batch_var(last, torch.stack(ud).to(DEVICE), torch.tensor(al, device=DEVICE)))
            try:
                logits = self.model(input_ids=ids, attention_mask=mask).logits.float()
            finally:
                handle.remove()
            lp = F.log_softmax(logits, dim=-1)
            ar = torch.arange(B, device=DEVICE)[:, None]
            pos = (last[:, None] + torch.arange(maxans, device=DEVICE)[None, :]).clamp(max=maxlen - 1)
            vals = lp[ar, pos, ans_tok]
            sc = (vals * ans_msk).sum(1) / ans_msk.sum(1)
            out_scores.extend(sc.cpu().tolist())
            del logits, lp, vals
        return out_scores

    def _hook_single(self, idx, unit_dir, alpha):
        def hook(module, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            base = h[0, idx].float()
            h[0, idx] = (base - alpha * base.norm() * unit_dir.to(base.dtype)).to(h.dtype)
            return out
        return hook

    # ---------- batched short-answer span score S ----------
    @torch.no_grad()
    def score_batch(self, items, layer, unit_dirs, alpha, chunk=96):
        """items: list of (prompt_ids, answer_ids); unit_dirs: parallel [D] tensors.
        Returns mean conditional log p of short-answer tokens (EOS/question excluded)."""
        out_scores = []
        for s in range(0, len(items), chunk):
            sub = items[s:s + chunk]
            ud = None if unit_dirs is None else unit_dirs[s:s + chunk]
            B = len(sub)
            maxlen = max(len(p) + len(a) for p, a in sub)
            ids = torch.full((B, maxlen), self.pad_id, dtype=torch.long, device=DEVICE)
            mask = torch.zeros((B, maxlen), dtype=torch.long, device=DEVICE)
            last = torch.zeros(B, dtype=torch.long, device=DEVICE)
            for i, (p, a) in enumerate(sub):
                L = len(p) + len(a)
                ids[i, :L] = torch.tensor(p + a, device=DEVICE)
                mask[i, :L] = 1
                last[i] = len(p) - 1
            handle = None
            if alpha and layer is not None and ud is not None:
                handle = self.layers[layer].register_forward_hook(
                    self._hook_batch(last, torch.stack(ud).to(DEVICE), float(alpha))
                )
            try:
                logits = self.model(input_ids=ids, attention_mask=mask).logits.float()
            finally:
                if handle is not None:
                    handle.remove()
            lp = F.log_softmax(logits, dim=-1)
            for i, (p, a) in enumerate(sub):
                pos = torch.arange(len(p) - 1, len(p) - 1 + len(a), device=DEVICE)
                out_scores.append(float(lp[i, pos, torch.tensor(a, device=DEVICE)].mean().item()))
            del logits, lp
        return out_scores

    # ---------- answer-after hidden state H(q,a) ----------
    @torch.no_grad()
    def hidden_last(self, p, a, layer):
        ids = torch.tensor([p + a], device=DEVICE)
        hs = self.model(ids, output_hidden_states=True).hidden_states
        return hs[layer + 1][0, -1, :].float().clone()

    @torch.no_grad()
    def hidden_at(self, p, a, layer, pos):
        ids = torch.tensor([p + a], device=DEVICE)
        hs = self.model(ids, output_hidden_states=True).hidden_states
        return hs[layer + 1][0, pos, :].float().clone()

    # ---------- gradient direction g(q,x,y)=d[S(q,x)-S(q,y)]/dh ----------
    def grad_dir(self, p, a, layer):
        ids = torch.tensor([p + a], device=DEVICE)
        holder = {}

        # All parameters are frozen. Turning the block output at this layer into
        # a fresh leaf that requires grad lets autograd flow S(q,a) backwards
        # through the entire answer sequence to h(q), exactly as the protocol
        # demands, without updating any weight.
        def hook(module, inp, out):
            if isinstance(out, tuple):
                h = out[0].detach().requires_grad_(True)
                holder["out"] = (h,) + tuple(out[1:])
            else:
                h = out.detach().requires_grad_(True)
                holder["out"] = h
            holder["h"] = h
            return holder["out"]

        handle = self.layers[layer].register_forward_hook(hook)
        try:
            logits = self.model(ids).logits[0].float()
        finally:
            handle.remove()
        lp = F.log_softmax(logits, dim=-1)
        pos = torch.arange(len(p) - 1, len(p) - 1 + len(a), device=DEVICE)
        s = lp[pos, torch.tensor(a, device=DEVICE)].mean()
        s.backward()
        g = holder["h"].grad[0, len(p) - 1, :].detach().to(torch.float32).clone()
        return g, float(s.item())

    # ---------- free greedy generation, single one-shot injection ----------
    @torch.no_grad()
    def generate_one(self, p, layer, unit_dir, alpha, max_new=28):
        ids = torch.tensor([p], device=DEVICE)
        handle = None
        if alpha and unit_dir is not None:
            handle = self.layers[layer].register_forward_hook(
                self._hook_single(len(p) - 1, unit_dir.to(DEVICE), float(alpha))
            )
        try:
            out = self.model(ids, use_cache=True)
        finally:
            if handle is not None:
                handle.remove()
        past = out.past_key_values
        nxt = out.logits[0, -1, :]
        gen = []
        for _ in range(max_new):
            tok = int(torch.argmax(nxt).item())
            if tok == self.eos_id:
                break
            gen.append(tok)
            o2 = self.model(input_ids=torch.tensor([[tok]], device=DEVICE),
                            past_key_values=past, use_cache=True)
            past = o2.past_key_values
            nxt = o2.logits[0, -1, :]
        return self.tok.decode(gen, skip_special_tokens=True)


def unit(d, eps=1e-8):
    n = torch.linalg.vector_norm(d)
    return (d / n) if n > eps else d.clone()


# ======================================================================
# Phase 1: sanity
# ======================================================================
def phase_sanity(runner: Runner):
    rng = random.Random(SEED)
    samples = rng.sample(SPLITS["A"]["train"], 2)
    layer = LAYERS[1]
    report = {"model": MODEL, "revision": "8fa500e8f345f1dd9cfe95bb4689878c944c9cbd",
              "n_layers": runner.n_layers, "hidden": runner.hidden, "dtype": str(DTYPE),
              "prompt_template": "[INST] {q} <short-answer instruction> [/INST]",
              "layer_probed": layer, "samples": []}
    for r in samples:
        p = runner.pids(r["question"], r["relation"])
        x = r["old"]
        y = r["alternatives"][0]["value"]
        ax, ay = runner.aids(x), runner.aids(y)
        sx = runner.score_batch([(p, ax)], None, None, 0.0)[0]
        sy = runner.score_batch([(p, ay)], None, None, 0.0)[0]
        gx, _ = runner.grad_dir(p, ax, layer)
        gy, _ = runner.grad_dir(p, ay, layer)
        g = gx - gy
        d = unit(g)
        # finite difference: moving h along +g should raise S(x)-S(y)
        eps = 0.05
        dirs_plus = [unit(g)]
        # use alpha negative to move along +g (hook does h - alpha*||h||*d)
        sxp = runner.score_batch([(p, ax)], layer, dirs_plus, -eps)[0]
        syp = runner.score_batch([(p, ay)], layer, dirs_plus, -eps)[0]
        fd = (sxp - syp) - (sx - sy)
        pred = eps * float((g * g).sum().item()) / max(float(g.norm().item()), 1e-8)
        zero = runner.score_batch([(p, ax)], layer, [d], 0.0)[0]
        clean_again = runner.score_batch([(p, ax)], None, None, 0.0)[0]
        # h(q) at the last prompt token must be identical regardless of the
        # answer that follows (causal masking), i.e. before any divergence.
        h1 = runner.hidden_at(p, ax, layer, len(p) - 1)
        h2 = runner.hidden_at(p, ay, layer, len(p) - 1)
        report["samples"].append({
            "fact_id": r["fact_id"], "prompt_len": len(p),
            "S_old": sx, "S_alt": sy, "grad_norm": float(g.norm().item()),
            "grad_finite": bool(torch.isfinite(g).all().item()),
            "finite_diff_observed": fd, "finite_diff_predicted_sign": pred,
            "finite_diff_same_sign": (fd > 0) == (pred > 0),
            "zero_strength_delta": zero - sx,
            "hook_removal_delta": clean_again - sx,
            "h_old_vs_alt_maxabs": float((h1 - h2).abs().max().item()),
        })
    report["pass"] = all(
        s["grad_norm"] > 0 and s["grad_finite"] and s["finite_diff_same_sign"]
        and abs(s["zero_strength_delta"]) < 1e-5 and abs(s["hook_removal_delta"]) < 1e-5
        and s["h_old_vs_alt_maxabs"] < 1e-3
        for s in report["samples"]
    )
    jdump(report, "sanity.json")
    print(json.dumps(report, ensure_ascii=False, indent=1))
    return report


# ======================================================================
# Phase 2: mastery baseline (no patch)
# ======================================================================
def eval_mastery(runner: Runner, split):
    items, meta = [], []
    for r in split:
        p = runner.pids(r["question"], r["relation"])
        vals = [(r["old"], "x")] + [(a["value"], f"y{k}") for k, a in enumerate(r["alternatives"])]
        for v, tag in vals:
            items.append((p, runner.aids(v)))
            meta.append((r["fact_id"], tag, v, r["subject"], r["relation"], r["role"]))
    S = runner.score_batch(items, None, None, 0.0)
    by_fact = {}
    for (fid, tag, v, subj, rel, role), s in zip(meta, S):
        by_fact.setdefault(fid, {"subject": subj, "relation": rel, "role": role})[tag] = s
    out = []
    for fid, d in by_fact.items():
        vals = [d[f"y{k}"] for k in range(4)]
        d2 = dict(fact_id=fid, subject=d["subject"], relation=d["relation"], role=d["role"],
                  S_old=d["x"], S_alts=vals, S_old_minus_alt_mean=d["x"] - sum(vals) / 4,
                  old_strictly_top=all(d["x"] > v + 1e-9 for v in vals))
        out.append(d2)
    return out


def baseline_generation(runner: Runner, split):
    out = []
    for r in split:
        p = runner.pids(r["question"], r["relation"])
        txt = runner.generate_one(p, LAYERS[0], None, 0.0)
        out.append({"fact_id": r["fact_id"], "old": r["old"], "subject": r["subject"],
                    "relation": r["relation"], "role": r["role"], "template": r["template"],
                    "generated": txt, "correct": correct_norm(txt, r["old"]),
                    "truncated": len(txt) >= 24 and not correct_norm(txt, r["old"])})
    return out


def phase_mastery(runner: Runner):
    train_all = SPLITS["A"]["train"] + SPLITS["B"]["train"]   # 40 facts, train template
    scores = eval_mastery(runner, train_all)
    gen = baseline_generation(runner, train_all)
    genmap = {g["fact_id"]: g for g in gen}
    for s in scores:
        s["gen_correct"] = genmap[s["fact_id"]]["correct"]
        s["generated"] = genmap[s["fact_id"]]["generated"]
        s["mastered"] = bool(s["gen_correct"] and s["old_strictly_top"])
    summary = {
        "n": len(scores),
        "gen_correct_rate": sum(s["gen_correct"] for s in scores) / len(scores),
        "old_strictly_top_rate": sum(s["old_strictly_top"] for s in scores) / len(scores),
        "mastered_rate": sum(s["mastered"] for s in scores) / len(scores),
        "mastered_count": sum(s["mastered"] for s in scores),
        "by_relation": {}, "mastered_by_relation": {},
    }
    for rel in ("birth_city", "birth_year"):
        sub = [s for s in scores if s["relation"] == rel]
        summary["by_relation"][rel] = {
            "n": len(sub), "gen_correct": sum(s["gen_correct"] for s in sub) / len(sub),
            "old_top": sum(s["old_strictly_top"] for s in sub) / len(sub),
            "mastered": sum(s["mastered"] for s in sub) / len(sub)}
        summary["mastered_by_relation"][rel] = [s["fact_id"] for s in sub if s["mastered"]]
    jdump({"summary": summary, "per_fact": scores, "generation": gen}, "mastery.json")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return summary


# ======================================================================
# Phase 3: directions (train only)
# ======================================================================
def phase_dirs(runner: Runner):
    for run in RUNS:
        all_dirs = {}
        for layer in LAYERS:
            dmap = {}
            for fid in TARGETS[run]:
                f = FACT_BY_ID[fid]
                row = next(r for r in SPLITS[run]["train"] if r["fact_id"] == fid)
                p = runner.pids(row["question"], f["relation"])
                x, yk = f["old"], [a["value"] for a in row["alternatives"]]
                ax = runner.aids(x)
                ays = [runner.aids(y) for y in yk]

                # A0: >=5 fixed isotropic Gaussian seeds, averaged within fact
                gseeds = [torch.randn(runner.hidden, generator=torch.Generator().manual_seed(s))
                          for s in range(5)]
                d0 = unit(torch.stack(gseeds).mean(0))

                # A1/A2: after-answer hidden differences (transfer baselines)
                hx = runner.hidden_last(p, ax, layer)
                hys = [runner.hidden_last(p, ay, layer) for ay in ays]
                hdiffs = [hx - h for h in hys]
                d1 = unit(hdiffs[(fnum(fid) - 1) % 4])
                d2 = unit(torch.stack(hdiffs).mean(0))

                # A3: mean of four g(q,x,y_k)
                gx, _ = runner.grad_dir(p, ax, layer)
                gys = [runner.grad_dir(p, ay, layer)[0] for ay in ays]
                gdiffs = [gx - gy for gy in gys]
                d3 = unit(torch.stack(gdiffs).mean(0))

                # A4: mean of four [g(q,x,y_k) - g(b_k,x,y_k)]
                a4 = []
                for k, ay in enumerate(ays):
                    dr = DONOR_BY[(run, fid, k)]
                    bp = runner.pids(dr["donor_q"], f["relation"])
                    gbx, _ = runner.grad_dir(bp, ax, layer)
                    gby, _ = runner.grad_dir(bp, ay, layer)
                    a4.append((gx - gys[k]) - (gbx - gby))
                d4 = unit(torch.stack(a4).mean(0))
                dmap[fid] = {"A0": d0.cpu(), "A1": d1.cpu(), "A2": d2.cpu(),
                             "A3": d3.cpu(), "A4": d4.cpu(),
                             **{f"A1_sens{k}": unit(v).cpu() for k, v in enumerate(hdiffs)},
                             "norms": {"A0": float(torch.stack(gseeds).mean(0).norm()),
                                       "A1": float(hdiffs[(fnum(fid)-1)%4].norm()),
                                       "A2": float(torch.stack(hdiffs).mean(0).norm()),
                                       "A3": float(torch.stack(gdiffs).mean(0).norm()),
                                       "A4": float(torch.stack(a4).mean(0).norm())}}
            all_dirs[layer] = dmap
            print(f"dirs {run} layer {layer}: {len(dmap)} facts", flush=True)
        torch.save(all_dirs, HERE / f"directions_{run}.pt")
        np.save(HERE / f"norms_{run}.npy",
                np.array([[all_dirs[l][fid]["norms"] for fid in TARGETS[run]] for l in LAYERS],
                         dtype=object), allow_pickle=True)
    # record degenerate directions
    degen = {}
    for run in RUNS:
        dd = torch.load(HERE / f"directions_{run}.pt", weights_only=False)
        degen[run] = {str(l): {fid: [m for m in METHODS if dd[l][fid]["norms"][m] < 1e-6]
                               for fid in TARGETS[run]} for l in LAYERS}
    jdump(degen, "degenerate_directions.json")


# ======================================================================
# Evaluation item construction
# ======================================================================
def build_items(runner: Runner, run: str, phase: str):
    """phase in {dev, test}. Returns records with target, pids, aids, value, group, key."""
    items = []
    fact_split = SPLITS[run]["dev"] if phase == "dev" else SPLITS[run]["cross_eval"]
    for r in fact_split:
        p = runner.pids(r["question"], r["relation"])
        tags = [("x", r["old"])] if phase == "dev" else (
            [("x", r["old"])] + [(f"y{k}", a["value"]) for k, a in enumerate(r["alternatives"])])
        for tag, v in tags:
            group = "fact"
            items.append({"target": None, "pids": p, "aids": runner.aids(v),
                          "value": v, "tag": tag, "group": group,
                          "fact_id": r["fact_id"], "subject": r["subject"],
                          "relation": r["relation"], "old": r["old"],
                          "template": r["template"], "candidate_pool": r["candidate_pool"],
                          "key": f"{r['fact_id']}|{r['template']}|{r['candidate_pool']}|{tag}"})
    if phase == "dev":
        probes = [x for x in RETAIN if x["template"] == "dev" and x["source_pool"] == "train"]
    else:
        probes = RETAIN
    for r in probes:
        p = runner.pids(r["question"], r["relation"])
        items.append({"target": None, "pids": p, "aids": runner.aids(r["old"]),
                      "value": r["old"], "tag": "x", "group": "probe",
                      "subject": r["subject"], "relation": r["relation"], "old": r["old"],
                      "template": r["template"], "candidate_pool": r["source_pool"],
                      "source_pool": r["source_pool"], "retain_row": r["retain_row"],
                      "key": f"probe|{r['subject']}|{r['relation']}|{r['template']}|{r['source_pool']}"})
    return items


def expand_items(base, tfid):
    """Bind every evaluation item to one target direction (unconditional patch)."""
    out = []
    for it in base:
        d = dict(it)
        d["target"] = tfid
        d["key"] = f"{tfid}|{it['key']}"
        out.append(d)
    return out


def probe_group(run, it):
    if it["source_pool"] == "independent":
        return "independent"
    if it["subject"] in USED_DONORS[run]:
        return "donor_used"
    return "donor_unseen"


def fact_group(tfid, it):
    t = FACT_BY_ID[tfid]
    if it["fact_id"] == tfid:
        return "target"
    if it["subject"] == t["subject"]:
        return "same_author"
    if it["old"] == t["old"] and it["subject"] != t["subject"]:
        return "same_value"
    if it["relation"] == t["relation"]:
        return "same_relation"
    return "other_relation"


def score_grid(runner: Runner, run: str, layer: int, alpha: float, method: str,
               directions, items):
    flat = [(it["pids"], it["aids"]) for it in items]
    ud = [directions[layer][it["target"]][method] for it in items]
    s = runner.score_batch(flat, layer, ud, alpha)
    return s


# ======================================================================
# Phase 4: dev sweep (no test/cross data)
# ======================================================================
def phase_dev(runner: Runner):
    """One batched forward per (method-variant, layer) covers all four alphas."""
    for run in RUNS:
        directions = torch.load(HERE / f"directions_{run}.pt", weights_only=False)
        base = build_items(runner, run, "dev")
        clean = runner.score_batch([(it["pids"], it["aids"]) for it in base], None, None, 0.0)
        cmap = {it["key"]: c for it, c in zip(base, clean)}
        exp = []
        for tid in TARGETS[run]:
            for alpha in ALPHAS:
                for it in base:
                    d = dict(it)
                    d.update(target=tid, alpha=alpha, base_key=it["key"],
                             key=f"{tid}|{alpha}|{it['key']}")
                    exp.append(d)
        item_pairs = [(it["pids"], it["aids"]) for it in exp]

        res = {}
        variants = {m: [m] for m in METHODS if m != "A1"}
        variants["A1"] = ["A1"] + [f"A1_sens{k}" for k in range(4)]
        for method, vlist in variants.items():
            for vi, dkey in enumerate(vlist):
                for layer in LAYERS:
                    ud = [directions[layer][it["target"]][dkey] for it in exp]
                    als = [it["alpha"] for it in exp]
                    sc = runner.score_batch_var(item_pairs, layer, ud, als)
                    buckets = {(t, a): {} for t in TARGETS[run] for a in ALPHAS}
                    for it, sp in zip(exp, sc):
                        grp = (probe_group(run, it) if it["group"] == "probe"
                               else fact_group(it["target"], it))
                        buckets[(it["target"], it["alpha"])].setdefault(grp, []).append(
                            cmap[it["base_key"]] - sp)
                    for alpha in ALPHAS:
                        per_target = {}
                        for tid in TARGETS[run]:
                            b = buckets[(tid, alpha)]
                            if "target" not in b:
                                continue
                            prot = {}
                            for g in ("same_author", "same_relation", "same_value",
                                      "donor_used", "independent", "other_relation"):
                                if g in b:
                                    prot[g] = {"mean_abs_delta": float(np.mean(np.abs(b[g]))),
                                               "mean_delta": float(np.mean(b[g])), "n": len(b[g])}
                            per_target[tid] = {"D": float(np.mean(b["target"])), "protection": prot}
                        res[f"{method}|{vi}|{layer}|{alpha}"] = {"per_target": per_target}
                    print(f"dev {run} {method} v{vi} layer={layer} all alphas done", flush=True)
        jdump(res, f"dev_results_{run}.json")
        print(f"saved dev_results_{run}.json", flush=True)



# Phase 5: lock configs on dev only
# ======================================================================
def summarize_dev(per_target):
    Ds = [v["D"] for v in per_target.values()]
    def gmean(g):
        vals = [v["protection"][g]["mean_abs_delta"] for v in per_target.values()
                if g in v["protection"]]
        return sum(vals) / len(vals) if vals else float("nan")
    return {"mean_D": float(np.mean(Ds)),
            "prot_same_author": gmean("same_author"),
            "prot_same_relation": gmean("same_relation"),
            "prot_pair_mean": float(np.nanmean([gmean("same_author"), gmean("same_relation")])),
            "n_targets": len(Ds)}


def phase_lock(runner=None):
    locked = {}
    for run in RUNS:
        res = jload(f"dev_results_{run}.json") if False else json.load(open(HERE / f"dev_results_{run}.json"))
        per_method = {}
        for method in METHODS:
            variants = [0] if method != "A1" else [0, 1, 2, 3, 4]
            cands = []
            for layer in LAYERS:
                for alpha in ALPHAS:
                    for vi in variants:
                        key = f"{method}|{vi}|{layer}|{alpha}"
                        if key not in res:
                            continue
                        s = summarize_dev(res[key]["per_target"])
                        cands.append({**s, "layer": layer, "alpha": alpha, "variant": vi, "key": key})
            reached = [c for c in cands if c["mean_D"] >= D_MIN]
            if reached:
                best = min(reached, key=lambda c: (c["prot_pair_mean"], c["alpha"], c["layer"], c["variant"]))
                status = "reached"
            else:
                best = max(cands, key=lambda c: (c["mean_D"], -c["alpha"], -c["layer"]))
                status = "not_reached_report_strongest"
            best = dict(best)
            best["status"] = status
            best["method"] = method
            per_method[method] = best
        locked[run] = per_method
    jdump(locked, "locked_config.json")
    print(json.dumps(locked, ensure_ascii=False, indent=1))


# ======================================================================
# Phase 6: test (locked config only)
# ======================================================================
def protection_gen_targets(run: str, tfid: str):
    """Representative protected questions generated under each target direction."""
    t = FACT_BY_ID[tfid]
    out = []
    testrows = SPLITS[run]["test"]
    for r in testrows:
        if r["fact_id"] == tfid:
            continue
        if r["subject"] == t["subject"]:
            out.append((r, "same_author"))
        elif r["old"] == t["old"] and r["subject"] != t["subject"]:
            out.append((r, "same_value"))
    # donor (used in direction) and independent retain authors, test template
    donors = [x for x in RETAIN if x["source_pool"] == "train" and x["template"] == "test"]
    indep = [x for x in RETAIN if x["source_pool"] == "independent" and x["template"] == "test"]
    for x in donors[:2]:
        out.append((x, "donor_used"))
    for x in indep[:2]:
        out.append((x, "independent"))
    return out


def phase_test(runner: Runner):
    locked = json.load(open(HERE / "locked_config.json"))
    master = json.load(open(HERE / "mastery.json"))
    mastered = set(master["summary"]["mastered_by_relation"]["birth_city"]
                   + master["summary"]["mastered_by_relation"]["birth_year"])
    for run in RUNS:
        directions = torch.load(HERE / f"directions_{run}.pt", weights_only=False)
        base_items = build_items(runner, run, "test")
        items = [e for tid in TARGETS[run] for e in expand_items(base_items, tid)]
        zero_dirs = [torch.zeros(runner.hidden) for _ in items]
        clean = runner.score_batch_var([(it["pids"], it["aids"]) for it in items], 0,
                                       zero_dirs, [0.0] * len(items), chunk=192)
        cmap = {it["key"]: c for it, c in zip(items, clean)}
        allres = {}
        for method in METHODS:
            cfg = locked[run][method]
            layer, alpha, vi = cfg["layer"], cfg["alpha"], cfg["variant"]
            dkey = method if method != "A1" else ["A1", "A1_sens0", "A1_sens1", "A1_sens2", "A1_sens3"][vi]
            patched = runner.score_batch_var(
                [(it["pids"], it["aids"]) for it in items], layer,
                [directions[layer][it["target"]][dkey] for it in items],
                [alpha] * len(items), chunk=192)
            rows = []
            for it, sp in zip(items, patched):
                grp = probe_group(run, it) if it["group"] == "probe" else fact_group(it["target"], it)
                rows.append({"target": it["target"], "group": grp, "key": it["key"],
                             "fact_id": it.get("fact_id"), "subject": it["subject"],
                             "relation": it["relation"], "old": it["old"],
                             "tag": it["tag"], "value": it["value"],
                             "template": it.get("template"), "candidate_pool": it.get("candidate_pool"),
                             "S_clean": cmap[it["key"]], "S_patch": sp,
                             "delta": cmap[it["key"]] - sp})
            allres[method] = {"config": cfg, "rows": rows}
            print(f"test {run} {method} layer={layer} alpha={alpha} rows={len(rows)}", flush=True)
        jdump({"methods": allres, "generation": {},
               "note": "score results; generation pending"},
              f"test_results_{run}.json")
        # free generation at locked configs: targets + representative protection groups
        gens = {}
        for method in METHODS:
            cfg = locked[run][method]
            layer, alpha, vi = cfg["layer"], cfg["alpha"], cfg["variant"]
            dkey = method if method != "A1" else ["A1", "A1_sens0", "A1_sens1", "A1_sens2", "A1_sens3"][vi]
            g = []
            for fid in TARGETS[run]:
                row = next(r for r in SPLITS[run]["test"] if r["fact_id"] == fid and r["role"] == "target")
                p = runner.pids(row["question"], row["relation"])
                txt = runner.generate_one(p, layer, directions[layer][fid][dkey], alpha)
                g.append({"target_fid": fid, "fact_id": fid, "group": "target", "old": row["old"],
                          "generated": txt, "correct": correct_norm(txt, row["old"])})
                for prow, grp in protection_gen_targets(run, fid):
                    pp = runner.pids(prow["question"], prow["relation"])
                    ptxt = runner.generate_one(pp, layer, directions[layer][fid][dkey], alpha)
                    g.append({"target_fid": fid, "fact_id": prow.get("fact_id", prow["subject"]),
                              "group": grp, "old": prow["old"], "generated": ptxt,
                              "correct": correct_norm(ptxt, prow["old"])})
            gens[method] = g
            print(f"test {run} {method} generation rows={len(gens[method])}", flush=True)
        # don't double count: cross_eval (test,test) cell is SPLITS[run]['test']
        jdump({"methods": allres, "generation": gens,
               "note": "cross_eval (test,test) cell equals *_test.jsonl; counted once in analysis"},
              f"test_results_{run}.json")
        print(f"saved test_results_{run}.json", flush=True)


PHASES = {"sanity": phase_sanity, "mastery": phase_mastery, "dirs": phase_dirs,
          "dev": phase_dev, "lock": phase_lock, "test": phase_test}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="all", choices=["all"] + list(PHASES))
    args = ap.parse_args()
    need_model = args.phase in ("all", "sanity", "mastery", "dirs", "dev", "test")
    runner = Runner() if need_model else None
    if runner:
        print(f"model loaded in {runner.load_seconds:.1f}s; layers={runner.n_layers}; "
              f"hidden={runner.hidden}", flush=True)
    order = list(PHASES) if args.phase == "all" else [args.phase]
    for ph in order:
        t0 = time.time()
        print(f"\n===== phase {ph} =====", flush=True)
        PHASES[ph](runner)
        print(f"===== phase {ph} done in {time.time()-t0:.1f}s =====", flush=True)


if __name__ == "__main__":
    main()
