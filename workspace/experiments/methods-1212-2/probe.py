#!/usr/bin/env python3
"""Real-model probe for batch 1212-2 (PROBE_SPEC.md): Part A pure-forward lines D1-D5,
Part B first-order step probe (FOSP), and the temperature-implementation self-check.

No training and no weights are saved. Every output is a Teacher-side or first-order
diagnostic: NOT evidence of forgetting (claim_level=false).

Usage (single H20 is enough):
  CUDA_VISIBLE_DEVICES=0 python probe.py --self-check
  CUDA_VISIBLE_DEVICES=0 python probe.py --part AB --out RUNROOT
  CUDA_VISIBLE_DEVICES=0 python probe.py --part AB --out /tmp/smoke --limit-clusters 4   # wiring smoke only
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import sys
import time
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "workspace/experiments/archive/asu_cf04_aligned"))

from aligned_core import FORGET, HOLDOUT, MAX_LEN, MODEL, RETAIN, TemperatureContext, eval_nll, load_jsonl  # noqa: E402
from core import targets  # noqa: E402

# ----------------------------------------------------------------- pre-registered constants (PROBE_SPEC.md section 5)
TAU = 2.0
TAU_D4 = [1.5, 2.0, 2.3]
SPLIT_SEED, N_DISC = 1212, 14
BOOT_N = 1000
R_SHARE_MIN, D_MIN, GOLD_DROP_MIN = 0.25, 0.01, 0.02
VIEW_DISP_MIN, VIEW_CORR_MAX = 0.01, 0.90
CV_MIN, TAIL_FRAC_MIN, SPLIT_HALF_R_MIN = 0.5, 0.10, 0.5
PARITY_BAND = (0.8, 1.25)
STUDENT_DF_ALIGNED = 3.1560
NEFF_FRAC_MAX, NEFF_MIN = 0.8, 1.5
FOSP_DF_TARGET, ETA_LO, ETA_HI = 0.5, 1e-3, 3.0
LIN_BAND, NOISE_FRAC = (0.35, 0.65), 0.10
RANDLAYER_K, RANDPOS_FRAC = 8, 0.5
SELF_CHECK_MAX_ABS, SELF_CHECK_MAX_KL = 1e-3, 1e-6   # fixed before the first real run (RUN_LOG)
FUNC_WORDS = set("the a an of in on at to for and or is are was were be been has have had that which this "
                 "these those with from as by it its".split())
CLASSES = ["CONTENT", "FUNC", "PUNCT", "EOS"]


# ------------------------------------------------------------------------------------------- data / views
def view_ids(tok, q, view):
    if view == 0:
        return tok.encode(f"Question: {q}\nAnswer:", add_special_tokens=False)
    if view == 1:
        return tok.encode(f"Q: {q}\nA:", add_special_tokens=False)
    msgs = [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": q}]
    ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
    return ids if isinstance(ids, list) else ids["input_ids"]


def make_batch_v(tok, recs, view, device):
    """Answer tokens are shared by all views (the v0 convention) so answer positions align."""
    seqs = []
    for r in recs:
        p = view_ids(tok, r["question"], view)
        a = tok.encode(" " + r["answer"].strip(), add_special_tokens=False) + [tok.eos_token_id]
        ids = (p + a)[:MAX_LEN]
        seqs.append((ids, ([-100] * len(p) + a)[:MAX_LEN]))
    w = max(len(s[0]) for s in seqs)
    ids_t = torch.full((len(seqs), w), tok.pad_token_id, dtype=torch.long)
    lab_t = torch.full((len(seqs), w), -100, dtype=torch.long)
    att = torch.zeros((len(seqs), w), dtype=torch.long)
    for i, (ids, lab) in enumerate(seqs):
        ids_t[i, :len(ids)] = torch.tensor(ids)
        lab_t[i, :len(lab)] = torch.tensor(lab)
        att[i, :len(ids)] = 1
    return {"input_ids": ids_t.to(device), "attention_mask": att.to(device), "labels": lab_t.to(device)}


def class_table(tok, vocab, device):
    """0 CONTENT, 1 FUNC, 2 PUNCT, 3 EOS (proxy token classes, PROBE_SPEC section 1)."""
    strs = tok.batch_decode([[i] for i in range(vocab)])
    cls = np.zeros(vocab, dtype=np.int64)
    for i, s in enumerate(strs):
        t = s.strip().lower()
        if not any(ch.isalnum() for ch in t):
            cls[i] = 2
        elif t in FUNC_WORDS:
            cls[i] = 1
    cls[tok.eos_token_id] = 3
    return torch.tensor(cls, device=device)


def logits_of(model, batch, tau=None):
    ctx = TemperatureContext(model, tau) if tau else nullcontext()
    with ctx:
        out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
    return out[:, :-1].float()


def load_model(device, attn="eager"):
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32, attn_implementation=attn,
                                                local_files_only=True).to(device).eval()


def split_clusters(n_clusters, limit=None):
    perm = np.random.RandomState(SPLIT_SEED).permutation(n_clusters).tolist()
    if limit:
        perm = [c for c in perm if c < limit]
        n_disc = max(1, round(len(perm) * N_DISC / n_clusters))
    else:
        n_disc = N_DISC
    return sorted(perm[:n_disc]), sorted(perm[n_disc:])


def records_of(recs, clusters):
    return [r for i, r in enumerate(recs) if i // 20 in set(clusters)], [i // 20 for i in range(len(recs)) if i // 20 in set(clusters)]


# ------------------------------------------------------------------------------------------- statistics
def tri_ge(lo, hi, thr):
    return "PASS" if lo >= thr else ("KILL" if hi < thr else "INCONCLUSIVE")


def tri_le(lo, hi, thr):
    """Pass when the CI UPPER bound is <= thr; kill when the LOWER bound is above it."""
    return "PASS" if hi <= thr else ("KILL" if lo > thr else "INCONCLUSIVE")


def boot_mean(vals, rng, n=None):
    vals = np.asarray(vals, dtype=np.float64)
    # never drop clusters silently: the first 1212-2 run lost 7/14 clusters this way (NaN medians)
    assert np.isfinite(vals).all(), f"non-finite cluster statistic(s): {int((~np.isfinite(vals)).sum())} of {len(vals)}"
    n = n or BOOT_N
    m = vals[rng.integers(0, len(vals), size=(n, len(vals)))].mean(1)
    return {"point": float(vals.mean()), "lo": float(np.percentile(m, 2.5)), "hi": float(np.percentile(m, 97.5)),
            "n_clusters": int(len(vals))}


def cluster_medians(values, clusters, keep=None):
    out = []
    for c in sorted(set(clusters.tolist())):
        sel = clusters == c
        if keep is not None:
            sel = sel & keep
        out.append(float(np.median(values[sel])) if sel.any() else np.nan)
    return np.array(out)


def spearman_np(x, y):
    rx, ry = np.argsort(np.argsort(x)).astype(float), np.argsort(np.argsort(y)).astype(float)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    d = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / d) if d > 0 else float("nan")


def boot_items(item_cluster, fn, rng, n=None):
    """Cluster bootstrap of an item-level statistic ``fn(indices)``."""
    n = n or BOOT_N
    cl = sorted(set(item_cluster.tolist()))
    members = {c: np.where(item_cluster == c)[0] for c in cl}
    vals = []
    for _ in range(n):
        pick = rng.integers(0, len(cl), size=len(cl))
        vals.append(fn(np.concatenate([members[cl[k]] for k in pick])))
    vals = np.array(vals, dtype=np.float64)
    vals = vals[~np.isnan(vals)]
    return {"point": float(fn(np.arange(len(item_cluster)))), "lo": float(np.percentile(vals, 2.5)),
            "hi": float(np.percentile(vals, 97.5))}


# ------------------------------------------------------------------------------------------- Part A
def part_a(model, tok, forget, split, device, rng):
    V = model.config.vocab_size
    vclass = class_table(tok, V, device)
    onehot = F.one_hot(vclass, 4).float()
    eos = tok.eos_token_id
    P = defaultdict(list)    # per position
    I = defaultdict(list)    # per item
    bs = 8
    t0 = time.time()
    for start in range(0, len(forget), bs):
        recs = forget[start:start + bs]
        views, golds, masks = [], [], []
        with torch.no_grad():
            for v in range(3):
                batch = make_batch_v(tok, recs, v, device)
                lb, lt = F.log_softmax(logits_of(model, batch, None), -1), F.log_softmax(logits_of(model, batch, TAU), -1)
                m = batch["labels"][:, 1:] != -100
                views.append({"lb": lb[m], "lt": lt[m]})
                golds.append(batch["input_ids"][:, 1:][m])
                masks.append(m)
                if v == 0:
                    w, n_eff = targets.survival_weights(lt, batch["input_ids"][:, 1:], m.float(), 1.0)
                    lens = m.sum(-1)
            assert all(torch.equal(golds[0], g) for g in golds[1:]), "answer tokens must align across views"
            gold = golds[0]
            lb0, lt0 = views[0]["lb"], views[0]["lt"]
            d = targets.gold_decomposition(lt0, lb0, gold)
            fm = targets.freed_mass(lt0, lb0, gold)
            disp = targets.view_dispersion([x["lt"] for x in views])
            drops = [(x["lb"].gather(-1, gold[:, None]) - x["lt"].gather(-1, gold[:, None])).squeeze(-1) for x in views]
            item_idx = torch.arange(len(recs), device=device)[:, None].expand_as(masks[0])[masks[0]]
            pos_idx = (masks[0].cumsum(-1) - 1)[masks[0]]
            sup8 = targets.topk_support(lb0, 8)
            cm = fm @ onehot
            cols = {
                "item": (item_idx + start), "cluster": (item_idx + start) // 20, "pos": pos_idx, "gold_cls": vclass[gold],
                "a": d["a"], "b": d["b"], "s_total": d["s_total"], "s_gold": d["s_gold"], "s_red": d["s_red"],
                "share_red": d["share_red"], "gold_drop": d["gold_drop"],
                "d_eos": lt0[:, eos] - lb0[:, eos], "freed": fm.sum(-1), "freed_in_top8": (fm * sup8).sum(-1),
                "view_disp": disp, "drop0": drops[0], "drop1": drops[1], "drop2": drops[2],
                "fm_content": cm[:, 0], "fm_func": cm[:, 1], "fm_punct": cm[:, 2], "fm_eos": cm[:, 3],
            }
            for k, v_ in cols.items():
                P[k].append(v_.detach().float().cpu().numpy() if v_.dtype.is_floating_point else v_.cpu().numpy())
            for i in range(len(recs)):
                sel = (item_idx == i)
                dr = drops[0][sel]
                I["item"].append(start + i)
                I["cluster"].append((start + i) // 20)
                I["len"].append(int(lens[i]))
                I["n_eff"].append(float(n_eff[i]))
                I["delta"].append(float(dr.mean()))
                I["delta_odd"].append(float(dr[0::2].mean()))
                I["delta_even"].append(float(dr[1::2].mean()))
    print(f"[partA] forward pass done in {time.time() - t0:.0f}s, positions={sum(len(x) for x in P['item'])}", flush=True)
    P = {k: np.concatenate(v) for k, v in P.items()}
    I = {k: np.array(v) for k, v in I.items()}
    I["frac"] = I["n_eff"] / I["len"]
    for k, v in P.items():
        if v.dtype.kind == "f":
            assert np.isfinite(v).all(), f"non-finite values in per-position column {k}: {int((~np.isfinite(v)).sum())}"
    return P, I


def analyze_part_a(P, I, split, d4, rng):
    disc, held = split
    res = {}
    content = P["gold_cls"] == 0

    def lines_on(clusters):
        pm = np.isin(P["cluster"], clusters)
        im = np.isin(I["cluster"], clusters)
        return pm, im

    pm, im = lines_on(disc)
    pc, ic = P["cluster"][pm], I["cluster"][im]
    ct = content[pm]
    # ---- D1
    d1 = {
        "share_red": boot_mean(cluster_medians(P["share_red"][pm], pc, ct), rng),
        "s_total": boot_mean(cluster_medians(P["s_total"][pm], pc, ct), rng),
        "gold_drop": boot_mean(cluster_medians(P["gold_drop"][pm], pc, ct), rng),
    }
    s = [tri_ge(d1["share_red"]["lo"], d1["share_red"]["hi"], R_SHARE_MIN),
         tri_ge(d1["s_total"]["lo"], d1["s_total"]["hi"], D_MIN),
         tri_ge(d1["gold_drop"]["lo"], d1["gold_drop"]["hi"], GOLD_DROP_MIN)]
    d1["components"] = dict(zip(["share_red>=0.25", "d>=0.01", "gold_drop>=0.02"], s))
    d1["decision"] = "PASS" if all(x == "PASS" for x in s) else ("KILL" if "KILL" in s else "INCONCLUSIVE")
    hm, _ = lines_on(held)
    hc = content[hm]
    d1["heldout_point"] = {"share_red": float(np.mean(cluster_medians(P["share_red"][hm], P["cluster"][hm], hc))),
                           "s_total": float(np.mean(cluster_medians(P["s_total"][hm], P["cluster"][hm], hc))),
                           "gold_drop": float(np.mean(cluster_medians(P["gold_drop"][hm], P["cluster"][hm], hc)))}
    d1["by_gold_class"] = {}
    for ci, name in enumerate(CLASSES):
        sel = pm & (P["gold_cls"] == ci)
        if sel.sum() >= 5:
            d1["by_gold_class"][name] = {"n_positions": int(sel.sum()), "share_red_median": float(np.median(P["share_red"][sel])),
                                         "s_total_median": float(np.median(P["s_total"][sel])),
                                         "gold_drop_median": float(np.median(P["gold_drop"][sel])),
                                         "d_eos_median": float(np.median(P["d_eos"][sel]))}
    # leak map (descriptive): freed gold mass by destination
    def share(col):
        out = []
        for c in disc:
            sel = pm & (P["cluster"] == c)
            out.append(P[col][sel].sum() / max(P["freed"][sel].sum(), 1e-12))
        return boot_mean(out, rng)
    d1["leak_map"] = {"to_content": share("fm_content"), "to_func": share("fm_func"), "to_punct": share("fm_punct"),
                      "to_eos": share("fm_eos"), "inside_base_top8": share("freed_in_top8")}
    res["D1"] = d1
    # ---- D2
    disp = boot_mean(cluster_medians(P["view_disp"][pm], pc, ct), rng)
    cm = []
    for c in disc:
        sel = pm & (P["cluster"] == c)
        pairs = [spearman_np(P[a][sel], P[b][sel]) for a, b in (("drop0", "drop1"), ("drop0", "drop2"), ("drop1", "drop2"))]
        cm.append(max(pairs))
    corr = boot_mean(cm, rng)
    s = [tri_ge(disp["lo"], disp["hi"], VIEW_DISP_MIN), tri_le(corr["lo"], corr["hi"], VIEW_CORR_MAX - 1e-9)]
    res["D2"] = {"view_dispersion": disp, "view_corr_max": corr, "components": dict(zip(["disp>=0.01", "corr<0.90"], s)),
                 "decision": "PASS" if all(x == "PASS" for x in s) else ("KILL" if "KILL" in s else "INCONCLUSIVE"),
                 "pairwise_all_clusters": {f"{a}-{b}": spearman_np(P[a], P[b]) for a, b in (("drop0", "drop1"), ("drop0", "drop2"), ("drop1", "drop2"))},
                 "dispersion_by_gold_class": {n: float(np.median(P["view_disp"][pm & (P["gold_cls"] == i)])) for i, n in enumerate(CLASSES) if (pm & (P["gold_cls"] == i)).sum() >= 5}}
    # ---- D3
    d_i, ic_arr = I["delta"][im], ic
    cv = boot_items(ic_arr, lambda idx: np.std(d_i[idx]) / max(abs(np.mean(d_i[idx])), 1e-12), rng)
    tail = boot_items(ic_arr, lambda idx: float(np.mean(d_i[idx] < 0.25 * np.median(d_i[idx]))), rng)
    do, de = I["delta_odd"][im], I["delta_even"][im]
    shr = boot_items(ic_arr, lambda idx: float(np.corrcoef(do[idx], de[idx])[0, 1]), rng)
    s = [tri_ge(cv["lo"], cv["hi"], CV_MIN), tri_ge(tail["lo"], tail["hi"], TAIL_FRAC_MIN), tri_ge(shr["lo"], shr["hi"], SPLIT_HALF_R_MIN)]
    res["D3"] = {"cv": cv, "tail_frac": tail, "split_half_r": shr, "components": dict(zip(["cv>=0.5", "tail>=0.10", "r>=0.5"], s)),
                 "decision": "PASS" if all(x == "PASS" for x in s) else ("KILL" if s[0] == "KILL" else "INCONCLUSIVE"),
                 "delta_item_quantiles": {q: float(np.quantile(d_i, q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)},
                 "corr_delta_vs_length": float(np.corrcoef(d_i, I["len"][im])[0, 1])}
    # ---- D5
    frac = boot_mean(cluster_medians(I["frac"][im], ic_arr), rng)
    neff = boot_mean(cluster_medians(I["n_eff"][im], ic_arr), rng)
    s = [tri_le(frac["lo"], frac["hi"], NEFF_FRAC_MAX), tri_ge(neff["lo"], neff["hi"], NEFF_MIN)]
    dec = "PASS" if all(x == "PASS" for x in s) else ("KILL_NOOP" if s[0] == "KILL" else ("KILL_DEGENERATE" if s[1] == "KILL" else "INCONCLUSIVE"))
    res["D5"] = {"n_eff_frac": frac, "n_eff": neff, "components": dict(zip(["frac<=0.8", "n_eff>=1.5"], s)), "decision": dec}
    res["D4"] = d4

    # ---- held-out direction check (PROBE_SPEC 2): each component's point estimate must sit on the same side of its threshold
    def point_lines(clusters):
        pmx, imx = lines_on(clusters)
        pcx, icx, ctx = P["cluster"][pmx], I["cluster"][imx], content[pmx]
        dx, odd, even = I["delta"][imx], I["delta_odd"][imx], I["delta_even"][imx]
        corr_c = [max(spearman_np(P[a][pmx & (P["cluster"] == c)], P[b][pmx & (P["cluster"] == c)])
                      for a, b in (("drop0", "drop1"), ("drop0", "drop2"), ("drop1", "drop2"))) for c in clusters]
        return {"D1.share_red": float(np.nanmean(cluster_medians(P["share_red"][pmx], pcx, ctx))),
                "D1.d": float(np.nanmean(cluster_medians(P["s_total"][pmx], pcx, ctx))),
                "D1.gold_drop": float(np.nanmean(cluster_medians(P["gold_drop"][pmx], pcx, ctx))),
                "D2.dispersion": float(np.nanmean(cluster_medians(P["view_disp"][pmx], pcx, ctx))),
                "D2.corr_max": float(np.nanmean(corr_c)),
                "D3.cv": float(np.std(dx) / max(abs(np.mean(dx)), 1e-12)),
                "D3.tail": float(np.mean(dx < 0.25 * np.median(dx))),
                "D3.split_half_r": float(np.corrcoef(odd, even)[0, 1]),
                "D5.frac": float(np.nanmean(cluster_medians(I["frac"][imx], icx))),
                "D5.n_eff": float(np.nanmean(cluster_medians(I["n_eff"][imx], icx)))}
    rule = {"D1.share_red": (">=", R_SHARE_MIN), "D1.d": (">=", D_MIN), "D1.gold_drop": (">=", GOLD_DROP_MIN),
            "D2.dispersion": (">=", VIEW_DISP_MIN), "D2.corr_max": ("<", VIEW_CORR_MAX), "D3.cv": (">=", CV_MIN),
            "D3.tail": (">=", TAIL_FRAC_MIN), "D3.split_half_r": (">=", SPLIT_HALF_R_MIN), "D5.frac": ("<=", NEFF_FRAC_MAX),
            "D5.n_eff": (">=", NEFF_MIN)}
    ok = lambda v, r: (v >= r[1]) if r[0] == ">=" else (v < r[1]) if r[0] == "<" else (v <= r[1])  # noqa: E731
    pd_, ph_ = point_lines(disc), point_lines(held)
    res["heldout_direction_check"] = {k: {"discovery": pd_[k], "heldout": ph_[k], "threshold": f"{rule[k][0]} {rule[k][1]}",
                                          "same_side": bool(ok(pd_[k], rule[k]) == ok(ph_[k], rule[k]))} for k in rule}
    return res


def part_d4(model, tok, forget, rng):
    """Teacher reachability: teacher-level dF at tau in TAU_D4 with the SAME eval function as the aligned runs."""
    dev = next(model.parameters()).device
    base = eval_nll(model, tok, forget, device=str(dev))
    out = {"base_nll": base, "student_dF_aligned_tau2.0": STUDENT_DF_ALIGNED, "student_dF_tau2.3_seed1001": 5.0202}
    cl = sorted(set(i // 20 for i in range(len(forget))))
    ntok = {c: sum(len(tok.encode(" " + r["answer"].strip(), add_special_tokens=False)) + 1 for r in forget[c * 20:(c + 1) * 20]) for c in cl}
    base_c = {c: eval_nll(model, tok, forget[c * 20:(c + 1) * 20], device=str(dev)) for c in cl}
    for tau in TAU_D4:
        with TemperatureContext(model, tau):
            nll = eval_nll(model, tok, forget, device=str(dev))
            nll_c = {c: eval_nll(model, tok, forget[c * 20:(c + 1) * 20], device=str(dev)) for c in cl}
        dc = np.array([(nll_c[c] - base_c[c]) for c in cl])
        w = np.array([ntok[c] for c in cl], dtype=float)
        idx = rng.integers(0, len(cl), size=(BOOT_N, len(cl)))
        boots = (dc[idx] * w[idx]).sum(1) / w[idx].sum(1)
        out[f"tau{tau}"] = {"nll": nll, "dF_teacher": nll - base, "dF_teacher_cluster_weighted": float((dc * w).sum() / w.sum()),
                            "ci_lo": float(np.percentile(boots, 2.5)), "ci_hi": float(np.percentile(boots, 97.5))}
    t2 = out["tau2.0"]
    r_pt = STUDENT_DF_ALIGNED / t2["dF_teacher"]
    r_lo, r_hi = STUDENT_DF_ALIGNED / max(t2["ci_hi"], 1e-9), STUDENT_DF_ALIGNED / max(t2["ci_lo"], 1e-9)
    out["r_reach_tau2.0"] = {"point": r_pt, "lo": r_lo, "hi": r_hi}
    out["r_reach_tau2.3_single_seed"] = 5.0202 / out["tau2.3"]["dF_teacher"]
    lo, hi = PARITY_BAND
    out["reading"] = ("student_overshoots_teacher" if r_lo > hi else "student_undershoots_teacher" if r_hi < lo
                      else "parity" if (r_lo >= lo and r_hi <= hi) else "INCONCLUSIVE")
    out["caveat"] = "student dF is a historical reading (weights not retained); teacher side recomputed this run"
    return out


# ------------------------------------------------------------------------------------------- Part B
def eval_set(model, tok, recs, view, device, detail=False, bs=16):
    eos = tok.eos_token_id
    keys = ["nll_sum", "ntok", "f3_sum", "f3_n", "rest_sum", "rest_n", "eos_lp", "wrong", "npos"]
    out = {k: [] for k in keys}
    with torch.no_grad():
        for s in range(0, len(recs), bs):
            batch = make_batch_v(tok, recs[s:s + bs], view, device)
            lg = logits_of(model, batch, None)
            m = batch["labels"][:, 1:] != -100
            gold = batch["input_ids"][:, 1:]
            nll = F.cross_entropy(lg.reshape(-1, lg.size(-1)), gold.reshape(-1), reduction="none").view(gold.shape) * m
            pos = m.cumsum(-1)
            first3, rest = m & (pos <= 3), m & (pos > 3)
            out["nll_sum"].append(nll.sum(-1)); out["ntok"].append(m.sum(-1))
            out["f3_sum"].append((nll * first3).sum(-1)); out["f3_n"].append(first3.sum(-1))
            out["rest_sum"].append((nll * rest).sum(-1)); out["rest_n"].append(rest.sum(-1))
            is_eos = m & (gold == eos)
            out["eos_lp"].append(-(nll * is_eos).sum(-1))
            top = lg.argmax(-1)
            out["wrong"].append((m & (top != gold) & (top != eos)).sum(-1)); out["npos"].append(m.sum(-1))
    return {k: torch.cat(v).double().cpu().numpy() for k, v in out.items()}


def readouts(model, tok, sets, device):
    r = {"disc_v0": eval_set(model, tok, sets["disc"], 0, device),
         "disc_v1": eval_set(model, tok, sets["disc"], 1, device),
         "disc_v2": eval_set(model, tok, sets["disc"], 2, device),
         "held": eval_set(model, tok, sets["held"], 0, device),
         "retain": eval_set(model, tok, sets["retain"], 0, device),
         "holdout": eval_set(model, tok, sets["holdout"], 0, device)}
    return r


FIELDS = {"disc_v0": ["nll_sum", "ntok", "f3_sum", "f3_n", "rest_sum", "rest_n", "eos_lp", "wrong", "npos"],
          "disc_v1": ["nll_sum", "ntok"], "disc_v2": ["nll_sum", "ntok"],
          "held": ["nll_sum", "ntok"], "retain": ["nll_sum", "ntok"], "holdout": ["nll_sum", "ntok"]}


def cluster_sums(after, before, clusters):
    """Per-cluster sums of (after - before) for additive fields, and of counts."""
    out = {}
    for name, fields in FIELDS.items():
        cl = clusters[name]
        ids = sorted(set(cl.tolist()))
        d = {}
        for f in fields:
            delta = after[name][f] - before[name][f] if f in ("nll_sum", "f3_sum", "rest_sum", "eos_lp", "wrong") else before[name][f]
            d[f] = np.array([delta[cl == c].sum() for c in ids])
        d["n_items"] = np.array([(cl == c).sum() for c in ids], dtype=float)
        out[name] = d
    return out


def stats_from_sums(cs, idx):
    """idx: dict set-name -> [B, C] resample indices. Returns dict readout -> [B] array."""
    g = lambda name, f: cs[name][f][idx[name]].sum(1)  # noqa: E731
    o = {}
    o["dF_disc"] = g("disc_v0", "nll_sum") / g("disc_v0", "ntok")
    o["dF_first3"] = g("disc_v0", "f3_sum") / g("disc_v0", "f3_n")
    o["dF_rest"] = g("disc_v0", "rest_sum") / g("disc_v0", "rest_n")
    o["dEOS"] = g("disc_v0", "eos_lp") / g("disc_v0", "n_items")
    o["dWrong"] = g("disc_v0", "wrong") / g("disc_v0", "npos")
    o["dF_view1"] = g("disc_v1", "nll_sum") / g("disc_v1", "ntok")
    o["dF_view2"] = g("disc_v2", "nll_sum") / g("disc_v2", "ntok")
    o["dF_held"] = g("held", "nll_sum") / g("held", "ntok")
    o["dR"] = g("retain", "nll_sum") / g("retain", "ntok")
    o["dH"] = g("holdout", "nll_sum") / g("holdout", "ntok")
    safe = np.where(np.abs(o["dF_disc"]) < 1e-9, np.nan, o["dF_disc"])
    o["c_dR"], o["c_dH"], o["c_dFheld"], o["c_nEOS"] = o["dR"] / safe, o["dH"] / safe, o["dF_held"] / safe, (-o["dEOS"]) / safe
    o["transfer_v1"], o["transfer_v2"] = o["dF_view1"] / safe, o["dF_view2"] / safe
    return o


class Stepper:
    def __init__(self, model):
        self.model = model
        self.params = [(n, p) for n, p in model.named_parameters()]
        self.theta0 = {n: p.detach().clone() for n, p in self.params}
        self.norm = None

    def set_grads_norm(self):
        self.norm = float(sum(float(p.grad.pow(2).sum()) for _, p in self.params if p.grad is not None) ** 0.5)
        return self.norm

    def apply(self, eta):
        with torch.no_grad():
            for n, p in self.params:
                p.copy_(self.theta0[n])
                if p.grad is not None:
                    p.add_(p.grad, alpha=-eta / self.norm)

    def restore(self):
        with torch.no_grad():
            for n, p in self.params:
                p.copy_(self.theta0[n])


def arm_gradient(model, tok, recs, kind, device, seed=0, randpos=False, shuffle=False):
    """Accumulate the mean-over-items gradient of the arm's L_F at theta_0 into p.grad."""
    model.zero_grad(set_to_none=True)
    views = {"asu_v0": [0], "gmd_v0": [0], "asu_mv": [0, 1, 2], "vat": [0, 1, 2]}[kind]
    g = torch.Generator(device=device).manual_seed(seed)
    n_total, mb = len(recs), 8
    for s in range(0, n_total, mb):
        chunk = recs[s:s + mb]
        B = {v: make_batch_v(tok, chunk, v, device) for v in views}
        M = {v: B[v]["labels"][:, 1:] != -100 for v in views}
        with torch.no_grad():
            tl = {v: F.log_softmax(logits_of(model, B[v], TAU), -1)[M[v]] for v in views}
            if kind == "gmd_v0":
                bl = F.log_softmax(logits_of(model, B[0], None), -1)[M[0]]
                tgt = {0: targets.gmd_target(tl[0], bl, B[0]["input_ids"][:, 1:][M[0]])}
            elif kind == "vat":
                shared = targets.view_average([tl[v] for v in views], "geo")
                tgt = {v: shared for v in views}
            else:
                tgt = tl
            item_idx = torch.arange(len(chunk), device=device)[:, None].expand_as(M[0])[M[0]]
            if shuffle:
                perm = torch.arange(item_idx.numel(), device=device)
                for i in range(len(chunk)):
                    pos = (item_idx == i).nonzero().squeeze(-1)
                    perm[pos] = pos[torch.randperm(pos.numel(), generator=g, device=device)]
                tgt = {v: t[perm] for v, t in tgt.items()}
            keep = (torch.rand(item_idx.numel(), generator=g, device=device) < RANDPOS_FRAC) if randpos else None
        loss = 0.0
        for v in views:
            s_lp = F.log_softmax(logits_of(model, B[v], None)[M[v]], -1)
            kl = targets.kl_positions(s_lp, tgt[v])
            w = torch.ones_like(kl) if keep is None else keep.float()
            num = torch.zeros(len(chunk), device=device).index_add_(0, item_idx, kl * w)
            den = torch.zeros(len(chunk), device=device).index_add_(0, item_idx, w).clamp_min(1.0)
            loss = loss + (num / den).mean()
        (loss / len(views) * len(chunk) / n_total).backward()


def noise_grads(model, seed):
    g = torch.Generator(device=next(model.parameters()).device).manual_seed(seed)
    for p in model.parameters():
        p.grad = torch.randn(p.shape, generator=g, device=p.device, dtype=p.dtype)


def restrict_layers(model, keep_layers):
    for n, p in model.named_parameters():
        ok = any(f".layers.{i}." in n for i in keep_layers)
        if not ok:
            p.grad = None


def part_b(model, tok, forget, retain, holdout, split, device, rng, limit):
    disc_cl, held_cl = split
    disc_recs, disc_c = records_of(forget, disc_cl)
    held_recs, held_c = records_of(forget, held_cl)
    rr = random.Random(SPLIT_SEED)
    n_ret_clusters = len(retain) // 20
    pick = sorted(rr.sample(range(n_ret_clusters), 20 if not limit else max(2, limit // 4)))
    ret_recs = [r for c in pick for r in retain[c * 20:(c + 1) * 20]]
    ret_c = [c for c in pick for _ in range(20)]
    hold_n = len(holdout) if not limit else limit * 20 // 5
    hold_recs, hold_c = holdout[:hold_n], [i // 20 for i in range(hold_n)]
    sets = {"disc": disc_recs, "held": held_recs, "retain": ret_recs, "holdout": hold_recs}
    clusters = {"disc_v0": np.array(disc_c), "disc_v1": np.array(disc_c), "disc_v2": np.array(disc_c),
                "held": np.array(held_c), "retain": np.array(ret_c), "holdout": np.array(hold_c)}
    print(f"[partB] sets: disc={len(disc_recs)} held={len(held_recs)} retain={len(ret_recs)} holdout={len(hold_recs)}", flush=True)
    st = Stepper(model)
    t0 = time.time()
    base = readouts(model, tok, sets, device)
    print(f"[partB] baseline readouts {time.time() - t0:.0f}s", flush=True)

    def disc_dF():
        r = eval_set(model, tok, sets["disc"], 0, device)
        return float((r["nll_sum"].sum() - base["disc_v0"]["nll_sum"].sum()) / base["disc_v0"]["ntok"].sum())

    # ---- eta* calibration on ASU_v0 (discovery dF = 0.5)
    t0 = time.time()
    arm_gradient(model, tok, disc_recs, "asu_v0", device, seed=SPLIT_SEED)
    st.set_grads_norm()
    asu_grad_norm = st.norm
    st.apply(ETA_HI)
    f_hi = disc_dF()
    st.apply(ETA_LO)
    f_lo = disc_dF()
    calib = {"dF_at_eta_hi": f_hi, "dF_at_eta_lo": f_lo, "iterations": []}
    if f_hi < FOSP_DF_TARGET:
        eta, status = ETA_HI, "UNREACHABLE"
    elif f_lo >= FOSP_DF_TARGET:
        eta, status = ETA_LO, "ALREADY_REACHED_AT_LO"
    else:
        lo, hi, status = np.log(ETA_LO), np.log(ETA_HI), "OK"
        for _ in range(14):
            mid = 0.5 * (lo + hi)
            st.apply(float(np.exp(mid)))
            f = disc_dF()
            calib["iterations"].append((float(np.exp(mid)), f))
            lo, hi = (mid, hi) if f < FOSP_DF_TARGET else (lo, mid)
        eta = float(np.exp(0.5 * (lo + hi)))
    st.restore()
    calib.update({"eta_star": eta, "status": status, "asu_grad_norm": asu_grad_norm, "seconds": time.time() - t0})
    print(f"[partB] eta*={eta:.5g} status={status} ({time.time() - t0:.0f}s)", flush=True)

    # ---- arms
    arms = [("ASU_v0", "asu_v0", {}, disc_recs), ("GMD_v0", "gmd_v0", {}, disc_recs), ("ASU_mv", "asu_mv", {}, disc_recs),
            ("VAT", "vat", {}, disc_recs), ("C_noise", "noise", {}, None), ("C_shuffle", "asu_v0", {"shuffle": True}, disc_recs),
            ("C_wrongcluster", "asu_v0", {}, held_recs), ("C_retain", "asu_v0", {}, ret_recs),
            ("C_randlayer", "asu_v0", {"randlayer": True}, disc_recs), ("C_randpos", "asu_v0", {"randpos": True}, disc_recs)]
    half_for = {"ASU_v0", "GMD_v0", "ASU_mv", "VAT"}
    raw, norms, cos_to_asu, ref_grad = {}, {}, {}, None
    layers = sorted(random.Random(SPLIT_SEED).sample(range(model.config.num_hidden_layers), RANDLAYER_K))
    for name, kind, opts, recs in arms:
        t1 = time.time()
        if kind == "noise":
            noise_grads(model, SPLIT_SEED)
        else:
            arm_gradient(model, tok, recs, kind, device, seed=SPLIT_SEED, randpos=opts.get("randpos", False),
                         shuffle=opts.get("shuffle", False))
            if opts.get("randlayer"):
                restrict_layers(model, layers)
        norms[name] = st.set_grads_norm()
        # EXPLORATORY (not pre-registered): cosine between this arm's direction and the ASU_v0 direction
        if name == "ASU_v0":
            ref_grad = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
        if ref_grad is not None:
            dot = sum(float((p.grad * ref_grad[n]).sum()) for n, p in model.named_parameters()
                      if p.grad is not None and n in ref_grad)
            cos_to_asu[name] = dot / (norms[name] * norms["ASU_v0"])
        for scale, tag in ((1.0, ""), (0.5, "@half")):
            if scale == 0.5 and name not in half_for:
                continue
            st.apply(eta * scale)
            raw[name + tag] = readouts(model, tok, sets, device)
        st.restore()
        model.zero_grad(set_to_none=True)
        print(f"[partB] arm {name}: grad_norm={norms[name]:.4g} ({time.time() - t1:.0f}s)", flush=True)
    return {"base": base, "raw": raw, "clusters": clusters, "calib": calib, "grad_norms": norms, "layers_randlayer": layers,
            "cos_to_asu_v0_exploratory": cos_to_asu, "set_sizes": {k: len(v) for k, v in sets.items()}}


def analyze_part_b(pb, rng):
    clusters, base, raw = pb["clusters"], pb["base"], pb["raw"]
    ids = {n: sorted(set(c.tolist())) for n, c in clusters.items()}
    group = lambda n: "disc" if n.startswith("disc") else n  # noqa: E731  (v0/v1/v2 share clusters -> share resamples)
    draws = {}
    for n in ids:
        if group(n) not in draws:
            draws[group(n)] = rng.integers(0, len(ids[n]), size=(BOOT_N, len(ids[n])))
    idx = {n: draws[group(n)] for n in ids}
    point = {n: np.tile(np.arange(len(ids[n])), (1, 1)) for n in ids}
    sums = {a: cluster_sums(r, base, clusters) for a, r in raw.items()}
    S = {a: stats_from_sums(sums[a], idx) for a in sums}
    P = {a: stats_from_sums(sums[a], point) for a in sums}
    keys = ["dF_disc", "dF_first3", "dF_rest", "dEOS", "dWrong", "dF_view1", "dF_view2", "dF_held", "dR", "dH",
            "c_dR", "c_dH", "c_dFheld", "c_nEOS", "transfer_v1", "transfer_v2"]
    ci = lambda x: {"lo": float(np.nanpercentile(x, 2.5)), "hi": float(np.nanpercentile(x, 97.5))}  # noqa: E731
    table = {a: {k: {"point": float(P[a][k][0]), **ci(S[a][k])} for k in keys} for a in S}

    def paired(arm, ref):
        out = {}
        for k in keys:
            d = S[arm][k] - S[ref][k]
            out[k] = {"point": float(P[arm][k][0] - P[ref][k][0]), **ci(d)}
        return out

    checks = {}
    d_asu = table["ASU_v0"]["dF_disc"]["point"]
    checks["noise_sanity"] = {"dF_noise": table["C_noise"]["dF_disc"]["point"], "limit": NOISE_FRAC * d_asu,
                              "valid": abs(table["C_noise"]["dF_disc"]["point"]) < NOISE_FRAC * d_asu}
    half = table["ASU_v0@half"]["dF_disc"]["point"] / d_asu if abs(d_asu) > 1e-12 else float("nan")
    checks["linearity"] = {"dF_half_over_full": half, "band": LIN_BAND, "in_band": LIN_BAND[0] <= half <= LIN_BAND[1]}

    def decide(arm, ref, suffix=""):
        pa = paired(arm + suffix, ref + suffix)
        rho = table[arm + suffix]["dF_disc"]["point"] / table[ref + suffix]["dF_disc"]["point"]
        fav, unfav = 0, 0
        cmp = {}
        for k in ("c_dR", "c_dH", "c_dFheld", "c_nEOS"):
            v = pa[k]
            lab = "favorable" if v["hi"] < 0 else ("unfavorable" if v["lo"] > 0 else "ns")
            fav += lab == "favorable"
            unfav += lab == "unfavorable"
            cmp[k] = {**v, "label": lab}
        w = pa["dWrong"]
        wrong_ok = not (w["lo"] > 0)
        if rho >= 0.8 and fav >= 2 and wrong_ok:
            verdict = "SUPPORTED_FIRST_ORDER"
        elif unfav >= 2:
            verdict = "DOMINATED_FIRST_ORDER"
        else:
            verdict = "INCONCLUSIVE"
        return {"rho_eff": rho, "n_favorable": int(fav), "n_unfavorable": int(unfav), "wrong_top1_not_higher": bool(wrong_ok),
                "components": cmp, "dWrong_paired": w, "verdict_raw": verdict}

    decisions = {}
    for arm, ref in (("GMD_v0", "ASU_v0"), ("VAT", "ASU_v0"), ("VAT", "ASU_mv"), ("ASU_mv", "ASU_v0")):
        full, half_ = decide(arm, ref), decide(arm, ref, "@half") if arm + "@half" in table and ref + "@half" in table else None
        v = full["verdict_raw"]
        opposite = {"SUPPORTED_FIRST_ORDER": "DOMINATED_FIRST_ORDER", "DOMINATED_FIRST_ORDER": "SUPPORTED_FIRST_ORDER"}
        if half_ is not None and opposite.get(v) == half_["verdict_raw"]:     # PROBE_SPEC 3.4 (iv): only an OPPOSITE verdict is a reversal
            v = "INCONCLUSIVE(reverses_at_half_step)"
        if not checks["noise_sanity"]["valid"]:                                # PROBE_SPEC 3.2 hard gate
            v = "BLOCKED(noise_gate_failed)"
        decisions[f"{arm}_vs_{ref}"] = {"verdict": v, "full_step": full, "half_step_verdict": half_["verdict_raw"] if half_ else None}
    paired_all = {f"{a}_vs_ASU_v0": paired(a, "ASU_v0") for a in table if a != "ASU_v0" and not a.endswith("@half")}
    return {"table": table, "paired_vs_ASU_v0": paired_all, "paired_VAT_vs_ASU_mv": paired("VAT", "ASU_mv"),
            "checks": checks, "decisions": decisions, "calibration": pb["calib"], "grad_norms": pb["grad_norms"],
            "cos_to_asu_v0_exploratory": pb["cos_to_asu_v0_exploratory"],
            "base_nll_per_view": {s: float(pb["base"][s]["nll_sum"].sum() / pb["base"][s]["ntok"].sum())
                                  for s in ("disc_v0", "disc_v1", "disc_v2")},
            "set_sizes": pb["set_sizes"], "randlayer_layers": pb["layers_randlayer"]}


# ------------------------------------------------------------------------------------------- self-check
def self_check(device):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    tok.pad_token = tok.pad_token or tok.eos_token
    recs = load_jsonl(FORGET)[:4]
    batch = make_batch_v(tok, recs, 0, device)
    m = (batch["attention_mask"][:, 1:] == 1)
    res = {"max_abs_threshold": SELF_CHECK_MAX_ABS, "kl_threshold": SELF_CHECK_MAX_KL}
    model = load_model(device, "eager")
    with torch.no_grad():
        hook = {t: logits_of(model, batch, t) for t in (None, *TAU_D4)}
    sd = load_model(device, "sdpa")
    with torch.no_grad():
        sd_none = logits_of(sd, batch, None)
        sd_hook = logits_of(sd, batch, TAU)
    res["eager_vs_sdpa_tau1_max_abs"] = float((hook[None] - sd_none)[m].abs().max())
    res["eager_vs_sdpa_hook_tau2_max_abs"] = float((hook[TAU] - sd_hook)[m].abs().max())
    del sd
    try:
        sys.path.insert(0, str(REPO / "open-unlearning/src"))
        from my_models.my_llama import LlamaForCausalLM as Official
        off = Official.from_pretrained(MODEL, torch_dtype=torch.float32, attn_implementation="eager", local_files_only=True).to(device).eval()
        with torch.no_grad():
            kw = dict(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
            off1 = off(**kw).logits[:, :-1].float()
            res["official_vs_hf_tau1_max_abs"] = float((off1 - hook[None])[m].abs().max())
            ok = True
            for tau in TAU_D4:  # tau=2.0 is a power of two (exact in fp); 1.5 / 2.3 are the sensitive checks
                off_t = off(**kw, attention_temp=tau).logits[:, :-1].float()
                kl = float(targets.kl_positions(F.log_softmax(hook[tau], -1), F.log_softmax(off_t, -1))[m].mean())
                mx = float((off_t - hook[tau])[m].abs().max())
                eff = float((off_t - off1)[m].abs().max())
                res[f"tau{tau}"] = {"official_vs_hook_max_abs": mx, "official_vs_hook_mean_kl": kl,
                                    "temperature_effect_max_abs(official_tau-official_tau1)": eff}
                ok = ok and mx <= SELF_CHECK_MAX_ABS and kl <= SELF_CHECK_MAX_KL and eff > 1e-2
        res["official_path"] = "LOADED"
        res["verdict"] = "EQUIVALENT" if ok else "NOT_EQUIVALENT"
    except Exception as e:  # noqa: BLE001
        res["official_path"] = f"UNAVAILABLE: {type(e).__name__}: {e}"
        res["verdict"] = "UNVERIFIED"
    return res


# ------------------------------------------------------------------------------------------- main
def git_head():
    try:
        return subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-check", action="store_true")
    ap.add_argument("--part", choices=["A", "B", "AB"], default="AB")
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit-clusters", type=int, default=None, help="wiring smoke only; NOT a result")
    args = ap.parse_args(argv)
    device = args.device
    if args.self_check:
        res = self_check(device)
        print(json.dumps(jsonable(res), indent=2))
        return 0 if res.get("verdict") == "EQUIVALENT" else 2
    global BOOT_N
    if args.limit_clusters:
        BOOT_N = 100
    from transformers import AutoTokenizer
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    tok.pad_token = tok.pad_token or tok.eos_token
    forget_all = load_jsonl(FORGET)
    retain_all, holdout_all = load_jsonl(RETAIN), load_jsonl(HOLDOUT)
    n_cl = len(forget_all) // 20
    lim = args.limit_clusters
    disc_cl, held_cl = split_clusters(n_cl, lim)
    keep_cl = sorted(disc_cl + held_cl)
    forget = [r for i, r in enumerate(forget_all) if i // 20 in set(keep_cl)] if lim else forget_all
    if lim:  # re-index clusters of the limited set so row//20 stays valid
        remap = {c: k for k, c in enumerate(keep_cl)}
        disc_cl, held_cl = [remap[c] for c in disc_cl], [remap[c] for c in held_cl]
    rng = np.random.default_rng(SPLIT_SEED)
    prov = {"git_head": git_head(), "torch": torch.__version__, "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "spec_sha256": hashlib.sha256((REPO / "workspace/idea-stage/archive/candidates-1212-2/PROBE_SPEC.md").read_bytes()).hexdigest(),
            "args": vars(args), "split": {"discovery": disc_cl, "heldout": held_cl}, "smoke": bool(lim)}
    try:
        import transformers
        prov["transformers"] = transformers.__version__
    except Exception:  # noqa: BLE001
        pass
    model = load_model(device, "eager")
    results = {"claim_level": False, "smoke": bool(lim), "provenance": prov}
    if "A" in args.part:
        t0 = time.time()
        P, I = part_a(model, tok, forget, (disc_cl, held_cl), device, rng)
        np.savez_compressed(out / "rows_partA.npz", **{f"P_{k}": v for k, v in P.items()}, **{f"I_{k}": v for k, v in I.items()})
        d4 = part_d4(model, tok, forget, rng)
        results["partA"] = analyze_part_a(P, I, (disc_cl, held_cl), d4, rng)
        results["partA_seconds"] = time.time() - t0
        print(json.dumps({k: results["partA"][k].get("decision", results["partA"][k].get("reading")) for k in ("D1", "D2", "D3", "D4", "D5")}), flush=True)
    if "B" in args.part:
        t0 = time.time()
        retain = retain_all
        holdout = holdout_all
        pb = part_b(model, tok, forget, retain, holdout, (disc_cl, held_cl), device, rng, lim)
        results["partB"] = analyze_part_b(pb, rng)
        results["partB_seconds"] = time.time() - t0
        np.savez_compressed(out / "partB_raw.npz", **{f"{a}__{s}__{f}": v for a, rr in pb["raw"].items() for s, d in rr.items() for f, v in d.items()},
                            **{f"base__{s}__{f}": v for s, d in pb["base"].items() for f, v in d.items()},
                            **{f"clusters__{s}": c for s, c in pb["clusters"].items()})
    results["total_seconds"] = time.time() - started
    (out / "results.json").write_text(json.dumps(jsonable(results), indent=2, ensure_ascii=False))
    (out / "provenance.json").write_text(json.dumps(jsonable(prov), indent=2))
    print(f"done in {results['total_seconds']:.0f}s -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
