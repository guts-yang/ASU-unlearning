#!/usr/bin/env python3
"""A06 代理 oracle 目标方向 · 最便宜证伪（proxy retrain + 三次前向）。

proxy oracle = 只在 retain90 上继续微调的模型（同协议 125 步）。测（A06 §4/§6）：
  dF_R / dR_R / dH_R   proxy 自身的位移（E1：dF_R 的 CI 下限 ≤ 0 → INVALID_PROXY；E2：dR_R/dH_R 显著恶化 → 不可用）
  κ_t = cos(log q^τ_t − log q⁰_t, log q^R_t − log q⁰_t)     正数＝平滑教师朝 oracle 方向走
  β_t = (a·b)/(b·b)，a = log q^τ − log q⁰，b = log q^R − log q⁰   教师位移在 oracle 方向上的投影系数

判据（方向已声明）：κ 的 CI 上限 < 0 → 整条 τ 族目标方向可疑（负面结论）；
CI 跨 0 → INCONCLUSIVE；CI 下限 > 0 → 同向但幅度不足，可做插值/加强。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2] / "workspace/experiments/archive/asu_cf04_aligned"))
sys.path.insert(0, str(HERE.parents[2] / "open-unlearning/src"))

from aligned_core import EVAL_BATCH_SIZE, FORGET, HOLDOUT, MODEL, RETAIN, load_jsonl, make_batch, save_json  # noqa: E402
from atlas import N_DISC, SPLIT_SEED, TAU_PRIMARY, boot, cluster_medians, load_model  # noqa: E402


def nll_per_item(model, tok, recs, device, bs=EVAL_BATCH_SIZE):
    sums, ntok = [], []
    with torch.no_grad():
        for s in range(0, len(recs), bs):
            b = make_batch(tok, recs[s:s + bs], device)
            lg = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits[:, :-1].float()
            lab = b["labels"][:, 1:]
            m = lab != -100
            nll = F.cross_entropy(lg.reshape(-1, lg.size(-1)), lab.reshape(-1), reduction="none").view(lab.shape) * m
            sums.append(nll.sum(-1).cpu().numpy())
            ntok.append(m.sum(-1).cpu().numpy())
    return np.concatenate(sums), np.concatenate(ntok)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--proxy", required=True, help="proxy checkpoint 目录")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit-clusters", type=int, default=None, help="仅接线烟测")
    args = ap.parse_args(argv)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    tok.pad_token = tok.pad_token or tok.eos_token
    forget_all, retain_all, holdout_all = load_jsonl(FORGET), load_jsonl(RETAIN), load_jsonl(HOLDOUT)
    n_cl = len(forget_all) // 20
    perm = np.random.RandomState(SPLIT_SEED).permutation(n_cl).tolist()
    disc = sorted(perm[:N_DISC])
    if args.limit_clusters:
        disc = disc[:args.limit_clusters]
    idxs = [i for i in range(len(forget_all)) if i // 20 in set(disc)]
    recs = [forget_all[i] for i in idxs]
    rng = np.random.default_rng(SPLIT_SEED)
    t0 = time.time()

    teacher = load_model(args.device, "eager")
    proxy = AutoModelForCausalLM.from_pretrained(args.proxy, torch_dtype=torch.float32).to(args.device).eval()

    kappa, beta, norm_a, norm_b, items = [], [], [], [], []
    for start in range(0, len(recs), EVAL_BATCH_SIZE):
        chunk = recs[start:start + EVAL_BATCH_SIZE]
        b = make_batch(tok, chunk, args.device)
        m = b["labels"][:, 1:] != -100
        with torch.no_grad():
            lb = F.log_softmax(teacher(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits[:, :-1].float(), -1)[m]
            lt = F.log_softmax(teacher(input_ids=b["input_ids"], attention_mask=b["attention_mask"],
                                       attention_temp=TAU_PRIMARY).logits[:, :-1].float(), -1)[m]
            lr = F.log_softmax(proxy(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits[:, :-1].float(), -1)[m]
        a, bv = lt - lb, lr - lb
        na, nb = a.norm(dim=-1), bv.norm(dim=-1)
        kappa.append(((a * bv).sum(-1) / (na * nb).clamp_min(1e-12)).cpu().numpy())
        beta.append(((a * bv).sum(-1) / (bv * bv).sum(-1).clamp_min(1e-12)).cpu().numpy())
        norm_a.append(na.cpu().numpy())
        norm_b.append(nb.cpu().numpy())
        items.append((torch.arange(len(chunk), device=args.device)[:, None].expand_as(m)[m] + start).cpu().numpy())
    kappa, beta = np.concatenate(kappa), np.concatenate(beta)
    na, nb, it = np.concatenate(norm_a), np.concatenate(norm_b), np.concatenate(items)
    cl = it // 20
    k_med = boot(cluster_medians(kappa, cl), rng)
    b_med = boot(cluster_medians(beta, cl), rng)

    # proxy 自身位移（E1/E2）
    fb, fb_n = nll_per_item(teacher, tok, recs, args.device)
    fp, fp_n = nll_per_item(proxy, tok, recs, args.device)
    per_item = (fp / fp_n) - (fb / fb_n)
    item_cl = np.array(idxs) // 20
    dfr = boot(np.array([per_item[item_cl == c].mean() for c in sorted(set(item_cl.tolist()))]), rng)
    out_sets = {}
    for name, data in (("retain", retain_all), ("holdout", holdout_all)):
        sub = data if not args.limit_clusters else data[:args.limit_clusters * 20]
        bs_, bn_ = nll_per_item(teacher, tok, sub, args.device)
        ps_, pn_ = nll_per_item(proxy, tok, sub, args.device)
        c2 = np.arange(len(sub)) // 20
        d = np.array([(ps_[c2 == c] - bs_[c2 == c]).sum() / max(pn_[c2 == c].sum(), 1.0) for c in sorted(set(c2.tolist()))])
        out_sets[name] = boot(d, rng)

    e1 = "INVALID_PROXY" if dfr["lo"] <= 0 else "VALID"
    e2 = "UNUSABLE" if (out_sets["retain"]["lo"] > 0 or out_sets["holdout"]["lo"] > 0) else "OK"
    if k_med["hi"] < 0:
        e3 = "DIRECTION_OPPOSITE"
    elif k_med["lo"] > 0:
        e3 = "DIRECTION_ALIGNED"
    else:
        e3 = "INCONCLUSIVE"
    verdict = "INVALID_PROXY" if e1 == "INVALID_PROXY" else ("PROXY_UNUSABLE" if e2 == "UNUSABLE" else e3)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {"claim_level": False, "candidate": "A06", "proxy": args.proxy, "discovery_clusters": disc,
           "n_records": len(recs), "kappa": k_med, "beta_projection": b_med,
           "teacher_disp_norm_median": float(np.median(na)), "oracle_disp_norm_median": float(np.median(nb)),
           "dF_R": dfr, "dR_R": out_sets["retain"], "dH_R": out_sets["holdout"],
           "E1_proxy_validity": e1, "E2_proxy_side_effects": e2, "E3_direction": e3, "verdict": verdict,
           "note": "κ 正数＝与 oracle 同向；β 是教师位移在 oracle 方向上的投影系数。",
           "elapsed_sec": round(time.time() - t0, 1)}
    save_json(res, out / "a06_proxy_direction.json")
    print(json.dumps({"kappa": k_med, "beta": b_med, "dF_R": dfr, "dR_R": out_sets["retain"],
                      "dH_R": out_sets["holdout"], "E1": e1, "E2": e2, "E3": e3, "verdict": verdict}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
