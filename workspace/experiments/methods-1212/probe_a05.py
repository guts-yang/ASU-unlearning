#!/usr/bin/env python3
"""A05 浅层透镜教师 · 最便宜证伪（纯前向，不训练）。

对第 L 层隐状态接最终 RMSNorm + LM head 得到 q^L，逐位置算（A05 §4）：
  agree_L      = P(argmax q^L_t = argmax q^0_t)        可读性
  rank^L_gold  = gold token 在 q^L 下的秩               可读性
  Δgold_L      = median_t [log q^0_t(y_t) - log q^L_t(y_t)]   正数＝更读不出（遗忘方向）
  Δfunc_L      = 函数词位置 top-1 保持率                可用性方向
  KL(q^L‖q^τ)  = 与温度教师是否等价（E3）

判据（方向已声明）：agree_L<0.30 或 rank^L_gold>100 → 不可读 KILL；Δgold_L<0.05 → 浅层已含事实，死；
Δgold_L≥0.05 且 agree_L≥0.30 → 进训练臂。跨阈值的 CI 记 INCONCLUSIVE。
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

from aligned_core import EVAL_BATCH_SIZE, FORGET, load_jsonl, make_batch, save_json  # noqa: E402
from atlas import (BOOTSTRAP_N, CLASSES, N_DISC, SPLIT_SEED, TAU_PRIMARY, boot, class_table,  # noqa: E402
                   cluster_medians, load_model, tri_ge)

LAYERS = list(range(1, 17))          # hidden_states[L] = 第 L 层输出；L=16 即末层（应与 q^0 一致）
AGREE_MIN, RANK_MAX, DGOLD_MIN, KL_EQ = 0.30, 100, 0.05, 0.01
C7_TAU = 1.6628902982696416           # A01 训练臂标定的等位移 τ'（runs/calib-*/calibration.json）


def kl_positions(p_lp, q_lp):
    q = q_lp.exp()
    return (q * (q_lp.masked_fill(q == 0, 0.0) - p_lp)).sum(-1)


def run(model, tok, recs, device, vclass, bs=EVAL_BATCH_SIZE):
    cols = {f"{k}_L{L}": [] for L in LAYERS for k in ("agree", "rank_gold", "dgold", "kl_tau", "d")}
    cols.update({"c7_d": [], "c7_dgold": [], "c7_keep": []})
    meta = {"item": [], "cluster": [], "gold_cls": []}
    eos = tok.eos_token_id
    for start in range(0, len(recs), bs):
        chunk = recs[start:start + bs]
        b = make_batch(tok, chunk, device)
        m = b["labels"][:, 1:] != -100
        with torch.no_grad():
            out = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"], output_hidden_states=True)
            tau = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"], attention_temp=TAU_PRIMARY)
            c7 = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"], attention_temp=C7_TAU)
        hs = out.hidden_states
        base_lp = F.log_softmax(out.logits[:, :-1].float(), -1)[m]
        tau_lp = F.log_softmax(tau.logits[:, :-1].float(), -1)[m]
        c7_lp = F.log_softmax(c7.logits[:, :-1].float(), -1)[m]
        gold = b["input_ids"][:, 1:][m]
        item = (torch.arange(len(chunk), device=device)[:, None].expand_as(m)[m] + start)
        meta["item"].append(item.cpu().numpy())
        meta["cluster"].append((item // 20).cpu().numpy())
        meta["gold_cls"].append(vclass[gold].cpu().numpy())
        cols["c7_d"].append(kl_positions(base_lp, c7_lp).cpu().numpy())
        cols["c7_dgold"].append((base_lp.gather(-1, gold[:, None]) - c7_lp.gather(-1, gold[:, None])).squeeze(-1).cpu().numpy())
        cols["c7_keep"].append((c7_lp.argmax(-1) == base_lp.argmax(-1)).float().cpu().numpy())
        for L in LAYERS:
            with torch.no_grad():
                lg = model.lm_head(model.model.norm(hs[L]))[:, :-1].float()
            lp = F.log_softmax(lg[m], -1)
            cols[f"agree_L{L}"].append((lp.argmax(-1) == base_lp.argmax(-1)).float().cpu().numpy())
            cols[f"rank_gold_L{L}"].append((lp > lp.gather(-1, gold[:, None])).sum(-1).cpu().numpy())
            cols[f"dgold_L{L}"].append((base_lp.gather(-1, gold[:, None]) - lp.gather(-1, gold[:, None])).squeeze(-1).cpu().numpy())
            cols[f"kl_tau_L{L}"].append(kl_positions(tau_lp, lp).cpu().numpy())
            cols[f"d_L{L}"].append(kl_positions(base_lp, lp).cpu().numpy())
            del lg, lp
    out_cols = {k: np.concatenate(v) for k, v in cols.items()}
    out_meta = {k: np.concatenate(v) for k, v in meta.items()}
    for k, v in out_cols.items():
        assert np.isfinite(v).all(), f"non-finite in {k}"
    return out_cols, out_meta


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit-clusters", type=int, default=None, help="仅接线烟测")
    args = ap.parse_args(argv)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(__import__("atlas").MODEL, local_files_only=True)
    tok.pad_token = tok.pad_token or tok.eos_token
    forget_all = load_jsonl(FORGET)
    n_cl = len(forget_all) // 20
    perm = np.random.RandomState(SPLIT_SEED).permutation(n_cl).tolist()
    disc = sorted(perm[:N_DISC])
    if args.limit_clusters:
        disc = disc[:args.limit_clusters]
    recs = [r for i, r in enumerate(forget_all) if i // 20 in set(disc)]
    rng = np.random.default_rng(SPLIT_SEED)
    t0 = time.time()
    model = load_model(args.device, "eager")
    vclass = class_table(tok, model.config.vocab_size, args.device)
    cols, meta = run(model, tok, recs, args.device, vclass)
    cl = meta["cluster"]
    func = meta["gold_cls"] == 1
    rows = {}
    for L in LAYERS:
        agree = boot(cluster_medians(cols[f"agree_L{L}"], cl), rng)
        rank = boot(cluster_medians(cols[f"rank_gold_L{L}"], cl), rng)
        dgold = boot(cluster_medians(cols[f"dgold_L{L}"], cl), rng)
        kl = boot(cluster_medians(cols[f"kl_tau_L{L}"], cl), rng)
        disp = boot(cluster_medians(cols[f"d_L{L}"], cl), rng)
        keep_func = boot(cluster_medians(cols[f"agree_L{L}"], cl, func), rng)
        e1 = "KILL" if (agree["hi"] < AGREE_MIN or rank["lo"] > RANK_MAX) else (
            "PASS" if (agree["lo"] >= AGREE_MIN and rank["hi"] <= RANK_MAX) else "INCONCLUSIVE")
        e2 = "KILL" if dgold["hi"] < DGOLD_MIN else ("PASS" if dgold["lo"] >= DGOLD_MIN else "INCONCLUSIVE")
        e3 = "EQUIVALENT" if kl["hi"] < KL_EQ else ("DISTINCT" if kl["lo"] >= KL_EQ else "INCONCLUSIVE")
        rows[L] = {"agree": agree, "rank_gold_median": rank, "dgold": dgold, "keep_func": keep_func,
                   "kl_to_tau": kl, "displacement": disp,
                   "E1_readable": e1, "E2_shallow_has_fact": e2, "E3_vs_temperature": e3,
                   "decision": "PROCEED" if (e1 == "PASS" and e2 == "PASS") else (
                       "KILL" if "KILL" in (e1, e2) else "INCONCLUSIVE")}
    c7 = {"displacement": boot(cluster_medians(cols["c7_d"], cl), rng),
          "dgold": boot(cluster_medians(cols["c7_dgold"], cl), rng),
          "keep_func": boot(cluster_medians(cols["c7_keep"], cl, func), rng)}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {"claim_level": False, "candidate": "A05", "discovery_clusters": disc, "n_records": len(recs),
           "thresholds": {"agree_min": AGREE_MIN, "rank_max": RANK_MAX, "dgold_min": DGOLD_MIN, "kl_eq": KL_EQ},
           "layers": rows, "c7_equal_displacement_teacher": c7, "c7_tau": C7_TAU,
           "note": "dgold 正数＝遗忘方向；keep_func 越高＝可用性越好；displacement = KL(q^L‖q^0)。",
           "elapsed_sec": round(time.time() - t0, 1)}
    save_json(res, out / "a05_shallow_readout.json")
    print(f"[a05] {len(recs)} records, {time.time() - t0:.0f}s", flush=True)
    for L in LAYERS:
        r = rows[L]
        print(f"L={L:2d} agree={r['agree']['point']:.3f} rank_gold={r['rank_gold_median']['point']:.1f} "
              f"dgold={r['dgold']['point']:.3f} keep_func={r['keep_func']['point']:.3f} "
              f"disp={r['displacement']['point']:.3f} kl_tau={r['kl_to_tau']['point']:.3f} "
              f"E1={r['E1_readable']} E2={r['E2_shallow_has_fact']} E3={r['E3_vs_temperature']} -> {r['decision']}", flush=True)
    print(f"C7(τ'={C7_TAU:.4f}) disp={c7['displacement']['point']:.3f} dgold={c7['dgold']['point']:.3f} "
          f"keep_func={c7['keep_func']['point']:.3f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
