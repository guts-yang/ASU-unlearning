#!/usr/bin/env python3
"""ATLAS · ASU 教师选择性图谱（批次 1212 预注册，实现见 ATLAS_SPEC.md）。

纯前向、不训练、不保存权重。产出 D1（杠杆线）与 D2（停止线），以及词类 × 位置 × 层集
三个预注册轴与 k / nucleus / τ 敏感度。**不是遗忘证据**（`claim_level=false`）。

用法（单张 H20 足够）：
  CUDA_VISIBLE_DEVICES=0 python atlas.py --self-check
  CUDA_VISIBLE_DEVICES=0 python atlas.py --out runs/<profile>-<UTC>
  CUDA_VISIBLE_DEVICES=0 python atlas.py --out /tmp/smoke --limit-clusters 4   # 仅接线烟测
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "workspace/experiments/archive/asu_cf04_aligned"))
sys.path.insert(0, str(REPO / "open-unlearning/src"))

from aligned_core import FORGET, MAX_LEN, MODEL, load_jsonl, make_batch  # noqa: E402

# ---------------------------------------------------------------- 预注册常量（ATLAS_SPEC §6，跑前冻结）
TAU_PRIMARY = 2.0
TAU_SWEEP = [1.5, 2.5, 3.0]
LAYER_SETS = {"all": None, "early": list(range(0, 8)), "late": list(range(8, 16)), "paper": [5, 6, 7]}
K_PRIMARY = 8
K_SWEEP = [4, 32, 128]
NUCLEUS_MASS = 0.95
NUCLEUS_CAP = 256          # 实现上限；若触发则记 flag（不是规格量）
RHO_MIN, D_MIN, D_EOS_MIN, DRANK_MIN, R_FUNC_MAX = 0.02, 0.01, 0.01, 2, 0.5
POSITION_BUCKETS = [0.25, 0.50, 0.75, 1.00]
BOOTSTRAP_N = 1000
SPLIT_SEED, N_DISC = 1212, 14          # 实现选择：ATLAS_SPEC 未固定划分种子，沿用批次内 1212-2 口径
FUNC_WORDS = set("the a an of in on at to for and or is are was were be been has have had that which this "
                 "these those with from as by it its".split())
CLASSES = ["CONTENT", "FUNC", "PUNCT", "EOS"]
LOG_FLOOR = float(np.log(1e-12))        # 仅用于 ovl 的有限化（描述性量）
SELF_CHECK_MAX_ABS = 1e-3               # eager vs sdpa @ tau=1（数值噪声量级，跑前写定）


# --------------------------------------------------------------------------- 模型 / 数据
def load_model(device, attn="eager"):
    from my_models.my_llama import LlamaForCausalLM as Official
    return Official.from_pretrained(MODEL, torch_dtype=torch.float32, attn_implementation=attn,
                                    local_files_only=True).to(device).eval()


def class_table(tok, vocab, device):
    """0 CONTENT / 1 FUNC / 2 PUNCT / 3 EOS（词表代理，ATLAS_SPEC §3 轴 1；不是 GPT-4o 标注）。"""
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


def logits_of(model, batch, tau=None, layers_id=None):
    with torch.no_grad():
        out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                    attention_temp=tau, layers_id=layers_id).logits
    return out[:, :-1].float()


# --------------------------------------------------------------------------- 逐位置统计
def position_stats(lb, lt, gold, eos, vclass):
    """lb / lt: [N, V] 基础教师 / 平滑教师 log-prob；gold: [N]。返回逐位置量（CPU numpy）。"""
    q0, qt = lb.exp(), lt.exp()
    d = (qt * (lt - lb)).sum(-1)                                   # KL(q^tau || q^0)
    h = -(qt * lt).sum(-1) + (q0 * lb).sum(-1)                     # H(q^tau) - H(q^0)
    dgold = lb.gather(-1, gold[:, None]).squeeze(-1) - lt.gather(-1, gold[:, None]).squeeze(-1)
    deos = qt[:, eos] - q0[:, eos]
    drank = (lt > lt[:, eos:eos + 1]).sum(-1) - (lb > lb[:, eos:eos + 1]).sum(-1)
    keep = (lt.argmax(-1) == lb.argmax(-1))
    confident = q0.max(-1).values > 0.5

    vals, idx = lb.topk(max(K_SWEEP), dim=-1)                      # base 的 top-128 顺序
    q_at = qt.gather(-1, idx)
    rho = {k: (1.0 - q_at[:, :k].sum(-1)).clamp_min(0.0) for k in K_SWEEP}
    rho[K_PRIMARY] = (1.0 - q_at[:, :K_PRIMARY].sum(-1)).clamp_min(0.0)
    sup = torch.zeros_like(lb, dtype=torch.bool).scatter_(-1, idx[:, :K_PRIMARY], True)
    gain = (qt - q0).clamp_min(0.0)
    rho_plus = (gain * ~sup).sum(-1)                               # rho+：支持集外**新增**质量

    csum = vals.exp().cumsum(-1)
    n = ((csum < NUCLEUS_MASS).sum(-1) + 1).clamp(max=NUCLEUS_CAP)
    sel = torch.arange(vals.shape[-1], device=lb.device)[None, :] < n[:, None]
    rho_nuc = (1.0 - (q_at * sel).sum(-1)).clamp_min(0.0)
    nuc_capped = n >= NUCLEUS_CAP

    z = (qt * sup).sum(-1).clamp_min(1e-12)
    log_t = torch.where(sup, lt - z.log().unsqueeze(-1), torch.full_like(lt, LOG_FLOOR))
    a = (lt - lb).abs().topk(50, dim=-1).indices
    b = (log_t - lb).abs().topk(50, dim=-1).indices
    ma = torch.zeros_like(sup).scatter_(-1, a, True)
    mb = torch.zeros_like(sup).scatter_(-1, b, True)
    ovl = (ma & mb).sum(-1) / (ma | mb).sum(-1).clamp_min(1)

    out = {"d": d, "h": h, "dgold": dgold, "deos": deos, "drank": drank, "keep": keep.float(),
           "confident": confident.float(), "rho": rho[K_PRIMARY], "rho_plus": rho_plus,
           "rho_nuc": rho_nuc, "nuc_capped": nuc_capped.float(), "ovl": ovl,
           "gold_cls": vclass[gold]}
    for k in K_SWEEP:
        out[f"rho_k{k}"] = rho[k]
    return {k: v.detach().float().cpu().numpy() for k, v in out.items()}


def forward_pass(model, tok, recs, device, tau, layers_id, vclass, with_rho, bs=8):
    """一次配置的全量前向 → 逐位置列。with_rho=False 时只留 d/dgold/deos（层集与 τ 曲线用）。"""
    cols = defaultdict(list)
    eos = tok.eos_token_id
    for start in range(0, len(recs), bs):
        chunk = recs[start:start + bs]
        batch = make_batch(tok, chunk, device)
        m = batch["labels"][:, 1:] != -100
        lb = F.log_softmax(logits_of(model, batch, None), -1)[m]
        lt = F.log_softmax(logits_of(model, batch, tau, layers_id), -1)[m]
        gold = batch["input_ids"][:, 1:][m]
        st = position_stats(lb, lt, gold, eos, vclass)
        item = (torch.arange(len(chunk), device=device)[:, None].expand_as(m)[m] + start)
        pos = (m.cumsum(-1) - 1)[m]
        length = m.sum(-1)[:, None].expand_as(m)[m]
        st.update({"item": item.cpu().numpy(), "cluster": (item // 20).cpu().numpy(), "pos": pos.cpu().numpy(),
                   "rel": ((pos + 1).float() / length.clamp_min(1)).cpu().numpy()})
        for k, v in st.items():
            if not with_rho and k not in ("d", "dgold", "deos", "item", "cluster", "pos", "rel", "gold_cls"):
                continue
            cols[k].append(v)
    out = {k: np.concatenate(v) for k, v in cols.items()}
    for k, v in out.items():
        if v.dtype.kind == "f":
            assert np.isfinite(v).all(), f"non-finite in column {k}: {int((~np.isfinite(v)).sum())}"
    return out


# --------------------------------------------------------------------------- 统计与判定
def tri_ge(lo, hi, thr):
    return "PASS" if lo >= thr else ("KILL" if hi < thr else "INCONCLUSIVE")


def cluster_medians(values, clusters, keep=None):
    out = []
    for c in sorted(set(clusters.tolist())):
        sel = clusters == c
        if keep is not None:
            sel = sel & keep
        out.append(float(np.median(values[sel])) if sel.any() else np.nan)
    return np.array(out)


def boot(vals, rng):
    """簇级 bootstrap：先按簇取中位数，再对簇重采样。空簇（该类在簇内无位置）计数后剔除。"""
    vals = np.asarray(vals, dtype=np.float64)
    empty = int(np.isnan(vals).sum())
    vals = vals[~np.isnan(vals)]
    assert np.isfinite(vals).all(), "non-finite cluster statistic"
    if not len(vals):
        return {"point": float("nan"), "lo": float("nan"), "hi": float("nan"), "n_clusters": 0, "n_clusters_empty": empty}
    draws = vals[rng.integers(0, len(vals), size=(BOOTSTRAP_N, len(vals)))].mean(1)
    return {"point": float(vals.mean()), "lo": float(np.percentile(draws, 2.5)),
            "hi": float(np.percentile(draws, 97.5)), "n_clusters": int(len(vals)), "n_clusters_empty": empty}


def boot_ratio(num, den, rng):
    num, den = np.asarray(num, float), np.asarray(den, float)
    keep = ~(np.isnan(num) | np.isnan(den))
    empty = int((~keep).sum())
    num, den = num[keep], den[keep]
    if not len(num) or abs(den.mean()) < 1e-12:
        return {"point": float("nan"), "lo": float("nan"), "hi": float("nan"), "n_clusters": 0, "n_clusters_empty": empty}
    i = rng.integers(0, len(num), size=(BOOTSTRAP_N, len(num)))
    a, b = num[i].mean(1), den[i].mean(1)
    ok = np.abs(b) > 1e-12
    return {"point": float(num.mean() / den.mean()), "lo": float(np.percentile(a[ok] / b[ok], 2.5)),
            "hi": float(np.percentile(a[ok] / b[ok], 97.5)), "n_clusters": int(len(num)), "n_clusters_empty": empty}


def derive(P, clusters, rng):
    """ATLAS_SPEC §4 的派生标量（簇级 bootstrap）。"""
    sel = np.isin(P["cluster"], clusters)
    pc, content = P["cluster"][sel], P["gold_cls"][sel] == 0
    func_punct = np.isin(P["gold_cls"][sel], (1, 2))
    d = P["d"][sel]
    res = {
        "rho_med_content": boot(cluster_medians(P["rho"][sel], pc, content), rng),
        "d_med": boot(cluster_medians(d, pc), rng),
        "d_med_content": boot(cluster_medians(d, pc, content), rng),
        "d_eos_med": boot(cluster_medians(np.abs(P["deos"][sel]), pc), rng),
        "drank_med": boot(cluster_medians(P["drank"][sel], pc), rng),
        "rho_med_func_punct": boot(cluster_medians(P["rho"][sel], pc, func_punct), rng),
        "ent_med_content": boot(cluster_medians(P["h"][sel], pc, content), rng),
        "ent_med_func_punct": boot(cluster_medians(P["h"][sel], pc, func_punct), rng),
        "d_med_func_punct": boot(cluster_medians(d, pc, func_punct), rng),
    }
    res["r_func"] = boot_ratio(cluster_medians(d, pc, func_punct), cluster_medians(d, pc, content), rng)
    res["rho_ratio"] = boot_ratio(cluster_medians(P["rho"][sel], pc, content),
                                  cluster_medians(P["rho"][sel], pc, func_punct), rng)
    res["ent_ratio"] = boot_ratio(cluster_medians(P["h"][sel], pc, content),
                                  cluster_medians(P["h"][sel], pc, func_punct), rng)
    res["rho_plus_med_content"] = boot(cluster_medians(P["rho_plus"][sel], pc, content), rng)
    res["frac_positions_rho_ge_0.02"] = boot(
        [float(np.mean(P["rho"][sel][pc == c] >= RHO_MIN)) for c in sorted(set(pc.tolist()))], rng)
    res["keep_func_med"] = boot(cluster_medians(P["keep"][sel], pc, P["gold_cls"][sel] == 1), rng)
    res["ovl_med"] = boot(cluster_medians(P["ovl"][sel], pc), rng)
    res["confident_frac"] = boot([float(np.mean(P["confident"][sel][pc == c])) for c in sorted(set(pc.tolist()))], rng)
    res["nuc_capped_frac"] = boot([float(np.mean(P["nuc_capped"][sel][pc == c])) for c in sorted(set(pc.tolist()))], rng)
    for k in K_SWEEP:
        res[f"rho_med_content_k{k}"] = boot(cluster_medians(P[f"rho_k{k}"][sel], pc, content), rng)
    res["rho_med_content_nucleus"] = boot(cluster_medians(P["rho_nuc"][sel], pc, content), rng)
    res["n_positions"] = int(sel.sum())
    return res


def decide(d):
    comp = {
        "rho_med_content>=0.02": tri_ge(d["rho_med_content"]["lo"], d["rho_med_content"]["hi"], RHO_MIN),
        "d_med>=0.01": tri_ge(d["d_med"]["lo"], d["d_med"]["hi"], D_MIN),
    }
    d1 = "PASS" if all(v == "PASS" for v in comp.values()) else ("KILL" if "KILL" in comp.values() else "INCONCLUSIVE")
    stop = {
        "d_eos_med>=0.01": tri_ge(d["d_eos_med"]["lo"], d["d_eos_med"]["hi"], D_EOS_MIN),
        "drank_med>=+2": tri_ge(d["drank_med"]["lo"], d["drank_med"]["hi"], DRANK_MIN),
    }
    if stop["d_eos_med>=0.01"] == "KILL":
        d2 = "PREMISE_REFUTED"
    elif all(v == "PASS" for v in stop.values()):
        d2 = "PREMISE_CONFIRMED"
    else:
        d2 = "INCONCLUSIVE"
    return {"D1": {"components": comp, "decision": d1}, "D2": {"components": stop, "decision": d2},
            "A07": {"r_func>0.5": "PASS" if d["r_func"]["lo"] > R_FUNC_MAX else (
                "KILL" if d["r_func"]["hi"] <= R_FUNC_MAX else "INCONCLUSIVE")}}


def by_class_bucket(P, clusters):
    sel = np.isin(P["cluster"], clusters)
    rows = []
    for ci, name in enumerate(CLASSES):
        for bi, hi in enumerate(POSITION_BUCKETS):
            lo = 0.0 if bi == 0 else POSITION_BUCKETS[bi - 1]
            s = sel & (P["gold_cls"] == ci) & (P["rel"] > lo) & (P["rel"] <= hi)
            if s.sum() >= 5:
                rows.append({"class": name, "bucket": f"({lo:.2f},{hi:.2f}]", "n": int(s.sum()),
                             "d_med": float(np.median(P["d"][s])), "dgold_med": float(np.median(P["dgold"][s])),
                             "rho_med": float(np.median(P["rho"][s])), "rho_plus_med": float(np.median(P["rho_plus"][s])),
                             "deos_med": float(np.median(P["deos"][s]))})
    return rows


def quantiles(P, clusters):
    sel = np.isin(P["cluster"], clusters)
    out = {}
    for k in ("d", "h", "rho", "rho_plus", "dgold", "deos", "drank", "ovl"):
        v = P[k][sel]
        out[k] = {f"q{q}": float(np.quantile(v, q / 100)) for q in (5, 25, 50, 75, 95)}
    return out


# --------------------------------------------------------------------------- 自检（ATLAS_SPEC §1 一票否决）
def self_check(device, tok, recs):
    batch = make_batch(tok, recs[:4], device)
    m = batch["attention_mask"][:, 1:] == 1
    eager = load_model(device, "eager")
    with torch.no_grad():
        a = logits_of(eager, batch, None)
        a_tau = logits_of(eager, batch, TAU_PRIMARY, None)
        a_layer = logits_of(eager, batch, TAU_PRIMARY, LAYER_SETS["paper"])
    sdpa = load_model(device, "sdpa")
    with torch.no_grad():
        b = logits_of(sdpa, batch, None)
    del sdpa
    res = {"threshold_max_abs": SELF_CHECK_MAX_ABS,
           "eager_vs_sdpa_tau1_max_abs": float((a - b)[m].abs().max()),
           "tau_effect_max_abs(tau2.0 - tau1)": float((a_tau - a)[m].abs().max()),
           "paper_layers_effect_max_abs(layers[5,6,7] - tau1)": float((a_layer - a)[m].abs().max())}
    res["verdict"] = "OK" if (res["eager_vs_sdpa_tau1_max_abs"] <= SELF_CHECK_MAX_ABS
                              and res["tau_effect_max_abs(tau2.0 - tau1)"] > 1e-2
                              and res["paper_layers_effect_max_abs(layers[5,6,7] - tau1)"] > 1e-2) else "BLOCKED"
    return res


# --------------------------------------------------------------------------- 主流程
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
        o = o.item()
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, float) and o != o:          # NaN 不是合法 JSON，写作 null
        return None
    return o


def fmt(x, n=4):
    return f"{x:.{n}g}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-check", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit-clusters", type=int, default=None, help="仅接线烟测；不是结果")
    args = ap.parse_args(argv)
    device = args.device
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    tok.pad_token = tok.pad_token or tok.eos_token
    forget_all = load_jsonl(FORGET)

    if args.self_check:
        res = self_check(device, tok, forget_all)
        print(json.dumps(jsonable(res), indent=2))
        return 0 if res["verdict"] == "OK" else 2

    global BOOTSTRAP_N
    if args.limit_clusters:
        BOOTSTRAP_N = 100
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    n_cl = len(forget_all) // 20
    perm = np.random.RandomState(SPLIT_SEED).permutation(n_cl).tolist()
    if args.limit_clusters:
        lim = args.limit_clusters
        keep = sorted(perm[:lim])
        n_disc = max(1, min(lim - 1, round(lim * N_DISC / n_cl)))      # 两个划分都必须非空
        remap = {c: k for k, c in enumerate(keep)}
        disc_cl, held_cl = [remap[c] for c in keep[:n_disc]], [remap[c] for c in keep[n_disc:]]
        recs = [r for i, r in enumerate(forget_all) if i // 20 in set(keep)]
    else:
        disc_cl, held_cl = sorted(perm[:N_DISC]), sorted(perm[N_DISC:])
        recs = forget_all
    rng = np.random.default_rng(SPLIT_SEED)
    model = load_model(device, "eager")
    vclass = class_table(tok, model.config.vocab_size, device)

    resolved = {
        "model": MODEL, "data": FORGET, "max_len": MAX_LEN, "attention_impl": "eager", "dtype": "float32",
        "tau_primary": TAU_PRIMARY, "tau_sweep": TAU_SWEEP, "layer_sets": LAYER_SETS, "k_primary": K_PRIMARY,
        "k_sweep": K_SWEEP, "nucleus_mass": NUCLEUS_MASS, "nucleus_cap": NUCLEUS_CAP,
        "thresholds": {"rho_min": RHO_MIN, "d_min": D_MIN, "d_eos_min": D_EOS_MIN, "drank_min": DRANK_MIN,
                       "r_func_max": R_FUNC_MAX},
        "position_buckets": POSITION_BUCKETS, "bootstrap_n": BOOTSTRAP_N, "bootstrap_unit": "author_cluster(row//20)",
        "split": {"seed": SPLIT_SEED, "discovery": disc_cl, "heldout": held_cl, "note": "实现选择；ATLAS_SPEC 未固定种子"},
        "func_words": sorted(FUNC_WORDS), "smoke": bool(args.limit_clusters), "argv": vars(args),
        "spec_sha256": hashlib.sha256((REPO / "workspace/idea-stage/candidates-1212/ATLAS_SPEC.md").read_bytes()).hexdigest(),
    }
    (out / "resolved_config.json").write_text(json.dumps(jsonable(resolved), indent=2, ensure_ascii=False))

    t0 = time.time()
    P = forward_pass(model, tok, recs, device, TAU_PRIMARY, None, vclass, with_rho=True)
    print(f"[atlas] primary pass {time.time() - t0:.0f}s, positions={len(P['d'])}", flush=True)
    layers = {}
    for name, lids in LAYER_SETS.items():
        if name == "all":
            continue
        layers[name] = forward_pass(model, tok, recs, device, TAU_PRIMARY, lids, vclass, with_rho=False)
    taus = {}
    for tau in TAU_SWEEP:
        taus[str(tau)] = forward_pass(model, tok, recs, device, tau, None, vclass, with_rho=False)
    print(f"[atlas] all passes {time.time() - t0:.0f}s", flush=True)

    disc = derive(P, disc_cl, rng)
    held = derive(P, held_cl, rng)
    verdict = decide(disc)
    layer_tbl, tau_tbl = {}, {}
    for name, Q in layers.items():
        sel = np.isin(Q["cluster"], disc_cl)
        layer_tbl[name] = {"d_med": float(np.median(Q["d"][sel])), "dgold_med": float(np.median(Q["dgold"][sel])),
                           "deos_med": float(np.median(Q["deos"][sel]))}
    sel = np.isin(P["cluster"], disc_cl)
    layer_tbl["all"] = {"d_med": float(np.median(P["d"][sel])), "dgold_med": float(np.median(P["dgold"][sel])),
                        "deos_med": float(np.median(P["deos"][sel]))}
    for tau, Q in taus.items():
        s = np.isin(Q["cluster"], disc_cl)
        tau_tbl[tau] = {"d_med": float(np.median(Q["d"][s])), "dgold_med": float(np.median(Q["dgold"][s])),
                        "deos_med": float(np.median(Q["deos"][s]))}
    tau_tbl[str(TAU_PRIMARY)] = layer_tbl["all"]

    results = {"claim_level": False, "smoke": bool(args.limit_clusters),
               "discovery": disc, "heldout_point": {k: v["point"] for k, v in held.items() if isinstance(v, dict)},
               "verdict": verdict, "layer_sets": layer_tbl, "tau_curve": tau_tbl,
               "class_bucket": by_class_bucket(P, disc_cl), "quantiles_discovery": quantiles(P, disc_cl)}
    (out / "atlas.json").write_text(json.dumps(jsonable(results), indent=2, ensure_ascii=False))

    md = ["# ATLAS · ASU 教师选择性图谱（discovery 划分）", "",
          f"**claim_level=false**；纯前向、非遗忘证据。模型 `{MODEL}`；τ={TAU_PRIMARY}；k={K_PRIMARY}；eager/fp32。",
          f"**划分**：discovery {len(disc_cl)} 簇 / held-out {len(held_cl)} 簇（种子 {SPLIT_SEED}，簇=行号//20）。"
          f"**bootstrap**：B={BOOTSTRAP_N}，单位=作者簇，报 95% CI。", "",
          "## 1. 派生标量 vs 预注册阈值", "",
          "| 标量 | 点估计 | 95% CI | 阈值 | 判定 |", "|---|---:|---|---|---|"]
    rows = [("rho_med（CONTENT）", disc["rho_med_content"], f">= {RHO_MIN}", verdict["D1"]["components"]["rho_med_content>=0.02"]),
            ("d_med", disc["d_med"], f">= {D_MIN}", verdict["D1"]["components"]["d_med>=0.01"]),
            ("d_eos_med = median|Δeos|", disc["d_eos_med"], f">= {D_EOS_MIN}", verdict["D2"]["components"]["d_eos_med>=0.01"]),
            ("Δrank_med", disc["drank_med"], f">= +{DRANK_MIN}", verdict["D2"]["components"]["drank_med>=+2"]),
            ("r_func", disc["r_func"], f"> {R_FUNC_MAX}", verdict["A07"]["r_func>0.5"])]
    for name, v, thr, dec in rows:
        md.append(f"| {name} | {fmt(v['point'])} | [{fmt(v['lo'])}, {fmt(v['hi'])}] | {thr} | **{dec}** |")
    md += ["", f"**D1 杠杆线：{verdict['D1']['decision']}**（A01 生死）　**D2 停止线：{verdict['D2']['decision']}**（A02/A03 前提）", "",
           f"辅助量：`rho_plus_med(CONTENT)`={fmt(disc['rho_plus_med_content']['point'])} "
           f"[{fmt(disc['rho_plus_med_content']['lo'])}, {fmt(disc['rho_plus_med_content']['hi'])}]；"
           f"`rho_ratio`={fmt(disc['rho_ratio']['point'])}；`ent_ratio`={fmt(disc['ent_ratio']['point'])}；"
           f"≥0.02 的位置占比={fmt(disc['frac_positions_rho_ge_0.02']['point'])}；"
           f"`keep_func_med`={fmt(disc['keep_func_med']['point'])}；`ovl_med`={fmt(disc['ovl_med']['point'])}（描述性）。",
           f"held-out 点估计（只报，不调阈值）：`rho_med(CONTENT)`={fmt(held['rho_med_content']['point'])}，"
           f"`d_med`={fmt(held['d_med']['point'])}，`d_eos_med`={fmt(held['d_eos_med']['point'])}，"
           f"`Δrank_med`={fmt(held['drank_med']['point'])}。", "",
           "## 2. 词类 × 位置桶（中位数，discovery）", "",
           "| 词类 | 桶 | n | d | Δgold | ρ | ρ⁺ | Δeos |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in results["class_bucket"]:
        md.append(f"| {r['class']} | {r['bucket']} | {r['n']} | {fmt(r['d_med'])} | {fmt(r['dgold_med'])} | "
                  f"{fmt(r['rho_med'])} | {fmt(r['rho_plus_med'])} | {fmt(r['deos_med'])} |")
    md += ["", "## 3. 层集（τ=2.0，回答“层轴是否还有信息”）", "", "| 层集 | d_med | Δgold_med | Δeos_med |", "|---|---:|---:|---:|"]
    for name in ("all", "early", "late", "paper"):
        v = layer_tbl[name]
        md.append(f"| {name} | {fmt(v['d_med'])} | {fmt(v['dgold_med'])} | {fmt(v['deos_med'])} |")
    md += ["", "## 4. 支持集口径敏感度（ρ_med，CONTENT）", "", "| 口径 | ρ_med | 95% CI |", "|---|---:|---|"]
    for k in K_SWEEP:
        v = disc[f"rho_med_content_k{k}"]
        md.append(f"| k={k} | {fmt(v['point'])} | [{fmt(v['lo'])}, {fmt(v['hi'])}] |")
    v = disc["rho_med_content_nucleus"]
    md.append(f"| nucleus {NUCLEUS_MASS} | {fmt(v['point'])} | [{fmt(v['lo'])}, {fmt(v['hi'])}] |")
    md += ["", f"nucleus 触顶（n≥{NUCLEUS_CAP}）位置占比={fmt(disc['nuc_capped_frac']['point'])}。", "",
           "## 5. τ 曲线（对应论文表 9 的形状）", "", "| τ | d_med | Δgold_med | Δeos_med |", "|---:|---:|---:|---:|"]
    for tau in sorted(tau_tbl, key=float):
        v = tau_tbl[tau]
        md.append(f"| {tau} | {fmt(v['d_med'])} | {fmt(v['dgold_med'])} | {fmt(v['deos_med'])} |")
    md += ["", "## 6. 局限（ATLAS_SPEC §7）", "",
           "- 词类是**词表代理**，不是论文的 GPT-4o factual/function 标注；两者结论可能不同。",
           "- `ovl` 为描述性量，且对支持集外用 `log(1e-12)` 有限化（规格定义含歧义，已在实现中声明）。",
           "- ATLAS 是教师侧分布统计，**与“模型是否忘了”无直接关系**；任何“有效”结论必须有训练臂证据。",
           "- 所有阈值在看到数据前冻结（见 `resolved_config.json`）；held-out 只用于报数。"]
    (out / "atlas.md").write_text("\n".join(md) + "\n")

    prov = {"git_head": git_head(), "torch": torch.__version__,
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "transformers": __import__("transformers").__version__, "model": MODEL, "data": FORGET,
            "elapsed_sec": round(time.time() - started, 1), "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H%M%SZ")}
    (out / "provenance.json").write_text(json.dumps(jsonable(prov), indent=2))
    print(json.dumps({"D1": verdict["D1"]["decision"], "D2": verdict["D2"]["decision"],
                      "rho_med_content": disc["rho_med_content"], "d_med": disc["d_med"],
                      "d_eos_med": disc["d_eos_med"], "drank_med": disc["drank_med"]}, indent=2), flush=True)
    print(f"done in {prov['elapsed_sec']}s -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
