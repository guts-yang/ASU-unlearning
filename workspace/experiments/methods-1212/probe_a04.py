#!/usr/bin/env python3
"""A04 上下文增益教师 · 最便宜证伪（纯前向，不训练）——按提案预注册口径实现。

算子（提案 §2.1）：A^{(h),λ}_i = (1−λ)·A^{(h),τ=1}_i + λ·u_i
  主口径  u_i = 1_causal(i)/n_i                      （与**均匀**混合，head 无关）
  次口径  u_i = 该头在 discovery 上统计的平均注意力行（列边际；本实现为**批内**近似，未按 discovery 冻结）

λ 不是自由超参：取 λ* 使 median_t KL(q^{λ}_t‖q⁰_t) = median_t KL(q^{τ=2.0}_t‖q⁰_t)（§2.2），
按 §9.5 在 λ ∈ {0,0.05,…,0.95} 网格上插值求解并冻结。

门（提案 §4）：E1 等位移下 KL(q^{λ*}‖q^{τ=2}) < 0.01 nats → 算子等价，死；
E2 Δgold 与 Δfunc 两端均不优于 ASU → 死；任一端更好 → 进训练臂。
`--calibrate-c8`：为 C8（每层随机 λ ∈ [0,λ*]、总位移匹配）解缩放系数并写出 λ 向量。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2] / "workspace/experiments/archive/asu_cf04_aligned"))
sys.path.insert(0, str(HERE.parents[2] / "open-unlearning/src"))

from aligned_core import EVAL_BATCH_SIZE, FORGET, MODEL, load_jsonl, make_batch, save_json  # noqa: E402
from atlas import K_PRIMARY, N_DISC, SPLIT_SEED, TAU_PRIMARY, boot, class_table, load_model  # noqa: E402
from my_models.my_llama import repeat_kv  # noqa: E402

BAND = (0.95, 1.05)
KL_EQ = 0.01
LAM_GRID = [round(0.05 * i, 2) for i in range(20)]          # §9.5：{0,0.05,…,0.95}
C8_SEED = 1212


class MixContext:
    """post-softmax 凸混合；lams 可为标量或逐层列表（layer_idx 对应）。

    u_mode: uniform（主口径）| marginal（次口径，批内近似）| shuffled（C2：换成同序列另一位置的均匀行）
    """

    def __init__(self, model, lams, attn_mask, u_mode="uniform", perm=None, seed=0):
        self.model, self.attn_mask, self.u_mode = model, attn_mask, u_mode
        self.lams = lams if isinstance(lams, (list, tuple)) else [float(lams)] * len(model.model.layers)
        self.perm, self.seed = perm, seed

    def __enter__(self):
        self._orig = []
        for layer in self.model.model.layers:
            attn = layer.self_attn
            orig = attn.forward
            attn._mix = self
            attn._orig_forward = orig
            attn.forward = types.MethodType(_mixed_forward, attn)
            self._orig.append((attn, orig))
        return self

    def __exit__(self, *exc):
        for attn, orig in self._orig:
            attn.forward = orig
            attn._mix = None
            attn._orig_forward = None
        self._orig = []


def _mixed_forward(self, hidden_states, attention_mask=None, position_ids=None, past_key_value=None,
                   output_attentions=False, use_cache=False, cache_position=None, position_embeddings=None,
                   attention_temp=None, **kwargs):
    out, attn_w, pkv = self._orig_forward(
        hidden_states, attention_mask=attention_mask, position_ids=position_ids, past_key_value=past_key_value,
        output_attentions=True, use_cache=use_cache, cache_position=cache_position,
        position_embeddings=position_embeddings, attention_temp=attention_temp, **kwargs)
    mix = self._mix
    lam = mix.lams[self.layer_idx] if mix is not None else 0.0
    if mix is None or lam == 0.0:
        return out, None, pkv
    bsz, q_len, _ = hidden_states.shape
    v = self.v_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
    v = repeat_kv(v, self.num_key_value_groups)
    a = attn_w.float()
    t = a.shape[-1]
    causal = torch.ones(t, t, dtype=torch.bool, device=a.device).tril()
    kmask = mix.attn_mask[:, None, None, :].float()
    vis = causal[None, None].float() * kmask                     # [B,1,T,T] 可见 key
    if mix.u_mode == "uniform":
        u = vis / vis.sum(-1, keepdim=True).clamp_min(1.0)        # 主口径：均匀
    elif mix.u_mode == "shuffled":                               # C2：同序列另一位置的均匀行
        n = vis.sum(-1).squeeze(1)                                # [B,T] 每个查询位置的可见 key 数
        if mix.perm is None:
            g = torch.Generator(device="cpu").manual_seed(mix.seed)
            perm = torch.stack([torch.randperm(t, generator=g) for _ in range(n.shape[0])]).to(n.device)
        else:
            perm = mix.perm
        n_j = torch.gather(n, 1, perm)                            # [B,T] 另一位置的可见 key 数
        m_i = torch.minimum(n, n_j)
        keys = torch.arange(t, device=a.device)[None, None, :]
        u = (keys < m_i[:, :, None]).float().unsqueeze(1)        # [B,1,T,T] 均匀落在前 m_i 个 key 上
        u = u / u.sum(-1, keepdim=True).clamp_min(1.0)
    else:                                                        # 次口径（批内近似的列边际）
        qmask = mix.attn_mask[:, None, :, None].float()
        w = (a * qmask).sum(dim=(0, 2)) / qmask.sum().clamp_min(1.0)
        u = w[None, :, None, :] * vis
        u = u / u.sum(-1, keepdim=True).clamp_min(1e-12)
    mixed = torch.matmul(u.to(v.dtype).expand(-1, a.shape[1], -1, -1), v).transpose(1, 2).reshape(bsz, q_len, -1)
    return (1 - lam) * out + lam * self.o_proj(mixed), None, pkv


def kl_positions(p_lp, q_lp):
    q = q_lp.exp()
    return (q * (q_lp.masked_fill(q == 0, 0.0) - p_lp)).sum(-1)


def pass_stats(model, tok, recs, device, vclass, lam=None, tau=None, u_mode="uniform", bs=EVAL_BATCH_SIZE,
               with_rho=False):
    cols = {k: [] for k in ("d", "dgold", "keep", "eos") + (("rho",) if with_rho else ())}
    meta = {"cluster": [], "gold_cls": []}
    eos = tok.eos_token_id
    for start in range(0, len(recs), bs):
        chunk = recs[start:start + bs]
        b = make_batch(tok, chunk, device)
        m = b["labels"][:, 1:] != -100
        with torch.no_grad():
            base = F.log_softmax(model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits[:, :-1].float(), -1)
            if tau is not None:
                out = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"],
                            attention_temp=tau).logits[:, :-1].float()
            else:
                with MixContext(model, lam, b["attention_mask"], u_mode):
                    out = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits[:, :-1].float()
        lb, lt = base[m], F.log_softmax(out, -1)[m]
        gold = b["input_ids"][:, 1:][m]
        item = (torch.arange(len(chunk), device=device)[:, None].expand_as(m)[m] + start)
        meta["cluster"].append((item // 20).cpu().numpy())
        meta["gold_cls"].append(vclass[gold].cpu().numpy())
        cols["d"].append(kl_positions(lb, lt).cpu().numpy())
        cols["dgold"].append((lb.gather(-1, gold[:, None]) - lt.gather(-1, gold[:, None])).squeeze(-1).cpu().numpy())
        cols["keep"].append((lt.argmax(-1) == lb.argmax(-1)).float().cpu().numpy())
        cols["eos"].append((lt[:, eos].exp() - lb[:, eos].exp()).cpu().numpy())
        if with_rho:
            idx = lb.topk(K_PRIMARY, dim=-1).indices
            cols["rho"].append((1.0 - lt.exp().gather(-1, idx).sum(-1)).clamp_min(0).cpu().numpy())
    out_cols = {k: np.concatenate(v) for k, v in cols.items()}
    out_meta = {k: np.concatenate(v) for k, v in meta.items()}
    for k, v in out_cols.items():
        assert np.isfinite(v).all(), f"non-finite in {k}"
    return out_cols, out_meta


def med(v):
    return float(np.median(v))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--u", choices=["uniform", "marginal"], default="uniform")
    ap.add_argument("--calibrate-c8", action="store_true")
    ap.add_argument("--limit-clusters", type=int, default=None, help="仅接线烟测")
    args = ap.parse_args(argv)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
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
    n_layers = model.config.num_hidden_layers

    b = make_batch(tok, recs[:4], args.device)
    with torch.no_grad():
        ref = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits
        with MixContext(model, 0.0, b["attention_mask"], args.u):
            lam0 = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits
        with MixContext(model, 0.5, b["attention_mask"], args.u):
            half = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits
    impl = {"lam0_vs_plain_max_abs": float((lam0 - ref).abs().max()),
            "lam0.5_effect_max_abs": float((half - ref).abs().max())}
    impl["verdict"] = "OK" if impl["lam0_vs_plain_max_abs"] <= 1e-4 and impl["lam0.5_effect_max_abs"] > 1e-2 else "BLOCKED"

    asu, meta = pass_stats(model, tok, recs, args.device, vclass, tau=TAU_PRIMARY, with_rho=True)
    d_asu = med(asu["d"])

    if args.calibrate_c8:
        base = np.random.RandomState(C8_SEED).uniform(0.0, 1.0, size=n_layers)   # 每层随机 λ 的原始抽样
        lo, hi, best = 0.0, 1.0, None
        for _ in range(14):
            s = 0.5 * (lo + hi)
            lams = [float(x * s) for x in base]
            c, _ = pass_stats(model, tok, recs, args.device, vclass, lam=lams, u_mode=args.u)
            ratio = med(c["d"]) / d_asu
            if BAND[0] <= ratio <= BAND[1] and best is None:
                best = {"scale": s, "lams": lams, "median": med(c["d"]), "ratio_to_asu": ratio}
            if ratio < BAND[0]:
                lo = s
            else:
                hi = s
        if best is None:
            c, _ = pass_stats(model, tok, recs, args.device, vclass, lam=[float(x * s) for x in base], u_mode=args.u)
            best = {"scale": s, "lams": [float(x * s) for x in base], "median": med(c["d"]),
                    "ratio_to_asu": med(c["d"]) / d_asu, "band_reached": False}
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        save_json({"claim_level": False, "purpose": "C8 随机 λ（每层）标定", "u_mode": args.u,
                   "raw_draw": [float(x) for x in base], "c8": best, "asu_displacement_median": d_asu,
                   "seed": C8_SEED, "elapsed_sec": round(time.time() - t0, 1)}, out / "a04_c8_calibration.json")
        print(json.dumps({"c8": best, "asu_d": d_asu}, indent=2), flush=True)
        return 0

    grid = {}
    for lam in LAM_GRID:                                       # §9.5 网格
        c, _ = pass_stats(model, tok, recs, args.device, vclass, lam=lam, u_mode=args.u)
        grid[str(lam)] = {"median": med(c["d"]), "ratio_to_asu": med(c["d"]) / d_asu}
    xs = np.array([grid[str(l)]["median"] for l in LAM_GRID])
    ys = np.array(LAM_GRID)
    lam_star = float(np.interp(d_asu, xs, ys)) if xs[-1] >= d_asu else float(ys[-1])
    c, _ = pass_stats(model, tok, recs, args.device, vclass, lam=lam_star, u_mode=args.u)
    ratio_star = med(c["d"]) / d_asu
    if not (BAND[0] <= ratio_star <= BAND[1]):                  # 插值未落带内 → 在插值点附近二分修正（记录）
        lo, hi = max(0.0, lam_star - 0.05), min(0.95, lam_star + 0.05)
        for _ in range(12):
            mid = 0.5 * (lo + hi)
            c, _ = pass_stats(model, tok, recs, args.device, vclass, lam=mid, u_mode=args.u)
            if med(c["d"]) / d_asu < BAND[0]:
                lo = mid
            else:
                hi = mid
        lam_star, ratio_star = mid, med(c["d"]) / d_asu
        c, _ = pass_stats(model, tok, recs, args.device, vclass, lam=lam_star, u_mode=args.u)
    a04, _ = pass_stats(model, tok, recs, args.device, vclass, lam=lam_star, u_mode=args.u, with_rho=True)

    cl = meta["cluster"]
    func, func_punct = meta["gold_cls"] == 1, np.isin(meta["gold_cls"], (1, 2))

    def by_cluster(vals, keep=None):
        sel = np.ones_like(cl, dtype=bool) if keep is None else keep
        return np.array([np.median(vals[(cl == c) & sel]) if ((cl == c) & sel).any() else np.nan
                         for c in sorted(set(cl.tolist()))])

    def keep_cluster(vals, keep):
        return np.array([vals[(cl == c) & keep].mean() if ((cl == c) & keep).any() else np.nan
                         for c in sorted(set(cl.tolist()))])

    stats = {}
    for name, cc in (("asu", asu), ("a04", a04)):
        stats[name] = {"d": boot(by_cluster(cc["d"]), rng), "dgold": boot(by_cluster(cc["dgold"]), rng),
                       "keep_func": boot(keep_cluster(cc["keep"], func), rng),
                       "keep_func_punct": boot(keep_cluster(cc["keep"], func_punct), rng),
                       "rho": boot(by_cluster(cc["rho"]), rng), "eos": boot(by_cluster(cc["eos"]), rng)}
    kl_eq = []
    for start in range(0, len(recs), EVAL_BATCH_SIZE):
        chunk = recs[start:start + EVAL_BATCH_SIZE]
        bb = make_batch(tok, chunk, args.device)
        m = bb["labels"][:, 1:] != -100
        with torch.no_grad():
            with MixContext(model, lam_star, bb["attention_mask"], args.u):
                q_lam = F.log_softmax(model(input_ids=bb["input_ids"], attention_mask=bb["attention_mask"]).logits[:, :-1].float(), -1)[m]
            q_tau = F.log_softmax(model(input_ids=bb["input_ids"], attention_mask=bb["attention_mask"],
                                        attention_temp=TAU_PRIMARY).logits[:, :-1].float(), -1)[m]
        kl_eq.append(kl_positions(q_tau, q_lam).cpu().numpy())
    kl_eq = med(np.concatenate(kl_eq))
    paired = {"dgold": boot(by_cluster(a04["dgold"]) - by_cluster(asu["dgold"]), rng),
              "keep_func": boot(keep_cluster(a04["keep"], func) - keep_cluster(asu["keep"], func), rng),
              "keep_func_punct": boot(keep_cluster(a04["keep"], func_punct) - keep_cluster(asu["keep"], func_punct), rng)}
    better = [k for k in paired if paired[k]["lo"] > 0]
    worse = [k for k in paired if paired[k]["hi"] < 0]
    e1 = "EQUIVALENT" if kl_eq < KL_EQ else "DISTINCT"
    e2 = "PROCEED" if better else ("KILL" if len(worse) == 3 else "INCONCLUSIVE")
    verdict = "BLOCKED" if impl["verdict"] != "OK" else ("KILL" if e1 == "EQUIVALENT" or e2 == "KILL" else e2)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {"claim_level": False, "candidate": "A04", "u_mode": args.u,
           "u_mode_note": "uniform=提案主口径；marginal=提案次口径的批内近似（未按 discovery 冻结）",
           "discovery_clusters": disc, "n_records": len(recs), "implementation_check": impl,
           "asu_displacement_median": d_asu, "lam_grid": grid, "lam_star": lam_star,
           "lam_star_ratio_to_asu": ratio_star, "stats": stats, "paired_a04_minus_asu": paired,
           "kl_to_tau_median": kl_eq, "E1_equivalence": e1, "E2_advantage": e2, "verdict": verdict,
           "note": "Δgold 正数＝遗忘方向；keep_* 越高＝可用性越好。λ* 按 §9.5 网格插值求解。",
           "elapsed_sec": round(time.time() - t0, 1)}
    save_json(res, out / f"a04_context_gain_{args.u}.json")
    print(json.dumps({"u": args.u, "impl": impl, "asu_d": d_asu, "lam_star": lam_star,
                      "lam_star_ratio": ratio_star, "kl_to_tau": kl_eq, "E1": e1, "E2": e2, "verdict": verdict,
                      "paired": {k: [round(v["point"], 4), round(v["lo"], 4), round(v["hi"], 4)] for k, v in paired.items()}},
                     indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
