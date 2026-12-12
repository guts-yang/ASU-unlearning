#!/usr/bin/env python3
"""Part A of PROBE_SPEC.md: read-only autopsy of the 21 existing 1212-2 students (no training, nothing written to them).

  A1 weight-displacement energy by module family (C02)
  A2 hidden-state fidelity cos(h_S-h_0, h_T-h_0) per layer (C03)
  A3 routing drift KL(A0||A_S) on prompt keys + attention entropy shift (C04)

python autopsy.py --out RUNROOT [--arms asu_c retain_only ...] [--seeds 1001] [--n 64]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "workspace/experiments/methods-1212-2"))

import edgeattn  # noqa: E402
import teachers  # noqa: E402
import probe  # noqa: E402

TRAIN_ROOT = Path("/jizhicfs/chenyliao/runs/methods-1212-2/train-r20261212T040442Z/runs")
SPEC = REPO / "workspace/idea-stage/candidates-1212-3/PROBE_SPEC.md"
ARMS = ["asu_c", "asu_2.0", "asu_mv_c", "vat_c", "retain_only", "matched_retain_c", "wrong_cluster_c"]
SEEDS = [1001, 1002, 1003]
TAU_OF = {"asu_2.0": 2.0}
RHO_HI, RHO_LO, FID_MARGIN, FID_ABS, DRIFT_EPS = 2.0, 0.5, 0.05, 0.3, 0.002
GROUPS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "embed", "lm_head", "norm"]


def group_of(name):
    if "embed_tokens" in name:
        return "embed"
    if "lm_head" in name:
        return "lm_head"
    for g in GROUPS[:7]:
        if g in name:
            return g
    return "norm" if "norm" in name else "other"


# ----------------------------------------------------------------------------------------------- A1
def a1_energy(base_sd, path, device):
    from safetensors.torch import load_file
    sd = load_file(str(path), device=device)
    en = {g: 0.0 for g in GROUPS + ["other"]}
    qk_layer = {}
    for k, w in sd.items():
        if k not in base_sd:
            en["other"] += 0.0
            continue
        e = float(((w.float() - base_sd[k]) ** 2).sum())
        g = group_of(k)
        en[g] += e
        m = re.search(r"layers\.(\d+)\.self_attn\.(q|k)_proj", k)
        if m:
            qk_layer[int(m.group(1))] = qk_layer.get(int(m.group(1)), 0.0) + e
    tot = sum(en.values())
    return {"energy": en, "total": tot, "qk_by_layer": qk_layer}


# ----------------------------------------------------------------------------------------------- data
def make_sets(tok, n, device):
    forget = probe.load_jsonl(probe.FORGET)
    disc_cl, held_cl = probe.split_clusters(len(forget) // 20)
    drecs, dcl = probe.records_of(forget, disc_cl)
    hrecs, hcl = probe.records_of(forget, held_cl)
    retain = probe.load_jsonl(probe.RETAIN)
    pick = np.linspace(0, len(retain) - 1, len(drecs)).astype(int)
    rrecs = [retain[i] for i in pick]
    rcl = [i // 20 for i in range(len(rrecs))]
    sets = {"disc": (drecs[:n], np.array(dcl[:n])), "held": (hrecs[:n], np.array(hcl[:n])),
            "retain": (rrecs[:n], np.array(rcl[:n]))}
    out = {}
    for name, (recs, cl) in sets.items():
        batches = []
        for s in range(0, len(recs), 8):
            b = probe.make_batch_v(tok, recs[s:s + 8], 0, device)
            a = (b["labels"] != -100).float().argmax(-1)
            batches.append({"b": b, "a": a, "m": b["labels"][:, 1:] != -100})
        out[name] = {"batches": batches, "cluster": cl, "n": len(recs)}
    return out


def fwd(model, B, tau=None, attn=False):
    b = B["b"]
    T = b["input_ids"].shape[1]
    ctx = edgeattn.EdgeTemperature(model, edgeattn.inv_scale("all", B["a"], T, tau)) if tau else nullcontext()
    with torch.no_grad(), ctx:
        return model(input_ids=b["input_ids"], attention_mask=b["attention_mask"], output_hidden_states=True,
                     output_attentions=attn)


def hidden_per_item(model, S, tau=None):
    """list over items of [npos, 16, H] (decoding rows; layer outputs 1..16; layer 16 is post final RMSNorm in HF)."""
    out = []
    for B in S["batches"]:
        o = fwd(model, B, tau)
        H = torch.stack(o.hidden_states[1:], 2)[:, :-1]  # [B,T-1,L,H]
        for i in range(H.shape[0]):
            out.append(H[i][B["m"][i]].float())
    return out


def attn_stats(model, S, base_cache=None):
    """per item: mean KL(A0||A_S) over (layer, head, decoding row) on prompt keys, and mean attention entropy."""
    kls, ents, caches = [], [], []
    for bi, B in enumerate(S["batches"]):
        o = fwd(model, B, None, attn=True)
        a = B["a"]
        T = B["b"]["input_ids"].shape[1]
        kpos = torch.arange(T, device=a.device)[None, None, :]
        rows = torch.arange(T, device=a.device)[None, :, None]
        valid = (rows >= (a[:, None, None] - 1)) & (kpos < a[:, None, None])  # [B,T,T]
        per = []
        for l, A in enumerate(o.attentions):  # [B,H,T,T]
            Ap = A.float() * valid[:, None]
            Ap = Ap / Ap.sum(-1, keepdim=True).clamp_min(1e-12)
            per.append(Ap)
        rowmask = (rows[:, :, 0] >= (a[:, None] - 1)) & (B["b"]["attention_mask"].bool())  # [B,T]
        if base_cache is None:
            caches.append([p.half() for p in per])
            kl_item = torch.zeros(len(a), device=a.device)
        else:
            kl_l = []
            for l, Ap in enumerate(per):
                A0 = base_cache[bi][l].float()
                kl = (A0 * (torch.log(A0.clamp_min(1e-12)) - torch.log(Ap.clamp_min(1e-12)))).sum(-1)  # [B,H,T]
                kl_l.append(kl.mean(1))  # [B,T]
            kl_item = (torch.stack(kl_l).mean(0) * rowmask).sum(-1) / rowmask.sum(-1).clamp_min(1)
        ent = torch.stack([-(Ap * torch.log(Ap.clamp_min(1e-12))).sum(-1).mean(1) for Ap in per]).mean(0)  # [B,T]
        ent_item = (ent * rowmask).sum(-1) / rowmask.sum(-1).clamp_min(1)
        kls.extend(kl_item.cpu().tolist())
        ents.extend(ent_item.cpu().tolist())
    return np.array(kls), np.array(ents), caches


def cos_layers(dS, dT, partner=None):
    """per item -> [16] cosine between flattened displacement vectors; `partner` index list = wrong-item control."""
    out = []
    for i in range(len(dS)):
        j = i if partner is None else partner[i]
        s, t = dS[i], dT[j]
        n = min(s.shape[0], t.shape[0])
        s = s[:n].permute(1, 0, 2).reshape(16, -1)
        t = t[:n].permute(1, 0, 2).reshape(16, -1)
        out.append(torch.nn.functional.cosine_similarity(s, t, dim=1).cpu().numpy())
    return np.stack(out)


def partners(cl):
    n = len(cl)
    res = []
    for i in range(n):
        j = (i + 1) % n
        for k in range(1, n):
            cand = (i + k) % n
            if cl[cand] == cl[i]:
                j = cand
                break
        res.append(j)
    return res


def cluster_medians(M, cl):
    return np.stack([np.median(M[cl == c], axis=0) for c in sorted(set(cl.tolist()))])


# ----------------------------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arms", nargs="*", default=ARMS)
    ap.add_argument("--seeds", nargs="*", type=int, default=SEEDS)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--skip-a23", action="store_true")
    args = ap.parse_args(argv)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from safetensors.torch import load_file
    dev = args.device
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(probe.MODEL, local_files_only=True)
    tok.pad_token = tok.pad_token or tok.eos_token
    rng = np.random.default_rng(1212)
    base_sd = load_file(str(Path(probe.MODEL) / "model.safetensors"), device=dev)
    base_sd = {k: v.float() for k, v in base_sd.items()}
    tied = "lm_head.weight" not in base_sd
    pcount = {g: 0 for g in GROUPS + ["other"]}
    for k, v in base_sd.items():
        pcount[group_of(k)] += v.numel()
    ptot = sum(pcount.values())
    res = {"claim_level": False, "tied_lm_head": tied, "param_share": {g: pcount[g] / ptot for g in pcount}, "A1": {}, "A2": {}, "A3": {}}

    sets = make_sets(tok, args.n, dev)
    base = AutoModelForCausalLM.from_pretrained(probe.MODEL, torch_dtype=torch.float32, attn_implementation="eager",
                                                local_files_only=True).to(dev).eval()
    H0 = {k: hidden_per_item(base, S) for k, S in sets.items()}
    HT = {tau: {k: hidden_per_item(base, S, tau) for k, S in sets.items()} for tau in (1.7, 2.0)}
    dT = {tau: {k: [HT[tau][k][i] - H0[k][i] for i in range(sets[k]["n"])] for k in sets} for tau in HT}
    base_attn = {}
    if not args.skip_a23:
        for k in ("disc", "retain"):
            _, ent0, cache = attn_stats(base, sets[k])
            base_attn[k] = {"ent": ent0, "cache": cache}
    print(f"base caches ready ({time.time() - t0:.0f}s)", flush=True)

    fid = {}  # arm -> set -> [seed -> [n_items,16]]
    wrong_fid = {}
    drift = {}
    for arm in args.arms:
        tau = TAU_OF.get(arm, 1.7)
        for seed in args.seeds:
            ck = TRAIN_ROOT / f"{arm}_{seed}" / "checkpoint"
            res["A1"].setdefault(arm, {})[str(seed)] = a1_energy(base_sd, ck / "model.safetensors", dev)
            if args.skip_a23:
                continue
            m = AutoModelForCausalLM.from_pretrained(str(ck), torch_dtype=torch.float32, attn_implementation="eager",
                                                     local_files_only=True).to(dev).eval()
            for k in sets:
                HS = hidden_per_item(m, sets[k])
                dS = [HS[i] - H0[k][i] for i in range(sets[k]["n"])]
                fid.setdefault(arm, {}).setdefault(k, []).append(cos_layers(dS, dT[tau][k]))
                wrong_fid.setdefault(arm, {}).setdefault(k, []).append(
                    cos_layers(dS, dT[tau][k], partners(sets[k]["cluster"])))
            for k in ("disc", "retain"):
                kl, ent, _ = attn_stats(m, sets[k], base_attn[k]["cache"])
                drift.setdefault(arm, {}).setdefault(k, []).append({"kl": kl, "ent": ent})
            del m
            torch.cuda.empty_cache()
            print(f"  {arm}_{seed} done ({time.time() - t0:.0f}s)", flush=True)

    # ---------------------------------------------------------------- A1 summary
    for arm, per_seed in res["A1"].items():
        rho = {}
        for s, v in per_seed.items():
            sh = {g: v["energy"][g] / v["total"] for g in v["energy"]}
            v["energy_share"] = sh
            v["rho"] = {g: (sh[g] / res["param_share"][g]) if res["param_share"][g] > 0 else None for g in sh}
            qk = (v["energy"]["q_proj"] + v["energy"]["k_proj"]) / v["total"]
            v["rho_QK"] = qk / (res["param_share"]["q_proj"] + res["param_share"]["k_proj"])
    res["A1_summary"] = {}
    for arm, per_seed in res["A1"].items():
        r = [v["rho_QK"] for v in per_seed.values()]
        res["A1_summary"][arm] = {"rho_QK_per_seed": r, "rho_QK_mean": float(np.mean(r)),
                                  "class": ("NOT_BINDING" if all(x >= RHO_HI for x in r) else
                                            "BINDING" if all(x <= RHO_LO for x in r) else "NEUTRAL")}
    if args.skip_a23:
        (out / "autopsy.json").write_text(json.dumps(res, indent=2, default=float))
        return 0

    # ---------------------------------------------------------------- A2 summary (bootstrap over clusters)
    def seedmean(lst):
        return np.mean(np.stack(lst), 0)

    for k in sets:
        cl = sets[k]["cluster"]
        res["A2"][k] = {}
        ctrl = cluster_medians(seedmean(fid["retain_only"][k]), cl) if "retain_only" in fid else None
        for arm in fid:
            M = cluster_medians(seedmean(fid[arm][k]), cl)
            Mw = cluster_medians(seedmean(wrong_fid[arm][k]), cl)
            row = {"f_layers": M.mean(0).tolist(), "wrong_item_f_layers": Mw.mean(0).tolist()}
            e8 = M[:, :8].mean(1)
            row["f_early8"] = teachers.boot(e8, rng)
            row["wrong_item_early8"] = teachers.boot(Mw[:, :8].mean(1), rng)
            if ctrl is not None and arm != "retain_only":
                row["diff_vs_retain_only_early8"] = teachers.boot(e8 - ctrl[:, :8].mean(1), rng)
                row["diff_vs_retain_only_by_layer"] = [teachers.boot(M[:, l] - ctrl[:, l], rng) for l in range(16)]
            res["A2"][k][arm] = row
        a = res["A2"][k].get("asu_c")
        if a and "diff_vs_retain_only_early8" in a:
            d = a["diff_vs_retain_only_early8"]
            a["class"] = ("INTERNALISED" if (d["lo"] > FID_MARGIN and a["f_early8"]["point"] >= FID_ABS) else
                          "NOT_INTERNALISED" if d["lo"] <= FID_MARGIN else "INCONCLUSIVE")
            a["E2_wrong_item_ratio"] = a["wrong_item_early8"]["point"] / a["f_early8"]["point"] if a["f_early8"]["point"] else None

    # ---------------------------------------------------------------- A3 summary
    for k in ("disc", "retain"):
        cl = sets[k]["cluster"]
        res["A3"][k] = {}
        agg = {arm: np.mean([d["kl"] for d in drift[arm][k]], 0) for arm in drift}
        ent = {arm: np.mean([d["ent"] for d in drift[arm][k]], 0) for arm in drift}
        cmed = lambda v: np.array([np.median(v[cl == c]) for c in sorted(set(cl.tolist()))])  # noqa: E731
        for arm in drift:
            row = {"kl": teachers.boot(cmed(agg[arm]), rng), "entropy_shift": teachers.boot(cmed(ent[arm] - base_attn[k]["ent"]), rng)}
            if "retain_only" in agg and arm != "retain_only":
                row["excess_kl_vs_retain_only"] = teachers.boot(cmed(agg[arm] - agg["retain_only"]), rng)
            res["A3"][k][arm] = row
    if "asu_c" in res["A3"].get("retain", {}):
        e = res["A3"]["retain"]["asu_c"].get("excess_kl_vs_retain_only")
        if e:
            res["A3"]["retain"]["asu_c"]["class"] = ("NO_EXCESS_DRIFT" if e["hi"] <= DRIFT_EPS else
                                                     "EXCESS_DRIFT" if e["lo"] > DRIFT_EPS else "INCONCLUSIVE")
    res["seconds"] = time.time() - t0
    res["provenance"] = {"spec_sha256": hashlib.sha256(SPEC.read_bytes()).hexdigest(), "torch": torch.__version__,
                         "argv": sys.argv, "n_items_per_set": args.n,
                         "layer16_note": "hidden_states[16] is post final RMSNorm in HF Llama",
                         "interpretation": "A2 rule read as layer-average over l=1..8 (fixed in code before the run)"}
    (out / "autopsy.json").write_text(json.dumps(res, indent=2, default=float))
    print(f"done in {res['seconds']:.0f}s -> {out / 'autopsy.json'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
