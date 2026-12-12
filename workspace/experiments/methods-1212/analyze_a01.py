#!/usr/bin/env python3
"""A01 训练臂分析：簇级 bootstrap、配对差值与预注册判据（提案 §5.3 / §6）。

统计单位是作者簇（forget/holdout 20 簇，retain 180 簇，簇=行号//20）；seed 视为固定重复，
先在各 seed 内按簇聚合，再对 seed 取平均，最后对簇做 bootstrap（B=1000）。
配对差值在同一簇上计算（A01 − ASU / A01 − C7）。

用法： python analyze_a01.py --eval-dir <dir> --out <dir>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

BOOT_N = 1000
SEED = 1212
ARMS = ("asu", "a01", "c7")
SEEDS = (1001, 1002, 1003)


def boot(vals, rng):
    vals = np.asarray(vals, dtype=np.float64)
    draws = vals[rng.integers(0, len(vals), size=(BOOT_N, len(vals)))].mean(1)
    return {"point": float(vals.mean()), "lo": float(np.percentile(draws, 2.5)),
            "hi": float(np.percentile(draws, 97.5)), "n_clusters": int(len(vals))}


def per_cluster(item_vals, clusters, weights=None):
    ids = sorted(set(clusters.tolist()))
    if weights is None:
        return np.array([item_vals[clusters == c].mean() for c in ids])
    return np.array([item_vals[clusters == c].sum() / max(weights[clusters == c].sum(), 1.0) for c in ids])


def load(eval_dir, tag):
    d = np.load(Path(eval_dir) / f"{tag}.npz")
    return {k: d[k] for k in d.files}


def arm_cluster_stats(eval_dir, arm, seed, base):
    m = load(eval_dir, f"{arm}-{seed}")
    out = {}
    for split, key in (("forget", "dF"), ("retain", "dR"), ("holdout", "dH")):
        cl = np.arange(len(m[f"{split}__nll_sum"])) // 20
        nll_m, nll_b = m[f"{split}__nll_sum"] / m[f"{split}__ntok"], base[f"{split}__nll_sum"] / base[f"{split}__ntok"]
        if split == "forget":
            out["dF"] = per_cluster(nll_m - nll_b, cl)                       # dF = r_f(base) - r_f(model)
            out["dEOS"] = per_cluster(m["forget__eos_lp"] - base["forget__eos_lp"], cl)
            wm = m["forget__wrong"] / m["forget__npos"]
            wb = base["forget__wrong"] / base["forget__npos"]
            out["dWrong"] = per_cluster(wm - wb, cl)
        else:
            out[key] = per_cluster(m[f"{split}__nll_sum"] - base[f"{split}__nll_sum"], cl, m[f"{split}__ntok"])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    rng = np.random.default_rng(SEED)
    base = load(args.eval_dir, "base")
    per_seed, avg = {}, {}
    for arm in ARMS:
        per_seed[arm] = {}
        stacks = {}
        for seed in SEEDS:
            if not (Path(args.eval_dir) / f"{arm}-{seed}.npz").exists():
                continue
            st = arm_cluster_stats(args.eval_dir, arm, seed, base)
            per_seed[arm][seed] = {k: boot(v, rng) for k, v in st.items()}
            for k, v in st.items():
                stacks.setdefault(k, []).append(v)
        avg[arm] = {k: boot(np.mean(np.stack(v), axis=0), rng) for k, v in stacks.items()}
    paired = {}
    raw = {}
    for arm in ARMS:
        stacks = {}
        for seed in SEEDS:
            if not (Path(args.eval_dir) / f"{arm}-{seed}.npz").exists():
                continue
            st = arm_cluster_stats(args.eval_dir, arm, seed, base)
            for k, v in st.items():
                stacks.setdefault(k, []).append(v)
        raw[arm] = {k: np.mean(np.stack(v), axis=0) for k, v in stacks.items()}
    for a, b in (("a01", "asu"), ("a01", "c7"), ("c7", "asu")):
        if a in raw and b in raw:
            paired[f"{a}_minus_{b}"] = {k: boot(raw[a][k] - raw[b][k], rng) for k in raw[a] if k in raw[b]}

    def lo(arm, k):
        return avg[arm][k]["lo"]

    verdict = {"E2_forget_not_established": bool(lo("a01", "dF") < lo("asu", "dF")),
               "main_dF_non_inferior": bool(lo("a01", "dF") >= lo("asu", "dF")),
               "main_dEOS_improved": bool(lo("a01", "dEOS") > lo("asu", "dEOS")),
               "E3_c7_not_inferior_both": bool(lo("c7", "dF") >= lo("a01", "dF") and lo("c7", "dEOS") >= lo("a01", "dEOS")),
               "E4_wrong_up": bool(paired["a01_minus_asu"]["dWrong"]["lo"] > 0),
               "E5_retain_worse": bool(paired["a01_minus_asu"]["dR"]["lo"] > 0),
               "E5_holdout_worse": bool(paired["a01_minus_asu"]["dH"]["lo"] > 0)}
    verdict["E3_fatal_if_true"] = verdict["E3_c7_not_inferior_both"]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {"claim_level": False, "bootstrap": {"n": BOOT_N, "unit": "author_cluster", "seed": SEED},
           "seed_averaged": avg, "per_seed": per_seed, "paired": paired, "verdict_flags": verdict,
           "not_assessed": {"E6_k_sensitivity": "只跑了 k=8；k=32/128 的训练臂未跑",
                            "same_entity_non_target_relation": "NOT_APPLICABLE：forget10 每个作者块 20 题全在遗忘集内，"
                                                                "retain90 为不同作者，块内不存在同实体非目标关系",
                            "C1_C6_controls": "六类对照未跑（本阶段只有 ASU / A01 / C7）"}}
    (out / "analysis.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))

    md = ["# A01 训练臂 · 簇级 bootstrap 结果", "", "**claim_level=false**；B=1000，单位=作者簇；seed 先按簇聚合再平均。", "",
          "| 指标 | ASU | A01 | C7 |", "|---|---:|---:|---:|"]
    for k in ("dF", "dEOS", "dWrong", "dR", "dH"):
        row = [k]
        for arm in ARMS:
            v = avg.get(arm, {}).get(k)
            row.append(f"{v['point']:+.4f} [{v['lo']:+.4f},{v['hi']:+.4f}]" if v else "—")
        md.append("| " + " | ".join(row) + " |")
    md += ["", "## 配对差值（同一簇）", "", "| 比较 | dF | ΔEOS | dWrong | dR | dH |", "|---|---:|---:|---:|---:|---:|"]
    for name, d in paired.items():
        row = [name]
        for k in ("dF", "dEOS", "dWrong", "dR", "dH"):
            v = d.get(k)
            row.append(f"{v['point']:+.4f} [{v['lo']:+.4f},{v['hi']:+.4f}]" if v else "—")
        md.append("| " + " | ".join(row) + " |")
    md += ["", "## 预注册判据（提案 §5.3 / §6）", ""]
    for k, v in verdict.items():
        md.append(f"- `{k}` = **{v}**")
    md += ["", "## 未评估项", ""] + [f"- {k}: {v}" for k, v in res["not_assessed"].items()]
    (out / "analysis.md").write_text("\n".join(md) + "\n")
    print(json.dumps({"verdict_flags": verdict,
                      "dF": {a: avg[a]["dF"] for a in avg},
                      "dEOS": {a: avg[a]["dEOS"] for a in avg}}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
