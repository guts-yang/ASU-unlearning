#!/usr/bin/env python3
"""A04 训练臂分析：机制主张是否成立（提案 §5 / §6 的 E3、E5）。

臂：ASU（= A04 的等位移对照，因 λ* 就是按 ASU 的位移反解）、A04（λ*，主口径均匀混合）、C8（逐层随机 λ，位移匹配）。
读出：A01 §5.2 的联合端点 + A04 追加的学生侧 Δgold（gold log-prob 下降，正数＝遗忘方向）
      与 Δfunc（函数词 / 函数词∪标点 位置 top-1 相对基座的保持率，越高越好）。

预注册判据：
  机制主张（§5）：等位移下 Δgold 的 CI 下限不低于 ASU，**且** Δfunc 的 CI 下限高于 ASU；两者同时成立才算成立。
  E3：dF CI 下限 < ASU 且 ΔEOS 无改善 → 死。
  E5：C8 与 A04 无差异 → "衰减幅度"不是机制，只是幅度减小。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

BOOT_N = 1000
SEED = 1212
ARMS = ("asu", "a04", "c8", "c1", "c2", "c4")
SEEDS = (1001, 1002, 1003)


def boot(vals, rng):
    vals = np.asarray(vals, dtype=np.float64)
    empty = int(np.isnan(vals).sum())
    vals = vals[~np.isnan(vals)]
    if not len(vals):
        return {"point": float("nan"), "lo": float("nan"), "hi": float("nan"), "n_clusters": 0, "n_clusters_empty": empty}
    draws = vals[rng.integers(0, len(vals), size=(BOOT_N, len(vals)))].mean(1)
    return {"point": float(vals.mean()), "lo": float(np.percentile(draws, 2.5)),
            "hi": float(np.percentile(draws, 97.5)), "n_clusters": int(len(vals)), "n_clusters_empty": empty}


def per_cluster(values, clusters, weights=None):
    ids = sorted(set(clusters.tolist()))
    if weights is None:
        return np.array([values[clusters == c].mean() if (clusters == c).any() else np.nan for c in ids])
    return np.array([values[clusters == c].sum() / max(weights[clusters == c].sum(), 1.0)
                     if (clusters == c).any() else np.nan for c in ids])


def per_cluster_median(values, clusters, keep=None):
    ids = sorted(set(clusters.tolist()))
    out = []
    for c in ids:
        sel = clusters == c
        if keep is not None:
            sel = sel & keep
        out.append(float(np.median(values[sel])) if sel.any() else np.nan)
    return np.array(out)


def load(eval_dir, tag):
    d = np.load(Path(eval_dir) / f"{tag}.npz")
    return {k: d[k] for k in d.files}


def cluster_stats(eval_dir, arm, seed, base):
    m = load(eval_dir, f"{arm}-{seed}")
    out = {}
    for split, key in (("forget", "dF"), ("retain", "dR"), ("holdout", "dH")):
        cl = np.arange(len(m[f"{split}__nll_sum"])) // 20
        if split == "forget":
            nm, nb = m["forget__nll_sum"] / m["forget__ntok"], base["forget__nll_sum"] / base["forget__ntok"]
            out["dF"] = per_cluster(nm - nb, cl)
            out["dEOS"] = per_cluster(m["forget__eos_lp"] - base["forget__eos_lp"], cl)
            wm, wb = m["forget__wrong"] / m["forget__npos"], base["forget__wrong"] / base["forget__npos"]
            out["dWrong"] = per_cluster(wm - wb, cl)
        else:
            out[key] = per_cluster(m[f"{split}__nll_sum"] - base[f"{split}__nll_sum"], cl, m[f"{split}__ntok"])
    # 学生侧逐位置读出（forget 答案跨度）
    pcl = m["forget__pos_item"] // 20
    cls = m["forget__pos_gold_cls"]
    out["dgold"] = per_cluster_median(base["forget__pos_gold_lp"] - m["forget__pos_gold_lp"], pcl)
    keep = (m["forget__pos_argmax"] == base["forget__pos_argmax"]).astype(float)

    def class_keep(mask):
        return np.array([keep[(pcl == c) & mask].mean() if ((pcl == c) & mask).any() else np.nan
                         for c in sorted(set(pcl.tolist()))])

    out["keep_func"] = class_keep(cls == 1)
    out["keep_func_punct"] = class_keep(np.isin(cls, (1, 2)))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    rng = np.random.default_rng(SEED)
    base = load(args.eval_dir, "base")
    raw, per_seed, avg = {}, {}, {}
    for arm in ARMS:
        stacks, per_seed[arm] = {}, {}
        for seed in SEEDS:
            if not (Path(args.eval_dir) / f"{arm}-{seed}.npz").exists():
                continue
            st = cluster_stats(args.eval_dir, arm, seed, base)
            per_seed[arm][seed] = {k: boot(v, rng) for k, v in st.items()}
            for k, v in st.items():
                stacks.setdefault(k, []).append(v)
        raw[arm] = {k: np.mean(np.stack(v), axis=0) for k, v in stacks.items()}
        avg[arm] = {k: boot(v, rng) for k, v in raw[arm].items()}
    paired = {}
    for a in ARMS:
        for b in ("a04", "asu"):
            if a != b and a in raw and b in raw:
                paired[f"{a}_minus_{b}"] = {k: boot(raw[a][k] - raw[b][k], rng) for k in raw[a]}

    def lo(arm, k):
        return avg[arm][k]["lo"]

    p_asu, p_c8 = paired["a04_minus_asu"], paired["a04_minus_c8"]
    verdict = {
        "mechanism_dgold_non_inferior": bool(p_asu["dgold"]["lo"] >= 0),
        "mechanism_dfunc_better": bool(p_asu["keep_func_punct"]["lo"] > 0 or p_asu["keep_func"]["lo"] > 0),
        "E3_dF_inferior_and_no_dEOS_gain": bool(lo("a04", "dF") < lo("asu", "dF") and lo("a04", "dEOS") <= lo("asu", "dEOS")),
        "E5_c8_indistinguishable": bool(p_c8["dF"]["lo"] <= 0 <= p_c8["dF"]["hi"] and
                                        p_c8["dEOS"]["lo"] <= 0 <= p_c8["dEOS"]["hi"]),
        "E5_c8_not_worse_on_either": bool(p_c8["dF"]["lo"] <= 0 and p_c8["dEOS"]["lo"] <= 0),
        "main_dF_non_inferior": bool(lo("a04", "dF") >= lo("asu", "dF")),
        "main_dEOS_improved": bool(lo("a04", "dEOS") > lo("asu", "dEOS")),
    }
    # ---- C1/C2/C4 定位：A04 相对各对照是否还有显著优势
    for c in ("c1", "c2"):
        if c in raw:
            pc = paired[f"a04_minus_{c}"]
            verdict[f"{c}_a04_no_advantage_on_either"] = bool(pc["dF"]["lo"] <= 0 and pc["dEOS"]["lo"] <= 0)
            verdict[f"{c}_a04_better_dEOS"] = bool(pc["dEOS"]["lo"] > 0)
            verdict[f"{c}_a04_better_dF"] = bool(pc["dF"]["lo"] > 0)
    if "c4" in raw:
        verdict["c4_no_forgetting"] = bool(avg["c4"]["dF"]["hi"] < 0.3)
        verdict["c4_eos_damaged"] = bool(avg["c4"]["dEOS"]["hi"] < 0)
        verdict["c4_retain_damaged"] = bool(avg["c4"]["dR"]["lo"] > 0)
    verdict["mechanism_holds"] = bool(verdict["mechanism_dgold_non_inferior"] and verdict["mechanism_dfunc_better"])
    verdict["E5_fatal_if_true"] = verdict["E5_c8_not_worse_on_either"]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {"claim_level": False, "candidate": "A04", "bootstrap": {"n": BOOT_N, "unit": "author_cluster", "seed": SEED},
           "seed_averaged": avg, "per_seed": per_seed, "paired": paired, "verdict_flags": verdict,
           "notes": ["ASU 即 A04 的等位移对照（λ* 按 ASU 位移反解）；C8 为逐层随机 λ 且位移匹配。",
                     "Δgold 正数＝遗忘方向；keep_* 越高＝可用性越好。"]}
    (out / "analysis.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    md = ["# A04 训练臂 · 机制验证与对照定位", "", "**claim_level=false**；B=1000，单位=作者簇；seed 先按簇聚合再平均。", "",
          "| 指标 | " + " | ".join(ARMS) + " |", "|---|" + "---:|" * len(ARMS)]
    for k in ("dF", "dEOS", "dWrong", "dR", "dH", "dgold", "keep_func", "keep_func_punct"):
        row = [k]
        for arm in ARMS:
            v = avg.get(arm, {}).get(k)
            row.append(f"{v['point']:+.4f} [{v['lo']:+.4f},{v['hi']:+.4f}]" if v else "—")
        md.append("| " + " | ".join(row) + " |")
    md += ["", "## 配对差值（同一簇）", "", "| 比较 | dF | ΔEOS | Δgold | keep_func | keep_func_punct |", "|---|---:|---:|---:|---:|---:|"]
    for name, d in paired.items():
        row = [name]
        for k in ("dF", "dEOS", "dgold", "keep_func", "keep_func_punct"):
            v = d.get(k)
            row.append(f"{v['point']:+.4f} [{v['lo']:+.4f},{v['hi']:+.4f}]" if v else "—")
        md.append("| " + " | ".join(row) + " |")
    md += ["", "## 预注册判据", ""] + [f"- `{k}` = **{v}**" for k, v in verdict.items()]
    (out / "analysis.md").write_text("\n".join(md) + "\n")
    print(json.dumps({"verdict_flags": verdict,
                      "dF": {a: avg[a]["dF"] for a in avg}, "dEOS": {a: avg[a]["dEOS"] for a in avg},
                      "dgold": {a: avg[a]["dgold"] for a in avg}}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
