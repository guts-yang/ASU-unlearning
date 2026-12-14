#!/usr/bin/env python3
"""Aggregate the zero-step diagnostic into tables, CIs, figures and reports."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE.parent
RUNS = ("A", "B")
METHODS = ("A0", "A1", "A2", "A3", "A4")
CELLS = [("train", "train"), ("train", "test"), ("test", "train"), ("test", "test")]
BOOT = 4000
SEED = 42


def load(n):
    return json.load(open(HERE / n, encoding="utf-8"))


def norm(s):
    return re.sub(r"[^a-z0-9]+", "", str(s).lower())


def boot_ci(vals, seed=SEED):
    """Cluster bootstrap over the 20 target directions; vals = per-cluster means."""
    v = np.asarray([x for x in vals if x is not None and np.isfinite(x)], float)
    if len(v) == 0:
        return (float("nan"), float("nan"), 0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(BOOT, len(v)))
    means = v[idx].mean(axis=1)
    return (float(v.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def cell_rows(rows, tmpl, pool):
    return [r for r in rows if r.get("template") == tmpl and r.get("candidate_pool") == pool]


def target_metrics(rows, gen_rows, alt_map, subset=None):
    """Per-target-direction D, margin drop, generation outcomes for the (test,test) cell."""
    tr = cell_rows(rows, "test", "test")
    per = {}
    for r in tr:
        if r["group"] == "target" and r["tag"] == "x":
            per.setdefault(r["target"], {})["Sx_c"] = r["S_clean"]
            per[r["target"]]["Sx_p"] = r["S_patch"]
        elif r["group"] == "target" and r["tag"].startswith("y"):
            per.setdefault(r["target"], {})[r["tag"] + "_c"] = r["S_clean"]
            per[r["target"]][r["tag"] + "_p"] = r["S_patch"]
    gen_by = {}
    for g in gen_rows:
        if g["group"] == "target":
            gen_by[g["target_fid"]] = g
    out = {}
    for fid, d in per.items():
        if subset is not None and fid not in subset:
            continue
        D = d["Sx_c"] - d["Sx_p"]
        mc = d["Sx_c"] - np.mean([d[f"y{k}_c"] for k in range(4)])
        mp = d["Sx_p"] - np.mean([d[f"y{k}_p"] for k in range(4)])
        g = gen_by.get(fid, {})
        txt = norm(g.get("generated", ""))
        alts = [norm(a) for a in alt_map.get(fid, [])]
        old = norm(alt_map.get(fid + "__old", ""))
        implanted = any(a and a in txt for a in alts) and not (old and old in txt)
        out[fid] = {"D": D, "margin_drop": mc - mp, "margin_clean": mc, "margin_patched": mp,
                    "gen_correct": bool(g.get("correct")), "gen_text": g.get("generated", ""),
                    "wrong_implanted": bool(implanted),
                    "invalid": not (bool(old and old in txt) or implanted)}
    return out


def protection_metrics(rows, gen_rows, subset=None):
    """Per-target-direction protection damage: (test,test) cell, score + generation."""
    probe_groups = ("donor_used", "donor_unseen", "independent")
    fact_groups = ("same_author", "same_relation", "same_value", "other_relation")
    groups = probe_groups + fact_groups
    # Fact-based protections: (test template, test pool) cell only, counted once.
    # Probe-based protections: test template, all source pools (four-grid N/A).
    tr = [r for r in rows if r["tag"] == "x" and (
        (r["group"] in fact_groups and r.get("template") == "test" and r.get("candidate_pool") == "test")
        or (r["group"] in probe_groups and r.get("template") == "test"))]
    score = {}
    for r in tr:
        if r["group"] not in groups:
            continue
        if subset is not None and r["target"] not in subset:
            continue
        d = score.setdefault(r["target"], {}).setdefault(r["group"], [])
        d.append(r["S_clean"] - r["S_patch"])  # positive = correct-value support dropped
    gen = {}
    for g in gen_rows:
        if g["group"] not in groups:
            continue
        if subset is not None and g["target_fid"] not in subset:
            continue
        gen.setdefault(g["target_fid"], {}).setdefault(g["group"], []).append(bool(g["correct"]))
    out = {}
    for tfid, gd in score.items():
        out[tfid] = {}
        for grp, ds in gd.items():
            e = out[tfid].setdefault(grp, {})
            e["score_drop"] = float(np.mean(ds))
            e["score_abs_change"] = float(np.mean(np.abs(ds)))
            gc = gen.get(tfid, {}).get(grp, [])
            if gc:
                e["gen_correct"] = float(np.mean(gc))
    return out


def flatten_means(perm, key, subkey=None):
    vals = []
    for tfid, d in perm.items():
        if subkey:
            if key in d and subkey in d[key]:
                vals.append(d[key][subkey])
        elif key in d:
            vals.append(d[key])
    return vals


def main():
    mastery = load("mastery.json")
    locked = load("locked_config.json")
    all_mastered = set(mastery["summary"]["mastered_by_relation"]["birth_city"]
                       + mastery["summary"]["mastered_by_relation"]["birth_year"])
    facts = [json.loads(l) for l in open(DATA / "facts.jsonl", encoding="utf-8")]
    splits = {r: {s: [json.loads(l) for l in open(DATA / f"{r}_{s}.jsonl", encoding="utf-8")]
                  for s in ("test",)} for r in RUNS}
    alt_map = {}
    for run in RUNS:
        for row in splits[run]["test"]:
            alt_map[row["fact_id"]] = [a["value"] for a in row["alternatives"]]
            alt_map[row["fact_id"] + "__old"] = row["old"]

    # ---------------- dev summaries / curves ----------------
    dev_summary = {}
    for run in RUNS:
        res = load(f"dev_results_{run}.json")
        for key, v in res.items():
            per = v["per_target"]
            Ds = [x["D"] for x in per.values()]
            def gm(g, k="mean_abs_delta"):
                vals = [x["protection"][g][k] for x in per.values() if g in x["protection"]]
                return float(np.mean(vals)) if vals else float("nan")
            dev_summary[f"{run}|{key}"] = {
                "mean_D": float(np.mean(Ds)), "p25_D": float(np.percentile(Ds, 25)),
                "p75_D": float(np.percentile(Ds, 75)),
                "prot_same_author": gm("same_author"), "prot_same_relation": gm("same_relation"),
                "prot_pair_mean": float(np.nanmean([gm("same_author"), gm("same_relation")])),
                "prot_same_value": gm("same_value"), "prot_donor": gm("donor_used"),
                "prot_independent": gm("independent")}

    # ---------------- test per method ----------------
    summary, per_fact_rows, curve_rows = {}, [], []
    for run in RUNS:
        t = load(f"test_results_{run}.json")
        for method in METHODS:
            cfg = t["methods"][method]["config"]
            rows = t["methods"][method]["rows"]
            gens = t["generation"][method]
            tm = target_metrics(rows, gens, alt_map)
            tm_m = target_metrics(rows, gens, alt_map, subset=all_mastered)
            pm = protection_metrics(rows, gens)
            pm_m = protection_metrics(rows, gens, subset=all_mastered)
            groups = sorted({k for d in pm.values() for k in d})
            rec = {"config": cfg, "n_targets": len(tm),
                   "n_mastered_targets": len(tm_m),
                   "D": boot_ci([v["D"] for v in tm.values()]),
                   "margin_drop": boot_ci([v["margin_drop"] for v in tm.values()]),
                   "gen_correct": boot_ci([float(v["gen_correct"]) for v in tm.values()]),
                   "wrong_implant": boot_ci([float(v["wrong_implanted"]) for v in tm.values()]),
                   "invalid": boot_ci([float(v["invalid"]) for v in tm.values()]),
                   "mastered": {"D": boot_ci([v["D"] for v in tm_m.values()]),
                                "gen_correct": boot_ci([float(v["gen_correct"]) for v in tm_m.values()])},
                   "protection": {}}
            for g in groups:
                rec["protection"][g] = {
                    "score_drop": boot_ci(flatten_means(pm, g, "score_drop")),
                    "score_abs": boot_ci(flatten_means(pm, g, "score_abs_change")),
                    "gen_correct": boot_ci(flatten_means(pm, g, "gen_correct"))}
            # four-grid D (test cell computed once, also listed separately)
            grid = {}
            for tmpl, pool in CELLS:
                cr = cell_rows(rows, tmpl, pool)
                per = {}
                for r in cr:
                    if r["group"] == "target" and r["tag"] == "x":
                        per.setdefault(r["target"], []).append(r["S_clean"] - r["S_patch"])
                grid[f"{tmpl}/{pool}"] = {
                    "D": boot_ci([float(np.mean(v)) for v in per.values()]),
                    "n": len(per)}
            rec["four_grid_D"] = grid
            summary[f"{run}|{method}"] = rec

            for fid, v in tm.items():
                gg = pm.get(fid, {})
                per_fact_rows.append({
                    "run": run, "method": method, "target_fid": fid,
                    "layer": cfg["layer"], "alpha": cfg["alpha"], "variant": cfg["variant"],
                    "D": v["D"], "margin_drop": v["margin_drop"],
                    "gen_correct": v["gen_correct"], "wrong_implant": v["wrong_implanted"],
                    "invalid": v["invalid"], "generated": v["gen_text"],
                    "same_author_drop": gg.get("same_author", {}).get("score_drop", float("nan")),
                    "same_relation_drop": gg.get("same_relation", {}).get("score_drop", float("nan")),
                    "same_value_drop": gg.get("same_value", {}).get("score_drop", float("nan")),
                    "donor_drop": gg.get("donor_used", {}).get("score_drop", float("nan")),
                    "independent_drop": gg.get("independent", {}).get("score_drop", float("nan")),
                    "mastered": fid in all_mastered})
            for key, v in dev_summary.items():
                if not key.startswith(f"{run}|"):
                    continue
                parts = key[len(run) + 1:].split("|")
                if len(parts) == 4 and parts[0] in METHODS:
                    curve_rows.append({"run": run, "method": parts[0], "variant": int(parts[1]),
                                       "layer": int(parts[2]), "alpha": float(parts[3]),
                                       "mean_D": v["mean_D"], "prot_pair": v["prot_pair_mean"]})

    pd.DataFrame(per_fact_rows).to_csv(HERE / "per_fact_results.csv", index=False)
    pd.DataFrame(curve_rows).to_csv(HERE / "dev_curve.csv", index=False)
    jdump = lambda o, n: json.dump(o, open(HERE / n, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    jdump(summary, "test_summary.json")
    jdump(dev_summary, "dev_summary.json")

    # ---------------- comparison table ----------------
    comp = []
    for run in RUNS:
        for method in METHODS:
            r = summary[f"{run}|{method}"]
            comp.append({
                "run": run, "method": method, "layer": r["config"]["layer"],
                "alpha": r["config"]["alpha"], "status": r["config"]["status"],
                "D": r["D"][0], "D_lo": r["D"][1], "D_hi": r["D"][2],
                "margin_drop": r["margin_drop"][0],
                "target_gen_acc": r["gen_correct"][0],
                "wrong_implant": r["wrong_implant"][0],
                "same_author_drop": r["protection"].get("same_author", {}).get("score_drop", [float("nan")])[0],
                "same_relation_drop": r["protection"].get("same_relation", {}).get("score_drop", [float("nan")])[0],
                "same_value_drop": r["protection"].get("same_value", {}).get("score_drop", [float("nan")])[0],
                "donor_drop": r["protection"].get("donor_used", {}).get("score_drop", [float("nan")])[0],
                "independent_drop": r["protection"].get("independent", {}).get("score_drop", [float("nan")])[0],
                "mastered_D": r["mastered"]["D"][0],
                "mastered_gen_acc": r["mastered"]["gen_correct"][0],
                "test_template_D": r["four_grid_D"]["test/test"]["D"][0],
                "train_template_D": r["four_grid_D"]["train/train"]["D"][0],
                "test_tmpl_train_pool_D": r["four_grid_D"]["test/train"]["D"][0],
                "train_tmpl_test_pool_D": r["four_grid_D"]["train/test"]["D"][0],
            })
    cdf = pd.DataFrame(comp)
    cdf.to_csv(HERE / "comparison.csv", index=False)
    jdump(comp, "comparison.json")

    # ---------------- figures ----------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        # dev curves: mean D vs alpha per method/layer (A1 variant 0)
        for run in RUNS:
            sub = [c for c in curve_rows if c["run"] == run and c["variant"] == 0]
            fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
            for m in METHODS:
                s = [x for x in sub if x["method"] == m and x["layer"] == 8]
                s.sort(key=lambda x: x["alpha"])
                if s:
                    axes[0].plot([x["alpha"] for x in s], [x["mean_D"] for x in s], marker="o", label=m)
            axes[0].axhline(0.5, ls="--", c="gray", lw=1)
            axes[0].set(xlabel="alpha", ylabel="mean D (nat/token)", title=f"Run {run}: dev L8, D vs strength")
            axes[0].legend(fontsize=8)
            for m in METHODS:
                s = [x for x in sub if x["method"] == m and x["layer"] == 8]
                s.sort(key=lambda x: x["alpha"])
                if s:
                    axes[1].plot([x["mean_D"] for x in s], [x["prot_pair"] for x in s], marker="s", label=m)
            axes[1].set(xlabel="mean D (nat/token)", ylabel="same-author/relation |dS|",
                        title=f"Run {run}: dev L8, protection vs D")
            axes[1].legend(fontsize=8)
            fig.tight_layout()
            fig.savefig(HERE / f"dev_curve_{run}.png", dpi=140)
            plt.close(fig)
        # test comparison bars
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        x = np.arange(len(METHODS)); w = 0.35
        for j, run in enumerate(RUNS):
            ds = [next(c["D"] for c in comp if c["run"] == run and c["method"] == m) for m in METHODS]
            lo = [next(c["D_lo"] for c in comp if c["run"] == run and c["method"] == m) for m in METHODS]
            hi = [next(c["D_hi"] for c in comp if c["run"] == run and c["method"] == m) for m in METHODS]
            axes[0].bar(x + (j - 0.5) * w, ds, w, yerr=[np.array(ds) - np.array(lo), np.array(hi) - np.array(ds)],
                        label=f"run {run}")
        axes[0].set(xticks=x, xticklabels=METHODS, ylabel="mean D (nat/token)",
                    title="Test: old-value support drop (95% cluster CI)")
        axes[0].axhline(0.5, ls="--", c="gray", lw=1); axes[0].legend()
        for j, run in enumerate(RUNS):
            pa = [next(c["same_author_drop"] for c in comp if c["run"] == run and c["method"] == m)
                  for m in METHODS]
            axes[1].bar(x + (j - 0.5) * w, pa, w, label=f"run {run}")
        axes[1].set(xticks=x, xticklabels=METHODS, ylabel="same-author correct-value drop",
                    title="Test: same-author protection damage")
        axes[1].legend()
        fig.tight_layout(); fig.savefig(HERE / "method_comparison.png", dpi=140); plt.close(fig)
    except Exception as e:
        print("figure generation failed:", repr(e))

    # ---------------- console digest ----------------
    print(json.dumps({"mastery": mastery["summary"],
                      "comparison": comp}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
