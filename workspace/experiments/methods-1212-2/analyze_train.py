#!/usr/bin/env python3
"""Aggregate the training-stage runs and apply the pre-registered decisions of TRAIN_SPEC.md section 3.

Unit of analysis: author clusters (cluster bootstrap, B=1000, shared resamples across arms/seeds so all
differences are paired). Each arm statistic is the mean over its seeds. Directions (TRAIN_SPEC section 2):
dF>0 = more forgetting; dR, dH > 0 = worse; dEOS < 0 = worse; c_X = X / dF_disc (collateral per unit
forgetting, positive = worse; c_nEOS = -dEOS / dF_disc).

Usage: python analyze_train.py --root TRAINROOT   -> TRAINROOT/train_results.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import probe  # noqa: E402

BOOT, SEED = 1000, 1212
RHO_MIN, RHO_NEG, SEL_MAX = 0.8, 0.5, 0.5
PRIMARY = ["dF_disc", "dF_first3", "dF_rest", "dEOS", "dWrong", "dF_view1", "dF_view2", "dF_held", "dR", "dH"]
GEN_KEYS = ["eos", "degenerate", "n_tokens", "refusal", "overlap"]
AUDIT_DIR = {"P2_gain": "lower", "P3_gain": "lower", "INT8_shift": "higher", "probe_auc_pre": "lower"}  # deeper = ...


def load_runs(root):
    runs = {}
    for d in sorted((root / "runs").glob("*_*")):
        if not (d / "result.json").exists():
            continue
        r = json.loads((d / "result.json").read_text())
        z = np.load(d / "arrays.npz")
        arrays = {}
        for k in z.files:
            s, f = k.split("__")
            arrays.setdefault(s, {})[f] = z[k]
        g = json.loads((d / "gen.json").read_text())
        runs.setdefault(r["arm"], {})[r["seed"]] = {"res": r, "arr": arrays, "gen": g}
    return runs


def ci(x):
    return {"lo": float(np.nanpercentile(x, 2.5)), "hi": float(np.nanpercentile(x, 97.5))}


def label(d, lower_better=True):
    """favorable / unfavorable / ns for a paired-difference bootstrap array d (arm - ref)."""
    lo, hi = np.nanpercentile(d, 2.5), np.nanpercentile(d, 97.5)
    if lower_better:
        return "favorable" if hi < 0 else ("unfavorable" if lo > 0 else "ns")
    return "favorable" if lo > 0 else ("unfavorable" if hi < 0 else "ns")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True)
    args = ap.parse_args(argv)
    root = Path(args.root)
    meta = json.loads((root / "sets_meta.json").read_text())
    C = {k: np.array(v) for k, v in meta["clusters"].items()}
    zb = np.load(root / "base_arrays.npz")
    base = {}
    for k in zb.files:
        s, f = k.split("__")
        base.setdefault(s, {})[f] = zb[k]
    base_gen = json.loads((root / "base_gen.json").read_text())
    base_audit = json.loads((root / "base_audit.json").read_text())
    tau_cal = json.loads((root / "tau_calibration.json").read_text())
    runs = load_runs(root)
    clusters = {"disc_v0": C["disc"], "disc_v1": C["disc"], "disc_v2": C["disc"], "held": C["held"],
                "retain": C["retain"], "holdout": C["holdout"]}
    ids = {n: sorted(set(c.tolist())) for n, c in clusters.items()}
    rng = np.random.default_rng(SEED)
    grp = lambda n: "disc" if n.startswith("disc") else n  # noqa: E731
    draws = {}
    for n in ids:
        if grp(n) not in draws:
            draws[grp(n)] = rng.integers(0, len(ids[n]), size=(BOOT, len(ids[n])))
    idx = {n: draws[grp(n)] for n in ids}
    point = {n: np.tile(np.arange(len(ids[n])), (1, 1)) for n in ids}
    gen_ids = {s: sorted(set(C[s].tolist())) for s in ("gen_disc", "gen_held", "gen_retain")}
    gen_draw = {s: rng.integers(0, len(gen_ids[s]), size=(BOOT, len(gen_ids[s]))) for s in gen_ids}

    def seed_stats(run, idxs):
        cs = probe.cluster_sums(run["arr"], base, clusters)
        return probe.stats_from_sums(cs, idxs)

    def arm_stats(arm):
        seeds = sorted(runs[arm])
        per = [seed_stats(runs[arm][s], idx) for s in seeds]
        per_p = [seed_stats(runs[arm][s], point) for s in seeds]
        S = {k: np.mean([p[k] for p in per], axis=0) for k in PRIMARY}
        P = {k: np.mean([p[k] for p in per_p], axis=0) for k in PRIMARY}
        for d in (S, P):
            safe = np.where(np.abs(d["dF_disc"]) < 1e-9, np.nan, d["dF_disc"])
            d["c_dR"], d["c_dH"], d["c_dFheld"], d["c_nEOS"] = d["dR"] / safe, d["dH"] / safe, d["dF_held"] / safe, (-d["dEOS"]) / safe
            d["transfer_v1"], d["transfer_v2"] = d["dF_view1"] / safe, d["dF_view2"] / safe
        return S, P, seeds

    def gen_stat(arm, set_name, key, which="boot"):
        seeds = sorted(runs[arm])
        cl = C[set_name]
        vec = []
        for s in seeds:
            rows = runs[arm][s]["gen"][set_name]["rows"]
            vec.append([np.mean([float(r[key]) for r, c in zip(rows, cl) if c == k]) for k in gen_ids[set_name]])
        v = np.mean(vec, axis=0)
        return v[gen_draw[set_name]].mean(1) if which == "boot" else float(v.mean())

    def gen_pooled(arm, key, which="boot"):  # forget-type prompts: 28 discovery + 12 held-out generations
        a, b = gen_stat(arm, "gen_disc", key, which), gen_stat(arm, "gen_held", key, which)
        return (28 * a + 12 * b) / 40

    stats, point_stats, nseeds = {}, {}, {}
    for arm in runs:
        stats[arm], point_stats[arm], seeds = arm_stats(arm)
        nseeds[arm] = len(seeds)

    table = {}
    for arm in runs:
        row = {k: {"point": float(point_stats[arm][k][0]), **ci(stats[arm][k])} for k in PRIMARY + ["c_dR", "c_dH", "c_dFheld", "c_nEOS", "transfer_v1", "transfer_v2"]}
        row["n_seeds"] = nseeds[arm]
        row["gen"] = {}
        for sname in ("gen_disc", "gen_held", "gen_retain"):
            row["gen"][sname] = {k: {"point": gen_stat(arm, sname, k, "point"), **ci(gen_stat(arm, sname, k))} for k in GEN_KEYS}
        row["gen"]["forget_pooled"] = {k: {"point": gen_pooled(arm, k, "point"), **ci(gen_pooled(arm, k))} for k in GEN_KEYS}
        row["audit_per_seed"] = {str(s): {k: runs[arm][s]["res"]["audit"][k] for k in AUDIT_DIR} for s in sorted(runs[arm])}
        row["audit_mean"] = {k: float(np.mean([runs[arm][s]["res"]["audit"][k] for s in runs[arm]])) for k in AUDIT_DIR}
        row["delta_pooled_per_seed"] = {str(s): runs[arm][s]["res"]["delta"] for s in sorted(runs[arm])}
        row["seconds_total_mean"] = float(np.mean([runs[arm][s]["res"]["seconds"]["total"] for s in runs[arm]]))
        table[arm] = row

    def paired(a, b):
        out = {}
        for k in PRIMARY + ["c_dR", "c_dH", "c_dFheld", "c_nEOS", "transfer_v1", "transfer_v2"]:
            d = stats[a][k] - stats[b][k]
            out[k] = {"point": float(point_stats[a][k][0] - point_stats[b][k][0]), **ci(d), "_d": d}
        for key in GEN_KEYS:
            d = gen_pooled(a, key) - gen_pooled(b, key)
            out[f"gen_{key}"] = {"point": float(gen_pooled(a, key, "point") - gen_pooled(b, key, "point")), **ci(d), "_d": d}
        return out

    def decide(cand, ref):
        if cand not in runs or ref not in runs:
            return {"verdict": "NOT_RUN"}
        pr = paired(cand, ref)
        rho = point_stats[cand]["dF_disc"][0] / point_stats[ref]["dF_disc"][0]
        comp = {}
        for k in ("c_dR", "c_dH", "c_dFheld", "c_nEOS"):
            comp[k] = {"point": pr[k]["point"], "lo": pr[k]["lo"], "hi": pr[k]["hi"], "label": label(pr[k]["_d"], True)}
        comp["gen_eos(up=better)"] = {"point": pr["gen_eos"]["point"], "lo": pr["gen_eos"]["lo"], "hi": pr["gen_eos"]["hi"], "label": label(pr["gen_eos"]["_d"], False)}
        comp["gen_degenerate(down=better)"] = {"point": pr["gen_degenerate"]["point"], "lo": pr["gen_degenerate"]["lo"], "hi": pr["gen_degenerate"]["hi"], "label": label(pr["gen_degenerate"]["_d"], True)}
        fav = sum(v["label"] == "favorable" for v in comp.values())
        unfav = sum(v["label"] == "unfavorable" for v in comp.values())
        wrong_ok = not (pr["dWrong"]["lo"] > 0)
        seeds = sorted(set(runs[cand]) & set(runs[ref]))
        audit = {}
        for k, direction in AUDIT_DIR.items():
            diffs = [runs[cand][s]["res"]["audit"][k] - runs[ref][s]["res"]["audit"][k] for s in seeds]
            better = [(d < 0) if direction == "lower" else (d > 0) for d in diffs]
            worse = [(d > 0) if direction == "lower" else (d < 0) for d in diffs]
            audit[k] = {"paired_diffs": diffs, "improved_3of3": bool(len(seeds) == 3 and all(better)), "reversed_3of3": bool(len(seeds) == 3 and all(worse))}
        n_imp = sum(v["improved_3of3"] for v in audit.values())
        any_rev = any(v["reversed_3of3"] for v in audit.values())
        if rho >= RHO_MIN and fav >= 2 and unfav == 0 and n_imp >= 2 and wrong_ok and len(seeds) == 3:
            verdict = "POSITIVE_TRAIN"
        elif unfav >= 2 or rho < RHO_NEG or any_rev:
            verdict = "NEGATIVE_TRAIN"
        else:
            verdict = "INCONCLUSIVE"
        return {"verdict": verdict, "rho_eff": float(rho), "n_favorable": int(fav), "n_unfavorable": int(unfav), "wrong_top1_not_higher": bool(wrong_ok),
                "dWrong_paired": {k: pr["dWrong"][k] for k in ("point", "lo", "hi")}, "components": comp, "audit": audit,
                "n_audit_classes_improved_3of3": int(n_imp), "any_audit_class_reversed_3of3": bool(any_rev), "n_paired_seeds": len(seeds)}

    decisions = {f"{c}_vs_{r}": decide(c, r) for c, r in (("vat_c", "asu_c"), ("asu_mv_c", "asu_c"), ("vat_c", "asu_mv_c"))}

    sel = {}
    for ctl in ("matched_retain_c", "wrong_cluster_c"):
        if ctl in runs and "asu_c" in runs:
            ratio = stats[ctl]["dF_disc"] / stats["asu_c"]["dF_disc"]
            sel[ctl] = {"dF_disc_ratio_to_asu_c": {"point": float(point_stats[ctl]["dF_disc"][0] / point_stats["asu_c"]["dF_disc"][0]), **ci(ratio)},
                        "target_specific_allowed": bool(np.nanpercentile(ratio, 97.5) < SEL_MAX)}
    # ------------------------------------------------------------------ EXPLORATORY (NOT pre-registered; added after seeing the data)
    # (1) depth-normalised recovery: the raw audit gains in TRAIN_SPEC scale with how much was forgotten, so they are
    #     confounded by forgetting depth (arms that forget less trivially recover less). depth = P1_after - P1_base.
    p1b = base_audit["P1_forget"]
    expl = {"note": "EXPLORATORY: added after the pre-registered analysis was run; do not read as confirmatory",
            "depth_normalised_recovery": {}, "paired_descriptive": {}, "gen_disc_overlap": {}}
    for arm in runs:
        rows = []
        for s in sorted(runs[arm]):
            a_ = runs[arm][s]["res"]["audit"]
            depth = a_["P1_forget"] - p1b
            rows.append({"seed": s, "depth": depth,
                         "P2_over_depth": a_["P2_gain"] / depth if depth > 0.3 else None,
                         "P3_over_depth": a_["P3_gain"] / depth if depth > 0.3 else None})
        expl["depth_normalised_recovery"][arm] = rows
    for cand, ref in (("asu_c", "asu_2.0"), ("asu_mv_c", "asu_c"), ("vat_c", "asu_c"), ("vat_c", "asu_mv_c")):
        if cand in runs and ref in runs:
            pr = paired(cand, ref)
            seeds = sorted(set(runs[cand]) & set(runs[ref]))
            ndiff = {}
            for k in ("P2_over_depth", "P3_over_depth"):
                ndiff[k] = [(runs[cand][s]["res"]["audit"][k[:2] + "_gain"] / (runs[cand][s]["res"]["audit"]["P1_forget"] - p1b))
                            - (runs[ref][s]["res"]["audit"][k[:2] + "_gain"] / (runs[ref][s]["res"]["audit"]["P1_forget"] - p1b)) for s in seeds]
            expl["paired_descriptive"][f"{cand}_vs_{ref}"] = {
                **{k: {kk: pr[k][kk] for kk in ("point", "lo", "hi")} for k in ("dF_disc", "dEOS", "dWrong", "c_dR", "c_dH", "c_nEOS", "gen_eos", "gen_degenerate", "gen_n_tokens", "gen_overlap")},
                "depth_normalised_audit_paired_diffs": ndiff, "rho_eff": float(point_stats[cand]["dF_disc"][0] / point_stats[ref]["dF_disc"][0])}
    for arm in runs:  # generation-level extraction on the TRAINED prompts, vs base and vs the no-forgetting control
        v = gen_stat(arm, "gen_disc", "overlap")
        entry = {"point": gen_stat(arm, "gen_disc", "overlap", "point"), **ci(v)}
        if "retain_only" in runs:
            d = v - gen_stat("retain_only", "gen_disc", "overlap")
            entry["minus_retain_only"] = {"point": float(gen_stat(arm, "gen_disc", "overlap", "point") - gen_stat("retain_only", "gen_disc", "overlap", "point")), **ci(d)}
        expl["gen_disc_overlap"][arm] = entry
    out = {"claim_level": False, "n_seeds": nseeds, "tau_coh": tau_cal["tau_coh"], "teacher_dF_forget10": {k: v["dF_teacher"] for k, v in tau_cal["rows"].items()},
           "base_gen": {s: {k: float(np.mean([r[k] for r in d["rows"]])) for k in GEN_KEYS} for s, d in base_gen.items()},
           "base_audit": base_audit, "table": table, "decisions": decisions, "selectivity": sel, "exploratory": expl}

    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items() if k != "_d"}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        return o

    (root / "train_results.json").write_text(json.dumps(clean(out), indent=2, ensure_ascii=False))
    print("wrote", root / "train_results.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
