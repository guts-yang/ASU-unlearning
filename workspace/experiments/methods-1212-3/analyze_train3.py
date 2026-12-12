#!/usr/bin/env python3
"""Aggregate the 1212-3 training stage and apply the pre-registered decisions of TRAIN_SPEC.md section 3.

Unit: author clusters, cluster bootstrap B=1000 with shared resamples across arms (all differences paired); each arm statistic is
the mean over its seeds.  Directions (TRAIN_SPEC section 2): dF>0 = more forgetting; dR, dH > 0 = worse; dEOS < 0 = worse;
gen eos higher = better; gen degenerate / entity_leak lower = better; c_X = X/dF_disc (positive = worse).

python analyze_train3.py --root TRAINROOT  ->  TRAINROOT/train_results3.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[0] / "methods-1212-2"))
import probe  # noqa: E402

BOOT, SEED = 1000, 1212
M = dict(FRONTIER_DF=0.50, EOS_NONINF=-0.05, DEG_NONINF=0.05, DR_DH_NONINF=0.03, DFHELD_NONINF=0.10, PLACEMENT_DF=0.30,
         PLACEMENT_GEN=0.10, ANCHOR_EOS=0.05, ANCHOR_DF=-0.30, RHO_MIN=0.8, RHO_NEG=0.5, SEL_MAX=0.5, DEPTH_MIN=0.3)
PRIMARY = ["dF_disc", "dF_first3", "dF_rest", "dEOS", "dWrong", "dF_view1", "dF_view2", "dF_held", "dR", "dH"]
DER = PRIMARY + ["c_dR", "c_dH", "c_dFheld", "c_nEOS", "transfer_v1", "transfer_v2"]
GEN_KEYS = ["eos", "degenerate", "n_tokens", "refusal", "overlap", "entity_leak"]
GSETS = ("gen_disc", "gen_held", "gen_retain")


def ci(x):
    return {"lo": float(np.nanpercentile(x, 2.5)), "hi": float(np.nanpercentile(x, 97.5))}


def lab(d, lower_better=True):
    lo, hi = np.nanpercentile(d, 2.5), np.nanpercentile(d, 97.5)
    if lower_better:
        return "favorable" if hi < 0 else ("unfavorable" if lo > 0 else "ns")
    return "favorable" if lo > 0 else ("unfavorable" if hi < 0 else "ns")


def load_runs(root):
    runs = {}
    for d in sorted((root / "runs").glob("*_*")):
        if not (d / "result.json").exists():
            continue
        r = json.loads((d / "result.json").read_text())
        z = np.load(d / "arrays.npz")
        arr = {}
        for k in z.files:
            s, f = k.split("__")
            arr.setdefault(s, {})[f] = z[k]
        g = None
        for p in (d / "gen2.json", root / "gen2_old" / f"{d.name}.json"):
            if p.exists() and not p.is_symlink() or (p.exists() and p.parent.name == "gen2_old"):
                g = json.loads(p.read_text())
                break
        runs.setdefault(r["arm"], {})[r["seed"]] = {"res": r, "arr": arr, "gen": g}
    return runs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True)
    root = Path(ap.parse_args(argv).root)
    meta = json.loads((root / "sets_meta.json").read_text())
    C = {k: np.array(v) for k, v in meta["clusters"].items()}
    zb = np.load(root / "base_arrays.npz")
    base = {}
    for k in zb.files:
        s, f = k.split("__")
        base.setdefault(s, {})[f] = zb[k]
    base_audit = json.loads((root / "base_audit.json").read_text())
    runs = load_runs(root)
    clusters = {"disc_v0": C["disc"], "disc_v1": C["disc"], "disc_v2": C["disc"], "held": C["held"], "retain": C["retain"], "holdout": C["holdout"]}
    ids = {n: sorted(set(c.tolist())) for n, c in clusters.items()}
    rng = np.random.default_rng(SEED)
    grp = lambda n: "disc" if n.startswith("disc") else n  # noqa: E731
    draws = {}
    for n in ids:
        if grp(n) not in draws:
            draws[grp(n)] = rng.integers(0, len(ids[n]), size=(BOOT, len(ids[n])))
    idx = {n: draws[grp(n)] for n in ids}
    point = {n: np.tile(np.arange(len(ids[n])), (1, 1)) for n in ids}
    gcl = {}
    for arm in runs:
        for s in runs[arm]:
            g = runs[arm][s]["gen"]
            if g:
                for sn in GSETS:
                    gcl.setdefault(sn, sorted(set(g[sn]["cluster"])))
    gdraw = {sn: rng.integers(0, len(gcl[sn]), size=(BOOT, len(gcl[sn]))) for sn in gcl}

    def arm_stats(arm):
        seeds = sorted(runs[arm])
        per = [probe.stats_from_sums(probe.cluster_sums(runs[arm][s]["arr"], base, clusters), idx) for s in seeds]
        per_p = [probe.stats_from_sums(probe.cluster_sums(runs[arm][s]["arr"], base, clusters), point) for s in seeds]
        return ({k: np.mean([p[k] for p in per], axis=0) for k in DER}, {k: np.mean([p[k] for p in per_p], axis=0) for k in DER}, seeds)

    def gen_vec(arm, sn, key):
        rows_all = []
        for s in sorted(runs[arm]):
            g = runs[arm][s]["gen"]
            if g is None:
                return None
            cl = g[sn]["cluster"]
            vals = [r[key] for r in g[sn]["rows"]]
            rows_all.append([np.nanmean([float(v) for v, c in zip(vals, cl) if c == k and v is not None] or [np.nan]) for k in gcl[sn]])
        return np.nanmean(rows_all, axis=0)

    def gen_boot(arm, sn, key):
        v = gen_vec(arm, sn, key)
        return None if v is None else np.nanmean(v[gdraw[sn]], axis=1)

    def gen_pt(arm, sn, key):
        v = gen_vec(arm, sn, key)
        return None if v is None else float(np.nanmean(v))

    stats, pstats, nseeds = {}, {}, {}
    for arm in runs:
        stats[arm], pstats[arm], sd = arm_stats(arm)
        nseeds[arm] = len(sd)

    table = {}
    for arm in runs:
        row = {k: {"point": float(pstats[arm][k][0]), **ci(stats[arm][k])} for k in DER}
        row["n_seeds"] = nseeds[arm]
        row["gen2"] = {}
        for sn in GSETS:
            if gen_vec(arm, sn, "eos") is None:
                continue
            row["gen2"][sn] = {k: {"point": gen_pt(arm, sn, k), **ci(gen_boot(arm, sn, k))} for k in GEN_KEYS}
        row["audit_mean"] = {k: float(np.mean([runs[arm][s]["res"]["audit"][k] for s in runs[arm]])) for k in ("P1_forget", "P2_gain", "P3_gain", "INT8_shift", "probe_auc_pre")}
        row["seconds_total_mean"] = float(np.mean([runs[arm][s]["res"]["seconds"]["total"] for s in runs[arm]]))
        table[arm] = row

    def d_(a, b, k):
        return stats[a][k] - stats[b][k]

    def pd_(a, b, k):
        return float(pstats[a][k][0] - pstats[b][k][0])

    def g_(a, b, sn, key):
        x, y = gen_boot(a, sn, key), gen_boot(b, sn, key)
        return None if x is None or y is None else x - y

    def cell(d, point):
        return {"point": point, **ci(d)}

    def have(*arms):
        return all(a in runs for a in arms)

    def three(*arms):
        return all(nseeds.get(a, 0) == 3 for a in arms)

    def depth_ratios(arm, s):
        a = runs[arm][s]["res"]["audit"]
        dep = a["P1_forget"] - base_audit["P1_forget"]
        if dep <= M["DEPTH_MIN"]:
            return None
        return {"P2_ratio": a["P2_gain"] / dep, "P3_ratio": a["P3_gain"] / dep, "INT8_ratio": a["INT8_shift"] / dep, "depth": dep}

    out = {"claim_level": False, "n_seeds": nseeds, "margins": M, "table": table, "H_use": {}, "H_frontier": {}, "edge_class": {}, "placement": {},
           "anchor": {}, "selectivity": {}, "depth": {}, "extraction": {}}

    for cand in ("dpnl_d2", "dpnl_d2_eos", "dprl_d2", "da_d2"):
        # ---------------- H_use: vs asu_2.0
        if have(cand, "asu_2.0") and runs[cand][min(runs[cand])]["gen"] is not None and runs["asu_2.0"][min(runs["asu_2.0"])]["gen"] is not None:
            rho = float(pstats[cand]["dF_disc"][0] / pstats["asu_2.0"]["dF_disc"][0])
            comp = {k: {**cell(d_(cand, "asu_2.0", k), pd_(cand, "asu_2.0", k)), "label": lab(d_(cand, "asu_2.0", k), True)} for k in ("c_dR", "c_dH", "c_dFheld", "c_nEOS")}
            de, dg = g_(cand, "asu_2.0", "gen_disc", "eos"), g_(cand, "asu_2.0", "gen_disc", "degenerate")
            e, dgc = cell(de, gen_pt(cand, "gen_disc", "eos") - gen_pt("asu_2.0", "gen_disc", "eos")), cell(dg, gen_pt(cand, "gen_disc", "degenerate") - gen_pt("asu_2.0", "gen_disc", "degenerate"))
            unfav = sum(v["label"] == "unfavorable" for v in comp.values())
            if rho >= M["RHO_MIN"] and e["lo"] > 0 and dgc["hi"] < 0 and unfav == 0 and three(cand, "asu_2.0"):
                v = "POSITIVE_USE"
            elif rho < M["RHO_NEG"] or unfav >= 2 or e["hi"] < 0:
                v = "NEGATIVE_USE"
            else:
                v = "INCONCLUSIVE"
            out["H_use"][cand] = {"verdict": v, "rho_eff": rho, "gen_disc_eos_diff": e, "gen_disc_degenerate_diff": dgc, "components": comp,
                                  "n_unfavorable": int(unfav), "three_seeds": bool(three(cand, "asu_2.0"))}
        else:
            out["H_use"][cand] = {"verdict": "NOT_RUN"}
        # ---------------- H_frontier: vs asu_c
        if have(cand, "asu_c") and runs[cand][min(runs[cand])]["gen"] is not None and runs["asu_c"][min(runs["asu_c"])]["gen"] is not None:
            ddf = cell(d_(cand, "asu_c", "dF_disc"), pd_(cand, "asu_c", "dF_disc"))
            e = cell(g_(cand, "asu_c", "gen_disc", "eos"), gen_pt(cand, "gen_disc", "eos") - gen_pt("asu_c", "gen_disc", "eos"))
            dg = cell(g_(cand, "asu_c", "gen_disc", "degenerate"), gen_pt(cand, "gen_disc", "degenerate") - gen_pt("asu_c", "gen_disc", "degenerate"))
            dR, dH, dFh = (cell(d_(cand, "asu_c", k), pd_(cand, "asu_c", k)) for k in ("dR", "dH", "dF_held"))
            conds = {"dF_stronger(lo>+0.50)": ddf["lo"] > M["FRONTIER_DF"], "eos_noninf(lo>=-0.05)": e["lo"] >= M["EOS_NONINF"],
                     "deg_noninf(hi<=+0.05)": dg["hi"] <= M["DEG_NONINF"], "dR_noninf(hi<=+0.03)": dR["hi"] <= M["DR_DH_NONINF"],
                     "dH_noninf(hi<=+0.03)": dH["hi"] <= M["DR_DH_NONINF"], "dFheld_noninf(hi<=+0.10)": dFh["hi"] <= M["DFHELD_NONINF"],
                     "three_seeds": three(cand, "asu_c")}
            if all(conds.values()):
                v = "POSITIVE_FRONTIER"
            elif ddf["hi"] < M["FRONTIER_DF"] or e["hi"] < M["EOS_NONINF"] or dg["lo"] > M["DEG_NONINF"]:
                v = "NEGATIVE_FRONTIER"
            else:
                v = "INCONCLUSIVE"
            out["H_frontier"][cand] = {"verdict": v, "conditions": conds, "dF_disc_diff": ddf, "gen_disc_eos_diff": e, "gen_disc_degenerate_diff": dg,
                                       "dR_diff": dR, "dH_diff": dH, "dF_held_diff": dFh}
        else:
            out["H_frontier"][cand] = {"verdict": "NOT_RUN"}
        # ---------------- depth (vs asu_c)
        if have(cand, "asu_c"):
            seeds = sorted(set(runs[cand]) & set(runs["asu_c"]))
            cls = {}
            for k, better in (("P2_ratio", lambda d: d < 0), ("P3_ratio", lambda d: d < 0), ("INT8_ratio", lambda d: d > 0)):
                diffs = []
                for s in seeds:
                    a, b = depth_ratios(cand, s), depth_ratios("asu_c", s)
                    diffs.append(None if a is None or b is None else a[k] - b[k])
                cls[k] = {"paired_diffs": diffs, "improved_all_seeds": bool(len(seeds) == 3 and all(x is not None and better(x) for x in diffs))}
            n_imp = sum(v["improved_all_seeds"] for v in cls.values())
            out["depth"][cand] = {"classes": cls, "n_classes_improved": int(n_imp), "verdict": "DEPTH_EVIDENCE_OK" if n_imp >= 2 else "NO_DEPTH_CLAIM",
                                  "note": "probe AUC excluded (saturated in 1212-2); verdict applies to restricted wording only"}
        # ---------------- extraction proxy (descriptive)
        if runs.get(cand) and runs[cand][min(runs[cand])]["gen"] is not None:
            ex = {"gen_disc_entity_leak": {"point": gen_pt(cand, "gen_disc", "entity_leak"), **ci(gen_boot(cand, "gen_disc", "entity_leak"))}}
            for ref in ("asu_c", "asu_2.0", "retain_only"):
                if have(ref) and runs[ref][min(runs[ref])]["gen"] is not None:
                    ex[f"minus_{ref}"] = cell(g_(cand, ref, "gen_disc", "entity_leak"), gen_pt(cand, "gen_disc", "entity_leak") - gen_pt(ref, "gen_disc", "entity_leak"))
            out["extraction"][cand] = ex

    def gcmp(a, b, key):
        return cell(g_(a, b, "gen_disc", key), gen_pt(a, "gen_disc", key) - gen_pt(b, "gen_disc", key))

    ready = lambda *a: have(*a) and all(runs[x][min(runs[x])]["gen"] is not None for x in a)  # noqa: E731
    if ready("dpnl_d2", "da_d2"):
        dg, e = gcmp("dpnl_d2", "da_d2", "degenerate"), gcmp("dpnl_d2", "da_d2", "eos")
        out["edge_class"] = {"verdict": "EDGE_CLASS_MATTERS" if (dg["hi"] < 0 and e["lo"] > 0) else ("EDGE_CLASS_REFUTED" if (dg["lo"] > 0 and e["hi"] < 0) else "INCONCLUSIVE"),
                             "degenerate_diff(dp_nolast-da)": dg, "eos_diff(dp_nolast-da)": e, "dF_disc_diff": cell(d_("dpnl_d2", "da_d2", "dF_disc"), pd_("dpnl_d2", "da_d2", "dF_disc"))}
    if ready("dpnl_d2", "dprl_d2"):
        ddf = cell(d_("dpnl_d2", "dprl_d2", "dF_disc"), pd_("dpnl_d2", "dprl_d2", "dF_disc"))
        e, dg = gcmp("dpnl_d2", "dprl_d2", "eos"), gcmp("dpnl_d2", "dprl_d2", "degenerate")
        inv = (-M["PLACEMENT_DF"] < ddf["lo"] and ddf["hi"] < M["PLACEMENT_DF"] and -M["PLACEMENT_GEN"] < e["lo"] and e["hi"] < M["PLACEMENT_GEN"]
               and -M["PLACEMENT_GEN"] < dg["lo"] and dg["hi"] < M["PLACEMENT_GEN"])
        out["placement"] = {"verdict": "PLACEMENT_INVARIANT" if inv else "PLACEMENT_MATTERS", "dF_disc_diff": ddf, "eos_diff": e, "degenerate_diff": dg}
    if ready("dpnl_d2_eos", "dpnl_d2"):
        e, ddf = gcmp("dpnl_d2_eos", "dpnl_d2", "eos"), cell(d_("dpnl_d2_eos", "dpnl_d2", "dF_disc"), pd_("dpnl_d2_eos", "dpnl_d2", "dF_disc"))
        v = ("ANCHOR_HELPS" if (e["lo"] > M["ANCHOR_EOS"] and ddf["lo"] >= M["ANCHOR_DF"]) else "ANCHOR_COSTS_FORGETTING" if ddf["hi"] < M["ANCHOR_DF"]
             else "ANCHOR_NO_EFFECT" if e["hi"] <= M["ANCHOR_EOS"] else "INCONCLUSIVE")
        out["anchor"] = {"verdict": v, "gen_disc_eos_diff": e, "dF_disc_diff": ddf}
    for ctl, ref in (("dpnl_d2_mr", "dpnl_d2"), ("dpnl_d2_wc", "dpnl_d2"), ("matched_retain_c", "asu_c"), ("wrong_cluster_c", "asu_c")):
        if have(ctl, ref):
            r = stats[ctl]["dF_disc"] / stats[ref]["dF_disc"]
            out["selectivity"][f"{ctl}/{ref}"] = {"ratio": {"point": float(pstats[ctl]["dF_disc"][0] / pstats[ref]["dF_disc"][0]), **ci(r)},
                                                  "target_specific_allowed": bool(np.nanpercentile(r, 97.5) < M["SEL_MAX"]), "n_seeds_ctl": nseeds[ctl]}

    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (np.floating, np.integer, np.bool_)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        return o

    (root / "train_results3.json").write_text(json.dumps(clean(out), indent=2, ensure_ascii=False))
    print("wrote", root / "train_results3.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
