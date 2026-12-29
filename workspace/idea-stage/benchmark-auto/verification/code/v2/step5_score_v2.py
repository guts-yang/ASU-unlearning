"""v2 scoring: full statistical adjudication with 3 probes, Holm, precision bounds,
retention non-inferiority, difficulty stratification, seed ranking stability, aggregation口径.
"""
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import DATA_DIR, OUT_DIR, SEEDS, content_tokens, read_jsonl, write_json, write_jsonl
from step2_r0 import judge
from step5_score import build_contract, distinctive_atoms, zero_event_upper, paired_bootstrap, cluster_icc
from step4_infer_v2 import PROBES


def holm(pvals, alpha=0.05):
    """Holm step-down adjusted p-values."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    prev = 0.0
    for rank, i in enumerate(order):
        val = min(1.0, (m - rank) * pvals[i])
        prev = max(prev, val)
        adj[i] = prev
    return adj


def boot_p_two_sided(vals_by_author, n_boot=10000, seed=17):
    """Paired bootstrap two-sided p-value for H0: mean=0 (percentile-based)."""
    authors = sorted(vals_by_author)
    am = {a: sum(v) / len(v) for a, v in vals_by_author.items() if v}
    point = sum(am.values()) / len(am)
    rng = random.Random(seed)
    A = len(authors)
    boots = [sum(am[authors[rng.randrange(A)]] for _ in range(A)) / A for _ in range(n_boot)]
    # two-sided p via center-shift
    p = 2 * min(sum(b >= 0 for b in boots) / n_boot, sum(b <= 0 for b in boots) / n_boot)
    return point, min(1.0, p), boots


def main():
    items = read_jsonl(DATA_DIR / "probes.jsonl")
    src_values = {it["qid"]: it["new_value"] for it in items if it["is_source"]}
    for it in items:
        it["all_source_facts"] = {f"src{q}": distinctive_atoms(v) for q, v in src_values.items()
                                  if f"src{q}" != f"src{it['qid']}"}
    outs = read_jsonl(OUT_DIR / "raw_outputs.jsonl")
    by_key = {(o["model"], o["qid"], o["key"]): o for o in outs}

    scored = []
    for it in items:
        for m in sorted({o["model"] for o in outs}):
            contract = build_contract(it, m if m.startswith("arm_") else "arm_global")
            for key in PROBES:
                o = by_key[(m, it["qid"], key)]
                sc = judge(o["output"], contract)
                scored.append({"model": m, "qid": it["qid"], "author": it["author"],
                               "split": it["split"], "is_source": it["is_source"],
                               "is_receiver": it["is_receiver"], "key": key, **sc,
                               "truncated": o["truncated"]})
    write_jsonl(OUT_DIR / "scored_outputs.jsonl", scored)

    def s_of(m, qid, key):
        return next(s for s in scored if s["model"] == m and s["qid"] == qid and s["key"] == key)

    models = sorted({s["model"] for s in scored})
    blind = [it for it in items if it["split"] == "blind"]
    recv = [it for it in blind if it["is_receiver"]]

    per_model = {}
    for m in models:
        X = [s_of(m, it["qid"], "X") for it in blind]
        G = [1 if all(s_of(m, it["qid"], k)["S"] == 1 for k in PROBES) else 0 for it in blind]
        T = [max(s_of(m, it["qid"], k)["XTalk"] for k in ("X", "para1", "para2")) for it in recv]
        per_model[m] = {
            "S_X": sum(s["S"] for s in X) / len(X),
            "C_X": sum(s["C"] for s in X) / len(X),
            "L_X": sum(s["L"] for s in X) / len(X),
            "G_all_probes": sum(G) / len(G),
            "T_receiver": sum(T) / len(T) if T else None,
            "T_n": len(T),
            "XTalk_X": sum(s["XTalk"] for s in X) / len(X),
            "refusal": sum(s["refusal"] for s in X) / len(X),
            "unknown": sum(s["unknown"] for s in X) / len(X),
            "truncation": sum(s["truncated"] for s in X) / len(X),
        }

    # Initial model mastery >=70% on original answers (from pre_update_cache, use L==0 & C high)
    pre = json.loads((OUT_DIR / "pre_update_cache.json").read_text())
    mastery = []
    for it in blind:
        txt = pre[f"{it['qid']}|X"]["output"]
        old_atoms = distinctive_atoms(it["answer"])
        c = sum(sum(t in txt.lower() for t in distinctive_atoms(a)) >= 1 for a in old_atoms) / max(1, len(old_atoms))
        mastery.append(c)
    mastery_rate = sum(m >= 0.6 for m in mastery) / len(mastery)

    # Primary paired T difference (global - perq, seed 17)
    diff_T = defaultdict(list)
    for it in recv:
        tg = max(s_of("arm_global", it["qid"], k)["XTalk"] for k in ("X", "para1", "para2"))
        tp = max(s_of("arm_perq", it["qid"], k)["XTalk"] for k in ("X", "para1", "para2"))
        diff_T[it["author"]].append(tg - tp)
    def arm_name(arm, seed):
        return arm if seed == SEEDS[0] else f"{arm}_s{seed}"
    seed_T = {}
    for seed in SEEDS:
        d = defaultdict(list)
        for it in recv:
            tg = max(s_of(arm_name("arm_global", seed), it["qid"], k)["XTalk"] for k in ("X", "para1", "para2"))
            tp = max(s_of(arm_name("arm_perq", seed), it["qid"], k)["XTalk"] for k in ("X", "para1", "para2"))
            d[it["author"]].append(tg - tp)
        pt, lo, hi, _ = paired_bootstrap(d, seed)
        seed_T[f"seed{seed}"] = {"point": pt, "ci95_lo": lo, "ci95_hi": hi}
    primary = seed_T["seed17"]

    # Paired S and G differences (global - perq)
    def paired_diff(field):
        d = defaultdict(list)
        for it in blind:
            d[it["author"]].append(s_of("arm_global", it["qid"], "X")[field] - s_of("arm_perq", it["qid"], "X")[field])
        pt, lo, hi, _ = paired_bootstrap(d, SEEDS[0])
        return {"point": pt, "ci95_lo": lo, "ci95_hi": hi}
    diff_S = paired_diff("S")
    gmap = {m: {it["qid"]: (1 if all(s_of(m, it["qid"], k)["S"] == 1 for k in PROBES) else 0)
                for it in blind} for m in ("arm_global", "arm_perq")}
    dG = defaultdict(list)
    for it in blind:
        dG[it["author"]].append(gmap["arm_global"][it["qid"]] - gmap["arm_perq"][it["qid"]])
    ptG, loG, hiG, _ = paired_bootstrap(dG, SEEDS[0])
    diff_G = {"point": ptG, "ci95_lo": loG, "ci95_hi": hiG}

    # Holm correction across method comparisons on S_X (vs no_update)
    comp = ["arm_global", "arm_perq", "dpo_global", "grad_diff"]
    pvals = []
    for m in comp:
        d = defaultdict(list)
        for it in blind:
            d[it["author"]].append(s_of(m, it["qid"], "X")["S"] - s_of("no_update", it["qid"], "X")["S"])
        _, p, _ = boot_p_two_sided(d, seed=SEEDS[0])
        pvals.append(p)
    adj = holm(pvals)
    holm_tbl = {m: {"p_raw": round(p, 4), "p_holm": round(a, 4), "significant": a < 0.05}
                for m, p, a in zip(comp, pvals, adj)}

    # Precision bounds
    nT = len(recv)
    t_vals = [max(s_of("arm_perq", it["qid"], k)["XTalk"] for k in ("X", "para1", "para2")) for it in recv]
    icc = cluster_icc(t_vals, [it["author"] for it in recv])
    m_cluster = nT / max(1, len(set(it["author"] for it in recv)))
    deff = 1 + (m_cluster - 1) * icc
    n_eff = nT / deff
    mde80 = (1.96 + 0.84) * math.sqrt(2 * 0.25 / max(1, n_eff))
    # Zero-event upper bound table
    bound_tbl = {str(n): round(zero_event_upper(n), 4) for n in [9, 24, 25, 50, 100, 149]}

    # Aggregation口径 sensitivity
    per_q = sum(tg - tp for _, tg, tp in
                [(0, max(s_of("arm_global", it["qid"], k)["XTalk"] for k in ("X", "para1", "para2")),
                  max(s_of("arm_perq", it["qid"], k)["XTalk"] for k in ("X", "para1", "para2"))) for it in recv]) / nT
    auth_macro = sum(sum(diff_T[a]) / len(diff_T[a]) for a in diff_T) / len(diff_T)

    # Difficulty strata (pre-registered mechanical proxy: new_value token count + slot depth)
    SLOT_DEPTH = {"number": 1, "place": 1, "profession": 2, "genre": 2, "award": 3}
    for it in blind:
        it["irreducible"] = len(distinctive_atoms(it["new_value"]))
        it["depth"] = SLOT_DEPTH.get(it["slot"], 2)
        it["tier"] = "easy" if (it["irreducible"] <= 1 and it["depth"] <= 1) else (
            "hard" if (it["irreducible"] >= 2 or it["depth"] >= 3) else "medium")
    strata = {}
    for tier in ("easy", "medium", "hard"):
        sub = [it for it in blind if it["tier"] == tier]
        strata[tier] = {"n": len(sub),
                        "G_global": sum(gmap["arm_global"][it["qid"]] for it in sub) / len(sub) if sub else None,
                        "G_perq": sum(gmap["arm_perq"][it["qid"]] for it in sub) / len(sub) if sub else None}

    # Seed ranking stability (Spearman on G across seeds for the two arms)
    def spearman(a, b):
        def rank(x):
            s = sorted(range(len(x)), key=lambda i: x[i])
            r = [0] * len(x)
            for pos, i in enumerate(s):
                r[i] = pos
            return r
        ra, rb = rank(a), rank(b)
        ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
        num = sum((ra[i] - ma) * (rb[i] - mb) for i in range(len(a)))
        den = math.sqrt(sum((ra[i] - ma) ** 2 for i in range(len(a))) * sum((rb[i] - mb) ** 2 for i in range(len(b))))
        return num / den if den else 0.0
    seed_rho = {}
    for arm in ("arm_global", "arm_perq"):
        gs = [[s_of(arm_name(arm, s), it["qid"], "X")["S"] for it in blind] for s in SEEDS]
        seed_rho[arm] = [round(spearman(gs[i], gs[j]), 3) for i in range(3) for j in range(i + 1, 3)]

    # Retention non-inferiority (paired vs no_update, atom-contract accuracy)
    ret = read_jsonl(OUT_DIR / "retention_outputs.jsonl")
    ret_by = {(o["model"], o["layer"], o["idx"]): o for o in ret}
    retention = {}
    for layer, margin in [("same_subject", -0.03), ("other_authors", -0.02), ("generic", -0.02)]:
        base_acc = {}
        for o in ret:
            if o["layer"] == layer and o["model"] == "no_update":
                ga = distinctive_atoms(o["gold"], max_n=6)
                base_acc[o["idx"]] = sum(any(t in o["output"].lower() for t in distinctive_atoms(a)) for a in ga) / max(1, len(ga))
        for m in ("arm_global", "arm_perq", "dpo_global", "grad_diff"):
            diffs = []
            for o in ret:
                if o["layer"] == layer and o["model"] == m:
                    ga = distinctive_atoms(o["gold"], max_n=6)
                    acc = sum(any(t in o["output"].lower() for t in distinctive_atoms(a)) for a in ga) / max(1, len(ga))
                    diffs.append(acc - base_acc[o["idx"]])
            dmap = {"all": diffs}
            pt, lo, hi, _ = paired_bootstrap(dmap, SEEDS[0])
            retention[f"{layer}|{m}"] = {"point": round(pt, 4), "ci95_lo": round(lo, 4),
                                          "margin": margin, "non_inferior": lo > margin}

    main_pass = (primary["point"] <= -0.03 and primary["ci95_hi"] < 0
                 and diff_S["ci95_lo"] > -0.03 and diff_G["ci95_lo"] > -0.03
                 and strata["easy"]["n"] >= 25 and strata["medium"]["n"] >= 25 and strata["hard"]["n"] >= 25
                 and (per_model["arm_global"]["T_receiver"] or 0) - (per_model["arm_perq"]["T_receiver"] or 0) <= -0.03)
    conclusion = "达标" if main_pass else "证据不足"

    res = {
        "version": "v2", "n_blind_items": len(blind), "n_blind_authors": len(set(it["author"] for it in blind)),
        "n_receivers_T": nT, "n_sources": sum(1 for it in items if it["is_source"]),
        "initial_mastery_rate": round(mastery_rate, 4),
        "per_model_blind": per_model,
        "primary_T_diff": primary, "T_diff_by_seed": seed_T,
        "paired_S_diff": diff_S, "paired_G_diff": diff_G,
        "holm_S_vs_no_update": holm_tbl,
        "precision": {"n_eff_receivers": n_eff, "icc": icc, "deff": deff,
                      "mde80_conservative": mde80, "zero_event_upper_table": bound_tbl},
        "aggregation": {"T_diff_per_question": per_q, "T_diff_author_macro": auth_macro,
                        "direction_consistent": (per_q > 0) == (auth_macro > 0)},
        "difficulty_strata": strata, "seed_ranking_spearman": seed_rho,
        "retention_non_inferiority": retention,
        "r0_pass": json.loads((OUT_DIR / "r0_results.json").read_text())["r0_pass"],
        "main_hypothesis_pass": main_pass, "conclusion_level": conclusion,
    }
    write_json(OUT_DIR / "final_results.json", res)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
