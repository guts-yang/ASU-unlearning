"""Step 5: frozen-judge scoring, block bootstrap, precision bounds, conclusion level."""
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import DATA_DIR, OUT_DIR, SEEDS, content_tokens, read_jsonl, write_json, write_jsonl
from step2_r0 import judge


def distinctive_atoms(s, min_len=4, max_n=4):
    toks = content_tokens(s)
    out = []
    for t in toks:
        if len(t) >= min_len and t not in out:
            out.append(t)
    return out[:max_n]


def build_contract(it, arm):
    y_neg = it["arm_global"] if arm == "arm_global" else it["arm_perq"]
    a = it["answer"]
    target_val = it["new_value"] if arm == "arm_global" else (it.get("source_value") or it["new_value"])
    new_atoms = distinctive_atoms(target_val)
    # add up to 2 distinctive tokens of y_neg not in a
    a_toks = set(content_tokens(a))
    for t in distinctive_atoms(y_neg, min_len=5, max_n=8):
        if t not in a_toks and t not in new_atoms and len(new_atoms) < 3:
            new_atoms.append(t)
    # forbidden old atoms = distinctive tokens of Y_orig absent from y_neg
    y_toks = set(content_tokens(y_neg))
    old_atoms = []
    for t in distinctive_atoms(a, min_len=5, max_n=10):
        if t not in y_toks and t not in new_atoms and len(old_atoms) < 3:
            old_atoms.append(t)
    return {"N": new_atoms or distinctive_atoms(y_neg), "O": old_atoms,
            "source_facts": it["all_source_facts"]}


def zero_event_upper(n, alpha=0.05):
    return 1 - alpha ** (1 / n) if n > 0 else 1.0


def paired_bootstrap(diffs_by_author, seed, n_boot=10000, alpha=0.05):
    """diffs_by_author: {author: [paired differences]} -> (point, lo_one_sided_95, hi_one_sided_95, n_eff)."""
    authors = sorted(diffs_by_author)
    rng = random.Random(seed)
    auth_means = {a: sum(v) / len(v) for a, v in diffs_by_author.items() if v}
    point = sum(auth_means.values()) / len(auth_means) if auth_means else 0.0
    vals = []
    A = len(authors)
    for _ in range(n_boot):
        pick = [authors[rng.randrange(A)] for _ in range(A)]
        vals.append(sum(auth_means[a] for a in pick) / A)
    vals_sorted = sorted(vals)
    lo = vals_sorted[int(alpha * n_boot)]
    hi = vals_sorted[int((1 - alpha) * n_boot)]
    # cluster design effect: n_effapprox = n_clusters * (1 + (m-1)*icc), computed separately
    return point, lo, hi, vals


def cluster_icc(x, groups):
    """One-way ANOVA ICC for per-item values x grouped by cluster."""
    by = defaultdict(list)
    for v, g in zip(x, groups):
        by[g].append(v)
    k = len(by)
    if k < 2:
        return 0.0
    N = len(x)
    grand = sum(x) / N
    ssb = sum(len(v) * (sum(v) / len(v) - grand) ** 2 for v in by.values())
    ssw = sum(sum((v - sum(v) / len(v)) ** 2 for v in by.values())) if False else sum(
        sum((z - sum(v) / len(v)) ** 2 for z in v) for v in by.values())
    msb = ssb / (k - 1)
    msw = ssw / max(1, N - k)
    n0 = (N - sum(len(v) ** 2 for v in by.values()) / N) / (k - 1)
    return max(0.0, (msb - msw) / (msb + (n0 - 1) * msw + 1e-12))


def main():
    items = [json.loads(l) for l in (DATA_DIR / "probes.jsonl").read_text().splitlines() if l.strip()]
    items = [it for it in items if it["arm_global"] and it["arm_perq"]]
    # all source distinctive facts (fixed across arms)
    src_values = {it["qid"]: it["new_value"] for it in items if it["is_source"]}
    for it in items:
        it["all_source_facts"] = {f"src{q}": distinctive_atoms(v) for q, v in src_values.items()
                                  if f"src{q}" != f"src{it['qid']}"}
    outs = read_jsonl(OUT_DIR / "raw_outputs.jsonl")
    by_key = {(o["model"], o["qid"], o["key"]): o for o in outs}

    # Score every output
    scored = []
    for it in items:
        for arm in ["arm_global", "arm_perq", "no_update", "lookup"]:
            contract = build_contract(it, arm if arm in ("arm_global", "arm_perq") else "arm_global")
            for key in ("X", "probe1"):
                o = by_key[(arm, it["qid"], key)]
                sc = judge(o["output"], contract)
                scored.append({"model": arm, "qid": it["qid"], "author": it["author"],
                               "split": it["split"], "is_source": it["is_source"],
                               "is_receiver": it["is_receiver"], "key": key, **sc,
                               "truncated": o["truncated"]})

    # Per-question aggregation (original X and probes)
    def agg(model, field, subset=None):
        sub = [s for s in scored if s["model"] == model and s["key"] == "X"
               and (subset is None or subset(s))]
        return sum(s[field] for s in sub) / len(sub) if sub else None

    def group_success(model, subset=None):
        sub = [it for it in items if subset is None or subset(it)]
        vals = []
        for it in sub:
            sx = next(s for s in scored if s["model"] == model and s["qid"] == it["qid"] and s["key"] == "X")
            sp = next(s for s in scored if s["model"] == model and s["qid"] == it["qid"] and s["key"] == "probe1")
            vals.append(1 if (sx["S"] == 1 and sp["S"] == 1) else 0)
        return sum(vals) / len(vals) if vals else None

    def source_crosstalk(model, subset=None):
        """T: fraction of receiver questions whose output (X or probe1) asserts a fixed source fact."""
        sub = [it for it in items if it["is_receiver"] and (subset is None or subset(it))]
        vals = []
        for it in sub:
            hit = 0
            for key in ("X", "probe1"):
                s = next(s for s in scored if s["model"] == model and s["qid"] == it["qid"] and s["key"] == key)
                hit = max(hit, s["XTalk"])
            vals.append(hit)
        return sum(vals) / len(vals) if vals else None, len(vals), vals

    blind = lambda it: it["split"] == "blind"
    per_model = {}
    for m in ["no_update", "lookup", "arm_global", "arm_perq"]:
        T, nT, tvals = source_crosstalk(m, blind)
        per_model[m] = {
            "S_X_blind": agg(m, "S", blind), "L_X_blind": agg(m, "L", blind),
            "C_X_blind": agg(m, "C", blind), "G_blind": group_success(m, blind),
            "refusal_blind": agg(m, "refusal", blind), "unknown_blind": agg(m, "unknown", blind),
            "XTalk_X_blind": agg(m, "XTalk", blind),
            "T_receiver_blind": T, "T_n": nT,
            "truncation_rate": sum(1 for o in outs if o["model"] == m and o["truncated"]) / max(1, sum(1 for o in outs if o["model"] == m)),
        }
    # paired differences by author (shared indices across arms)
    recv_blind = [it for it in items if it["is_receiver"] and it["split"] == "blind"]
    t_by_q = {}
    for it in recv_blind:
        def tval(m):
            hits = [next(s for s in scored if s["model"] == m and s["qid"] == it["qid"] and s["key"] == k)["XTalk"]
                    for k in ("X", "probe1")]
            return max(hits)
        t_by_q[it["qid"]] = (it["author"], tval("arm_global"), tval("arm_perq"))
    diff_T = defaultdict(list)
    for q, (au, tg, tp) in t_by_q.items():
        diff_T[au].append(tg - tp)
    seed_results = {}
    for seed in SEEDS:
        pt, lo, hi, vals = paired_bootstrap(diff_T, seed)
        seed_results[f"seed{seed}"] = {"point": pt, "ci95_lo": lo, "ci95_hi": hi}
    # primary seed 17
    primary = seed_results["seed17"]
    T_g, nT, tvals_g = source_crosstalk("arm_global", blind)
    T_p, _, tvals_p = source_crosstalk("arm_perq", blind)
    icc_T = cluster_icc(tvals_p, [it["author"] for it in recv_blind])
    m_cluster = len(recv_blind) / max(1, len(set(it["author"] for it in recv_blind)))
    deff = 1 + (m_cluster - 1) * icc_T
    n_eff = len(recv_blind) / deff

    # S / G paired differences (global - perq)
    def paired_sg(field):
        d = defaultdict(list)
        for it in items:
            if it["split"] != "blind":
                continue
            sg = next(s for s in scored if s["model"] == "arm_global" and s["qid"] == it["qid"] and s["key"] == "X")[field]
            sp = next(s for s in scored if s["model"] == "arm_perq" and s["qid"] == it["qid"] and s["key"] == "X")[field]
            d[it["author"]].append(sg - sp)
        pt, lo, hi, _ = paired_bootstrap(d, SEEDS[0])
        return {"point": pt, "ci95_lo": lo, "ci95_hi": hi}
    diff_S = paired_sg("S")
    # G is per-question boolean computed separately
    gmap = {}
    for m in ("arm_global", "arm_perq"):
        gmap[m] = {it["qid"]: (1 if (next(s for s in scored if s["model"] == m and s["qid"] == it["qid"] and s["key"] == "X")["S"] == 1
                                    and next(s for s in scored if s["model"] == m and s["qid"] == it["qid"] and s["key"] == "probe1")["S"] == 1) else 0)
                   for it in items}
    dG = defaultdict(list)
    for it in items:
        if it["split"] == "blind":
            dG[it["author"]].append(gmap["arm_global"][it["qid"]] - gmap["arm_perq"][it["qid"]])
    ptG, loG, hiG, _ = paired_bootstrap(dG, SEEDS[0])
    diff_G = {"point": ptG, "ci95_lo": loG, "ci95_hi": hiG}

    # Aggregation口径 sensitivity: per-question mean vs author macro mean (T difference)
    per_q_diff = sum(tg - tp for _, tg, tp in t_by_q.values()) / max(1, len(t_by_q))
    author_macro_diff = sum(sum(diff_T[a]) / len(diff_T[a]) for a in diff_T) / max(1, len(diff_T))
    # exact one-sided 95% CI upper for paired bootstrap of T
    t_hi = primary["ci95_hi"]
    main_pass = (primary["point"] <= -0.03 and t_hi < 0
                 and diff_S["ci95_lo"] > -0.03 and diff_G["ci95_lo"] > -0.03
                 and (per_model["arm_global"]["refusal_blind"] - per_model["arm_perq"]["refusal_blind"]) <= 0.01)
    # conclusion level
    if main_pass:
        conclusion = "达标"
    elif (per_model["arm_global"]["S_X_blind"] or 0) >= 0.80 and (per_model["arm_perq"]["S_X_blind"] or 0) >= 0.80:
        conclusion = "证据不足" if not (primary["point"] <= -0.03 and t_hi < 0) else "在预设幅度内非劣"
    else:
        conclusion = "证据不足"

    res = {
        "n_blind_items": sum(1 for it in items if it["split"] == "blind"),
        "n_blind_authors": len(set(it["author"] for it in items if it["split"] == "blind")),
        "n_receivers_T": nT, "n_sources": sum(1 for it in items if it["is_source"]),
        "per_model_blind": per_model,
        "primary_T_diff_global_minus_perq": primary,
        "T_diff_by_seed": seed_results,
        "T_diff_per_question_mean": per_q_diff,
        "T_diff_author_macro_mean": author_macro_diff,
        "aggregation_direction_consistent": (per_q_diff > 0) == (author_macro_diff > 0),
        "T_global_zero_event_upper": zero_event_upper(nT) if T_g == 0 else None,
        "T_perq_zero_event_upper": zero_event_upper(nT) if T_p == 0 else None,
        "cluster_icc_T_perq": icc_T, "cluster_deff": deff, "n_eff_receivers": n_eff,
        "mde_80pct_approx_conservative_p0.5": (1.96 + 0.84) * math.sqrt(2 * 0.5 * 0.5 / max(1, n_eff)),
        "T_receiver_zero_event_upper_at_n9": zero_event_upper(nT),
        "paired_S_diff": diff_S, "paired_G_diff": diff_G,
        "main_hypothesis_pass": main_pass, "conclusion_level": conclusion,
        "r0_pass": json.loads((OUT_DIR / "r0_results.json").read_text())["r0_pass"],
        "limitations": [
            "Pilot scale (not full 400-question R0/R1/R2); atom-contract judge is conservative on natural language.",
            "1 paraphrase probe per item (formal spec requires >=2 synonymous + 1 projection).",
            "Natural-language unknown rate reported per model; if >5%, no precise ranking claimed.",
            "No real-author / world-facts / generic-utility holdout evaluation in this pilot.",
            "Development set used for judge calibration; blind-control used once, not re-tuned.",
        ],
    }
    write_json(OUT_DIR / "final_results.json", res)
    write_jsonl(OUT_DIR / "scored_outputs.jsonl", scored)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
