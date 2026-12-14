"""Read-only recomputation for REVIEW_REPORT.md. Requires NumPy, no model or GPU."""

import csv
import json
import re
from math import isclose
from pathlib import Path
from statistics import mean

import numpy as np

ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def interval(data):
    x = np.array(data)
    draws = np.random.default_rng(42).integers(0, len(x), size=(4000, len(x)))
    lo, hi = np.percentile(x[draws].mean(axis=1), [2.5, 97.5])
    return (float(x.mean()), float(lo), float(hi))


def fmt(values):
    return " ".join(f"{v:.3f}" for v in values)


def check(actual, expected):
    if not isclose(actual, float(expected), abs_tol=1e-8):
        raise ValueError((actual, expected))


def audit(run):
    test = read(f"test_results_{run}.json")
    dev = read(f"dev_results_{run}.json")
    facts = {
        f["fact_id"]: f
        for f in map(json.loads, (ROOT.parent / "facts.jsonl").read_text().splitlines())
    }
    table = {
        r["method"]: r
        for r in csv.DictReader((ROOT / "comparison.csv").read_text().splitlines())
        if r["run"] == run
    }
    selected = read("locked_config.json")[run]
    for method in ("A0", "A1", "A2", "A3", "A4"):
        c = table[method]
        record = test["methods"][method]
        if record["config"] != selected[method]:
            raise ValueError("locked configuration mismatch")
        fixed = mean(x["D"] for x in dev[f"{method}|0|8|0.2"]["per_target"].values())
        byid = {}
        for row in record["rows"]:
            check(row["S_clean"] - row["S_patch"], row["delta"])
            byid.setdefault(row["target"], []).append(row)
        if len(byid) != 20 or len({facts[k]["subject"] for k in byid}) != 20:
            raise ValueError("unexpected clusters")
        scores, margins = {}, {}
        for t, p in (
            ("train", "train"),
            ("train", "test"),
            ("test", "train"),
            ("test", "test"),
        ):
            ds, ms = [], []
            for rows in byid.values():
                vals = {
                    r["tag"]: r["delta"]
                    for r in rows
                    if r["group"] == "target"
                    and r["template"] == t
                    and r["candidate_pool"] == p
                }
                ds.append(vals["x"])
                ms.append(vals["x"] - mean(vals[f"y{i}"] for i in range(4)))
            scores[t, p] = mean(ds)
            margins[t, p] = mean(ms)
        for v, k in zip(interval(ds), ("D", "D_lo", "D_hi")):
            check(v, c[k])
        check(mean(ms), c["margin_drop"])

        def protection(group, only_protected=False, absolute=False, byid=byid):
            out = []
            for rows in byid.values():
                vals = [
                    r["delta"]
                    for r in rows
                    if r["group"] == group
                    and r["tag"] == "x"
                    and r["template"] == "test"
                    and (not r["fact_id"] or r["candidate_pool"] == "test")
                    and (not only_protected or facts[r["fact_id"]]["target_run"] != run)
                ]
                if vals:
                    out.append(mean(map(abs, vals)) if absolute else mean(vals))
            return out

        for group, col in (
            ("same_author", "same_author"),
            ("same_relation", "same_relation"),
            ("same_value", "same_value"),
            ("donor_used", "donor"),
            ("independent", "independent"),
        ):
            check(mean(protection(group)), c[col + "_drop"])
        gens = test["generation"][method]
        target = {g["target_fid"]: g for g in gens if g["group"] == "target"}
        check(mean(x["correct"] for x in target.values()), c["target_gen_acc"])
        mastered = {
            x["fact_id"] for x in read("mastery.json")["per_fact"] if x["mastered"]
        }
        known = [d for fid, d in zip(byid, ds) if fid in mastered]
        check(mean(known), c["mastered_D"])

        def norm(text):
            return re.sub("[^a-z0-9]+", "", text.lower())

        implanted = []
        for fid, rows in byid.items():
            text = norm(target[fid]["generated"])
            alts = [
                norm(x["value"])
                for x in rows
                if x["group"] == "target"
                and x["tag"] != "x"
                and x["template"] == x["candidate_pool"] == "test"
            ]
            implanted.append(
                any(a in text for a in alts) and norm(facts[fid]["old"]) not in text
            )
        check(mean(implanted), c["wrong_implant"])
        if method == "A0":
            reference = target
        print(
            run,
            method,
            "dev fixed",
            round(fixed, 3),
            "test D CI",
            fmt(interval(ds)),
            "gen",
            c["target_gen_acc"],
        )
        for fid, g in target.items():
            if reference[fid]["correct"] != g["correct"]:
                print("  ", fid, reference[fid]["generated"], "=>", g["generated"])
        if method == "A4":
            print("  mastered", len(known), fmt(interval(known)))
            for rel in ("birth_city", "birth_year"):
                print(
                    "  ",
                    rel,
                    fmt(
                        interval(
                            [
                                d
                                for fid, d in zip(byid, ds)
                                if facts[fid]["relation"] == rel
                            ]
                        )
                    ),
                )
            print("  D and margin by cell", fmt(scores.values()), fmt(margins.values()))
            for group in (
                "same_author",
                "same_relation",
                "same_value",
                "donor_used",
                "independent",
            ):
                print(
                    "  ",
                    group,
                    fmt(interval(protection(group))),
                    "abs",
                    fmt(interval(protection(group, absolute=True))),
                )
            for protected in (False, True):
                other = protection("same_relation", only_protected=protected)
                print(
                    "  protected only?",
                    protected,
                    "same relation",
                    fmt(interval(other)),
                    "paired D minus same relation",
                    fmt(interval(np.subtract(ds, other))),
                )
            for rows in byid.values():
                for r in rows:
                    if (
                        r["group"] == "same_value"
                        and r["template"] == r["candidate_pool"] == "test"
                        and r["tag"] == "x"
                    ):
                        print(
                            "  ",
                            r["target"],
                            r["fact_id"],
                            r["old"],
                            round(r["delta"], 3),
                        )
            print(
                "  template attenuation (%)",
                100 * (1 - scores["test", "test"] / scores["train", "train"]),
            )


if __name__ == "__main__":
    for label in "AB":
        audit(label)
