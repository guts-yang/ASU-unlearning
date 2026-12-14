"""Read-only analysis of completed activation shards. Python + NumPy only."""

import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

from build import ANCHORS, FOILS, HERE
from decompose import KEYS, components

SITES = ("prompt", "answer", "suffix")
NAMES = ("U", "S", "R", "I")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def dump(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def norm(a):
    return np.linalg.norm(a, axis=-1)


def cos(a, b):
    den = norm(a) * norm(b)
    return np.divide(
        (a * b).sum(axis=-1), den, out=np.full_like(den, np.nan), where=den > 1e-12
    ).clip(-1, 1)


def rows_for_layers(meta, metrics):
    for s, site in enumerate(SITES):
        for layer in range(next(iter(metrics.values())).shape[1]):
            yield {
                **meta,
                "site": site,
                "layer": layer,
                **{k: float(v[s, layer]) for k, v in metrics.items()},
            }


def load(out):
    cfg = json.loads((out / "config.json").read_text())
    checks = json.loads((out / "complete.json").read_text())
    require(set(checks) == set(cfg["qids"]), "incomplete collection")
    for name, value in cfg["hashes"].items():
        require(
            hashlib.sha256((HERE / name).read_bytes()).hexdigest() == value,
            f"changed input or code: {name}",
        )
    states, records, mastery = {}, {}, []
    suffixes = set()
    for qid, checksum in checks.items():
        file = out / (qid + ".npz")
        require(
            hashlib.sha256(file.read_bytes()).hexdigest() == checksum, f"corrupt {qid}"
        )
        with np.load(file, allow_pickle=False) as shard:
            meta = json.loads(str(shard["metadata"]))
            h = shard["states"]
        require(
            meta["qid"] == qid
            and h.shape == (len(meta["items"]), 3, cfg["layers"], cfg["hidden"]),
            qid,
        )
        require(
            np.isfinite(h).all() and meta["prefix_max_relative"] <= 1e-3,
            "invalid states",
        )
        records[qid] = meta
        if "mastery" in meta:
            mastery.append(meta["mastery"])
        for i, row in enumerate(meta["items"]):
            suffixes.add(tuple(row["suffix_ids"]))
            states[qid, row["answer"]] = h[i]
    require(len(suffixes) == 1, "suffix token differs across records")
    dump(out / "mastery.csv", mastery)
    (out / "readouts.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records.values())
    )
    if not cfg["smoke"]:
        require(
            len(records) == 73 and len(mastery) == 72,
            "expected 72 questions plus neutral carrier",
        )
    print(
        "Verified shards",
        len(records),
        "max prefix relative error",
        max(r["prefix_max_relative"] for r in records.values()),
    )
    return cfg, states, records, mastery


def shared_prefix(a, b):
    return next(
        (i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b))
    )


def analyze(out):
    cfg, h, meta, mastery = load(out)
    if cfg["smoke"]:
        print("Smoke only. Inspect mastery.csv and readouts.jsonl before a full run.")
        return
    pairs = list(map(json.loads, (HERE / "pairs.jsonl").read_text().splitlines()))
    # Canonical first row always means mother with matching x. Mirrors swap a<->d and b<->c.
    index = {
        (p["x"], p["y"], int(p["target"][-1])): p
        for p in pairs
        if ".mother." in p["target"]
    }
    require(len(index) == 27, "mirror deduplication failed")
    info = {(q, r["answer"]): r for q, m in meta.items() for r in m["items"]}

    def read(q, a):
        return h[q, a]

    def delta(q, x, y):
        return read(q, x) - read(q, y)

    def effects(p, x, y):
        return dict(zip(NAMES, components(p, read, (x, y)).values()))

    def span(q, a):
        return info[q, a]["span_ids"]

    def diffinfo(p, x, y):
        q = p["target"]
        ax, ay = span(q, x), span(q, y)
        for k in KEYS:
            require(
                span(p[k], x) == ax and span(p[k], y) == ay,
                "context changed answer tokenization",
            )
        common = shared_prefix(ax, ay)
        return {
            "x_tokens": len(ax),
            "y_tokens": len(ay),
            "length_match": len(ax) == len(ay),
            "shared_tokens": common,
            "first_diff_index": len(meta[q]["prompt_ids"]) + common,
            "positions_equal": len(
                {info[p[k], v]["positions"][1] for k in KEYS for v in (x, y)}
            )
            == 1,
        }

    rows, controls, stability, perms = [], [], [], []
    parts = {key: effects(p, key[0], key[1]) for key, p in index.items()}
    keys = sorted(index)
    np.save(
        out / "components.npy",
        np.stack([[parts[key][n] for n in NAMES] for key in keys]),
    )
    (out / "components_index.json").write_text(
        json.dumps(
            {
                "axes": ["block", "component", "site", "layer", "hidden"],
                "blocks": keys,
                "components": NAMES,
                "sites": SITES,
            },
            indent=2,
        )
    )
    nullnorm = {}
    for (x, y, t), p in index.items():
        c = parts[x, y, t]
        label = {"x": x, "y": y, "template": t}
        I = c["I"]
        mirror = next(
            m
            for m in pairs
            if m["target"] == p["other_subject_other_role"] and m["y"] == y
        )
        # Verify the factor signs under both subject and role reversal.
        mc = effects(mirror, x, y)
        for k, sign in zip(NAMES, (1, -1, -1, 1)):
            require(
                np.allclose(mc[k], sign * c[k], atol=1e-5, rtol=1e-5),
                "mirror sign error",
            )
        err = np.maximum.reduce(
            [
                norm(delta(p[key], x, y) - sum(s * c[k] for s, k in zip(signs, NAMES)))
                for key, signs in zip(
                    KEYS, ((1, 1, 1, 1), (1, 1, -1, -1), (1, -1, 1, -1), (1, -1, -1, 1))
                )
            ]
        )
        require(float(err.max()) < 1e-3, "reconstruction failed")
        title = effects(p, x.title(), y.title())
        metrics = {
            "reconstruction_error": err,
            "target_delta_norm": norm(delta(p["target"], x, y)),
        }
        for k in NAMES:
            metrics["norm_" + k] = norm(c[k])
            metrics["case_cos_" + k] = cos(c[k], title[k])
        for k, j in itertools.combinations(NAMES, 2):
            metrics["cos_" + k + j] = cos(c[k], c[j])
        # Retain controls are evaluated outside the four fitted cells. Average roles equally.
        carrier = delta("neutral", x, y)
        metrics["cos_U_neutral"] = cos(c["U"], carrier)
        for key in ("retain_x", "retain_y"):
            centered = [delta(group[key], x, y) - carrier for group in (p, mirror)]
            metrics["cos_I_" + key] = cos(I, sum(centered) / 2)
        # Average over answers instead of subtracting to recover answer-independent contrasts.
        a, b, cc, d = [(read(p[k], x) + read(p[k], y)) / 2 for k in KEYS]
        metrics["mean_subject_norm"] = norm((a + b - cc - d) / 4)
        metrics["mean_role_norm"] = norm((a - b + cc - d) / 4)
        metrics["mean_joint_norm"] = norm((a - b - cc + d) / 4)
        rows.extend(rows_for_layers({**label, **diffinfo(p, x, y)}, metrics))
        nulls = []
        for other in ANCHORS:
            if other != x:
                nulls.append(("same_words", other, index[other, y, t], x, y))
        for u, v in itertools.combinations(FOILS, 2):
            nulls.append(("same_questions", x, p, u, v))
        for mode, block, q, u, v in nulls:
            require(
                all(meta[q[k]]["fact"]["gold"] not in (u, v) for k in KEYS),
                "placebo includes truth",
            )
            z = effects(q, u, v)["I"]
            if mode == "same_words":
                nullnorm[x, y, t, block] = norm(z)
            controls.extend(
                rows_for_layers(
                    {
                        **label,
                        "control": mode,
                        "block": block,
                        "left": u,
                        "right": v,
                        **diffinfo(q, u, v),
                    },
                    {
                        "I_norm": norm(I),
                        "null_norm": norm(z),
                        "gap": norm(I) - norm(z),
                        "cos": cos(I, z),
                    },
                )
            )
        nullnorm[x, y, t, x] = norm(I)
    # Pairwise stability without treating mirrors or reversed pairs as new observations.
    for x in ANCHORS:
        for (y, t), (y2, t2) in itertools.combinations(
            itertools.product(FOILS, range(3)), 2
        ):
            kind = "template" if y == y2 else ("foil" if t == t2 else "both")
            metrics = {k: cos(parts[x, y, t][k], parts[x, y2, t2][k]) for k in NAMES}
            stability.extend(
                rows_for_layers(
                    {"x": x, "change": kind, "y": y, "t": t, "y2": y2, "t2": t2},
                    metrics,
                )
            )
    # Out-of-template and out-of-foil directional test. No T2 rows in reference.
    heldout = []
    for x, y in itertools.product(ANCHORS, FOILS):
        ref = np.mean([parts[x, u, 0]["I"] for u in FOILS if u != y], axis=0)
        test = parts[x, y, 2]["I"]
        p = index[x, y, 2]
        off = [effects(index[b, y, 2], x, y)["I"] for b in ANCHORS if b != x]
        same_question = [
            effects(p, u, v)["I"] for u, v in itertools.combinations(FOILS, 2)
        ]
        gold = cos(ref, test)
        wrong_words = np.mean([cos(ref, v) for v in off], axis=0)
        wrong_questions = np.mean([cos(ref, v) for v in same_question], axis=0)
        baseline = [meta[index[x, y, 0][key]]["mastery"] for key in (KEYS[0], KEYS[3])]
        heldout.extend(
            rows_for_layers(
                {
                    "x": x,
                    "heldout_y": y,
                    "both_anchors_mastered_T0": all(g["mastered"] for g in baseline),
                    **diffinfo(p, x, y),
                },
                {
                    "reference_norm": norm(ref),
                    "cos_true": gold,
                    "cos_same_words": wrong_words,
                    "cos_same_questions": wrong_questions,
                    "gap_words": gold - wrong_words,
                    "gap_questions": gold - wrong_questions,
                },
            )
        )
    dump(out / "heldout.csv", heldout)
    # Exact enumeration over three occupation labels. Descriptive only; no population p-value.
    for t in range(3):
        for perm in itertools.permutations(ANCHORS):
            value = np.mean(
                [nullnorm[x, y, t, b] for x, b in zip(ANCHORS, perm) for y in FOILS],
                axis=0,
            )
            perms.extend(
                rows_for_layers(
                    {
                        "template": t,
                        "assignment": "|".join(perm),
                        "identity": perm == ANCHORS,
                    },
                    {"mean_I_norm": value},
                )
            )
    for name, table in (
        ("effects", rows),
        ("controls", controls),
        ("stability", stability),
        ("permutations", perms),
    ):
        dump(out / (name + ".csv"), table)
    summarize(out, cfg, mastery, rows, controls, stability, perms, heldout)


def summarize(out, cfg, mastery, rows, controls, stability, perms, heldout):
    primary = 16 if cfg["layers"] > 16 else cfg["layers"] // 2
    lines = [
        "# 反事实配对诊断",
        "",
        f"模型 `{cfg['model']}`，主读出为第 {primary} 层（零起始）句号位置。三个作者组合仅作描述性检查。",
        "",
        "## 生成与排序同时正确的问答数",
        "",
        "|组别|T0|T1|T2|",
        "|---|---:|---:|---:|",
    ]
    for group in ("anchor", "relative", "retain"):
        counts = []
        for t in range(3):
            m = [
                r for r in mastery if r["group"] == group and r["qid"].endswith(f"T{t}")
            ]
            counts.append(f"{sum(r['mastered'] for r in m)}/{len(m)}")
        lines.append("|" + group + "|" + "|".join(counts) + "|")
    lines += [
        "",
        "## 逐职业复核",
        "",
        "每行按三种替代职业等权平均。差值为真实四格 I 范数减双错四格 I 范数。正值只说明交互幅度更大。",
        "",
        "|职业|模板|等长对数|I 范数|同词双错差值|同题双错差值|同值保留余弦|逆向保留余弦|",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]

    def avg(group, field):
        a = [r[field] for r in group if np.isfinite(r[field])]
        return f"{np.mean(a):.4f}" if a else "NA"

    def main(table):
        return [r for r in table if r["layer"] == primary and r["site"] == "suffix"]

    for x in ANCHORS:
        for t in range(3):
            a = [r for r in main(rows) if r["x"] == x and r["template"] == t]
            b = [r for r in main(controls) if r["x"] == x and r["template"] == t]
            fields = [
                x,
                f"T{t}",
                str(sum(r["length_match"] for r in a)),
                avg(a, "norm_I"),
            ]
            fields += [
                avg([r for r in b if r["control"] == kind], "gap")
                for kind in ("same_words", "same_questions")
            ]
            fields += [avg(a, "cos_I_retain_x"), avg(a, "cos_I_retain_y")]
            lines.append("|" + "|".join(fields) + "|")
    lines += [
        "",
        "## T0 → T2，同时留出替代职业",
        "",
        "每行汇总三个轮换留出值，参照方向只取 T0 另外两个替代值的 I 均值。各列是与参照方向的余弦。",
        "",
        "|职业|两条目标 T0 均掌握|匹配四格|同词双错|同题双错|",
        "|---|---|---:|---:|---:|",
    ]
    for x in ANCHORS:
        group = [r for r in main(heldout) if r["x"] == x]
        lines.append(
            "|"
            + "|".join(
                [x, str(group[0]["both_anchors_mastered_T0"])]
                + [
                    avg(group, k)
                    for k in ("cos_true", "cos_same_words", "cos_same_questions")
                ]
            )
            + "|"
        )
    lines += [
        "",
        "## 层间复核",
        "",
        "见 layer_summary.csv。余弦为零向量时记为缺失。等长子集无样本时不推断长度影响。",
        "",
        "仅分析答案读入后的表征。重构成立、余弦大或置换排名靠前都不能证明单事实绑定、因果检索或参数遗忘。",
    ]
    summaries = []
    for site, l in itertools.product(SITES, range(cfg["layers"])):

        def select(table, site=site, l=l):
            return [r for r in table if r["site"] == site and r["layer"] == l]

        a, b, c, d = map(select, (rows, controls, stability, perms))
        equal = [r for r in a if r["length_match"]]
        row = {
            "site": site,
            "layer": l,
            "n_equal": len(equal),
            "I_equal": avg(equal, "norm_I"),
            "I_unequal": avg([r for r in a if not r["length_match"]], "norm_I"),
        }
        for k in NAMES:
            row["norm_" + k] = avg(a, "norm_" + k)
            for kind in ("template", "foil", "both"):
                row[k + "_" + kind] = avg([r for r in c if r["change"] == kind], k)
        for kind in ("same_words", "same_questions"):
            row["gap_" + kind] = avg([r for r in b if r["control"] == kind], "gap")
        for t in range(3):
            candidates = [r for r in d if r["template"] == t]
            true = next(r["mean_I_norm"] for r in candidates if r["identity"])
            row[f"T{t}_perms_strictly_above_identity"] = sum(
                r["mean_I_norm"] > true for r in candidates
            )
        summaries.append(row)
    dump(out / "layer_summary.csv", summaries)
    (out / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    analyze(parser.parse_args().out)
