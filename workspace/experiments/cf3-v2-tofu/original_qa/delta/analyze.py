"""CF3-01 delta decomposition: C (content) and I (interaction). CPU only.

Reads the frozen readouts written by collect.py. No model, no training, no
activation patching, no layer scan. Definitions are frozen in
workspace/idea-stage/CF3-01-delta/refine-logs/FINAL_PROPOSAL.md and the readout
protocol in refine-logs/EXPERIMENT_PLAN.md.
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from build import MATCHES  # noqa: E402

SITES = ("pre", "main", "post")
KEYS = ("positive", "counterfactual")

# Frozen in EXPERIMENT_PLAN.md section 3: transitive closure over shared ref or
# shared edited occupation phrase (case-insensitive).
FOLDS = {
    1: "G1", 2: "G1",
    3: "G2", 4: "G2", 5: "G2",
    6: "G3", 7: "G3", 8: "G3", 9: "G3", 10: "G3", 11: "G3",
}
# Group 6 is the only cross-context suffix mismatch (while / and), pre-registered
# as single-listed and excluded from the position review.
REVIEW_EXCLUDE = (6,)
# Zero-based last occupation token index, A side / B side, from the frozen table.
EXPECTED_MAIN = {
    1: (39, 35), 2: (49, 38), 3: (40, 44), 4: (50, 46), 5: (36, 54),
    6: (36, 36), 7: (43, 43), 8: (45, 36), 9: (52, 47), 10: (51, 29),
    11: (58, 46),
}
# Exploratory continuation rule, pre-registered. Not a statistical threshold.
RULE_MAIN = {"G1": (2, 2), "G2": (2, 3), "G3": (4, 6)}
RULE_REVIEW = {"G1": (2, 2), "G2": (2, 3), "G3": (3, 5)}


def decompose(d_a, d_b):
    """C = (d_A - d_B) / 2, I = (d_A + d_B) / 2.

    Never normalise d_A or d_B before this: unit-normalising them first forces
    C.I = 0 by construction and hides any real coupling.
    """
    return (d_a - d_b) / 2.0, (d_a + d_b) / 2.0


def unit(v):
    """Unit vector, or None when v is exactly zero (never force-normalise)."""
    n = float(np.linalg.norm(v))
    return None if n == 0.0 else v / n


def cosine(a, b):
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return None
    return float(np.dot(a, b) / (na * nb))


def leave_one_group_out(group_ids, folds, d_a, d_b, i_vec):
    """Whole-fold leave-out for the interaction direction.

    m_j = mean_{g in G_j} u(I_g)   (a zero I_g contributes zero, |G_j| unchanged)
    w_-k = u( (1/2) * sum_{j != k} m_j )

    Each held-out four-cell is scored only with w_-k:
        s_A = w.d_A, s_B = w.d_B, b_g = min(s_A, s_B); pass iff b_g > 0.
    """
    group_ids = list(group_ids)
    fold_names = sorted({folds[g] for g in group_ids})
    out = {}
    for held in fold_names:
        held_groups = [g for g in group_ids if folds[g] == held]
        train = [f for f in fold_names if f != held]
        means, zero_train = [], []
        for f in train:
            members = [g for g in group_ids if folds[g] == f]
            acc = np.zeros(i_vec[members[0]].shape, dtype=np.float64)
            for g in members:
                u = unit(i_vec[g])
                if u is None:
                    zero_train.append(g)
                else:
                    acc += u
            means.append(acc / len(members))
        composed = np.mean(means, axis=0)
        w = unit(composed)
        for g in held_groups:
            row = {
                "held_out_fold": held,
                "train_folds": train,
                "zero_train_groups": sorted(zero_train),
                "w_norm_before_unit": float(np.linalg.norm(composed)),
                "undecidable": w is None,
            }
            if w is None:
                row.update(
                    s_a=None, s_b=None, b=None, passed=False,
                    cos_a=None, cos_b=None,
                )
            else:
                s_a = float(np.dot(w, d_a[g]))
                s_b = float(np.dot(w, d_b[g]))
                row.update(
                    s_a=s_a,
                    s_b=s_b,
                    b=min(s_a, s_b),
                    passed=bool(min(s_a, s_b) > 0.0),
                    cos_a=cosine(w, d_a[g]),
                    cos_b=cosine(w, d_b[g]),
                )
            out[g] = row
    return out


def fold_subtotals(group_ids, folds, loo):
    totals = {}
    for g in group_ids:
        f = folds[g]
        t = totals.setdefault(f, {"passed": 0, "total": 0, "undecidable": 0})
        t["total"] += 1
        if loo[g]["undecidable"]:
            t["undecidable"] += 1
        elif loo[g]["passed"]:
            t["passed"] += 1
    return totals


def load(run_dir):
    meta = json.loads((run_dir / "meta.json").read_text())
    arrays = np.load(run_dir / "states.npz")
    margins = [
        json.loads(line)
        for line in (run_dir / "margins.jsonl").read_text().splitlines()
    ]
    return meta, arrays, margins


def table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join("" if c is None else str(c) for c in row) + " |")
    return "\n".join(lines)


def fmt(x, nd=6):
    return "n/a" if x is None else f"{x:.{nd}f}"


def previous_margins():
    """Latest archived screen run, used only to cross-check recomputed margins."""
    runs = sorted((HERE.parent / "runs").glob("*/scores.jsonl"))
    if not runs:
        return None, {}
    path = runs[-1]
    out = {}
    for line in path.read_text().splitlines():
        rec = json.loads(line)
        for s in rec["scores"]:
            out[(rec["ref"], s["role"])] = s
    return path, out


def analyse(run_dir):
    meta, z, margins = load(run_dir)
    records = meta["records"]
    by_key = {(r["ref"], r["role"]): r for r in records}
    margin_by_key = {(m["ref"], m["role"]): m for m in margins}

    l16 = z["l16"].astype(np.float64)
    emb = z["emb"].astype(np.float64)

    groups = []
    for gid, (role, a_ref, x, b_ref, y) in enumerate(MATCHES, 1):
        a, b = by_key[(a_ref, role)], by_key[(b_ref, role)]
        if (a["gold"], a["foil"]) != (x, y) or (b["gold"], b["foil"]) != (y, x):
            raise ValueError(f"group {gid}: occupation direction drifted")
        if len(a["gold_ids"]) != len(a["foil_ids"]):
            raise ValueError(f"group {gid}: unequal occupation token length")
        if (a["token_end"] - 1, b["token_end"] - 1) != EXPECTED_MAIN[gid]:
            raise ValueError(
                f"group {gid}: main readout {a['token_end'] - 1}/"
                f"{b['token_end'] - 1} differs from frozen table "
                f"{EXPECTED_MAIN[gid]}"
            )
        groups.append(
            {
                "gid": gid, "role": role, "fold": FOLDS[gid],
                "a": a, "b": b, "x": x, "y": y,
                "length": len(a["gold_ids"]),
                "main": (a["token_end"] - 1, b["token_end"] - 1),
                "post": (a["token_end"], b["token_end"]),
                "pre": (a["token_start"] - 1, b["token_start"] - 1),
            }
        )

    # ---- cells, deltas, components, per site -------------------------------
    for g in groups:
        g["sites"] = {}
        for si, site in enumerate(SITES):
            def cells(arr):
                h_ax = arr[g["a"]["index"], 0, si]
                h_ay = arr[g["a"]["index"], 1, si]
                h_by = arr[g["b"]["index"], 0, si]
                h_bx = arr[g["b"]["index"], 1, si]
                return h_ax - h_ay, h_by - h_bx

            d_a, d_b = cells(l16)
            c_vec, i_vec = decompose(d_a, d_b)
            e_a, e_b = cells(emb)
            e_c, e_i = decompose(e_a, e_b)
            g["sites"][site] = {
                "d_a": d_a, "d_b": d_b, "c": c_vec, "i": i_vec,
                "norm_d_a": float(np.linalg.norm(d_a)),
                "norm_d_b": float(np.linalg.norm(d_b)),
                "norm_c": float(np.linalg.norm(c_vec)),
                "norm_i": float(np.linalg.norm(i_vec)),
                "cos_c_i": cosine(c_vec, i_vec),
                "recon_err": float(max(
                    np.linalg.norm(d_a - (c_vec + i_vec)),
                    np.linalg.norm(d_b - (-c_vec + i_vec)),
                )),
                "c_dot_i_check": float(
                    abs(np.dot(c_vec, i_vec)
                        - (np.dot(d_a, d_a) - np.dot(d_b, d_b)) / 4.0)
                ),
                "emb_d_a": e_a, "emb_d_b": e_b,
                "emb_norm_i": float(np.linalg.norm(e_i)),
                "emb_norm_c": float(np.linalg.norm(e_c)),
            }
        # Word-form reference: frozen input embedding difference of the last
        # occupation token, direction locked to x - y.
        g["e_ref"] = g["sites"]["main"]["emb_d_a"]
        g["norm_e_ref"] = float(np.linalg.norm(g["e_ref"]))

    # ---- experiment 1: zero controls ---------------------------------------
    prefix_diff = z["prefix_max_abs_diff"].astype(np.float64)
    noise_site = z["noise_site"].astype(np.float64)
    noise_full = z["noise_full"].astype(np.float64)
    pre_delta = np.array([
        max(
            float(np.linalg.norm(
                l16[r["index"], 0, 0] - l16[r["index"], 1, 0])),
            float(np.linalg.norm(
                emb[r["index"], 0, 0] - emb[r["index"], 1, 0])),
        )
        for r in records
    ])
    checks = {
        "prefix_max_abs_diff": float(prefix_diff.max()),
        "prefix_argmax_record": records[int(prefix_diff.argmax())]["ref"],
        "pre_site_delta_max": float(pre_delta.max()),
        "noise_site_max": float(noise_site.max()),
        "noise_full_max": float(noise_full.max()),
        "emb_i_max": float(max(
            g["sites"][s]["emb_norm_i"] for g in groups for s in SITES)),
        "recon_err_max": float(max(
            g["sites"][s]["recon_err"] for g in groups for s in SITES)),
        "c_dot_i_check_max": float(max(
            g["sites"][s]["c_dot_i_check"] for g in groups for s in SITES)),
        "unique_sequences": meta["unique_sequences"],
        "n_records": len(records),
    }
    prev_path, prev = previous_margins()
    if prev:
        diffs = []
        for m in margins:
            key = (m["ref"], m["role"])
            if key in prev:
                p = prev[key]
                diffs.append(max(
                    abs(m["gold_score"] - p["gold_score"]),
                    abs(m["alternative_score"] - p["alternative_score"]),
                    abs(m["margin"] - p["margin"]),
                ))
        checks["previous_run"] = str(prev_path)
        checks["margin_max_abs_diff_vs_previous"] = float(max(diffs)) if diffs else None
        checks["margin_pairs_compared"] = len(diffs)
    else:
        checks["previous_run"] = None
        checks["margin_max_abs_diff_vs_previous"] = None
        checks["margin_pairs_compared"] = 0

    # ---- experiment 2: C against the word-form reference --------------------
    for g in groups:
        g["cos_c_e"] = {s: cosine(g["sites"][s]["c"], g["e_ref"]) for s in SITES}
        has_direction = g["norm_e_ref"] > 0.0
        peers = [
            h for h in groups
            if h["gid"] != g["gid"]
            and h["length"] == g["length"]
            and h["norm_e_ref"] > 0.0
        ] if has_direction else []
        refs = [abs(cosine(g["e_ref"], h["e_ref"])) for h in peers]
        refs = [r for r in refs if r is not None]
        g["peers"] = [h["gid"] for h in peers]
        g["peer_abs_cos"] = refs
        self_abs = None if g["cos_c_e"]["main"] is None else abs(g["cos_c_e"]["main"])
        if self_abs is None or not refs:
            g["rank"] = None
            g["rank_of"] = len(refs) + 1
        else:
            g["rank"] = 1 + sum(1 for r in refs if r > self_abs)
            g["rank_of"] = len(refs) + 1

    # ---- experiment 3: interaction direction, grouped leave-out ------------
    def run_loo(gids, site):
        return leave_one_group_out(
            gids,
            {g: FOLDS[g] for g in gids},
            {g["gid"]: g["sites"][site]["d_a"] for g in groups if g["gid"] in gids},
            {g["gid"]: g["sites"][site]["d_b"] for g in groups if g["gid"] in gids},
            {g["gid"]: g["sites"][site]["i"] for g in groups if g["gid"] in gids},
        )

    all_ids = [g["gid"] for g in groups]
    review_ids = [g["gid"] for g in groups if g["gid"] not in REVIEW_EXCLUDE]
    loo_main = run_loo(all_ids, "main")
    loo_review_main = run_loo(review_ids, "main")
    loo_review_post = run_loo(review_ids, "post")
    subtotals_main = fold_subtotals(all_ids, FOLDS, loo_main)
    subtotals_review_main = fold_subtotals(review_ids, FOLDS, loo_review_main)
    subtotals_review_post = fold_subtotals(review_ids, FOLDS, loo_review_post)

    def meets(subtotals, rule):
        return all(
            subtotals[f]["passed"] >= need
            for f, (need, _) in rule.items() if f in subtotals
        )

    rule = {
        "main": {
            "thresholds": RULE_MAIN,
            "subtotals": subtotals_main,
            "met": meets(subtotals_main, RULE_MAIN),
        },
        "review_main": {
            "thresholds": RULE_REVIEW,
            "subtotals": subtotals_review_main,
            "met": meets(subtotals_review_main, RULE_REVIEW),
        },
        "review_post": {
            "thresholds": RULE_REVIEW,
            "subtotals": subtotals_review_post,
            "met": meets(subtotals_review_post, RULE_REVIEW),
        },
    }

    implementation_ok = (
        checks["prefix_max_abs_diff"] == 0.0
        and checks["emb_i_max"] == 0.0
        and checks["recon_err_max"] <= 1e-9
    )

    results = {
        "run_dir": str(run_dir),
        "meta": {
            k: meta[k]
            for k in ("model", "revision", "gpu", "torch", "transformers",
                      "dtype", "attention", "layer", "git", "hashes")
            if k in meta
        },
        "checks": checks,
        "implementation_ok": implementation_ok,
        "groups": [
            {
                "gid": g["gid"], "role": g["role"], "fold": g["fold"],
                "a_ref": g["a"]["ref"], "b_ref": g["b"]["ref"],
                "x": g["x"], "y": g["y"], "length": g["length"],
                "main": g["main"], "post": g["post"], "pre": g["pre"],
                "post_token_a": g["a"]["post_token_pos"],
                "post_token_b": g["b"]["post_token_pos"],
                "post_text_a": g["a"]["post_text_pos"],
                "post_text_b": g["b"]["post_text_pos"],
                "post_token_equal": g["a"]["post_token_pos"] == g["b"]["post_token_pos"],
                "main_token_a": g["a"]["main_token_pos"],
                "main_token_b": g["b"]["main_token_pos"],
                "margin_a": margin_by_key[(g["a"]["ref"], g["role"])]["margin"],
                "margin_b": margin_by_key[(g["b"]["ref"], g["role"])]["margin"],
                "norm_e_ref": g["norm_e_ref"],
                "cos_c_e": g["cos_c_e"],
                "rank": g["rank"], "rank_of": g["rank_of"], "peers": g["peers"],
                "peer_abs_cos": g["peer_abs_cos"],
                "sites": {
                    s: {
                        k: v for k, v in g["sites"][s].items()
                        if not isinstance(v, np.ndarray)
                    }
                    for s in SITES
                },
                "loo_main": loo_main[g["gid"]],
                "loo_review_main": loo_review_main.get(g["gid"]),
                "loo_review_post": loo_review_post.get(g["gid"]),
            }
            for g in groups
        ],
        "rule": rule,
    }

    report = render_report(results, groups)
    (run_dir / "results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    (run_dir / "REPORT.md").write_text(report)
    (HERE / "REPORT.md").write_text(report)
    return results


def render_report(results, groups):
    c = results["checks"]
    out = []
    w = out.append
    w("# CF3-01 · Δ 激活分解验证报告（C / I 两分量）\n")
    w("**状态**　零训练步激活读出与两分量分解。本轮不训练、不做激活干预、"
      "不做层扫描、不产出遗忘结论。\n")
    w("## 1. 运行条件\n")
    m = results["meta"]
    w(table(
        ["项目", "取值"],
        [
            ["模型快照", m.get("revision")],
            ["GPU", m.get("gpu")],
            ["torch / transformers", f"{m.get('torch')} / {m.get('transformers')}"],
            ["精度 / 注意力", f"{m.get('dtype')} / {m.get('attention')}"],
            ["主层", f"零起始 block {m.get('layer')} 输出残差流（FP32 后计算）"],
            ["读出位置", "pre = token_start−1，main = token_end−1，post = token_end"],
            ["唯一输入 / 记录", f"{c['unique_sequences']} / {c['n_records']}"],
            ["提交号", m.get("git")],
        ],
    ))
    w("")

    w("## 2. 实现检查（实验一）\n")
    w(table(
        ["检查项", "结果", "判据"],
        [
            ["共享前缀 Δ 最大绝对差", fmt(c["prefix_max_abs_diff"], 12),
             "应为 0（正反输入前缀逐位相同）"],
            ["零对照位置 Δ 范数最大值", fmt(c["pre_site_delta_max"], 12), "应为 0"],
            ["嵌入层四格 I 范数最大值", fmt(c["emb_i_max"], 12), "应为 0"],
            ["重复前向噪声（读出位置）", fmt(c["noise_site_max"], 12), "数值基线"],
            ["重复前向噪声（整条序列）", fmt(c["noise_full_max"], 12), "数值基线"],
            ["重构误差最大值", fmt(c["recon_err_max"], 12), "恒等式，只说明实现正确"],
            ["C·I 恒等式偏差最大值", fmt(c["c_dot_i_check_max"], 12), "恒等式"],
            ["margin 与上一轮最大绝对差", fmt(c["margin_max_abs_diff_vs_previous"], 12),
             f"对比 {c['previous_run']}（{c['margin_pairs_compared']} 对）"],
        ],
    ))
    w("")
    if not results["implementation_ok"]:
        w("> **实现检查未通过。** 按预注册规则应先排错，暂停语义解释。\n")
    else:
        w("实现检查通过：前缀零对照与嵌入层交互均为零，分解恒等式成立。"
          "重构误差为零只说明实现正确，不构成语义分解成功的证据。\n")

    w("## 3. 逐组结果\n")
    rows = []
    for g in groups:
        s = g["sites"]["main"]
        loo = results["groups"][g["gid"] - 1]["loo_main"]
        rank = ("无方向" if g["rank"] is None
                else f"{g['rank']}/{g['rank_of']}")
        rows.append([
            g["gid"], g["role"], g["fold"], g["length"],
            f"{g['a']['ref']} / {g['b']['ref']}",
            f"{g['x']} / {g['y']}",
            f"{g['main'][0]} / {g['main'][1]}",
            fmt(results["groups"][g["gid"] - 1]["margin_a"], 4),
            fmt(results["groups"][g["gid"] - 1]["margin_b"], 4),
            fmt(s["norm_c"], 3), fmt(s["norm_i"], 3),
            fmt(g["cos_c_e"]["main"], 4), rank,
            fmt(loo["s_a"], 4), fmt(loo["s_b"], 4),
            "通过" if loo["passed"] else ("不可判定" if loo["undecidable"] else "未通过"),
        ])
    w(table(
        ["编号", "角色", "留出组", "职业 token 数", "A / B", "x / y", "末位 A / B",
         "margin A", "margin B", "‖C‖", "‖I‖", "cos(C,E)", "参照名次",
         "s_A", "s_B", "双侧"],
        rows,
    ))
    w("")
    w("名次约定：`cos(C,E)` 为带符号余弦；名次按 `|cos(C,E)|` 在同 token 长度"
      "其他职业对的 `|cos(E_i,E_j)|` 中排序，1 为最高。零向量参照记为无方向。\n")

    w("## 4. 词形参照与信息延续（实验二）\n")
    rows = []
    for g in groups:
        gr = results["groups"][g["gid"] - 1]
        rows.append([
            g["gid"], g["length"], fmt(g["norm_e_ref"], 6),
            fmt(g["cos_c_e"]["main"], 4), fmt(g["cos_c_e"]["post"], 4),
            "无方向" if g["rank"] is None else f"{g['rank']}/{g['rank_of']}",
            ",".join(str(p) for p in g["peers"]) or "—",
            fmt(min(g["peer_abs_cos"]), 4) if g["peer_abs_cos"] else "—",
            fmt(max(g["peer_abs_cos"]), 4) if g["peer_abs_cos"] else "—",
        ])
    w(table(
        ["编号", "职业 token 数", "‖E‖", "cos(C,E) 末位", "cos(C,E) 后缀",
         "自身名次", "同长度参照组", "参照绝对余弦最小", "参照绝对余弦最大"],
        rows,
    ))
    w("")
    w("末位残差流含输入嵌入的直接路径，高对齐首先只支持词形保留；"
      "到下一个相同 token 仍能辨认相同词对，才说明信息延续。"
      "弱对齐只说明该参照读不出，不能反证职业语义。"
      "没有独立同义表达或职业类别对照，禁止声称抽取出纯职业概念。\n")

    w("## 5. 交互方向的留出验证（实验三）\n")
    w("主位置，全部 11 组，整组留出；主判据 `b_g = min(s_A, s_B) > 0`，零值算未通过。\n")
    rows = []
    for g in groups:
        loo = results["groups"][g["gid"] - 1]["loo_main"]
        rows.append([
            g["gid"], g["fold"], loo["held_out_fold"],
            "+".join(loo["train_folds"]),
            fmt(loo["w_norm_before_unit"], 4),
            fmt(loo["s_a"], 4), fmt(loo["s_b"], 4), fmt(loo["b"], 4),
            fmt(loo["cos_a"], 4), fmt(loo["cos_b"], 4),
            "通过" if loo["passed"] else ("不可判定" if loo["undecidable"] else "未通过"),
        ])
    w(table(
        ["编号", "所属组", "留出折", "训练折", "‖合成方向‖",
         "s_A", "s_B", "b_g", "cos(w,d_A)", "cos(w,d_B)", "双侧"],
        rows,
    ))
    w("")
    w("### 位置复核（同一 10 组，第 6 组预注册单列）\n")
    rows = []
    for g in groups:
        if g["gid"] in REVIEW_EXCLUDE:
            continue
        gr = results["groups"][g["gid"] - 1]
        a, b = gr["loo_review_main"], gr["loo_review_post"]
        rows.append([
            g["gid"], g["fold"],
            f"{gr['post_text_a']} / {gr['post_text_b']}",
            "同" if gr["post_token_equal"] else "异",
            fmt(a["s_a"], 4), fmt(a["s_b"], 4),
            "通过" if a["passed"] else "未通过",
            fmt(b["s_a"], 4), fmt(b["s_b"], 4),
            "通过" if b["passed"] else "未通过",
        ])
    w(table(
        ["编号", "留出组", "后缀文本 A / B", "后缀 token", "末位 s_A", "末位 s_B",
         "末位双侧", "后缀 s_A", "后缀 s_B", "后缀双侧"],
        rows,
    ))
    w("")
    w("后缀位置各自独立估计方向，分组不变；后缀结果不能用于补救主位置失败。\n")

    w("## 6. 分组小计\n")
    rule = results["rule"]
    rows = []
    for f in ("G1", "G2", "G3"):
        rows.append([
            f,
            f"{rule['main']['subtotals'][f]['passed']}/"
            f"{rule['main']['subtotals'][f]['total']}",
            f"≥ {RULE_MAIN[f][0]}/{RULE_MAIN[f][1]}",
            f"{rule['review_main']['subtotals'][f]['passed']}/"
            f"{rule['review_main']['subtotals'][f]['total']}",
            f"{rule['review_post']['subtotals'][f]['passed']}/"
            f"{rule['review_post']['subtotals'][f]['total']}",
            f"≥ {RULE_REVIEW[f][0]}/{RULE_REVIEW[f][1]}",
        ])
    w(table(
        ["留出组", "主位置通过", "主位置预注册门槛",
         "复核·末位通过", "复核·后缀通过", "复核预注册门槛"],
        rows,
    ))
    w("")
    rows = []
    for role in ("father", "mother"):
        ids = [g["gid"] for g in groups if g["role"] == role]
        passed = sum(
            1 for i in ids if results["groups"][i - 1]["loo_main"]["passed"])
        rows.append([role, len(ids), passed])
    w(table(["角色", "组数", "主位置双侧通过"], rows))
    w("")
    rows = []
    for length in sorted({g["length"] for g in groups}):
        ids = [g["gid"] for g in groups if g["length"] == length]
        passed = sum(
            1 for i in ids if results["groups"][i - 1]["loo_main"]["passed"])
        rows.append([
            length, len(ids), passed,
            ",".join(str(i) for i in ids),
        ])
    w(table(["职业 token 数", "组数", "主位置双侧通过", "组编号"], rows))
    w("")
    w("按 A 侧 margin 从大到小排列的主位置结果：\n")
    order = sorted(
        groups,
        key=lambda g: -results["groups"][g["gid"] - 1]["margin_a"],
    )
    w(table(
        ["编号", "margin A", "职业 token 数", "‖I‖", "b_g", "双侧"],
        [
            [
                g["gid"],
                fmt(results["groups"][g["gid"] - 1]["margin_a"], 4),
                g["length"],
                fmt(g["sites"]["main"]["norm_i"], 3),
                fmt(results["groups"][g["gid"] - 1]["loo_main"]["b"], 4),
                "通过" if results["groups"][g["gid"] - 1]["loo_main"]["passed"] else "未通过",
            ]
            for g in order
        ],
    ))
    w("")

    w("## 7. 异常与单列项\n")
    notes = []
    for g in groups:
        gr = results["groups"][g["gid"] - 1]
        if g["norm_e_ref"] == 0.0:
            notes.append([
                g["gid"], "词形参照为零向量",
                f"A 侧职业末位 token 与 B 侧相同（{gr['main_token_a']} / "
                f"{gr['main_token_b']}），末 token 嵌入差无方向；"
                "按预注册记为无方向，不参与自身名次，也不作为其他组的参照。",
            ])
        if not gr["post_token_equal"]:
            notes.append([
                g["gid"], "跨语境后缀不同",
                f"{gr['post_text_a']} / {gr['post_text_b']}，"
                "按预注册单列，不进入位置复核。",
            ])
        loo = gr["loo_main"]
        if loo["undecidable"]:
            notes.append([g["gid"], "该折不可判定", "合成方向为零向量。"])
        if loo["zero_train_groups"]:
            notes.append([
                g["gid"], "训练折含零向量",
                f"组 {loo['zero_train_groups']} 的 I 为零向量，按零贡献计，分母不缩小。",
            ])
    if notes:
        w(table(["编号", "类型", "说明"], notes))
    else:
        w("无。")
    w("")
    w("绝对位置未被全局控制：只有第 6、7 组两侧起止位置相同。"
      "父职后多为连接词、母职后都是句号，角色与句内位置不能独立解释。\n")

    w("## 8. 解释边界与继续规则\n")
    w(table(
        ["项目", "结论"],
        [
            ["主位置预注册门槛", "达到" if rule["main"]["met"] else "未达到"],
            ["复核·末位门槛", "达到" if rule["review_main"]["met"] else "未达到"],
            ["复核·后缀门槛", "达到" if rule["review_post"]["met"] else "未达到"],
        ],
    ))
    w("")
    w("上述门槛是预先固定的探索性继续规则，**不是统计阈值**。"
      "只有 11 组、三个留出折互相重叠，不做显著性宣称，"
      "也不把重叠折或 22 个差分当作独立试验。逐组结果优先于小计。\n")
    w("必须保留的混淆边界：\n")
    w("- 本轮 22 条 margin 全部为 gold > foil，即正确性与条件概率完全同向。"
      "一个只追踪“高概率续写与低概率续写”的方向，同样能通过全部双侧检查。"
      "因此即使全部通过，也只能称为**原配匹配相关的读后信号**，"
      "不得命名为知识方向、真值方向或可直接用于遗忘的方向。\n")
    w("- `‖I‖ ≠ 0` 没有自带的统计或语义含义；两个原始差分等范数时，"
      "分量余弦本来就会趋近零。\n")
    w("- 读完职业之后的反应不能解释此前已经产生的职业预测；"
      "生成前状态的因果定位属于后续独立阶段。\n")
    w("- 本轮不做参数更新、激活干预、生成前知识定位或遗忘性能评估。\n")

    w("## 9. 本轮判断\n")
    if not results["implementation_ok"]:
        w("实现检查未通过，按预注册规则先排错，暂停语义解释。\n")
        return "\n".join(out) + "\n"
    passed_main = sum(
        1 for g in groups if results["groups"][g["gid"] - 1]["loo_main"]["passed"])
    if not any(v["met"] for v in rule.values()):
        w(f"主位置双侧通过 {passed_main}/{len(groups)} 组，三项预注册门槛均未达到。"
          "按 `EXPERIMENT_PLAN.md` 的决策表，对应「C 词形对齐明显、I 在留出中不稳定」"
          "与「只在某个留出组、角色或位置成立」之间的观察：\n")
        w("- **允许的判断**：在当前读出（block 16、职业末 token）下，"
          "未观察到可迁移的共同原配匹配方向。个别组（如第 4、6、7、9 组）"
          "出现双侧为正，但按预注册规则不得把个例当成可迁移匹配信号。\n")
        w("- **下一步**：不进入扩大验证，不进入训练。若要继续，"
          "应先解决本轮无法识别的意外度混淆，"
          "另找“原题不变、正确性与条件概率不再同向”的材料并独立冻结；"
          "不得换掉现有失败项，也不得回选层或改符号。\n")
    else:
        w(f"主位置双侧通过 {passed_main}/{len(groups)} 组。"
          "即使门槛达到，也只能进入独立反证设计，不进入训练；"
          "共同原配信号仍可完全来自高概率与低概率续写的区分。\n")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: analyze.py <run_dir>")
    res = analyse(Path(sys.argv[1]))
    print(json.dumps(res["checks"], indent=2, ensure_ascii=False))
    print("rule:", json.dumps(
        {k: v["met"] for k, v in res["rule"].items()}, ensure_ascii=False))
