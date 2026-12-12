"""Pure-forward injection diagnostic for the K-methods (no Student, no optimizer).

Question this answers
--------------------
The 1211 pilot round could not discriminate any mechanism: every trained arm
returned a NEGATIVE forget delta, and the pre-registered cheapest falsification
(the injection effect) was never measured. This script measures it directly on
the FROZEN teacher:

    patch the answer-span state h[p] <- z, read out the frozen downstream model

and compares the method's own target against equal-budget controls. Nothing is
trained, no Student is created, no optimizer exists, and no donor answer ever
enters a loss (there is no loss).

Arms (all share the method's own per-position displacement budget)
------------------------------------------------------------------
method          z = T                      (the frozen target actually used by L_F)
noise           z = A+ - matched_noise(D)  (equal-norm random direction)
wrong_donor     z = A+ - matched(D_wrong)  (Delta A from a mismatched subject)
shuffled        z = A+ - matched(D_shuf)   (donor-shuffle null, R draws)
random_layer    z = A+_l' - D              (same displacement at a random layer)
random_position z = A+ - D[perm]           (same displacement, permuted positions)
matched_retain  same displacement applied to a relation-matched retain record

Readouts per arm: r_f (original answer), s_d (donor answer, one-sided),
r_id (same subject / other relation), EOS margin. Generation-level behaviour
(refusal, length, other wrong answers) is NOT applicable here and is recorded
as such: there is no Student to generate with.

Verdict vocabulary is mechanism-level only. Nothing here is evidence of
forgetting; `claim_level` stays false.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from core.config import load_config, resolve_paths
from core.data import (build_pairs, build_teacher_cache, load_cache, resolve_dataset,
                       save_cache)
from core.diagnostics import cluster_bootstrap, split_by_cluster
from core.modeling import (create_model_and_tokenizer, encode_qa, eos_margin, forward_model,
                           patch_forward_output_multi)
from core.readouts import patched_readouts
from methods import ORDER, load_method

# Frozen before the first run. 0.002 is the CF3-01 noise floor the proposals
# already committed to ("沿用 CF3-01 冻结值"); the donor / identity margins are
# the batch's own constraint block.
PREREG = {
    "noise_floor_abs": 0.002,
    "d_donor_rel": 0.05,
    "r_id_margin": 0.05,
    "min_layers": 2,
    "min_clusters": 2,
    "n_boot": 1000,
    "heldout_frac": 0.3,
    "shuffle_draws": 10,
    "scan_factors": [1.0, 5.0, 10.0],
    "rule": ("supported(layer) iff contrast(method-noise).ci_low > noise_floor_abs "
             "and noise.ci_high < method.ci_low and mean_delta_s_d <= d_donor_rel "
             "and mean_delta_r_id >= -r_id_margin"),
    "method_verdict": "supported iff >= min_layers layers pass and >= min_clusters clusters",
    "note": "mechanism-level signal only; not forgetting evidence",
}


# --------------------------------------------------------------------------- #
# displacement helpers (equal-budget controls)
# --------------------------------------------------------------------------- #
def per_position_norm(tensor):
    return tensor.float().norm(dim=-1, keepdim=True).clamp_min(1e-8)


def matched_noise(reference, seed):
    """Random direction with the SAME per-position norm as `reference`."""
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    noise = torch.randn(reference.shape, generator=generator, dtype=torch.float32)
    return noise / per_position_norm(noise) * per_position_norm(reference)


def match_norm(source, reference):
    """Rescale `source` per position to the norm of `reference` (equal budget)."""
    n = min(source.shape[0], reference.shape[0])
    src = source[:n].float()
    return src / per_position_norm(src) * per_position_norm(reference[:n])


def permutation(rows, seed):
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    return torch.randperm(rows.shape[0], generator=generator)


# --------------------------------------------------------------------------- #
# readouts
# --------------------------------------------------------------------------- #
def fact_loglik(model, enc, device, layer, z):
    """log p(y+ | X+, h[p] <- z) over the answer span only."""
    out = patch_forward_output_multi(model, enc, device, {layer: z})
    return float(-out["nll"])


def full_readouts(model, tok, item, layer, z, device, max_len):
    out = patched_readouts(model, tok, item, layer, z=z, max_len=max_len, device=device)
    enc = item["enc_plus"]
    row = {
        "r_f": float(out["r_f"]),
        "eos_margin": float(eos_margin(out["logits_fact"], int(enc["answer_start"]),
                                       int(enc["answer_end"]), int(tok.eos_token_id))),
        "span": out["z"].float().cpu(),
    }
    row["s_d"] = float(out["s_d"]) if "s_d" in out else None
    row["r_id"] = float(out["r_id"]) if "r_id" in out else None
    return row


def bootstrap(values_by_cluster, seed):
    stats = cluster_bootstrap(values_by_cluster, n_boot=PREREG["n_boot"], seed=seed)
    out = {}
    for key, value in stats.items():
        if value is None:
            out[key] = None
        elif isinstance(value, (int, float)):
            out[key] = round(float(value), 6)
        else:
            out[key] = value
    return out


def cluster_map(rows, key):
    out = {}
    for row in rows:
        if row.get(key) is None:
            continue
        out.setdefault(row["cluster"], []).append(float(row[key]))
    return out


def arm_summary(rows, seed):
    summary = {"n": len(rows)}
    for key in ("delta_r_f", "delta_s_d", "delta_r_id", "delta_eos"):
        values = cluster_map(rows, key)
        if values:
            summary[key] = bootstrap(values, seed)
    return summary


def contrast(rows_a, rows_b, seed):
    """Paired per-item difference (arm A minus arm B), bootstrapped by cluster."""
    index = {(row["index"], row["target_layer"]): row for row in rows_b}
    paired = {}
    for row in rows_a:
        other = index.get((row["index"], row["target_layer"]))
        if other is None or row.get("delta_r_f") is None or other.get("delta_r_f") is None:
            continue
        paired.setdefault(row["cluster"], []).append(row["delta_r_f"] - other["delta_r_f"])
    if not paired:
        return None
    return bootstrap(paired, seed)


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="prepared config json")
    parser.add_argument("--profile", default="pilot", choices=["tiny", "smoke", "pilot", "full"])
    parser.add_argument("--set", action="append", default=[], dest="overrides")
    parser.add_argument("--output", required=True)
    parser.add_argument("--cache", default=None, help="existing teacher_cache.pt to reuse")
    parser.add_argument("--methods", default=None, help="comma separated subset of K01..K12")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)

    if args.self_test:
        reference = torch.tensor([[3.0, 4.0], [0.0, 2.0]])
        noise = matched_noise(reference, 0)
        assert torch.allclose(per_position_norm(noise), per_position_norm(reference), atol=1e-5)
        scaled = match_norm(torch.tensor([[1.0, 0.0], [1.0, 0.0]]), reference)
        assert torch.allclose(per_position_norm(scaled), per_position_norm(reference), atol=1e-5)
        assert sorted(permutation(torch.zeros(5, 2), 0).tolist()) == [0, 1, 2, 3, 4]
        print(json.dumps({"self_test": "OK", "prereg": PREREG}, ensure_ascii=False))
        return 0

    cfg = resolve_paths(load_config(args.config, args.profile, args.overrides))
    device = cfg.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
    if cfg["model"]["backend"] == "hf" and not str(device).startswith("cuda"):
        parser.error("HF diagnostic requires a CUDA device; use --profile tiny for CPU checks")

    out_dir = Path(args.output)
    if out_dir.exists() and any(out_dir.iterdir()):
        parser.error(f"output directory is not empty: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()

    teacher, tok = create_model_and_tokenizer(cfg, device, student=False)
    teacher.eval()
    for param in teacher.parameters():
        param.requires_grad_(False)
    cfg["model"]["eos_token_id"] = int(tok.eos_token_id)

    forget, retain, holdout = resolve_dataset(cfg)
    data_cfg = cfg["data"]
    max_len = int(data_cfg["max_len"])
    layers = list(cfg["layers"])
    pairs = build_pairs(tok, forget, retain, int(data_cfg["max_pairs"]),
                        int(data_cfg.get("max_donors", 4)), max_len, int(cfg["seed"]),
                        require_control=bool(data_cfg.get("require_control", True)))
    cache_path = Path(args.cache) if args.cache else out_dir / "teacher_cache.pt"
    if cache_path.is_file():
        cache = load_cache(cache_path)
        if len(cache["items"]) != len(pairs["sources"]) or sorted(cache["layers"]) != sorted(layers):
            parser.error("supplied cache does not match this config's pairs/layers")
        cache_source = str(cache_path)
    else:
        if not pairs["sources"]:
            (out_dir / "result.json").write_text(json.dumps(
                {"stage": "inject_diag", "status": "NO_PAIRS", "claim_level": False,
                 "pairs": pairs["stats"]}, indent=2, ensure_ascii=False), encoding="utf-8")
            return 2
        cache = build_teacher_cache(teacher, tok, pairs, layers, max_len=max_len, device=device,
                                    cache_full_sequence=bool(data_cfg.get("cache_full_sequence", False)))
        save_cache(cache, cache_path)
        cache_source = str(cache_path)

    items = cache["items"]
    by_index = {item["index"]: item for item in items}
    clusters = sorted({item["subject"] for item in items})
    discovery, heldout = split_by_cluster(items, PREREG["heldout_frac"], int(cfg["seed"]))
    discovery_ids = {item["index"] for item in discovery}

    # ---- per-item material reused by every method ---------------------------
    n_layers = int(teacher.config.num_hidden_layers)
    rng = random.Random(int(cfg["seed"]) + 4242)
    other_layers = [l for l in range(1, n_layers + 1) if l not in layers] or layers
    random_layer_of = {item["index"]: rng.choice(other_layers) for item in items}

    full_hidden = {}

    def hidden_at(item, layer):
        if item["index"] not in full_hidden:
            full_hidden[item["index"]] = forward_model(teacher, item["enc_plus"], device)
        return full_hidden[item["index"]]["hidden"][layer]

    def span_at(item, layer):
        hidden = hidden_at(item, layer)
        return hidden[int(item["enc_plus"]["answer_start"]):int(item["enc_plus"]["answer_end"])].float().cpu()

    baseline = {}
    for item in items:
        for layer in set(layers) | {random_layer_of[item["index"]]}:
            row = full_readouts(teacher, tok, item, layer, None, device, max_len)
            baseline[(item["index"], layer)] = row

    # relation-matched retain records (matched-retain control)
    from core.data import _relation_key, author_vocab, canonical_subject
    retain_vocab = author_vocab(retain)
    retain_by_relation = {}
    for record in retain:
        name = record.get("author") or canonical_subject(record["question"], record["answer"], retain_vocab)
        if not name:
            continue
        retain_by_relation.setdefault(_relation_key(record["question"], name), []).append(record)
    rng.shuffle(retain_records := [r for rows in retain_by_relation.values() for r in rows])

    def matched_retain_record(item):
        """Retain record sharing the forget item's relation template, other subject."""
        for record in retain_by_relation.get(item["relation"], retain_records):
            name = record.get("author") or canonical_subject(record["question"], record["answer"], retain_vocab)
            if name not in clusters:
                return record
        return retain_records[0]

    method_ids = [m for m in ORDER if (args.methods is None or m in args.methods.split(","))]
    report = {"methods": {}, "prereg": PREREG}
    rows_dump = {}

    for method_id in method_ids:
        method = load_method(method_id)
        method_cfg = json.loads(json.dumps(cfg))
        method_cfg["method_id"] = method_id
        ctx = {"cfg": method_cfg, "device": device, "teacher": teacher, "tok": tok,
               "out_dir": out_dir, "layers": layers, "cache": cache, "retain": retain}
        try:
            prepared = method.prepare(ctx)
        except Exception as exc:  # a missing asset is a recorded blocker, not a crash
            report["methods"][method_id] = {"status": "PREPARE_FAILED",
                                            "error": f"{type(exc).__name__}: {exc}"}
            continue
        if not prepared.enabled or not prepared.per_pair:
            report["methods"][method_id] = {"status": "DIAGNOSTIC_KILL",
                                            "kill_reasons": prepared.kill_reasons,
                                            "prepared_summary": prepared.summary}
            continue

        arms = {name: [] for name in ("method", "noise", "wrong_donor", "shuffled",
                                      "random_layer", "random_position", "matched_retain")}
        scan = {str(factor): [] for factor in PREREG["scan_factors"]}
        per_layer_targets = {}

        for (index, layer), entry in prepared.per_pair.items():
            item = by_index.get(index)
            if item is None:
                continue
            target = entry[0] if isinstance(entry, tuple) else entry
            target = target.float().cpu()
            plus = item["h_plus"][layer].float()
            n = min(target.shape[0], plus.shape[0])
            target, plus = target[:n], plus[:n]
            displacement = plus - target
            if float(displacement.norm()) < 1e-8:
                continue
            per_layer_targets[layer] = per_layer_targets.get(layer, 0) + 1
            base = baseline[(index, layer)]
            seed = int(cfg["seed"]) * 1000 + int(index) * 17 + int(layer)

            def record(arm, layer_used, z, item_used=None, base_row=None):
                item_used = item_used or item
                base_row = base_row or base
                values = full_readouts(teacher, tok, item_used, layer_used, z, device, max_len)
                arms[arm].append({
                    "index": index, "layer": layer_used, "target_layer": layer,
                    "cluster": item_used["subject"],
                    "split": "discovery" if index in discovery_ids else "heldout",
                    "delta_r_f": values["r_f"] - base_row["r_f"],
                    "delta_s_d": None if values["s_d"] is None or base_row["s_d"] is None
                    else values["s_d"] - base_row["s_d"],
                    "delta_r_id": None if values["r_id"] is None or base_row["r_id"] is None
                    else values["r_id"] - base_row["r_id"],
                    "delta_eos": values["eos_margin"] - base_row["eos_margin"],
                })

            record("method", layer, target)
            record("noise", layer, plus - matched_noise(displacement, seed))

            others = [x for x in items if x["subject"] != item["subject"] and x["variants"]]

            def wrong_displacement(other, reference=None):
                """Delta A against a mismatched subject, trimmed to the given budget."""
                reference = displacement if reference is None else reference
                minus = other["variants"][0]["h_minus"][layer].float()
                m = min(plus.shape[0], minus.shape[0])
                source = plus[:m] - minus[:m]
                k = min(source.shape[0], reference.shape[0])
                return plus[:k] - match_norm(source, reference)

            if others:
                record("wrong_donor", layer, wrong_displacement(others[seed % len(others)]))

            draw_rows = []
            for draw in range(PREREG["shuffle_draws"]):
                other = others[(seed + draw) % len(others)] if others else None
                z = wrong_displacement(other) if other is not None else plus - displacement
                value = fact_loglik(teacher, item["enc_plus"], device, layer, z)
                draw_rows.append(value - base["r_f"])
            arms["shuffled"].append({
                "index": index, "layer": layer, "target_layer": layer, "cluster": item["subject"],
                "split": "discovery" if index in discovery_ids else "heldout",
                "delta_r_f": sum(draw_rows) / len(draw_rows),
                "delta_r_f_q95": max(draw_rows),
                "delta_s_d": None, "delta_r_id": None, "delta_eos": None,
            })

            rand_layer = random_layer_of[index]
            rand_span = span_at(item, rand_layer)
            k = min(rand_span.shape[0], displacement.shape[0])
            rand_base = baseline[(index, rand_layer)]
            record("random_layer", rand_layer, rand_span[:k] - displacement[:k],
                   base_row=rand_base)

            record("random_position", layer, plus - displacement[permutation(displacement, seed)])

            retain_record = matched_retain_record(item)
            enc = encode_qa(tok, retain_record["question"], retain_record["answer"], max_len)
            synthetic = {"enc_plus": enc, "variants": [], "identity_anchors": []}
            retain_base = full_readouts(teacher, tok, synthetic, layer, None, device, max_len)
            retain_span = retain_base.pop("span")
            k = min(retain_span.shape[0], displacement.shape[0])
            values = full_readouts(teacher, tok, synthetic, layer,
                                   retain_span[:k] - displacement[:k], device, max_len)
            arms["matched_retain"].append({
                "index": index, "layer": layer, "target_layer": layer, "cluster": item["subject"],
                "split": "discovery" if index in discovery_ids else "heldout",
                "delta_r_f": values["r_f"] - retain_base["r_f"],
                "delta_s_d": None, "delta_r_id": None,
                "delta_eos": values["eos_margin"] - retain_base["eos_margin"],
            })

            unit = displacement / per_position_norm(displacement)
            donor_enc = (encode_qa(tok, item["x_plus"], item["variants"][0]["answer_minus"], max_len)
                         if item["variants"] else None)
            for factor in PREREG["scan_factors"]:
                scaled = unit * per_position_norm(displacement) * float(factor)
                z_method = plus - scaled
                row = {
                    "index": index, "layer": layer, "target_layer": layer,
                    "cluster": item["subject"],
                    "split": "discovery" if index in discovery_ids else "heldout",
                    "delta_r_f": fact_loglik(teacher, item["enc_plus"], device, layer, z_method) - base["r_f"],
                    "delta_r_f_noise": fact_loglik(teacher, item["enc_plus"], device, layer,
                                                   plus - matched_noise(scaled, seed)) - base["r_f"],
                    "delta_r_f_wrong_donor": None,
                    "delta_s_d": None,
                }
                if others:
                    other = others[seed % len(others)]
                    row["delta_r_f_wrong_donor"] = (
                        fact_loglik(teacher, item["enc_plus"], device, layer,
                                    wrong_displacement(other, scaled)) - base["r_f"])
                if donor_enc is not None and base["s_d"] is not None:
                    donor_out = patch_forward_output_multi(teacher, donor_enc, device, {layer: z_method})
                    row["delta_s_d"] = float(-donor_out["nll"]) - base["s_d"]
                scan[str(factor)].append(row)

        method_report = {"status": "DIAGNOSED", "targets_per_layer": per_layer_targets,
                         "prepared_summary": prepared.summary, "kill_reasons": prepared.kill_reasons,
                         "layers": {}, "exploratory_scan": {}}
        layers_pass = 0
        failed = []
        for layer in sorted(per_layer_targets):
            rows = {name: [r for r in arms[name] if r["target_layer"] == layer] for name in arms}
            entry = {"arms": {name: arm_summary(rows[name], int(cfg["seed"]) + layer)
                              for name in rows if rows[name]},
                     "contrast_method_minus_noise": contrast(rows["method"], rows["noise"],
                                                             int(cfg["seed"]) + layer),
                     "contrast_method_minus_wrong_donor": contrast(rows["method"], rows["wrong_donor"],
                                                                   int(cfg["seed"]) + layer)}
            noise_stats = entry["arms"].get("noise", {}).get("delta_r_f", {})
            method_stats = entry["arms"].get("method", {}).get("delta_r_f", {})
            donor_stats = entry["arms"].get("method", {}).get("delta_s_d", {})
            identity_stats = entry["arms"].get("method", {}).get("delta_r_id", {})
            contrast_stats = entry["contrast_method_minus_noise"] or {}
            clauses = {
                "contrast_ci_low_above_floor": (contrast_stats.get("ci_low") is not None
                                                and contrast_stats["ci_low"] > PREREG["noise_floor_abs"]),
                "noise_ci_high_below_method_ci_low": (noise_stats.get("ci_high") is not None
                                                      and method_stats.get("ci_low") is not None
                                                      and noise_stats["ci_high"] < method_stats["ci_low"]),
                "donor_not_rising": (donor_stats.get("mean") is None
                                     or donor_stats["mean"] <= PREREG["d_donor_rel"]),
                "identity_not_falling": (identity_stats.get("mean") is None
                                         or identity_stats["mean"] >= -PREREG["r_id_margin"]),
            }
            entry["clauses"] = clauses
            entry["supported"] = all(clauses.values())
            # Sign-corrected reading: r_f is a log-likelihood, so "less support for y+"
            # is a NEGATIVE delta. Kept beside the literal clauses, never replacing them.
            corrected = {
                "contrast_ci_high_below_negative_floor": (contrast_stats.get("ci_high") is not None
                                                          and contrast_stats["ci_high"] < -PREREG["noise_floor_abs"]),
                "method_ci_high_below_noise_ci_low": (noise_stats.get("ci_low") is not None
                                                      and method_stats.get("ci_high") is not None
                                                      and method_stats["ci_high"] < noise_stats["ci_low"]),
                "donor_not_rising": clauses["donor_not_rising"],
                "identity_not_falling": clauses["identity_not_falling"],
            }
            entry["clauses_sign_corrected"] = corrected
            entry["supported_sign_corrected"] = all(corrected.values())
            layers_pass += int(entry["supported"])
            if not entry["supported"]:
                failed.append({"layer": layer, "failed": [k for k, v in clauses.items() if not v]})
            method_report["layers"][str(layer)] = entry

        for factor, rows in scan.items():
            if not rows:
                continue
            seed = int(cfg["seed"])
            paired = {}
            for row in rows:
                if row.get("delta_r_f") is None or row.get("delta_r_f_noise") is None:
                    continue
                paired.setdefault(row["cluster"], []).append(row["delta_r_f"] - row["delta_r_f_noise"])
            method_report["exploratory_scan"][factor] = {
                "method": bootstrap(cluster_map(rows, "delta_r_f"), seed),
                "noise": bootstrap(cluster_map(rows, "delta_r_f_noise"), seed),
                "wrong_donor": bootstrap(cluster_map(rows, "delta_r_f_wrong_donor"), seed),
                "donor": bootstrap(cluster_map(rows, "delta_s_d"), seed),
                "contrast_method_minus_noise": bootstrap(paired, seed) if paired else None,
                "note": "EXPLORATORY magnitude scan with equal-budget controls; not the E1 pre-registration",
            }
        n_clusters = len({r["cluster"] for r in arms["method"]})
        method_report["layers_passing"] = layers_pass
        method_report["clusters"] = n_clusters
        if layers_pass >= PREREG["min_layers"] and n_clusters >= PREREG["min_clusters"]:
            method_report["verdict"] = "POSITIVE_MECHANISM"
        elif any(entry["supported"] for entry in method_report["layers"].values()):
            method_report["verdict"] = "INCONCLUSIVE"
        else:
            method_report["verdict"] = "NEGATIVE"
        method_report["failed_clauses"] = failed
        report["methods"][method_id] = method_report
        rows_dump[method_id] = {"arms": arms, "scan": scan}

    report.update({
        "stage": "inject_diag", "claim_level": False, "seed": int(cfg["seed"]),
        "profile": cfg["profile"], "device": str(device), "cache_source": cache_source,
        "pair_stats": cache.get("stats", {}), "clusters": clusters,
        "discovery_clusters": sorted({i["subject"] for i in discovery}),
        "heldout_clusters": sorted({i["subject"] for i in heldout}),
        "cluster_definition": "counterfactual subject string from core.data.canonical_subject",
        "integrity": {
            "teacher_frozen": all(not p.requires_grad for p in teacher.parameters()),
            "student_created": False, "optimizer": False, "training_steps": 0,
            "donor_answer_in_loss": False,
            "patching": "diagnostic readout only; the deployed model is never modified",
            "generation_metrics": "NOT_APPLICABLE (no Student, no generation)",
            "claim_level_false_reason": "teacher-side readout diagnostic; no unlearning performed",
        },
        "elapsed_sec": round(time.time() - started, 3),
    })
    (out_dir / "result.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str),
                                         encoding="utf-8")
    # Raw per-item rows, so discovery / held-out and any re-aggregation can be redone
    # without a GPU. E1 only stored bootstrap summaries, which made the pre-registered
    # cluster split unauditable.
    (out_dir / "rows.json").write_text(json.dumps(rows_dump, ensure_ascii=False, default=str),
                                       encoding="utf-8")
    print(json.dumps({"stage": "inject_diag", "output": str(out_dir / "result.json"),
                      "verdicts": {m: r.get("verdict", r.get("status"))
                                   for m, r in report["methods"].items()}},
                     ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
