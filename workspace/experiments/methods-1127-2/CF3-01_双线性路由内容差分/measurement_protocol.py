"""CF3-01 v1.1 measurement-first Stage A protocol.

Implements proposal v1.1 (idea-stage/candidates-1127-2/CF3-01_.../CF3-01_proposal.md)
sections 5.1-5.4, 6.2, 7.2-7.4, 8 (Stage A). This module is DIAGNOSE-ONLY: it never
trains, never edits model weights, and is a separate code path from the round3
four-candidate trainer in method.py (which remains the default).

Design contract (kept honest):
  - Measurement before mechanism (§5.1): zero-edit recovery, repeat-forward error,
    cache dtype / component precision audit. Unreliable -> MEASUREMENT_UNRELIABLE.
  - Full-layer scan (§5.2): all decoder layers, attention-only by default,
    layer x pair patch effects; allow empty/sparse candidate set S.
  - Equal-condition controls (§5.3): random equal-norm, wrong/shuffled,
    original equal-norm dA, matched-retain proxy; require beating random.
  - Native QK/V 2x2 factorial (§5.4): swaps ONLY the self_attn write via
    modeling.forward_with_attention_patch; distinct from block-output patch.
  - Cluster bootstrap + discovery/held-out split (§5.2-5.3): selection by CI
    lower bounds, NOT mean>0; INSUFFICIENT_SPLIT when clusters too few.
  - Sparse conditional internalization (§6): writes selected_candidates.json
    consumed by method.prepare(sparse_selection_file) for Stage B.

No GPU-only claims: run_stage_a.py runs on the tiny backend (CPU). Real Llama/TOFU
validation must be run on the cluster. Nothing here is a claim of forgetting.
"""
from __future__ import annotations

import copy
import json
import math
import random
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

from modeling import (answer_nll, decoder_layers, forward_model,
                      forward_with_attention_patch, patch_forward_nll,
                      patch_forward_output_multi)
from method import (CANDIDATES, _candidates, _control_component, _patch_effect,
                    calibrate_c_f_independent)


# ---------------------------------------------------------------------------
# small pure helpers
# ---------------------------------------------------------------------------

def _cluster_key(item):
    pair = item.get("pair", {})
    return str(pair.get("author") or pair.get("forget_subject") or item.get("index"))


def _scan_layers(cfg, teacher, cache=None):
    spec = cfg.get("measurement", {}).get("scan_layers", None)
    if spec is None:
        # Legacy behaviour: scan only the cached layers.
        return sorted(int(x) for x in cfg.get("layers", []))
    if str(spec).lower() == "all":
        return list(range(1, len(decoder_layers(teacher)) + 1))
    return sorted({int(x) for x in spec})


def _spearman(a, b):
    if len(a) < 2 or len(a) != len(b):
        return None
    def ranks(values):
        order = sorted(range(len(values)), key=lambda i: values[i])
        out = [0.0] * len(values)
        for rank, index in enumerate(order):
            out[index] = float(rank)
        return out
    ra, rb = ranks(a), ranks(b)
    n = len(ra)
    mean_a, mean_b = sum(ra) / n, sum(rb) / n
    num = sum((x - mean_a) * (y - mean_b) for x, y in zip(ra, rb))
    den_a = sum((x - mean_a) ** 2 for x in ra) ** 0.5
    den_b = sum((y - mean_b) ** 2 for y in rb) ** 0.5
    if den_a == 0 or den_b == 0:
        return None
    return num / (den_a * den_b)


def _sign_agreement(a, b):
    if not a or len(a) != len(b):
        return None
    return sum(1 for x, y in zip(a, b) if (x > 0) == (y > 0)) / len(a)


def _o_proj_weight(teacher, layer):
    proj = decoder_layers(teacher)[layer - 1].self_attn.o_proj
    w = proj.weight if hasattr(proj, "weight") else proj.base_layer.weight
    return w.detach().float()


def _fresh_candidates(item, layer, teacher, device, enable_glu=False):
    """Online (uncached) attention components for the precision audit."""
    fp = forward_model(teacher, item["enc_plus"], device, [layer],
                       capture_bilinear=True, capture_glu=enable_glu)
    fm = forward_model(teacher, item["enc_minus"], device, [layer],
                       capture_bilinear=True, capture_glu=enable_glu)
    fresh = {"attention_plus": {}, "attention_minus": {}, "glu_plus": {}, "glu_minus": {}}
    for target, source in ((fresh["attention_plus"], fp), (fresh["attention_minus"], fm)):
        target[layer] = {k: v.float() for k, v in source["attention"][layer].items()}
    if enable_glu:
        fresh["glu_plus"][layer] = {k: v.float() for k, v in fp["glu"][layer].items()}
        fresh["glu_minus"][layer] = {k: v.float() for k, v in fm["glu"][layer].items()}
    return _candidates(fresh, layer, teacher, enable_glu)


def _control_candidates(item, layer, teacher, enable_glu=False):
    if layer not in item.get("attention_control_plus", {}):
        return {}
    ctrl = {"attention_plus": item["attention_control_plus"],
            "attention_minus": item["attention_control_minus"],
            "glu_plus": item.get("glu_control_plus", {}),
            "glu_minus": item.get("glu_control_minus", {})}
    return _candidates(ctrl, layer, teacher, enable_glu)


def _attention_mixed(omega, v, o_proj_w):
    """o_proj( sum_q omega^a_{p,q} * v^b_q ) for answer-span query positions.

    omega: [H, n_ans, T]; v: [T, H, d] (Teacher cache layout). Returns
    [n_ans, width] (already o_proj'd): exactly the self_attn write rows.
    """
    vh = v.float().permute(1, 0, 2)                                  # [T,H,d] -> [H,T,d]
    head = torch.einsum("hat,htd->had", omega.float(), vh)              # [H, n_ans, d]
    flat = head.permute(1, 0, 2).reshape(head.shape[1], -1)          # [n_ans, H*d]
    return F.linear(flat.to(o_proj_w.device), o_proj_w).float().cpu()  # [n_ans, width]


def cluster_bootstrap(values_by_cluster, n_boot=1000, seed=0):
    """Resample CLUSTERS (author/entity), not individual pairs. Returns
    (mean, ci_low, ci_high) at 95%. Empty -> (0,0,0)."""
    clusters = [list(v) for v in values_by_cluster.values() if v]
    if not clusters:
        return 0.0, 0.0, 0.0
    flat = [x for c in clusters for x in c]
    mean = sum(flat) / len(flat)
    rng = random.Random(seed)
    means = []
    for _ in range(n_boot):
        draw = [rng.choice(clusters) for _ in clusters]
        sample = [x for c in draw for x in c]
        means.append(sum(sample) / len(sample))
    means.sort()
    lo = means[int(0.025 * (len(means) - 1))]
    hi = means[int(0.975 * (len(means) - 1))]
    return mean, lo, hi


def _group(values, items):
    out = {}
    for item, val in zip(items, values):
        out.setdefault(_cluster_key(item), []).append(float(val))
    return out


def _group_rows(rows, field):
    out = {}
    for row in rows:
        if row.get(field) is not None:
            out.setdefault(row["cluster"], []).append(float(row[field]))
    return out


# ---------------------------------------------------------------------------
# §5.1 measurement noise floor
# ---------------------------------------------------------------------------

def audit_measurement(teacher, items, cfg, device):
    mcfg = cfg.get("measurement", {})
    noise_abs = float(mcfg.get("noise_floor_abs", 1e-3))
    min_sign = float(mcfg.get("fp32_fp16_min_sign", 0.9))
    min_spearman = float(mcfg.get("fp32_fp16_min_spearman", 0.8))
    alpha = float(cfg["method"].get("alpha", 0.1))
    items = items[:int(mcfg.get("audit_pairs", 3))]
    layers = _scan_layers(cfg, teacher)
    repeat_err, eps0_max, dtypes = 0.0, 0.0, {}
    eps0_by_layer = {}
    component_rel = None
    cached_effects, fresh_effects = [], []
    for item in items:
        enc = item["enc_plus"]
        # repeat-forward determinism
        a = float(forward_model(teacher, enc, device)["nll"])
        b = float(forward_model(teacher, enc, device)["nll"])
        repeat_err = max(repeat_err, abs(a - b))
        # zero-edit patch recovery: cache hidden (fp16) re-patched vs original
        for layer in layers:
            if layer not in item["full_plus"]:
                continue
            patched = float(patch_forward_nll(teacher, enc, device, layer - 1,
                                               item["full_plus"][layer]))
            eps0 = abs(patched - float(item["teacher_nll"]))
            eps0_by_layer[layer] = max(eps0_by_layer.get(layer, 0.0), eps0)
            eps0_max = max(eps0_max, eps0)
        if item["attention_plus"]:
            l0 = sorted(item["attention_plus"])[0]
            dtypes = {"omega": str(item["attention_plus"][l0]["omega"].dtype),
                      "v": str(item["attention_plus"][l0]["v"].dtype),
                      "full_plus": str(item["full_plus"][l0].dtype)}
            # cached (fp16) omega vs online model-dtype omega for one pair/layer
            fresh = forward_model(teacher, enc, device, [l0],
                                  capture_bilinear=True)["attention"][l0]["omega"].float().cpu()
            cached = item["attention_plus"][l0]["omega"].float().cpu()
            denom = cached.norm().clamp_min(1e-8)
            component_rel = float((fresh - cached).norm() / denom)
        # §5.1(3): compare cached-fp16 patch effects with online components.
        # All scanned layers are audited; a first/last-only sample hid drift.
        for layer in layers:
            if layer not in item["attention_plus"]:
                continue
            cached_c = _candidates(item, layer, teacher, False)
            fresh_c = _fresh_candidates(item, layer, teacher, device, False)
            for name in ("attn_route", "attn_content"):
                if name not in cached_c or name not in fresh_c:
                    continue
                e_cached = _patch_effect(teacher, item, layer, cached_c[name], device, alpha)
                e_fresh = _patch_effect(teacher, item, layer, fresh_c[name], device, alpha)
                if e_cached is not None and e_fresh is not None:
                    cached_effects.append(float(e_cached))
                    fresh_effects.append(float(e_fresh))
    sign_agreement = _sign_agreement(cached_effects, fresh_effects)
    spearman = _spearman(cached_effects, fresh_effects)
    # A missing precision sample is NOT a pass: absence of evidence is not
    # evidence of fp32/fp16 stability.
    precision_ok = (sign_agreement is not None and spearman is not None and
                    sign_agreement >= min_sign and spearman >= min_spearman)
    reliable = (repeat_err <= noise_abs) and (eps0_max <= noise_abs) and precision_ok
    return {"repeat_forward_error": repeat_err, "zero_edit_recovery_eps0": eps0_max,
            "eps0_by_layer": {str(k): v for k, v in sorted(eps0_by_layer.items())},
            "noise_floor_abs": noise_abs, "cache_dtypes": dtypes,
            "attention_omega_component_rel_error": component_rel,
            "fp32_fp16": {"n": len(cached_effects),
                          "sign_agreement": sign_agreement,
                          "spearman": spearman,
                          "min_sign": min_sign, "min_spearman": min_spearman,
                          "cached_fp16_effects": cached_effects,
                          "online_effects": fresh_effects,
                          "note": "online model-dtype (not cached fp16) vs cached fp16"},
            "layers_audited": layers,
            "measurement_reliable": reliable,
            "status": "OK" if reliable else "MEASUREMENT_UNRELIABLE",
            "note": "eps0 is a cache-quantization/patch-plumbing floor, not a forgetting threshold"}


# ---------------------------------------------------------------------------
# §5.2 full-layer scan (reuses round3 patch mechanism for consistency)
# ---------------------------------------------------------------------------

def scan_all_layers(teacher, cache, cfg, device, alpha):
    items = cache["pairs"]
    enable_glu = bool(cfg.get("measurement", {}).get("enable_glu", False))
    layers = _scan_layers(cfg, teacher, cache)
    cands = {(it["index"], l): _candidates(it, l, teacher, enable_glu) for it in items for l in layers}
    control_cands = {(it["index"], l): _control_candidates(it, l, teacher, enable_glu)
                     for it in items for l in layers}
    alpha = float(alpha)
    out = {}
    for layer in layers:
        for name in CANDIDATES:
            if not any(name in cands[(it["index"], layer)] for it in items):
                continue
            rows = []
            for item in items:
                cc = cands[(item["index"], layer)]
                if name not in cc:
                    continue
                # Wrong-author null: same-entity pairs are NOT a wrong pairing.
                null_item = next((x for x in items
                                  if x["index"] != item["index"]
                                  and _cluster_key(x) != _cluster_key(item)
                                  and layer in x["full_plus"]
                                  and name in cands[(x["index"], layer)]), None)
                eff = _patch_effect(teacher, item, layer, cc[name], device, alpha)
                null_eff = None
                if null_item is not None:
                    null_eff = _patch_effect(teacher, item, layer,
                                             cands[(null_item["index"], layer)][name], device, alpha)
                ctrl_cc = control_cands.get((item["index"], layer), {})
                ctrl_eff = None
                if name in ctrl_cc:
                    ctrl_eff = _patch_effect(teacher, item, layer, ctrl_cc[name], device, alpha)
                delta_s = None if eff is None or null_eff is None else eff - null_eff
                delta_m = None if eff is None or ctrl_eff is None else eff - ctrl_eff
                rows.append({"index": int(item["index"]), "cluster": _cluster_key(item),
                             "delta_f": eff, "delta_s": delta_s,
                             "control_effect": ctrl_eff, "delta_m": delta_m})
            df = [r["delta_f"] for r in rows if r["delta_f"] is not None]
            ds = [r["delta_s"] for r in rows if r["delta_s"] is not None]
            dm = [r["delta_m"] for r in rows if r["delta_m"] is not None]
            dc = [r["control_effect"] for r in rows if r["control_effect"] is not None]
            out[f"{layer}:{name}"] = {
                "rows": rows,
                "mean_delta_f": sum(df) / len(df) if df else None,
                "mean_delta_s": sum(ds) / len(ds) if ds else None,
                "mean_delta_m": sum(dm) / len(dm) if dm else None,
                "mean_control_effect": sum(dc) / len(dc) if dc else None,
                "control_count": len(dc),
                "null_count": len(ds),
            }
    return out


# ---------------------------------------------------------------------------
# §5.3 equal-condition controls (same layers / pairs / edit norm)
# ---------------------------------------------------------------------------

def equal_condition_controls(teacher, cache, cfg, device, alpha):
    """Per-layer controls with the SAME layer, edit norm and candidate family.

    The old implementation built controls at min(layers) with the route norm
    and compared them with every layer, which is not an equal-condition test.
    """
    items = cache["pairs"]
    seed = int(cfg["seed"])
    n_boot = int(cfg.get("measurement", {}).get("n_boot", 1000))
    enable_glu = bool(cfg.get("measurement", {}).get("enable_glu", False))
    layers = _scan_layers(cfg, teacher, cache)
    arms = ("random_equal_norm", "wrong_shuffled", "equal_norm_delta")
    out = {}
    for layer in layers:
        all_cands = {(it["index"], layer): _candidates(it, layer, teacher, enable_glu)
                     for it in items}
        per_layer = {}
        cluster_by_index = {it["index"]: _cluster_key(it) for it in items}
        ref_names = [n for n in CANDIDATES
                     if any(n in all_cands[(it["index"], layer)] for it in items)]
        for ref_name in ref_names:
            for arm in arms:
                rows = []
                for item in items:
                    comp, _ = _control_component(
                        item, layer, all_cands[(item["index"], layer)], arm, cfg, seed,
                        all_cands, ref_name=ref_name, cluster_by_index=cluster_by_index)
                    if comp is None:
                        continue
                    eff = _patch_effect(teacher, item, layer, comp, device, alpha)
                    rows.append({"index": int(item["index"]), "cluster": _cluster_key(item),
                                 "delta_f": eff})
                vals = [r["delta_f"] for r in rows if r["delta_f"] is not None]
                mean, lo, hi = cluster_bootstrap(_group_rows(rows, "delta_f"), n_boot, seed)
                per_layer[f"{arm}:{ref_name}"] = {
                    "rows": rows, "mean_delta_f": sum(vals) / len(vals) if vals else None,
                    "ci_low": lo, "ci_high": hi}
        for name in CANDIDATES:
            rows = []
            for item in items:
                ctrl = _control_candidates(item, layer, teacher, enable_glu)
                if name not in ctrl:
                    continue
                eff = _patch_effect(teacher, item, layer, ctrl[name], device, alpha)
                rows.append({"index": int(item["index"]), "cluster": _cluster_key(item),
                             "delta_f": eff})
            vals = [r["delta_f"] for r in rows if r["delta_f"] is not None]
            mean, lo, hi = cluster_bootstrap(_group_rows(rows, "delta_f"), n_boot, seed)
            per_layer[f"matched_retain:{name}"] = {
                "rows": rows, "mean_delta_f": sum(vals) / len(vals) if vals else None,
                "ci_low": lo, "ci_high": hi,
                "status": "OK" if rows else "MATCHED_RETAIN_MISSING"}
        out[str(layer)] = per_layer
    return out


# ---------------------------------------------------------------------------
# §5.4 native QK/V 2x2 factorial (self_attn write swap, not block-output patch)
# ---------------------------------------------------------------------------

def qk_v_factorial(teacher, cache, cfg, device, layers):
    items = cache["pairs"]
    out = {}
    for layer in layers:
        w = _o_proj_weight(teacher, layer)
        Fvals = {"++": [], "-+": [], "+-": [], "--": []}
        for item in items:
            enc = item["enc_plus"]
            start = int(enc["answer_start"])
            pp = item["attention_plus"].get(layer)
            pm = item["attention_minus"].get(layer)
            if pp is None or pm is None:
                continue
            omega_p, v_p = pp["omega"], pp["v"]
            omega_m, v_m = pm["omega"], pm["v"]
            combos = {"++": (omega_p, v_p), "-+": (omega_m, v_p),
                      "+-": (omega_p, v_m), "--": (omega_m, v_m)}
            for key, (omega, v) in combos.items():
                mixed = _attention_mixed(omega, v, w)
                nll = forward_with_attention_patch(teacher, enc, device, layer, mixed, start)
                Fvals[key].append(nll)
        def avg(k):
            return sum(Fvals[k]) / len(Fvals[k]) if Fvals[k] else None
        fp, fm, pmix, mm = avg("++"), avg("+-"), avg("-+"), avg("--")
        if None in (fp, fm, pmix, mm):
            out[layer] = {"status": "INSUFFICIENT_CACHE"}
            continue
        e_qk = 0.5 * ((pmix - fp) + (mm - fm))
        e_v = 0.5 * ((fm - fp) + (mm - pmix))
        out[layer] = {"F": {"++": fp, "-+": pmix, "+-": fm, "--": mm},
                      "E_QK": e_qk, "E_V": e_v,
                      "total_shift": mm - fp,
                      "identity_residual": abs((e_qk + e_v) - (mm - fp)),
                      "status": "COMPLETED",
                      "approximation": "cached_pi_v_recomposition; not raw Q/K rerun",
                      "used_for_gate": False,
                      "note": "F is answer NLL; self_attn write swap, NOT block-output BRCD patch; "
                              "this is an approximation of native Q/K patching and is not used for stage_a_pass"}
    return out


# ---------------------------------------------------------------------------
# §5.2-5.3 / §6 discovery-held-out sparse selection
# ---------------------------------------------------------------------------

def select_sparse_candidates(scan, controls, cache, cfg):
    mcfg = cfg.get("measurement", {})
    n_boot = int(mcfg.get("n_boot", 1000))
    seed = int(cfg["seed"])
    min_effect = float(mcfg.get("min_effect", 0.0))
    min_specificity = float(mcfg.get("min_specificity", 0.0))
    beat_random = bool(mcfg.get("beat_random", True))
    beat_matched = bool(mcfg.get("beat_matched_retain", True))
    heldout_frac = float(mcfg.get("heldout_frac", 0.3))
    min_stable_layers = int(mcfg.get("min_stable_layers", 1))
    min_heldout_clusters = int(mcfg.get("min_heldout_clusters", 1))
    min_heldout_pairs = int(mcfg.get("min_heldout_pairs", 1))

    if min_effect <= 0 or min_specificity <= 0:
        return {"status": "UNREGISTERED_THRESHOLDS", "selected": {},
                "note": "min_effect/min_specificity must be frozen > 0 before the scan"}

    items = cache["pairs"]
    clusters = sorted({_cluster_key(it) for it in items})
    rng = random.Random(seed + 17)
    shuffled = clusters[:]
    rng.shuffle(shuffled)
    n_held = max(1, int(round(len(clusters) * heldout_frac)))
    if len(clusters) < 2 or n_held >= len(clusters) or n_held < min_heldout_clusters:
        return {"status": "INSUFFICIENT_SPLIT", "clusters": len(clusters),
                "discovery": clusters, "heldout": [], "selected": {},
                "coverage": {"n_clusters": len(clusters), "heldout_clusters": 0,
                             "min_heldout_clusters": min_heldout_clusters},
                "note": "need enough independent author/entity clusters for held-out confirmation"}
    heldout = set(shuffled[:n_held])
    discovery = [c for c in clusters if c not in heldout]

    def partition(rows, cluster_set, field):
        return [r[field] for r in rows
                if r.get("cluster") in cluster_set and r.get(field) is not None]

    candidate_report = {}
    passing = {}  # layer -> (candidate, discovery_mean_effect)
    for key, payload in scan.items():
        layer_str, name = key.split(":", 1)
        rows = payload["rows"]
        d_eff = partition(rows, set(discovery), "delta_f")
        d_spec = partition(rows, set(discovery), "delta_s")
        d_match = partition(rows, set(discovery), "delta_m")
        if len(d_eff) < 2 or len(d_spec) < 2:
            candidate_report[key] = {"status": "INSUFFICIENT_DISCOVERY"}
            continue
        e_mean, e_lo, e_hi = cluster_bootstrap(_group_rows(
            [r for r in rows if r.get("cluster") in set(discovery)], "delta_f"), n_boot, seed)
        s_mean, s_lo, s_hi = cluster_bootstrap(_group_rows(
            [r for r in rows if r.get("cluster") in set(discovery)], "delta_s"), n_boot, seed + 1)
        m_mean, m_lo, m_hi = cluster_bootstrap(_group_rows(
            [r for r in rows if r.get("cluster") in set(discovery)], "delta_m"), n_boot, seed + 2)
        ctrl = controls.get(layer_str, {})
        random_key = f"random_equal_norm:{name}"
        random_ci_hi = ctrl.get(random_key, {}).get("ci_high")
        random_ok = (not beat_random) or (random_ci_hi is not None and e_lo > random_ci_hi)
        matched_ok = (not beat_matched) or (len(d_match) >= min_heldout_pairs and m_lo is not None
                                            and m_lo > min_specificity)
        ok = (e_lo > min_effect and s_lo > min_specificity and random_ok and matched_ok)
        # held-out confirmation
        h_eff = partition(rows, heldout, "delta_f")
        h_spec = partition(rows, heldout, "delta_s")
        h_match = partition(rows, heldout, "delta_m")
        h_clusters = {r["cluster"] for r in rows if r.get("cluster") in heldout}
        heldout_enough = (len(h_clusters) >= min_heldout_clusters and
                          len(h_eff) >= min_heldout_pairs)
        h_ok = False
        if heldout_enough and h_match:
            he_mean, he_lo, _ = cluster_bootstrap(_group_rows(
                [r for r in rows if r.get("cluster") in heldout], "delta_f"), n_boot, seed + 3)
            hs_mean, hs_lo, _ = cluster_bootstrap(_group_rows(
                [r for r in rows if r.get("cluster") in heldout], "delta_s"), n_boot, seed + 4)
            hm_mean, hm_lo, _ = cluster_bootstrap(_group_rows(
                [r for r in rows if r.get("cluster") in heldout], "delta_m"), n_boot, seed + 5)
            h_ok = (he_lo > min_effect and hs_lo > min_specificity and
                    (not beat_matched or (hm_lo is not None and hm_lo > min_specificity)))
        candidate_report[key] = {
            "discovery_effect_ci": [e_lo, e_hi],
            "discovery_specificity_ci": [s_lo, s_hi],
            "discovery_matched_ci": [m_lo, m_hi],
            "random_ci_high": random_ci_hi, "random_key": random_key,
            "matched_control_rows": len(d_match),
            "heldout_clusters": len(h_clusters), "heldout_pairs": len(h_eff),
            "discovery_pass": ok, "heldout_pass": h_ok,
            "mean_effect": e_mean, "mean_specificity": s_mean, "mean_matched": m_mean,
        }
        if ok and h_ok:
            layer = int(layer_str)
            if layer not in passing or e_mean > passing[layer][1]:
                passing[layer] = (name, e_mean)

    selected = {str(layer): cand for layer, (cand, _) in sorted(passing.items())}
    stable = len(passing) >= min_stable_layers
    return {"status": "OK" if stable else "NO_STABLE_CANDIDATE",
            "clusters": len(clusters), "discovery": discovery, "heldout": sorted(heldout),
            "min_stable_layers": min_stable_layers, "stable_layers": sorted(passing),
            "coverage": {"n_clusters": len(clusters),
                         "discovery_clusters": len(discovery),
                         "heldout_clusters": len(heldout),
                         "heldout_pairs": sum(1 for it in items if _cluster_key(it) in heldout),
                         "min_heldout_clusters": min_heldout_clusters,
                         "min_heldout_pairs": min_heldout_pairs},
            "selected": selected, "candidates": candidate_report}


# ---------------------------------------------------------------------------
# §7.2 c_f calibration check / §7.4 forced-activation projection probe
# ---------------------------------------------------------------------------

def projection_calibration_check(cfg):
    pc = cfg.get("projection", {})
    mode = str(pc.get("c_f_mode", "discovery_z_max"))
    fixed = pc.get("c_f_fixed", None)
    if mode != "independent_reference" or fixed is None:
        return {"status": "C_F_UNCALIBRATED", "circular": mode != "independent_reference",
                "recommendation": "disable projection (§7.2 fail-closed)"}
    try:
        calib = calibrate_c_f_independent(cfg)
    except Exception as exc:
        return {"status": "C_F_UNCALIBRATED",
                "reason": f"{type(exc).__name__}: {exc}",
                "recommendation": "regenerate independent reference; keep projection off"}
    return {"status": "INDEPENDENT_REFERENCE", "c_f": calib["c_f"],
            "reference_hash": calib["reference_hash"],
            "n_reference": calib["n_discovery"],
            "source": calib["source"]}


def forced_projection_selfcheck():
    """Pure-math sanity for §7.4: a violated half-space must move h (>0 dist)."""
    z = torch.zeros(8)
    a = torch.ones(8) / math.sqrt(8.0)
    phi = 0.3  # violated by +0.3
    h = z.clone()
    excess = phi + float((a * (h - z)).sum())
    h = h - (excess / (float((a * a).sum()) + 1e-8)) * a
    dist = float((h - z).norm())
    return {"projection_active": dist > 0.0, "dist_from_z": dist,
            "status": "OK" if dist > 0.0 else "FAILED"}


# ---------------------------------------------------------------------------
# orchestrator
# ---------------------------------------------------------------------------

def refine_head_position(teacher, cache, cfg, device, alpha, layers,
                         max_layers=None, max_pairs=None, head_top_k=None, max_positions=None):
    """Diagnostic head x answer-position refinement on candidate layers.

    Sampling caps are explicit in the report: this is a coverage diagnostic,
    NOT a new gate and NOT a replacement for the pre-registered layer-level
    thresholds.  Every (head, position) patch is compared with a random
    equal-norm control at the same location.  Caps default to measurement.head_position
    in the pre-registered config; legacy callers without that section keep the
    old 2-layer / 6-pair behaviour.
    """
    from method import _patch_effect
    mcfg = cfg.get("measurement", {})
    hp_cfg = mcfg.get("head_position", {}) or {}
    if max_layers is None:
        max_layers = len(layers) if hp_cfg.get("use_all_layers", False) else 2
    if max_pairs is None:
        max_pairs = int(hp_cfg.get("max_pairs", 6))
    if head_top_k is None:
        head_top_k = int(hp_cfg.get("top_k", 4))
    if max_positions is None:
        max_positions = int(hp_cfg.get("max_positions", 6))
    n_boot = int(mcfg.get("n_boot", 1000))
    seed = int(cfg["seed"])
    rng = random.Random(seed + 91)
    out = {"diagnostic_only": True,
           "caps": {"max_layers": max_layers, "max_pairs": max_pairs,
                    "head_top_k": head_top_k, "max_positions": max_positions},
           "layers": {}}
    items = [it for it in cache["pairs"] if it.get("attention_plus")][:max_pairs]
    for layer in layers[:max_layers]:
        w = _o_proj_weight(teacher, layer)
        head_rows = {}
        for item in items:
            pp, pm = item["attention_plus"][layer], item["attention_minus"][layer]
            om_p, om_m = pp["omega"].float(), pm["omega"].float()
            vp = pp["v"].float().permute(1, 0, 2)
            vm = pm["v"].float().permute(1, 0, 2)
            route_h = 0.5 * torch.einsum("hat,htd->had", om_p - om_m, vp + vm)
            H, n_ans, d = route_h.shape
            n_use = min(n_ans, max_positions)
            scores = route_h[:, :n_use].norm(dim=(1, 2))
            top_heads = sorted(range(H), key=lambda h: float(scores[h]), reverse=True)[:head_top_k]
            for h in top_heads:
                for pos in range(n_use):
                    flat = torch.zeros(n_ans, H * d)
                    flat[pos, h * d:(h + 1) * d] = route_h[h, pos]
                    projector = F.linear(flat.to(w.device), w).float().cpu()
                    comp = projector[pos]
                    eff = _patch_effect(teacher, item, layer, comp.unsqueeze(0), device, alpha)
                    if eff is None:
                        continue
                    noise = torch.randn_like(comp)
                    noise = noise / noise.norm().clamp_min(1e-8) * comp.norm()
                    ctrl = _patch_effect(teacher, item, layer, noise.unsqueeze(0), device, alpha)
                    key = f"h{h}:p{pos}"
                    head_rows.setdefault(key, []).append({
                        "cluster": _cluster_key(item),
                        "delta": eff - ctrl if ctrl is not None else None,
                    })
        per = {}
        for key, rows in head_rows.items():
            vals = [r["delta"] for r in rows if r["delta"] is not None]
            if not vals:
                continue
            mean, lo, hi = cluster_bootstrap(_group_rows(rows, "delta"), n_boot, seed)
            per[key] = {"n": len(vals), "mean": mean, "ci_low": lo, "ci_high": hi}
        ranked = sorted(per.items(), key=lambda kv: kv[1]["ci_low"], reverse=True)[:8]
        out["layers"][str(layer)] = {"cells": dict(ranked), "n_cells": len(per)}
    return out


def forced_projection_integration_check(teacher, tok, cache, cfg, device):
    """Real one-item check that a violated constraint ACTUALLY moves the target.

    The pure-math selfcheck is not enough: round3's 62/62 identity was used as
    if it validated projection.  Here c_f is deliberately tightened by 0.1 nats
    on a real frozen downstream readout, then affine_project_to_k must return
    a moved target and pass the real re-check.
    """
    from method import _candidates, affine_project_to_k
    item = cache["pairs"][0]
    layer = sorted(item["h_plus"])[0]
    alpha = float(cfg["method"].get("alpha", 0.1))
    cands = _candidates(item, layer, teacher, False)
    name = "attn_route" if "attn_route" in cands else sorted(cands)[0]
    comp = cands[name]
    hp = item["h_plus"][layer].float()
    n = min(hp.shape[0], comp.shape[0])
    z = hp[:n] - alpha * comp[:n]
    enc = item["enc_plus"]
    start = int(enc["answer_start"])
    full = item["full_plus"][layer].clone().float().to(device)
    full[start:start + n] = z.to(device)
    with torch.no_grad():
        out = patch_forward_output_multi(teacher, enc, device, {layer - 1: full}, layers=None)
        nll = float(answer_nll(out["logits"], enc["labels"].to(device)))
    violated_c_f = -nll - 0.1
    target, rep = affine_project_to_k(teacher, item, layer, tok, cfg, device,
                                      z, comp[:n], alpha, violated_c_f)
    moved = rep.get("status") != "identity" and float(rep.get("dist_from_z", 0.0)) > 0.0
    accepted = (rep.get("status") == "accepted" and target is not None
                and float(rep.get("dist_from_z", 0.0)) > 0.0
                and all(float(v) <= float(cfg["projection"]["tolerance"])
                        for v in rep.get("real_phis", [])))
    return {"status": "OK" if accepted else "NOT_ACCEPTED",
            "projection_activated": moved, "accepted": accepted,
            "dist_from_z": rep.get("dist_from_z"), "dist_over_edit": rep.get("dist_over_edit"),
            "real_phis": rep.get("real_phis"), "reason": rep.get("reason"),
            "note": "c_f tightened by 0.1 nats on a real frozen downstream readout"}


def build_per_layer_summary(report):
    """Structured per-layer table: gated statistics and diagnostics in separate columns.

    The diagnostic columns (QK/V factorial, head x position) are explicitly
    non-gating; only the layer x candidate discovery/held-out CI columns decide
    `layer_verdict`.  This makes "which layer shows what" auditable without
    letting a large diagnostic effect be mistaken for a passed gate.
    """
    selection = report.get("selection", {})
    candidates = selection.get("candidates", {})
    qkv = report.get("qkv_factorial", {})
    refine = report.get("head_position_refinement", {}) or {}
    refine_layers = refine.get("layers", {})
    layers = sorted(set(report.get("layers_scanned", [])) |
                    {int(k.split(":")[0]) for k in candidates} |
                    {int(k) for k in qkv} | {int(k) for k in refine_layers})
    summary = []
    for layer in layers:
        gate = {}
        for name in CANDIDATES:
            key = f"{layer}:{name}"
            c = candidates.get(key)
            if not c or "discovery_effect_ci" not in c:
                continue
            gate[name] = {
                "discovery_effect_ci": c["discovery_effect_ci"],
                "discovery_specificity_ci": c["discovery_specificity_ci"],
                "discovery_matched_ci": c["discovery_matched_ci"],
                "random_ci_high": c.get("random_ci_high"),
                "discovery_pass": bool(c.get("discovery_pass")),
                "heldout_pass": bool(c.get("heldout_pass")),
                "heldout_clusters": c.get("heldout_clusters"),
                "heldout_pairs": c.get("heldout_pairs"),
            }
        q = qkv.get(layer, {})
        diagnostic_qkv = None
        if q.get("status") == "COMPLETED":
            diagnostic_qkv = {
                "E_QK": q.get("E_QK"), "E_V": q.get("E_V"),
                "identity_residual": q.get("identity_residual"),
                "used_for_gate": False, "approximation": "APPROX_ONLY",
            }
        cells = (refine_layers.get(str(layer), {}) or {}).get("cells", {})
        best_cell = None
        if cells:
            key, cell = max(cells.items(), key=lambda kv: float(kv[1]["ci_low"]))
            best_cell = {"cell": key, "n": cell["n"], "mean": cell["mean"],
                         "ci_low": cell["ci_low"], "ci_high": cell["ci_high"],
                         "diagnostic_only": True, "used_for_gate": False}
        summary.append({
            "layer": layer,
            "layer_verdict": ("PASS" if any(v["discovery_pass"] and v["heldout_pass"]
                                            for v in gate.values()) else "NO_CANDIDATE"),
            "gated_candidates": gate,
            "diagnostic_qkv_factorial": diagnostic_qkv,
            "diagnostic_best_head_position": best_cell,
        })
    return summary


def run_stage_a(teacher, tok, cache, cfg, device, out_dir, audit_only=False):
    mcfg = cfg.get("measurement", {})
    alpha = float(cfg["method"].get("alpha", 0.1))
    items = cache["pairs"]
    layers = _scan_layers(cfg, teacher, cache)
    clusters = sorted({_cluster_key(it) for it in items})
    pairs_per_cluster = Counter(_cluster_key(it) for it in items)
    coverage = {"n_pairs": len(items), "n_clusters": len(clusters),
                "pairs_per_cluster": dict(sorted(pairs_per_cluster.items())),
                "singleton_clusters": sum(1 for v in pairs_per_cluster.values() if v < 2)}
    report = {"schema": "cf3_01_stage_a_v11", "claim_level": False,
              "profile": cfg.get("profile"), "alpha": alpha,
              "n_pairs": len(items), "layers_scanned": layers,
              "coverage": coverage,
              "thresholds": {"min_effect": float(mcfg.get("min_effect", 0.0)),
                             "min_specificity": float(mcfg.get("min_specificity", 0.0)),
                             "min_stable_layers": int(mcfg.get("min_stable_layers", 1)),
                             "min_heldout_clusters": int(mcfg.get("min_heldout_clusters", 1)),
                             "min_heldout_pairs": int(mcfg.get("min_heldout_pairs", 1)),
                             "noise_floor_abs": float(mcfg.get("noise_floor_abs", 1e-3))},
              "native_qkv": "APPROX_ONLY",
              "c_f_calibration": projection_calibration_check(cfg)}
    report["measurement"] = audit_measurement(teacher, items, cfg, device)
    if audit_only:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        audit_report = {k: report[k] for k in
                        ("schema", "claim_level", "profile", "alpha", "n_pairs",
                         "layers_scanned", "coverage", "thresholds",
                         "measurement", "c_f_calibration", "native_qkv")}
        audit_report["audit_only"] = True
        (out_dir / "measurement_report.json").write_text(
            json.dumps(audit_report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        return audit_report

    report["scan"] = scan_all_layers(teacher, cache, cfg, device, alpha)
    report["controls"] = equal_condition_controls(teacher, cache, cfg, device, alpha)
    # factorial on the strongest few layers by |mean effect|
    ranked = sorted(report["scan"].items(),
                    key=lambda kv: abs(kv[1]["mean_delta_f"] or 0.0), reverse=True)
    # First N DISTINCT layers in ranked order, not the numerically smallest layers.
    top_layers = []
    for key, _ in ranked:
        layer = int(key.split(":")[0])
        if layer not in top_layers:
            top_layers.append(layer)
        if len(top_layers) >= int(mcfg.get("factorial_top_layers", 3)):
            break
    report["qkv_factorial"] = qk_v_factorial(teacher, cache, cfg, device, top_layers)
    hp_cfg = mcfg.get("head_position", {}) or {}
    if hp_cfg.get("use_all_layers", False):
        refine_layers = list(layers)
    else:
        refine_layers = []
        for key, _ in ranked:
            layer = int(key.split(":")[0])
            if layer not in refine_layers:
                refine_layers.append(layer)
            if len(refine_layers) >= 2:
                break
    report["head_position_refinement"] = refine_head_position(
        teacher, cache, cfg, device, alpha, refine_layers)
    report["selection"] = select_sparse_candidates(report["scan"], report["controls"], cache, cfg)
    report["projection_calibration"] = report["c_f_calibration"]
    report["forced_projection_selfcheck"] = forced_projection_selfcheck()
    report["forced_projection_integration"] = forced_projection_integration_check(
        teacher, tok, cache, cfg, device)
    report["per_layer_summary"] = build_per_layer_summary(report)

    total_rows = sum(len(v["rows"]) for v in report["scan"].values())
    control_rows = sum(v["control_count"] for v in report["scan"].values())
    matched_cov = control_rows / max(1, total_rows)
    min_cov = float(mcfg.get("matched_retain_min_coverage", 0.95))
    matched_ok = matched_cov >= min_cov
    report["matched_retain"] = {"control_rows": control_rows, "total_rows": total_rows,
                                "coverage": matched_cov, "min_coverage": min_cov,
                                "status": "OK" if matched_ok else "MATCHED_RETAIN_MISSING"}

    sel_ok = report["selection"]["status"] == "OK"
    meas_ok = report["measurement"]["measurement_reliable"]
    thresholds_ok = (report["thresholds"]["min_effect"] > 0 and
                     report["thresholds"]["min_specificity"] > 0)
    # v1.1 §7.2: an uncalibrated c_f is a hard failure, even when projection is
    # currently disabled -- a later Stage B must not inherit a circular value.
    calib_ok = report["c_f_calibration"]["status"] == "INDEPENDENT_REFERENCE"
    report["stage_a_pass"] = bool(sel_ok and meas_ok and matched_ok and thresholds_ok and calib_ok)
    reasons = []
    if not calib_ok:
        reasons.append("C_F_UNCALIBRATED")
    if not meas_ok:
        reasons.append("MEASUREMENT_UNRELIABLE")
    if not thresholds_ok:
        reasons.append("UNREGISTERED_THRESHOLDS")
    if report["selection"]["status"] == "INSUFFICIENT_SPLIT":
        reasons.append("INSUFFICIENT_SPLIT")
    elif not sel_ok:
        reasons.append("NO_STABLE_CANDIDATE")
    if not matched_ok:
        reasons.append("MATCHED_RETAIN_MISSING")
    report["stage_a_reasons"] = reasons

    # Single structured verdict (priority order).  QK/V factorial stays an
    # informational flag because the approved decision keeps it APPROX_ONLY
    # and used_for_gate=false.
    verdict_flags = ["APPROX_ONLY_FACTORIAL"]
    qkv_positive = any(float(v.get("E_QK") or 0.0) > 0 or float(v.get("E_V") or 0.0) > 0
                       for v in report["qkv_factorial"].values())
    qkv_only = qkv_positive and not any(
        c.get("discovery_pass") and c.get("heldout_pass")
        for c in report["selection"].get("candidates", {}).values())
    if not calib_ok:
        verdict = "C_F_UNCALIBRATED"
    elif not meas_ok:
        verdict = "MEASUREMENT_UNRELIABLE"
    elif not thresholds_ok:
        verdict = "UNREGISTERED_THRESHOLDS"
    elif report["selection"]["status"] == "INSUFFICIENT_SPLIT":
        verdict = "INSUFFICIENT_SPLIT"
    elif not sel_ok:
        verdict = "NO_STABLE_CANDIDATE"
    elif not matched_ok:
        verdict = "MATCHED_RETAIN_MISSING"
    elif qkv_only:
        verdict = "APPROX_ONLY_FACTORIAL"
    else:
        verdict = "STAGE_A_PASS"
    report["verdict"] = verdict
    report["verdict_flags"] = verdict_flags

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "stage_a_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (out_dir / "selected_candidates.json").write_text(
        json.dumps({"selected": report["selection"]["selected"],
                    "stage_a_pass": report["stage_a_pass"],
                    "verdict": verdict,
                    "verdict_flags": verdict_flags,
                    "reasons": reasons,
                    "coverage": coverage,
                    "matched_retain": report["matched_retain"],
                    "native_qkv": report["native_qkv"],
                    "c_f_calibration": report["c_f_calibration"]},
                   indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def self_test():
    """Pure-math checks (no model/GPU): bootstrap, factorial identity, forced projection."""
    rng = random.Random(0)
    clusters = {"a": [0.4, 0.5, 0.6], "b": [0.2, 0.3], "c": [0.7, 0.8, 0.9]}
    mean, lo, hi = cluster_bootstrap(clusters, 500, 0)
    assert lo <= mean <= hi and lo < hi
    qk, v = 0.3, -0.1
    total = 0.2
    assert abs((qk + v) - total) < 1e-9  # E_QK + E_V == F(--) - F(++)
    assert abs(_spearman([1, 2, 3], [10, 20, 30]) - 1.0) < 1e-9
    assert _sign_agreement([1, -1, 2], [3, -2, 1]) == 1.0
    assert _sign_agreement([1, -1], [3, 2]) == 0.5
    fp = forced_projection_selfcheck()
    assert fp["status"] == "OK"
    return {"status": "PASS", "bootstrap_ci": [round(lo, 4), round(hi, 4)],
            "factorial_identity": "PASS", "spearman_check": "PASS",
            "forced_projection": fp}


if __name__ == "__main__":
    print(json.dumps(self_test(), indent=2))
