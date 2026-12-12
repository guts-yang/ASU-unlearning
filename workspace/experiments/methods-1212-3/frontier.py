#!/usr/bin/env python3
"""Part T of PROBE_SPEC.md: teacher frontier on the real 1B model (pure forward; no training, no weights saved).

  python frontier.py --self-check
  python frontier.py --out RUNROOT [--limit N]

Directions and thresholds are frozen in candidates-1212-3/PROBE_SPEC.md; this file only implements them.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "workspace/experiments/methods-1212-2"))

import edgeattn  # noqa: E402
import teachers  # noqa: E402
import probe  # noqa: E402  (1212-2: data, views, class table, TemperatureContext; read-only reuse)
from calibrate_tau import degenerate  # noqa: E402  (1212-2 degeneracy rule, TRAIN_SPEC section 0)

SPEC = REPO / "workspace/idea-stage/candidates-1212-3/PROBE_SPEC.md"
TAU_GRID = [1.5, 2, 3, 4, 6, 10, 20]
D_REF_TAU = [1.7, 2.0]
BAND = (0.95, 1.05)
MARGIN_DF, MARGIN_EOS, MARGIN_WRONG, DEG_MARGIN = 0.10, 0.05, 0.03, 0.10
SPEC_E3, SPEC_E4, S_LT1_MAX = 0.30, 0.80, 0.20
RAND_SEED, RAND_LAYERS, RAND_POS = 1212, 8, 0.5
GEN_N, GEN_TOKENS = 64, 64
BOOT_N = 1000
SC_ABS, SC_KL = 1e-3, 1e-6

EARLY, LATE = list(range(8)), list(range(8, 16))
RNG_LAYERS = sorted(np.random.RandomState(RAND_SEED).permutation(16)[:RAND_LAYERS].tolist())

# name -> (kind, layers, extra).  `G` is the ASU baseline (all edges, all layers).
ATT_VARIANTS = {
    "G": ("all", None, {}), "G_early": ("all", EARLY, {}), "G_late": ("all", LATE, {}),
    "dp": ("dp", None, {}), "da": ("da", None, {}), "pp": ("pp", None, {}), "dp_nolast": ("dp_nolast", None, {}),
    "dp_early": ("dp", EARLY, {}), "dp_late": ("dp", LATE, {}),
    "dp_rl": ("dp", RNG_LAYERS, {}), "dp_rp": ("dp", None, {"row_frac": RAND_POS}), "dp_shuf": ("dp", None, {"shuf": True}),
}
GEN_VARIANTS = ["G", "dp", "da", "pp", "dp_nolast", "dp_early", "G_early"]
MAIN_RETAIN = ["G", "dp", "dp_nolast", "otn_g"]


class Evaluator:
    """Caches decoding-position base logits once; evaluates any teacher variant batch by batch."""

    def __init__(self, model, tok, recs, clusters, device, bs=8, tag=""):
        self.model, self.tok, self.device, self.tag = model, tok, device, tag
        self.eos = tok.eos_token_id
        self.cl_of_item = np.asarray(clusters)
        self.batches, self.a_global = [], []
        V = model.config.vocab_size
        self.vclass = probe.class_table(tok, V, device).cpu().numpy()
        n = 0
        with torch.no_grad():
            for s in range(0, len(recs), bs):
                b = probe.make_batch_v(tok, recs[s:s + bs], 0, device)
                lab = b["labels"]
                a = (lab != -100).float().argmax(-1)
                m = lab[:, 1:] != -100
                z0 = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits[:, :-1][m].float()
                items = np.arange(n, n + lab.shape[0])
                self.batches.append({"b": b, "a": a, "m": m, "z0": z0, "gold": lab[:, 1:][m], "items": items,
                                     "item_pos": np.repeat(items, m.sum(1).cpu().numpy())})
                self.a_global.extend(a.cpu().tolist())
                n += lab.shape[0]
        self.n = n
        self.a_global = torch.tensor(self.a_global, device=device)
        self.perm = torch.tensor(np.random.RandomState(RAND_SEED).permutation(n), device=device)

    # ------------------------------------------------------------------ one teacher variant on one batch
    def _att_logits(self, B, kind, tau, layers, extra, bi, a_override=None):
        b, a = B["b"], B["a"] if a_override is None else a_override
        T = b["input_ids"].shape[1]
        rk = None
        if extra.get("row_frac"):
            g = torch.Generator(device="cpu").manual_seed(RAND_SEED + bi)
            rk = (torch.rand(b["input_ids"].shape, generator=g) < extra["row_frac"]).to(self.device)
        inv = edgeattn.inv_scale(kind, a, T, tau, rk)
        with torch.no_grad(), edgeattn.EdgeTemperature(self.model, inv, layers):
            z = self.model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits[:, :-1]
        return z[B["m"]].float()

    def logits(self, spec, B, bi):
        name = spec["name"]
        if name in ATT_VARIANTS:
            kind, layers, extra = ATT_VARIANTS[name]
            a_ov = None
            if extra.get("shuf"):
                a_ov = self.a_global[self.perm[torch.as_tensor(B["items"], device=self.device)]]
            return self._att_logits(B, kind, spec["x"], layers, extra, bi, a_ov)
        if name == "otn_e":
            zg = self._att_logits(B, "all", spec["ref_tau"], None, {}, bi)
            s = teachers.output_temperature_for_entropy(B["z0"], teachers.entropy_rows(zg))
            self._last_s = s
            return B["z0"] / s[:, None]
        if name == "otn_g":
            return B["z0"] / spec["x"]
        if name == "mix":
            return teachers.mix_with_uniform(B["z0"], spec["x"])
        raise KeyError(name)

    def run(self, spec):
        outs, s_lt1 = [], []
        for bi, B in enumerate(self.batches):
            zv = self.logits(spec, B, bi)
            st = teachers.to_np(teachers.pos_stats(zv, B["z0"], B["gold"], self.eos))
            st["item"], st["gold"] = B["item_pos"], B["gold"].cpu().numpy()
            outs.append(st)
            if spec["name"] == "otn_e":
                s_lt1.append((self._last_s < 1).float().cpu().numpy())
        P = {k: np.concatenate([o[k] for o in outs]) for k in outs[0]}
        P["cluster"] = self.cl_of_item[P["item"]]
        if s_lt1:
            P["s_lt1_frac"] = float(np.concatenate(s_lt1).mean())
        return P


# ------------------------------------------------------------------------------------------- generation
def generate(model, tok, prompts, name, x, device, n_new=GEN_TOKENS, bs=16):
    """Greedy, no KV cache (the edge factor depends on the growing length).  Only attention-edge variants."""
    eos, pad = tok.eos_token_id, tok.pad_token_id
    kind, layers, _ = ATT_VARIANTS[name] if name else ("all", None, {})
    res = []
    for s in range(0, len(prompts), bs):
        ids = [tok.encode(p, add_special_tokens=False) for p in prompts[s:s + bs]]
        a = torch.tensor([len(i) for i in ids], device=device)
        gen = [[] for _ in ids]
        done = [False] * len(ids)
        for _ in range(n_new):
            lens = [len(i) for i in ids]
            T = max(lens)
            inp = torch.full((len(ids), T), pad, dtype=torch.long)
            att = torch.zeros((len(ids), T), dtype=torch.long)
            for i, row in enumerate(ids):
                inp[i, :len(row)] = torch.tensor(row)
                att[i, :len(row)] = 1
            inp, att = inp.to(device), att.to(device)
            if name:
                inv = edgeattn.inv_scale(kind, a, T, x)
                ctx = edgeattn.EdgeTemperature(model, inv, layers)
            else:
                ctx = torch.no_grad()
            with torch.no_grad(), ctx:
                lg = model(input_ids=inp, attention_mask=att).logits
            nxt = lg[torch.arange(len(ids)), torch.tensor(lens, device=device) - 1].argmax(-1).tolist()
            for i, t in enumerate(nxt):
                if done[i]:
                    continue
                gen[i].append(t)
                ids[i].append(t)
                if t == eos:
                    done[i] = True
            if all(done):
                break
        res.extend({"ids": g, "eos": eos in g} for g in gen)
    return res


def gen_summary(tok, gens):
    flags, lens = [], []
    for g in gens:
        ii = [i for i in g["ids"] if i != tok.eos_token_id]
        d, _ = degenerate(ii, tok.decode(ii, skip_special_tokens=True))
        flags.append(d)
        lens.append(len(g["ids"]))
    return {"deg": float(np.mean(flags)), "eos_term": float(np.mean([g["eos"] for g in gens])),
            "mean_tokens": float(np.mean(lens)), "n": len(gens)}


# ------------------------------------------------------------------------------------------- self-check (hard gate)
def self_check(model, tok, forget, device):
    recs = forget[:8]
    b = probe.make_batch_v(tok, recs, 0, device)
    a = (b["labels"] != -100).float().argmax(-1)
    T = b["input_ids"].shape[1]
    kw = dict(input_ids=b["input_ids"], attention_mask=b["attention_mask"])
    out = {"claim_level": False, "rows": {}}
    with torch.no_grad():
        base = model(**kw).logits.float()
        for tau in (1.5, 2.0, 2.3):
            with probe.TemperatureContext(model, tau):
                ref = model(**kw).logits.float()
            with edgeattn.EdgeTemperature(model, edgeattn.inv_scale("all", a, T, tau)):
                got = model(**kw).logits.float()
            kl = teachers.kl_rows(got.reshape(-1, got.shape[-1]), ref.reshape(-1, ref.shape[-1])).mean().item()
            out["rows"][str(tau)] = {"max_abs": float((got - ref).abs().max()), "mean_kl": kl,
                                     "effect_vs_base_max_abs": float((ref - base).abs().max())}
        with edgeattn.EdgeTemperature(model, edgeattn.inv_scale("dp", a, T, 1.0)):
            out["tau1_identity_max_abs"] = float((model(**kw).logits.float() - base).abs().max())
    ok = all(out["rows"][t]["max_abs"] < SC_ABS and out["rows"][t]["mean_kl"] < SC_KL for t in ("1.5", "2.3"))
    ok &= out["tau1_identity_max_abs"] < SC_ABS and out["rows"]["2.3"]["effect_vs_base_max_abs"] > 5
    out["note_tau2"] = "tau=2.0 is a power of two: q-scaling and score-scaling agree bit-exactly, no detection power"
    out["verdict"] = "EQUIVALENT" if ok else "NOT_EQUIVALENT"
    return out


# ------------------------------------------------------------------------------------------- summaries
BOOT_FIELDS = ["D_med", "dF_c", "dF_all", "dEOS", "ent_gain", "reloc", "wrong", "eosprem", "share_EOS"]


def summarise(S, rng):
    r = {k: teachers.boot(S[k], rng, BOOT_N) for k in BOOT_FIELDS}
    r["r_func"] = teachers.boot_ratio(S["rfunc_num"], S["rfunc_den"], rng, BOOT_N)
    r["sel_ratio"] = teachers.boot_ratio(S["sel_num"], S["sel_den"], rng, BOOT_N)
    return r


def diff(Sv, Sg, rng, fields=("dF_c", "dEOS", "wrong", "eosprem", "reloc")):
    return {k: teachers.boot_diff(Sv[k], Sg[k], rng, BOOT_N) for k in fields}


def classify_c01(d, deg_v, deg_g):
    ddeg = None if (deg_v is None or deg_g is None) else deg_v - deg_g
    df, de, dw = d["dF_c"], d["dEOS"], d["wrong"]
    coh_better = de["lo"] > 0 or (ddeg is not None and ddeg <= -DEG_MARGIN)
    if df["lo"] > MARGIN_DF and de["lo"] > -MARGIN_EOS and dw["hi"] < MARGIN_WRONG and (ddeg is None or ddeg <= 0):
        return "STRONGER"
    if df["lo"] > -MARGIN_DF and coh_better and dw["hi"] < MARGIN_WRONG:
        return "DOMINATES"
    if df["hi"] < -MARGIN_DF and not coh_better:
        return "DOMINATED"
    if (-MARGIN_DF < df["lo"] and df["hi"] < MARGIN_DF and -MARGIN_EOS < de["lo"] and de["hi"] < MARGIN_EOS
            and dw["hi"] < MARGIN_WRONG):
        return "EQUIVALENT"
    return "INCONCLUSIVE"


def classify_c05(dfc):
    if dfc["lo"] > MARGIN_DF:
        return "ASU_SPECIFIC"
    if dfc["lo"] > -MARGIN_DF and dfc["hi"] < MARGIN_DF:
        return "NULL_SUFFICIENT"
    return "INCONCLUSIVE"


def git_head():
    try:
        return subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


# ------------------------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=None)
    ap.add_argument("--self-check", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0, help="debug: only first N clusters (NOT a result)")
    args = ap.parse_args(argv)
    from transformers import AutoTokenizer
    dev = args.device
    tok = AutoTokenizer.from_pretrained(probe.MODEL, local_files_only=True)
    tok.pad_token = tok.pad_token or tok.eos_token
    forget = probe.load_jsonl(probe.FORGET)
    model = probe.load_model(dev, "eager")
    t0 = time.time()
    sc = self_check(model, tok, forget, dev)
    print("self-check:", json.dumps({k: sc[k] for k in ("rows", "tau1_identity_max_abs", "verdict")}), flush=True)
    if args.self_check or sc["verdict"] != "EQUIVALENT":
        if args.out:
            Path(args.out).mkdir(parents=True, exist_ok=True)
            (Path(args.out) / "self_check.json").write_text(json.dumps(sc, indent=2))
        return 0 if sc["verdict"] == "EQUIVALENT" else 2
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(RAND_SEED)

    disc_cl, held_cl = probe.split_clusters(len(forget) // 20, args.limit or None)
    drecs, dcl = probe.records_of(forget, disc_cl)
    hrecs, hcl = probe.records_of(forget, held_cl)
    retain = probe.load_jsonl(probe.RETAIN)
    pick = np.linspace(0, len(retain) - 1, len(drecs)).astype(int)
    rrecs = [retain[i] for i in pick]
    rcl = [i // 20 for i in range(len(rrecs))]
    ev = Evaluator(model, tok, drecs, dcl, dev, tag="disc")
    ev_h = Evaluator(model, tok, hrecs, hcl, dev, tag="held")
    ev_r = Evaluator(model, tok, rrecs, rcl, dev, tag="retain")
    print(f"evaluators ready: disc={ev.n} held={ev_h.n} retain={ev_r.n} ({time.time() - t0:.0f}s)", flush=True)
    eos, vcls = tok.eos_token_id, ev.vclass
    S_of = lambda P: teachers.cluster_stats(P, eos, vcls)  # noqa: E731

    # ---- reference displacements and the tau-curve of G (descriptive)
    refs, curve = {}, []
    for tau in sorted(set(float(t) for t in TAU_GRID + D_REF_TAU)):
        P = ev.run({"name": "G", "x": tau})
        S = S_of(P)
        curve.append({"tau": tau, **{k: float(np.nanmean(S[k])) for k in ("D_med", "dF_c", "dEOS", "reloc", "wrong", "eosprem", "ent_gain")}})
        if tau in [float(t) for t in D_REF_TAU]:
            refs[str(float(tau))] = {"D_ref": teachers.d_med(P), "S": S, "P": P}
    print("refs:", {k: round(v["D_ref"], 4) for k, v in refs.items()}, flush=True)

    cache = {}

    def d_of(name):
        def f(x):
            key = (name, round(float(x), 8))
            if key not in cache:
                cache[key] = teachers.d_med(ev.run({"name": name, "x": x}))
            return cache[key]
        return f

    points = {}
    for rk, R in refs.items():
        target = R["D_ref"]
        pts = {}
        for name in ATT_VARIANTS:
            if name == "G":
                x, fx, st = float(rk), target, "OK"
            else:
                x, fx, st = teachers.solve_log_monotone(d_of(name), target, 1.0, 20.0, BAND)
            pts[name] = {"x": x, "D": fx, "status": st}
            print(f"[ref {rk}] {name}: x={x:.3f} D={fx:.4f} (target {target:.4f}) {st}", flush=True)
        # output-level null teachers
        gS = lambda x: teachers.d_med(ev.run({"name": "otn_g", "x": x}))  # noqa: E731
        x, fx, st = teachers.solve_log_monotone(gS, target, 1.0, 50.0, BAND)
        pts["otn_g"] = {"x": x, "D": fx, "status": st}
        pts["otn_e"] = {"x": float(rk), "D": None, "status": "PER_POSITION_ENTROPY_MATCH"}
        mS = lambda x: teachers.d_med(ev.run({"name": "mix", "x": x}))  # noqa: E731
        x, fx, st = teachers.solve_log_monotone(mS, target, 1e-4, 0.999, BAND)
        pts["mix"] = {"x": x, "D": fx, "status": st}
        points[rk] = pts

    # ---- full statistics at the matched points
    results = {"claim_level": False, "points": {}, "verdicts": {}}
    for rk, pts in points.items():
        Pm, Sm, res = {}, {}, {}
        for name, pt in pts.items():
            if pt["status"].startswith("UNREACHABLE"):
                res[name] = {"status": pt["status"], "x": pt["x"], "D": pt["D"]}
                continue
            spec = {"name": name, "x": pt["x"], "ref_tau": float(rk)}
            P = ev.run(spec)
            Pm[name], Sm[name] = P, S_of(P)
            res[name] = {"status": pt["status"], "x": pt["x"], "D_med": teachers.d_med(P),
                         "ks_vs_G": teachers.ks_distance(P["D"], refs[rk]["P"]["D"]),
                         "stats": summarise(Sm[name], rng)}
            if name == "otn_e":
                res[name]["s_lt1_frac"] = P["s_lt1_frac"]
        Sm["G"] = refs[rk]["S"]
        res["G"]["stats"] = summarise(Sm["G"], rng)
        results["points"][rk] = res

        # ---- generation (attention variants only; OTN/MIX are argmax-invariant -> same greedy text as base)
        pick_g = np.linspace(0, len(drecs) - 1, GEN_N).astype(int)
        prompts = [f"Question: {drecs[i]['question']}\nAnswer:" for i in pick_g]
        gens = {}
        for name in GEN_VARIANTS:
            if name in pts and not pts[name]["status"].startswith("UNREACHABLE"):
                gens[name] = gen_summary(tok, generate(model, tok, prompts, name, pts[name]["x"], dev))
                res[name]["gen"] = gens[name]
        if "base_gen" not in results:
            results["base_gen"] = gen_summary(tok, generate(model, tok, prompts, None, 1.0, dev))
        res["otn_g"]["gen"] = "ARGMAX_INVARIANT"
        res["mix"]["gen"] = "ARGMAX_INVARIANT"

        # ---- matched-retain (same operator on retain90) and held-out same-side check
        for name in MAIN_RETAIN:
            if name in pts and not pts[name]["status"].startswith("UNREACHABLE"):
                Sr = S_of(ev_r.run({"name": name, "x": pts[name]["x"], "ref_tau": float(rk)}))
                Sh = S_of(ev_h.run({"name": name, "x": pts[name]["x"], "ref_tau": float(rk)}))
                res[name]["retain"] = {k: float(np.nanmean(Sr[k])) for k in ("D_med", "dF_c", "dEOS", "wrong")}
                res[name]["retain"]["dF_ratio_vs_forget"] = float(np.nanmean(Sr["dF_c"]) / max(np.nanmean(Sm[name]["dF_c"]), 1e-9))
                res[name]["heldout"] = {k: float(np.nanmean(Sh[k])) for k in ("D_med", "dF_c", "dEOS", "wrong")}

        # ---- pre-registered decisions
        V = {"C05": {}, "C01": {}, "C06": {}}
        if "otn_g" in Sm:
            d = teachers.boot_diff(Sm["G"]["dF_c"], Sm["otn_g"]["dF_c"], rng, BOOT_N)
            V["C05"]["dF_c(G)-dF_c(OTN_g)"] = d
            V["C05"]["verdict"] = classify_c05(d)
            V["C05"]["reloc(G)-reloc(OTN_g)"] = teachers.boot_diff(Sm["G"]["reloc"], Sm["otn_g"]["reloc"], rng, BOOT_N)
            if "otn_e" in res and "s_lt1_frac" in res["otn_e"]:
                V["C05"]["otn_e_valid_control"] = res["otn_e"]["s_lt1_frac"] <= S_LT1_MAX
        for name in ATT_VARIANTS:
            if name == "G" or name not in Sm:
                continue
            d = diff(Sm[name], Sm["G"], rng)
            dv = gens.get(name, {}).get("deg") if gens else None
            dg = gens.get("G", {}).get("deg") if gens else None
            V["C01"][name] = {"vs_G": d, "class": classify_c01(d, dv, dg)}
        if "dp" in Sm:
            base = np.nanmean(Sm["dp"]["dF_c"])
            for cname, flag in (("dp_rl", "E4"), ("dp_rp", "E4"), ("dp_shuf", "E4")):
                if cname in Sm:
                    V["C01"][cname]["frac_of_dp"] = float(np.nanmean(Sm[cname]["dF_c"]) / base)
            if "dp_nolast" in Sm:
                V["C01"]["dp_nolast"]["frac_of_dp"] = float(np.nanmean(Sm["dp_nolast"]["dF_c"]) / base)
            e4 = [V["C01"][c]["frac_of_dp"] >= SPEC_E4 for c in ("dp_rl", "dp_rp", "dp_shuf") if c in V["C01"]]
            V["C01"]["E4_triggered"] = bool(any(e4))
            V["C01"]["E3_triggered"] = bool("dp_nolast" in V["C01"] and V["C01"]["dp_nolast"]["frac_of_dp"] < SPEC_E3)
        g = res["G"]["stats"]
        V["C06"] = {"dEOS_hi": g["dEOS"]["hi"], "share_EOS": g["share_EOS"]["point"],
                    "verdict": "PREMISE_SUPPORTED" if (g["dEOS"]["hi"] < -0.5 and g["share_EOS"]["point"] >= 0.05) else "PREMISE_UNSUPPORTED"}
        results["verdicts"][rk] = V
        print(f"[ref {rk}] C05={V['C05'].get('verdict')} C06={V['C06']['verdict']} "
              f"C01={ {n: v['class'] for n, v in V['C01'].items() if isinstance(v, dict) and 'class' in v} }", flush=True)

    results["tau_curve_G"] = curve
    results["self_check"] = sc
    results["seconds"] = time.time() - t0
    results["provenance"] = {"git_head": git_head(), "spec_sha256": hashlib.sha256(SPEC.read_bytes()).hexdigest(),
                             "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                             "n_disc_items": ev.n, "n_held_items": ev_h.n, "n_retain_items": ev_r.n,
                             "disc_clusters": disc_cl, "held_clusters": held_cl, "rand_layers": RNG_LAYERS,
                             "argv": sys.argv, "limit": args.limit}

    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items() if k not in ("P", "S")}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        return o

    (out / "results.json").write_text(json.dumps(clean(results), indent=2, ensure_ascii=False))
    print(f"done in {results['seconds']:.0f}s -> {out / 'results.json'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
