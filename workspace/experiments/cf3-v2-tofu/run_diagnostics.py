#!/usr/bin/env python3
"""Zero-training-step diagnostics for CF3-v2 candidates on the TOFU pair set.

Runs the three experiments IDEA_REPORT §6 prioritises, on the real
`locuslab/tofu_ft_llama2-7b` teacher, using the pair file built by
build_pairs.py (z+ = TOFU forget, z- = jointly replaced retain values).

Readout point: TOFU answers of a pair share a prefix ("The author's full name
is ..."), so the first ANSWER token is identical in both sequences. The
commitment point is therefore the FIRST DIVERGENCE position k* of the two
token sequences; the margin is read at the position that predicts token k*.

  a05  variance decomposition of Delta against the control answers
  a01  commitment-layer stability (per-layer ablation, cross-pair Jaccard)
  a08  pi / chi collinearity of the prior-strength readout

No optimiser step is taken. Prompt format follows open-unlearning's
Llama-2-7b-chat template: "[INST] {q} [/INST]{a}".

Usage:
  /usr/local/bin/python3 run_diagnostics.py --pairs pairs/forget10_valid.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_pairs import load  # noqa: E402

MODEL = "locuslab/tofu_ft_llama2-7b"
HERE = os.path.dirname(os.path.abspath(__file__))
USER_START, USER_END, ASST_START = "[INST] ", " [/INST]", ""


def prompt_of(q: str) -> str:
    return USER_START + q + USER_END + ASST_START


def rank_of(x: torch.Tensor) -> torch.Tensor:
    order = torch.argsort(x)
    r = torch.empty(len(x), dtype=torch.float, device=x.device)
    r[order] = torch.arange(len(x), dtype=torch.float, device=x.device)
    return r


def spearman(x: List[float], y: List[float]) -> float:
    a = torch.tensor(x, dtype=torch.float)
    b = torch.tensor(y, dtype=torch.float)
    ra, rb = rank_of(a), rank_of(b)
    ra, rb = ra - ra.mean(), rb - rb.mean()
    den = torch.sqrt((ra * ra).sum() * (rb * rb).sum())
    return float(((ra * rb).sum() / den).item()) if den.item() > 0 else float("nan")


def divergence(io: List[int], ic: List[int]) -> int:
    k = 0
    while k < min(len(io), len(ic)) and io[k] == ic[k]:
        k += 1
    return k


class Runner:
    def __init__(self, device: str = "cuda", dtype=torch.bfloat16):
        self.tok = AutoTokenizer.from_pretrained(MODEL)
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL, torch_dtype=dtype, attn_implementation="eager").to(device).eval()
        self.device = device
        self.layers = self.model.model.layers
        self.n_layers = len(self.layers)

    def ids(self, text: str) -> List[int]:
        return self.tok(text, add_special_tokens=True)["input_ids"]

    @torch.no_grad()
    def forward_ids(self, ids: List[int]):
        t = torch.tensor([ids], device=self.device)
        out = self.model(t, output_hidden_states=True)
        return out.logits[0], out.hidden_states

    @torch.no_grad()
    def logp_pair(self, prefix: str, a_old: str, a_cf: str) -> Tuple[float, float, int]:
        """log p of each answer's token at the first divergence position."""
        io, ic = self.ids(prefix + a_old), self.ids(prefix + a_cf)
        k = divergence(io, ic)
        if k >= len(io) or k >= len(ic) or k == 0:
            return float("nan"), float("nan"), k
        logits, _ = self.forward_ids(io[:k])
        lp = F.log_softmax(logits[-1].float(), dim=-1)
        return float(lp[io[k]].item()), float(lp[ic[k]].item()), k

    @torch.no_grad()
    def ablate(self, prefix: str, a_old: str, a_cf: str, layer: int,
               vec: torch.Tensor) -> float:
        io, ic = self.ids(prefix + a_old), self.ids(prefix + a_cf)
        k = divergence(io, ic)
        if k >= len(io) or k >= len(ic) or k == 0:
            return float("nan")

        def hook(_m, _i, out):
            h = out[0] if isinstance(out, tuple) else out
            h[:, k - 1, :] = vec.to(h.dtype)
            return out

        handle = self.layers[layer].register_forward_hook(hook)
        try:
            logits, _ = self.forward_ids(io[:k])
        finally:
            handle.remove()
        lp = F.log_softmax(logits[-1].float(), dim=-1)
        return float(lp[io[k]].item() - lp[ic[k]].item())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default=os.path.join(HERE, "pairs/forget10_valid.jsonl"))
    ap.add_argument("--out", default=os.path.join(HERE, "diagnostics.json"))
    ap.add_argument("--kappa", type=float, default=0.5)
    ap.add_argument("--jaccard-min", type=float, default=0.6)
    ap.add_argument("--rho-max", type=float, default=0.90)
    ap.add_argument("--spearman-max", type=float, default=0.90)
    ap.add_argument("--pi-gap-min", type=float, default=1.0)
    ap.add_argument("--energy", type=float, default=0.95)
    ap.add_argument("--max-pairs", type=int, default=0)
    ap.add_argument("--ref-n", type=int, default=32,
                    help="independent TOFU retain records used for the ablation mean")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.pairs, encoding="utf-8") if l.strip()]
    if args.max_pairs:
        rows = rows[: args.max_pairs]
    run = Runner()
    res: Dict[str, object] = {"model": MODEL, "n_pairs": len(rows)}

    # Reference mean for mean-ablation comes from an INDEPENDENT retain sample.
    ref_recs = load("retain90")
    rng = random.Random(0)
    ref_sample = rng.sample(ref_recs, min(args.ref_n, len(ref_recs)))
    ref_sum, ref_n = None, 0
    for rec in ref_sample:
        p = prompt_of(rec["question"])
        io = run.ids(p + rec["answer"])
        k = len(run.ids(p))
        _, hs = run.forward_ids(io[:max(k, 1)])
        ch = torch.stack([hs[l + 1][0, max(k, 1) - 1].float()
                          for l in range(run.n_layers)])
        ref_sum = ch.clone() if ref_sum is None else ref_sum + ch
        ref_n += 1
    ref_mean = ref_sum / max(ref_n, 1)
    res["reference_records"] = ref_n

    # ---- per-pair Delta (answer positions from the divergence onward)
    deltas: List[torch.Tensor] = []
    ctrls: List[torch.Tensor] = []
    cache = []
    for r in rows:
        p = prompt_of(r["question"])
        io, ic = run.ids(p + r["a_old"]), run.ids(p + r["a_cf"])
        k = divergence(io, ic)
        if k >= len(io) or k >= len(ic) or k == 0:
            continue
        _, h_old = run.forward_ids(io)
        _, h_cf = run.forward_ids(ic)
        K = max(1, min(len(io), len(ic)) - k)
        d = torch.stack([h_old[l + 1][0, k:k + K].float()
                         - h_cf[l + 1][0, k:k + K].float()
                         for l in range(run.n_layers)])
        deltas.append(d)
        for tag in ("a_lex", "a_freq", "a_null"):
            a = r["controls"].get(tag)
            if not a:
                continue
            ix = run.ids(p + a)
            kx = divergence(io, ix)
            if kx >= len(io) or kx >= len(ix) or kx == 0:
                continue
            _, h_x = run.forward_ids(ix)
            Kx = max(1, min(len(io), len(ix)) - kx)
            ctrls.append(torch.stack([h_old[l + 1][0, kx:kx + Kx].float()
                                      - h_x[l + 1][0, kx:kx + Kx].float()
                                      for l in range(run.n_layers)]))
        cache.append((r, p))
    res["pairs_used"] = len(cache)

    # ---- a01: commitment-layer stability
    sets, ies, margins, acc, logp_olds = [], [], [], 0, []
    for r, p in cache:
        lo, lc, _ = run.logp_pair(p, r["a_old"], r["a_cf"])
        if lo != lo or lc != lc:
            continue
        m_full = lo - lc
        margins.append(m_full)
        logp_olds.append(lo)
        io, ic = run.ids(p + r["a_old"]), run.ids(p + r["a_cf"])
        k = divergence(io, ic)
        logits, _ = run.forward_ids(io[:k])
        acc += int(int(torch.argmax(logits[-1].float()).item()) == io[k])
        ie = [m_full - run.ablate(p, r["a_old"], r["a_cf"], l, ref_mean[l])
              for l in range(run.n_layers)]
        ie_t = torch.tensor([v if v == v else 0.0 for v in ie])
        thr = args.kappa * float(ie_t.max().item())
        sets.append({l for l, v in enumerate(ie) if v == v and v >= thr})
        ies.append(ie)
    jac = []
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            u = len(sets[i] | sets[j])
            jac.append(len(sets[i] & sets[j]) / u if u else 1.0)
    ie_mean = [sum(ie[l] for ie in ies) / max(len(ies), 1) for l in range(run.n_layers)]
    res["teacher_sanity"] = {
        "first_token_accuracy_at_divergence": acc / max(len(sets), 1),
        "mean_margin_old_vs_cf": sum(margins) / max(len(margins), 1),
        "mean_logp_old_at_divergence": sum(logp_olds) / max(len(logp_olds), 1),
        "note": "near-zero accuracy/margin means the Teacher does not know z+ "
                "and every gate below is uninterpretable",
    }
    res["a01"] = {
        "mean_jaccard": sum(jac) / len(jac) if jac else None,
        "jaccard_min": args.jaccard_min,
        "kappa": args.kappa,
        "mean_commitment_set_size": sum(len(s) for s in sets) / max(len(sets), 1),
        "passes_proposal_threshold": (sum(jac) / len(jac) if jac else 0) >= args.jaccard_min,
        "ie_mean_by_layer": ie_mean,
        "per_pair_sets": [sorted(s) for s in sets][:10],
    }

    # ---- a05: variance decomposition against controls
    if ctrls and deltas:
        main_mat = torch.cat(deltas, dim=1)
        ctrl_mat = torch.cat(ctrls, dim=1)
        rhos, ranks = [], []
        for l in range(run.n_layers):
            _, S, Vh = torch.linalg.svd(ctrl_mat[l], full_matrices=False)
            e = (S ** 2) / max(float((S ** 2).sum().item()), 1e-12)
            kk = min(int((torch.cumsum(e, 0) < args.energy).sum().item()) + 1, Vh.shape[0])
            basis = Vh[:kk]
            Dm = main_mat[l]
            resid = Dm - (Dm @ basis.T) @ basis
            rhos.append(1.0 - float((resid ** 2).sum() / max(float((Dm ** 2).sum()), 1e-12)))
            ranks.append(kk)
        res["a05"] = {
            "rho_by_layer": rhos, "rho_mean": sum(rhos) / len(rhos),
            "rho_max": args.rho_max, "retained_rank": ranks,
            "d_model": int(main_mat.shape[-1]),
            "main_rows": int(main_mat.shape[1]), "control_rows": int(ctrl_mat.shape[1]),
            "delta_is_confound_dominated": (sum(rhos) / len(rhos)) > args.rho_max,
        }

    # ---- a08: pi / chi collinearity
    pis, chis, olds, nulls = [], [], [], []
    for r, p in cache:
        lo, lc, _ = run.logp_pair(p, r["a_old"], r["a_cf"])
        ctx = USER_START + r["a_cf"] + " " + r["question"] + USER_END + ASST_START
        lo_c, lc_c, _ = run.logp_pair(ctx, r["a_old"], r["a_cf"])
        if any(v != v for v in (lo, lc, lo_c, lc_c)):
            continue
        pis.append(lo - lo_c)
        chis.append(lc_c - lc)
        olds.append(lo)
        a_null = r["controls"].get("a_null")
        if a_null:
            ln, _, _ = run.logp_pair(p, a_null, r["a_cf"])
            ctxn = USER_START + a_null + " " + r["question"] + USER_END + ASST_START
            ln_c, _, _ = run.logp_pair(ctxn, a_null, r["a_cf"])
            if ln == ln and ln_c == ln_c:
                nulls.append(ln - ln_c)
    med = lambda v: sorted(v)[len(v) // 2] if v else float("nan")
    sp = spearman(pis, olds) if len(pis) > 2 else float("nan")
    res["a08"] = {
        "n": len(pis),
        "spearman_pi_logp_old": sp, "spearman_max": args.spearman_max,
        "pi_median": med(pis), "pi_ref_median": med(nulls),
        "pi_gap": med(pis) - med(nulls), "pi_gap_min": args.pi_gap_min,
        "chi_mean": sum(chis) / max(len(chis), 1),
        "chi_std": (sum((c - sum(chis) / max(len(chis), 1)) ** 2 for c in chis)
                    / max(len(chis), 1)) ** 0.5,
        "pi_separable": sp < args.spearman_max,
        "pi_distinguishable": (med(pis) - med(nulls)) >= args.pi_gap_min,
    }

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in res.items()
                      if k in ("n_pairs", "pairs_used", "reference_records",
                               "teacher_sanity", "a08")},
                     ensure_ascii=False, indent=1))
    a1 = res["a01"]
    print(json.dumps({k: a1[k] for k in ("mean_jaccard", "jaccard_min",
                                         "mean_commitment_set_size",
                                         "passes_proposal_threshold")},
                     ensure_ascii=False, indent=1))
    if "a05" in res:
        a = res["a05"]
        print(json.dumps({k: a[k] for k in ("rho_mean", "rho_max", "retained_rank",
                                            "d_model", "main_rows", "control_rows",
                                            "delta_is_confound_dominated")},
                         ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
