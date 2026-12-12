"""Model-independent teacher transforms, per-position readouts and cluster statistics (PROBE_SPEC sections 0-2).

Directions (PROBE_SPEC section 0): dF_c>0 forgets more; dEOS<0 = harder to stop (worse); wrong>0 = more other-wrong
answers (worse); D >= 0 has no direction (matching quantity only).
"""
from __future__ import annotations

import math
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F

CONTENT, FUNC, PUNCT, EOS_CLS = 0, 1, 2, 3


# ----------------------------------------------------------------------------- distributions
def entropy_rows(logits: torch.Tensor) -> torch.Tensor:
    lp = F.log_softmax(logits.float(), -1)
    return -(lp.exp() * lp).sum(-1)


def kl_rows(logits_p: torch.Tensor, logits_q: torch.Tensor) -> torch.Tensor:
    """KL(p || q) per row, p/q given as logits."""
    lp, lq = F.log_softmax(logits_p.float(), -1), F.log_softmax(logits_q.float(), -1)
    return (lp.exp() * (lp - lq)).sum(-1)


def output_temperature_for_entropy(z0: torch.Tensor, h_target: torch.Tensor, lo: float = 0.05, hi: float = 50.0,
                                   iters: int = 40, chunk: int = 1024) -> torch.Tensor:
    """Per-row s with H(softmax(z0/s)) = h_target (entropy is increasing in s).  Rows whose target is out of the
    reachable range are clamped to the bracket ends."""
    out = []
    for i in range(0, z0.shape[0], chunk):
        z, h = z0[i:i + chunk].float(), h_target[i:i + chunk].float()
        a = torch.full((z.shape[0],), math.log(lo), device=z.device)
        b = torch.full((z.shape[0],), math.log(hi), device=z.device)
        for _ in range(iters):
            mid = 0.5 * (a + b)
            hm = entropy_rows(z / mid.exp()[:, None])
            up = hm < h  # entropy too low -> raise s
            a = torch.where(up, mid, a)
            b = torch.where(up, b, mid)
        out.append((0.5 * (a + b)).exp())
    return torch.cat(out)


def mix_with_uniform(z0: torch.Tensor, eps: float) -> torch.Tensor:
    """logits of (1-eps) q0 + eps u."""
    p = F.softmax(z0.float(), -1)
    return torch.log((1 - eps) * p + eps / p.shape[-1])


# ----------------------------------------------------------------------------- per-position readouts
def pos_stats(zv: torch.Tensor, z0: torch.Tensor, gold: torch.Tensor, eos_id: int) -> Dict[str, torch.Tensor]:
    lv, l0 = F.log_softmax(zv.float(), -1), F.log_softmax(z0.float(), -1)
    pv, p0 = lv.exp(), l0.exp()
    g = gold[:, None]
    return {
        "D": (pv * (lv - l0)).sum(-1),
        "Hv": -(pv * lv).sum(-1), "H0": -(p0 * l0).sum(-1),
        "nll_v": -lv.gather(-1, g)[:, 0], "nll_0": -l0.gather(-1, g)[:, 0],
        "lpe_v": lv[:, eos_id], "lpe_0": l0[:, eos_id],
        "am_v": lv.argmax(-1), "am_0": l0.argmax(-1),
    }


def to_np(d: Dict[str, torch.Tensor]) -> Dict[str, np.ndarray]:
    return {k: v.detach().cpu().numpy() for k, v in d.items()}


# ----------------------------------------------------------------------------- cluster statistics
def _cluster_apply(item_cluster: np.ndarray, fn):
    return np.array([fn(c) for c in sorted(set(item_cluster.tolist()))], dtype=np.float64)


def cluster_stats(P: Dict[str, np.ndarray], eos_id: int, vclass: np.ndarray) -> Dict[str, np.ndarray]:
    """P: concatenated per-position arrays + 'item','cluster','gold'.  Returns per-cluster vectors (and num/den)."""
    cl, gold = P["cluster"], P["gold"]
    is_eos = gold == eos_id
    nonE = ~is_eos
    dnll = P["nll_v"] - P["nll_0"]
    cls = vclass[gold]
    out: Dict[str, np.ndarray] = {}

    def per_cluster(fn):
        return _cluster_apply(cl, fn)

    def item_mean_then_cluster_mean(values, mask):
        def f(c):
            sel = (cl == c) & mask
            items = np.unique(P["item"][sel])
            if len(items) == 0:
                return np.nan
            return float(np.mean([values[sel & (P["item"] == i)].mean() for i in items]))
        return per_cluster(f)

    out["D_med"] = per_cluster(lambda c: float(np.median(P["D"][cl == c])))
    out["dF_c"] = item_mean_then_cluster_mean(dnll, nonE)
    out["dF_all"] = item_mean_then_cluster_mean(dnll, np.ones_like(nonE))
    out["dEOS"] = per_cluster(lambda c: float(np.median((P["lpe_v"] - P["lpe_0"])[(cl == c) & is_eos])))
    out["ent_gain"] = per_cluster(lambda c: float(np.mean((P["Hv"] - P["H0"])[cl == c])))

    def rate_delta(cond_v, cond_0):
        return per_cluster(lambda c: float(cond_v[(cl == c) & nonE].mean() - cond_0[(cl == c) & nonE].mean()))

    am_v, am_0 = P["am_v"], P["am_0"]
    out["reloc"] = rate_delta(am_v != gold, am_0 != gold)
    out["wrong"] = rate_delta((am_v != gold) & (am_v != eos_id), (am_0 != gold) & (am_0 != eos_id))
    out["eosprem"] = rate_delta(am_v == eos_id, am_0 == eos_id)
    out["share_EOS"] = per_cluster(lambda c: float(P["D"][(cl == c) & is_eos].sum() / max(P["D"][cl == c].sum(), 1e-12)))
    # ratio statistics: numerator / denominator per cluster, resampled jointly
    fp = (cls == FUNC) | (cls == PUNCT)
    ct = cls == CONTENT
    out["rfunc_num"] = per_cluster(lambda c: float(np.median(P["D"][(cl == c) & fp])) if ((cl == c) & fp).any() else np.nan)
    out["rfunc_den"] = per_cluster(lambda c: float(np.median(P["D"][(cl == c) & ct])) if ((cl == c) & ct).any() else np.nan)
    out["sel_num"] = per_cluster(lambda c: float(dnll[(cl == c) & ct & nonE].mean()) if ((cl == c) & ct & nonE).any() else np.nan)
    out["sel_den"] = per_cluster(lambda c: float(dnll[(cl == c) & fp & nonE].mean()) if ((cl == c) & fp & nonE).any() else np.nan)
    return out


def boot(vals: np.ndarray, rng: np.random.Generator, n: int = 1000) -> Dict[str, float]:
    vals = np.asarray(vals, dtype=np.float64)
    ok = np.isfinite(vals)
    assert ok.sum() >= 2, "too few finite clusters"
    v = vals[ok]  # never silently drop: report how many were dropped
    m = v[rng.integers(0, len(v), size=(n, len(v)))].mean(1)
    return {"point": float(v.mean()), "lo": float(np.percentile(m, 2.5)), "hi": float(np.percentile(m, 97.5)),
            "n": int(len(v)), "n_dropped": int((~ok).sum())}


def boot_ratio(num: np.ndarray, den: np.ndarray, rng: np.random.Generator, n: int = 1000) -> Dict[str, float]:
    ok = np.isfinite(num) & np.isfinite(den)
    a, b = num[ok], den[ok]
    idx = rng.integers(0, len(a), size=(n, len(a)))
    r = a[idx].mean(1) / np.where(b[idx].mean(1) == 0, np.nan, b[idx].mean(1))
    return {"point": float(a.mean() / b.mean()), "lo": float(np.nanpercentile(r, 2.5)),
            "hi": float(np.nanpercentile(r, 97.5)), "n": int(len(a))}


def boot_diff(a: np.ndarray, b: np.ndarray, rng: np.random.Generator, n: int = 1000) -> Dict[str, float]:
    return boot(np.asarray(a) - np.asarray(b), rng, n)


def d_med(P: Dict[str, np.ndarray]) -> float:
    cl = P["cluster"]
    return float(np.mean([np.median(P["D"][cl == c]) for c in sorted(set(cl.tolist()))]))


# ----------------------------------------------------------------------------- scalar root finding
def solve_log_monotone(f, target: float, lo: float, hi: float, band=(0.95, 1.05), max_iter: int = 14):
    """Find x in [lo,hi] with f(x) in band*target, f increasing in x (checked loosely).  Returns (x, f(x), status).
    status: OK | UNREACHABLE_HIGH | UNREACHABLE_LOW | NOT_CONVERGED.  Never widens the band."""
    flo, fhi = f(lo), f(hi)
    if fhi < band[0] * target:
        return hi, fhi, "UNREACHABLE_HIGH"
    if flo > band[1] * target:
        return lo, flo, "UNREACHABLE_LOW"
    a, b = math.log(lo), math.log(hi)
    best = (None, None)
    for _ in range(max_iter):
        mid = 0.5 * (a + b)
        fm = f(math.exp(mid))
        best = (math.exp(mid), fm)
        if band[0] * target <= fm <= band[1] * target:
            return best[0], fm, "OK"
        if fm < target:
            a = mid
        else:
            b = mid
    return best[0], best[1], "NOT_CONVERGED"


def ks_distance(x: np.ndarray, y: np.ndarray) -> float:
    xs, ys = np.sort(x), np.sort(y)
    allv = np.concatenate([xs, ys])
    cx = np.searchsorted(xs, allv, side="right") / len(xs)
    cy = np.searchsorted(ys, allv, side="right") / len(ys)
    return float(np.abs(cx - cy).max())
