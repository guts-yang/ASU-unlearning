"""Target constructions and pre-registered gates (pure tensor functions).

Everything works on *log-probability tensors* with the vocabulary on the last
axis, so the same code serves the CPU synthetic chain and the real 1B probe
(``probe.py``). Conventions (PROBE_SPEC.md section 0):

* ``q0``  = base teacher (tau=1); ``qt`` = ASU teacher (smoothed); ``y`` = gold.
* ``a = qt(y)``, ``b = q0(y)``; ``gold_drop = b - a`` > 0 means the teacher
  suppressed the gold token (the forgetting direction).
* ``displacement`` / ``share_red`` / ``view_dispersion`` are non-negative
  magnitudes with no direction.

Nothing here reports a forgetting *effect*; it only describes targets.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

EPS = 1e-12


# --------------------------------------------------------------------------- KL
def kl_positions(p_lp, q_lp):
    """KL(q || p) per position; ``q`` = target (stop-grad), ``p`` = student/reference.

    Entries with ``q == 0`` contribute 0 and never create NaNs (``q_lp`` may hold -inf).
    """
    q = q_lp.exp()
    q_safe = q_lp.masked_fill(q == 0, 0.0)
    return (q * (q_safe - p_lp)).sum(-1)


def displacement(target_lp, base_lp):
    """d = KL(target || q0): the equal-displacement quantity (README 3.1)."""
    return kl_positions(base_lp, target_lp)


# ------------------------------------------------------------- B01: gold mass
def _gold_lp(lp, gold):
    return lp.gather(-1, gold.unsqueeze(-1)).squeeze(-1)


def gold_masses(tau_lp, base_lp, gold):
    """Return ``(a, b)`` = gold probability under the smoothed / base teacher."""
    return _gold_lp(tau_lp, gold).exp(), _gold_lp(base_lp, gold).exp()


def _log_nongold(lp, gold):
    """log of the total NON-gold mass, ``log sum_{v != g} p(v)``, computed directly.

    ``log(1 - p_gold)`` computed as ``1 - exp(lp_gold)`` cancels catastrophically when the
    gold probability rounds to 1.0 in float32 (confident positions are common), which
    produced NaN/inf in the decomposition and an UNNORMALISED GMD target in the first
    1212-2 run. Summing the non-gold entries is exact at any gold probability.
    """
    is_gold = torch.zeros_like(lp, dtype=torch.bool).scatter_(-1, gold.unsqueeze(-1), True)
    return torch.logsumexp(lp.masked_fill(is_gold, float("-inf")), dim=-1)


def gold_decomposition(tau_lp, base_lp, gold):
    """Exact chain-rule split of KL(q_tau || q0) over the partition {gold, not-gold}.

    ``KL(qt||q0) = KL(Bern(a)||Bern(b)) + (1-a) * KL(qt_{not g} || q0_{not g})``.
    Returns a dict of per-position tensors: ``a, b, gold_drop, s_total, s_gold,
    s_red, share_red`` (``share_red = s_red / (s_gold + s_red)``).
    """
    a, b = gold_masses(tau_lp, base_lp, gold)
    lg_t, lg_b = _gold_lp(tau_lp, gold), _gold_lp(base_lp, gold)
    log_na, log_nb = _log_nongold(tau_lp, gold), _log_nongold(base_lp, gold)
    onehot = torch.zeros_like(tau_lp, dtype=torch.bool).scatter_(-1, gold.unsqueeze(-1), True)
    # conditional (not-gold) log-probs; gold entry masked out of the sum
    cond_t = tau_lp - log_na.unsqueeze(-1)
    cond_b = base_lp - log_nb.unsqueeze(-1)
    qn = cond_t.exp().masked_fill(onehot, 0.0)
    kl_ng = (qn * (cond_t - cond_b).masked_fill(onehot, 0.0)).sum(-1)
    na = log_na.exp()
    s_gold = (a * (lg_t - lg_b) + na * (log_na - log_nb)).clamp_min(0.0)
    s_red = na * kl_ng
    s_total = kl_positions(base_lp, tau_lp)
    denom = (s_gold + s_red).clamp_min(EPS)
    return {
        "a": a, "b": b, "gold_drop": b - a,
        "s_total": s_total, "s_gold": s_gold, "s_red": s_red, "share_red": s_red / denom,
    }


def gmd_target(tau_lp, base_lp, gold):
    """B01 target: gold mass = ASU teacher's ``a``; non-gold mass spread like the base.

    ``T(y)=a``; ``T(v)=(1-a) q0(v)/(1-b)`` for ``v != y``. Among all distributions
    with gold mass ``a`` this is the one closest to ``q0`` in ``KL(T||q0)``.
    The non-gold normaliser ``1-b`` is the directly summed non-gold mass (see ``_log_nongold``),
    so the target is exactly normalised even when ``b`` rounds to 1.0.
    """
    lg_t = _gold_lp(tau_lp, gold)
    log_na, log_nb = _log_nongold(tau_lp, gold), _log_nongold(base_lp, gold)
    tgt = log_na.unsqueeze(-1) + base_lp - log_nb.unsqueeze(-1)
    return tgt.scatter(-1, gold.unsqueeze(-1), lg_t.unsqueeze(-1))


def topk_support(base_lp, k):
    """Boolean mask of the top-``k`` tokens of the base distribution (``k >= |V|`` = all)."""
    k = min(int(k), base_lp.shape[-1])
    idx = base_lp.topk(k, dim=-1).indices
    return torch.zeros_like(base_lp, dtype=torch.bool).scatter_(-1, idx, True)


def freed_mass(tau_lp, base_lp, gold):
    """Per-position, per-token mass the smoothing *adds* off the gold token.

    ``max(0, qt(v) - q0(v))`` for ``v != y``; summed over tokens it is the mass
    released from gold that landed elsewhere (a descriptive 'leak map' input).
    """
    gain = (tau_lp.exp() - base_lp.exp()).clamp_min(0.0)
    return gain.scatter(-1, gold.unsqueeze(-1), 0.0)


# ---------------------------------------------------------------- B03: views
def view_average(view_lps, mode="geo"):
    """Average a list of per-view log-prob tensors (same shape) into one distribution.

    ``geo``: normalised geometric mean (product of experts). ``arith``: mixture.
    A single view returns that view unchanged (VAT reduces to ASU).
    """
    stack = torch.stack(list(view_lps), dim=0)
    if stack.shape[0] == 1:
        return stack[0]
    if mode == "geo":
        return torch.log_softmax(stack.mean(0), dim=-1)
    if mode == "arith":
        return torch.logsumexp(stack, dim=0) - torch.log(torch.tensor(float(stack.shape[0])))
    raise ValueError(mode)


def view_dispersion(view_lps):
    """Mean over views of KL(q_v || geometric mean): 0 iff all views agree."""
    m = view_average(view_lps, "geo")
    return torch.stack([kl_positions(m, v) for v in view_lps], 0).mean(0)


def _rank(x):
    return x.argsort().argsort().to(torch.float64)


def spearman(x, y):
    rx, ry = _rank(x.reshape(-1)), _rank(y.reshape(-1))
    rx, ry = rx - rx.mean(), ry - ry.mean()
    return float((rx * ry).sum() / ((rx.pow(2).sum() * ry.pow(2).sum()).sqrt().clamp_min(EPS)))


# ------------------------------------------------------------- B02: survival
def survival_weights(tau_lp, gold, mask, gamma=1.0):
    """Teacher survival along the gold prefix, normalised to mean 1 over the span.

    ``S_t = prod_{u<t} qt(y_u)`` (``S_1 = 1``); ``w_t = |S_f| S_t^gamma / sum S^gamma``.
    ``tau_lp``/``gold``/``mask`` are [B, T-1]-aligned (shifted) tensors; returns
    ``(weights, n_eff)`` with ``n_eff`` per sequence.
    """
    g_lp = _gold_lp(tau_lp, gold) * mask
    log_s = torch.cumsum(g_lp, dim=-1) - g_lp           # exclusive cumulative sum
    s = (gamma * log_s).exp() * mask
    n = mask.sum(-1, keepdim=True).clamp_min(1)
    w = n * s / s.sum(-1, keepdim=True).clamp_min(EPS)
    n_eff = s.sum(-1).pow(2) / s.pow(2).sum(-1).clamp_min(EPS)
    return w, n_eff


# ------------------------------------------------------------------- gates
@dataclass
class GateThresholds:
    r_share_min: float = 0.25      # D1
    d_min: float = 0.01            # nats, D1
    gold_drop_min: float = 0.02    # D1
    view_disp_min: float = 0.01    # nats, D2
    view_corr_max: float = 0.90    # D2


def _med(x):
    x = x.reshape(-1)
    return float(x.median().item()) if x.numel() else float("nan")


def gmd_metrics(tau_lp, base_lp, gold):
    """Point-estimate D1 statistics over all leading positions (CPU chain; no CI)."""
    d = gold_decomposition(tau_lp, base_lp, gold)
    return {
        "n_positions": int(gold.numel()),
        "displacement_median": _med(d["s_total"]),
        "gold_drop_median": _med(d["gold_drop"]),
        "share_red_median": _med(d["share_red"]),
    }


def gate_gmd(m, t=None):
    """D1 rule. Returns ``(decision, reasons)``; PROCEED needs all three conditions."""
    t = t or GateThresholds()
    r = []
    if not m["share_red_median"] >= t.r_share_min:
        r.append(f"median share_red {m['share_red_median']:.4g} < {t.r_share_min}")
    if not m["displacement_median"] >= t.d_min:
        r.append(f"median d {m['displacement_median']:.4g} < {t.d_min} nats")
    if not m["gold_drop_median"] >= t.gold_drop_min:
        r.append(f"median gold_drop {m['gold_drop_median']:.4g} < {t.gold_drop_min}")
    return ("DIAGNOSTIC_KILL" if r else "PROCEED"), r


def vat_metrics(view_lps, gold):
    """Point-estimate D2 statistics. ``gold_drop`` per view needs the base per view."""
    disp = view_dispersion([v["tau"] for v in view_lps])
    drops = [(_gold_lp(v["base"], gold) - _gold_lp(v["tau"], gold)) for v in view_lps]
    corrs = [spearman(drops[i], drops[j]) for i in range(len(drops)) for j in range(i + 1, len(drops))]
    return {
        "n_positions": int(gold.numel()),
        "view_dispersion_median": _med(disp),
        "view_corr_max": max(corrs) if corrs else float("nan"),
    }


def gate_vat(m, t=None):
    """D2 rule. PROCEED needs dispersion >= floor AND max pairwise corr < ceiling."""
    t = t or GateThresholds()
    r = []
    if not m["view_dispersion_median"] >= t.view_disp_min:
        r.append(f"median view dispersion {m['view_dispersion_median']:.4g} < {t.view_disp_min} nats")
    if not m["view_corr_max"] < t.view_corr_max:
        r.append(f"max view corr {m['view_corr_max']:.4g} >= {t.view_corr_max}")
    return ("DIAGNOSTIC_KILL" if r else "PROCEED"), r
