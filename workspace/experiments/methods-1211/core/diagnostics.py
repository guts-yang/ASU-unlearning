"""Statistics used by the falsification checks: cluster bootstrap, permutation
null, spectral decomposition, random-basis control.

Statistical discipline inherited from the acceptance criteria:
  * the AUTHOR/entity cluster is the unit of resampling, never the pair,
  * discovery and held-out sets are separated by cluster,
  * report CI lower bounds, not bare means,
  * a single seed is descriptive only.
"""
from __future__ import annotations

import random

import torch


def cluster_bootstrap(values_by_cluster, n_boot=1000, seed=0, statistic="mean"):
    """Bootstrap over clusters (authors), not over individual pairs."""
    keys = sorted(values_by_cluster)
    if not keys:
        return {"mean": None, "ci_low": None, "ci_high": None, "clusters": 0, "n_boot": n_boot}
    rng = random.Random(seed)
    groups = [torch.as_tensor(values_by_cluster[key], dtype=torch.float64).flatten() for key in keys]
    draws = []
    for _ in range(int(n_boot)):
        sample = [groups[rng.randrange(len(groups))] for _ in range(len(groups))]
        pooled = torch.cat(sample)
        draws.append(float(pooled.mean() if statistic == "mean" else pooled.median()))
    pooled_all = torch.cat(groups)
    draws.sort()
    lo = draws[int(0.025 * (len(draws) - 1))]
    hi = draws[int(0.975 * (len(draws) - 1))]
    return {"mean": float(pooled_all.mean()), "ci_low": lo, "ci_high": hi,
            "clusters": len(groups), "n_boot": int(n_boot), "statistic": statistic}


def spearman(left, right):
    n = min(len(left), len(right))
    if n < 3:
        return None

    def ranks(values):
        order = sorted(range(len(values)), key=lambda i: values[i])
        out = [0.0] * len(values)
        for rank, index in enumerate(order):
            out[index] = float(rank)
        return out

    a, b = ranks(list(left[:n])), ranks(list(right[:n]))
    mean_a, mean_b = sum(a) / n, sum(b) / n
    num = sum((x - mean_a) * (y - mean_b) for x, y in zip(a, b))
    den_a = sum((x - mean_a) ** 2 for x in a) ** 0.5
    den_b = sum((y - mean_b) ** 2 for y in b) ** 0.5
    if den_a == 0 or den_b == 0:
        return None
    return num / (den_a * den_b)


def singular_spectrum(matrix):
    """Singular values of a 2-D matrix, descending."""
    if matrix.ndim != 2 or matrix.numel() == 0:
        raise ValueError("spectrum needs a non-empty 2-D matrix")
    return torch.linalg.svdvals(matrix.float())


def marchenko_pastur_edge(n_rows, n_cols, sigma=1.0):
    """Largest singular value expected from pure i.i.d. noise (aspect-corrected)."""
    ratio = n_cols / max(1, n_rows)
    return sigma * (n_rows ** 0.5) * (1.0 + ratio ** 0.5)


def permutation_null(cache, layer, n_perm=1000, seed=0, max_donors=None):
    """Donor-shuffle null: keep each subject's donor SET, randomise the pairing.

    Rationale: real Delta A rows are correlated within subject and within author,
    so the analytic Marchenko-Pastur edge does not apply. Shuffling donor labels
    preserves the correlation structure and gives an honest null spectrum.
    """
    rows = []
    for item in cache["items"]:
        variants = item["variants"][:max_donors] if max_donors else item["variants"]
        if len(variants) < 2:
            continue
        plus = item["h_plus"][layer].float()
        minus = torch.stack([v["h_minus"][layer].float()[: plus.shape[0]] for v in variants])
        rows.append((plus, minus))
    if not rows:
        raise RuntimeError("permutation null needs at least one subject with 2+ donors")
    rng = random.Random(seed)
    observed = torch.stack([(plus - minus.mean(0)).mean(0) for plus, minus in rows]).flatten(1)
    observed_spectrum = singular_spectrum(observed)
    null = []
    for _ in range(int(n_perm)):
        shuffled = []
        for plus, minus in rows:
            perm = list(range(minus.shape[0]))
            rng.shuffle(perm)
            shuffled.append((plus - minus[perm].mean(0)).mean(0))
        null.append(singular_spectrum(torch.stack(shuffled).flatten(1)))
    null_tensor = torch.stack(null)
    return {"observed": observed_spectrum.tolist(),
            "null_mean": null_tensor.mean(0).tolist(),
            "null_q95": null_tensor.quantile(0.95, dim=0).tolist(),
            "n_perm": int(n_perm), "n_rows": int(observed.shape[0])}


def random_orthonormal(dim, k, seed=0, device="cpu", dtype=torch.float32):
    """Seeded random orthonormal basis (d x k) for equal-norm controls."""
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    raw = torch.randn(dim, k, generator=generator, dtype=torch.float32)
    q, _ = torch.linalg.qr(raw)
    return q[:, :k].to(device=device, dtype=dtype)


def matched_norm_random(direction, seed=0):
    """A random direction with the SAME norm and per-position shape as `direction`."""
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    noise = torch.randn(direction.shape, generator=generator, dtype=torch.float32)
    norm = direction.float().norm()
    return (noise / noise.norm().clamp_min(1e-8) * norm).to(direction.dtype)


def split_by_cluster(items, heldout_frac=0.3, seed=0):
    """Cluster-level discovery/held-out split (never splits a subject's rows)."""
    clusters = sorted({item["subject"] for item in items})
    rng = random.Random(seed)
    rng.shuffle(clusters)
    n_hold = max(1, int(round(len(clusters) * float(heldout_frac))))
    heldout = set(clusters[:n_hold])
    return ([item for item in items if item["subject"] not in heldout],
            [item for item in items if item["subject"] in heldout])


def summarize(values):
    if not values:
        return {"n": 0}
    tensor = torch.as_tensor(values, dtype=torch.float64).flatten()
    return {"n": int(tensor.numel()), "mean": float(tensor.mean()),
            "std": float(tensor.std(unbiased=False)) if tensor.numel() > 1 else 0.0,
            "min": float(tensor.min()), "max": float(tensor.max())}
