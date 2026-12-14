"""Offline arithmetic self-test for the CF3-01 delta decomposition.

Pure numpy, no model, no data files. It exercises the same functions that
analyze.py uses, so a pass here checks the real implementation rather than a
copy of it.
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from analyze import cosine, decompose, fold_subtotals, leave_one_group_out, unit  # noqa: E402

FOLDS = {1: "G1", 2: "G1", 3: "G2", 4: "G2", 5: "G2",
         6: "G3", 7: "G3", 8: "G3", 9: "G3", 10: "G3", 11: "G3"}
TOL = 1e-10


def check_identities(rng):
    for _ in range(200):
        d_a, d_b = rng.normal(size=64), rng.normal(size=64)
        c, i = decompose(d_a, d_b)
        assert np.allclose(d_a, c + i, atol=TOL)
        assert np.allclose(d_b, -c + i, atol=TOL)
        assert abs(np.dot(c, i) - (d_a @ d_a - d_b @ d_b) / 4.0) < TOL
    # Normalising the raw deltas first would force C.I = 0 by construction.
    d_a, d_b = rng.normal(size=64), rng.normal(size=64)
    c, i = decompose(unit(d_a), unit(d_b))
    assert abs(np.dot(c, i)) < TOL
    c, i = decompose(d_a, d_b)
    assert abs(np.dot(c, i)) > 1e-6
    print("identities: d_A = C + I, d_B = -C + I, C.I = (|d_A|^2 - |d_B|^2)/4")


def check_embedding_four_cell(rng):
    """Same occupation pair in two contexts: additive embedding terms cancel."""
    for _ in range(50):
        e_x, e_y = rng.normal(size=64), rng.normal(size=64)
        h_ax, h_ay, h_bx, h_by = e_x, e_y, e_x, e_y
        d_a, d_b = h_ax - h_ay, h_by - h_bx
        _, i = decompose(d_a, d_b)
        assert np.linalg.norm(i) == 0.0
    print("embedding four-cell: interaction component is exactly zero")


def check_zero_vectors(rng):
    v = rng.normal(size=32)
    zero = np.zeros(32)
    folds = {1: "G1", 2: "G1", 3: "G2", 4: "G2"}
    d_a = {g: v for g in folds}
    d_b = {g: v for g in folds}

    # A zero I_g contributes zero and must not shrink the fold denominator.
    # Holding out G2 trains on G1 = {1, 2} with I_2 = 0, so m_G1 = u(v) / 2 and
    # the composed norm is 0.5, not 1.0.
    out = leave_one_group_out(
        [1, 2, 3, 4], folds, d_a, d_b, {1: v, 2: zero, 3: v, 4: v})
    assert out[3]["undecidable"] is False
    assert abs(out[3]["w_norm_before_unit"] - 0.5) < TOL
    assert out[3]["zero_train_groups"] == [2]
    assert out[3]["passed"] is True

    # Composed direction exactly zero -> fold undecidable, never force-normalised.
    # Holding out G1 trains on G2 = {3, 4} with I_4 = -I_3, so m_G2 = 0.
    out = leave_one_group_out(
        [1, 2, 3, 4], folds, d_a, d_b, {1: v, 2: v, 3: v, 4: -v})
    assert out[1]["undecidable"] is True and out[2]["undecidable"] is True
    assert out[1]["passed"] is False and out[1]["s_a"] is None
    assert out[3]["undecidable"] is False

    assert unit(zero) is None and cosine(zero, v) is None
    print("zero vectors: counted as zero contribution, zero direction is undecidable")


def check_leave_one_out(rng):
    gids = sorted(FOLDS)
    folds = {g: FOLDS[g] for g in gids}
    dim = 96

    # Planted shared direction: I_g = v for every group, C_g random and smaller.
    v = rng.normal(size=dim)
    d_a, d_b, i_vec = {}, {}, {}
    for g in gids:
        c = rng.normal(size=dim)
        c *= 0.5 * np.linalg.norm(v) / np.linalg.norm(c)
        d_a[g], d_b[g] = c + v, -c + v
        i_vec[g] = (d_a[g] + d_b[g]) / 2.0
    out = leave_one_group_out(gids, folds, d_a, d_b, i_vec)
    assert all(out[g]["passed"] for g in gids), "planted direction must pass"

    # Pure noise: the two-sided criterion must not pass systematically.
    rates = []
    for _ in range(400):
        d_a = {g: rng.normal(size=dim) for g in gids}
        d_b = {g: rng.normal(size=dim) for g in gids}
        i_vec = {g: (d_a[g] + d_b[g]) / 2.0 for g in gids}
        out = leave_one_group_out(gids, folds, d_a, d_b, i_vec)
        rates.append(sum(out[g]["passed"] for g in gids) / len(gids))
    mean = float(np.mean(rates))
    assert 0.1 < mean < 0.4, f"noise pass rate {mean:.3f} outside expected band"
    assert max(rates) < 1.0, "noise must never pass every group"

    # The forbidden self-referential check is trivially non-negative.
    for g in gids:
        assert float(np.dot(i_vec[g], i_vec[g])) >= 0.0
    sub = fold_subtotals(gids, folds, out)
    assert sum(t["total"] for t in sub.values()) == len(gids)
    print(f"leave-one-out: planted direction passes; noise pass rate {mean:.3f} "
          f"(two-sided criterion, expected near 0.25)")


if __name__ == "__main__":
    rng = np.random.default_rng(20261214)
    check_identities(rng)
    check_embedding_four_cell(rng)
    check_zero_vectors(rng)
    check_leave_one_out(rng)
    print("All delta self-tests passed. No model inference.")
