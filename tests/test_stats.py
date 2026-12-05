"""Unit tests for Stage 2A statistical helpers and fixed seed sets."""

from __future__ import annotations

import numpy as np
import pytest

from autotavern_rl.stats import (
    SEEDSET_ACCEPT,
    SEEDSET_SELECT,
    SEEDSET_SMOKE,
    binom_ci,
    mcnemar,
    mean_ci,
    paired_diff_ci,
    seed_for,
)


def test_paired_identical_gives_zero_interval():
    x = np.array([1, 3, 5, 2, 8, 4])
    r = paired_diff_ci(x, x)
    assert r["mean_diff"] == 0.0
    assert r["lo"] == 0.0
    assert r["hi"] == 0.0
    assert r["n"] == 6
    assert r["n_clusters"] == 6


def test_cluster_bootstrap_wider_than_iid_for_correlated_seats():
    rng = np.random.default_rng(0)
    tables = np.repeat(np.arange(64), 4)
    shift = np.repeat(rng.normal(0, 2, 64), 4)
    a = shift + rng.normal(0, 0.1, 256)
    b = a - 0.3
    paired = paired_diff_ci(a, b, cluster=tables)
    assert paired["n_clusters"] == 64
    assert paired["mean_diff"] == pytest.approx(0.3, abs=1e-6)
    iid = mean_ci(a)
    clu = mean_ci(a, cluster=tables)
    assert clu["ci_defined"] is True
    assert (clu["hi"] - clu["lo"]) > 1.5 * (iid["hi"] - iid["lo"])


def test_single_cluster_marks_ci_undefined():
    r = mean_ci(np.array([1.0, 4.0, 7.0, 8.0]), cluster=np.array([0, 0, 0, 0]))
    assert r["mean"] == pytest.approx(5.0)
    assert r["n"] == 4 and r["n_clusters"] == 1
    assert r["ci_defined"] is False
    assert r["lo"] is None and r["hi"] is None


def test_mcnemar_counts_and_symmetry():
    a = np.array([1, 1, 0, 0, 1, 0], dtype=bool)
    b = np.array([1, 0, 1, 0, 0, 0], dtype=bool)
    r = mcnemar(a, b)
    assert (r["b01"], r["b10"]) == (1, 2)
    assert 0.0 < r["p_value"] <= 1.0
    # Exact two-sided binomial p-value for k=1, n=3, p=0.5 is 1.0 (2 * (1/8 + 3/8) = 1.0)
    assert r["p_value"] == pytest.approx(1.0)
    r_rev = mcnemar(b, a)
    assert (r_rev["b01"], r_rev["b10"]) == (2, 1)
    assert r_rev["p_value"] == pytest.approx(r["p_value"])


def test_mcnemar_extreme_discordance_small_p():
    a = np.array([True] * 20)
    b = np.array([False] * 20)
    r = mcnemar(a, b)
    assert r["b10"] == 20 and r["b01"] == 0
    assert r["p_value"] == pytest.approx(2.0 * (0.5**20), rel=1e-9)


def test_mcnemar_zero_discordant():
    a = np.array([True, False, True])
    r = mcnemar(a, a)
    assert r["b01"] == 0 and r["b10"] == 0 and r["p_value"] == 1.0


def test_binom_ci_wilson_bounds():
    lo, hi = binom_ci(50, 100)
    assert 0.39 < lo < 0.41 and 0.59 < hi < 0.61
    lo0, hi0 = binom_ci(0, 100)
    assert lo0 == 0.0 and 0.0 < hi0 < 0.05
    lo1, hi1 = binom_ci(100, 100)
    assert 0.95 < lo1 < 1.0 and hi1 == 1.0
    # Regression for IEEE-754 rounding at k=n=19 where upper bound could be 0.9999999999999999 < 1.0
    lo19, hi19 = binom_ci(19, 19)
    assert lo19 < 1.0 and hi19 == 1.0
    lo19_0, hi19_0 = binom_ci(0, 19)
    assert lo19_0 == 0.0 and hi19_0 > 0.0
    assert binom_ci(0, 0) == (0.0, 1.0)


def test_seed_for_disjoint_sets():
    assert SEEDSET_SELECT == 20_000
    assert SEEDSET_ACCEPT == 30_000
    assert SEEDSET_SMOKE == 40_000
    assert seed_for(SEEDSET_SELECT, 9_999) < SEEDSET_ACCEPT
    assert seed_for(SEEDSET_ACCEPT, 9_999) < SEEDSET_SMOKE
    with pytest.raises(ValueError):
        seed_for(SEEDSET_SELECT, -1)
    with pytest.raises(ValueError):
        seed_for(SEEDSET_SELECT, 10_000)
