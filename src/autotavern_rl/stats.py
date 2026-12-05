"""Statistical inference helpers (paired/clustered bootstrap CIs, McNemar, Wilson) and fixed seed sets."""

from __future__ import annotations

import math
from statistics import NormalDist
from typing import Any

import numpy as np

SEEDSET_SELECT = 20_000
SEEDSET_ACCEPT = 30_000
SEEDSET_SMOKE = 40_000
SEEDSET_FINAL = 50_000
_SEEDSET_STRIDE = 10_000

_STD_NORMAL = NormalDist(0.0, 1.0)


def seed_for(seedset: int, k: int) -> int:
    """Return the deterministic environment seed for index `k` within a fixed seed set."""
    idx = int(k)
    if idx < 0 or idx >= _SEEDSET_STRIDE:
        raise ValueError(f"Seed index k={idx} out of range [0, {_SEEDSET_STRIDE})")
    return int(seedset) + idx


def mean_ci(
    x: np.ndarray,
    cluster: np.ndarray | None = None,
    n_boot: int = 10_000,
    alpha: float = 0.05,
    rng_seed: int = 0,
) -> dict[str, Any]:
    """Bootstrap percentile confidence interval for the mean, optionally clustered by table/unit."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"x must be a non-empty 1D array, got shape {arr.shape}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}")

    n = int(arr.size)
    point = float(np.mean(arr))

    if cluster is not None:
        clu = np.asarray(cluster)
        if clu.ndim != 1 or clu.size != n:
            raise ValueError(f"cluster must be 1D with length {n}, got shape {clu.shape}")
        _, inv = np.unique(clu, return_inverse=True)
        n_clusters = int(inv.max()) + 1
        sums = np.bincount(inv, weights=arr, minlength=n_clusters).astype(np.float64)
        counts = np.bincount(inv, minlength=n_clusters).astype(np.float64)
    else:
        n_clusters = n
        sums = arr
        counts = np.ones(n, dtype=np.float64)

    if cluster is not None and n_clusters < 2:
        # Inter-cluster variance cannot be estimated from a single cluster/table.
        return {
            "mean": point,
            "lo": None,
            "hi": None,
            "n": n,
            "n_clusters": n_clusters,
            "ci_defined": False,
        }

    if n_clusters == 1 or np.all(arr == arr[0]):
        return {
            "mean": point,
            "lo": point,
            "hi": point,
            "n": n,
            "n_clusters": n_clusters,
            "ci_defined": True,
        }

    rng = np.random.default_rng(rng_seed)
    boot_means = np.empty(n_boot, dtype=np.float64)
    # Chunk draws to keep peak temporary memory bounded when n_clusters is large.
    chunk = max(1, min(n_boot, 2_000_000 // max(1, n_clusters)))
    pos = 0
    while pos < n_boot:
        m = min(chunk, n_boot - pos)
        idx = rng.integers(0, n_clusters, size=(m, n_clusters))
        if cluster is None:
            boot_means[pos : pos + m] = sums[idx].mean(axis=1)
        else:
            boot_means[pos : pos + m] = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
        pos += m

    lo, hi = np.quantile(boot_means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return {
        "mean": point,
        "lo": float(lo),
        "hi": float(hi),
        "n": n,
        "n_clusters": n_clusters,
        "ci_defined": True,
    }


def paired_diff_ci(
    a: np.ndarray,
    b: np.ndarray,
    cluster: np.ndarray | None = None,
    n_boot: int = 10_000,
    alpha: float = 0.05,
    rng_seed: int = 0,
) -> dict[str, Any]:
    """Paired difference CI for `a - b`, optionally clustered by table."""
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    if arr_a.ndim != 1 or arr_b.ndim != 1 or arr_a.size != arr_b.size or arr_a.size == 0:
        raise ValueError(f"a and b must be non-empty 1D arrays of equal length, got {arr_a.shape} and {arr_b.shape}")
    res = mean_ci(arr_a - arr_b, cluster=cluster, n_boot=n_boot, alpha=alpha, rng_seed=rng_seed)
    return {
        "mean_diff": res["mean"],
        "lo": res["lo"],
        "hi": res["hi"],
        "n": res["n"],
        "n_clusters": res["n_clusters"],
        "ci_defined": res["ci_defined"],
    }


def _exact_binom_two_sided_half(k: int, n: int) -> float:
    """Exact two-sided p-value for Binom(n, 0.5) at observed count `k` without overflow."""
    if n <= 0:
        return 1.0
    m = min(k, n - k)
    log_half_n = -n * math.log(2.0)
    lgamma_n1 = math.lgamma(n + 1)
    tail = 0.0
    for i in range(m + 1):
        log_pmf = lgamma_n1 - math.lgamma(i + 1) - math.lgamma(n - i + 1) + log_half_n
        tail += math.exp(log_pmf)
    return float(min(1.0, 2.0 * tail))


def mcnemar(correct_a: np.ndarray, correct_b: np.ndarray) -> dict[str, Any]:
    """Exact two-sided McNemar test on paired boolean correctness arrays."""
    a = np.asarray(correct_a, dtype=bool)
    b = np.asarray(correct_b, dtype=bool)
    if a.ndim != 1 or b.ndim != 1 or a.size != b.size:
        raise ValueError(f"correct_a and correct_b must be 1D arrays of equal length, got {a.shape} and {b.shape}")
    b01 = int(np.sum((~a) & b))
    b10 = int(np.sum(a & (~b)))
    n_disc = b01 + b10
    p_val = _exact_binom_two_sided_half(min(b01, b10), n_disc)
    return {"b01": b01, "b10": b10, "p_value": p_val}


def binom_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Wilson score confidence interval for binomial proportion `k / n`."""
    k_i = int(k)
    n_i = int(n)
    if n_i < 0 or k_i < 0 or k_i > n_i:
        raise ValueError(f"Invalid binomial counts k={k_i}, n={n_i}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if n_i == 0:
        return (0.0, 1.0)
    z = _STD_NORMAL.inv_cdf(1.0 - alpha / 2.0)
    z2 = z * z
    p = k_i / n_i
    denom = 1.0 + z2 / n_i
    center = (p + z2 / (2.0 * n_i)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n_i)) / n_i)) / denom
    lo = 0.0 if k_i == 0 else max(0.0, float(center - half))
    hi = 1.0 if k_i == n_i else min(1.0, float(center + half))
    return (lo, hi)
