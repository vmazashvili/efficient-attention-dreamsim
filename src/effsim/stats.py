"""Bootstrap confidence intervals, exact McNemar test, Holm correction (SPEC §8.1)."""

import numpy as np
from scipy.stats import binom


def bootstrap_ci(values, n_resamples=10_000, seed=1234, level=0.95, chunk=500):
    """Percentile CI of the mean, resampling triplets with replacement. Returns (mean, low, high).

    For a paired difference between two models pass a_correct - b_correct.
    """
    x = np.asarray(values, dtype=np.float64)
    n = len(x)
    rng = np.random.default_rng(seed)
    means = np.empty(n_resamples)
    for start in range(0, n_resamples, chunk):
        stop = min(start + chunk, n_resamples)
        means[start:stop] = x[rng.integers(0, n, size=(stop - start, n))].mean(axis=1)
    tail = (1 - level) / 2
    low, high = np.quantile(means, [tail, 1 - tail])
    return x.mean(), low, high


def mcnemar_exact(a_correct, b_correct):
    """Two-sided exact McNemar test on paired per-triplet outcomes.

    b = A right and B wrong, c = A wrong and B right; p = min(1, 2 * P(X <= min(b, c))), X ~ Bin(b + c, 1/2).
    """
    a, b_ = np.asarray(a_correct, dtype=bool), np.asarray(b_correct, dtype=bool)
    if a.shape != b_.shape:
        raise ValueError("outcomes must be paired")
    b, c = int(np.sum(a & ~b_)), int(np.sum(~a & b_))
    return {"b": b, "c": c, "p": mcnemar_p(b, c)}


def mcnemar_p(b, c):
    n = b + c
    return 1.0 if n == 0 else float(min(1.0, 2 * binom.cdf(min(b, c), n, 0.5)))


def holm(pvalues, alpha=0.05):
    """Holm step-down adjusted p-values (original order) and rejections at alpha."""
    p = np.asarray(pvalues, dtype=np.float64)
    m = len(p)
    order = np.argsort(p, kind="stable")
    adjusted = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * p[order]))
    out = np.empty(m)
    out[order] = adjusted
    return out, out <= alpha
