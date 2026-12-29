"""Statistics: intervals, paired tests and the rule that decides whether Qwen4 joins."""
import numpy as np
from scipy.stats import binomtest, t

Z = 1.959963984540054


def wilson(k, n):
    """95% Wilson interval of a proportion."""
    p, z2 = k / n, Z * Z
    centre = (p + z2 / (2 * n)) / (1 + z2 / n)
    half = Z / (1 + z2 / n) * np.sqrt(p * (1 - p) / n + z2 / (4 * n * n))
    return float(centre - half), float(centre + half)


def mcnemar_exact(a, b):
    """Two-sided exact McNemar test on paired right/wrong results."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    if only_a + only_b == 0:
        return 1.0
    return float(binomtest(only_a, only_a + only_b, 0.5).pvalue)


def holm(ps):
    """Holm-corrected p-values, in the input order."""
    order, adjusted, highest = np.argsort(ps), [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        highest = max(highest, min(1.0, (len(ps) - rank) * ps[i]))
        adjusted[i] = float(highest)
    return adjusted


def _by_group(a, b, groups):
    """Summed difference (a - b) and number of commands of each group."""
    per_command = (np.asarray(a, float) - np.asarray(b, float)).mean(axis=1)
    _, index = np.unique(groups, return_inverse=True)
    return np.bincount(index, per_command), np.bincount(index)


def bootstrap_diff(a, b, n=10_000, seed=0, groups=None):
    """Difference in accuracy (a - b) with a 95% interval. Arrays are [commands, tiers].

    Resamples whole commands, or whole products if groups holds the product of each command. A model that does not know
    a product fails most of its commands, so intervals over commands are far too narrow.
    """
    sums, sizes = _by_group(a, b, np.arange(len(a)) if groups is None else groups)
    picks = np.random.default_rng(seed).integers(0, len(sums), (n, len(sums)))
    lo, hi = np.percentile(sums[picks].sum(axis=1) / sizes[picks].sum(axis=1), [2.5, 97.5])
    return float(sums.sum() / sizes.sum()), float(lo), float(hi)


def seed_interval(diffs):
    """Mean difference with a 95% t interval over seeds: how much would the result change with other seeds?"""
    diffs = np.asarray(diffs, float)
    half = t.ppf(0.975, len(diffs) - 1) * diffs.std(ddof=1) / np.sqrt(len(diffs))
    return float(diffs.mean()), float(diffs.mean() - half), float(diffs.mean() + half)


def welch_interval(a, b):
    """Mean of a minus mean of b with a 95% interval over seeds. The groups may have different sizes and spreads."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    freedom = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    diff, half = a.mean() - b.mean(), t.ppf(0.975, freedom) * np.sqrt(va + vb)
    return float(diff), float(diff - half), float(diff + half)


def permutation_p(a, b, groups, n=10_000, seed=0):
    """Two-sided p-value for a - b: how often is the difference as large if a and b are swapped at random per product?"""
    sums, _ = _by_group(a, b, groups)
    signs = np.random.default_rng(seed).choice([-1, 1], (n, len(sums)))
    as_large = np.abs(signs @ sums) >= abs(sums.sum()) - 1e-9
    return float((1 + as_large.sum()) / (1 + n))


def qwen4_joins(nine, qwen4):
    """Qwen4 joins if it is significantly better on Tier 1 and at most 1 point worse overall. Differences in points."""
    nine, qwen4 = np.asarray(nine, bool), np.asarray(qwen4, bool)
    p = mcnemar_exact(nine[:, 1], qwen4[:, 1])
    tier1 = 100 * float(qwen4[:, 1].mean() - nine[:, 1].mean())
    overall = 100 * float(qwen4.mean() - nine.mean())
    return {"joins": bool(tier1 > 0 and p < 0.05 and overall >= -1.0),
            "tier1_p": p, "tier1_diff": tier1, "overall_diff": overall}
