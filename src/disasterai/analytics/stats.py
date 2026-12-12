"""Statistical tests with the effect sizes and corrections that the reports need.

SciPy gives the test statistics and p-values; this module adds what a report must show next
to them: effect sizes (Cramér's V, epsilon squared, eta squared), adjusted residuals that say
*which* cells drive a chi-square result, Holm's correction for many comparisons, and a
permutation test for monthly series whose months are not independent.
"""

from __future__ import annotations

import calendar
import math
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class ChiSquare:
    statistic: float
    dof: int
    p_value: float
    cramers_v: float
    n: int
    expected: np.ndarray
    adjusted_residuals: np.ndarray


def chi_square_independence(table: Sequence[Sequence[float]]) -> ChiSquare:
    """Pearson's test of independence for an r x c table of counts.

    Adjusted (standardized) residuals are ``(O - E) / sqrt(E (1 - row share) (1 - col share))``;
    beyond about +-2 a cell differs from independence on its own.
    """
    observed = np.asarray(table, dtype=float)
    if observed.ndim != 2 or min(observed.shape) < 2:
        raise ValueError("need a table with at least 2 rows and 2 columns")
    if (observed.sum(axis=1) == 0).any() or (observed.sum(axis=0) == 0).any():
        raise ValueError("every row and column needs at least one count")
    statistic, p_value, dof, expected = stats.chi2_contingency(observed, correction=False)
    n = observed.sum()
    row_share = observed.sum(axis=1, keepdims=True) / n
    col_share = observed.sum(axis=0, keepdims=True) / n
    adjusted = (observed - expected) / np.sqrt(expected * (1 - row_share) * (1 - col_share))
    k = min(observed.shape) - 1
    return ChiSquare(
        statistic=float(statistic),
        dof=int(dof),
        p_value=float(p_value),
        cramers_v=math.sqrt(statistic / (n * k)),
        n=int(n),
        expected=expected,
        adjusted_residuals=adjusted,
    )


@dataclass(frozen=True)
class Seasonality:
    statistic: float
    dof: int
    p_value: float
    observed: list[int]
    expected: list[float]
    ratio: list[float]  # observed / expected per month; 1 means "as many as the days predict"
    n: int


def month_days(years: Sequence[int]) -> list[int]:
    """Number of days of each calendar month summed over ``years`` (leap years included)."""
    return [sum(calendar.monthrange(year, month)[1] for year in years) for month in range(1, 13)]


def seasonality(monthly_counts: Sequence[int], years: Sequence[int]) -> Seasonality:
    """Chi-square goodness of fit of 12 monthly totals against "every day is alike".

    Expected counts are proportional to the number of days in each month over ``years``, so
    February is not flagged just for being short.
    """
    observed = np.asarray(monthly_counts, dtype=float)
    if observed.shape != (12,):
        raise ValueError("need 12 monthly counts")
    days = np.asarray(month_days(years), dtype=float)
    expected = observed.sum() * days / days.sum()
    statistic, p_value = stats.chisquare(observed, expected)
    return Seasonality(
        statistic=float(statistic),
        dof=11,
        p_value=float(p_value),
        observed=[int(v) for v in observed],
        expected=[float(v) for v in expected],
        ratio=[float(o / e) if e else math.nan for o, e in zip(observed, expected, strict=True)],
        n=int(observed.sum()),
    )


def holm(p_values: Sequence[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values, in the input order."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted


@dataclass(frozen=True)
class GroupComparison:
    groups: list[str]
    sizes: list[int]
    medians: list[float]
    kruskal_h: float
    kruskal_p: float
    epsilon_squared: float
    anova_f: float  # one-way ANOVA on log1p values, for comparison
    anova_p: float
    eta_squared: float
    levene_p: float  # equal variances of the log1p values?
    pairs: list[dict]


def compare_groups(samples: dict[str, Sequence[float]]) -> GroupComparison:
    """Kruskal-Wallis with pairwise Mann-Whitney tests (Holm-adjusted), plus ANOVA on log1p.

    Impact counts are heavily skewed and full of zeros, so the rank-based test is the main
    result. The ANOVA on ``log1p`` values and Levene's test are reported next to it to show
    whether the parametric route would have been defensible.
    """
    names = [name for name, values in samples.items() if len(values) > 0]
    if len(names) < 2:
        raise ValueError("need at least two non-empty groups")
    arrays = [np.asarray(samples[name], dtype=float) for name in names]
    n = sum(len(a) for a in arrays)
    k = len(arrays)

    h, kruskal_p = stats.kruskal(*arrays)
    logs = [np.log1p(a) for a in arrays]
    f, anova_p = stats.f_oneway(*logs)
    grand = np.concatenate(logs)
    between = sum(len(g) * (g.mean() - grand.mean()) ** 2 for g in logs)
    total = ((grand - grand.mean()) ** 2).sum()
    _, levene_p = stats.levene(*logs)

    raw_pairs = []
    for (i, a), (j, b) in combinations(enumerate(arrays), 2):
        u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
        # Probability that a random value of the first group beats one of the second
        # (ties count half): 0.5 means no difference.
        raw_pairs.append((names[i], names[j], float(u), float(p), float(u / (len(a) * len(b)))))
    adjusted = holm([pair[3] for pair in raw_pairs])
    pairs = [
        {"a": a, "b": b, "u": u, "p": p, "p_holm": p_adj, "prob_a_greater": prob}
        for (a, b, u, p, prob), p_adj in zip(raw_pairs, adjusted, strict=True)
    ]
    return GroupComparison(
        groups=names,
        sizes=[len(a) for a in arrays],
        medians=[float(np.median(a)) for a in arrays],
        kruskal_h=float(h),
        kruskal_p=float(kruskal_p),
        epsilon_squared=float((h - k + 1) / (n - k)),
        anova_f=float(f),
        anova_p=float(anova_p),
        eta_squared=float(between / total) if total else 0.0,
        levene_p=float(levene_p),
        pairs=pairs,
    )


@dataclass(frozen=True)
class ShiftTest:
    statistic: float
    p_value: float
    shifts: int


def circular_shift_test(
    x: Sequence[float], y: Sequence[float], statistic, min_shift: int = 12
) -> ShiftTest:
    """Permutation test for two monthly series that keeps each series' own autocorrelation.

    Ordinary tests treat months as independent, which overstates significance when both
    series move slowly (an El Niño lasts about a year). Here ``y`` is rotated against ``x``
    by every shift of at least ``min_shift`` months; the p-value is the share of rotations
    whose ``statistic(x, rotated y)`` is at least as large as the observed one (one-sided,
    so ``statistic`` must grow with the effect being tested).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.shape != y.shape:
        raise ValueError("series must have the same length")
    n = len(x)
    shifts = list(range(min_shift, n - min_shift + 1))
    if not shifts:
        raise ValueError(f"series of {n} months are too short for shifts of {min_shift}")
    observed = float(statistic(x, y))
    null = np.array([statistic(x, np.roll(y, shift)) for shift in shifts])
    p_value = (1 + np.sum(null >= observed - 1e-12)) / (1 + len(shifts))
    return ShiftTest(statistic=observed, p_value=float(p_value), shifts=len(shifts))


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    return float(stats.spearmanr(x, y).statistic)
