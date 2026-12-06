"""Statistical summary helpers for Bot B ablation experiments."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class MeanSummary:
    """Sample mean with 95% bootstrap confidence interval."""

    mean: float
    ci_lo: float
    ci_hi: float
    std: float
    n: int


@dataclass(frozen=True)
class PairedSummary:
    """Paired difference summary with bootstrap CI and t-test p-values."""

    label: str
    mean: float
    ci_lo: float
    ci_hi: float
    p_one_sided: float
    p_two_sided: float
    wins: int
    n: int


def bootstrap_ci(values: Sequence[float] | np.ndarray, n_boot: int = 10_000, seed: int = 0) -> tuple[float, float]:
    """Return the (2.5%, 97.5%) percentile bootstrap CI for the sample mean."""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return 0.0, 0.0
    if arr.size == 1:
        val = float(arr[0])
        return val, val
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_pvalues(values: Sequence[float] | np.ndarray) -> tuple[float, float]:
    """Return (one-sided greater, two-sided) p-values against mean 0."""
    arr = np.asarray(values, dtype=float)
    if arr.size < 2:
        return 1.0, 1.0
    if float(arr.std()) <= 0.0:
        mean = float(arr.mean())
        if mean > 0.0:
            return 0.0, 0.0
        if mean < 0.0:
            return 1.0, 0.0
        return 1.0, 1.0
    p_one = float(stats.ttest_1samp(arr, 0.0, alternative="greater").pvalue)
    p_two = float(stats.ttest_1samp(arr, 0.0, alternative="two-sided").pvalue)
    return p_one, p_two


def summarize_mean(values: Sequence[float] | np.ndarray) -> MeanSummary:
    """Compute mean, 95% bootstrap CI, sample std, and count."""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return MeanSummary(0.0, 0.0, 0.0, 0.0, 0)
    lo, hi = bootstrap_ci(arr)
    std = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    return MeanSummary(float(arr.mean()), lo, hi, std, int(arr.size))


def summarize_paired(label: str, diffs: Sequence[float] | np.ndarray) -> PairedSummary:
    """Summarize paired seed-level differences (positive favors first bot)."""
    arr = np.asarray(diffs, dtype=float)
    lo, hi = bootstrap_ci(arr)
    p_one, p_two = paired_pvalues(arr)
    wins = int(np.sum(arr > 0.0))
    mean = float(arr.mean()) if arr.size else 0.0
    return PairedSummary(label, mean, lo, hi, p_one, p_two, wins, int(arr.size))
