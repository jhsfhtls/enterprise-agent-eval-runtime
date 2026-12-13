"""Deterministic metric helpers and Paired Bootstrap 95% CI computation."""

from __future__ import annotations

import math
import random
from collections import Counter
from collections.abc import Sequence

from eae_runtime.evals.models import BootstrapCI


def tool_trajectory_f1(expected: Sequence[str], actual: Sequence[str]) -> float:
    """Compute multiset F1 score between expected and actual tool call trajectories."""
    if not expected and not actual:
        return 1.0
    if not expected or not actual:
        return 0.0
    exp_counts = Counter(expected)
    act_counts = Counter(actual)
    overlap = sum((exp_counts & act_counts).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(actual)
    recall = overlap / len(expected)
    return (2.0 * precision * recall) / (precision + recall)


def percentile_95(values: Sequence[float]) -> float:
    """Compute deterministic 95th percentile using linear index rank."""
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(0.95 * len(ordered)) - 1))
    return float(ordered[idx])


def paired_bootstrap_ci(
    baseline_vals: Sequence[float],
    candidate_vals: Sequence[float],
    metric_name: str,
    higher_is_better: bool = True,
    n_resamples: int = 1000,
    seed: int = 42,
) -> BootstrapCI:
    """Compute deterministic 95% CI on paired deltas (candidate - baseline)."""
    if len(baseline_vals) != len(candidate_vals) or not baseline_vals:
        raise ValueError("baseline_vals and candidate_vals must be non-empty and equal length")
    if n_resamples <= 0:
        raise ValueError("n_resamples must be positive")

    n = len(baseline_vals)
    deltas = [c - b for b, c in zip(baseline_vals, candidate_vals, strict=True)]
    rng = random.Random(seed)  # noqa: S311 - deterministic statistical resampling

    sample_means: list[float] = []
    for _ in range(n_resamples):
        total = 0.0
        for _ in range(n):
            total += deltas[rng.randrange(n)]
        sample_means.append(total / n)

    sample_means.sort()
    low_idx = max(0, int(0.025 * n_resamples))
    high_idx = min(n_resamples - 1, int(0.975 * n_resamples))
    ci_low = sample_means[low_idx]
    ci_high = sample_means[high_idx]

    base_mean = sum(baseline_vals) / n
    cand_mean = sum(candidate_vals) / n
    delta_mean = cand_mean - base_mean

    if higher_is_better:
        sig_reg = ci_high < 0.0
        sig_imp = ci_low > 0.0
    else:
        sig_reg = ci_low > 0.0
        sig_imp = ci_high < 0.0

    return BootstrapCI(
        metric=metric_name,
        baseline_mean=base_mean,
        candidate_mean=cand_mean,
        delta_mean=delta_mean,
        ci_low=ci_low,
        ci_high=ci_high,
        significant_regression=sig_reg,
        significant_improvement=sig_imp,
    )
