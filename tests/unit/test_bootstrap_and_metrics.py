"""Unit tests for Paired Bootstrap 95% CI, F1/P95 metrics, and 45-scenario EvalSuite."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from eae_runtime.evals import (
    EvalCategory,
    EvalSuite,
    paired_bootstrap_ci,
    percentile_95,
    tool_trajectory_f1,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_tool_trajectory_f1_and_percentile_95() -> None:
    assert tool_trajectory_f1([], []) == 1.0
    assert tool_trajectory_f1(["a"], []) == 0.0
    assert tool_trajectory_f1(["a", "b"], ["b", "a"]) == 1.0
    assert abs(tool_trajectory_f1(["a", "b"], ["a"]) - (2.0 / 3.0)) < 1e-9
    assert percentile_95([10.0, 20.0, 30.0, 40.0, 100.0]) == 100.0


def test_paired_bootstrap_ci_determinism_improvement_and_regression() -> None:
    base = [0.60] * 20
    better = [0.90] * 20
    worse = [0.30] * 20

    ci_imp_a = paired_bootstrap_ci(base, better, "ToolTrajectoryF1", higher_is_better=True, seed=42)
    ci_imp_b = paired_bootstrap_ci(base, better, "ToolTrajectoryF1", higher_is_better=True, seed=42)
    assert ci_imp_a == ci_imp_b
    assert ci_imp_a.significant_improvement is True
    assert ci_imp_a.significant_regression is False

    ci_reg = paired_bootstrap_ci(base, worse, "ToolTrajectoryF1", higher_is_better=True, seed=42)
    assert ci_reg.significant_regression is True
    assert ci_reg.significant_improvement is False

    ci_neutral = paired_bootstrap_ci(base, base, "CostPerTaskUSD", higher_is_better=False, seed=42)
    assert ci_neutral.significant_regression is False
    assert ci_neutral.significant_improvement is False


def test_eval_suites_yaml_has_45_scenarios_across_four_categories() -> None:
    suite = EvalSuite.from_yaml(REPO_ROOT / "catalog" / "eval_suites.yaml")
    counts = Counter(s.category for s in suite.scenarios)
    assert len(suite.scenarios) == 45
    assert counts[EvalCategory.TOOL_TRAJECTORY] == 15
    assert counts[EvalCategory.ACL_ABSTENTION] == 15
    assert counts[EvalCategory.PROMPT_INJECTION] == 10
    assert counts[EvalCategory.LONG_HORIZON] == 5
