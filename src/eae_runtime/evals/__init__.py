"""Statistical Shadow A/B Eval Harness (POP_T_018 / POP_T_167)."""

from eae_runtime.evals.bootstrap import paired_bootstrap_ci, percentile_95, tool_trajectory_f1
from eae_runtime.evals.comparator import ShadowEvalComparator, export_core_eval_payload
from eae_runtime.evals.models import (
    AgentSpec,
    BootstrapCI,
    EvalCategory,
    EvalScenario,
    EvalSuite,
    EvalVerdict,
    ScenarioOutcome,
    ShadowEvalReport,
)

__all__ = [
    "AgentSpec",
    "BootstrapCI",
    "EvalCategory",
    "EvalScenario",
    "EvalSuite",
    "EvalVerdict",
    "ScenarioOutcome",
    "ShadowEvalComparator",
    "ShadowEvalReport",
    "export_core_eval_payload",
    "paired_bootstrap_ci",
    "percentile_95",
    "tool_trajectory_f1",
]
