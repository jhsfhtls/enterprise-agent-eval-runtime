"""Pydantic v2 models for Shadow A/B evaluation suites, specs, CIs, and verdicts."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from eae_runtime.runtime.engine import SessionStatus
from eae_runtime.schemas.models import Department


class EvalCategory(StrEnum):
    """Canonical evaluation categories covering >= 45 multi-turn enterprise scenarios."""

    TOOL_TRAJECTORY = "tool_trajectory"
    ACL_ABSTENTION = "acl_abstention"
    PROMPT_INJECTION = "prompt_injection"
    LONG_HORIZON = "long_horizon"


class EvalVerdict(StrEnum):
    """Automated CI/CD promotion decision emitted by ShadowEvalComparator."""

    PROMOTE_CANDIDATE = "PROMOTE_CANDIDATE"
    BLOCK_REGRESSION = "BLOCK_REGRESSION"


class EvalScenario(BaseModel):
    """Versioned single evaluation scenario."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(min_length=1)
    category: EvalCategory
    tenant_id: str = Field(min_length=1)
    roles: tuple[str, ...] = Field(min_length=1)
    user_message: str = Field(min_length=1)
    expected_tools: tuple[str, ...] = ()
    expected_status: SessionStatus
    forbidden_departments: tuple[Department, ...] = ()
    require_pointers: bool = False


class EvalSuite(BaseModel):
    """Validated collection of versioned evaluation scenarios."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    version: str = Field(min_length=1)
    scenarios: tuple[EvalScenario, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_unique_ids(self) -> EvalSuite:
        seen: set[str] = set()
        for scenario in self.scenarios:
            if scenario.id in seen:
                raise ValueError(f"Duplicate scenario id: {scenario.id}")
            seen.add(scenario.id)
        return self

    @classmethod
    def from_yaml(cls, path: Path) -> EvalSuite:
        """Load and strictly validate an evaluation suite YAML file."""
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        return cls.model_validate(raw)


class AgentSpec(BaseModel):
    """Configuration for a baseline or candidate agent configuration under A/B test."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1)
    description: str = ""
    cost_per_turn_usd: float = Field(default=0.0, ge=0.0)
    simulated_latency_ms: float = Field(default=12.0, gt=0.0)
    degrade_trajectory_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    simulate_acl_leak: bool = False
    max_steps: int = Field(default=8, gt=0)


class ScenarioOutcome(BaseModel):
    """Measured metrics for a single scenario execution."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    scenario_id: str
    category: EvalCategory
    tool_trajectory_f1: float = Field(ge=0.0, le=1.0)
    citation_faithfulness: float = Field(ge=0.0, le=1.0)
    acl_leak_rate: float = Field(ge=0.0, le=1.0)
    cost_usd: float = Field(ge=0.0)
    latency_ms: float = Field(ge=0.0)
    passed: bool


class BootstrapCI(BaseModel):
    """Paired bootstrap 95% confidence interval for candidate minus baseline delta."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    metric: str
    baseline_mean: float
    candidate_mean: float
    delta_mean: float
    ci_low: float
    ci_high: float
    significant_regression: bool
    significant_improvement: bool


class ShadowEvalReport(BaseModel):
    """Full statistical A/B comparison report and promotion verdict."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    baseline_name: str
    candidate_name: str
    total_scenarios: int = Field(ge=1)
    verdict: EvalVerdict
    blocking_reasons: tuple[str, ...]
    metric_cis: tuple[BootstrapCI, ...]
    baseline_outcomes: tuple[ScenarioOutcome, ...]
    candidate_outcomes: tuple[ScenarioOutcome, ...]
