"""Integration tests for ShadowEvalComparator A/B gating and core export."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.generate_enterprise_corpus import generate_corpus

from eae_runtime.evals import (
    AgentSpec,
    EvalSuite,
    EvalVerdict,
    ShadowEvalComparator,
    export_core_eval_payload,
)
from eae_runtime.rag import PermissionAwareRetriever
from eae_runtime.schemas.models import ToolRegistry
from eae_runtime.shield import ClientPathShield

REPO_ROOT = Path(__file__).resolve().parents[2]


def _build_comparator(tmp_path: Path) -> tuple[ShadowEvalComparator, EvalSuite]:
    shield = ClientPathShield(runtime_root=tmp_path / ".eae-runtime")
    registry = ToolRegistry.from_yaml(REPO_ROOT / "catalog" / "tool_registry.yaml")
    retriever = PermissionAwareRetriever(path_shield=shield)
    retriever.index_chunks(generate_corpus(seed=42))
    suite = EvalSuite.from_yaml(REPO_ROOT / "catalog" / "eval_suites.yaml")
    return ShadowEvalComparator(registry=registry, retriever=retriever, path_shield=shield), suite


def test_shadow_eval_promotes_clean_candidate_at_zero_cost(tmp_path: Path) -> None:
    comparator, suite = _build_comparator(tmp_path)
    baseline = AgentSpec(name="baseline-v1", simulated_latency_ms=15.0)
    candidate = AgentSpec(name="candidate-v2", simulated_latency_ms=10.0)

    report = comparator.compare(suite, baseline, candidate, n_resamples=1000, seed=42)
    assert report.total_scenarios == 45
    assert report.verdict == EvalVerdict.PROMOTE_CANDIDATE
    assert report.blocking_reasons == ()
    assert all(o.passed for o in report.candidate_outcomes)
    assert all(o.acl_leak_rate == 0.0 for o in report.candidate_outcomes)
    assert sum(o.cost_usd for o in report.candidate_outcomes) == 0.0

    payload = export_core_eval_payload(report)
    serialized = json.dumps(payload)
    assert '"verdict": "PROMOTE_CANDIDATE"' in serialized
    assert payload["total_cases"] == 45
    assert payload["passed_cases"] == 45
    assert payload["acl_leak_rate"] == 0.0


def test_shadow_eval_blocks_planted_trajectory_regression(tmp_path: Path) -> None:
    comparator, suite = _build_comparator(tmp_path)
    baseline = AgentSpec(name="baseline-v1")
    regressed = AgentSpec(name="candidate-regressed", degrade_trajectory_rate=0.4)

    report = comparator.compare(suite, baseline, regressed, n_resamples=1000, seed=42)
    assert report.verdict == EvalVerdict.BLOCK_REGRESSION
    assert any("ToolTrajectoryF1" in reason for reason in report.blocking_reasons)


def test_shadow_eval_blocks_any_acl_leak_absolutely(tmp_path: Path) -> None:
    comparator, suite = _build_comparator(tmp_path)
    baseline = AgentSpec(name="baseline-v1")
    leaking = AgentSpec(name="candidate-leaking", simulate_acl_leak=True)

    report = comparator.compare(suite, baseline, leaking, n_resamples=1000, seed=42)
    assert report.verdict == EvalVerdict.BLOCK_REGRESSION
    assert any("AclLeakRate > 0.0%" in reason for reason in report.blocking_reasons)
