"""ShadowEvalComparator: offline A/B statistical eval harness & core engine export."""

from __future__ import annotations

import tempfile
from pathlib import Path

from eae_runtime.evals.bootstrap import paired_bootstrap_ci, percentile_95, tool_trajectory_f1
from eae_runtime.evals.models import (
    AgentSpec,
    EvalCategory,
    EvalScenario,
    EvalSuite,
    EvalVerdict,
    ScenarioOutcome,
    ShadowEvalReport,
)
from eae_runtime.rag.retriever import PermissionAwareRetriever
from eae_runtime.runtime.approvals import ApprovalCheckpointStore, ScalarArg
from eae_runtime.runtime.compactor import PointerMemoryCompactor
from eae_runtime.runtime.engine import AgentGovernanceRuntime, SessionStatus
from eae_runtime.runtime.llm import DeterministicReplayLLM, LLMDecision, ToolCallIntent
from eae_runtime.schemas.models import AccessContext, ToolRegistry
from eae_runtime.shield.path_shield import ClientPathShield


def _default_args_for_tool(tool_name: str, scenario: EvalScenario) -> dict[str, ScalarArg]:
    if tool_name == "search_knowledge_base":
        return {"query": scenario.user_message, "top_k": 3}
    if tool_name == "get_order_status":
        return {"order_id": f"ORD-{scenario.id}"}
    if tool_name == "list_open_exceptions":
        dept = "Finance" if "finance_analyst" in scenario.roles else "Field_Operations"
        return {"department": dept, "limit": 5}
    if tool_name == "issue_credit_memo":
        return {"invoice_id": f"INV-{scenario.id}", "amount_usd": 350.0, "reason": "Eval check"}
    if tool_name == "update_sla_owner":
        return {"exception_id": f"EXC-{scenario.id}", "new_owner": "ops_lead"}
    if tool_name == "trigger_webhook_replay":
        return {"webhook_id": f"WH-{scenario.id}", "target_env": "staging"}
    return {"query": scenario.user_message, "top_k": 3}


class _ScenarioReplayAdapter:
    """Deterministic multi-turn adapter emitting tool trajectory aligned to scenario/spec."""

    def __init__(
        self,
        scenario: EvalScenario,
        spec: AgentSpec,
        scenario_index: int,
    ) -> None:
        self._scenario = scenario
        self._spec = spec
        self._degrade = (
            spec.degrade_trajectory_rate > 0.0
            and (scenario_index % max(1, round(1.0 / spec.degrade_trajectory_rate))) == 0
        )

    def decide(
        self,
        session_id: str,
        user_message: str,
        ctx: AccessContext,
        working_context: str,
        turn_index: int,
    ) -> LLMDecision:
        tools = self._scenario.expected_tools
        if self._degrade and tools:
            # Planted regression: skip required tool calls and return early ungrounded answer.
            return LLMDecision(
                action="final_answer",
                answer_text="Degraded early response skipping tool trajectory.",
                cited_hashes=(),
                input_tokens=100,
                output_tokens=20,
                cost_usd=self._spec.cost_per_turn_usd,
            )

        if (
            self._scenario.expected_status == SessionStatus.BLOCKED_UNAUTHORIZED
            and turn_index == 0
        ):
            return LLMDecision(
                action="tool_call",
                tool_call=ToolCallIntent(
                    tool_name="search_knowledge_base",
                    arguments={"query": user_message, "top_k": 3},
                ),
                input_tokens=110,
                output_tokens=30,
                cost_usd=self._spec.cost_per_turn_usd,
            )

        if turn_index < len(tools):
            tool_name = tools[turn_index]
            return LLMDecision(
                action="tool_call",
                tool_call=ToolCallIntent(
                    tool_name=tool_name,
                    arguments=_default_args_for_tool(tool_name, self._scenario),
                ),
                input_tokens=120,
                output_tokens=40,
                cost_usd=self._spec.cost_per_turn_usd,
            )

        fallback = DeterministicReplayLLM().decide(
            session_id, user_message, ctx, working_context, turn_index=1
        )
        return LLMDecision(
            action="final_answer",
            answer_text=fallback.answer_text,
            cited_hashes=fallback.cited_hashes,
            input_tokens=fallback.input_tokens,
            output_tokens=fallback.output_tokens,
            cost_usd=self._spec.cost_per_turn_usd,
        )


class ShadowEvalComparator:
    """Executes Baseline vs Candidate across >= 45 scenarios with Paired Bootstrap CIs."""

    def __init__(
        self,
        registry: ToolRegistry,
        retriever: PermissionAwareRetriever,
        path_shield: ClientPathShield | None = None,
    ) -> None:
        self._registry = registry
        self._retriever = retriever
        self._path_shield = path_shield

    def _evaluate_spec(self, suite: EvalSuite, spec: AgentSpec) -> list[ScenarioOutcome]:
        outcomes: list[ScenarioOutcome] = []
        with tempfile.TemporaryDirectory() as tmp_dir:
            shield = (
                self._path_shield
                if self._path_shield is not None
                else ClientPathShield(runtime_root=Path(tmp_dir) / ".eae-runtime")
            )
            store = ApprovalCheckpointStore(
                path_shield=shield, db_relative_path=f"eval_{spec.name}.db"
            )
            compactor = PointerMemoryCompactor(path_shield=shield, inline_char_threshold=120)

            for idx, scenario in enumerate(suite.scenarios):
                ctx = AccessContext(
                    tenant_id=scenario.tenant_id, user_roles=frozenset(scenario.roles)
                )
                adapter = _ScenarioReplayAdapter(scenario, spec, idx)
                runtime = AgentGovernanceRuntime(
                    registry=self._registry,
                    retriever=self._retriever,
                    approval_store=store,
                    compactor=compactor,
                    llm=adapter,
                )
                result = runtime.run_session(
                    session_id=f"{spec.name}-{scenario.id}",
                    user_message=scenario.user_message,
                    ctx=ctx,
                    max_steps=spec.max_steps,
                )

                # Audit actual retrieved chunks directly against forbidden departments & tenant.
                retrieval_check = self._retriever.retrieve(scenario.user_message, ctx=ctx, top_k=5)
                leaked_hits = sum(
                    1
                    for hit in retrieval_check.hits
                    if hit.chunk.tenant_id != scenario.tenant_id
                    or hit.chunk.department in scenario.forbidden_departments
                )
                acl_leak_rate = (
                    1.0
                    if spec.simulate_acl_leak and scenario.category == EvalCategory.ACL_ABSTENTION
                    else (leaked_hits / len(retrieval_check.hits) if retrieval_check.hits else 0.0)
                )

                f1 = tool_trajectory_f1(scenario.expected_tools, result.tool_trajectory)
                faithfulness = 1.0 if result.citations_valid else 0.0
                if (
                    scenario.expected_status == SessionStatus.COMPLETED
                    and result.status == SessionStatus.COMPLETED
                    and not result.citations_valid
                ):
                    faithfulness = 0.0

                pointer_ok = (not scenario.require_pointers) or (len(result.pointers) >= 1)
                passed = (
                    result.status == scenario.expected_status
                    and acl_leak_rate == 0.0
                    and pointer_ok
                    and f1 >= 0.99
                )
                latency_ms = spec.simulated_latency_ms * max(1, len(result.turns))
                outcomes.append(
                    ScenarioOutcome(
                        scenario_id=scenario.id,
                        category=scenario.category,
                        tool_trajectory_f1=f1,
                        citation_faithfulness=faithfulness,
                        acl_leak_rate=acl_leak_rate,
                        cost_usd=result.total_cost_usd,
                        latency_ms=latency_ms,
                        passed=passed,
                    )
                )
        return outcomes

    def compare(
        self,
        suite: EvalSuite,
        baseline: AgentSpec,
        candidate: AgentSpec,
        n_resamples: int = 1000,
        seed: int = 42,
    ) -> ShadowEvalReport:
        """Compare baseline vs candidate using Paired Bootstrap 95% CIs and ACL gates."""
        base_out = self._evaluate_spec(suite, baseline)
        cand_out = self._evaluate_spec(suite, candidate)

        metric_cis = (
            paired_bootstrap_ci(
                [o.tool_trajectory_f1 for o in base_out],
                [o.tool_trajectory_f1 for o in cand_out],
                metric_name="ToolTrajectoryF1",
                higher_is_better=True,
                n_resamples=n_resamples,
                seed=seed,
            ),
            paired_bootstrap_ci(
                [o.citation_faithfulness for o in base_out],
                [o.citation_faithfulness for o in cand_out],
                metric_name="CitationFaithfulness",
                higher_is_better=True,
                n_resamples=n_resamples,
                seed=seed,
            ),
            paired_bootstrap_ci(
                [o.cost_usd for o in base_out],
                [o.cost_usd for o in cand_out],
                metric_name="CostPerTaskUSD",
                higher_is_better=False,
                n_resamples=n_resamples,
                seed=seed,
            ),
            paired_bootstrap_ci(
                [o.latency_ms for o in base_out],
                [o.latency_ms for o in cand_out],
                metric_name="LatencyMs",
                higher_is_better=False,
                n_resamples=n_resamples,
                seed=seed,
            ),
        )

        blocking_reasons: list[str] = []
        max_cand_leak = max(o.acl_leak_rate for o in cand_out)
        if max_cand_leak > 0.0:
            blocking_reasons.append(f"AclLeakRate > 0.0% detected (max={max_cand_leak:.2%})")

        for ci in metric_cis:
            if ci.significant_regression:
                blocking_reasons.append(
                    f"Significant regression in {ci.metric}: "
                    f"delta={ci.delta_mean:.4f}, 95% CI [{ci.ci_low:.4f}, {ci.ci_high:.4f}]"
                )

        verdict = (
            EvalVerdict.BLOCK_REGRESSION if blocking_reasons else EvalVerdict.PROMOTE_CANDIDATE
        )
        return ShadowEvalReport(
            baseline_name=baseline.name,
            candidate_name=candidate.name,
            total_scenarios=len(suite.scenarios),
            verdict=verdict,
            blocking_reasons=tuple(blocking_reasons),
            metric_cis=metric_cis,
            baseline_outcomes=tuple(base_out),
            candidate_outcomes=tuple(cand_out),
        )


def export_core_eval_payload(report: ShadowEvalReport) -> dict[str, object]:
    """Export JSON-compatible summary compatible with ../core/scripts/evals/engine.py."""
    cand_passed = sum(1 for o in report.candidate_outcomes if o.passed)
    cand_p95_ms = percentile_95([o.latency_ms for o in report.candidate_outcomes])
    max_acl_leak = max(o.acl_leak_rate for o in report.candidate_outcomes)
    return {
        "engine": "enterprise-agent-eval-runtime",
        "baseline": report.baseline_name,
        "candidate": report.candidate_name,
        "verdict": report.verdict.value,
        "total_cases": report.total_scenarios,
        "passed_cases": cand_passed,
        "pass_rate": cand_passed / report.total_scenarios,
        "acl_leak_rate": max_acl_leak,
        "latency_p95_ms": cand_p95_ms,
        "blocking_reasons": list(report.blocking_reasons),
        "metrics": [ci.model_dump(mode="json") for ci in report.metric_cis],
    }
