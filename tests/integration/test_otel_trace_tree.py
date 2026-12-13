"""Integration test verifying complete OTel GenAI trace tree across HITL workflow."""

from __future__ import annotations

from pathlib import Path

from scripts.generate_enterprise_corpus import generate_corpus

from eae_runtime.rag import PermissionAwareRetriever
from eae_runtime.runtime import (
    AgentGovernanceRuntime,
    ApprovalCheckpointStore,
    DeterministicReplayLLM,
    LLMDecision,
    PointerMemoryCompactor,
    SessionStatus,
    ToolCallIntent,
)
from eae_runtime.schemas.models import AccessContext, ToolRegistry
from eae_runtime.shield import ClientPathShield
from eae_runtime.telemetry import FORBIDDEN_METRIC_LABELS, GenAITelemetry

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_complete_otel_span_tree_for_rag_and_hitl_session(tmp_path: Path) -> None:
    shield = ClientPathShield(runtime_root=tmp_path / ".eae-runtime")
    registry = ToolRegistry.from_yaml(REPO_ROOT / "catalog" / "tool_registry.yaml")
    retriever = PermissionAwareRetriever(path_shield=shield)
    retriever.index_chunks(generate_corpus(seed=42))
    store = ApprovalCheckpointStore(path_shield=shield)
    telemetry = GenAITelemetry(in_memory=True)

    llm = DeterministicReplayLLM(
        scripted_decisions=[
            LLMDecision(
                action="tool_call",
                tool_call=ToolCallIntent(
                    tool_name="search_knowledge_base",
                    arguments={"query": "Credit memos above 2500 USD", "top_k": 2},
                ),
            ),
            LLMDecision(
                action="tool_call",
                tool_call=ToolCallIntent(
                    tool_name="issue_credit_memo",
                    arguments={
                        "invoice_id": "INV-OTEL-1",
                        "amount_usd": 500.0,
                        "reason": "OTel trace check",
                    },
                ),
            ),
        ]
    )
    runtime = AgentGovernanceRuntime(
        registry=registry,
        retriever=retriever,
        approval_store=store,
        compactor=PointerMemoryCompactor(path_shield=shield),
        llm=llm,
        telemetry=telemetry,
    )
    ctx = AccessContext(tenant_id="tenant_alpha", user_roles=frozenset({"finance_analyst"}))
    paused = runtime.run_session("sess-otel-1", "Issue credit memo for INV-OTEL-1", ctx)
    assert paused.status == SessionStatus.AWAITING_HUMAN_APPROVAL
    assert paused.pending_approval is not None

    approved = store.approve(paused.pending_approval.action_id, "finance_controller")
    assert approved.approval_token is not None
    runtime.resume_approved_action(approved.action_id, approved.approval_token, "idem-otel-1")

    spans = telemetry.finished_spans()
    span_names = [s.name for s in spans]
    for expected in (
        "eae.session",
        "gen_ai.chat",
        "eae.retrieval",
        "gen_ai.execute_tool",
        "eae.approval_checkpoint",
    ):
        assert expected in span_names

    session_span = next(s for s in spans if s.name == "eae.session")
    assert session_span.context is not None
    session_trace_id = session_span.context.trace_id

    # All spans within run_session share the root trace_id and link to valid parent spans.
    in_session_spans = [s for s in spans if s.context and s.context.trace_id == session_trace_id]
    span_ids = {s.context.span_id for s in in_session_spans if s.context is not None}
    for s in in_session_spans:
        if s.name != "eae.session":
            assert s.parent is not None
            assert s.parent.span_id in span_ids

    retrieval_span = next(s for s in spans if s.name == "eae.retrieval")
    assert int((retrieval_span.attributes or {})["eae.acl_filtered_count"]) > 0
    assert telemetry.metric_label_keys().isdisjoint(FORBIDDEN_METRIC_LABELS)
    telemetry.shutdown()
