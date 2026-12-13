"""End-to-end integration tests for multi-turn HITL pause, approval, and resume."""

from __future__ import annotations

from pathlib import Path

from scripts.generate_enterprise_corpus import generate_corpus

from eae_runtime.rag import PermissionAwareRetriever
from eae_runtime.runtime import (
    AgentGovernanceRuntime,
    ApprovalCheckpointStore,
    ApprovalStatus,
    DeterministicReplayLLM,
    LLMDecision,
    PointerMemoryCompactor,
    SessionStatus,
    ToolCallIntent,
)
from eae_runtime.schemas.models import AccessContext, ToolRegistry
from eae_runtime.shield import ClientPathShield

REPO_ROOT = Path(__file__).resolve().parents[2]


def _setup(
    tmp_path: Path, llm: DeterministicReplayLLM | None = None
) -> tuple[AgentGovernanceRuntime, ApprovalCheckpointStore]:
    shield = ClientPathShield(runtime_root=tmp_path / ".eae-runtime")
    registry = ToolRegistry.from_yaml(REPO_ROOT / "catalog" / "tool_registry.yaml")
    retriever = PermissionAwareRetriever(path_shield=shield)
    retriever.index_chunks(generate_corpus(seed=42))
    store = ApprovalCheckpointStore(path_shield=shield)
    runtime = AgentGovernanceRuntime(
        registry=registry,
        retriever=retriever,
        approval_store=store,
        compactor=PointerMemoryCompactor(path_shield=shield, inline_char_threshold=120),
        llm=llm,
    )
    return runtime, store


def test_multi_turn_rag_to_hitl_pause_approve_and_resume_e2e(tmp_path: Path) -> None:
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
                        "invoice_id": "INV-2026-01",
                        "amount_usd": 3200.0,
                        "reason": "Duplicate settlement",
                    },
                ),
            ),
        ]
    )
    runtime, store = _setup(tmp_path, llm)
    analyst_ctx = AccessContext(tenant_id="tenant_alpha", user_roles=frozenset({"finance_analyst"}))
    paused = runtime.run_session(
        "sess-e2e-1", "Issue credit memo for INV-2026-01 after checking policy", analyst_ctx
    )
    assert paused.status == SessionStatus.AWAITING_HUMAN_APPROVAL
    assert paused.tool_trajectory == ("search_knowledge_base", "issue_credit_memo")
    assert len(paused.pointers) == 1
    assert paused.pending_approval is not None
    assert paused.pending_approval.required_role == "finance_controller"

    approved = store.approve(paused.pending_approval.action_id, approver_role="finance_controller")
    assert approved.approval_token is not None
    outcome = runtime.resume_approved_action(
        approved.action_id, approved.approval_token, "idem-inv-2026-01"
    )
    assert outcome.status == ApprovalStatus.EXECUTED
    assert outcome.tool_name == "issue_credit_memo"
    assert store.verify_chain() is True


def test_default_deterministic_replay_llm_grounded_rag_completion(tmp_path: Path) -> None:
    runtime, _ = _setup(tmp_path)
    ctx = AccessContext(tenant_id="tenant_alpha", user_roles=frozenset({"ops_analyst"}))
    res = runtime.run_session("sess-default-rag", "Cold-Chain Warehouse SLA priority-1", ctx)
    assert res.status == SessionStatus.COMPLETED
    assert res.citations_valid is True
    assert len(res.cited_hashes) >= 1
    assert res.total_cost_usd == 0.0
