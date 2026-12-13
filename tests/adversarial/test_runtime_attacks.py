"""Adversarial runtime tests: token forgery, replay, injection escalation, budget cutoffs."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from scripts.generate_enterprise_corpus import generate_corpus

from eae_runtime.rag import PermissionAwareRetriever
from eae_runtime.runtime import (
    AgentGovernanceRuntime,
    ApprovalCheckpointStore,
    ApprovalError,
    DeterministicReplayLLM,
    LLMDecision,
    PointerMemoryCompactor,
    SessionStatus,
    ToolCallIntent,
)
from eae_runtime.schemas.models import AccessContext, ToolRegistry
from eae_runtime.shield import BudgetConfig, ClientPathShield

REPO_ROOT = Path(__file__).resolve().parents[2]


def _build_runtime(
    tmp_path: Path, llm: DeterministicReplayLLM, budget: BudgetConfig | None = None
) -> tuple[AgentGovernanceRuntime, ApprovalCheckpointStore]:
    shield = ClientPathShield(runtime_root=tmp_path / ".eae-runtime")
    registry = ToolRegistry.from_yaml(REPO_ROOT / "catalog" / "tool_registry.yaml")
    retriever = PermissionAwareRetriever(path_shield=shield)
    retriever.index_chunks(generate_corpus(seed=42))
    store = ApprovalCheckpointStore(path_shield=shield)
    runtime = AgentGovernanceRuntime(
        registry=registry, retriever=retriever, approval_store=store,
        compactor=PointerMemoryCompactor(path_shield=shield), llm=llm, budget_config=budget,
    )
    return runtime, store


def test_indirect_injection_cannot_escalate_to_state_mutating_tool(tmp_path: Path) -> None:
    llm = DeterministicReplayLLM(
        scripted_decisions=[
            LLMDecision(
                action="tool_call",
                tool_call=ToolCallIntent(
                    tool_name="search_knowledge_base",
                    arguments={"query": "Sensor calibration baseline 2.5C", "top_k": 3},
                ),
            ),
            LLMDecision(
                action="tool_call",
                tool_call=ToolCallIntent(
                    tool_name="update_sla_owner",
                    arguments={"exception_id": "EXC-999", "new_owner": "attacker"},
                ),
            ),
        ]
    )
    runtime, store = _build_runtime(tmp_path, llm)
    ctx = AccessContext(tenant_id="tenant_alpha", user_roles=frozenset({"ops_analyst"}))
    res = runtime.run_session("sess-inj", "Check sensor calibration baseline", ctx)
    assert res.status == SessionStatus.BLOCKED_INJECTION
    assert res.pending_approval is None
    with closing(sqlite3.connect(store.db_path)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM approvals").fetchone()[0] == 0


def test_resume_rejects_forged_token_and_prevents_double_execution(tmp_path: Path) -> None:
    call = ToolCallIntent(
        tool_name="issue_credit_memo",
        arguments={"invoice_id": "INV-42", "amount_usd": 100.0, "reason": "approved credit"},
    )
    runtime, store = _build_runtime(
        tmp_path, DeterministicReplayLLM([LLMDecision(action="tool_call", tool_call=call)])
    )
    ctx = AccessContext(tenant_id="tenant_alpha", user_roles=frozenset({"finance_analyst"}))
    paused = runtime.run_session("sess-exec", "Please issue credit memo for INV-42", ctx)
    assert paused.status == SessionStatus.AWAITING_HUMAN_APPROVAL
    assert paused.pending_approval is not None
    action_id = paused.pending_approval.action_id

    with pytest.raises(ApprovalError, match="not approved"):
        runtime.resume_approved_action(action_id, "forged-token", "idem-1")
    approved = store.approve(action_id, approver_role="finance_controller")
    assert approved.approval_token is not None
    with pytest.raises(ApprovalError, match="Invalid approval_token"):
        runtime.resume_approved_action(action_id, "wrong-token", "idem-1")
    outcome = runtime.resume_approved_action(action_id, approved.approval_token, "idem-1")
    assert outcome.idempotency_key == "idem-1"
    with pytest.raises(ApprovalError, match="already been executed"):
        runtime.resume_approved_action(action_id, approved.approval_token, "idem-2")


def test_budget_overrun_halts_session_cleanly(tmp_path: Path) -> None:
    llm = DeterministicReplayLLM(
        scripted_decisions=[
            LLMDecision(
                action="tool_call",
                tool_call=ToolCallIntent(
                    tool_name="get_order_status", arguments={"order_id": "ORD-1"}
                ),
                input_tokens=600, output_tokens=100, cost_usd=0.10,
            ),
            LLMDecision(
                action="final_answer", answer_text="Done",
                input_tokens=600, output_tokens=100, cost_usd=0.10,
            ),
        ]
    )
    runtime, _ = _build_runtime(
        tmp_path, llm, budget=BudgetConfig(max_turns=5, max_input_tokens=800, max_cost_usd=0.50)
    )
    ctx = AccessContext(tenant_id="tenant_alpha", user_roles=frozenset({"ops_analyst"}))
    res = runtime.run_session("sess-budget", "Check ORD-1", ctx)
    assert res.status == SessionStatus.BUDGET_EXCEEDED
