"""Unit tests for Pydantic v2 ACI schemas and YAML tool registry validation."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from eae_runtime.schemas.models import (
    AccessContext,
    Department,
    DocumentChunk,
    ToolRegistry,
    ToolRiskLevel,
    ToolSpec,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_tool_registry_yaml_loads_and_separates_risk_levels() -> None:
    registry = ToolRegistry.from_yaml(REPO_ROOT / "catalog" / "tool_registry.yaml")
    assert len(registry.tools) == 6
    read_tools = [t for t in registry.tools if t.risk_level == ToolRiskLevel.READ_ONLY]
    mut_tools = [t for t in registry.tools if t.risk_level == ToolRiskLevel.STATE_MUTATING]
    assert {t.name for t in read_tools} == {
        "search_knowledge_base",
        "get_order_status",
        "list_open_exceptions",
    }
    assert {t.name for t in mut_tools} == {
        "issue_credit_memo",
        "update_sla_owner",
        "trigger_webhook_replay",
    }
    assert registry.get("issue_credit_memo").required_approval_role == "finance_controller"


def test_poka_yoke_rejects_unapproved_state_mutating_tool() -> None:
    with pytest.raises(ValidationError, match="must require human approval"):
        ToolSpec(
            name="unsafe_write",
            description="Missing approval gate",
            risk_level=ToolRiskLevel.STATE_MUTATING,
            allowed_roles=("ops_analyst",),
            requires_human_approval=False,
            required_approval_role="ops_lead",
            idempotency_required=True,
            input_schema={"id": "str"},
        )


def test_poka_yoke_rejects_read_only_without_max_rows() -> None:
    with pytest.raises(ValidationError, match="max_rows > 0"):
        ToolSpec(
            name="unbounded_read",
            description="Missing max_rows bound",
            risk_level=ToolRiskLevel.READ_ONLY,
            allowed_roles=("ops_analyst",),
            requires_human_approval=False,
            max_rows=None,
            input_schema={"query": "str"},
        )


def test_schemas_forbid_extra_fields_and_normalize_roles() -> None:
    ctx = AccessContext(
        tenant_id="tenant_alpha",
        user_roles=frozenset({" Ops_Analyst ", "OPS_ANALYST"}),
    )
    assert ctx.user_roles == frozenset({"ops_analyst"})

    with pytest.raises(ValidationError):
        DocumentChunk(
            doc_id="d1",
            chunk_id="c1",
            tenant_id="tenant_alpha",
            department=Department.FINANCE,
            allowed_roles=("finance_analyst",),
            title="Title",
            content="Body",
            doc_sha256="a" * 64,
            chunk_sha256="b" * 64,
            unexpected="boom",  # type: ignore[call-arg]
        )
