"""Unit tests for PointerMemoryCompactor and SQLite WAL ApprovalCheckpointStore."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from eae_runtime.runtime.approvals import (
    ApprovalCheckpointStore,
    ApprovalError,
    ApprovalStatus,
)
from eae_runtime.runtime.compactor import ArtifactPointer, PointerMemoryCompactor
from eae_runtime.shield.path_shield import ClientPathShield


def test_pointer_memory_compactor_sublinear_growth_over_16_turns(tmp_path: Path) -> None:
    shield = ClientPathShield(runtime_root=tmp_path / ".eae-runtime")
    compactor = PointerMemoryCompactor(
        path_shield=shield, inline_char_threshold=120, max_recent_entries=3
    )

    entries: list[str] = []
    pointers: list[ArtifactPointer] = []
    raw_total_chars = 0

    for idx in range(16):
        verbose_payload = f"turn={idx} " + ("operational telemetry payload " * 20)
        raw_total_chars += len(verbose_payload)
        summary, ptr = compactor.store_or_inline(
            "sess-long", "list_open_exceptions", verbose_payload
        )
        assert ptr is not None
        entries.append(summary)
        pointers.append(ptr)

    compact_context = compactor.compact_working_memory(entries, pointers)
    compact_tokens = compactor.estimate_tokens(compact_context)
    raw_tokens = compactor.estimate_tokens("x" * raw_total_chars)
    assert compact_tokens < raw_tokens * 0.4


def test_approval_store_wal_hash_chain_and_tamper_detection(tmp_path: Path) -> None:
    shield = ClientPathShield(runtime_root=tmp_path / ".eae-runtime")
    store = ApprovalCheckpointStore(path_shield=shield, signing_secret=b"test-secret-key")

    with closing(sqlite3.connect(store.db_path)) as conn:
        mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
    assert str(mode).lower() == "wal"

    pending = store.create_pending(
        "sess-1", "tenant_alpha", "issue_credit_memo",
        {"invoice_id": "INV-100", "amount_usd": 500.0, "reason": "SLA delay"},
        "DRY_RUN credit 500", "finance_controller",
    )
    assert pending.status == ApprovalStatus.PENDING
    assert store.verify_chain() is True

    with pytest.raises(ApprovalError, match="lacks authority"):
        store.approve(pending.action_id, approver_role="ops_analyst")

    approved = store.approve(pending.action_id, approver_role="finance_controller")
    assert approved.status == ApprovalStatus.APPROVED
    assert approved.approval_token is not None
    assert store.verify_approval_token(pending.action_id, approved.approval_token) is True
    assert store.verify_chain() is True

    # Tamper with event log directly and confirm hash-chain detects corruption.
    with closing(sqlite3.connect(store.db_path)) as conn:
        conn.execute("UPDATE approval_events SET status = 'TAMPERED' WHERE seq = 1")
        conn.commit()
    assert store.verify_chain() is False


def test_approval_store_reject_transition(tmp_path: Path) -> None:
    shield = ClientPathShield(runtime_root=tmp_path / ".eae-runtime")
    store = ApprovalCheckpointStore(path_shield=shield)
    pending = store.create_pending(
        "sess-2", "tenant_alpha", "update_sla_owner",
        {"exception_id": "EXC-1", "new_owner": "ops_oncall"},
        "DRY_RUN reassign", "ops_lead",
    )
    rejected = store.reject(pending.action_id, approver_role="ops_lead", reason="duplicate")
    assert rejected.status == ApprovalStatus.REJECTED
    assert store.verify_chain() is True
    with pytest.raises(ApprovalError, match="Cannot transition action"):
        store.approve(pending.action_id, approver_role="ops_lead")
