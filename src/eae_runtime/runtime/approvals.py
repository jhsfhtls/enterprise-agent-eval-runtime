"""SQLite WAL hash-chain ApprovalCheckpointStore for HITL tool mutations."""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import sqlite3
import uuid
from contextlib import closing
from enum import StrEnum
from pathlib import Path
from typing import cast

from pydantic import BaseModel, ConfigDict, Field

from eae_runtime.shield.path_shield import ClientPathShield

ScalarArg = str | int | float | bool
_GENESIS_HASH = "0" * 64


class ApprovalError(RuntimeError):
    """Raised on invalid approval transitions, unauthorized approvers, or replay."""


class ApprovalStatus(StrEnum):
    """Lifecycle states for a STATE_MUTATING human checkpoint."""

    PENDING = "PENDING"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    EXECUTED = "EXECUTED"


class PendingApprovalRequest(BaseModel):
    """Immutable snapshot of a checkpointed STATE_MUTATING request."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    action_id: str = Field(min_length=1)
    session_id: str = Field(min_length=1)
    tenant_id: str = Field(min_length=1)
    tool_name: str = Field(min_length=1)
    arguments: dict[str, ScalarArg]
    dry_run_diff: str
    payload_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    required_role: str = Field(min_length=1)
    status: ApprovalStatus
    prev_hash: str = Field(pattern=r"^[a-f0-9]{64}$")
    entry_hash: str = Field(pattern=r"^[a-f0-9]{64}$")
    approval_token: str | None = None
    decided_by_role: str | None = None
    idempotency_key: str | None = None


def _compute_entry_hash(
    prev_hash: str, action_id: str, payload_sha256: str, required_role: str, status: str
) -> str:
    canonical = f"{prev_hash}|{action_id}|{payload_sha256}|{required_role}|{status}"
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class ApprovalCheckpointStore:
    """SQLite WAL checkpoint store maintaining a tamper-evident SHA-256 event chain."""

    def __init__(
        self,
        path_shield: ClientPathShield | None = None,
        db_relative_path: str = "approvals.db",
        signing_secret: bytes | None = None,
    ) -> None:
        shield = path_shield if path_shield is not None else ClientPathShield()
        self.db_path: Path = shield.resolve_runtime_path(db_relative_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._secret = signing_secret if signing_secret is not None else secrets.token_bytes(32)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_schema(self) -> None:
        with closing(self._connect()) as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS approvals ("
                "action_id TEXT PRIMARY KEY, session_id TEXT NOT NULL, tenant_id TEXT NOT NULL, "
                "tool_name TEXT NOT NULL, arguments_json TEXT NOT NULL, dry_run_diff TEXT NOT NULL,"
                " payload_sha256 TEXT NOT NULL, required_role TEXT NOT NULL, status TEXT NOT NULL, "
                "prev_hash TEXT NOT NULL, entry_hash TEXT NOT NULL, approval_token TEXT, "
                "decided_by_role TEXT, idempotency_key TEXT)"
            )
            conn.execute(
                "CREATE TABLE IF NOT EXISTS approval_events ("
                "seq INTEGER PRIMARY KEY AUTOINCREMENT, action_id TEXT NOT NULL, "
                "payload_sha256 TEXT NOT NULL, required_role TEXT NOT NULL, status TEXT NOT NULL, "
                "prev_hash TEXT NOT NULL, entry_hash TEXT NOT NULL)"
            )
            conn.commit()

    def _tail_hash(self, conn: sqlite3.Connection) -> str:
        row = conn.execute(
            "SELECT entry_hash FROM approval_events ORDER BY seq DESC LIMIT 1"
        ).fetchone()
        return str(row["entry_hash"]) if row is not None else _GENESIS_HASH

    def _append_event(
        self,
        conn: sqlite3.Connection,
        action_id: str,
        payload_sha256: str,
        required_role: str,
        status: ApprovalStatus,
    ) -> tuple[str, str]:
        prev_hash = self._tail_hash(conn)
        entry_hash = _compute_entry_hash(
            prev_hash, action_id, payload_sha256, required_role, status.value
        )
        conn.execute(
            "INSERT INTO approval_events "
            "(action_id, payload_sha256, required_role, status, prev_hash, entry_hash) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (action_id, payload_sha256, required_role, status.value, prev_hash, entry_hash),
        )
        return prev_hash, entry_hash

    @staticmethod
    def _row_to_model(row: sqlite3.Row) -> PendingApprovalRequest:
        return PendingApprovalRequest(
            action_id=str(row["action_id"]),
            session_id=str(row["session_id"]),
            tenant_id=str(row["tenant_id"]),
            tool_name=str(row["tool_name"]),
            arguments=json.loads(str(row["arguments_json"])),
            dry_run_diff=str(row["dry_run_diff"]),
            payload_sha256=str(row["payload_sha256"]),
            required_role=str(row["required_role"]),
            status=ApprovalStatus(str(row["status"])),
            prev_hash=str(row["prev_hash"]),
            entry_hash=str(row["entry_hash"]),
            approval_token=str(row["approval_token"]) if row["approval_token"] else None,
            decided_by_role=str(row["decided_by_role"]) if row["decided_by_role"] else None,
            idempotency_key=str(row["idempotency_key"]) if row["idempotency_key"] else None,
        )

    @staticmethod
    def _fetch_row(conn: sqlite3.Connection, action_id: str) -> sqlite3.Row:
        row = conn.execute("SELECT * FROM approvals WHERE action_id = ?", (action_id,)).fetchone()
        if row is None:
            raise ApprovalError(f"Unknown action_id: {action_id}")
        return cast(sqlite3.Row, row)

    def get(self, action_id: str) -> PendingApprovalRequest:
        """Fetch an approval request by ID or raise ApprovalError."""
        with closing(self._connect()) as conn:
            return self._row_to_model(self._fetch_row(conn, action_id))

    def create_pending(
        self,
        session_id: str,
        tenant_id: str,
        tool_name: str,
        arguments: dict[str, ScalarArg],
        dry_run_diff: str,
        required_role: str,
    ) -> PendingApprovalRequest:
        """Create a PENDING HITL approval record and append to hash chain."""
        action_id = f"act-{uuid.uuid4().hex[:12]}"
        canonical_payload = json.dumps(
            {"tenant_id": tenant_id, "tool_name": tool_name, "arguments": arguments},
            sort_keys=True,
        )
        payload_sha256 = hashlib.sha256(canonical_payload.encode("utf-8")).hexdigest()
        args_json = json.dumps(arguments, sort_keys=True)

        with closing(self._connect()) as conn:
            prev_hash, entry_hash = self._append_event(
                conn, action_id, payload_sha256, required_role, ApprovalStatus.PENDING
            )
            conn.execute(
                "INSERT INTO approvals (action_id, session_id, tenant_id, tool_name, "
                "arguments_json, dry_run_diff, payload_sha256, required_role, status, "
                "prev_hash, entry_hash, approval_token, decided_by_role, idempotency_key) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL)",
                (
                    action_id, session_id, tenant_id, tool_name, args_json, dry_run_diff,
                    payload_sha256, required_role, ApprovalStatus.PENDING.value,
                    prev_hash, entry_hash,
                ),
            )
            conn.commit()
            return self._row_to_model(self._fetch_row(conn, action_id))

    def _mint_token(self, action_id: str, payload_sha256: str, required_role: str) -> str:
        msg = f"{action_id}|{payload_sha256}|{required_role}".encode()
        return hmac.new(self._secret, msg, hashlib.sha256).hexdigest()

    def _transition_pending(
        self,
        action_id: str,
        approver_role: str,
        target_status: ApprovalStatus,
        reason: str = "",
    ) -> PendingApprovalRequest:
        normalized_role = approver_role.strip().lower()
        with closing(self._connect()) as conn:
            current = self._row_to_model(self._fetch_row(conn, action_id))
            if current.status != ApprovalStatus.PENDING:
                raise ApprovalError(
                    f"Cannot transition action from status {current.status} to {target_status}"
                )
            if normalized_role != current.required_role.lower():
                raise ApprovalError(
                    f"Role '{approver_role}' lacks authority; requires '{current.required_role}'"
                )

            token = (
                self._mint_token(current.action_id, current.payload_sha256, current.required_role)
                if target_status == ApprovalStatus.APPROVED
                else None
            )
            diff_note = (
                f"{current.dry_run_diff} [REJECTED: {reason}]"
                if target_status == ApprovalStatus.REJECTED and reason
                else current.dry_run_diff
            )
            prev_hash, entry_hash = self._append_event(
                conn,
                current.action_id,
                current.payload_sha256,
                current.required_role,
                target_status,
            )
            conn.execute(
                "UPDATE approvals SET status = ?, dry_run_diff = ?, prev_hash = ?, "
                "entry_hash = ?, approval_token = ?, decided_by_role = ? WHERE action_id = ?",
                (
                    target_status.value, diff_note, prev_hash, entry_hash,
                    token, normalized_role, action_id,
                ),
            )
            conn.commit()
            return self._row_to_model(self._fetch_row(conn, action_id))

    def approve(self, action_id: str, approver_role: str) -> PendingApprovalRequest:
        """Approve a PENDING action if approver_role matches required_role."""
        return self._transition_pending(action_id, approver_role, ApprovalStatus.APPROVED)

    def reject(
        self, action_id: str, approver_role: str, reason: str = ""
    ) -> PendingApprovalRequest:
        """Reject a PENDING action if approver_role matches required_role."""
        return self._transition_pending(action_id, approver_role, ApprovalStatus.REJECTED, reason)

    def verify_approval_token(self, action_id: str, approval_token: str) -> bool:
        """Constant-time check that action_id is APPROVED and approval_token matches."""
        if not approval_token:
            return False
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT * FROM approvals WHERE action_id = ?", (action_id,)
            ).fetchone()
            if row is None:
                return False
            current = self._row_to_model(row)
            if current.status != ApprovalStatus.APPROVED or current.approval_token is None:
                return False
            return hmac.compare_digest(current.approval_token, approval_token)

    def mark_executed(
        self, action_id: str, approval_token: str, idempotency_key: str
    ) -> PendingApprovalRequest:
        """Verify token and transition APPROVED -> EXECUTED exactly once."""
        if not idempotency_key.strip():
            raise ApprovalError("idempotency_key must not be blank")
        with closing(self._connect()) as conn:
            current = self._row_to_model(self._fetch_row(conn, action_id))
            if current.status == ApprovalStatus.EXECUTED:
                raise ApprovalError(f"Action {action_id} has already been executed")
            if current.status != ApprovalStatus.APPROVED or current.approval_token is None:
                raise ApprovalError(f"Action {action_id} is not approved (status={current.status})")
            if not hmac.compare_digest(current.approval_token, approval_token):
                raise ApprovalError("Invalid approval_token")

            prev_hash, entry_hash = self._append_event(
                conn, current.action_id, current.payload_sha256,
                current.required_role, ApprovalStatus.EXECUTED,
            )
            conn.execute(
                "UPDATE approvals SET status = ?, prev_hash = ?, entry_hash = ?, "
                "idempotency_key = ? WHERE action_id = ?",
                (ApprovalStatus.EXECUTED.value, prev_hash, entry_hash, idempotency_key, action_id),
            )
            conn.commit()
            return self._row_to_model(self._fetch_row(conn, action_id))

    def verify_chain(self) -> bool:
        """Recompute and verify the entire SHA-256 hash chain in approval_events."""
        with closing(self._connect()) as conn:
            rows = conn.execute("SELECT * FROM approval_events ORDER BY seq ASC").fetchall()
        expected_prev = _GENESIS_HASH
        for row in rows:
            if str(row["prev_hash"]) != expected_prev:
                return False
            expected_entry = _compute_entry_hash(
                expected_prev,
                str(row["action_id"]),
                str(row["payload_sha256"]),
                str(row["required_role"]),
                str(row["status"]),
            )
            if str(row["entry_hash"]) != expected_entry:
                return False
            expected_prev = expected_entry
        return True
