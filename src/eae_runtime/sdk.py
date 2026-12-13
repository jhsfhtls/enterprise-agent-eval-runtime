"""Canonical Python SDK facade for Enterprise Agent Eval Runtime."""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path

from eae_runtime.evals import (
    AgentSpec,
    EvalSuite,
    ShadowEvalComparator,
    ShadowEvalReport,
    export_core_eval_payload,
)
from eae_runtime.rag import PermissionAwareRetriever, RetrievalResult
from eae_runtime.runtime import (
    AgentGovernanceRuntime,
    ApprovalCheckpointStore,
    ExecutionOutcome,
    PendingApprovalRequest,
    PointerMemoryCompactor,
    SessionResult,
)
from eae_runtime.schemas.models import AccessContext, ToolRegistry
from eae_runtime.shield import ClientPathShield
from eae_runtime.telemetry import GenAITelemetry

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_INDEX_REL = "indexes/hybrid_index.json"


class EnterpriseAgentRuntime:
    """Unified SDK facade backing CLI, FastAPI REST API, and MCP server."""

    def __init__(
        self,
        runtime_root: Path | None = None,
        catalog_dir: Path | None = None,
        seed: int = 42,
        enable_telemetry: bool = True,
    ) -> None:
        self.seed = seed
        self.catalog_dir = catalog_dir if catalog_dir is not None else (_REPO_ROOT / "catalog")
        self.path_shield = ClientPathShield(runtime_root=runtime_root)
        self.registry = ToolRegistry.from_yaml(self.catalog_dir / "tool_registry.yaml")
        self.eval_suite = EvalSuite.from_yaml(self.catalog_dir / "eval_suites.yaml")
        self.approvals = ApprovalCheckpointStore(path_shield=self.path_shield)
        self.compactor = PointerMemoryCompactor(path_shield=self.path_shield)
        self.telemetry: GenAITelemetry | None = (
            GenAITelemetry(in_memory=True) if enable_telemetry else None
        )

        index_file = self.path_shield.resolve_runtime_path(_DEFAULT_INDEX_REL)
        if index_file.exists():
            self.retriever = PermissionAwareRetriever.load_index(
                _DEFAULT_INDEX_REL, path_shield=self.path_shield
            )
            self._indexed = True
        else:
            self.retriever = PermissionAwareRetriever(path_shield=self.path_shield)
            self._indexed = False

        self._runtime = AgentGovernanceRuntime(
            registry=self.registry,
            retriever=self.retriever,
            approval_store=self.approvals,
            compactor=self.compactor,
            telemetry=self.telemetry,
        )

    def index_corpus(self, seed: int | None = None) -> int:
        """Generate and index synthetic multi-tenant corpus under runtime_root."""
        chosen_seed = seed if seed is not None else self.seed
        if str(_REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(_REPO_ROOT))
        from scripts.generate_enterprise_corpus import generate_corpus

        chunks = generate_corpus(seed=chosen_seed)
        self.retriever.index_chunks(chunks)
        self.retriever.save_index(_DEFAULT_INDEX_REL, repo_root=_REPO_ROOT)
        self._indexed = True
        return len(chunks)

    def _ensure_indexed(self, seed: int | None = None) -> None:
        if not self._indexed:
            self.index_corpus(seed=seed)

    def query_rag(
        self,
        query: str,
        tenant_id: str,
        roles: Sequence[str],
        top_k: int = 5,
    ) -> RetrievalResult:
        """Run Pre-Retrieval ACL Hybrid RAG search."""
        self._ensure_indexed()
        ctx = AccessContext(tenant_id=tenant_id, user_roles=frozenset(roles))
        return self.retriever.retrieve(query=query, ctx=ctx, top_k=top_k)

    def run_turn(
        self,
        session_id: str,
        user_message: str,
        tenant_id: str,
        roles: Sequence[str],
        max_steps: int = 8,
    ) -> SessionResult:
        """Execute a governed multi-turn session with HITL pause support."""
        self._ensure_indexed()
        ctx = AccessContext(tenant_id=tenant_id, user_roles=frozenset(roles))
        return self._runtime.run_session(
            session_id=session_id, user_message=user_message, ctx=ctx, max_steps=max_steps
        )

    def approve_action(self, action_id: str, approver_role: str) -> PendingApprovalRequest:
        """Approve a checkpointed STATE_MUTATING action."""
        return self.approvals.approve(action_id=action_id, approver_role=approver_role)

    def reject_action(
        self, action_id: str, approver_role: str, reason: str = ""
    ) -> PendingApprovalRequest:
        """Reject a checkpointed STATE_MUTATING action."""
        return self.approvals.reject(
            action_id=action_id, approver_role=approver_role, reason=reason
        )

    def resume_action(
        self, action_id: str, approval_token: str, idempotency_key: str
    ) -> ExecutionOutcome:
        """Resume and execute an approved STATE_MUTATING action idempotently."""
        return self._runtime.resume_approved_action(
            action_id=action_id, approval_token=approval_token, idempotency_key=idempotency_key
        )

    def eval_ab(
        self,
        baseline: AgentSpec | None = None,
        candidate: AgentSpec | None = None,
        seed: int = 42,
        n_resamples: int = 1000,
    ) -> ShadowEvalReport:
        """Run Paired Bootstrap 95% CI Shadow A/B evaluation across 45 scenarios."""
        self._ensure_indexed(seed=seed)
        base_spec = baseline if baseline is not None else AgentSpec(name="baseline-v1")
        cand_spec = candidate if candidate is not None else AgentSpec(name="candidate-v1")
        comparator = ShadowEvalComparator(
            registry=self.registry, retriever=self.retriever, path_shield=self.path_shield
        )
        return comparator.compare(
            suite=self.eval_suite,
            baseline=base_spec,
            candidate=cand_spec,
            n_resamples=n_resamples,
            seed=seed,
        )

    def eval_core_summary(self, seed: int = 42) -> dict[str, object]:
        """Run offline Shadow A/B suite and return ../core/scripts/evals/engine.py payload."""
        report = self.eval_ab(seed=seed)
        return export_core_eval_payload(report)
