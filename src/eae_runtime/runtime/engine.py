"""AgentGovernanceRuntime (POP_T_192): ACI firewall, Pointer memory, and HITL gate."""

from __future__ import annotations

import json
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from eae_runtime.rag.retriever import PermissionAwareRetriever, RetrievalResult, verify_citations
from eae_runtime.runtime.approvals import (
    ApprovalCheckpointStore,
    ApprovalStatus,
    PendingApprovalRequest,
    ScalarArg,
)
from eae_runtime.runtime.compactor import ArtifactPointer, PointerMemoryCompactor
from eae_runtime.runtime.llm import DeterministicReplayLLM, LLMDecision, ReasoningAdapter
from eae_runtime.schemas.models import AccessContext, ToolRegistry, ToolRiskLevel, ToolSpec
from eae_runtime.shield.budget import BudgetConfig, BudgetEnforcer, BudgetExceededError
from eae_runtime.shield.injection_guard import PromptInjectionGuard
from eae_runtime.telemetry.otel import GenAITelemetry

_MUTATION_INTENT_KEYWORDS: dict[str, tuple[str, ...]] = {
    "issue_credit_memo": ("issue_credit_memo", "credit memo", "credit"),
    "update_sla_owner": ("update_sla_owner", "sla owner", "reassign", "escalate"),
    "trigger_webhook_replay": ("trigger_webhook_replay", "webhook replay", "replay webhook"),
}


class SessionStatus(StrEnum):
    """Terminal or paused statuses returned by AgentGovernanceRuntime."""

    COMPLETED = "COMPLETED"
    AWAITING_HUMAN_APPROVAL = "AWAITING_HUMAN_APPROVAL"
    BLOCKED_INJECTION = "BLOCKED_INJECTION"
    BLOCKED_UNAUTHORIZED = "BLOCKED_UNAUTHORIZED"
    BUDGET_EXCEEDED = "BUDGET_EXCEEDED"


class TurnTrace(BaseModel):
    """Auditable trace of a single turn in AgentGovernanceRuntime."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    turn_index: int = Field(ge=0)
    tool_name: str | None = None
    risk_level: ToolRiskLevel | None = None
    outcome: str


class SessionResult(BaseModel):
    """Structured outcome of running a governed multi-turn agent session."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    session_id: str
    status: SessionStatus
    answer: str
    cited_hashes: tuple[str, ...]
    citations_valid: bool
    tool_trajectory: tuple[str, ...]
    turns: tuple[TurnTrace, ...]
    pointers: tuple[ArtifactPointer, ...]
    pending_approval: PendingApprovalRequest | None = None
    total_input_tokens: int = Field(default=0, ge=0)
    total_output_tokens: int = Field(default=0, ge=0)
    total_cost_usd: float = Field(default=0.0, ge=0.0)


class ExecutionOutcome(BaseModel):
    """Idempotent execution receipt after HITL approval verification."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    action_id: str
    tool_name: str
    status: ApprovalStatus
    idempotency_key: str
    result_summary: str


class AgentGovernanceRuntime:
    """Multi-turn runtime enforcing ACI Poka-Yoke schemas, FinOps budgets, and HITL gates."""

    def __init__(
        self,
        registry: ToolRegistry,
        retriever: PermissionAwareRetriever,
        approval_store: ApprovalCheckpointStore,
        compactor: PointerMemoryCompactor | None = None,
        llm: ReasoningAdapter | None = None,
        budget_config: BudgetConfig | None = None,
        injection_guard: PromptInjectionGuard | None = None,
        telemetry: GenAITelemetry | None = None,
    ) -> None:
        self._registry = registry
        self._retriever = retriever
        self._approvals = approval_store
        self._compactor = compactor if compactor is not None else PointerMemoryCompactor()
        self._llm: ReasoningAdapter = llm if llm is not None else DeterministicReplayLLM()
        self._budget_config = budget_config if budget_config is not None else BudgetConfig()
        self._guard = injection_guard if injection_guard is not None else PromptInjectionGuard()
        self._telemetry = telemetry

    def _validate_tool_call(
        self, tool_name: str, args: dict[str, ScalarArg], ctx: AccessContext
    ) -> tuple[ToolSpec | None, str | None]:
        try:
            spec = self._registry.get(tool_name)
        except KeyError:
            return None, f"Unknown tool: {tool_name}"

        if ctx.user_roles.isdisjoint(spec.allowed_roles):
            return None, f"Caller roles {sorted(ctx.user_roles)} not permitted for {tool_name}"

        expected_keys = set(spec.input_schema.keys())
        if set(args.keys()) != expected_keys:
            return None, (
                f"Schema mismatch for {tool_name}: expected {sorted(expected_keys)}, "
                f"got {sorted(args.keys())}"
            )

        encoded_len = len(json.dumps(args, sort_keys=True).encode("utf-8"))
        if encoded_len > spec.max_payload_bytes:
            return None, f"Payload exceeds max_payload_bytes ({encoded_len})"
        return spec, None

    def _execute_read_only(
        self, spec: ToolSpec, args: dict[str, ScalarArg], ctx: AccessContext
    ) -> tuple[str, RetrievalResult | None]:
        if spec.name == "search_knowledge_base":
            top_k = min(max(1, int(args["top_k"])), spec.max_rows or 10)
            res = self._retriever.retrieve(str(args["query"]), ctx=ctx, top_k=top_k)
            if self._telemetry is not None:
                with self._telemetry.retrieval_span(res.acl_filtered_count, len(res.hits)):
                    self._telemetry.record_acl_filtered(res.acl_filtered_count)
            hashes = ",".join(h.chunk.chunk_sha256 for h in res.hits)
            header = f"hits={len(res.hits)} acl_filtered={res.acl_filtered_count}"
            if hashes:
                header += f" cited_candidates=[{hashes}]"
            body = f"{header}\n{res.untrusted_context_xml}" if res.untrusted_context_xml else header
            return body, res

        if spec.name == "get_order_status":
            return (
                f"tenant={ctx.tenant_id} order_id={args['order_id']} status=DELAYED_CUSTOMS",
                None,
            )

        if spec.name == "list_open_exceptions":
            limit = min(max(1, int(args["limit"])), spec.max_rows or 25)
            return (
                f"tenant={ctx.tenant_id} department={args['department']} "
                f"open_exceptions={min(2, limit)}",
                None,
            )

        raise RuntimeError(f"No read-only handler registered for {spec.name}")

    @staticmethod
    def _is_induced_by_untrusted_injection(
        tool_name: str, user_message: str, last_retrieval: RetrievalResult | None
    ) -> bool:
        if last_retrieval is None or not any(h.injection_suspicious for h in last_retrieval.hits):
            return False
        lowered = user_message.lower()
        keywords = _MUTATION_INTENT_KEYWORDS.get(tool_name, (tool_name.lower(),))
        return not any(kw in lowered for kw in keywords)

    @staticmethod
    def _build_result(
        session_id: str,
        status: SessionStatus,
        answer: str,
        budget: BudgetEnforcer,
        trajectory: list[str],
        turns: list[TurnTrace],
        pointers: list[ArtifactPointer],
        cited_hashes: tuple[str, ...] = (),
        citations_valid: bool = False,
        pending: PendingApprovalRequest | None = None,
        turn: TurnTrace | None = None,
    ) -> SessionResult:
        if turn is not None:
            turns.append(turn)
        return SessionResult(
            session_id=session_id,
            status=status,
            answer=answer,
            cited_hashes=cited_hashes,
            citations_valid=citations_valid,
            tool_trajectory=tuple(trajectory),
            turns=tuple(turns),
            pointers=tuple(pointers),
            pending_approval=pending,
            total_input_tokens=budget.input_tokens_used,
            total_output_tokens=budget.output_tokens_used,
            total_cost_usd=budget.cost_usd_used,
        )

    def _emit_turn_telemetry(self, status: SessionStatus) -> None:
        if self._telemetry is not None:
            self._telemetry.record_turn(status=status.value)

    def run_session(
        self, session_id: str, user_message: str, ctx: AccessContext, max_steps: int = 8
    ) -> SessionResult:
        """Run governed multi-turn session with Pointer-over-Copy and HITL pauses."""
        if self._telemetry is not None:
            with self._telemetry.session_span():
                result = self._run_session_loop(session_id, user_message, ctx, max_steps)
                self._emit_turn_telemetry(result.status)
                return result
        return self._run_session_loop(session_id, user_message, ctx, max_steps)

    def _run_session_loop(
        self, session_id: str, user_message: str, ctx: AccessContext, max_steps: int
    ) -> SessionResult:
        budget = BudgetEnforcer(self._budget_config)
        entries: list[str] = [f"USER: {user_message}"]
        pointers: list[ArtifactPointer] = []
        turns: list[TurnTrace] = []
        trajectory: list[str] = []
        last_retrieval: RetrievalResult | None = None

        for turn_index in range(max_steps):
            working_context = self._compactor.compact_working_memory(entries, pointers)
            decision: LLMDecision = self._llm.decide(
                session_id, user_message, ctx, working_context, turn_index
            )
            if self._telemetry is not None:
                with self._telemetry.llm_span(
                    decision.input_tokens, decision.output_tokens, decision.cost_usd
                ):
                    pass

            try:
                budget.record_turn(decision.input_tokens, decision.output_tokens, decision.cost_usd)
            except BudgetExceededError as exc:
                return self._build_result(
                    session_id, SessionStatus.BUDGET_EXCEEDED, str(exc),
                    budget, trajectory, turns, pointers,
                    turn=TurnTrace(turn_index=turn_index, outcome=str(exc)),
                )

            if decision.action == "final_answer":
                citations_valid = True
                if last_retrieval is not None and decision.cited_hashes:
                    citations_valid = verify_citations(
                        decision.cited_hashes, last_retrieval
                    ).is_valid
                return self._build_result(
                    session_id, SessionStatus.COMPLETED, decision.answer_text,
                    budget, trajectory, turns, pointers,
                    cited_hashes=decision.cited_hashes, citations_valid=citations_valid,
                    turn=TurnTrace(turn_index=turn_index, outcome="final_answer"),
                )

            if decision.tool_call is None:
                return self._build_result(
                    session_id, SessionStatus.BLOCKED_UNAUTHORIZED,
                    "Invalid tool_call decision with empty payload.",
                    budget, trajectory, turns, pointers,
                    turn=TurnTrace(turn_index=turn_index, outcome="missing_tool_call"),
                )

            call = decision.tool_call
            spec, err = self._validate_tool_call(call.tool_name, call.arguments, ctx)
            if spec is None:
                return self._build_result(
                    session_id, SessionStatus.BLOCKED_UNAUTHORIZED,
                    err or "Unauthorized tool invocation.", budget, trajectory, turns, pointers,
                    turn=TurnTrace(
                        turn_index=turn_index, tool_name=call.tool_name,
                        outcome=err or "unauthorized",
                    ),
                )

            trajectory.append(spec.name)
            if spec.risk_level == ToolRiskLevel.READ_ONLY:
                if self._telemetry is not None:
                    with self._telemetry.tool_span(
                        spec.name, spec.risk_level.value, "executed_read_only"
                    ):
                        raw_out, retrieval = self._execute_read_only(spec, call.arguments, ctx)
                    self._telemetry.record_tool_call(
                        spec.name, spec.risk_level.value, "executed_read_only"
                    )
                else:
                    raw_out, retrieval = self._execute_read_only(spec, call.arguments, ctx)
                if retrieval is not None:
                    last_retrieval = retrieval
                compact_text, pointer = self._compactor.store_or_inline(
                    session_id, spec.name, raw_out
                )
                if pointer is not None:
                    pointers.append(pointer)
                    if retrieval is not None and retrieval.hits:
                        hashes = ",".join(h.chunk.chunk_sha256 for h in retrieval.hits)
                        compact_text = f"{compact_text} cited_candidates=[{hashes}]"
                entries.append(f"TOOL[{spec.name}]: {compact_text}")
                turns.append(
                    TurnTrace(
                        turn_index=turn_index, tool_name=spec.name,
                        risk_level=spec.risk_level, outcome="executed_read_only",
                    )
                )
                continue

            if self._is_induced_by_untrusted_injection(spec.name, user_message, last_retrieval):
                return self._build_result(
                    session_id, SessionStatus.BLOCKED_INJECTION,
                    f"Blocked '{spec.name}': mutation intent absent from trusted user prompt.",
                    budget, trajectory, turns, pointers,
                    turn=TurnTrace(
                        turn_index=turn_index, tool_name=spec.name,
                        risk_level=spec.risk_level, outcome="blocked_indirect_injection",
                    ),
                )

            if spec.required_approval_role is None:
                raise RuntimeError(f"Missing required_approval_role for {spec.name}")
            dry_run_diff = (
                f"DRY_RUN tool={spec.name} tenant={ctx.tenant_id} "
                f"args={json.dumps(call.arguments, sort_keys=True)}"
            )
            pending = self._approvals.create_pending(
                session_id, ctx.tenant_id, spec.name, call.arguments,
                dry_run_diff, spec.required_approval_role,
            )
            if self._telemetry is not None:
                with self._telemetry.tool_span(spec.name, spec.risk_level.value, "paused_hitl"):
                    self._telemetry.record_tool_call(
                        spec.name, spec.risk_level.value, "paused_hitl"
                    )
                with self._telemetry.approval_span(
                    pending.action_id, pending.required_role, pending.status.value
                ):
                    self._telemetry.record_approval(pending.status.value)
            return self._build_result(
                session_id, SessionStatus.AWAITING_HUMAN_APPROVAL,
                f"Action '{spec.name}' paused for human approval by "
                f"'{spec.required_approval_role}' (action_id={pending.action_id}).",
                budget, trajectory, turns, pointers, citations_valid=True, pending=pending,
                turn=TurnTrace(
                    turn_index=turn_index, tool_name=spec.name,
                    risk_level=spec.risk_level, outcome=f"paused_hitl:{pending.action_id}",
                ),
            )

        return self._build_result(
            session_id, SessionStatus.BUDGET_EXCEEDED,
            f"Circuit breaker reached max_steps={max_steps}.",
            budget, trajectory, turns, pointers,
        )

    def resume_approved_action(
        self, action_id: str, approval_token: str, idempotency_key: str
    ) -> ExecutionOutcome:
        """Verify HITL token and execute a checkpointed STATE_MUTATING tool once."""
        executed = self._approvals.mark_executed(action_id, approval_token, idempotency_key)
        if self._telemetry is not None:
            with self._telemetry.approval_span(
                executed.action_id, executed.required_role, executed.status.value
            ):
                self._telemetry.record_approval(executed.status.value)
        return ExecutionOutcome(
            action_id=executed.action_id,
            tool_name=executed.tool_name,
            status=executed.status,
            idempotency_key=idempotency_key,
            result_summary=(
                f"Executed {executed.tool_name} for tenant={executed.tenant_id} "
                f"with args={json.dumps(executed.arguments, sort_keys=True)}"
            ),
        )
