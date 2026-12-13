"""FastAPI `/api/v1/*` REST API wrapping EnterpriseAgentRuntime."""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from eae_runtime.evals import AgentSpec
from eae_runtime.runtime import ApprovalError
from eae_runtime.sdk import EnterpriseAgentRuntime

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8110


class IndexRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    seed: int = 42


class RagQueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=1)
    tenant_id: str = Field(min_length=1)
    roles: list[str]
    top_k: int = Field(default=5, ge=1, le=25)


class SessionTurnRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    session_id: str = Field(min_length=1)
    user_message: str = Field(min_length=1)
    tenant_id: str = Field(min_length=1)
    roles: list[str]
    max_steps: int = Field(default=8, ge=1, le=32)


class ApproveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    approver_role: str = Field(min_length=1)


class RejectRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    approver_role: str = Field(min_length=1)
    reason: str = ""


class ResumeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    approval_token: str = Field(min_length=1)
    idempotency_key: str = Field(min_length=1)


class EvalABRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    baseline: AgentSpec | None = None
    candidate: AgentSpec | None = None
    seed: int = 42
    n_resamples: int = Field(default=1000, ge=50, le=5000)


def create_app(runtime: EnterpriseAgentRuntime | None = None) -> FastAPI:
    """Create FastAPI application bound to an EnterpriseAgentRuntime instance."""
    rt = runtime if runtime is not None else EnterpriseAgentRuntime()
    api = FastAPI(title="Enterprise Agent Eval Runtime API", version="0.1.0")

    @api.exception_handler(ApprovalError)
    async def _handle_approval_error(_request: Request, exc: ApprovalError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @api.get("/api/v1/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": "0.1.0"}

    @api.post("/api/v1/index")
    def index_corpus(req: IndexRequest) -> dict[str, int]:
        return {"indexed_chunks": rt.index_corpus(seed=req.seed), "seed": req.seed}

    @api.post("/api/v1/rag/query")
    def query_rag(req: RagQueryRequest) -> dict[str, object]:
        res = rt.query_rag(
            query=req.query, tenant_id=req.tenant_id, roles=req.roles, top_k=req.top_k
        )
        return res.model_dump(mode="json")

    @api.post("/api/v1/sessions/turn")
    def run_turn(req: SessionTurnRequest) -> dict[str, object]:
        res = rt.run_turn(
            session_id=req.session_id,
            user_message=req.user_message,
            tenant_id=req.tenant_id,
            roles=req.roles,
            max_steps=req.max_steps,
        )
        return res.model_dump(mode="json")

    @api.post("/api/v1/approvals/{action_id}/approve")
    def approve(action_id: str, req: ApproveRequest) -> dict[str, object]:
        return rt.approve_action(action_id=action_id, approver_role=req.approver_role).model_dump(
            mode="json"
        )

    @api.post("/api/v1/approvals/{action_id}/reject")
    def reject(action_id: str, req: RejectRequest) -> dict[str, object]:
        return rt.reject_action(
            action_id=action_id, approver_role=req.approver_role, reason=req.reason
        ).model_dump(mode="json")

    @api.post("/api/v1/approvals/{action_id}/resume")
    def resume(action_id: str, req: ResumeRequest) -> dict[str, object]:
        return rt.resume_action(
            action_id=action_id,
            approval_token=req.approval_token,
            idempotency_key=req.idempotency_key,
        ).model_dump(mode="json")

    @api.post("/api/v1/evals/ab")
    def eval_ab(req: EvalABRequest) -> dict[str, object]:
        report = rt.eval_ab(
            baseline=req.baseline,
            candidate=req.candidate,
            seed=req.seed,
            n_resamples=req.n_resamples,
        )
        return report.model_dump(mode="json")

    @api.get("/api/v1/evals/summary")
    def eval_summary(seed: int = 42) -> dict[str, object]:
        return rt.eval_core_summary(seed=seed)

    return api
