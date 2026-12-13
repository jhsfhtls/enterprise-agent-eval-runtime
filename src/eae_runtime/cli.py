"""Typer CLI (`eae`) exposing indexing, ACL RAG, governed turns, HITL, evals, and REST API."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer
import uvicorn

from eae_runtime.api.app import DEFAULT_HOST, DEFAULT_PORT, create_app
from eae_runtime.evals import AgentSpec
from eae_runtime.sdk import EnterpriseAgentRuntime

app = typer.Typer(name="eae", help="Enterprise Agent Eval Runtime CLI.", no_args_is_help=True)
RuntimeRootOpt = Annotated[
    Path | None, typer.Option(help="Override ~/.eae-runtime directory.")
]


def _runtime(runtime_root: Path | None) -> EnterpriseAgentRuntime:
    return EnterpriseAgentRuntime(runtime_root=runtime_root)


def _parse_roles(roles: str) -> list[str]:
    return [r.strip() for r in roles.split(",") if r.strip()]


@app.command("index")
def cmd_index(
    seed: Annotated[int, typer.Option(help="Deterministic corpus seed.")] = 42,
    runtime_root: RuntimeRootOpt = None,
) -> None:
    """Generate and persist the multi-tenant ACL corpus index."""
    rt = _runtime(runtime_root)
    count = rt.index_corpus(seed=seed)
    typer.echo(json.dumps({"indexed_chunks": count, "seed": seed}))


@app.command("query-rag")
def cmd_query_rag(
    query: Annotated[str, typer.Option(help="Search query.")],
    tenant_id: Annotated[str, typer.Option(help="Tenant identifier.")],
    roles: Annotated[str, typer.Option(help="Comma-separated caller roles.")],
    top_k: Annotated[int, typer.Option(help="Maximum hits to return.")] = 5,
    runtime_root: RuntimeRootOpt = None,
) -> None:
    """Query Pre-Retrieval ACL Hybrid RAG."""
    rt = _runtime(runtime_root)
    res = rt.query_rag(query=query, tenant_id=tenant_id, roles=_parse_roles(roles), top_k=top_k)
    typer.echo(res.model_dump_json())


@app.command("run-turn")
def cmd_run_turn(
    session_id: Annotated[str, typer.Option(help="Session identifier.")],
    message: Annotated[str, typer.Option(help="User prompt message.")],
    tenant_id: Annotated[str, typer.Option(help="Tenant identifier.")],
    roles: Annotated[str, typer.Option(help="Comma-separated caller roles.")],
    max_steps: Annotated[int, typer.Option(help="Circuit breaker max steps.")] = 8,
    runtime_root: RuntimeRootOpt = None,
) -> None:
    """Run a governed multi-turn agent session."""
    rt = _runtime(runtime_root)
    res = rt.run_turn(
        session_id=session_id,
        user_message=message,
        tenant_id=tenant_id,
        roles=_parse_roles(roles),
        max_steps=max_steps,
    )
    typer.echo(res.model_dump_json())


@app.command("approve")
def cmd_approve(
    action_id: Annotated[str, typer.Argument(help="Pending action ID.")],
    role: Annotated[str, typer.Option(help="Approver role.")],
    runtime_root: RuntimeRootOpt = None,
) -> None:
    """Approve a pending STATE_MUTATING action."""
    rt = _runtime(runtime_root)
    req = rt.approve_action(action_id=action_id, approver_role=role)
    typer.echo(req.model_dump_json())


@app.command("reject")
def cmd_reject(
    action_id: Annotated[str, typer.Argument(help="Pending action ID.")],
    role: Annotated[str, typer.Option(help="Approver role.")],
    reason: Annotated[str, typer.Option(help="Optional rejection reason.")] = "",
    runtime_root: RuntimeRootOpt = None,
) -> None:
    """Reject a pending STATE_MUTATING action."""
    rt = _runtime(runtime_root)
    req = rt.reject_action(action_id=action_id, approver_role=role, reason=reason)
    typer.echo(req.model_dump_json())


@app.command("eval-ab")
def cmd_eval_ab(
    baseline_name: Annotated[str, typer.Option(help="Baseline spec name.")] = "baseline-v1",
    candidate_name: Annotated[str, typer.Option(help="Candidate spec name.")] = "candidate-v1",
    seed: Annotated[int, typer.Option(help="Bootstrap seed.")] = 42,
    n_resamples: Annotated[int, typer.Option(help="Paired bootstrap resamples.")] = 1000,
    runtime_root: RuntimeRootOpt = None,
) -> None:
    """Execute Paired Bootstrap 95% CI Shadow A/B evaluation."""
    rt = _runtime(runtime_root)
    report = rt.eval_ab(
        baseline=AgentSpec(name=baseline_name),
        candidate=AgentSpec(name=candidate_name),
        seed=seed,
        n_resamples=n_resamples,
    )
    typer.echo(report.model_dump_json())


@app.command("eval")
def cmd_eval(
    seed: Annotated[int, typer.Option(help="Evaluation seed.")] = 42,
    runtime_root: RuntimeRootOpt = None,
) -> None:
    """Run offline evaluation summary compatible with ../core/scripts/evals/engine.py."""
    rt = _runtime(runtime_root)
    typer.echo(json.dumps(rt.eval_core_summary(seed=seed)))


@app.command("serve")
def cmd_serve(
    host: Annotated[str, typer.Option(help="Bind host (default 127.0.0.1).")] = DEFAULT_HOST,
    port: Annotated[int, typer.Option(help="Bind port (default 8110).")] = DEFAULT_PORT,
    runtime_root: RuntimeRootOpt = None,
) -> None:
    """Start the FastAPI REST server."""
    fastapi_app = create_app(_runtime(runtime_root))
    uvicorn.run(fastapi_app, host=host, port=port)
