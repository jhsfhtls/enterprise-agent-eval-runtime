"""End-to-end 4-interface parity tests: Python SDK == CLI == FastAPI == MCP."""

from __future__ import annotations

import json
import re
from pathlib import Path

from fastapi.testclient import TestClient
from typer.testing import CliRunner

from eae_runtime import EnterpriseAgentRuntime
from eae_runtime.api import DEFAULT_HOST, DEFAULT_PORT, create_app
from eae_runtime.cli import app as cli_app
from eae_runtime.mcp import EAEStdioMCPServer


def _unwrap_mcp_json(wrapped_text: str) -> dict[str, object]:
    match = re.search(r"<untrusted_data[^>]*>\n(.*)\n</untrusted_data>", wrapped_text, re.DOTALL)
    assert match is not None
    return dict(json.loads(match.group(1)))


def test_four_interface_parity_rag_and_eval_ab(tmp_path: Path) -> None:
    runtime_root = tmp_path / ".eae-runtime"
    sdk = EnterpriseAgentRuntime(runtime_root=runtime_root)
    assert sdk.index_corpus(seed=42) == 26

    query = "Cold-Chain Warehouse SLA priority-1"
    sdk_rag = sdk.query_rag(query=query, tenant_id="tenant_alpha", roles=["ops_analyst"], top_k=3)
    sdk_eval = sdk.eval_ab(seed=42, n_resamples=200)

    # 1. Typer CLI parity
    runner = CliRunner()
    cli_rag_res = runner.invoke(
        cli_app,
        [
            "query-rag",
            "--query",
            query,
            "--tenant-id",
            "tenant_alpha",
            "--roles",
            "ops_analyst",
            "--top-k",
            "3",
            "--runtime-root",
            str(runtime_root),
        ],
    )
    assert cli_rag_res.exit_code == 0
    cli_rag = json.loads(cli_rag_res.stdout)

    cli_eval_res = runner.invoke(
        cli_app,
        ["eval-ab", "--n-resamples", "200", "--runtime-root", str(runtime_root)],
    )
    assert cli_eval_res.exit_code == 0
    cli_eval = json.loads(cli_eval_res.stdout)

    # 2. FastAPI REST parity (127.0.0.1:8110)
    assert DEFAULT_HOST == "127.0.0.1"
    assert DEFAULT_PORT == 8110
    client = TestClient(create_app(sdk))
    assert client.get("/api/v1/health").json()["status"] == "ok"

    rest_rag = client.post(
        "/api/v1/rag/query",
        json={"query": query, "tenant_id": "tenant_alpha", "roles": ["ops_analyst"], "top_k": 3},
    ).json()
    rest_eval = client.post("/api/v1/evals/ab", json={"seed": 42, "n_resamples": 200}).json()

    # 3. MCP stdio parity (<untrusted_data>)
    mcp = EAEStdioMCPServer(runtime=sdk)
    assert mcp.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize"})["result"]
    tools_resp = mcp.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert [t["name"] for t in tools_resp["result"]["tools"]] == [
        "rag_search_acl",
        "eval_ab_report",
    ]

    mcp_rag_resp = mcp.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "rag_search_acl",
                "arguments": {
                    "query": query,
                    "tenant_id": "tenant_alpha",
                    "roles": ["ops_analyst"],
                    "top_k": 3,
                },
            },
        }
    )
    mcp_rag_text = mcp_rag_resp["result"]["content"][0]["text"]
    assert mcp_rag_text.startswith('<untrusted_data tool="rag_search_acl">')
    mcp_rag = _unwrap_mcp_json(mcp_rag_text)

    mcp_eval_resp = mcp.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "eval_ab_report", "arguments": {"seed": 42}},
        }
    )
    mcp_eval = _unwrap_mcp_json(mcp_eval_resp["result"]["content"][0]["text"])

    sdk_hit_ids = [h.chunk.chunk_id for h in sdk_rag.hits]
    assert [h["chunk"]["chunk_id"] for h in cli_rag["hits"]] == sdk_hit_ids
    assert [h["chunk"]["chunk_id"] for h in rest_rag["hits"]] == sdk_hit_ids
    mcp_hits = mcp_rag["hits"]
    assert isinstance(mcp_hits, list)
    assert [h["chunk"]["chunk_id"] for h in mcp_hits] == sdk_hit_ids

    assert cli_rag["acl_filtered_count"] == sdk_rag.acl_filtered_count
    assert rest_rag["acl_filtered_count"] == sdk_rag.acl_filtered_count
    assert mcp_rag["acl_filtered_count"] == sdk_rag.acl_filtered_count

    assert sdk_eval.verdict.value == "PROMOTE_CANDIDATE"
    assert cli_eval["verdict"] == "PROMOTE_CANDIDATE"
    assert rest_eval["verdict"] == "PROMOTE_CANDIDATE"
    assert mcp_eval["verdict"] == "PROMOTE_CANDIDATE"


def test_cli_and_rest_lifecycle_endpoints_and_error_handling(tmp_path: Path) -> None:
    runtime_root = tmp_path / ".eae-runtime"
    runner = CliRunner()

    assert runner.invoke(
        cli_app, ["index", "--seed", "42", "--runtime-root", str(runtime_root)]
    ).exit_code == 0
    turn_res = runner.invoke(
        cli_app,
        [
            "run-turn",
            "--session-id",
            "cli-s1",
            "--message",
            "Cold-Chain Warehouse SLA",
            "--tenant-id",
            "tenant_alpha",
            "--roles",
            "ops_analyst",
            "--runtime-root",
            str(runtime_root),
        ],
    )
    assert turn_res.exit_code == 0
    assert json.loads(turn_res.stdout)["status"] == "COMPLETED"

    eval_res = runner.invoke(cli_app, ["eval", "--runtime-root", str(runtime_root)])
    assert eval_res.exit_code == 0
    assert json.loads(eval_res.stdout)["verdict"] == "PROMOTE_CANDIDATE"

    rt = EnterpriseAgentRuntime(runtime_root=runtime_root)
    pending_a = rt.approvals.create_pending(
        "s-cli", "tenant_alpha", "update_sla_owner",
        {"exception_id": "EXC-1", "new_owner": "ops_lead"}, "DRY_RUN", "ops_lead",
    )
    pending_b = rt.approvals.create_pending(
        "s-cli", "tenant_alpha", "update_sla_owner",
        {"exception_id": "EXC-2", "new_owner": "ops_lead"}, "DRY_RUN", "ops_lead",
    )
    app_res = runner.invoke(
        cli_app,
        ["approve", pending_a.action_id, "--role", "ops_lead", "--runtime-root", str(runtime_root)],
    )
    assert app_res.exit_code == 0
    assert json.loads(app_res.stdout)["status"] == "APPROVED"

    rej_res = runner.invoke(
        cli_app,
        [
            "reject", pending_b.action_id, "--role", "ops_lead",
            "--reason", "duplicate", "--runtime-root", str(runtime_root),
        ],
    )
    assert rej_res.exit_code == 0
    assert json.loads(rej_res.stdout)["status"] == "REJECTED"

    # REST API approval, rejection, resume, and error mapping
    client = TestClient(create_app(rt))
    assert client.post("/api/v1/index", json={"seed": 42}).json()["indexed_chunks"] == 26
    assert client.get("/api/v1/evals/summary").json()["verdict"] == "PROMOTE_CANDIDATE"
    assert (
        client.post(
            "/api/v1/sessions/turn",
            json={
                "session_id": "rest-s1",
                "user_message": "Cold-Chain Warehouse SLA",
                "tenant_id": "tenant_alpha",
                "roles": ["ops_analyst"],
            },
        ).json()["status"]
        == "COMPLETED"
    )

    p_rest = rt.approvals.create_pending(
        "s-rest", "tenant_alpha", "issue_credit_memo",
        {"invoice_id": "INV-R1", "amount_usd": 50.0, "reason": "test"},
        "DRY_RUN", "finance_controller",
    )
    approved_rest = client.post(
        f"/api/v1/approvals/{p_rest.action_id}/approve",
        json={"approver_role": "finance_controller"},
    ).json()
    assert approved_rest["status"] == "APPROVED"
    resumed = client.post(
        f"/api/v1/approvals/{p_rest.action_id}/resume",
        json={
            "approval_token": approved_rest["approval_token"],
            "idempotency_key": "idem-rest-1",
        },
    ).json()
    assert resumed["status"] == "EXECUTED"

    p_rej = rt.approvals.create_pending(
        "s-rest", "tenant_alpha", "update_sla_owner",
        {"exception_id": "EXC-R2", "new_owner": "ops_lead"}, "DRY_RUN", "ops_lead",
    )
    assert (
        client.post(
            f"/api/v1/approvals/{p_rej.action_id}/reject",
            json={"approver_role": "ops_lead", "reason": "no"},
        ).json()["status"]
        == "REJECTED"
    )
    bad = client.post(
        "/api/v1/approvals/act-missing/approve", json={"approver_role": "ops_lead"}
    )
    assert bad.status_code == 400

    mcp = EAEStdioMCPServer(runtime=rt)
    assert "error" in mcp.handle_request(
        {"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": {"name": "nope"}}
    )
    assert "error" in mcp.handle_request({"jsonrpc": "2.0", "id": 10, "method": "unknown"})
