"""Pure-Python JSON-RPC 2.0 stdio MCP server exposing rag_search_acl and eval_ab_report."""

from __future__ import annotations

import json
import sys
from typing import Any

from eae_runtime.evals import AgentSpec
from eae_runtime.sdk import EnterpriseAgentRuntime
from eae_runtime.shield import PromptInjectionGuard


class EAEStdioMCPServer:
    """Stateless stdio MCP server quarantining every tool output under <untrusted_data>."""

    def __init__(self, runtime: EnterpriseAgentRuntime | None = None) -> None:
        self._runtime = runtime if runtime is not None else EnterpriseAgentRuntime()
        self._guard = PromptInjectionGuard()

    def _wrap_tool_json(self, tool_name: str, payload: dict[str, Any]) -> dict[str, Any]:
        raw = json.dumps(payload, sort_keys=True)
        wrapped = self._guard.wrap_untrusted(raw, tag="untrusted_data", attrs={"tool": tool_name})
        return {"content": [{"type": "text", "text": wrapped}]}

    def handle_request(self, request: dict[str, Any]) -> dict[str, Any]:
        """Dispatch a JSON-RPC 2.0 MCP request synchronously."""
        req_id = request.get("id")
        method = str(request.get("method", ""))
        params = request.get("params")
        param_map: dict[str, Any] = params if isinstance(params, dict) else {}

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "serverInfo": {"name": "eae-mcp", "version": "0.1.0"},
                    "capabilities": {"tools": {}},
                },
            }

        if method == "tools/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "tools": [
                        {
                            "name": "rag_search_acl",
                            "description": "Pre-retrieval ACL hybrid RAG search.",
                            "inputSchema": {
                                "type": "object",
                                "properties": {
                                    "query": {"type": "string"},
                                    "tenant_id": {"type": "string"},
                                    "roles": {"type": "array", "items": {"type": "string"}},
                                    "top_k": {"type": "integer"},
                                },
                                "required": ["query", "tenant_id", "roles"],
                            },
                        },
                        {
                            "name": "eval_ab_report",
                            "description": "Run Paired Bootstrap 95% CI Shadow A/B eval suite.",
                            "inputSchema": {
                                "type": "object",
                                "properties": {"seed": {"type": "integer"}},
                            },
                        },
                    ]
                },
            }

        if method == "tools/call":
            tool_name = str(param_map.get("name", ""))
            args = param_map.get("arguments")
            arg_map: dict[str, Any] = args if isinstance(args, dict) else {}

            if tool_name == "rag_search_acl":
                roles = [str(r) for r in arg_map.get("roles", [])]
                res = self._runtime.query_rag(
                    query=str(arg_map.get("query", "")),
                    tenant_id=str(arg_map.get("tenant_id", "")),
                    roles=roles,
                    top_k=int(arg_map.get("top_k", 5)),
                )
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": self._wrap_tool_json(tool_name, res.model_dump(mode="json")),
                }

            if tool_name == "eval_ab_report":
                seed = int(arg_map.get("seed", 42))
                report = self._runtime.eval_ab(
                    baseline=AgentSpec(name="baseline-v1"),
                    candidate=AgentSpec(name="candidate-v1"),
                    seed=seed,
                )
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": self._wrap_tool_json(tool_name, report.model_dump(mode="json")),
                }

            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Unknown tool: {tool_name}"},
            }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Unknown method: {method}"},
        }


def main() -> int:
    """Stdio JSON-RPC 2.0 loop entrypoint for `eae-mcp`."""
    server = EAEStdioMCPServer()
    for line in sys.stdin:
        stripped = line.strip()
        if not stripped:
            continue
        req = json.loads(stripped)
        resp = server.handle_request(req)
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
