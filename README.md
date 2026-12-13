# enterprise-agent-eval-runtime

Open-Core Enterprise Agent Evaluation & Governance Runtime (`SPEC v1.0`):

- **Pre-Retrieval ACL Hybrid RAG (`PermissionAwareRetriever`):** Filters `(tenant_id, allowed_roles)` inside BM25 + L2 BLAKE2b Vector RRF **before** scoring (`CrossRoleLeakageRate == 0.0%`, `CrossTenantLeakageRate == 0.0%`).
- **ACI Poka-Yoke Tool Firewall & HITL Checkpoints (`AgentGovernanceRuntime`):** Strict separation of `READ_ONLY` vs `STATE_MUTATING` tools (`catalog/tool_registry.yaml`), `Pointer-over-Copy` context compaction, FinOps budget cutoffs, indirect prompt injection defense, and `ApprovalCheckpointStore` (SQLite WAL SHA-256 hash-chain).
- **Shadow A/B Statistical Eval Harness (`ShadowEvalComparator`):** 45 versioned scenarios (`catalog/eval_suites.yaml`) evaluated at `USD 0.00` offline via 1,000-resample Paired Bootstrap 95% CIs (`PROMOTE_CANDIDATE | BLOCK_REGRESSION`) with `../core/scripts/evals/engine.py` JSON export.
- **OpenTelemetry GenAI Telemetry (`GenAITelemetry`):** Standard `gen_ai.*` span tree with strict low-cardinality metric label allowlists.

## Quickstart (4-Interface Parity)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest --cov=eae_runtime --cov-fail-under=90 -v
```

### 1. Python SDK
```python
from eae_runtime import EnterpriseAgentRuntime

rt = EnterpriseAgentRuntime()
rt.index_corpus(seed=42)
rag = rt.query_rag("Cold-Chain Warehouse SLA", tenant_id="tenant_alpha", roles=["ops_analyst"])
report = rt.eval_ab()
print(report.verdict, len(rag.hits))
```

### 2. CLI (`eae`)
```bash
eae index --seed 42
eae query-rag --query "Cold-Chain Warehouse SLA" --tenant-id tenant_alpha --roles ops_analyst
eae run-turn --session-id s1 --message "Issue credit memo for INV-10" --tenant-id tenant_alpha --roles finance_analyst
eae eval-ab
```

### 3. FastAPI REST API (`127.0.0.1:8110`)
```bash
eae serve --host 127.0.0.1 --port 8110
```

### 4. Stdio MCP Server (`eae-mcp`)
Exposes `rag_search_acl` and `eval_ab_report` wrapped in `<untrusted_data>` envelopes.
