# enterprise-agent-eval-runtime

> **Open-Core Enterprise Agent Governance & Evaluation Runtime:** Pre-Retrieval ACL Hybrid RAG (`0.0%` cross-tenant/role leakage), ACI Poka-Yoke Tool Firewall with `SQLite WAL` HITL Checkpoints, Pointer-over-Copy Context Compaction, Shadow A/B Paired-Bootstrap Evals (`45` scenarios at `USD 0.00`), and `OpenTelemetry GenAI` (`Python`, `SQLite WAL`, `FastAPI`, `MCP`).

---

## 1. Key Guarantees

- **Pre-Retrieval ACL Hybrid RAG (`PermissionAwareRetriever`):** Enforces `(tenant_id, allowed_roles)` filtering inside BM25 + L2 BLAKE2b Vector Reciprocal Rank Fusion **before** document scoring (`CrossRoleLeakageRate == 0.0%`, `CrossTenantLeakageRate == 0.0%`).
- **ACI Poka-Yoke Tool Firewall & HITL Checkpoints (`AgentGovernanceRuntime`):** Strictly isolates `READ_ONLY` vs `STATE_MUTATING` tools (`catalog/tool_registry.yaml`), enforces `Pointer-over-Copy` context compaction, FinOps token/step budget cutoffs, indirect prompt-injection defenses, and `ApprovalCheckpointStore` (`SQLite WAL` `SHA-256` hash-chain).
- **Zero-Cost Statistical A/B Eval Harness (`ShadowEvalComparator`):** Executes `45` versioned evaluation scenarios (`catalog/eval_suites.yaml`) completely offline (`USD 0.00`) using `1,000`-resample Paired Bootstrap 95% confidence intervals (`PROMOTE_CANDIDATE` | `BLOCK_REGRESSION`) with structured JSON telemetry export.
- **Standardized `OpenTelemetry GenAI` Observability (`GenAITelemetry`):** Emits standard `gen_ai.*` span trees bounded by low-cardinality metric allowlists.

---

## 2. Architecture

```mermaid
flowchart TD
    Q["User Turn (tenant_id + roles)"] --> RAG["PermissionAwareRetriever (Pre-Retrieval ACL Hybrid RAG)"]
    RAG --> MEM["Pointer-over-Copy Memory + FinOps Budget Guard"]
    MEM --> FW{"ACI Poka-Yoke Tool Firewall"}
    FW -- "READ_ONLY" --> EXEC["Safe Tool Execution (<untrusted_data>)"]
    FW -- "STATE_MUTATING" --> HITL[("ApprovalCheckpointStore (SQLite WAL SHA-256)")]
    HITL -- "Approved" --> EXEC
    EXEC --> OTEL["GenAITelemetry (gen_ai.* Low-Cardinality OTel)"]
    EXEC --> EVAL["ShadowEvalComparator (45 Scenarios, 1k Paired Bootstrap CI)"]
    EVAL --> IFACES["SDK | CLI eae | FastAPI 127.0.0.1:8110 | eae-mcp"]
```

---

## 3. Quickstart & Verification Gates

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\pytest.exe --cov=eae_runtime --cov-fail-under=90 -v
```

### 4-Interface Parity (`SDK == CLI == FastAPI == MCP`)

- **Python SDK (`EnterpriseAgentRuntime`):**
  ```python
  from eae_runtime import EnterpriseAgentRuntime

  rt = EnterpriseAgentRuntime()
  rt.index_corpus(seed=42)
  rag = rt.query_rag("Cold-Chain Warehouse SLA", tenant_id="tenant_alpha", roles=["ops_analyst"])
  report = rt.eval_ab()
  print(report.verdict, len(rag.hits))
  ```
- **CLI (`eae`):**
  ```bash
  eae index --seed 42
  eae query-rag --query "Cold-Chain Warehouse SLA" --tenant-id tenant_alpha --roles ops_analyst
  eae run-turn --session-id s1 --message "Issue credit memo for INV-10" --tenant-id tenant_alpha --roles finance_analyst
  eae eval-ab
  eae eval
  ```
- **FastAPI REST (`127.0.0.1:8110`):**
  ```bash
  eae serve --host 127.0.0.1 --port 8110
  ```
- **Stdio MCP Server (`eae-mcp`):** Exposes `rag_search_acl` and `eval_ab_report` wrapped inside `<untrusted_data>` envelopes.

---

## 4. Repository Map

| Path | Purpose |
| :--- | :--- |
| [`docs/`](docs/) | `ARCHITECTURE.md` and `ADR-001..005` (Pre-Retrieval ACL, ACI Approval Gate, Pointer-over-Copy, Bootstrap Evals, OTel GenAI) |
| [`catalog/`](catalog/) | Declarative `eval_suites.yaml` (`45` scenarios) and `tool_registry.yaml` risk classification |
| [`src/eae_runtime/`](src/eae_runtime/) | Hybrid ACL RAG, ACI firewall, HITL ledger, eval harness, SDK, CLI, FastAPI, and `eae-mcp` |
| [`scripts/`](scripts/) & [`tests/`](tests/) | Environment bootstrap, synthetic enterprise corpus generator, and `>= 90%` coverage unit/eval tests |

---

## 5. Stateless Design & Security

- Runs `100%` deterministically offline without live LLM API keys or external SaaS dependencies, preventing credential exposure and eliminating eval cost drift.
- Separates untrusted retrieved tool data from control instructions (`<untrusted_data>`) while enforcing fail-closed human sign-off on state mutations.
