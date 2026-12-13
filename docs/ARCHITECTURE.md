# Architecture Overview (`SPEC v1.0`)

`enterprise-agent-eval-runtime` enforces deterministic, zero-leakage governance around multi-turn LLM agents, hybrid RAG retrieval, and statistical A/B evaluation.

## Macro Architecture

```mermaid
flowchart TD
    USR["Multi-Turn Session + Identity Context<br/>tenant_id + user_roles + Token Budget"] --> RET["PermissionAwareRetriever<br/>Pre-Retrieval ACL BM25 + Vector RRF"]
    CORP[("Synthetic Multi-Dept Corpus<br/>Finance, HR, Legal, Field Ops + Canaries")] --> RET
    RET --> CTX["untrusted_context Envelope<br/>+ Pointer-over-Copy Compactor"]
    CTX --> LLM["Reasoning Adapter<br/>DeterministicReplayLLM CI or Routed Model"]
    LLM --> ACI{"ACI Tool Firewall<br/>READ_ONLY vs STATE_MUTATING"}
    ACI -- "READ_ONLY within Budget" --> TOOL_R["Safe Read Execution<br/>Closed Schema + Pointers"]
    TOOL_R --> LLM
    ACI -- "STATE_MUTATING" --> HITL["ApprovalCheckpointStore SQLite WAL<br/>AWAITING_HUMAN_APPROVAL + SHA-256 Chain"]
    HITL -- "Valid approval_token" --> EXEC["Audited Idempotent Execution"]
    LLM --> AB["ShadowEvalComparator >= 45 Cases<br/>Bootstrap 95% CI Baseline vs Candidate"]
    AB --> OTel["OTel GenAI Spans + Low-Cardinality Metrics"]
    OTel --> IFACES["CLI eae | Python SDK | FastAPI 127.0.0.1:8110 | eae-mcp"]
```

## Trust Boundaries

1. **`ClientPathShield` (`POP_T_154`):** Keeps indexes, HITL checkpoints, and Pointer-over-Copy artifacts isolated under `~/.eae-runtime/` (or client-specific `../operations/Clientes/<Client>/`), never inside this public repository.
2. **Untrusted Data Envelopes (`POP_T_021` / `POP_T_195`):** Retrieved chunks and tool outputs are wrapped in `<untrusted_context>` / `<untrusted_data>` with embedded tag escaping and Unicode BiDi/zero-width stripping.
3. **ACI Poka-Yoke Registry (`POP_T_192`):** Closed Pydantic schemas prevent undeclared tool inputs and strictly separate `READ_ONLY` execution from `STATE_MUTATING` operations gated by HITL approval.
