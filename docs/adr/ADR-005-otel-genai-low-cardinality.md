# ADR-005: OpenTelemetry GenAI Low-Cardinality Telemetry

## Status
Accepted

## Context
Using unbounded identifiers (`user_id`, raw prompt text) as metric labels explodes cardinality in time-series backends and risks leaking sensitive payloads.

## Decision
Traces emit standard `gen_ai.*` and `eae.acl_filtered_count` span attributes across `session -> retrieval -> llm -> tool -> approval`, while metric label sets enforce an explicit low-cardinality allowlist (`tenant_tier`, `tool_risk`, `status`).

## Consequences
Full trace drill-down per session without metric cardinality blowup or PII exposure.
