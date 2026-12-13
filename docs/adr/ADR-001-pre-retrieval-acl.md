# ADR-001: Pre-Retrieval ACL Filtering

## Status
Accepted

## Context
Post-retrieval or prompt-based access control leaks unauthorized data via indirect prompt injection or semantic proximity in hybrid RAG indexes.

## Decision
Every `DocumentChunk` binds immutable `(tenant_id, department, allowed_roles, doc_sha256, chunk_sha256)`. Both BM25 and Vector engines evaluate `is_chunk_authorized(chunk, ctx)` **before** scoring, ranking, or RRF fusion, guaranteeing `CrossRoleLeakageRate == 0.0%` and `CrossTenantLeakageRate == 0.0%`.

## Consequences
Unauthorized chunks never enter intermediate candidate pools or model prompts; `acl_filtered_count` is emitted for observability.
