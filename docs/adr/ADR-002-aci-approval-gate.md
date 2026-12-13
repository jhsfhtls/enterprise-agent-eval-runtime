# ADR-002: ACI Risk Classification & HITL Approval Gate

## Status
Accepted

## Context
Exposing read and write tools on the same execution plane allows prompt injection or reasoning errors to mutate production state irreversibly.

## Decision
All tools in `catalog/tool_registry.yaml` are classified via Poka-Yoke Pydantic schemas as `READ_ONLY` or `STATE_MUTATING`. `STATE_MUTATING` tools require `requires_human_approval=True`, `required_approval_role`, and `idempotency_required=True`, pausing execution in `ApprovalCheckpointStore` (SQLite WAL hash-chain) until an authorized `approval_token` is supplied.

## Consequences
Model loops can never directly execute state mutations without verifiable human sign-off.
