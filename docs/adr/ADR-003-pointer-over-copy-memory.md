# ADR-003: Pointer-over-Copy Context Memory

## Status
Accepted

## Context
Appending raw tool outputs across long-horizon multi-turn sessions causes quadratic token growth and "lost in the middle" degradation.

## Decision
Large tool results are persisted to local artifact handles under `~/.eae-runtime/` via `ClientPathShield`, while working memory retains compact artifact pointers and verified metadata. External untrusted content never gains write privileges to durable memory (`POP_T_191`).

## Consequences
Token growth stays sublinear over >= 15-turn trajectories with full auditability of referenced artifacts.
