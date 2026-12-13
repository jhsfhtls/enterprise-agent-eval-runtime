# ADR-004: Paired Bootstrap Statistical Shadow A/B Evals

## Status
Accepted

## Context
Ad-hoc prompt or model changes ("vibe checks") fail to detect tool trajectory regressions, citation drift, or cost spikes.

## Decision
`ShadowEvalComparator` evaluates `BaselineSpec` vs `CandidateSpec` on >= 45 deterministic scenarios (`seed=42`) using 1,000-resample Paired Bootstrap 95% CIs across `ToolTrajectoryF1`, `CitationFaithfulness`, `AclLeakRate`, `CostPerTaskUSD`, and `LatencyP95Ms`. Any `AclLeakRate > 0.0%` or statistically significant regression emits `BLOCK_REGRESSION`.

## Consequences
Offline CI runs at USD 0.00 deterministically while gating candidate promotion with statistical rigor.
