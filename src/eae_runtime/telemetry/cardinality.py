"""Low-cardinality guardrail blocking unbounded labels (user_id, prompts) in OTel metrics."""

from __future__ import annotations

from collections.abc import Mapping

ALLOWED_METRIC_LABELS: frozenset[str] = frozenset(
    {"tenant_tier", "tool_name", "tool_risk", "status", "verdict", "department", "model_tier"}
)

FORBIDDEN_METRIC_LABELS: frozenset[str] = frozenset(
    {
        "user_id",
        "session_id",
        "prompt",
        "user_message",
        "answer",
        "content",
        "chunk_content",
        "approval_token",
        "email",
    }
)


class CardinalityGuardError(ValueError):
    """Raised when a metric label violates POP_T_048 low-cardinality constraints."""


def validate_metric_labels(labels: Mapping[str, str]) -> dict[str, str]:
    """Validate metric labels against allowlist and length/character invariants."""
    validated: dict[str, str] = {}
    for key, value in labels.items():
        if key in FORBIDDEN_METRIC_LABELS:
            raise CardinalityGuardError(f"Forbidden high-cardinality metric label: '{key}'")
        if key not in ALLOWED_METRIC_LABELS:
            raise CardinalityGuardError(f"Metric label '{key}' is not in ALLOWED_METRIC_LABELS")
        if not isinstance(value, str) or not value or len(value) > 64:
            raise CardinalityGuardError(
                f"Metric label '{key}' value must be a non-empty string <= 64 chars"
            )
        if "\n" in value or "\r" in value:
            raise CardinalityGuardError(f"Metric label '{key}' value must not contain newlines")
        validated[key] = value
    return validated
