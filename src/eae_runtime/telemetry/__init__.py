"""OpenTelemetry GenAI instrumentation and low-cardinality metric guardrails (POP_T_048)."""

from eae_runtime.telemetry.cardinality import (
    ALLOWED_METRIC_LABELS,
    FORBIDDEN_METRIC_LABELS,
    CardinalityGuardError,
    validate_metric_labels,
)
from eae_runtime.telemetry.otel import GenAITelemetry

__all__ = [
    "ALLOWED_METRIC_LABELS",
    "FORBIDDEN_METRIC_LABELS",
    "CardinalityGuardError",
    "GenAITelemetry",
    "validate_metric_labels",
]
