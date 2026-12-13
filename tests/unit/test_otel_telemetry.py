"""Unit tests for OpenTelemetry GenAI spans and low-cardinality metric guardrails."""

from __future__ import annotations

import pytest

from eae_runtime.telemetry import (
    FORBIDDEN_METRIC_LABELS,
    CardinalityGuardError,
    GenAITelemetry,
    validate_metric_labels,
)


def test_cardinality_guard_blocks_forbidden_and_unbounded_labels() -> None:
    for bad_key in ("user_id", "session_id", "prompt", "user_message", "email", "unknown_label"):
        with pytest.raises(CardinalityGuardError):
            validate_metric_labels({bad_key: "val"})

    with pytest.raises(CardinalityGuardError, match="<= 64 chars"):
        validate_metric_labels({"status": "x" * 65})

    with pytest.raises(CardinalityGuardError, match="newlines"):
        validate_metric_labels({"status": "OK\nINJECTED"})

    valid = validate_metric_labels({"status": "COMPLETED", "tenant_tier": "standard"})
    assert valid == {"status": "COMPLETED", "tenant_tier": "standard"}


def test_genai_telemetry_records_standard_spans_without_high_cardinality_labels() -> None:
    tel = GenAITelemetry(in_memory=True)
    with tel.session_span(tenant_tier="enterprise"):
        with tel.llm_span(input_tokens=150, output_tokens=50, cost_usd=0.0):
            pass
        with tel.retrieval_span(acl_filtered_count=12, hits_count=3):
            tel.record_acl_filtered(12, tenant_tier="enterprise")
        with tel.tool_span("search_knowledge_base", "READ_ONLY", "executed_read_only"):
            tel.record_tool_call("search_knowledge_base", "READ_ONLY", "executed_read_only")
        tel.record_turn("COMPLETED", tenant_tier="enterprise")

    spans = tel.finished_spans()
    names = [s.name for s in spans]
    assert set(names) == {"eae.session", "gen_ai.chat", "eae.retrieval", "gen_ai.execute_tool"}

    by_name = {s.name: dict(s.attributes or {}) for s in spans}
    assert by_name["gen_ai.chat"]["gen_ai.system"] == "deterministic_replay"
    assert by_name["gen_ai.chat"]["gen_ai.usage.input_tokens"] == 150
    assert by_name["eae.retrieval"]["eae.acl_filtered_count"] == 12
    assert by_name["gen_ai.execute_tool"]["gen_ai.tool.name"] == "search_knowledge_base"

    keys = tel.metric_label_keys()
    assert keys.isdisjoint(FORBIDDEN_METRIC_LABELS)
    tel.shutdown()
