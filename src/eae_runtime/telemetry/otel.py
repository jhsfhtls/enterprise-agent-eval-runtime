"""OpenTelemetry GenAI trace spans and low-cardinality metrics (POP_T_048)."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import Span

from eae_runtime.telemetry.cardinality import validate_metric_labels


class GenAITelemetry:
    """GenAI span & metric instrumentation using isolated TracerProvider and MeterProvider."""

    def __init__(
        self,
        service_name: str = "enterprise-agent-eval-runtime",
        gen_ai_system: str = "deterministic_replay",
        model_name: str = "deterministic-replay-v1",
        in_memory: bool = True,
    ) -> None:
        self.service_name = service_name
        self.gen_ai_system = gen_ai_system
        self.model_name = model_name
        self._resource = Resource.create({"service.name": service_name})

        self._span_exporter: InMemorySpanExporter | None = (
            InMemorySpanExporter() if in_memory else None
        )
        self._tracer_provider = TracerProvider(resource=self._resource)
        if self._span_exporter is not None:
            self._tracer_provider.add_span_processor(SimpleSpanProcessor(self._span_exporter))
        self._tracer = self._tracer_provider.get_tracer("eae_runtime")

        self._metric_reader = InMemoryMetricReader() if in_memory else None
        readers = [self._metric_reader] if self._metric_reader is not None else []
        self._meter_provider = MeterProvider(resource=self._resource, metric_readers=readers)
        self._meter = self._meter_provider.get_meter("eae_runtime")

        self._turn_counter = self._meter.create_counter("eae.turns.total")
        self._tool_counter = self._meter.create_counter("eae.tool_calls.total")
        self._acl_filtered_counter = self._meter.create_counter("eae.acl_filtered.total")
        self._approval_counter = self._meter.create_counter("eae.approvals.total")
        self._recorded_label_keys: set[str] = set()

    @contextmanager
    def session_span(
        self, tenant_tier: str = "standard", model_name: str | None = None
    ) -> Iterator[Span]:
        """Root span for an agent session."""
        with self._tracer.start_as_current_span("eae.session") as span:
            span.set_attribute("gen_ai.system", self.gen_ai_system)
            span.set_attribute("gen_ai.request.model", model_name or self.model_name)
            span.set_attribute("eae.tenant_tier", tenant_tier)
            yield span

    @contextmanager
    def llm_span(
        self,
        input_tokens: int,
        output_tokens: int,
        cost_usd: float,
        model_name: str | None = None,
    ) -> Iterator[Span]:
        """Child span for a single reasoning turn."""
        with self._tracer.start_as_current_span("gen_ai.chat") as span:
            span.set_attribute("gen_ai.system", self.gen_ai_system)
            span.set_attribute("gen_ai.request.model", model_name or self.model_name)
            span.set_attribute("gen_ai.usage.input_tokens", input_tokens)
            span.set_attribute("gen_ai.usage.output_tokens", output_tokens)
            span.set_attribute("eae.cost_usd", cost_usd)
            yield span

    @contextmanager
    def retrieval_span(self, acl_filtered_count: int, hits_count: int) -> Iterator[Span]:
        """Child span for pre-retrieval ACL hybrid RAG."""
        with self._tracer.start_as_current_span("eae.retrieval") as span:
            span.set_attribute("eae.acl_filtered_count", acl_filtered_count)
            span.set_attribute("eae.retrieval.hits", hits_count)
            yield span

    @contextmanager
    def tool_span(self, tool_name: str, tool_risk: str, outcome: str) -> Iterator[Span]:
        """Child span for an ACI-governed tool invocation."""
        with self._tracer.start_as_current_span("gen_ai.execute_tool") as span:
            span.set_attribute("gen_ai.tool.name", tool_name)
            span.set_attribute("eae.tool.risk", tool_risk)
            span.set_attribute("eae.tool.outcome", outcome)
            yield span

    @contextmanager
    def approval_span(self, action_id: str, required_role: str, status: str) -> Iterator[Span]:
        """Child span for HITL checkpoint pause or execution."""
        with self._tracer.start_as_current_span("eae.approval_checkpoint") as span:
            span.set_attribute("eae.approval.action_id", action_id)
            span.set_attribute("eae.approval.required_role", required_role)
            span.set_attribute("eae.approval.status", status)
            yield span

    def _validated(self, labels: dict[str, str]) -> dict[str, str]:
        safe = validate_metric_labels(labels)
        self._recorded_label_keys.update(safe.keys())
        return safe

    def record_turn(
        self, status: str, tenant_tier: str = "standard", model_tier: str = "T1"
    ) -> None:
        """Record a turn metric with validated low-cardinality labels."""
        labels = self._validated(
            {"status": status, "tenant_tier": tenant_tier, "model_tier": model_tier}
        )
        self._turn_counter.add(1, labels)

    def record_tool_call(self, tool_name: str, tool_risk: str, status: str) -> None:
        """Record a tool execution metric with validated low-cardinality labels."""
        self._tool_counter.add(
            1, self._validated({"tool_name": tool_name, "tool_risk": tool_risk, "status": status})
        )

    def record_acl_filtered(self, count: int, tenant_tier: str = "standard") -> None:
        """Record number of chunks excluded by pre-retrieval ACL filter."""
        if count > 0:
            self._acl_filtered_counter.add(
                count, self._validated({"tenant_tier": tenant_tier})
            )

    def record_approval(self, status: str) -> None:
        """Record an HITL approval state metric."""
        self._approval_counter.add(1, self._validated({"status": status}))

    def finished_spans(self) -> tuple[ReadableSpan, ...]:
        """Return captured in-memory spans in finish order."""
        if self._span_exporter is None:
            return ()
        return tuple(self._span_exporter.get_finished_spans())

    def metric_label_keys(self) -> set[str]:
        """Return all label keys observed across recorded metrics (plus exported OTel points)."""
        keys = set(self._recorded_label_keys)
        if self._metric_reader is not None:
            data = self._metric_reader.get_metrics_data()
            if data is not None:
                for rm in data.resource_metrics:
                    for sm in rm.scope_metrics:
                        for metric in sm.metrics:
                            for point in metric.data.data_points:
                                if point.attributes:
                                    keys.update(str(k) for k in point.attributes)
        return keys

    def shutdown(self) -> None:
        """Flush and close local TracerProvider and MeterProvider."""
        self._tracer_provider.shutdown()
        self._meter_provider.shutdown()
