"""Contract C6: single pinned OpenTelemetry GenAI semantic conventions mapping module."""

from __future__ import annotations

from collections.abc import Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from opentelemetry import baggage, context, trace
from opentelemetry.propagate import extract, inject
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import (
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)
from opentelemetry.semconv._incubating.attributes import gen_ai_attributes
from opentelemetry.trace import Span, SpanKind, Status, StatusCode

SEMCONV_VERSION = "0.66b2"
TRACER_NAME = "holdout.telemetry"
BAGGAGE_CASE_ID_KEY = "app.eval.case_id"
BAGGAGE_RUN_ID_KEY = "app.run_id"
BAGGAGE_TENANT_KEY = "app.tenant"

ATTR_GEN_AI_PROVIDER = gen_ai_attributes.GEN_AI_PROVIDER_NAME
ATTR_GEN_AI_OPERATION = gen_ai_attributes.GEN_AI_OPERATION_NAME
ATTR_GEN_AI_REQUEST_MODEL = gen_ai_attributes.GEN_AI_REQUEST_MODEL
ATTR_GEN_AI_RESPONSE_MODEL = gen_ai_attributes.GEN_AI_RESPONSE_MODEL
ATTR_GEN_AI_INPUT_TOKENS = gen_ai_attributes.GEN_AI_USAGE_INPUT_TOKENS
ATTR_GEN_AI_CACHED_TOKENS = gen_ai_attributes.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS
ATTR_GEN_AI_OUTPUT_TOKENS = gen_ai_attributes.GEN_AI_USAGE_OUTPUT_TOKENS
ATTR_APP_COST_USD = "app.cost_usd"
ATTR_APP_COST_INR = "app.cost_inr"
ATTR_APP_TENANT = "app.tenant"
ATTR_APP_RUN_ID = "app.run_id"
ATTR_APP_EVAL_CASE_ID = "app.eval.case_id"


@dataclass
class InMemorySpanSink(SpanExporter):
    """Thread-safe in-memory OTel span collector for offline verification and tests."""

    spans: list[ReadableSpan] = field(default_factory=list)

    def export(self, spans: Any) -> SpanExportResult:
        self.spans.extend(spans)
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        return None

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return True


def build_tracer_provider(
    sink: InMemorySpanSink | None = None,
) -> tuple[TracerProvider, InMemorySpanSink]:
    """Create a local TracerProvider attached to an InMemorySpanSink."""
    collector = sink or InMemorySpanSink()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(collector))
    return provider, collector


@contextmanager
def eval_baggage_context(
    *,
    case_id: str,
    run_id: str,
    tenant: str = "standalone",
) -> Generator[context.Context]:
    """Attach W3C baggage keys so downstream services tag spans without API changes."""
    ctx = baggage.set_baggage(BAGGAGE_CASE_ID_KEY, case_id)
    ctx = baggage.set_baggage(BAGGAGE_RUN_ID_KEY, run_id, context=ctx)
    ctx = baggage.set_baggage(BAGGAGE_TENANT_KEY, tenant, context=ctx)
    token = context.attach(ctx)
    try:
        yield ctx
    finally:
        context.detach(token)


def inject_w3c_headers(headers: dict[str, str] | None = None) -> dict[str, str]:
    """Inject active W3C tracecontext and baggage into HTTP headers."""
    carrier = dict(headers or {})
    inject(carrier)
    return carrier


def extract_w3c_context(headers: Mapping[str, str]) -> context.Context:
    """Extract W3C tracecontext and baggage from inbound HTTP headers."""
    return extract(headers)


@contextmanager
def start_genai_span(
    *,
    tracer: trace.Tracer,
    provider_name: str,
    operation_name: str,
    request_model: str,
    run_id: str | None = None,
    tenant: str | None = None,
    case_id: str | None = None,
    capture_content: bool = False,
    prompt_preview: str | None = None,
) -> Generator[Span]:
    """Start a GenAI span pinned to semconv 0.66b2 (omitting prompt/response by default)."""
    resolved_case = case_id or baggage.get_baggage(BAGGAGE_CASE_ID_KEY)
    resolved_run = run_id or baggage.get_baggage(BAGGAGE_RUN_ID_KEY)
    resolved_tenant = tenant or baggage.get_baggage(BAGGAGE_TENANT_KEY)

    attrs: dict[str, Any] = {
        ATTR_GEN_AI_PROVIDER: provider_name,
        ATTR_GEN_AI_OPERATION: operation_name,
        ATTR_GEN_AI_REQUEST_MODEL: request_model,
    }
    if resolved_run:
        attrs[ATTR_APP_RUN_ID] = str(resolved_run)
    if resolved_tenant:
        attrs[ATTR_APP_TENANT] = str(resolved_tenant)
    if resolved_case:
        attrs[ATTR_APP_EVAL_CASE_ID] = str(resolved_case)
    if capture_content and prompt_preview is not None:
        attrs[gen_ai_attributes.GEN_AI_INPUT_MESSAGES] = prompt_preview

    with tracer.start_as_current_span(
        f"{operation_name} {request_model}",
        kind=SpanKind.CLIENT,
        attributes=attrs,
    ) as span:
        try:
            yield span
        except Exception as exc:
            span.set_status(Status(StatusCode.ERROR, str(exc)))
            span.record_exception(exc)
            raise


def record_genai_usage(
    span: Span,
    *,
    response_model: str,
    input_tokens: int,
    output_tokens: int,
    cached_tokens: int = 0,
    cost_usd: float = 0.0,
    cost_inr: float = 0.0,
) -> None:
    """Attach canonical token and deterministic INR cost attributes to an active span."""
    span.set_attribute(ATTR_GEN_AI_RESPONSE_MODEL, response_model)
    span.set_attribute(ATTR_GEN_AI_INPUT_TOKENS, input_tokens)
    span.set_attribute(ATTR_GEN_AI_OUTPUT_TOKENS, output_tokens)
    if cached_tokens > 0:
        span.set_attribute(ATTR_GEN_AI_CACHED_TOKENS, cached_tokens)
    span.set_attribute(ATTR_APP_COST_USD, float(cost_usd))
    span.set_attribute(ATTR_APP_COST_INR, float(cost_inr))


@dataclass(frozen=True)
class NormalizedGenAISpan:
    """Flattened representation of an ingested OTLP/HTTP GenAI span."""

    trace_id: str
    span_id: str
    name: str
    provider_name: str
    operation_name: str
    request_model: str
    response_model: str
    input_tokens: int
    cached_tokens: int
    output_tokens: int
    cost_usd: float
    cost_inr: float
    tenant: str | None
    run_id: str | None
    case_id: str | None
    duration_ms: float


def _parse_otlp_attr_value(val_obj: Any) -> Any:
    if not isinstance(val_obj, dict):
        return val_obj
    if "stringValue" in val_obj:
        return val_obj["stringValue"]
    if "intValue" in val_obj:
        return int(val_obj["intValue"])
    if "doubleValue" in val_obj:
        return float(val_obj["doubleValue"])
    if "boolValue" in val_obj:
        return bool(val_obj["boolValue"])
    return None


def parse_otlp_spans(payload: Mapping[str, Any]) -> list[NormalizedGenAISpan]:
    """Ingest an OTLP/HTTP JSON ExportTraceServiceRequest into NormalizedGenAISpan records."""
    parsed: list[NormalizedGenAISpan] = []
    for rs in payload.get("resourceSpans", []):
        for ss in rs.get("scopeSpans", []):
            for raw_span in ss.get("spans", []):
                attrs: dict[str, Any] = {}
                for kv in raw_span.get("attributes", []):
                    key = kv.get("key")
                    if isinstance(key, str):
                        attrs[key] = _parse_otlp_attr_value(kv.get("value", {}))
                # Normalize legacy gen_ai.system onto gen_ai.provider.name if encountered
                provider = str(
                    attrs.get(ATTR_GEN_AI_PROVIDER)
                    or attrs.get(gen_ai_attributes.GEN_AI_SYSTEM)
                    or "unknown"
                )
                start_ns = int(raw_span.get("startTimeUnixNano", 0))
                end_ns = int(raw_span.get("endTimeUnixNano", start_ns))
                duration_ms = max(0.0, (end_ns - start_ns) / 1_000_000.0)
                parsed.append(
                    NormalizedGenAISpan(
                        trace_id=str(raw_span.get("traceId", "")),
                        span_id=str(raw_span.get("spanId", "")),
                        name=str(raw_span.get("name", "")),
                        provider_name=provider,
                        operation_name=str(attrs.get(ATTR_GEN_AI_OPERATION, "chat")),
                        request_model=str(attrs.get(ATTR_GEN_AI_REQUEST_MODEL, "unknown")),
                        response_model=str(
                            attrs.get(ATTR_GEN_AI_RESPONSE_MODEL)
                            or attrs.get(ATTR_GEN_AI_REQUEST_MODEL)
                            or "unknown"
                        ),
                        input_tokens=int(attrs.get(ATTR_GEN_AI_INPUT_TOKENS, 0) or 0),
                        cached_tokens=int(attrs.get(ATTR_GEN_AI_CACHED_TOKENS, 0) or 0),
                        output_tokens=int(attrs.get(ATTR_GEN_AI_OUTPUT_TOKENS, 0) or 0),
                        cost_usd=float(attrs.get(ATTR_APP_COST_USD, 0.0) or 0.0),
                        cost_inr=float(attrs.get(ATTR_APP_COST_INR, 0.0) or 0.0),
                        tenant=attrs.get(ATTR_APP_TENANT),
                        run_id=attrs.get(ATTR_APP_RUN_ID),
                        case_id=attrs.get(ATTR_APP_EVAL_CASE_ID),
                        duration_ms=round(duration_ms, 3),
                    )
                )
    return parsed
