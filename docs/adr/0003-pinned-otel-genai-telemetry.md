# ADR-0003: Single Pinned OpenTelemetry GenAI Module

- **Status:** Accepted (2026-10-18)

## Context

OpenTelemetry GenAI semantic conventions remain under active development (`opentelemetry-semantic-conventions==0.66b2`, where `gen_ai.provider.name` replaced `gen_ai.system`). Scattering attribute constants across modules creates churn during upgrades.

## Decision

1. Isolate all OpenTelemetry GenAI attribute names, W3C `tracecontext` + `baggage` (`app.eval.case_id`, `app.run_id`, `app.tenant`) propagation, and OTLP/HTTP span parsing inside a single module: `src/holdout/telemetry.py`.
2. Omit prompt and response message content from spans by default unless explicitly opted in for local debugging.
3. Require zero external SaaS tracing backends; export and ingest standard OTLP/HTTP JSON payloads directly.

## Revisit Trigger

Update `src/holdout/telemetry.py` when `opentelemetry-semantic-conventions` stabilizes GenAI conventions beyond `0.66b2`.
