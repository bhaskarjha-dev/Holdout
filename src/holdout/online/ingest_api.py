"""Optional lightweight FastAPI receiver for C2 feedback and C6 OTLP/HTTP trace spans."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, status
from fastapi.responses import JSONResponse

from holdout.schemas.c2 import FeedbackRecord
from holdout.telemetry import parse_otlp_spans


def create_ingest_app(
    *,
    feedback_log: Path = Path(".holdout_data/live_feedback.jsonl"),
    trace_log: Path = Path(".holdout_data/live_otel_spans.jsonl"),
) -> FastAPI:
    """Create a FastAPI app exposing /healthz, /readyz, /v1/feedback, and /v1/otel."""
    app = FastAPI(title="Holdout Ingest Receiver", version="0.1.0")

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    def readyz() -> dict[str, str]:
        return {"status": "ready"}

    @app.post("/v1/feedback", status_code=status.HTTP_202_ACCEPTED)
    def ingest_feedback(record: FeedbackRecord) -> JSONResponse:
        feedback_log.parent.mkdir(parents=True, exist_ok=True)
        with feedback_log.open("a", encoding="utf-8") as fh:
            fh.write(record.model_dump_json() + "\n")
        return JSONResponse(
            status_code=status.HTTP_202_ACCEPTED,
            content={"accepted": record.record_id},
        )

    @app.post("/v1/otel", status_code=status.HTTP_202_ACCEPTED)
    def ingest_otel(payload: dict[str, Any]) -> JSONResponse:
        spans = parse_otlp_spans(payload)
        trace_log.parent.mkdir(parents=True, exist_ok=True)
        with trace_log.open("a", encoding="utf-8") as fh:
            for sp in spans:
                fh.write(
                    json.dumps(
                        {
                            "trace_id": sp.trace_id,
                            "span_id": sp.span_id,
                            "provider_name": sp.provider_name,
                            "request_model": sp.request_model,
                            "response_model": sp.response_model,
                            "input_tokens": sp.input_tokens,
                            "output_tokens": sp.output_tokens,
                            "cost_inr": sp.cost_inr,
                            "case_id": sp.case_id,
                            "run_id": sp.run_id,
                            "tenant": sp.tenant,
                        }
                    )
                    + "\n"
                )
        return JSONResponse(
            status_code=status.HTTP_202_ACCEPTED,
            content={"ingested_spans": len(spans)},
        )

    return app
