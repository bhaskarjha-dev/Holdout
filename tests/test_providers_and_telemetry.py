"""Tests for C5 custom SDK router, caching, pacing, C6 OpenTelemetry, and ingest API."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from holdout.online.ingest_api import create_ingest_app
from holdout.providers.router import ExactMatchCache, ModelRouter, TokenBucketLimiter
from holdout.schemas.consumed import ModelsConfig, PricesTable
from holdout.telemetry import (
    ATTR_APP_COST_INR,
    ATTR_APP_EVAL_CASE_ID,
    ATTR_GEN_AI_PROVIDER,
    build_tracer_provider,
    eval_baggage_context,
    extract_w3c_context,
    inject_w3c_headers,
    parse_otlp_spans,
    record_genai_usage,
    start_genai_span,
)


def test_c6_telemetry_and_w3c_baggage_without_prompt_leak() -> None:
    provider, sink = build_tracer_provider()
    tracer = provider.get_tracer("holdout.test")
    with eval_baggage_context(case_id="rag-007", run_id="run-123", tenant="tenant_a"):
        headers = inject_w3c_headers()
        ctx = extract_w3c_context(headers)
        assert ctx is not None
        with start_genai_span(
            tracer=tracer,
            provider_name="gemini",
            operation_name="chat",
            request_model="gemini-3.8-flash",
            capture_content=False,
            prompt_preview="SECRET PROMPT DO NOT LOG",
        ) as sp:
            record_genai_usage(
                sp,
                response_model="gemini-3.8-flash",
                input_tokens=100,
                output_tokens=20,
                cached_tokens=10,
                cost_usd=0.00015,
                cost_inr=0.0127,
            )

    assert len(sink.spans) == 1
    attrs = dict(sink.spans[0].attributes or {})
    assert attrs[ATTR_GEN_AI_PROVIDER] == "gemini"
    assert "gen_ai.system" not in attrs
    assert "gen_ai.input.messages" not in attrs
    assert attrs[ATTR_APP_EVAL_CASE_ID] == "rag-007"
    assert attrs[ATTR_APP_COST_INR] == pytest.approx(0.0127)


def test_parse_otlp_spans_normalizes_legacy_system_attr() -> None:
    payload: dict[str, Any] = {
        "resourceSpans": [
            {
                "scopeSpans": [
                    {
                        "spans": [
                            {
                                "traceId": "abcd",
                                "spanId": "1234",
                                "name": "chat",
                                "startTimeUnixNano": "1000000000",
                                "endTimeUnixNano": "1500000000",
                                "attributes": [
                                    {"key": "gen_ai.system", "value": {"stringValue": "openai"}},
                                    {
                                        "key": "gen_ai.request.model",
                                        "value": {"stringValue": "gpt-5-mini"},
                                    },
                                    {
                                        "key": "gen_ai.usage.input_tokens",
                                        "value": {"intValue": "500"},
                                    },
                                    {
                                        "key": "gen_ai.usage.output_tokens",
                                        "value": {"intValue": "100"},
                                    },
                                    {"key": "app.cost_inr", "value": {"doubleValue": 0.025}},
                                    {
                                        "key": "app.eval.case_id",
                                        "value": {"stringValue": "ext-001"},
                                    },
                                ],
                            }
                        ]
                    }
                ]
            }
        ]
    }
    spans = parse_otlp_spans(payload)
    assert len(spans) == 1
    assert spans[0].provider_name == "openai"
    assert spans[0].case_id == "ext-001"
    assert spans[0].duration_ms == pytest.approx(500.0)


def test_router_exact_cache_fallback_and_limiter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models_cfg = ModelsConfig.from_yaml_path("models.yaml")
    prices = PricesTable.from_yaml_path("prices.yaml")
    provider, sink = build_tracer_provider()
    router = ModelRouter(
        models_cfg,
        prices,
        cache_path=tmp_path / "cache.sqlite3",
        tracer=provider.get_tracer("holdout.router.test"),
    )

    calls: list[str] = []

    def fake_call(
        entry: Any, *, system_prompt: str, user_prompt: str, response_schema: Any = None
    ) -> tuple[str, str, int, int, int]:
        calls.append(entry.model)
        if entry.model == "gemini-3.8-flash":
            raise RuntimeError("Simulated primary 429")
        return '{"verdict":"pass"}', entry.model, 200, 0, 50

    monkeypatch.setattr(router, "_call_provider", fake_call)

    # First call fails over from judge -> judge-secondary and writes cache under fallback model
    r1 = router.generate(
        alias="judge", system_prompt="sys", user_prompt="user1", epoch_seed=42, case_id="c1"
    )
    assert r1.resolved_model_id == "llama-3.3-70b-versatile"
    assert not r1.cache_hit
    assert len(sink.spans) >= 1

    # Direct call to judge-secondary hits SQLite exact-match cache
    r2 = router.generate(
        alias="judge-secondary",
        system_prompt="sys",
        user_prompt="user1",
        epoch_seed=42,
        case_id="c1",
    )
    assert r2.cache_hit
    assert r2.text == '{"verdict":"pass"}'
    assert len(calls) == 2  # No third provider invocation

    # Token bucket enforces RPD budget
    limiter = TokenBucketLimiter(max_rpm=100, max_tpm=100000, max_rpd=2)
    limiter.acquire(100)
    limiter.acquire(100)
    with pytest.raises(RuntimeError, match="RPD budget"):
        limiter.acquire(100)

    # Exact cache miss on different epoch seed
    cache = ExactMatchCache(tmp_path / "cache.sqlite3")
    assert (
        cache.get(
            resolved_model_id="llama-3.3-70b-versatile",
            prompt_sha256="x",
            input_sha256="y",
            epoch_seed=99,
        )
        is None
    )


def test_ingest_api_endpoints(tmp_path: Path) -> None:
    app = create_ingest_app(
        feedback_log=tmp_path / "fb.jsonl",
        trace_log=tmp_path / "otel.jsonl",
    )
    client = TestClient(app)
    assert client.get("/healthz").status_code == 200
    assert client.get("/readyz").status_code == 200

    fb_res = client.post(
        "/v1/feedback",
        json={
            "record_id": "fb-99",
            "run_id": "run-1",
            "seq": 1,
            "trace_id": "tr-99",
            "tenant_id": "tenant_a",
            "suite_target": "citeright",
            "rating": "down",
            "reason": "wrong_span",
            "created_at": "2026-11-28T00:00:00Z",
        },
    )
    assert fb_res.status_code == 202
    assert (tmp_path / "fb.jsonl").exists()

    otel_res = client.post(
        "/v1/otel",
        json={
            "resourceSpans": [
                {
                    "scopeSpans": [
                        {
                            "spans": [
                                {
                                    "traceId": "t1",
                                    "spanId": "s1",
                                    "name": "chat",
                                    "attributes": [
                                        {
                                            "key": "gen_ai.provider.name",
                                            "value": {"stringValue": "gemini"},
                                        },
                                    ],
                                }
                            ]
                        }
                    ]
                }
            ]
        },
    )
    assert otel_res.status_code == 202
    assert otel_res.json()["ingested_spans"] == 1


def test_router_loopback_openai_compat_ollama_options(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import types

    models_cfg = ModelsConfig.from_yaml_path("models.yaml")
    prices = PricesTable.from_yaml_path("prices.yaml")
    router = ModelRouter(models_cfg, prices, cache_path=tmp_path / "local.sqlite3")

    captured: dict[str, Any] = {}

    class FakeCompletions:
        def create(self, **kwargs: Any) -> Any:
            captured["kwargs"] = kwargs
            return types.SimpleNamespace(
                model="gemma4:e4b",
                choices=[
                    types.SimpleNamespace(
                        message=types.SimpleNamespace(content='{"verdict":"pass","rationale":"ok"}')
                    )
                ],
                usage=types.SimpleNamespace(
                    prompt_tokens=30, completion_tokens=15, prompt_tokens_details=None
                ),
            )

    class FakeOpenAI:
        def __init__(
            self, *, api_key: str | None = None, base_url: str | None = None, **_: Any
        ) -> None:
            captured["api_key"] = api_key
            captured["base_url"] = base_url
            self.chat = types.SimpleNamespace(completions=FakeCompletions())

    import openai

    monkeypatch.setattr(openai, "OpenAI", FakeOpenAI)
    resp = router.generate(
        alias="judge-local-gemma4",
        system_prompt="Return JSON.",
        user_prompt="15d",
        use_cache=False,
    )
    assert captured["api_key"] == "ollama"
    assert "11434" in str(captured["base_url"])
    assert captured["kwargs"]["extra_body"] == {"reasoning": {"effort": "none"}}
    assert resp.cost_inr == 0.0
    assert resp.resolved_model_id == "gemma4:e4b"
