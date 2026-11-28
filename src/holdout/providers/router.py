"""Small custom multi-provider SDK router over official provider SDKs."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from opentelemetry import trace

from holdout.schemas.consumed import ModelAliasEntry, ModelsConfig, PricesTable
from holdout.telemetry import record_genai_usage, start_genai_span

_LOCAL_COMPAT_LOCK = threading.Lock()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class RouterResponse:
    """Normalized LLM response with resolved model ID, token counts, and INR cost."""

    alias: str
    resolved_model_id: str
    provider: str
    text: str
    input_tokens: int
    cached_tokens: int
    output_tokens: int
    cost_usd: float
    cost_inr: float
    latency_ms: float
    cache_hit: bool = False


class TokenBucketLimiter:
    """Thread-safe RPM/TPM/RPD token bucket for free-tier rate pacing."""

    def __init__(self, *, max_rpm: int, max_tpm: int, max_rpd: int) -> None:
        self.max_rpm = max(1, max_rpm)
        self.max_tpm = max(1, max_tpm)
        self.max_rpd = max(1, max_rpd)
        self._lock = threading.Lock()
        self._req_tokens = float(self.max_rpm)
        self._tok_tokens = float(self.max_tpm)
        self._last_refill = time.monotonic()
        self._daily_count = 0
        self._day_epoch = int(time.time() // 86400)

    def acquire(self, estimated_tokens: int = 512) -> float:
        """Consume rate-limit capacity, sleeping only if RPM/TPM bucket is depleted."""
        slept = 0.0
        while True:
            wait_s = 0.0
            with self._lock:
                now = time.monotonic()
                day_now = int(time.time() // 86400)
                if day_now != self._day_epoch:
                    self._day_epoch = day_now
                    self._daily_count = 0
                if self._daily_count >= self.max_rpd:
                    raise RuntimeError(
                        f"Daily RPD budget ({self.max_rpd}) exhausted for free-tier alias"
                    )
                elapsed = max(0.0, now - self._last_refill)
                self._last_refill = now
                self._req_tokens = min(
                    float(self.max_rpm), self._req_tokens + elapsed * (self.max_rpm / 60.0)
                )
                self._tok_tokens = min(
                    float(self.max_tpm), self._tok_tokens + elapsed * (self.max_tpm / 60.0)
                )
                need_tok = float(min(estimated_tokens, self.max_tpm))
                if self._req_tokens >= 1.0 and self._tok_tokens >= need_tok:
                    self._req_tokens -= 1.0
                    self._tok_tokens -= need_tok
                    self._daily_count += 1
                    return slept
                req_wait = (
                    (1.0 - self._req_tokens) / (self.max_rpm / 60.0)
                    if self._req_tokens < 1.0
                    else 0.0
                )
                tok_wait = (
                    (need_tok - self._tok_tokens) / (self.max_tpm / 60.0)
                    if self._tok_tokens < need_tok
                    else 0.0
                )
                wait_s = max(req_wait, tok_wait, 0.05)
            time.sleep(min(wait_s, 2.0))
            slept += min(wait_s, 2.0)


class ExactMatchCache:
    """SQLite exact-match cache keyed by (resolved_model_id, prompt_sha256, input_sha256, epoch_seed)."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS exact_cache (
                    resolved_model_id TEXT NOT NULL,
                    prompt_sha256 TEXT NOT NULL,
                    input_sha256 TEXT NOT NULL,
                    epoch_seed INTEGER NOT NULL,
                    provider TEXT NOT NULL,
                    response_text TEXT NOT NULL,
                    input_tokens INTEGER NOT NULL,
                    cached_tokens INTEGER NOT NULL,
                    output_tokens INTEGER NOT NULL,
                    created_at REAL NOT NULL,
                    PRIMARY KEY (resolved_model_id, prompt_sha256, input_sha256, epoch_seed)
                )
                """
            )
            conn.commit()

    def get(
        self,
        *,
        resolved_model_id: str,
        prompt_sha256: str,
        input_sha256: str,
        epoch_seed: int,
    ) -> dict[str, Any] | None:
        with self._lock, sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                """
                SELECT provider, response_text, input_tokens, cached_tokens, output_tokens
                FROM exact_cache
                WHERE resolved_model_id = ? AND prompt_sha256 = ? AND input_sha256 = ? AND epoch_seed = ?
                """,
                (resolved_model_id, prompt_sha256, input_sha256, epoch_seed),
            ).fetchone()
        if row is None:
            return None
        return {
            "provider": row[0],
            "text": row[1],
            "input_tokens": int(row[2]),
            "cached_tokens": int(row[3]),
            "output_tokens": int(row[4]),
        }

    def put(
        self,
        *,
        resolved_model_id: str,
        prompt_sha256: str,
        input_sha256: str,
        epoch_seed: int,
        provider: str,
        text: str,
        input_tokens: int,
        cached_tokens: int,
        output_tokens: int,
    ) -> None:
        with self._lock, sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO exact_cache (
                    resolved_model_id, prompt_sha256, input_sha256, epoch_seed,
                    provider, response_text, input_tokens, cached_tokens, output_tokens, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    resolved_model_id,
                    prompt_sha256,
                    input_sha256,
                    epoch_seed,
                    provider,
                    text,
                    input_tokens,
                    cached_tokens,
                    output_tokens,
                    time.time(),
                ),
            )
            conn.commit()


class ModelRouter:
    """Direct multi-provider SDK router with alias resolution, caching, pacing, and C6 tracing."""

    def __init__(
        self,
        models_config: ModelsConfig,
        prices: PricesTable,
        *,
        cache_path: Path | None = None,
        tracer: trace.Tracer | None = None,
    ) -> None:
        self.models_config = models_config
        self.prices = prices
        self.cache = ExactMatchCache(cache_path or Path(".holdout_cache/router.sqlite3"))
        self.tracer = tracer or trace.get_tracer("holdout.providers.router")
        self._limiters: dict[str, TokenBucketLimiter] = {}

    @classmethod
    def from_repo_files(
        cls,
        *,
        models_path: Path = Path("models.yaml"),
        prices_path: Path = Path("prices.yaml"),
        cache_path: Path | None = None,
        tracer: trace.Tracer | None = None,
    ) -> ModelRouter:
        return cls(
            ModelsConfig.from_yaml_path(models_path),
            PricesTable.from_yaml_path(prices_path),
            cache_path=cache_path,
            tracer=tracer,
        )

    def resolve_alias(self, alias: str) -> ModelAliasEntry:
        if alias not in self.models_config.aliases:
            raise KeyError(f"Unknown model alias '{alias}' in models.yaml")
        return self.models_config.aliases[alias]

    def _limiter_for(self, alias: str, entry: ModelAliasEntry) -> TokenBucketLimiter:
        if alias not in self._limiters:
            self._limiters[alias] = TokenBucketLimiter(
                max_rpm=entry.max_rpm,
                max_tpm=entry.max_tpm,
                max_rpd=entry.max_rpd,
            )
        return self._limiters[alias]

    def _call_provider(
        self,
        entry: ModelAliasEntry,
        *,
        system_prompt: str,
        user_prompt: str,
        response_schema: dict[str, Any] | None = None,
    ) -> tuple[str, str, int, int, int]:
        is_local_compat = (
            entry.provider == "openai_compat"
            and entry.base_url is not None
            and ("127.0.0.1" in entry.base_url or "localhost" in entry.base_url)
        )
        api_key = os.environ.get(entry.api_key_env or "") if entry.api_key_env else None
        if not api_key and is_local_compat:
            api_key = "ollama"
        if entry.provider != "local" and not api_key:
            raise RuntimeError(
                f"Missing API key env var '{entry.api_key_env}' for provider '{entry.provider}' ({entry.model})"
            )

        if entry.provider == "gemini":
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=api_key)
            cfg_kwargs: dict[str, Any] = {}
            if system_prompt:
                cfg_kwargs["system_instruction"] = system_prompt
            if response_schema is not None:
                cfg_kwargs["response_mime_type"] = "application/json"
                cfg_kwargs["response_json_schema"] = response_schema
            # Gemini 3.5+/3.6+/3.8+/4 deprecate temperature/top_p/top_k; only send if explicitly supported.
            if entry.supports_sampling_params and entry.temperature is not None:
                cfg_kwargs["temperature"] = entry.temperature
            response = client.models.generate_content(
                model=entry.model,
                contents=user_prompt,
                config=types.GenerateContentConfig(**cfg_kwargs),
            )
            usage = getattr(response, "usage_metadata", None)
            in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
            cached_tok = int(getattr(usage, "cached_content_token_count", 0) or 0)
            out_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
            resolved = getattr(response, "model_version", None) or entry.model
            return (response.text or ""), resolved, in_tok, cached_tok, out_tok

        if entry.provider == "anthropic":
            import anthropic

            client_ant = anthropic.Anthropic(api_key=api_key)
            kwargs: dict[str, Any] = {
                "model": entry.model,
                "max_tokens": 1024,
                "messages": [{"role": "user", "content": user_prompt}],
            }
            if system_prompt:
                kwargs["system"] = system_prompt
            if entry.supports_sampling_params and entry.temperature is not None:
                kwargs["temperature"] = entry.temperature
            msg = client_ant.messages.create(**kwargs)
            parts = [
                getattr(b, "text", "") for b in msg.content if getattr(b, "type", "") == "text"
            ]
            in_tok = int(getattr(msg.usage, "input_tokens", 0) or 0)
            cached_tok = int(getattr(msg.usage, "cache_read_input_tokens", 0) or 0)
            out_tok = int(getattr(msg.usage, "output_tokens", 0) or 0)
            return (
                "".join(parts),
                str(getattr(msg, "model", entry.model)),
                in_tok,
                cached_tok,
                out_tok,
            )

        if entry.provider in ("openai", "openai_compat"):
            import openai

            client_oai = openai.OpenAI(api_key=api_key, base_url=entry.base_url, timeout=180.0)
            messages: list[dict[str, str]] = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": user_prompt})
            kwargs_oai: dict[str, Any] = {
                "model": entry.model,
                "messages": messages,
            }
            if entry.supports_sampling_params and entry.temperature is not None:
                kwargs_oai["temperature"] = entry.temperature
            if entry.base_url and ":11434" in entry.base_url:
                kwargs_oai["extra_body"] = {"reasoning": {"effort": "none"}}
            if response_schema is not None:
                kwargs_oai["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "structured_response",
                        "strict": True,
                        "schema": response_schema,
                    },
                }
            if is_local_compat:
                with _LOCAL_COMPAT_LOCK:
                    comp = client_oai.chat.completions.create(**kwargs_oai)
            else:
                comp = client_oai.chat.completions.create(**kwargs_oai)
            content = comp.choices[0].message.content or ""
            usage_oai = getattr(comp, "usage", None)
            in_tok = int(getattr(usage_oai, "prompt_tokens", 0) or 0)
            out_tok = int(getattr(usage_oai, "completion_tokens", 0) or 0)
            details = getattr(usage_oai, "prompt_tokens_details", None)
            cached_tok = int(getattr(details, "cached_tokens", 0) or 0)
            return content, str(getattr(comp, "model", entry.model)), in_tok, cached_tok, out_tok

        raise ValueError(f"Unsupported provider '{entry.provider}' for live remote call")

    def generate(
        self,
        *,
        alias: str,
        system_prompt: str,
        user_prompt: str,
        response_schema: dict[str, Any] | None = None,
        epoch_seed: int = 42,
        run_id: str | None = None,
        case_id: str | None = None,
        use_cache: bool = True,
    ) -> RouterResponse:
        """Route a prompt through C5 alias resolution, exact cache, pacing, and C6 tracing."""
        visited: set[str] = set()
        current_alias: str | None = alias
        last_error: Exception | None = None

        while current_alias and current_alias not in visited:
            visited.add(current_alias)
            entry = self.resolve_alias(current_alias)
            schema_txt = json.dumps(response_schema, sort_keys=True) if response_schema else ""
            prompt_sha = _sha256_text(f"{system_prompt}\n{schema_txt}")
            input_sha = _sha256_text(user_prompt)

            if use_cache:
                cached = self.cache.get(
                    resolved_model_id=entry.model,
                    prompt_sha256=prompt_sha,
                    input_sha256=input_sha,
                    epoch_seed=epoch_seed,
                )
                if cached is not None:
                    cost_usd, cost_inr = self.prices.compute_cost(
                        entry.model,
                        input_tokens=cached["input_tokens"],
                        output_tokens=cached["output_tokens"],
                        cached_tokens=cached["cached_tokens"],
                    )
                    return RouterResponse(
                        alias=current_alias,
                        resolved_model_id=entry.model,
                        provider=cached["provider"],
                        text=cached["text"],
                        input_tokens=cached["input_tokens"],
                        cached_tokens=cached["cached_tokens"],
                        output_tokens=cached["output_tokens"],
                        cost_usd=cost_usd,
                        cost_inr=cost_inr,
                        latency_ms=0.0,
                        cache_hit=True,
                    )

            try:
                t0 = time.perf_counter()
                with start_genai_span(
                    tracer=self.tracer,
                    provider_name=entry.provider,
                    operation_name="chat",
                    request_model=entry.model,
                    run_id=run_id,
                    case_id=case_id,
                ) as span:
                    est_tokens = max(128, (len(system_prompt) + len(user_prompt)) // 4)
                    self._limiter_for(current_alias, entry).acquire(est_tokens)
                    text, resolved_model, in_tok, cached_tok, out_tok = self._call_provider(
                        entry,
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                        response_schema=response_schema,
                    )
                    cost_usd, cost_inr = self.prices.compute_cost(
                        entry.model,
                        input_tokens=in_tok,
                        output_tokens=out_tok,
                        cached_tokens=cached_tok,
                    )
                    record_genai_usage(
                        span,
                        response_model=resolved_model,
                        input_tokens=in_tok,
                        cached_tokens=cached_tok,
                        output_tokens=out_tok,
                        cost_usd=cost_usd,
                        cost_inr=cost_inr,
                    )
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                if use_cache:
                    self.cache.put(
                        resolved_model_id=entry.model,
                        prompt_sha256=prompt_sha,
                        input_sha256=input_sha,
                        epoch_seed=epoch_seed,
                        provider=entry.provider,
                        text=text,
                        input_tokens=in_tok,
                        cached_tokens=cached_tok,
                        output_tokens=out_tok,
                    )
                return RouterResponse(
                    alias=current_alias,
                    resolved_model_id=resolved_model,
                    provider=entry.provider,
                    text=text,
                    input_tokens=in_tok,
                    cached_tokens=cached_tok,
                    output_tokens=out_tok,
                    cost_usd=cost_usd,
                    cost_inr=cost_inr,
                    latency_ms=latency_ms,
                    cache_hit=False,
                )
            except Exception as exc:
                last_error = exc
                current_alias = entry.fallback

        raise RuntimeError(f"All model aliases exhausted starting from '{alias}': {last_error}")
