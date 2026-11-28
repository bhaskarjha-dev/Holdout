# ADR-0001: Toolchain, Packaging, and Custom SDK Model Routing

- **Status:** Accepted (2026-11-28)

## Context

Holdout requires reproducible Python packaging, strict static typing, and reliable routing across free-tier and paid LLM providers (`google-genai`, `anthropic`, `openai`, plus OpenAI-compatible endpoints such as Groq, Mistral, and vLLM) without external proxy bloat or supply-chain exposure. Additionally, late-2026 Gemini releases (`gemini-3.8-flash`, `gemini-3.6-flash`, `gemini-3.5-flash-lite`) deprecate `temperature`/`top_p`/`top_k` sampling arguments and disallow prefilled model turns.

## Decision

1. Package Holdout with Python `>=3.13`, `uv_build`, hash-locked `uv.lock`, `ruff` (`0.17.x`), `pyrefly` (`1.5.x`), `pytest` (`9.2.x`) + `Hypothesis`, `prek`, and `zizmor`.
2. Route model calls directly through a thin custom multi-provider adapter (`src/holdout/providers/router.py`) built strictly on official SDKs (`google-genai`, `anthropic`, `openai`) plus Inspect AI's native provider integration. Do not depend on proxy packages such as `litellm`.
3. Enforce alias capability flags (`supports_sampling_params`) in `models.yaml` so newer Gemini models omit deprecated sampling fields cleanly, backed by thread-safe RPM/TPM/RPD token buckets and an exact-match SQLite cache keyed by `(resolved_model_id, prompt_sha256, input_sha256, epoch_seed)`. Support loopback `openai_compat` endpoints (`http://127.0.0.1:11434/v1`) with `reasoning: {effort: "none"}` for local open-weight GPU evaluation without external credentials.
4. Compute deterministic USD and INR unit costs from committed `prices.yaml`.

## Revisit Trigger

Revisit `supports_sampling_params` defaults or Inspect AI adapter hooks when provider SDK major versions alter request schemas or native structured output parameters.
