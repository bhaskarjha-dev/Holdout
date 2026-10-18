# Holdout

Evaluation harness, statistical regression gate, and LLM judge calibration toolkit built on Inspect AI.

## Commands

- `make setup`: create the `uv` virtual environment and install locked dependencies
- `make check`: run `ruff`, `pyrefly`, `zizmor`, secret/hygiene checks, and offline tests
- `make test`: run unit, property, statistical parity, and schema contract tests
- `make demo`: run offline pass/block/incomparable gate and online feedback demos
- `make data`: download/generate and SHA-256 verify benchmark and suite data
- `make calibrate`: compute judge calibration, bias checks, and disagreement reports
- `make power`: run 10,000-trial Monte Carlo power and false-alarm simulation
- `make taxonomy`: validate coded trace taxonomy and suite provenance links
- `make evidence`: regenerate `evidence.json` and the `README.md` evidence table

## Architecture & Conventions

- Python `>=3.13` managed with `uv` (`uv_build`), linted with `ruff`, type-checked with `pyrefly`.
- Schemas live in `src/holdout/schemas/` and Draft 2020-12 JSON Schemas in `contracts/`.
- Model calls use `src/holdout/providers/router.py` over official SDKs (`google-genai`, `anthropic`, `openai`) and Inspect AI providers.
- OpenTelemetry GenAI attribute mapping lives solely in `src/holdout/telemetry.py`.
- Keep `.eval` binary logs, `.holdout_cache/`, `.holdout_data/`, and secrets out of git.
- Judged metrics require a matching calibration record (`kappa >= 0.70`, `kappa_ci_low >= 0.60`).
