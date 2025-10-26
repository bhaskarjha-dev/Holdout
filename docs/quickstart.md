# Quick-Start Guide (< 10 Minutes)

## 1. Install Holdout

```bash
uv add --dev holdout
```

Or run directly in this repository:

```bash
uv sync --dev --python 3.13
```

## 2. Scaffold a Suite & Gate

```bash
uv run holdout init . --suite-name starter
```

This creates `holdout.toml`, `suites/starter/cases.jsonl`, and `.github/workflows/holdout-gate.yml`.

## 3. Run Baseline Evaluation & Check Gate

```bash
uv run holdout run --suite starter --results-root results_base
uv run holdout run --suite starter --results-root results_head
uv run holdout gate --config holdout.toml --base-dir results_base/starter/<run> --head-dir results_head/starter/<run>
```

## 4. Automated Verification

Run `make quickstart` to time a clean temporary-workspace onboarding run from `holdout init` through `holdout gate`.
