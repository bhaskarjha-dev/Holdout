# Holdout Architecture

## Overview

Holdout is an evaluation harness and CI merge gate built on Inspect AI (`0.3.29x`). It executes evaluation tasks (`extraction`, `rag`, `agent`, `indiafinbench`, and `online` batch feedback), converts binary `.eval` logs into canonical Contract C2 `results.json` and `samples.jsonl` artifacts, calibrates LLM judges against blind human labels, verifies detection power via Monte Carlo simulation on measured judge noise, and blocks pull requests on statistically significant regressions or safety invariant violations.

## Component Layout

| Module | Responsibility | Contract / Standard |
|---|---|---|
| `src/holdout/schemas/` | Pydantic v2 models & Draft 2020-12 JSON Schema export | C1-C6, C8 |
| `src/holdout/providers/router.py` | Direct multi-provider SDK router (`google-genai`, `anthropic`, `openai`), token-bucket pacing, exact-match SQLite cache | C5 |
| `src/holdout/telemetry.py` | Single pinned OpenTelemetry GenAI semantic conventions adapter (`0.66b2`) and W3C `baggage` propagation | C6 |
| `src/holdout/normalizers/rbi_sebi.py` | Pure-Python NFKC, circular ID, Indian date, and INR lakh/crore normalisers | Domain |
| `src/holdout/scorers/` | Unified Inspect AI `Scorer`s: exact/normalized/fuzzy, `recall@k`, calibrated judge (spotlighting + CI LB guard), C4 trajectory (`pass^k`, approval-before-write) | Inspect AI, C3, C4 |
| `src/holdout/runner/inspect_adapter.py` | C2 JSONL to Inspect `MemoryDataset` loader, task execution, `read_eval_log` conversion, deterministic `prices.yaml` INR cost | C2, C5 |
| `src/holdout/stats/` & `power/` | Paired bootstrap (`10k` resamples, cluster-aware), one-sided 5% sign-flip permutation, exact McNemar, Wilson, Cohen's kappa, Holm control, MDE, 10k-trial simulator | Statistics |
| `src/holdout/calibrate/` | Blind randomized `holdout label` (`r1`, `r1_washout`, `r2`), bias probes, calibration dossier & report | C2 |
| `src/holdout/gate/engine.py` | Base-branch `holdout.toml` integrity, baseline comparability checks, invariants, budgets, Holm-adjusted verdict | C1/C2 Gate |
| `src/holdout/exporters/promptfoo.py` | Deterministic `promptfooconfig.yaml` exporter | Portability |
| `src/holdout/evidence/generator.py` | Contract C8 `evidence.json` validator & `README.md` table renderer | C8 |
