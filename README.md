# Holdout

Evaluation harness, calibrated LLM judges, and paired statistical CI gate built on Inspect AI.

## Evidence Summary

<!-- BEGIN_EVIDENCE -->
_Evidence rows regenerated on verified commit._
<!-- END_EVIDENCE -->

## Why Holdout

Most teams check LLM or agent quality by eyeballing an unpaired mean score against an arbitrary cutoff, relying on uncalibrated judges and single-trial `pass@1`. Holdout puts statistical hypothesis testing and calibration checks in the merge path:

1. **Paired One-Sided 5% CI Gate:** Resamples case-level deltas (`head - base`) via a paired one-sided 5% sign-flip permutation test and paired bootstrap 95% confidence intervals, controlled across up to three gated metrics with Holm-Bonferroni step-down alpha and pre-run minimum detectable effect (`MDE80`) reporting.
2. **Calibrated-or-Silent Judges:** Refuses to score or gate on any judged metric unless a matching `JudgeCalibrationRecord` proves Cohen's `kappa >= 0.70` and 95% cluster-bootstrap lower bound `>= 0.60` alongside TPR, TNR, position-bias, verbosity-bias, and prompt-injection checks.
3. **Unified Inspect AI Scorers & Safety Invariants:** Covers deterministic regulatory normalisers (RBI/SEBI circulars, Indian dates, INR lakh/crore), citation `recall@k`, calibrated correctness/groundedness judges, Contract C4 trajectory invariants (`zero_unapproved_writes`, `zero_acl_leaks`), and multi-epoch `pass@1` / `pass^k` (`epochs = 5`).
4. **Zero Proxy/SaaS Dependencies & Hardened CI:** Uses official provider SDKs (`google-genai`, `anthropic`, `openai`) behind a small alias router with token-bucket pacing, an exact-match SQLite cache, one pinned OpenTelemetry GenAI adapter (`0.66b2`), `promptfoo` export, and a commit-SHA-pinned GitHub Action (`action.yml`).

## Quick Start

```bash
make setup
make check
make demo
make quickstart
```

See [docs/quickstart.md](docs/quickstart.md) for standalone repo setup (`holdout init`, `holdout run`, `holdout gate`), [docs/gate.md](docs/gate.md) for exit codes (`0` pass/warn, `1` block, `2` incomparable), and [docs/architecture.md](docs/architecture.md) for the module map.

## Suites & Workflows

- **Extraction (`suites/extraction/`):** 40 synthetic RBI/SEBI circular extraction cases (`normalized_regulatory_scorer`).
- **RAG (`suites/rag/`):** 40 synthetic Contract C1/C3 retrieval & refusal cases (`clause_recall_at_k`) plus 80-dev / 300-test blind calibration banks (`calibration/`).
- **Agent (`suites/agent/`):** 10 five-epoch compliance-ops tasks (`c4_trajectory_scorer`, `network_mode: none` Docker config).
- **IndiaFinBench (`suites/indiafinbench/`):** 406-item Inspect AI benchmark task (`Rajveer-code/IndiaFinBench`, `arXiv:2604.19298`) implementing strict 4-stage matching vs cross-model judging; see [docs/repro-indiafinbench.md](docs/repro-indiafinbench.md).
- **Online Batch (`suites/online/`):** `holdout online` batch scorer for C2 `FeedbackRecord` logs promoting negative verdicts to `candidate_cases.jsonl` in under 5 seconds.
- **Failure Taxonomy (`taxonomy/`):** 100 coded execution traces (`35` hand-annotated, `10` axial classes, `25`-trace washout) seeding golden cases via `trace:<id>`.

## Boundaries & Non-Claims

- Levels marked `v0` in the evidence table reflect offline deterministic/fixture runs or pre-live-API baselines; live LLM judge calibration (`300` human labels + `100` washout, `LIVE=1`) and live multi-model `IndiaFinBench` runs require configured provider API keys and completed human labeling passes (`holdout label`).
- Second-rater human agreement (`r2`) and external registry listings are reported only after independent completion.
- All tenant names (`tenant_a` through `tenant_e`) and internal compliance records are synthetic test fixtures.
- Minimum detectable effect (`MDE80`) and Monte Carlo power (`>= 80%` detection of a 5-point drop at `<= 5%` false alarms) hold for the stated suite size `n`, epoch count, and measured noise profile; smaller or noisier suites display their wider MDE explicitly.

## Documentation

- [docs/architecture.md](docs/architecture.md): Module architecture and contract boundaries
- [docs/PROCESS.md](docs/PROCESS.md): Spec-first workflow, verification commands, and unaided core modules
- [docs/power-study.md](docs/power-study.md): 10,000-trial Monte Carlo simulation and MDE sweep
- [docs/failure-analysis.md](docs/failure-analysis.md): Coded trace taxonomy and saturation curve
- [docs/repro-indiafinbench.md](docs/repro-indiafinbench.md): IndiaFinBench scoring-rule protocol
- [docs/grader-bugs.md](docs/grader-bugs.md): Documented grader defects and regression tests
- [docs/adr/](docs/adr/): Architecture decision records
