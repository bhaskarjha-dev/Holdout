# Holdout Engineering Design

## 1. Problem Framing

Evaluating LLM and agent workflows by eyeballing a single aggregate mean score against an arbitrary cutoff fails in three systematic ways:

1. **Unpaired Means Mask Regression Variance:** When 8-12% of cases flip across stochastic runs, comparing two unpaired run averages misses a 5-point drop routinely unless suites are sized and paired at the case level.
2. **Uncalibrated Judges Overstate Quality:** Raw agreement hides label imbalance and misses chance-corrected reliability (`Cohen's kappa`), while LLM judges suffer position swaps, verbosity inflation, and instruction-injection susceptibility.
3. **Trial-1 Metrics Conceal Agent Unreliability:** Reporting `pass@1` alone hides multi-run tool flakiness that `pass^k` (`all k trials succeed`) and deterministic trace invariants expose immediately.

## 2. Core System Design

- **Inspect AI Execution Layer:** Reference tasks (`extraction`, `rag`, `agent`, `indiafinbench`) convert canonical JSONL datasets (`Contract C2`) into Inspect `MemoryDataset`s, run deterministic or model solvers across configurable epochs and isolated Docker sandboxes (`suites/agent/compose.yaml` with `network_mode: none`), and normalize binary `.eval` logs into `results.json` + `samples.jsonl`.
- **Calibrated-or-Silent Judging:** Judged scorers (`calibrated_judge_scorer`) refuse to score unless backed by a frozen `JudgeCalibrationRecord` satisfying `kappa >= 0.70`, `95% CI LB >= 0.60`, and matching `(resolved_model_id, prompt_sha256, rubric_version, label_set_version)`. Untrusted candidate text is wrapped with spotlighting delimiters and verified against swapped-order, verbosity-padded, and override-injection variants.
- **Paired Hypothesis Gate & Holm Control:** For every evaluation comparison, deltas `(head_i - base_i)` are averaged per case (with cluster-aware resampling when items share source documents), tested via a one-sided 5% paired sign-flip permutation test and paired bootstrap 95% confidence intervals, and family-wise adjusted across up to 3 `role = "gated"` metrics with Holm-Bonferroni alpha. Analytical `MDE80` warns when suites are under-powered to detect small drops.
- **Security & Base-Branch Integrity:** `holdout gate` reads `holdout.toml` from `--base-ref` to stop pull requests from weakening thresholds, verifies pre-flight list-cost caps (`max_run_list_cost_inr`), supports `relevant_globs` change filtering, pins CI dependencies by hash (`uv.lock`), and executes `action.yml` using full commit-SHA third-party action pins with zero secrets passed on fork PRs.
- **Zero-SaaS Telemetry & Direct SDK Routing (`C5`/`C6`):** `src/holdout/providers/router.py` routes directly across official SDKs (`google-genai`, `anthropic`, `openai`, plus loopback OpenAI-compatible local inference) with token-bucket RPM/TPM/RPD pacing, SQLite exact-match caching, deterministic `prices.yaml` INR accounting, and a single OpenTelemetry `0.66b2` GenAI semantic conventions adapter (`src/holdout/telemetry.py`).

## 3. Risks & Revisit Triggers

| Condition | Mitigation | Revisit Trigger |
|---|---|---|
| High run-to-run discordance widens `MDE80` above 5 pts | Multi-epoch averaging (`epochs = 3` or `5`) and tighter rubric rules | Measured A/A single-epoch discordance > 12% |
| Dev split judge agreement misses `kappa >= 0.70 / LB >= 0.60` | Refine rubric boundaries on dev split (`n = 80`) or switch judge family via `models.yaml` | Dev `kappa < 0.70` before freezing `items_test.jsonl` |
| BCa intervals become unstable on sparse flips | Default paired one-sided 5% sign-flip permutation test for decisions + percentile bootstrap CIs | Empirical multi-site false alarms > 5% |
| GenAI semantic convention draft changes upstream | Confine all OTel attribute keys to `src/holdout/telemetry.py` | Upstream semconv stabilizes past `0.66b2` |

## 4. Glossary

- **A/A comparison:** Paired run of identical inputs and code used to measure empirical false-alarm rates and stochastic discordance.
- **Cohen's kappa (`kappa`):** Chance-corrected inter- or intra-rater agreement reported alongside cluster-bootstrap 95% bounds, prevalence, TPR, and TNR.
- **MDE80:** Minimum detectable regression in percentage points at 80% statistical power given suite size `n`, epoch count, alpha, and observed paired SD.
- **`pass^k`:** Probability that all `k` stochastic trials for an agent task pass without invariant violations.
- **Spotlighting:** Delimiting untrusted candidate completions inside judge prompts to prevent override prompt injection.
