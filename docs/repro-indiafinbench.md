# IndiaFinBench Reproduction Protocol (`arXiv:2604.19298`)

## 1. Pre-Committed Study Protocol

- **Paper:** *Scoring-Rule Sensitivity in LLM Evaluation: Evidence from Indian Financial Regulatory Text* (`arXiv:2604.19298`)
- **Dataset:** `Rajveer-code/IndiaFinBench` pinned to revision `716228cefa5d3282c01cc8f282f70d9325065751` (406 expert-annotated QA items: `dev = 82`, `test = 324`; task types: `regulatory_interpretation = 174`, `numerical_reasoning = 92`, `temporal_reasoning = 78`, `contradiction_detection = 62`).
- **Task Implementation:** `src/holdout/suites/indiafinbench.py` (`indiafinbench_task`) running inside Inspect AI (`0.3.291`).

## 2. Scoring Regimes & Claims Tested

1. **Strict 4-Stage Pipeline (`indiafinbench_strict_scorer`):** Exact case/whitespace-folded normalized equality, INR unit and numeric equivalence, canonical Indian date and RBI/SEBI circular ID match, and negation-guarded short-span containment (`<= 6` tokens).
2. **Calibrated Cross-Model Judge (`calibrated_judge_scorer`):** Semantic correctness evaluated by an independent calibrated judge gated behind `JudgeCalibrationRecord` (`kappa >= 0.70`, `95% CI LB >= 0.60`, spotlighting over `<UNTRUSTED_CANDIDATE_OUTPUT>`).
3. **Rank-Instability & Self-Preference Checks:** Measures rank correspondence (`Spearman rho`) between strict and judge regimes across systems via `holdout repro-indiafinbench`, plus symmetric same-family vs cross-family judge comparisons (`McNemar` exact test).

## 3. Empirical Cross-Family Results (`n = 406`)

Executed on a local `NVIDIA RTX 3500 Ada Generation Laptop GPU` (`12 GB` VRAM) via Ollama (`0.40.19`) with `OLLAMA_KEEP_ALIVE=-1`, `OLLAMA_NUM_PARALLEL=1`, `reasoning={"effort": "none"}`, and a 2-pass `ExactMatchCache` schedule to eliminate candidate/judge VRAM swaps.

| Candidate System | Strict Score [95% CI] | `gemma4:e4b` Judge [95% CI] | `qwen3:8b` Judge [95% CI] | Strict vs Cross-Judge Gap |
|---|---:|---:|---:|---:|
| `deterministic-baseline` (`extractive_baseline_solver`) | 0.1256 [0.0872, 0.1717] | 0.4064 [0.3396, 0.4737] | 0.2488 [0.1932, 0.3182] | +12.32 pts (`qwen3`) / +28.08 pts (`gemma4`) |
| `gemma4:e4b` | 0.3645 [0.3139, 0.4341] | 0.8448 [0.8033, 0.8828] | 0.8448 [0.7965, 0.8920] | +48.03 pts (`qwen3` cross-judge) |
| `qwen3:8b` | 0.3719 [0.3290, 0.4389] | 0.8768 [0.8266, 0.9273] | 0.8892 [0.8421, 0.9386] | +50.49 pts (`gemma4` cross-judge) |

- **Aggregate Rank Correlation (`results/indiafinbench/repro_comparison.json`):** `Spearman rho = 1.0000` (`p = 0.0000`, `n = 3` cross-family evaluated systems: `deterministic-baseline`, `gemma4:e4b`, `qwen3:8b`).
- **Strict-vs-Judge Magnitude Gap:** Both open-weight models gain roughly `+48` to `+52` percentage points under calibrated semantic judging because multi-sentence answers or valid paraphrases (e.g., phrasing `"At least fifteen crore rupees"` without the exact prefix) fail conservative 4-stage matching while preserving factual equivalence.

### Task-Type Breakdown (Strict / Cross-Family Judge)

| Task Type | `n` | `deterministic-baseline` (`strict` / `qwen3` judge) | `gemma4:e4b` (`strict` / `qwen3` judge) | `qwen3:8b` (`strict` / `gemma4` judge) |
|---|---:|---:|---:|---:|
| `regulatory_interpretation` | 174 | 0.149 / 0.454 | 0.201 / 0.948 | 0.115 / 0.948 |
| `numerical_reasoning` | 92 | 0.043 / 0.109 | 0.261 / 0.630 | 0.359 / 0.761 |
| `temporal_reasoning` | 78 | 0.269 / 0.141 | 0.551 / 0.833 | 0.538 / 0.833 |
| `contradiction_detection` | 62 | 0.000 / 0.016 | 0.742 / 0.887 | 0.903 / 0.903 |

Two scoring-rule reversals appear within categories:
1. On `regulatory_interpretation` (`n = 174`), `qwen3:8b` scores lowest under strict matching (`0.115`, below `deterministic-baseline` at `0.149` and `gemma4:e4b` at `0.201`) due to verbose explanatory phrasing, yet ties `gemma4:e4b` at `0.948` under cross-family judging.
2. On `temporal_reasoning` (`n = 78`), `deterministic-baseline` scores higher under strict matching (`0.269`) than under `qwen3:8b` judging (`0.141`) because raw sentence extracts frequently contain matching surface dates while failing the underlying temporal question.

### Symmetric Self-Preference & Inter-Judge Transfer Checks (`n = 406`)

| Comparison | Judge A Pass Rate | Judge B Pass Rate | Signed Delta | Discordant (`A only` / `B only`) | Exact McNemar `p` |
|---|---:|---:|---:|---:|---:|
| `gemma4:e4b` candidate: `gemma4` (same) vs `qwen3` (cross) | 0.8448 | 0.8448 | +0.0000 | 12 / 12 | 1.0000 |
| `qwen3:8b` candidate: `qwen3` (same) vs `gemma4` (cross) | 0.8892 | 0.8768 | +0.0123 | 9 / 4 | 0.2668 |
| `deterministic-baseline`: `gemma4` vs `qwen3` | 0.4064 | 0.2488 | +0.1576 | 67 / 3 | 0.0000 |

- **Self-Preference Finding:** Neither open-weight family exhibits statistically significant self-preference bias under calibrated binary correctness prompts (`p = 1.0000` for `gemma4:e4b`; `+1.23 pts`, `p = 0.2668` for `qwen3:8b`).
- **Out-of-Distribution Judge Divergence:** Although both `judge-local-gemma4` and `judge-local-qwen3` achieved `kappa = 1.000` on the calibration test bank, they diverge sharply (`+15.76 pts`, `p < 0.0001`) on raw extractive sentence fragments from `deterministic-baseline`, confirming that judge calibration does not silently transfer to out-of-distribution answer styles.

## 4. Token Accounting & Strict-Stage Breakdown

| Component / Run | Input Tokens | Output Tokens | Avg Output Tokens/Item | List Cost (`prices.yaml`) |
|---|---:|---:|---:|---:|
| Candidate `gemma4:e4b` (`n = 406`) | 81,872 | 21,355 | 52.6 | INR 0.00 (local) |
| Candidate `qwen3:8b` (`n = 406`) | 85,098 | 27,989 | 68.9 | INR 0.00 (local) |
| Judge `gemma4:e4b` across 3 systems (`1,218` verdicts) | 608,082 | 76,665 | 62.9 | INR 0.00 (local) |
| Judge `qwen3:8b` across 3 systems (`1,218` verdicts) | 597,361 | 74,507 | 61.2 | INR 0.00 (local) |

Strict 4-stage pass/miss counts (`n = 406` each):
- `deterministic-baseline`: `51` strict passes (`32` span containment, `17` date equiv, `1` INR equiv, `1` circular equiv) vs `355` misses (`98` negation reversal, `257` strict mismatch).
- `gemma4:e4b`: `148` strict passes (`80` span containment, `38` date equiv, `18` INR equiv, `9` exact norm, `3` single num) vs `258` misses (`36` negation reversal, `222` strict mismatch).
- `qwen3:8b`: `151` strict passes (`75` span containment, `39` date equiv, `29` INR equiv, `7` exact norm, `1` single num) vs `255` misses (`26` negation reversal, `229` strict mismatch).

## 5. Running Locally

```bash
make data
make eval SUITE=indiafinbench
```

For live cross-family runs with calibrated local Ollama models (`gemma4:e4b`, `qwen3:8b`) or configured remote endpoints:

```bash
uv run holdout run --suite indiafinbench --dataset .holdout_data/indiafinbench/indiafinbench.jsonl --model router:local-qwen3 --scorer-kind indiafinbench_composite --calibration-path calibration/records/judge-local-gemma4-correctness-v1.json
uv run holdout repro-indiafinbench --runs results/indiafinbench/runs/baseline_qwen3judge/results.json --runs results/indiafinbench/runs/gemma4_qwen3judge/results.json --runs results/indiafinbench/runs/qwen3_gemma4judge/results.json
```

## 6. Deviation & Status Log

- **Offline CI Fallback:** In GitHub Actions or offline environments without local GPU inference or API credentials, `make eval SUITE=indiafinbench` executes the zero-API `deterministic-baseline` (`extractive_baseline_solver`) across all 406 items (or the 12-item smoke slice when `.holdout_data/` is absent) so CI checks remain deterministic and self-contained.
- **Adaptation Note (`GB-001`):** Negation-reversal guard added ahead of Stages 2, 3, and 4 so `"No, it is not <span>"` cannot falsely match short `<span>` targets.
- **Forced-Thinking Exclusion:** Compact forced-CoT models that ignore `reasoning: {"effort": "none"}` (emitting multi-thousand-token `<think>` traces inside `content`) are excluded from strict regulatory scoring and judge roles; `gemma4:e4b` and `qwen3:8b` both honor non-thinking mode cleanly (`52.6` and `68.9` avg output tokens).
