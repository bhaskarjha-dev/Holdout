# IndiaFinBench Reproduction Protocol (`arXiv:2604.19298`)

## 1. Pre-Committed Study Protocol

- **Paper:** *Scoring-Rule Sensitivity in LLM Evaluation: Evidence from Indian Financial Regulatory Text* (`arXiv:2604.19298`)
- **Dataset:** `Rajveer-code/IndiaFinBench` pinned to revision `716228cefa5d3282c01cc8f282f70d9325065751` (406 expert-annotated QA items: `dev = 82`, `test = 324` across `REG`, `NUM`, `CON`, `TMP`).
- **Task Implementation:** `src/holdout/suites/indiafinbench.py` (`indiafinbench_task`) running inside Inspect AI.

## 2. Scoring Regimes & Claims Tested

1. **Strict 4-Stage Pipeline (`indiafinbench_strict_scorer`):** Exact normalized equality, then INR unit/numeric equivalence, then Indian date & RBI/SEBI circular ID match, and finally negation-guarded short-span containment.
2. **Calibrated Cross-Model Judge (`calibrated_judge_scorer`):** Semantic correctness evaluated by an independent judge family gated behind `JudgeCalibrationRecord` (`kappa >= 0.70`, `CI LB >= 0.60`).
3. **Rank-Instability Check (`spearman_rank_correlation`):** Measures rank correspondence (`Spearman rho`) between strict and judge regimes across models.

## 3. Running Locally

```bash
make data
make eval SUITE=indiafinbench
```

For live LLM runs on free-tier endpoints (`GEMINI_API_KEY` / `GROQ_API_KEY`):

```bash
uv run holdout run --suite indiafinbench --dataset .holdout_data/indiafinbench/indiafinbench.jsonl --model google/gemini-3.8-flash --scorer-kind indiafinbench_strict
```

## 4. Deviation & Status Log

- **Offline Phase-A Baseline:** Without live API keys configured, `make eval SUITE=indiafinbench` executes an extractive zero-API deterministic baseline (`deterministic-baseline`) across all 406 items to verify dataset integrity, `.eval` log extraction, C2 formatting, and strict 4-stage scoring parity before live multi-model Phase-B runs.
- **Adaptation Note:** Negation-reversal guard (`GB-001`) added to Stage 4 containment so `"No, it is not <span >"` cannot falsely match `<span >`.
