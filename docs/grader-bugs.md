# Grader Bug Log

> Every defect discovered in deterministic graders, normalisers, or judge scoring pipelines, how it was caught, and the regression test preventing recurrence.

## GB-001: Stage-4 span containment and Stage-2 numeric rules matched negated predictions

- **Component:** `src/holdout/scorers/deterministic.py` (`indiafinbench_strict_match`)
- **Discovery method:** Edge-case adversarial test comparing negated answers against concise reference targets.
- **Defect:** When the reference target was a short phrase (`<= 6` tokens, e.g., `"15 days"`), Stage-2 single-number matching and Stage-4 substring containment matched `"No, it is not 15 days"` as `CORRECT` because Stage 2 executed before Stage 4's negation check.
- **Fix:** Moved the leading negation-reversal guard (`no`, `not`, `never`, `false`, `neither`) ahead of Stages 2, 3, and 4 so negated predictions never short-circuit to `CORRECT` against positive references.
- **Regression test:** `tests/test_normalizers_and_scorers.py::test_indiafinbench_negation_not_matched`

## GB-002: Numeric INR equivalence over-matched across unrelated multi-sentence prose

- **Component:** `src/holdout/normalizers/rbi_sebi.py` (`regulatory_match`)
- **Discovery method:** Hypothesis fuzzing of numeric amounts embedded inside distinct regulatory sentences.
- **Defect:** Comparing `parse_inr_amount(pred) == parse_inr_amount(target)` across unconstrained long responses matched two sentences arguing opposite rules whenever both happened to cite `"Rs. 50 lakh"`.
- **Fix:** Restricted standalone numeric, date, and circular-ID equivalence shortcuts in `regulatory_match` to concise extracted fields (`<= 12` tokens for INR, `<= 8` tokens for dates/circulars), requiring full normalized string parity on longer passages.
- **Regression test:** `tests/test_normalizers_and_scorers.py::test_long_contradictory_prose_not_matched_by_amount`

## GB-003: Ambiguous judge `"unknown"` verdicts omitted from confusion denominator

- **Component:** `src/holdout/calibrate/calibration.py` (`compute_calibration_dossier`)
- **Discovery method:** Calibration invariant review comparing human-excluded unknowns vs judge abstentions.
- **Defect:** Dropping items where the judge returned `"unknown"` inflated raw agreement and masked prompt ambiguity.
- **Fix:** Retained every non-unknown human item in the denominator, coerced judge `"unknown"` verdicts to `"fail"` in the binary confusion matrix, and tracked `judge_unknown_counted_fail` explicitly on `ConfusionMatrix`.
- **Regression test:** `tests/test_calibration_and_power.py::test_judge_unknown_counted_as_fail`

## GB-004: Truncated Inspect AI error logs emitted partial metrics with exit code 0

- **Component:** `src/holdout/runner/inspect_adapter.py` (`run_suite_with_inspect`)
- **Discovery method:** Live 406-item `IndiaFinBench` execution interrupted mid-run by a local inference transport disconnect at sample 97.
- **Defect:** `inspect_ai.eval()` returned an `EvalLog` with `status == "error"` and completed sample subsets (`n=77` / `n=96`), and `run_suite_with_inspect` serialized partial `results.json` and exited `0` without checking `reloaded_log.status`.
- **Fix:** Validate `reloaded_log.status == "success"` before converting to Contract C2 artifacts, raising `RuntimeError` with the underlying failure message on any incomplete or errored run.
- **Regression test:** `tests/test_suites_exporters_and_online.py::test_run_suite_with_inspect_rejects_error_log`
