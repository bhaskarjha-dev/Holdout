# Grader Bug Log

> Every defect discovered in deterministic graders, normalisers, or judge scoring pipelines, how it was caught, and the regression test preventing recurrence.

## GB-002: Numeric INR equivalence over-matched across unrelated multi-sentence prose

- **Component:** `src/holdout/normalizers/rbi_sebi.py` (`regulatory_match`)
- **Discovery method:** Hypothesis fuzzing of numeric amounts embedded inside distinct regulatory sentences.
- **Defect:** Comparing `parse_inr_amount(pred) == parse_inr_amount(target)` across unconstrained long responses matched two sentences arguing opposite rules whenever both happened to cite `"Rs. 50 lakh"`.
- **Fix:** Restricted standalone numeric, date, and circular-ID equivalence shortcuts in `regulatory_match` to concise extracted fields (`<= 12` tokens for INR, `<= 8` tokens for dates/circulars), requiring full normalized string parity on longer passages.
- **Regression test:** `tests/test_normalizers_and_scorers.py::test_long_contradictory_prose_not_matched_by_amount`
