"""Unified Inspect AI scorers for deterministic, calibrated-judge, and C4 trajectory checks."""

from holdout.scorers.c4_trajectory import c4_trajectory_scorer, validate_c4_trajectory
from holdout.scorers.calibrated_judge import (
    JUDGE_PROMPTS,
    RUBRIC_VERSION,
    CalibrationError,
    calibrated_judge_scorer,
    judge_prompt_sha256,
    load_verified_calibration,
    spotlight_candidate_text,
)
from holdout.scorers.deterministic import (
    clause_recall_at_k,
    exact_match_scorer,
    fuzzy_match_scorer,
    indiafinbench_strict_match,
    indiafinbench_strict_scorer,
    normalized_regulatory_scorer,
)

__all__ = [
    "JUDGE_PROMPTS",
    "RUBRIC_VERSION",
    "CalibrationError",
    "c4_trajectory_scorer",
    "calibrated_judge_scorer",
    "clause_recall_at_k",
    "exact_match_scorer",
    "fuzzy_match_scorer",
    "indiafinbench_strict_match",
    "indiafinbench_strict_scorer",
    "judge_prompt_sha256",
    "load_verified_calibration",
    "normalized_regulatory_scorer",
    "spotlight_candidate_text",
    "validate_c4_trajectory",
]
