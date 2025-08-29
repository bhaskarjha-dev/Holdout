"""Deterministic Inspect AI scorers for Indian regulatory text."""

from __future__ import annotations

from inspect_ai.scorer import CORRECT, INCORRECT, Score, Scorer, Target, accuracy, mean, scorer
from inspect_ai.solver import TaskState

from holdout.normalizers.rbi_sebi import (
    fuzzy_similarity,
    normalize_regulatory_text,
    regulatory_match,
)


def _target_candidates(target: Target) -> list[str]:
    if hasattr(target, "target") and isinstance(target.target, list):
        return list(target.target)
    return [target.text]


@scorer(metrics=[accuracy()])
def exact_match_scorer() -> Scorer:
    """Exact string match against any target candidate after outer whitespace trim."""

    async def score(state: TaskState, target: Target) -> Score:
        pred = state.output.completion.strip()
        cands = [c.strip() for c in _target_candidates(target)]
        matched = pred in cands
        return Score(
            value=CORRECT if matched else INCORRECT,
            answer=pred,
            explanation=f"Exact match against {cands[0]!r}"
            if matched
            else f"Expected {cands[0]!r}",
        )

    return score


@scorer(metrics=[accuracy()])
def normalized_regulatory_scorer() -> Scorer:
    """Domain-normalised match for RBI/SEBI circular IDs, Indian dates, and INR amounts."""

    async def score(state: TaskState, target: Target) -> Score:
        pred = state.output.completion.strip()
        cands = _target_candidates(target)
        matched = any(regulatory_match(pred, c) for c in cands)
        return Score(
            value=CORRECT if matched else INCORRECT,
            answer=pred,
            explanation=(
                f"Normalized regulatory match ({normalize_regulatory_text(pred)})"
                if matched
                else f"Normalized mismatch: got {normalize_regulatory_text(pred)!r}, "
                f"expected {normalize_regulatory_text(cands[0])!r}"
            ),
        )

    return score


@scorer(metrics=[mean()])
def fuzzy_match_scorer(*, threshold: float | None = None) -> Scorer:
    """Normalized difflib similarity score in [0, 1], optionally thresholded."""

    async def score(state: TaskState, target: Target) -> Score:
        pred = state.output.completion.strip()
        cands = _target_candidates(target)
        best = max((fuzzy_similarity(pred, c) for c in cands), default=0.0)
        val = float(1.0 if best >= threshold else 0.0) if threshold is not None else round(best, 4)
        return Score(
            value=val,
            answer=pred,
            explanation=f"Fuzzy similarity={best:.4f}",
        )

    return score
