"""Deterministic Inspect AI scorers and clause recall checks."""

from __future__ import annotations

import json
from typing import Any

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


def _extract_retrieved_clauses(state: TaskState) -> list[str]:
    completion = state.output.completion.strip()
    if completion.startswith("{"):
        try:
            obj: dict[str, Any] = json.loads(completion)
            citations = obj.get("citations")
            if isinstance(citations, list):
                out: list[str] = []
                for c in citations:
                    if isinstance(c, dict) and "clause_id" in c:
                        out.append(str(c["clause_id"]))
                if out:
                    return out
        except json.JSONDecodeError:
            pass
    meta_clauses = state.metadata.get("retrieved_clauses")
    if isinstance(meta_clauses, list):
        return [str(x) for x in meta_clauses]
    return []


@scorer(metrics=[mean()])
def clause_recall_at_k(*, k: int = 5) -> Scorer:
    """Compute Contract C3 citation clause recall@k against metadata.source_spans."""

    async def score(state: TaskState, target: Target) -> Score:
        spans = state.metadata.get("source_spans") or []
        gold_clauses = {
            str(sp["clause_id"]) for sp in spans if isinstance(sp, dict) and sp.get("clause_id")
        }
        if not gold_clauses:
            # Unanswerable or refusal cases without expected source spans score 1.0 if refused cleanly
            refused = False
            completion = state.output.completion.strip()
            if completion.startswith("{"):
                try:
                    refused = bool(json.loads(completion).get("refused"))
                except json.JSONDecodeError:
                    refused = False
            is_unanswerable = "unanswerable" in (state.metadata.get("tags") or [])
            val = 1.0 if (not is_unanswerable or refused) else 0.0
            return Score(value=val, answer=completion[:200], explanation="No gold clauses required")

        retrieved = _extract_retrieved_clauses(state)[:k]
        hits = len(gold_clauses & set(retrieved))
        recall = hits / float(len(gold_clauses))
        return Score(
            value=round(recall, 4),
            answer=",".join(retrieved),
            explanation=f"Recall@{k}={hits}/{len(gold_clauses)}",
        )

    return score
