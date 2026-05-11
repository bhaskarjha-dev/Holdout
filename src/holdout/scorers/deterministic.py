"""Deterministic Inspect AI scorers and Indian regulatory strict matchers."""

from __future__ import annotations

import json
import re
from typing import Any

from inspect_ai.scorer import CORRECT, INCORRECT, Score, Scorer, Target, accuracy, mean, scorer
from inspect_ai.solver import TaskState

from holdout.normalizers.rbi_sebi import (
    extract_circular_ids,
    fuzzy_similarity,
    normalize_regulatory_text,
    parse_indian_date,
    parse_inr_amount,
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


def indiafinbench_strict_match(prediction: str, reference: str) -> tuple[bool, str]:
    """Four-stage conservative string-matching pipeline aligned with IndiaFinBench.

    Stage 1: Exact case/whitespace-folded normalized text equality.
    Stage 2: Domain numeric/INR unit equivalence (lakh, crore, %, bps).
    Stage 3: Canonical Indian date and RBI/SEBI circular identifier equality.
    Stage 4: Exact short-span containment when reference is concise (<= 6 tokens) and
             prediction does not contain explicit negation reversal.
    """
    pred_clean = normalize_regulatory_text(prediction)
    ref_clean = normalize_regulatory_text(reference)
    if not pred_clean or not ref_clean:
        return False, "stage0:empty"

    # Stage 1: Exact normalized string equality
    if pred_clean == ref_clean:
        return True, "stage1:exact_norm"

    # Guard against leading negation reversal ("No, it is not 15 days" vs "15 days")
    pred_neg = bool(re.search(r"^\s*(no|not|never|false|neither)\b", pred_clean))
    ref_neg = bool(re.search(r"^\s*(no|not|never|false|neither)\b", ref_clean))
    if pred_neg != ref_neg:
        return False, "stage0:negation_reversal"

    # Stage 2: Numeric + INR/percentage equivalence
    pred_inr = parse_inr_amount(prediction)
    ref_inr = parse_inr_amount(reference)
    if pred_inr is not None and ref_inr is not None:
        if ref_inr == 0.0:
            if pred_inr == 0.0:
                return True, "stage2:inr_zero"
        elif abs(pred_inr - ref_inr) / abs(ref_inr) <= 1e-4:
            return True, "stage2:inr_equiv"

    pred_nums = re.findall(r"\b\d+(?:\.\d+)?%?\b", pred_clean)
    ref_nums = re.findall(r"\b\d+(?:\.\d+)?%?\b", ref_clean)
    if (
        len(ref_nums) == 1
        and len(pred_nums) == 1
        and pred_nums[0] == ref_nums[0]
        and len(ref_clean.split()) <= 5
        and len(pred_clean.split()) <= 10
    ):
        return True, "stage2:single_num_match"

    # Stage 3: Date & circular ID equivalence
    pred_date = parse_indian_date(prediction)
    ref_date = parse_indian_date(reference)
    if pred_date is not None and ref_date is not None and pred_date == ref_date:
        return True, "stage3:date_equiv"

    pred_cids = extract_circular_ids(prediction)
    ref_cids = extract_circular_ids(reference)
    if ref_cids and pred_cids == ref_cids:
        return True, "stage3:circular_id_equiv"

    # Stage 4: Concise span containment
    ref_tokens = ref_clean.split()
    if len(ref_tokens) <= 6 and ref_clean in pred_clean:
        return True, "stage4:span_containment"

    return False, "stage4:strict_mismatch"


@scorer(metrics=[accuracy()])
def indiafinbench_strict_scorer() -> Scorer:
    """Inspect AI Scorer applying the 4-stage strict IndiaFinBench scoring rule."""

    async def score(state: TaskState, target: Target) -> Score:
        pred = state.output.completion.strip()
        cands = _target_candidates(target)
        for cand in cands:
            matched, stage = indiafinbench_strict_match(pred, cand)
            if matched:
                return Score(value=CORRECT, answer=pred, explanation=f"Strict match ({stage})")
        return Score(value=INCORRECT, answer=pred, explanation="Strict 4-stage mismatch")

    return score
