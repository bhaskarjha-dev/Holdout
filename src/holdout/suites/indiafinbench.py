"""IndiaFinBench (arXiv 2604.19298) Inspect AI task under ReproLog PROTOCOL.md."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import ChatMessageAssistant
from inspect_ai.scorer import Scorer
from inspect_ai.solver import Solver, generate, solver, system_message
from scipy.stats import spearmanr

from holdout.runner.inspect_adapter import load_c2_cases
from holdout.schemas.c2 import CaseMetadata, CaseRecord
from holdout.scorers.calibrated_judge import calibrated_judge_scorer
from holdout.scorers.deterministic import indiafinbench_strict_scorer

INDIAFINBENCH_DATASET_REPO = "Rajveer-code/IndiaFinBench"
INDIAFINBENCH_DATASET_REV = "716228cefa5d3282c01cc8f282f70d9325065751"

SYSTEM_PROMPT = (
    "You are a financial regulatory analyst specializing in RBI and SEBI regulations. "
    "Answer the question concisely and accurately using only the provided regulatory passage. "
    "When a numeric value, date, or circular threshold is asked, state the exact figure and unit."
)


def parquet_row_to_case(row: dict[str, Any], split: Literal["dev", "test"]) -> CaseRecord:
    """Convert one Rajveer-code/IndiaFinBench Parquet row into a Contract C2 CaseRecord."""
    item_id = str(row["id"])
    task_type = str(row["task_type"])
    difficulty_raw = str(row.get("difficulty", "medium")).lower()
    diff: Literal["easy", "medium", "hard"] = (
        difficulty_raw if difficulty_raw in {"easy", "medium", "hard"} else "medium"  # type: ignore[assignment]
    )
    source_reg = str(row.get("source", "RBI"))
    source_doc = str(row.get("source_document", ""))
    context = str(row.get("context", ""))
    question = str(row.get("question", ""))
    answer = str(row.get("reference_answer", ""))

    prompt = f"Regulatory Passage ({source_reg}):\n{context}\n\nQuestion:\n{question}"
    return CaseRecord(
        id=item_id,
        input=prompt,
        target=answer,
        metadata=CaseMetadata(
            split=split,
            suite_kind="offline",
            tier="regression",
            source=f"indiafinbench:{item_id}",
            failure_class=None,
            tags=[f"task_type:{task_type}", f"regulator:{source_reg}"],
            difficulty=diff,
            cluster=source_doc or None,
            task_type=task_type,
            regulator=source_reg,
            source_document=source_doc,
            context=context,
        ),
    )


def load_indiafinbench_cases(
    *,
    data_jsonl: Path = Path(".holdout_data/indiafinbench/indiafinbench.jsonl"),
    fallback_smoke_jsonl: Path = Path("suites/indiafinbench/smoke_cases.jsonl"),
    split: Literal["dev", "test", "all"] = "all",
) -> list[CaseRecord]:
    """Load 406-item IndiaFinBench JSONL (or smoke fixture if HF cache not fetched yet)."""
    src = data_jsonl if data_jsonl.exists() else fallback_smoke_jsonl
    return load_c2_cases(src, split=None if split == "all" else split)


@solver
def extractive_baseline_solver() -> Solver:
    """Zero-API baseline extracting the best matching sentence from regulatory context."""

    async def solve(state: Any, generate: Any) -> Any:
        _ = generate
        text = state.input_text
        # Extract the passage and question sections cleanly
        q_match = re.search(r"Question:\s*(.+)$", text, flags=re.DOTALL)
        question = q_match.group(1).strip() if q_match else text
        ctx = str(state.metadata.get("context", text))
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", ctx) if s.strip()]
        q_terms = set(re.findall(r"[a-z0-9]{3,}", question.lower()))
        best_sent = sentences[0] if sentences else ""
        best_score = -1
        for sent in sentences:
            s_terms = set(re.findall(r"[a-z0-9]{3,}", sent.lower()))
            overlap = len(q_terms & s_terms)
            if overlap > best_score:
                best_score = overlap
                best_sent = sent
        state.output.completion = best_sent
        state.messages.append(ChatMessageAssistant(content=best_sent))
        return state

    return solve


def spearman_rank_correlation(
    model_scores_a: list[float],
    model_scores_b: list[float],
) -> tuple[float, float]:
    """Compute Spearman rho and p-value comparing strict vs judge model rankings."""
    if len(model_scores_a) < 2 or len(model_scores_a) != len(model_scores_b):
        return 0.0, 1.0
    res = spearmanr(model_scores_a, model_scores_b)
    rho = float(res.statistic)  # type: ignore[union-attr]
    pval = float(res.pvalue)  # type: ignore[union-attr]
    return (0.0 if rho != rho else rho), (1.0 if pval != pval else pval)


@task
def indiafinbench_task(
    *,
    split: Literal["dev", "test", "all"] = "test",
    scoring_mode: Literal["strict", "judge", "composite"] = "strict",
    calibration_path: Path | None = None,
    use_extractive_baseline: bool = False,
    data_jsonl: Path = Path(".holdout_data/indiafinbench/indiafinbench.jsonl"),
) -> Task:
    """Create the IndiaFinBench Inspect AI Task with strict and/or calibrated judge scoring."""
    cases = load_indiafinbench_cases(data_jsonl=data_jsonl, split=split)
    samples = [
        Sample(
            id=c.id,
            input=c.input if isinstance(c.input, str) else json.dumps(c.input),
            target=c.target if isinstance(c.target, (str, list)) else json.dumps(c.target),
            metadata=c.metadata.model_dump(mode="json"),
        )
        for c in cases
    ]

    scorers: list[Scorer] = []
    if scoring_mode in ("strict", "composite"):
        scorers.append(indiafinbench_strict_scorer())
    if scoring_mode in ("judge", "composite"):
        if calibration_path is None:
            raise ValueError("calibration_path is required when scoring_mode uses judge scoring")
        scorers.append(
            calibrated_judge_scorer(calibration_path=calibration_path, dimension="correctness")
        )

    solver_chain: list[Solver] = (
        [extractive_baseline_solver()]
        if use_extractive_baseline
        else [system_message(SYSTEM_PROMPT), generate()]
    )

    return Task(
        dataset=MemoryDataset(samples=samples, name=f"indiafinbench-{split}"),
        solver=solver_chain,
        scorer=scorers[0] if len(scorers) == 1 else scorers,
        name=f"indiafinbench-{scoring_mode}",
    )
