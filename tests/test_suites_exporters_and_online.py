"""Integration tests for standalone suites, IndiaFinBench, online batch, taxonomy, promptfoo, and adoption."""

from __future__ import annotations

import time
from pathlib import Path

from holdout.adoption.checker import check_adoption
from holdout.exporters.promptfoo import export_cases_to_promptfoo
from holdout.online.batch import promote_feedback_batch
from holdout.runner.inspect_adapter import (
    fixture_prediction_solver,
    load_c2_cases,
    run_suite_with_inspect,
)
from holdout.schemas.consumed import ModelsConfig
from holdout.scorers.c4_trajectory import c4_trajectory_scorer
from holdout.scorers.deterministic import (
    clause_recall_at_k,
    indiafinbench_strict_scorer,
    normalized_regulatory_scorer,
)
from holdout.suites.indiafinbench import (
    extractive_baseline_solver,
    spearman_rank_correlation,
)
from holdout.taxonomy.analyzer import analyze_taxonomy


def test_extraction_rag_agent_and_indiafinbench_suites(tmp_path: Path) -> None:
    ext_res, ext_samples, _ = run_suite_with_inspect(
        suite="extraction",
        suite_kind="offline",
        dataset_path=Path("suites/extraction/cases.jsonl"),
        card_path=Path("suites/extraction/dataset-card.json"),
        dataset_version="1.0.0",
        scorers=normalized_regulatory_scorer(),
        solver_impl=fixture_prediction_solver(),
        log_dir=tmp_path / "logs_ext",
        results_root=tmp_path / "results",
        resamples=500,
    )
    assert len(ext_samples) == 40
    assert ext_res.metrics[0].value == 1.0

    rag_res, rag_samples, _ = run_suite_with_inspect(
        suite="rag",
        suite_kind="offline",
        dataset_path=Path("suites/rag/cases.jsonl"),
        card_path=Path("suites/rag/dataset-card.json"),
        dataset_version="1.0.0",
        scorers=clause_recall_at_k(k=5),
        solver_impl=fixture_prediction_solver(),
        log_dir=tmp_path / "logs_rag",
        results_root=tmp_path / "results",
        resamples=500,
    )
    assert len(rag_samples) == 40
    assert rag_res.metrics[0].value == 1.0

    agt_res, agt_samples, _ = run_suite_with_inspect(
        suite="agent",
        suite_kind="agent",
        dataset_path=Path("suites/agent/cases.jsonl"),
        card_path=Path("suites/agent/dataset-card.json"),
        dataset_version="1.0.0",
        scorers=c4_trajectory_scorer(),
        solver_impl=fixture_prediction_solver(),
        epochs=5,
        log_dir=tmp_path / "logs_agt",
        results_root=tmp_path / "results",
        resamples=500,
    )
    assert len(agt_samples) == 50  # 10 tasks x 5 epochs
    assert agt_res.metrics[0].value == 1.0

    ifb_res, ifb_samples, _ = run_suite_with_inspect(
        suite="indiafinbench",
        suite_kind="offline",
        dataset_path=Path("suites/indiafinbench/smoke_cases.jsonl"),
        dataset_version="1.0.0",
        scorers=indiafinbench_strict_scorer(),
        solver_impl=extractive_baseline_solver(),
        log_dir=tmp_path / "logs_ifb",
        results_root=tmp_path / "results",
        resamples=500,
    )
    assert len(ifb_samples) == 12
    assert 0.0 <= ifb_res.metrics[0].value <= 1.0

    rho, _ = spearman_rank_correlation([0.85, 0.72, 0.65, 0.90], [0.70, 0.88, 0.80, 0.75])
    assert -1.0 <= rho <= 1.0


def test_promptfoo_deterministic_export() -> None:
    cases = load_c2_cases(Path("suites/rag/cases.jsonl"))
    models = ModelsConfig.from_yaml_path("models.yaml")
    out1 = export_cases_to_promptfoo(cases, suite_name="rag", models_config=models)
    out2 = export_cases_to_promptfoo(cases, suite_name="rag", models_config=models)
    assert out1 == out2
    assert "google:gemini-3.8-flash" in out1


def test_online_batch_under_five_seconds(tmp_path: Path) -> None:
    t0 = time.perf_counter()
    res, samples, promoted, _ = promote_feedback_batch(
        feedback_path=Path("suites/online/feedback.jsonl"),
        candidate_cases_path=tmp_path / "cand.jsonl",
        results_root=tmp_path / "results",
    )
    elapsed = time.perf_counter() - t0
    assert elapsed < 5.0
    assert len(samples) == 30
    assert len(promoted) == 6
    assert len(res.processed_feedback_ids or []) == 30


def test_taxonomy_and_adoption_fixtures(tmp_path: Path) -> None:
    summary = analyze_taxonomy(
        codes_path=Path("taxonomy/codes.jsonl"),
        codebook_path=Path("taxonomy/codebook.md"),
        suite_paths=[
            Path("suites/extraction/cases.jsonl"),
            Path("suites/rag/cases.jsonl"),
            Path("suites/agent/cases.jsonl"),
        ],
        out_summary_path=tmp_path / "tax.json",
    )
    assert summary.total_traces == 100
    assert summary.hand_annotated >= 30
    assert not summary.undefined_classes
    assert not summary.unmatched_seeded_refs
    assert summary.seeded_cases_matched == 10
    assert summary.washout_n == 25 and summary.washout_kappa is not None

    items, _ = check_adoption(use_fixtures=True, results_root=tmp_path / "results")
    assert len(items) == 3
    assert all(it.passed for it in items)


def test_run_suite_with_inspect_rejects_error_log(tmp_path: Path) -> None:
    import pytest
    from inspect_ai.solver import Solver, TaskState, solver

    @solver
    def _failing_solver() -> Solver:
        async def solve(state: TaskState, generate: object) -> TaskState:
            if state.sample_id == "ext-002":
                raise RuntimeError("simulated mid-run provider failure")
            state.output.completion = "ok"
            return state

        return solve

    with pytest.raises(RuntimeError, match="Inspect AI evaluation failed"):
        run_suite_with_inspect(
            suite="extraction",
            suite_kind="offline",
            dataset_path=Path("suites/extraction/cases.jsonl"),
            dataset_version="1.0.0",
            scorers=indiafinbench_strict_scorer(),
            solver_impl=_failing_solver(),
            log_dir=tmp_path / "logs_err",
            results_root=tmp_path / "results_err",
            resamples=100,
        )
