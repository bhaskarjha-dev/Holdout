"""Integration test for extraction suite in Inspect AI."""

from __future__ import annotations

from pathlib import Path

from holdout.runner.inspect_adapter import fixture_prediction_solver, run_suite_with_inspect
from holdout.scorers.deterministic import normalized_regulatory_scorer


def test_extraction_suite(tmp_path: Path) -> None:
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
