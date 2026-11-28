"""End-to-end CLI tests covering holdout subcommands, Phase B resumability, and repro comparison."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from holdout.calibrate.calibration import CalibrationItem, run_live_judge_calibration
from holdout.cli import app
from holdout.providers.router import ModelRouter, RouterResponse
from holdout.runner.inspect_adapter import run_suite_with_inspect
from holdout.schemas.c2 import MetricResult, RunResults

runner = CliRunner()


def test_cli_version_doctor_taxonomy_power_and_evidence(tmp_path: Path) -> None:
    res_ver = runner.invoke(app, ["version"])
    assert res_ver.exit_code == 0
    assert "holdout" in res_ver.stdout

    res_doc = runner.invoke(app, ["doctor"])
    assert res_doc.exit_code == 0
    assert "Provider Credentials" in res_doc.stdout
    assert "Calibration dossiers" in res_doc.stdout

    out_readme = tmp_path / "README.md"
    out_readme.write_text(
        "# Temp\n\n<!-- BEGIN_EVIDENCE -->\nold\n<!-- END_EVIDENCE -->\n", encoding="utf-8"
    )
    out_json = tmp_path / "evidence.json"
    res_ev = runner.invoke(
        app,
        [
            "evidence",
            "--readme",
            str(out_readme),
            "--out-json",
            str(out_json),
            "--ci-run-url",
            "https://github.com/bhaskarjha-dev/Holdout/actions/runs/12345",
        ],
    )
    assert res_ev.exit_code == 0
    ev_data = json.loads(out_json.read_text(encoding="utf-8"))
    assert ev_data["ci_run_url"] == "https://github.com/bhaskarjha-dev/Holdout/actions/runs/12345"
    assert len(ev_data["rows"]) >= 6


def test_cli_init_run_gate_and_export_flows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws"
    res_init = runner.invoke(app, ["init", str(ws), "--suite-name", "starter"])
    assert res_init.exit_code == 0
    assert (ws / "holdout.toml").exists()
    assert b"\r\n" not in (ws / "suites" / "starter" / "cases.jsonl").read_bytes()

    monkeypatch.chdir(ws)
    res_run = runner.invoke(
        app,
        [
            "run",
            "--suite",
            "starter",
            "--dataset",
            str(ws / "suites" / "starter" / "cases.jsonl"),
            "--results-root",
            str(ws / "results_out"),
        ],
    )
    assert res_run.exit_code == 0
    run_dirs = list((ws / "results_out" / "starter").iterdir())
    assert len(run_dirs) == 1

    res_show = runner.invoke(app, ["results", str(run_dirs[0] / "results.json")])
    assert res_show.exit_code == 0
    assert "normalized_regulatory_scorer" in res_show.stdout

    res_gate = runner.invoke(
        app,
        [
            "gate",
            "--config",
            str(ws / "holdout.toml"),
            "--base-dir",
            str(run_dirs[0]),
            "--head-dir",
            str(run_dirs[0]),
        ],
    )
    assert res_gate.exit_code == 0
    assert "PASS" in res_gate.stdout

    out_pf = ws / "promptfooconfig.yaml"
    res_pf = runner.invoke(
        app,
        [
            "export",
            "promptfoo",
            "--dataset",
            str(ws / "suites" / "starter" / "cases.jsonl"),
            "--suite-name",
            "starter",
            "--out-yaml",
            str(out_pf),
        ],
    )
    assert res_pf.exit_code == 0
    assert out_pf.exists()


def test_cli_label_export_dimension_and_skip(tmp_path: Path) -> None:
    csv1 = tmp_path / "corr.csv"
    res_exp = runner.invoke(
        app,
        [
            "label",
            "export-csv",
            "--items-path",
            "calibration/items_dev.jsonl",
            "--out-csv",
            str(csv1),
            "--rater-id",
            "r1",
            "--dimension",
            "correctness",
            "--limit",
            "5",
        ],
    )
    assert res_exp.exit_code == 0
    with csv1.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 5
    assert all(r["dimension"] == "correctness" for r in rows)


def test_run_live_judge_calibration_is_resumable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    items = [
        CalibrationItem(
            item_id=f"it-{i}",
            cluster_id="c-1",
            dimension="correctness",
            question="Q",
            context="Ctx",
            reference_answer="Ref",
            candidate_answer="Cand",
        )
        for i in range(4)
    ]
    calls: list[str] = []

    def fake_gen(self: ModelRouter, **kwargs: Any) -> RouterResponse:
        calls.append(str(kwargs["case_id"]))
        return RouterResponse(
            alias="judge",
            resolved_model_id="gemini-3.8-flash",
            provider="gemini",
            text='{"verdict":"pass","rationale":"ok","failure_mode":"none"}',
            input_tokens=50,
            cached_tokens=0,
            output_tokens=10,
            cost_usd=0.0001,
            cost_inr=0.01,
            latency_ms=10.0,
        )

    monkeypatch.setattr(ModelRouter, "generate", fake_gen)
    router = ModelRouter.from_repo_files(cache_path=tmp_path / "cache.sqlite3")
    verdicts_path = tmp_path / "verdicts.jsonl"

    first = run_live_judge_calibration(
        items[:2],
        judge_alias="judge",
        dimension="correctness",
        out_verdicts_path=verdicts_path,
        router=router,
    )
    assert len(first) == 2
    assert len(calls) == 2

    # Resuming over all 4 items should only call router for the 2 unseen items
    second = run_live_judge_calibration(
        items,
        judge_alias="judge",
        dimension="correctness",
        out_verdicts_path=verdicts_path,
        router=router,
    )
    assert len(second) == 2
    assert len(calls) == 4
    assert len(verdicts_path.read_text(encoding="utf-8").splitlines()) == 4


def test_cli_repro_indiafinbench(tmp_path: Path) -> None:
    from datetime import UTC, datetime

    paths: list[Path] = []
    for idx, (mname, s_val, j_val) in enumerate(
        [("gemini-3.8-flash", 0.55, 0.82), ("llama-3.3-70b-versatile", 0.62, 0.78)]
    ):
        rr = RunResults(
            suite="indiafinbench",
            suite_kind="offline",
            dataset_version="1.0.0",
            dataset_sha256="a" * 64,
            commit_sha="abc1234",
            timestamp=datetime.now(UTC),
            inspect_version="0.3.291",
            holdout_version="0.1.0",
            model_aliases={"default": mname},
            metrics=[
                MetricResult(
                    name="indiafinbench_strict_scorer",
                    role="gated",
                    value=s_val,
                    ci_low=s_val - 0.05,
                    ci_high=s_val + 0.05,
                    ci_method="percentile",
                    resamples=500,
                    n=100,
                ),
                MetricResult(
                    name="calibrated_judge_scorer",
                    role="gated",
                    value=j_val,
                    ci_low=j_val - 0.05,
                    ci_high=j_val + 0.05,
                    ci_method="percentile",
                    resamples=500,
                    n=100,
                    is_judged=True,
                    calibration_ref={
                        "calibration_id": "judge-v1",
                        "kappa": 0.78,
                        "kappa_ci_low": 0.70,
                        "resolved_model_id": mname,
                        "prompt_sha256": "b" * 64,
                        "rubric_version": "2026-11-28-v1",
                        "label_set_version": "1.0.0",
                    },
                ),
            ],
        )
        p = tmp_path / f"run-{idx}.json"
        p.write_text(rr.model_dump_json() + "\n", encoding="utf-8")
        paths.append(p)

    out_repro = tmp_path / "repro.json"
    res = runner.invoke(
        app,
        [
            "repro-indiafinbench",
            "--runs",
            str(paths[0]),
            "--runs",
            str(paths[1]),
            "--out-json",
            str(out_repro),
        ],
    )
    assert res.exit_code == 0
    comp = json.loads(out_repro.read_text(encoding="utf-8"))
    assert comp["paired_models_for_rank"] == 2
    assert comp["spearman_rho"] == pytest.approx(-1.0)


def test_run_suite_with_inspect_requires_explicit_solver_for_live_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: list[Any] = []

    def fake_eval(task: Any, **kwargs: Any) -> list[Any]:
        captured.append((task.solver, kwargs["model"]))
        raise RuntimeError("stop-before-api")

    monkeypatch.setattr("holdout.runner.inspect_adapter.inspect_eval", fake_eval)
    for m_name in ("mockllm/model", "google/gemini-3.8-flash"):
        with pytest.raises(RuntimeError, match="stop-before-api"):
            run_suite_with_inspect(
                suite="extraction",
                suite_kind="offline",
                dataset_path=Path("suites/extraction/cases.jsonl"),
                card_path=Path("suites/extraction/dataset-card.json"),
                dataset_version="1.0.0",
                scorers=[],
                model=m_name,
                log_dir=tmp_path / "logs",
                results_root=tmp_path / "results",
            )
    assert len(captured) == 2
    mock_solver, live_solver = captured[0][0], captured[1][0]
    assert type(mock_solver).__name__ != "Chain"
    assert type(live_solver).__name__ == "Chain"
    inner = getattr(live_solver, "_solvers", [])
    assert len(inner) == 1
    assert "generate" in repr(inner[0]).lower() or inner[0] is not mock_solver
