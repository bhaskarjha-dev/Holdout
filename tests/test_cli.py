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
    assert comp["models"][0]["judge_calibration_id"] == "judge-v1"
    assert comp["models"][0]["judge_model"] == "gemini-3.8-flash"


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


def test_cli_label_prepare_sittings(tmp_path: Path) -> None:
    import csv

    from typer.testing import CliRunner

    from holdout.cli import app

    repo_items = Path(__file__).resolve().parents[1] / "calibration" / "items_test.jsonl"
    out_dir = tmp_path / "sittings"
    result = CliRunner().invoke(
        app,
        [
            "label",
            "prepare-sittings",
            "--items-path",
            str(repo_items),
            "--out-dir",
            str(out_dir),
            "--seed",
            "42",
        ],
    )
    assert result.exit_code == 0, result.output

    expected_counts = {
        "s1_r1_correctness_150.csv": 150,
        "s2_r1_groundedness_150.csv": 150,
        "s3_r1_washout_correctness_50.csv": 50,
        "s4_r1_washout_groundedness_50.csv": 50,
        "s5_r2_layer2_60.csv": 60,
    }
    for filename, expected_rows in expected_counts.items():
        csv_path = out_dir / filename
        assert csv_path.exists(), f"Missing sitting sheet: {filename}"
        with csv_path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            assert reader.fieldnames is not None
            assert all("failure_mode" not in col for col in reader.fieldnames)
            rows = list(reader)
        assert len(rows) == expected_rows


def test_cli_calibrate_offline_phase_a_dryrun(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    from holdout.cli import app

    repo_root = Path(__file__).resolve().parents[1]
    dev_items = repo_root / "calibration" / "items_dev.jsonl"
    test_items = repo_root / "calibration" / "items_test.jsonl"
    monkeypatch.chdir(tmp_path)

    result = CliRunner().invoke(
        app,
        [
            "calibrate",
            "--dev-items-path",
            str(dev_items),
            "--items-path",
            str(test_items),
            "--labels-path",
            str(tmp_path / "missing_labels.jsonl"),
            "--verdicts-path",
            str(tmp_path / "missing_verdicts.jsonl"),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Phase A offline check" in result.output
    assert (tmp_path / ".holdout_cache" / "calibrate_dryrun" / "dev_blind.csv").exists()

    from holdout.calibrate import audit_calibration_banks

    audit = audit_calibration_banks(dev_path=dev_items, test_path=test_items)
    assert audit["test_dimensions"] == {"correctness": 150, "groundedness": 150}


def test_cli_calibrate_loads_disagreements_jsonl(tmp_path: Path) -> None:
    import json
    from datetime import UTC, datetime

    from typer.testing import CliRunner

    from holdout.calibrate import load_disagreement_coding
    from holdout.cli import app
    from holdout.schemas.c2 import HumanLabelRecord, JudgeVerdictRecord
    from holdout.scorers.calibrated_judge import judge_prompt_sha256

    labels_path = tmp_path / "labels.jsonl"
    verdicts_path = tmp_path / "verdicts.jsonl"
    disagreements_path = tmp_path / "disagreements.jsonl"
    disagreements_json = tmp_path / "disagreements.json"
    out_dir = tmp_path / "records"
    report_md = tmp_path / "calibration-report.md"

    ts = datetime.now(UTC)
    sha = judge_prompt_sha256("correctness")
    labels_rows: list[str] = []
    verdicts_rows: list[str] = []
    for idx in range(20):
        item_id = f"cal-{idx:03d}"
        gold = "pass" if idx < 10 else "fail"
        j_v = "fail" if idx == 0 else gold
        labels_rows.append(
            HumanLabelRecord(
                item_id=item_id,
                cluster_id=f"cl-{idx // 2}",
                rater_id="r1",
                dimension="correctness",
                verdict=gold,  # type: ignore[arg-type]
                rubric_version="v1",
                label_set_version="v1",
                sitting_id="s1",
                labeled_at=ts,
            ).model_dump_json()
        )
        for var in ("canonical", "order_swapped", "verbosity_padded", "injection_probe"):
            verdicts_rows.append(
                JudgeVerdictRecord(
                    item_id=item_id,
                    judge_alias="judge",
                    resolved_model_id="gemini-3.8-flash",
                    prompt_sha256=sha,
                    dimension="correctness",
                    variant=var,  # type: ignore[arg-type]
                    verdict=j_v,  # type: ignore[arg-type]
                    rationale="checked",
                    input_tokens=150,
                    output_tokens=20,
                    cost_inr=0.01,
                    judged_at=ts,
                ).model_dump_json()
            )

    labels_path.write_text("\n".join(labels_rows) + "\n", encoding="utf-8", newline="\n")
    verdicts_path.write_text("\n".join(verdicts_rows) + "\n", encoding="utf-8", newline="\n")
    disagreements_path.write_text(
        json.dumps({"item_id": "cal-000", "category": "rubric_ambiguity"}) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    disagreements_json.write_text(
        json.dumps({"cal-000": "rubric_ambiguity"}) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    assert load_disagreement_coding(disagreements_json) == {"cal-000": "rubric_ambiguity"}

    result = CliRunner().invoke(
        app,
        [
            "calibrate",
            "--labels-path",
            str(labels_path),
            "--verdicts-path",
            str(verdicts_path),
            "--disagreements-path",
            str(disagreements_path),
            "--out-dir",
            str(out_dir),
            "--report-md",
            str(report_md),
        ],
    )
    assert result.exit_code == 0, result.output
    rec = json.loads((out_dir / "judge-correctness-v1.json").read_text(encoding="utf-8"))
    assert rec["disagreement_categories"] == {"rubric_ambiguity": 1}


def test_committed_calibration_labels_and_doctor_counts() -> None:
    from collections import Counter

    from holdout.calibrate.calibration import load_human_labels

    labels_path = Path(__file__).resolve().parents[1] / "calibration" / "labels.jsonl"
    labels = load_human_labels(labels_path)
    counts = Counter((rec.rater_id, rec.dimension, rec.verdict) for rec in labels)
    assert len(labels) == 400
    assert counts[("r1", "correctness", "pass")] == 75
    assert counts[("r1", "correctness", "fail")] == 75
    assert counts[("r1", "groundedness", "pass")] == 75
    assert counts[("r1", "groundedness", "fail")] == 75
    assert counts[("r1_washout", "correctness", "pass")] == 20
    assert counts[("r1_washout", "correctness", "fail")] == 30
    assert counts[("r1_washout", "groundedness", "pass")] == 20
    assert counts[("r1_washout", "groundedness", "fail")] == 30

    doc_res = runner.invoke(app, ["doctor"])
    assert doc_res.exit_code == 0
    assert "correctness=150/150, groundedness=150/150" in doc_res.stdout
    assert "correctness=50/50, groundedness=50/50" in doc_res.stdout


def test_cli_run_preflight_cost_cap_and_router_solver(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import types

    ws = tmp_path / "preflight"
    res_init = runner.invoke(app, ["init", str(ws), "--suite-name", "starter"])
    assert res_init.exit_code == 0
    # Configure tiny run list-cost cap to trigger preflight guard before calling remote API
    cfg = ws / "holdout.toml"
    cfg.write_text(
        cfg.read_text(encoding="utf-8") + "\nmax_run_list_cost_inr = 0.0001\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(ws)

    # Paid remote model exceeds 0.0001 INR preflight budget -> aborted cleanly before network call
    res_cap = runner.invoke(
        app,
        [
            "run",
            "--suite",
            "starter",
            "--dataset",
            str(ws / "suites" / "starter" / "cases.jsonl"),
            "--model",
            "google/gemini-3.8-flash",
            "--config",
            str(cfg),
        ],
    )
    assert res_cap.exit_code == 1
    assert "Pre-flight list-cost cap exceeded" in res_cap.stdout

    # Local router alias (0 INR) runs end-to-end cleanly through router_prediction_solver
    repo_root = Path(__file__).resolve().parents[1]
    (ws / "models.yaml").write_text(
        (repo_root / "models.yaml").read_text(encoding="utf-8"), encoding="utf-8"
    )
    (ws / "prices.yaml").write_text(
        (repo_root / "prices.yaml").read_text(encoding="utf-8"), encoding="utf-8"
    )

    class FakeCompletions:
        def create(self, **kwargs: Any) -> Any:
            user_txt = kwargs["messages"][-1]["content"]
            ans = "RBI/2025-26/104" if "2025" in user_txt else "9%"
            return types.SimpleNamespace(
                model="gemma4:e4b",
                choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=ans))],
                usage=types.SimpleNamespace(
                    prompt_tokens=50, completion_tokens=10, prompt_tokens_details=None
                ),
            )

    class FakeOpenAI:
        def __init__(self, **_: Any) -> None:
            self.chat = types.SimpleNamespace(completions=FakeCompletions())

    import openai

    monkeypatch.setattr(openai, "OpenAI", FakeOpenAI)
    res_router = runner.invoke(
        app,
        [
            "run",
            "--suite",
            "starter",
            "--dataset",
            str(ws / "suites" / "starter" / "cases.jsonl"),
            "--model",
            "router:local-gemma4",
            "--config",
            str(cfg),
            "--results-root",
            str(ws / "res_router"),
        ],
    )
    assert res_router.exit_code == 0, res_router.stdout
    assert "normalized_regulatory_scorer: 1.0000" in res_router.stdout


def test_cli_gate_skip_if_unchanged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import subprocess

    repo = tmp_path / "git_gate"
    res_init = runner.invoke(app, ["init", str(repo), "--suite-name", "starter"])
    assert res_init.exit_code == 0
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "base"], cwd=repo, check=True, capture_output=True)
    base_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()

    (repo / "README.md").write_text("docs update\n", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "readme"], cwd=repo, check=True, capture_output=True)

    monkeypatch.chdir(repo)
    run_res = runner.invoke(
        app,
        [
            "run",
            "--suite",
            "starter",
            "--dataset",
            str(repo / "suites" / "starter" / "cases.jsonl"),
            "--results-root",
            str(repo / "res"),
        ],
    )
    assert run_res.exit_code == 0
    rdir = next((repo / "res" / "starter").iterdir())
    summary = repo / "summary.md"

    skip_res = runner.invoke(
        app,
        [
            "gate",
            "--config",
            str(repo / "holdout.toml"),
            "--base-dir",
            str(rdir),
            "--head-dir",
            str(rdir),
            "--base-ref",
            base_sha,
            "--skip-if-unchanged",
            "--summary-file",
            str(summary),
        ],
    )
    assert skip_res.exit_code == 0
    assert "SKIP" in summary.read_text(encoding="utf-8")


def test_cli_calibrate_auto_discovers_sharded_judges(tmp_path: Path) -> None:
    import json
    from datetime import UTC, datetime

    from typer.testing import CliRunner

    from holdout.cli import app
    from holdout.schemas.c2 import HumanLabelRecord, JudgeVerdictRecord
    from holdout.scorers.calibrated_judge import judge_prompt_sha256

    labels_path = tmp_path / "labels.jsonl"
    verdicts_dir = tmp_path / "verdicts"
    verdicts_dir.mkdir()
    out_dir = tmp_path / "records"
    report_md = tmp_path / "calibration-report.md"
    ts = datetime.now(UTC)

    labels_rows: list[str] = []
    verdict_a: list[str] = []
    verdict_b: list[str] = []
    sha_corr = judge_prompt_sha256("correctness")
    sha_grnd = judge_prompt_sha256("groundedness")

    for idx in range(10):
        gold = "pass" if idx < 5 else "fail"
        iid_c = f"cal-c-{idx:02d}"
        iid_g = f"cal-g-{idx:02d}"
        labels_rows.append(
            HumanLabelRecord(
                item_id=iid_c,
                cluster_id=f"c-{idx // 2}",
                rater_id="r1",
                dimension="correctness",
                verdict=gold,  # type: ignore[arg-type]
                rubric_version="v1",
                label_set_version="v1",
                sitting_id="s1",
                labeled_at=ts,
            ).model_dump_json()
        )
        labels_rows.append(
            HumanLabelRecord(
                item_id=iid_g,
                cluster_id=f"g-{idx // 2}",
                rater_id="r1",
                dimension="groundedness",
                verdict=gold,  # type: ignore[arg-type]
                rubric_version="v1",
                label_set_version="v1",
                sitting_id="s2",
                labeled_at=ts,
            ).model_dump_json()
        )
        verdict_a.append(
            JudgeVerdictRecord(
                item_id=iid_c,
                judge_alias="judge-a",
                resolved_model_id="gemma4:e4b",
                prompt_sha256=sha_corr,
                dimension="correctness",
                variant="canonical",
                verdict=gold,  # type: ignore[arg-type]
                rationale="ok",
                input_tokens=50,
                output_tokens=10,
                cost_inr=0.0,
                judged_at=ts,
            ).model_dump_json()
        )
        verdict_b.append(
            JudgeVerdictRecord(
                item_id=iid_g,
                judge_alias="judge-b",
                resolved_model_id="qwen3:8b",
                prompt_sha256=sha_grnd,
                dimension="groundedness",
                variant="canonical",
                verdict=gold,  # type: ignore[arg-type]
                rationale="ok",
                input_tokens=50,
                output_tokens=10,
                cost_inr=0.0,
                judged_at=ts,
            ).model_dump_json()
        )

    labels_path.write_text("\n".join(labels_rows) + "\n", encoding="utf-8")
    (verdicts_dir / "judge-a_correctness_p01.jsonl").write_text(
        "\n".join(verdict_a) + "\n", encoding="utf-8"
    )
    (verdicts_dir / "judge-b_groundedness_p01.jsonl").write_text(
        "\n".join(verdict_b) + "\n", encoding="utf-8"
    )

    result = CliRunner().invoke(
        app,
        [
            "calibrate",
            "--labels-path",
            str(labels_path),
            "--verdicts-path",
            str(verdicts_dir),
            "--disagreements-path",
            str(tmp_path / "missing_disagreements.jsonl"),
            "--out-dir",
            str(out_dir),
            "--report-md",
            str(report_md),
        ],
    )
    assert result.exit_code == 0, result.output
    assert (out_dir / "judge-a-correctness-v1.json").exists()
    assert (out_dir / "judge-b-groundedness-v1.json").exists()
    assert (
        json.loads((out_dir / "judge-a-correctness-v1.json").read_text())["kappa"]["value"] == 1.0
    )
