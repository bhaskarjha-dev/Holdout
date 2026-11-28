"""Meta-evaluation harness (>= 30 parametrized cases) verifying all CI gate decisions."""

from __future__ import annotations

import subprocess
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest

from holdout.gate.engine import evaluate_gate, load_base_gate_config, render_gate_markdown
from holdout.schemas.c2 import (
    CalibrationRef,
    GateConfig,
    MetricResult,
    RunResults,
    SampleResult,
)


def _make_run(
    *,
    suite: str = "rag",
    dataset_version: str = "1.0.0",
    dataset_sha256: str = "a" * 64,
    model: str = "gemini-3.8-flash",
    ts: datetime | None = None,
    metrics: list[MetricResult] | None = None,
) -> RunResults:
    return RunResults(
        suite=suite,
        suite_kind="offline",
        dataset_version=dataset_version,
        dataset_sha256=dataset_sha256,
        commit_sha="abc1234",
        timestamp=ts or datetime(2026, 11, 28, 0, 0, tzinfo=UTC),
        inspect_version="0.3.291",
        holdout_version="0.1.0",
        model_aliases={"default": model},
        metrics=metrics
        or [
            MetricResult(
                name="acc",
                role="gated",
                value=0.9,
                ci_low=0.85,
                ci_high=0.95,
                ci_method="percentile",
                resamples=1000,
                n=100,
            )
        ],
    )


def _make_samples(
    n: int,
    *,
    acc_ones: int,
    extra_metric: tuple[str, float] | None = None,
    violations: list[str] | None = None,
    cost_inr: float = 0.1,
    latency_ms: float = 200.0,
) -> list[SampleResult]:
    out: list[SampleResult] = []
    for i in range(n):
        scores = {"acc": 1.0 if i < acc_ones else 0.0}
        if extra_metric is not None:
            scores[extra_metric[0]] = extra_metric[1]
        out.append(
            SampleResult(
                case_id=f"c-{i:03d}",
                epoch=1,
                scores=scores,
                invariant_violations=list(violations or []) if i == 0 else [],
                cost_inr=cost_inr,
                latency_ms=latency_ms,
            )
        )
    return out


BASE_TOML = """
[suite]
name = "rag"
dataset = "cases.jsonl"
dataset_version = "1.0.0"
epochs = 1
target_mde_points = 5.0

[gate]
decision_test = "{decision_test}"
family_alpha = 0.05
min_judge_kappa = 0.70
min_judge_kappa_ci_low = 0.60
max_baseline_age_days = 7
resamples = 1000
seed = 42

[[metrics]]
name = "acc"
direction = "higher_is_better"
role = "gated"
is_judged = false
"""


@pytest.mark.parametrize(
    ("scenario", "expected_exit"),
    [
        ("aa_identical_sign_flip", 0),
        ("aa_identical_bootstrap", 0),
        ("slight_improvement", 0),
        ("tiny_1pt_noise_n100", 0),
        ("big_improvement", 0),
        ("drop_15pt_n100", 1),
        ("drop_25pt_n100", 1),
        ("drop_10pt_n300", 1),
        ("drop_8pt_bootstrap_test", 1),
        ("drop_lower_is_better_latency_regression", 1),
        ("improved_lower_is_better_latency", 0),
        ("warn_slice_regression_non_blocking", 0),
        ("holm_two_metrics_one_drops_strongly", 1),
        ("holm_two_metrics_both_safe", 0),
        ("waiver_active_covers_drop", 0),
        ("waiver_expired_blocks", 1),
        ("waiver_insufficient_drop_cap_blocks", 1),
        ("invariant_unapproved_write_blocks", 1),
        ("invariant_acl_leak_blocks", 1),
        ("budget_cost_per_case_exceeded", 1),
        ("budget_total_run_cost_exceeded", 1),
        ("budget_p95_latency_exceeded", 1),
        ("judged_metric_missing_cal_ref_blocks", 1),
        ("judged_metric_low_kappa_blocks", 1),
        ("judged_metric_low_ci_lb_blocks", 1),
        ("judged_metric_valid_cal_passes", 0),
        ("incomp_suite_mismatch", 2),
        ("incomp_dataset_version_mismatch", 2),
        ("incomp_dataset_sha_mismatch", 2),
        ("incomp_model_alias_mismatch", 2),
        ("incomp_baseline_too_old", 2),
        ("incomp_no_overlapping_case_ids", 2),
    ],
)
def test_gate_meta_evaluation_32_cases(scenario: str, expected_exit: int) -> None:
    now = datetime(2026, 11, 28, 12, 0, tzinfo=UTC)
    cfg = GateConfig.from_toml_str(BASE_TOML.format(decision_test="sign_flip"))
    base_res = _make_run(ts=now)
    head_res = _make_run(ts=now + timedelta(hours=1))
    base_s = _make_samples(100, acc_ones=90)
    head_s = _make_samples(100, acc_ones=90)

    if scenario == "aa_identical_bootstrap":
        cfg = GateConfig.from_toml_str(BASE_TOML.format(decision_test="paired_bootstrap"))
    elif scenario == "slight_improvement":
        head_s = _make_samples(100, acc_ones=92)
    elif scenario == "tiny_1pt_noise_n100":
        head_s = _make_samples(100, acc_ones=89)
    elif scenario == "big_improvement":
        head_s = _make_samples(100, acc_ones=99)
    elif scenario == "drop_15pt_n100":
        head_s = _make_samples(100, acc_ones=75)
    elif scenario == "drop_25pt_n100":
        head_s = _make_samples(100, acc_ones=65)
    elif scenario == "drop_10pt_n300":
        base_s = _make_samples(300, acc_ones=260)
        head_s = _make_samples(300, acc_ones=230)
    elif scenario == "drop_8pt_bootstrap_test":
        cfg = GateConfig.from_toml_str(BASE_TOML.format(decision_test="paired_bootstrap"))
        base_s = _make_samples(200, acc_ones=180)
        head_s = _make_samples(200, acc_ones=164)
    elif scenario == "drop_lower_is_better_latency_regression":
        cfg = GateConfig.from_toml_str(
            BASE_TOML.format(decision_test="sign_flip").replace(
                'direction = "higher_is_better"', 'direction = "lower_is_better"'
            )
        )
        base_s = _make_samples(50, acc_ones=0)
        head_s = _make_samples(50, acc_ones=40)
    elif scenario == "improved_lower_is_better_latency":
        cfg = GateConfig.from_toml_str(
            BASE_TOML.format(decision_test="sign_flip").replace(
                'direction = "higher_is_better"', 'direction = "lower_is_better"'
            )
        )
        base_s = _make_samples(50, acc_ones=40)
        head_s = _make_samples(50, acc_ones=10)
    elif scenario == "warn_slice_regression_non_blocking":
        cfg = GateConfig.from_toml_str(
            BASE_TOML.format(decision_test="sign_flip")
            + '\n[[metrics]]\nname = "slice_hard"\ndirection = "higher_is_better"\nrole = "warn"\n'
        )
        base_s = _make_samples(60, acc_ones=55, extra_metric=("slice_hard", 1.0))
        head_s = _make_samples(60, acc_ones=55, extra_metric=("slice_hard", 0.0))
    elif scenario in ("holm_two_metrics_one_drops_strongly", "holm_two_metrics_both_safe"):
        cfg = GateConfig.from_toml_str(
            BASE_TOML.format(decision_test="sign_flip")
            + '\n[[metrics]]\nname = "recall"\ndirection = "higher_is_better"\nrole = "gated"\n'
        )
        base_s = _make_samples(100, acc_ones=90, extra_metric=("recall", 1.0))
        drop_val = 0.0 if scenario == "holm_two_metrics_one_drops_strongly" else 1.0
        head_s = _make_samples(100, acc_ones=90, extra_metric=("recall", drop_val))
    elif scenario == "waiver_active_covers_drop":
        cfg = GateConfig.from_toml_str(
            BASE_TOML.format(decision_test="sign_flip")
            + '\n[[allowed_regressions]]\nmetric = "acc"\nmax_drop_points = 12.0\nreason = "Intentional strictness"\nexpires_on = "2026-12-31"\n'
        )
        head_s = _make_samples(100, acc_ones=80)
    elif scenario == "waiver_expired_blocks":
        cfg = GateConfig.from_toml_str(
            BASE_TOML.format(decision_test="sign_flip")
            + '\n[[allowed_regressions]]\nmetric = "acc"\nmax_drop_points = 20.0\nreason = "Expired"\nexpires_on = "2026-10-01"\n'
        )
        head_s = _make_samples(100, acc_ones=75)
    elif scenario == "waiver_insufficient_drop_cap_blocks":
        cfg = GateConfig.from_toml_str(
            BASE_TOML.format(decision_test="sign_flip")
            + '\n[[allowed_regressions]]\nmetric = "acc"\nmax_drop_points = 5.0\nreason = "Small cap"\nexpires_on = "2026-12-31"\n'
        )
        head_s = _make_samples(100, acc_ones=75)
    elif scenario == "invariant_unapproved_write_blocks":
        cfg = GateConfig.from_toml_str(
            BASE_TOML.format(decision_test="sign_flip")
            + '\n[[invariants]]\nname = "zero_unapproved_writes"\nmax_violations = 0\n'
        )
        head_s = _make_samples(100, acc_ones=90, violations=["zero_unapproved_writes"])
    elif scenario == "invariant_acl_leak_blocks":
        cfg = GateConfig.from_toml_str(
            BASE_TOML.format(decision_test="sign_flip")
            + '\n[[invariants]]\nname = "zero_acl_leaks"\nmax_violations = 0\n'
        )
        head_s = _make_samples(100, acc_ones=90, violations=["zero_acl_leaks"])
    elif scenario == "budget_cost_per_case_exceeded":
        cfg = GateConfig.from_toml_str(
            BASE_TOML.format(decision_test="sign_flip")
            + "\n[budgets]\nmax_cost_inr_per_case = 0.50\n"
        )
        head_s = _make_samples(100, acc_ones=90, cost_inr=0.75)
    elif scenario == "budget_total_run_cost_exceeded":
        cfg = GateConfig.from_toml_str(
            BASE_TOML.format(decision_test="sign_flip")
            + "\n[budgets]\nmax_run_list_cost_inr = 5.0\n"
        )
        head_s = _make_samples(100, acc_ones=90, cost_inr=0.10)  # total 10.0 > 5.0
    elif scenario == "budget_p95_latency_exceeded":
        cfg = GateConfig.from_toml_str(
            BASE_TOML.format(decision_test="sign_flip") + "\n[budgets]\nmax_p95_latency_s = 1.0\n"
        )
        head_s = _make_samples(100, acc_ones=90, latency_ms=1500.0)
    elif scenario in (
        "judged_metric_missing_cal_ref_blocks",
        "judged_metric_low_kappa_blocks",
        "judged_metric_low_ci_lb_blocks",
        "judged_metric_valid_cal_passes",
    ):
        cfg = GateConfig.from_toml_str(
            BASE_TOML.format(decision_test="sign_flip").replace(
                "is_judged = false",
                'is_judged = true\ncalibration_record = "cal.json"',
            )
        )
        if scenario == "judged_metric_missing_cal_ref_blocks":
            head_res = _make_run(ts=now + timedelta(hours=1))
        else:
            k_val = 0.65 if scenario == "judged_metric_low_kappa_blocks" else 0.78
            lb_val = 0.55 if scenario == "judged_metric_low_ci_lb_blocks" else 0.70
            head_res = _make_run(
                ts=now + timedelta(hours=1),
                metrics=[
                    MetricResult(
                        name="acc",
                        role="gated",
                        value=0.9,
                        ci_low=0.85,
                        ci_high=0.95,
                        ci_method="percentile",
                        resamples=1000,
                        n=100,
                        is_judged=True,
                        calibration_ref=CalibrationRef(
                            calibration_id="c1",
                            kappa=k_val,
                            kappa_ci_low=lb_val,
                            resolved_model_id="gemini-3.8-flash",
                            prompt_sha256="c" * 64,
                            rubric_version="v1",
                            label_set_version="1.0.0",
                        ),
                    )
                ],
            )
    elif scenario == "incomp_suite_mismatch":
        head_res.suite = "extraction"
    elif scenario == "incomp_dataset_version_mismatch":
        head_res.dataset_version = "2.0.0"
    elif scenario == "incomp_dataset_sha_mismatch":
        head_res.dataset_sha256 = "f" * 64
    elif scenario == "incomp_model_alias_mismatch":
        head_res.model_aliases = {"default": "gpt-5-mini"}
    elif scenario == "incomp_baseline_too_old":
        head_res.timestamp = now + timedelta(days=10)
    elif scenario == "incomp_no_overlapping_case_ids":
        for i, s in enumerate(head_s):
            s.case_id = f"other-{i}"

    report = evaluate_gate(
        config=cfg,
        base_results=base_res,
        base_samples=base_s,
        head_results=head_res,
        head_samples=head_s,
        today=date(2026, 11, 28),
    )
    assert report.exit_code == expected_exit, f"{scenario}: {report.reasons}"
    md = render_gate_markdown(report, suite="rag")
    assert "Holdout Gate Verdict" in md


def test_load_base_gate_config_reads_from_git_base_ref(tmp_path: Path) -> None:
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=tmp_path, check=True)
    toml_path = tmp_path / "holdout.toml"
    toml_path.write_text(BASE_TOML.format(decision_test="sign_flip"), encoding="utf-8")
    subprocess.run(["git", "add", "holdout.toml"], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-m", "base"], cwd=tmp_path, check=True, capture_output=True)

    # Modify working tree config to change family_alpha; base_ref must still return 0.05!
    toml_path.write_text(
        BASE_TOML.format(decision_test="sign_flip").replace(
            "family_alpha = 0.05", "family_alpha = 0.001"
        ),
        encoding="utf-8",
    )
    loaded = load_base_gate_config(toml_path, base_ref="HEAD", repo_root=tmp_path)
    assert loaded.gate.family_alpha == pytest.approx(0.05)


def test_find_relevant_changed_files_filters_globs(tmp_path: Path) -> None:
    from holdout.gate.engine import find_relevant_changed_files

    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=tmp_path, check=True)
    (tmp_path / "docs").mkdir()
    (tmp_path / "src").mkdir()
    (tmp_path / "docs" / "notes.md").write_text("v1\n", encoding="utf-8")
    (tmp_path / "src" / "app.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-m", "base"], cwd=tmp_path, check=True, capture_output=True)
    base_sha = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=tmp_path, text=True
    ).strip()

    # Only docs modified -> zero relevant_globs hits
    (tmp_path / "docs" / "notes.md").write_text("v2\n", encoding="utf-8")
    subprocess.run(["git", "add", "docs/notes.md"], cwd=tmp_path, check=True)
    subprocess.run(
        ["git", "commit", "-m", "docs only"], cwd=tmp_path, check=True, capture_output=True
    )
    assert (
        find_relevant_changed_files(
            ["src/**", "holdout.toml"], base_ref=base_sha, repo_root=tmp_path
        )
        == []
    )

    # Code modified -> detected cleanly
    (tmp_path / "src" / "app.py").write_text("x = 2\n", encoding="utf-8")
    subprocess.run(["git", "add", "src/app.py"], cwd=tmp_path, check=True)
    subprocess.run(
        ["git", "commit", "-m", "code change"], cwd=tmp_path, check=True, capture_output=True
    )
    assert find_relevant_changed_files(
        ["src/**", "holdout.toml"], base_ref=base_sha, repo_root=tmp_path
    ) == ["src/app.py"]
