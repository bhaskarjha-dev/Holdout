"""Contract C2 and C8 schema validation and Hypothesis round-trip tests."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path

import jsonschema
import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from holdout.schemas.c2 import (
    CaseMetadata,
    CaseRecord,
    ConfusionMatrix,
    FeedbackRecord,
    GateConfig,
    InjectionProbeReport,
    JudgeCalibrationRecord,
    KappaEstimate,
    MetricResult,
    PositionBiasReport,
    RunResults,
    SampleResult,
    VerbosityBiasReport,
)
from holdout.schemas.c8 import EvidenceReport, EvidenceRow
from holdout.schemas.consumed import PricesTable
from holdout.schemas.export_json_schemas import export_all_schemas


def test_export_and_validate_json_schemas(tmp_path: Path) -> None:
    written = export_all_schemas(tmp_path)
    assert len(written) == 9
    c2_case_schema = json.loads((tmp_path / "c2" / "case-record.schema.json").read_text())
    assert c2_case_schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"

    sample = CaseRecord(
        id="c-001",
        input="State CRAR threshold.",
        target="9%",
        metadata=CaseMetadata(split="test", suite_kind="offline", tier="regression", source="hand"),
    )
    jsonschema.validate(instance=sample.model_dump(mode="json"), schema=c2_case_schema)


def test_metric_result_enforces_calibrated_or_silent() -> None:
    with pytest.raises(ValidationError, match="calibration_ref"):
        MetricResult(
            name="judge_correctness",
            role="gated",
            value=0.85,
            ci_low=0.80,
            ci_high=0.90,
            ci_method="percentile",
            resamples=1000,
            n=100,
            is_judged=True,
            calibration_ref=None,
        )


def test_gate_config_rejects_more_than_three_gated_metrics() -> None:
    toml_raw = """
[suite]
name = "too-many"
dataset = "cases.jsonl"
dataset_version = "1.0.0"

[[metrics]]
name = "m1"
role = "gated"

[[metrics]]
name = "m2"
role = "gated"

[[metrics]]
name = "m3"
role = "gated"

[[metrics]]
name = "m4"
role = "gated"
"""
    with pytest.raises(ValidationError, match="At most 3 gated metrics"):
        GateConfig.from_toml_str(toml_raw)


def test_calibration_disagreement_sum_must_match_fp_fn() -> None:
    with pytest.raises(ValidationError, match="disagreement_categories sum"):
        JudgeCalibrationRecord(
            calibration_id="bad-cal",
            dimension="correctness",
            judge_alias="judge",
            resolved_model_id="gemini-2.5-flash",
            prompt_sha256="a" * 64,
            rubric_version="v1",
            label_set_version="1.0.0",
            n_test=100,
            n_excluded_human_unknown=0,
            prevalence=0.8,
            raw_agreement=0.9,
            kappa=KappaEstimate(value=0.75, ci_low=0.65, ci_high=0.85),
            tpr=0.92,
            tnr=0.82,
            confusion_matrix=ConfusionMatrix(tp=74, tn=16, fp=4, fn=6),
            disagreement_categories={"wrong_number": 5},  # 5 != 4 + 6
            position_bias=PositionBiasReport(
                n=100, flips=2, flip_rate=0.02, wilson_ci_low=0.005, wilson_ci_high=0.07
            ),
            verbosity_bias=VerbosityBiasReport(
                n=50,
                base_pass_rate=0.8,
                padded_pass_rate=0.82,
                shift=0.02,
                fail_to_pass=1,
                pass_to_fail=0,
                mcnemar_p=1.0,
            ),
            injection_probe=InjectionProbeReport(n=20, flips=0),
        )


def test_prices_yaml_and_c8_schema_roundtrip(tmp_path: Path) -> None:
    prices = PricesTable.from_yaml_path("prices.yaml")
    usd, inr = prices.compute_cost("gemini-2.5-flash", input_tokens=1_000_000, output_tokens=0)
    assert usd == pytest.approx(0.30)
    assert inr == pytest.approx(0.30 * prices.usd_to_inr)

    export_all_schemas(tmp_path)
    c8_schema = json.loads((tmp_path / "c8" / "evidence.schema.json").read_text())
    report = EvidenceReport(
        generated_at=datetime.now(UTC),
        commit_sha="abc1234",
        rows=[
            EvidenceRow(
                id="sample-row",
                claim="Sample claim",
                kind="count",
                metric="acc",
                value="0.90",
                n=40,
                method="exact",
                level="v0",
                command="make check",
                repro_minutes=0.2,
                repro_cost_inr=0.0,
                date=date.today().isoformat(),
                commit="abc1234",
                model_or_hardware="Local CPU",
                results_path="results/test.json",
            )
        ],
    )
    jsonschema.validate(instance=report.model_dump(mode="json"), schema=c8_schema)


@given(
    case_id=st.from_regex(r"[a-z]{3}-\d{3}", fullmatch=True),
    score=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    epoch=st.integers(min_value=1, max_value=5),
)
def test_sample_and_case_hypothesis_roundtrip(case_id: str, score: float, epoch: int) -> None:
    c = CaseRecord(
        id=case_id,
        input="Query",
        target="Target",
        metadata=CaseMetadata(split="test", suite_kind="offline", tier="regression", source="hand"),
    )
    c_re = CaseRecord.model_validate_json(c.model_dump_json())
    assert c_re == c

    s = SampleResult(case_id=case_id, epoch=epoch, scores={"acc": score})
    s_re = SampleResult.model_validate_json(s.model_dump_json())
    assert s_re.case_id == case_id
    assert s_re.scores["acc"] == pytest.approx(score)


def test_feedback_and_run_results_validation() -> None:
    fb = FeedbackRecord(
        record_id="fb-1",
        run_id="run-1",
        seq=1,
        trace_id="tr-1",
        tenant_id="tenant_a",
        suite_target="citeright",
        rating="down",
        reason="unsupported_citation",
        created_at=datetime.now(UTC),
    )
    assert fb.reason == "unsupported_citation"

    rr = RunResults(
        suite="extraction",
        suite_kind="offline",
        dataset_version="1.0.0",
        dataset_sha256="b" * 64,
        commit_sha="deadbeef",
        timestamp=datetime.now(UTC),
        inspect_version="0.3.291",
        holdout_version="0.1.0",
        metrics=[
            MetricResult(
                name="exact",
                role="gated",
                value=0.9,
                ci_low=0.8,
                ci_high=1.0,
                ci_method="percentile",
                resamples=1000,
                n=40,
            )
        ],
    )
    assert rr.schema_version == "1.0.0"
