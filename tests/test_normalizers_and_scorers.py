"""Tests for RBI/SEBI normalisers, deterministic scorers, and grader invariants."""

from __future__ import annotations

from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st
from inspect_ai import Task
from inspect_ai import eval as inspect_eval
from inspect_ai.dataset import MemoryDataset, Sample

from holdout.normalizers.rbi_sebi import (
    extract_circular_ids,
    fuzzy_similarity,
    normalize_circular_ref,
    normalize_regulatory_text,
    parse_indian_date,
    parse_inr_amount,
    regulatory_match,
)
from holdout.runner.inspect_adapter import fixture_prediction_solver
from holdout.scorers.deterministic import (
    exact_match_scorer,
    normalized_regulatory_scorer,
)


def test_regulatory_normalisers() -> None:
    assert normalize_circular_ref("rbi / 2025 - 26 / 104.") == "RBI/2025-26/104"
    assert extract_circular_ids("See DBOD.No.BP.BC.12 / 21.04.048 / 2015-16") == [
        "DBOD.NO.BP.BC.12/21.04.048/2015-16"
    ]
    assert parse_indian_date("25 February 2016") == parse_indian_date("25/02/2016")
    assert parse_inr_amount("Rs. 2.5 crore") == pytest.approx(25_000_000.0)
    assert parse_inr_amount("INR 250 lakh") == pytest.approx(25_000_000.0)
    assert regulatory_match("\u20b9 2,50,00,000", "2.5 crore")
    assert fuzzy_similarity("RBI/2025-26/104", "RBI / 2025-26 / 104") == pytest.approx(1.0)


@given(s=st.text(min_size=1, max_size=120))
def test_normalize_regulatory_text_idempotent(s: str) -> None:
    once = normalize_regulatory_text(s)
    twice = normalize_regulatory_text(once)
    assert once == twice


def test_deterministic_extraction_scorer_in_inspect(tmp_path: Path) -> None:
    samples = [
        Sample(
            id="r1",
            input="Circular",
            target="RBI/2025-26/104",
            metadata={"fixture_prediction": "RBI / 2025-26 / 104"},
        )
    ]
    logs = inspect_eval(
        Task(
            dataset=MemoryDataset(samples),
            solver=fixture_prediction_solver(),
            scorer=[exact_match_scorer(), normalized_regulatory_scorer()],
        ),
        model="mockllm/model",
        display="none",
        log_dir=str(tmp_path),
    )
    samples_out = logs[0].samples
    assert samples_out is not None
    assert samples_out[0].scores is not None
    assert samples_out[0].scores["normalized_regulatory_scorer"].value == "C"
    assert samples_out[0].scores["exact_match_scorer"].value == "I"
