"""Contract C8 schemas for evidence.json and README evidence rendering."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

EvidenceKind = Literal[
    "comparison",
    "calibration",
    "power",
    "count",
    "latency",
    "cost",
    "other",
]
EvidenceLevel = Literal["V1", "V2", "V3", "v0"]


class EvidenceRow(BaseModel):
    """Single row in Contract C8 evidence.json."""

    id: str = Field(pattern=r"^[a-z0-9][a-z0-9\-]*$")
    claim: str = Field(min_length=1)
    kind: EvidenceKind
    metric: str = Field(min_length=1)
    value: str = Field(min_length=1)
    ci_low: float | None = None
    ci_high: float | None = None
    n: int = Field(ge=0)
    method: str = Field(min_length=1)
    level: EvidenceLevel
    command: str = Field(min_length=1)
    repro_minutes: float = Field(ge=0.0)
    repro_cost_inr: float = Field(ge=0.0)
    date: str = Field(min_length=1)
    commit: str = Field(min_length=1)
    model_or_hardware: str = Field(min_length=1)
    results_path: str = Field(min_length=1)


class EvidenceReport(BaseModel):
    """Root envelope for Contract C8 evidence.json."""

    schema_version: str = Field(default="1.0.0", pattern=r"^\d+\.\d+\.\d+$")
    project: str = "holdout"
    repository: str = "https://github.com/bhaskarjha-dev/holdout"
    generated_at: datetime
    commit_sha: str = Field(min_length=1)
    ci_run_url: str | None = None
    rows: list[EvidenceRow] = Field(default_factory=list)
