"""Export Draft 2020-12 JSON Schemas for Contract C2 and Contract C8."""

from __future__ import annotations

import json
from pathlib import Path

from holdout.schemas.c2 import (
    CaseRecord,
    DatasetCard,
    FeedbackRecord,
    HumanLabelRecord,
    JudgeCalibrationRecord,
    JudgeVerdictRecord,
    RunResults,
    SampleResult,
)
from holdout.schemas.c8 import EvidenceReport


def export_all_schemas(contracts_dir: Path) -> list[Path]:
    """Generate canonical Draft 2020-12 JSON Schema files under contracts/c2 and contracts/c8."""
    written: list[Path] = []
    c2_models = {
        "case-record.schema.json": CaseRecord,
        "dataset-card.schema.json": DatasetCard,
        "human-label.schema.json": HumanLabelRecord,
        "judge-verdict.schema.json": JudgeVerdictRecord,
        "judge-calibration.schema.json": JudgeCalibrationRecord,
        "feedback-record.schema.json": FeedbackRecord,
        "run-results.schema.json": RunResults,
        "sample-result.schema.json": SampleResult,
    }
    c2_dir = contracts_dir / "c2"
    c2_dir.mkdir(parents=True, exist_ok=True)
    for filename, model in c2_models.items():
        schema = model.model_json_schema()
        schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
        out_path = c2_dir / filename
        out_path.write_text(json.dumps(schema, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        written.append(out_path)

    c8_dir = contracts_dir / "c8"
    c8_dir.mkdir(parents=True, exist_ok=True)
    c8_schema = EvidenceReport.model_json_schema()
    c8_schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
    c8_path = c8_dir / "evidence.schema.json"
    c8_path.write_text(json.dumps(c8_schema, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    written.append(c8_path)
    return written


if __name__ == "__main__":
    export_all_schemas(Path("contracts"))
