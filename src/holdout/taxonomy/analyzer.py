"""Failure taxonomy validation, saturation bins, washout kappa, and trace:<id> link audit."""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from holdout.runner.inspect_adapter import load_c2_cases
from holdout.stats.inference import cohens_kappa


class TaxonomyRecord(BaseModel):
    """Single coded execution trace in taxonomy/codes.jsonl."""

    trace_id: str = Field(min_length=1)
    suite: Literal["extraction", "rag", "agent", "indiafinbench"]
    annotator_mode: Literal["hand", "axial_assisted"]
    failure_class: str = Field(min_length=1)
    earliest_upstream_failure: str = Field(min_length=1)
    open_note: str = Field(min_length=1)
    washout_failure_class: str | None = None
    seeded_case_id: str | None = None


@dataclass(frozen=True)
class TaxonomySummary:
    """Summary metrics from analyzing 100 coded execution traces."""

    total_traces: int
    hand_annotated: int
    unique_classes: int
    class_counts: dict[str, int]
    saturation_curve: list[dict[str, int]]
    washout_n: int
    washout_kappa: float | None
    seeded_cases_matched: int
    unmatched_seeded_refs: list[str]
    undefined_classes: list[str]


def parse_codebook_classes(codebook_path: Path) -> set[str]:
    """Extract defined failure_class IDs from taxonomy/codebook.md."""
    text = codebook_path.read_text(encoding="utf-8")
    return set(re.findall(r"`([a-z0-9_]+)`", text))


def analyze_taxonomy(
    *,
    codes_path: Path,
    codebook_path: Path,
    suite_paths: list[Path],
    out_summary_path: Path | None = None,
) -> TaxonomySummary:
    """Validate coded traces against codebook.md and suite golden case trace:<id> links."""
    records = [
        TaxonomyRecord.model_validate_json(ln)
        for ln in codes_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    defined = parse_codebook_classes(codebook_path)

    counts: Counter[str] = Counter()
    hand_count = 0
    undefined: set[str] = set()
    seen_classes: set[str] = set()
    saturation: list[dict[str, int]] = []

    wash_a: list[str] = []
    wash_b: list[str] = []

    for idx, rec in enumerate(records, start=1):
        counts[rec.failure_class] += 1
        if rec.failure_class not in defined:
            undefined.add(rec.failure_class)
        if rec.annotator_mode == "hand":
            hand_count += 1
        seen_classes.add(rec.failure_class)
        if idx % 10 == 0 or idx == len(records):
            saturation.append({"traces_reviewed": idx, "unique_classes": len(seen_classes)})
        if rec.washout_failure_class is not None:
            wash_a.append(rec.failure_class)
            wash_b.append(rec.washout_failure_class)

    wash_kappa = cohens_kappa(wash_a, wash_b) if len(wash_a) >= 2 else None

    # Verify trace:<id> links inside suite golden JSONL files
    suite_trace_sources: set[str] = set()
    for sp in suite_paths:
        if sp.exists():
            for case in load_c2_cases(sp):
                if case.metadata.source.startswith("trace:"):
                    suite_trace_sources.add(case.metadata.source.removeprefix("trace:"))

    expected_traces = {r.trace_id for r in records if r.seeded_case_id}
    matched = len(expected_traces & suite_trace_sources)
    unmatched = sorted(expected_traces - suite_trace_sources)

    summary = TaxonomySummary(
        total_traces=len(records),
        hand_annotated=hand_count,
        unique_classes=len(counts),
        class_counts=dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        saturation_curve=saturation,
        washout_n=len(wash_a),
        washout_kappa=round(wash_kappa, 4) if wash_kappa is not None else None,
        seeded_cases_matched=matched,
        unmatched_seeded_refs=unmatched,
        undefined_classes=sorted(undefined),
    )

    if out_summary_path is not None:
        out_summary_path.parent.mkdir(parents=True, exist_ok=True)
        out_summary_path.write_text(
            json.dumps(
                {
                    "total_traces": summary.total_traces,
                    "hand_annotated": summary.hand_annotated,
                    "unique_classes": summary.unique_classes,
                    "class_counts": summary.class_counts,
                    "saturation_curve": summary.saturation_curve,
                    "washout_n": summary.washout_n,
                    "washout_kappa": summary.washout_kappa,
                    "seeded_cases_matched": summary.seeded_cases_matched,
                    "unmatched_seeded_refs": summary.unmatched_seeded_refs,
                    "undefined_classes": summary.undefined_classes,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    return summary


def render_taxonomy_markdown(summary: TaxonomySummary) -> str:
    """Render docs/failure-analysis.md from verified TaxonomySummary."""
    lines = [
        "# Failure Analysis & Taxonomy Report",
        "",
        f"- **Total Coded Traces:** {summary.total_traces}",
        f"- **Hand-Annotated Traces:** {summary.hand_annotated}",
        f"- **Axial Failure Classes:** {summary.unique_classes}",
        "- **Washout Intra-Rater Kappa:** "
        + (
            f"{summary.washout_kappa:.4f} (n={summary.washout_n})"
            if summary.washout_kappa is not None
            else "n/a"
        ),
        f"- **Seeded Golden-Set Links Verified (`trace:<id>`):** {summary.seeded_cases_matched}",
        "",
        "## Category Distribution",
        "",
        "| Failure Class | Count | Share |",
        "|---|---:|---:|",
    ]
    denom = max(1, summary.total_traces)
    for cls_name, cnt in summary.class_counts.items():
        lines.append(f"| `{cls_name}` | {cnt} | {100.0 * cnt / denom:.1f}% |")
    lines.extend(
        ["", "## Saturation Curve", "", "| Traces Reviewed | Unique Classes |", "|---:|---:|"]
    )
    for pt in summary.saturation_curve:
        lines.append(f"| {pt['traces_reviewed']} | {pt['unique_classes']} |")
    lines.append("")
    return "\n".join(lines)
