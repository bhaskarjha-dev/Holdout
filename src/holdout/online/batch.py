"""Fast batch FeedbackRecord scorer and candidate golden-set promoter."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from pathlib import Path

import inspect_ai
import numpy as np

import holdout
from holdout.runner.inspect_adapter import current_git_sha, sha256_file, write_run_artifacts
from holdout.schemas.c2 import (
    CaseMetadata,
    CaseRecord,
    FeedbackRecord,
    MetricResult,
    RunResults,
    SampleResult,
)
from holdout.stats.inference import wilson_interval

NEGATIVE_PROMOTE_REASONS = {
    "wrong_conclusion",
    "unsupported_citation",
    "wrong_span",
    "source_out_of_date",
    "wrong_owner",
    "bad_tool_call",
    "wrong_refusal",
}


def promote_feedback_batch(
    *,
    feedback_path: Path,
    results_root: Path = Path("results"),
    candidate_cases_path: Path = Path("suites/online/candidate_cases.jsonl"),
    suite_name: str = "online",
    dataset_version: str = "1.0.0",
) -> tuple[RunResults, list[SampleResult], list[CaseRecord], Path]:
    """Score a batch of Contract C2 FeedbackRecords and queue negative cases for triage."""
    raw_lines = [
        ln.strip() for ln in feedback_path.read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    records = [FeedbackRecord.model_validate_json(ln) for ln in raw_lines]
    if not records:
        raise ValueError(f"No FeedbackRecord lines found in {feedback_path}")

    existing_ids: set[str] = set()
    if candidate_cases_path.exists():
        for raw in candidate_cases_path.read_text(encoding="utf-8").splitlines():
            if raw.strip():
                existing_ids.add(CaseRecord.model_validate_json(raw).id)

    samples: list[SampleResult] = []
    promoted: list[CaseRecord] = []
    processed_ids: list[str] = []
    up_count = 0
    latencies_ms: list[float] = []

    for rec in records:
        processed_ids.append(rec.record_id)
        is_up = 1.0 if rec.rating == "up" else 0.0
        up_count += int(is_up)
        total_ms = rec.ux_timings.total_ms if rec.ux_timings else 0.0
        if rec.ux_timings:
            latencies_ms.append(total_ms)

        samples.append(
            SampleResult(
                case_id=rec.record_id,
                epoch=1,
                scores={
                    "thumbs_up_rate": is_up,
                    "needs_triage": 1.0
                    if (rec.rating == "down" and rec.reason in NEGATIVE_PROMOTE_REASONS)
                    else 0.0,
                },
                invariant_violations=[],
                latency_ms=total_ms,
                trace_id=rec.trace_id,
                cluster=rec.run_id,
            )
        )

        if rec.rating == "down" and rec.reason in NEGATIVE_PROMOTE_REASONS:
            cand_id = f"cand-{rec.record_id}"
            if cand_id not in existing_ids:
                existing_ids.add(cand_id)
                promoted.append(
                    CaseRecord(
                        id=cand_id,
                        input=f"Investigate negative feedback on run {rec.run_id} (seq={rec.seq}, trace={rec.trace_id})",
                        target=f"Resolve failure reason: {rec.reason}",
                        metadata=CaseMetadata(
                            split="candidate",
                            suite_kind="online",
                            tier="regression",
                            source=f"feedback:{rec.record_id}",
                            failure_class=rec.reason,
                            tags=[
                                f"tenant:{rec.tenant_id}",
                                f"target:{rec.suite_target}",
                                "triage_pending",
                            ],
                            difficulty="medium",
                            cluster=rec.run_id,
                        ),
                    )
                )

    if promoted:
        candidate_cases_path.parent.mkdir(parents=True, exist_ok=True)
        with candidate_cases_path.open("a", encoding="utf-8") as fh:
            for c in promoted:
                fh.write(c.model_dump_json() + "\n")

    prop, ci_lo, ci_hi = wilson_interval(up_count, len(records))
    metrics: list[MetricResult] = [
        MetricResult(
            name="thumbs_up_rate",
            role="gated",
            value=round(prop, 6),
            ci_low=round(ci_lo, 6),
            ci_high=round(ci_hi, 6),
            ci_method="wilson",
            resamples=0,
            n=len(records),
            epochs=1,
            seeds=[42],
            is_judged=False,
        )
    ]
    if latencies_ms:
        p95 = float(np.percentile(latencies_ms, 95))
        p50 = float(np.percentile(latencies_ms, 50))
        metrics.append(
            MetricResult(
                name="ux_p95_total_ms",
                role="warn",
                value=round(p95, 2),
                ci_low=round(p50, 2),
                ci_high=round(max(latencies_ms), 2),
                ci_method="percentile_range",
                resamples=0,
                n=len(latencies_ms),
                epochs=1,
                seeds=[42],
                is_judged=False,
            )
        )

    commit_sha = current_git_sha()
    stamp = datetime.now(UTC).strftime("%Y-%m-%d")
    out_dir = results_root / suite_name / f"{stamp}-{commit_sha[:7]}"
    dataset_sha = (
        sha256_file(feedback_path) if feedback_path.exists() else hashlib.sha256(b"").hexdigest()
    )
    run_res = RunResults(
        suite=suite_name,
        suite_kind="online",
        dataset_version=dataset_version,
        dataset_sha256=dataset_sha,
        commit_sha=commit_sha,
        timestamp=datetime.now(UTC),
        inspect_version=inspect_ai.__version__,
        holdout_version=holdout.__version__,
        model_aliases={},
        metrics=metrics,
        processed_feedback_ids=processed_ids,
    )
    write_run_artifacts(out_dir, run_res, samples)
    return run_res, samples, promoted, out_dir
