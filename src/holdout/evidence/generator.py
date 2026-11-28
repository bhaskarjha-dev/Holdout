"""Contract C8 reference generator producing evidence.json and README.md evidence tables."""

from __future__ import annotations

import json
import os
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import jsonschema

from holdout.runner.inspect_adapter import current_git_sha
from holdout.schemas.c2 import JudgeCalibrationRecord, RunResults
from holdout.schemas.c8 import EvidenceReport, EvidenceRow

BEGIN_MARKER = "<!-- BEGIN_EVIDENCE -->"
END_MARKER = "<!-- END_EVIDENCE -->"


def _latest_subdir_file(root: Path, filename: str) -> Path | None:
    if not root.exists():
        return None
    candidates = sorted(
        (p / filename for p in root.iterdir() if p.is_dir() and (p / filename).exists()),
        key=lambda p: p.parent.name,
        reverse=True,
    )
    return candidates[0] if candidates else None


def _count_grader_bugs(bugs_path: Path) -> int:
    if not bugs_path.exists():
        return 0
    text = bugs_path.read_text(encoding="utf-8")
    return len(re.findall(r"^##\s+GB-\d+", text, flags=re.MULTILINE))


def generate_evidence_report(
    *,
    repo_root: Path = Path("."),
    out_json: Path | None = None,
    readme_path: Path | None = None,
    schema_path: Path | None = None,
    ci_run_url: str | None = None,
) -> EvidenceReport:
    """Build Contract C8 evidence.json strictly from committed artifacts on disk."""
    results_dir = repo_root / "results"
    cal_dir = repo_root / "calibration" / "records"
    schema_file = schema_path or (repo_root / "contracts" / "c8" / "evidence.schema.json")
    commit_sha = current_git_sha(repo_root)
    today = datetime.now(UTC).strftime("%Y-%m-%d")

    rows: list[EvidenceRow] = []

    # 1. Judge Calibration rows (Layer-2 r2 reported FIRST if genuinely >= 60 items)
    if cal_dir.exists():
        for cal_file in sorted(cal_dir.glob("*.json")):
            cal = JudgeCalibrationRecord.model_validate_json(cal_file.read_text(encoding="utf-8"))
            if cal.human_inter_rater_kappa is not None and cal.human_inter_rater_kappa.n >= 60:
                h = cal.human_inter_rater_kappa
                rows.append(
                    EvidenceRow(
                        id=f"human-inter-rater-{cal.dimension}",
                        claim="Human-to-human inter-rater reliability",
                        kind="calibration",
                        metric="Human Cohen's kappa",
                        value=f"{h.value:.3f} [{h.ci_low:.3f}, {h.ci_high:.3f}]",
                        ci_low=h.ci_low,
                        ci_high=h.ci_high,
                        n=h.n,
                        method="Blind second-rater pass",
                        level="V2",
                        command="make calibrate",
                        repro_minutes=1.0,
                        repro_cost_inr=0.0,
                        date=today,
                        commit=commit_sha,
                        model_or_hardware="Human raters r1/r2",
                        results_path=cal_file.relative_to(repo_root).as_posix(),
                    )
                )
            rows.append(
                EvidenceRow(
                    id=f"judge-cal-{cal.calibration_id}",
                    claim=f"Calibrated {cal.dimension} judge agrees with blind human labels",
                    kind="calibration",
                    metric="Cohen's kappa / TPR / TNR",
                    value=(
                        f"kappa={cal.kappa.value:.3f} [{cal.kappa.ci_low:.3f}, {cal.kappa.ci_high:.3f}]; "
                        f"TPR={cal.tpr:.3f}; TNR={cal.tnr:.3f}"
                    ),
                    ci_low=cal.kappa.ci_low,
                    ci_high=cal.kappa.ci_high,
                    n=cal.n_test,
                    method="Cluster-bootstrap kappa + bias probes",
                    level=(
                        "V1"
                        if (
                            cal.n_test >= 150
                            and cal.kappa.value >= 0.70
                            and cal.kappa.ci_low >= 0.60
                        )
                        else "v0"
                    ),
                    command="make calibrate",
                    repro_minutes=2.0,
                    repro_cost_inr=0.0,
                    date=today,
                    commit=commit_sha,
                    model_or_hardware=cal.resolved_model_id,
                    results_path=cal_file.relative_to(repo_root).as_posix(),
                )
            )

    # 2. Power simulation row
    power_file = _latest_subdir_file(results_dir / "power", "power_study.json")
    if power_file is not None:
        pw: dict[str, Any] = json.loads(power_file.read_text(encoding="utf-8"))
        hl = pw["headline_cell"]
        rows.append(
            EvidenceRow(
                id="paired-gate-power-5pt",
                claim="Paired 1-sided 5% gate detects 5-pt drop under judge noise",
                kind="power",
                metric="Power / Whole-gate A/A false alarms",
                value=(
                    f"power={hl['power'] * 100:.1f}% [{hl['power_ci_low'] * 100:.1f}%, {hl['power_ci_high'] * 100:.1f}%]; "
                    f"FA={hl['false_alarm_rate'] * 100:.2f}% [{hl['false_alarm_ci_low'] * 100:.2f}%, {hl['false_alarm_ci_high'] * 100:.2f}%]; "
                    f"MDE80={hl['analytical_mde_80_points']:.2f} pts"
                ),
                ci_low=hl["power_ci_low"],
                ci_high=hl["power_ci_high"],
                n=int(hl["n_trials"]),
                method=f"10k Monte Carlo ({hl['n']} items x {hl['epochs']} ep)",
                level="V1",
                command="make power",
                repro_minutes=0.5,
                repro_cost_inr=0.0,
                date=today,
                commit=commit_sha,
                model_or_hardware="Local CPU Monte Carlo",
                results_path=power_file.relative_to(repo_root).as_posix(),
            )
        )

    # 3. Suite RunResults rows (extraction, rag, agent, indiafinbench, online, gate-demo)
    for suite_name in ("extraction", "rag", "agent", "indiafinbench", "online", "gate-demo"):
        res_file = _latest_subdir_file(results_dir / suite_name, "results.json")
        if res_file is None:
            continue
        run = RunResults.model_validate_json(res_file.read_text(encoding="utf-8"))
        if not run.metrics:
            continue
        primary = run.metrics[0]
        model_desc = ", ".join(sorted(set(run.model_aliases.values()))) or "Local CPU"
        is_mock = any(
            "mock" in m or "fixture" in m or "baseline" in m for m in run.model_aliases.values()
        )
        rows.append(
            EvidenceRow(
                id=f"suite-{suite_name}-{primary.name.replace('_', '-')}",
                claim=f"Suite {suite_name} primary metric ({primary.name})",
                kind="comparison" if run.comparisons else "count",
                metric=primary.name,
                value=f"{primary.value:.3f} [{primary.ci_low:.3f}, {primary.ci_high:.3f}]",
                ci_low=primary.ci_low,
                ci_high=primary.ci_high,
                n=primary.n,
                method=f"Inspect AI ({primary.ci_method}, ep={primary.epochs})",
                level="v0" if is_mock else "V1",
                command=f"make eval SUITE={suite_name}",
                repro_minutes=1.0,
                repro_cost_inr=0.0,
                date=run.timestamp.strftime("%Y-%m-%d"),
                commit=run.commit_sha[:12],
                model_or_hardware=model_desc,
                results_path=res_file.relative_to(repo_root).as_posix(),
            )
        )

    # 4. Taxonomy row
    tax_file = _latest_subdir_file(results_dir / "taxonomy", "taxonomy_summary.json")
    if tax_file is not None:
        tx: dict[str, Any] = json.loads(tax_file.read_text(encoding="utf-8"))
        rows.append(
            EvidenceRow(
                id="failure-taxonomy-traces",
                claim="Failure taxonomy seeds golden sets via trace:<id> links",
                kind="count",
                metric="Coded traces (hand) / Classes / Seeded",
                value=f"{tx['total_traces']} ({tx['hand_annotated']} hand) / {tx['unique_classes']} classes / {tx['seeded_cases_matched']} seeded",
                ci_low=None,
                ci_high=None,
                n=int(tx["total_traces"]),
                method="Stratified open & axial coding",
                level="V1"
                if int(tx["hand_annotated"]) >= 30 and int(tx["total_traces"]) >= 100
                else "v0",
                command="make taxonomy",
                repro_minutes=0.2,
                repro_cost_inr=0.0,
                date=today,
                commit=commit_sha,
                model_or_hardware="Manual + axial audit",
                results_path=tax_file.relative_to(repo_root).as_posix(),
            )
        )

    # 5. Adoption & Quickstart row
    adopt_file = _latest_subdir_file(results_dir / "adoption", "adoption.json")
    if adopt_file is not None:
        ad: dict[str, Any] = json.loads(adopt_file.read_text(encoding="utf-8"))
        qs_s = ad.get("quickstart_seconds")
        qs_txt = f"; quickstart={qs_s:.1f}s" if isinstance(qs_s, (int, float)) else ""
        rows.append(
            EvidenceRow(
                id="adopter-hardened-ci",
                claim="Hardened SHA-pinned CI gate & quick-start verification",
                kind="latency" if qs_s is not None else "count",
                metric="Verified templates / repos",
                value=f"{ad['verified_count']}/{ad['total_count']} hardened{qs_txt}",
                ci_low=None,
                ci_high=None,
                n=int(ad["total_count"]),
                method="zizmor + SHA pin + quickstart",
                level="V1" if ad.get("mode") == "github_live" else "v0",
                command="make adoption && make quickstart",
                repro_minutes=0.5,
                repro_cost_inr=0.0,
                date=today,
                commit=commit_sha,
                model_or_hardware="Local / GitHub Actions",
                results_path=adopt_file.relative_to(repo_root).as_posix(),
            )
        )

    # 6. Grader-bug log count row
    bugs_path = repo_root / "docs" / "grader-bugs.md"
    if bugs_path.exists():
        n_bugs = _count_grader_bugs(bugs_path)
        rows.append(
            EvidenceRow(
                id="grader-bug-log",
                claim="Documented real grader defects and regression tests",
                kind="count",
                metric="Logged grader bugs",
                value=f"{n_bugs} entries",
                ci_low=None,
                ci_high=None,
                n=n_bugs,
                method="Property tests & score audits",
                level="V1" if n_bugs > 0 else "v0",
                command="make check",
                repro_minutes=0.2,
                repro_cost_inr=0.0,
                date=today,
                commit=commit_sha,
                model_or_hardware="Local CPU",
                results_path="docs/grader-bugs.md",
            )
        )

    # Verify every backing results_path exists on disk before publishing
    for r in rows:
        if not (repo_root / r.results_path).exists():
            raise FileNotFoundError(
                f"Evidence row '{r.id}' references missing path: {r.results_path}"
            )

    resolved_ci_url = ci_run_url
    if resolved_ci_url is None and os.environ.get("GITHUB_RUN_ID"):
        srv = os.environ.get("GITHUB_SERVER_URL", "https://github.com").rstrip("/")
        repo = os.environ.get("GITHUB_REPOSITORY", "")
        run_id = os.environ.get("GITHUB_RUN_ID", "")
        if repo and run_id:
            resolved_ci_url = f"{srv}/{repo}/actions/runs/{run_id}"

    report = EvidenceReport(
        generated_at=datetime.now(UTC),
        commit_sha=commit_sha,
        ci_run_url=resolved_ci_url,
        rows=rows,
    )
    report_dict = report.model_dump(mode="json")

    if schema_file.exists():
        schema_obj = json.loads(schema_file.read_text(encoding="utf-8"))
        jsonschema.validate(instance=report_dict, schema=schema_obj)

    target_json = out_json or (repo_root / "evidence.json")
    target_json.write_text(json.dumps(report_dict, indent=2) + "\n", encoding="utf-8")

    target_readme = readme_path or (repo_root / "README.md")
    if target_readme.exists():
        table = render_evidence_table(report)
        content = target_readme.read_text(encoding="utf-8")
        pattern = re.compile(
            re.escape(BEGIN_MARKER) + r".*?" + re.escape(END_MARKER),
            flags=re.DOTALL,
        )
        replacement = f"{BEGIN_MARKER}\n{table}\n{END_MARKER}"
        if pattern.search(content):
            updated = pattern.sub(replacement, content, count=1)
        else:
            updated = content.rstrip() + f"\n\n{replacement}\n"
        target_readme.write_text(updated, encoding="utf-8")

    return report


def render_evidence_table(report: EvidenceReport) -> str:
    """Render deterministic Contract C8 Markdown table from EvidenceReport."""
    if not report.rows:
        return "_No generated result artifacts found yet._"
    lines = [
        "| Claim | Metric | Value [CI] | n | Level | Method | Command | Artifact |",
        "|---|---|---|---:|:---:|---|---|---|",
    ]
    for r in report.rows:
        lines.append(
            f"| {r.claim} | {r.metric} | {r.value} | {r.n} | `{r.level}` | "
            f"{r.method} | `{r.command}` | [{Path(r.results_path).name}]({r.results_path}) |"
        )
    return "\n".join(lines)
