"""Statistical CI merge gate with base-branch integrity, invariants, budgets, and Holm control."""

from __future__ import annotations

import math
import subprocess
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path, PurePosixPath

import numpy as np

from holdout.schemas.c2 import (
    ComparisonDecision,
    ComparisonResult,
    GateConfig,
    GatedMetricConfig,
    JudgeCalibrationRecord,
    RunResults,
    SampleResult,
)
from holdout.stats.bootstrap import paired_bootstrap_ci
from holdout.stats.inference import (
    cohens_dz,
    holm_bonferroni,
    minimum_detectable_effect,
    paired_sign_flip_pvalue,
)


@dataclass(frozen=True)
class InvariantCheckResult:
    """Result of evaluating one deterministic safety/trace invariant."""

    name: str
    violations: int
    max_allowed: int
    passed: bool


@dataclass(frozen=True)
class BudgetCheckResult:
    """Result of evaluating one cost or latency budget."""

    name: str
    observed: float
    limit: float
    unit: str
    passed: bool


@dataclass
class GateReport:
    """Complete verdict returned by evaluate_gate."""

    decision: ComparisonDecision
    exit_code: int
    reasons: list[str] = field(default_factory=list)
    comparisons: list[ComparisonResult] = field(default_factory=list)
    invariants: list[InvariantCheckResult] = field(default_factory=list)
    budgets: list[BudgetCheckResult] = field(default_factory=list)
    calibration_notes: list[str] = field(default_factory=list)


def load_base_gate_config(
    config_path: Path,
    *,
    base_ref: str | None = None,
    repo_root: Path | None = None,
) -> GateConfig:
    """Load holdout.toml from git base_ref when available to prevent PR threshold tampering."""
    if base_ref:
        root = repo_root or Path.cwd()
        try:
            rel = config_path.resolve().relative_to(root.resolve()).as_posix()
        except ValueError:
            rel = config_path.as_posix()
        proc = subprocess.run(
            ["git", "show", f"{base_ref}:{rel}"],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return GateConfig.from_toml_str(proc.stdout)
    return GateConfig.from_toml_path(config_path)


def find_relevant_changed_files(
    relevant_globs: list[str],
    *,
    base_ref: str,
    repo_root: Path | None = None,
) -> list[str]:
    """Return paths changed since base_ref that match any relevant_globs entry."""
    if not relevant_globs:
        return []
    root = repo_root or Path.cwd()
    proc = subprocess.run(
        ["git", "diff", "--name-only", f"{base_ref}...HEAD"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        proc = subprocess.run(
            ["git", "diff", "--name-only", base_ref, "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )
    if proc.returncode != 0:
        return list(relevant_globs)

    matched: list[str] = []
    for raw in proc.stdout.splitlines():
        rel_path = raw.strip().replace("\\", "/")
        if not rel_path:
            continue
        p = PurePosixPath(rel_path)
        for pattern in relevant_globs:
            if p.match(pattern) or (pattern.endswith("/**") and rel_path.startswith(pattern[:-3])):
                matched.append(rel_path)
                break
    return matched


def _aggregate_case_scores(
    samples: list[SampleResult],
    metric_name: str,
) -> tuple[dict[str, float], dict[str, str | None], int]:
    grouped: dict[str, list[float]] = defaultdict(list)
    clusters: dict[str, str | None] = {}
    max_epochs = 1
    for s in samples:
        if metric_name in s.scores:
            grouped[s.case_id].append(float(s.scores[metric_name]))
            clusters[s.case_id] = s.cluster
            max_epochs = max(max_epochs, len(grouped[s.case_id]))
    means = {cid: float(np.mean(vals)) for cid, vals in grouped.items()}
    return means, clusters, max_epochs


def _check_calibration(
    metric_cfg: GatedMetricConfig,
    head_results: RunResults,
    config: GateConfig,
    *,
    calibration_dir: Path | None = None,
) -> tuple[bool, str]:
    metric_obj = next((m for m in head_results.metrics if m.name == metric_cfg.name), None)
    if metric_obj is None:
        return False, f"Missing judged metric '{metric_cfg.name}' in head results"
    if metric_obj.calibration_ref is None:
        return False, f"Judged metric '{metric_cfg.name}' lacks calibration_ref"

    ref = metric_obj.calibration_ref
    if ref.kappa < config.gate.min_judge_kappa:
        return (
            False,
            f"Judge kappa {ref.kappa:.3f} < minimum {config.gate.min_judge_kappa:.3f}",
        )
    if ref.kappa_ci_low < config.gate.min_judge_kappa_ci_low:
        return (
            False,
            f"Judge kappa CI LB {ref.kappa_ci_low:.3f} < minimum {config.gate.min_judge_kappa_ci_low:.3f}",
        )

    if metric_cfg.calibration_record:
        cand_path = Path(metric_cfg.calibration_record)
        if not cand_path.exists() and calibration_dir is not None:
            cand_path = calibration_dir / metric_cfg.calibration_record
        if cand_path.exists():
            cal_rec = JudgeCalibrationRecord.model_validate_json(
                cand_path.read_text(encoding="utf-8")
            )
            if cal_rec.calibration_id != ref.calibration_id:
                return (
                    False,
                    f"Calibration ID mismatch: expected {cal_rec.calibration_id}, got {ref.calibration_id}",
                )
            if (
                cal_rec.resolved_model_id != ref.resolved_model_id
                or cal_rec.prompt_sha256 != ref.prompt_sha256
                or cal_rec.rubric_version != ref.rubric_version
                or cal_rec.label_set_version != ref.label_set_version
            ):
                return (
                    False,
                    f"Calibration fingerprint mismatch for '{metric_cfg.name}'",
                )
            if cal_rec.kappa.ci_low < config.gate.min_judge_kappa_ci_low:
                return (
                    False,
                    f"Calibration file kappa CI LB {cal_rec.kappa.ci_low:.3f} < {config.gate.min_judge_kappa_ci_low:.3f}",
                )
    return True, (
        f"{metric_cfg.name}: cal={ref.calibration_id}, kappa={ref.kappa:.3f} "
        f"[LB {ref.kappa_ci_low:.3f}]"
    )


def evaluate_gate(
    *,
    config: GateConfig,
    base_results: RunResults,
    base_samples: list[SampleResult],
    head_results: RunResults,
    head_samples: list[SampleResult],
    today: date | None = None,
    calibration_dir: Path | None = None,
) -> GateReport:
    """Run all comparability, calibration, invariant, budget, and paired statistical checks."""
    eval_date = today or date.today()
    incomp_reasons: list[str] = []

    if base_results.suite != head_results.suite:
        incomp_reasons.append(
            f"Suite mismatch: base={base_results.suite} head={head_results.suite}"
        )
    if base_results.dataset_version != head_results.dataset_version:
        incomp_reasons.append(
            f"dataset_version mismatch: base={base_results.dataset_version} head={head_results.dataset_version}"
        )
    if base_results.dataset_sha256 != head_results.dataset_sha256:
        incomp_reasons.append("dataset_sha256 mismatch between base and head runs")
    if base_results.model_aliases != head_results.model_aliases:
        incomp_reasons.append(
            f"Resolved model mismatch: base={base_results.model_aliases} head={head_results.model_aliases}"
        )
    age_days = (head_results.timestamp - base_results.timestamp).total_seconds() / 86400.0
    if age_days > float(config.gate.max_baseline_age_days):
        incomp_reasons.append(
            f"Baseline age {age_days:.1f}d exceeds max_baseline_age_days={config.gate.max_baseline_age_days}d"
        )

    if incomp_reasons:
        return GateReport(decision="incomparable", exit_code=2, reasons=incomp_reasons)

    # 1. Calibrated-or-silent check for every judged metric
    block_reasons: list[str] = []
    cal_notes: list[str] = []
    for m_cfg in config.metrics:
        if m_cfg.is_judged:
            ok, msg = _check_calibration(
                m_cfg, head_results, config, calibration_dir=calibration_dir
            )
            cal_notes.append(msg)
            if not ok:
                block_reasons.append(msg)

    # 2. Deterministic zero-tolerance invariants
    inv_results: list[InvariantCheckResult] = []
    violation_counts: dict[str, int] = defaultdict(int)
    for sample in head_samples:
        for viol in sample.invariant_violations:
            violation_counts[viol] += 1
    for inv in config.invariants:
        count = violation_counts.get(inv.name, 0)
        passed = count <= inv.max_violations
        inv_results.append(
            InvariantCheckResult(
                name=inv.name,
                violations=count,
                max_allowed=inv.max_violations,
                passed=passed,
            )
        )
        if not passed:
            block_reasons.append(
                f"Invariant '{inv.name}' violated {count} times (max {inv.max_violations})"
            )

    # 3. Cost & latency budgets
    budget_results: list[BudgetCheckResult] = []
    if head_samples:
        unique_cases = max(1, len({s.case_id for s in head_samples}))
        total_inr = float(sum(s.cost_inr for s in head_samples))
        mean_inr_per_case = total_inr / float(unique_cases)
        p95_lat_s = float(np.percentile([s.latency_ms / 1000.0 for s in head_samples], 95))
        b_cfg = config.budgets
        if b_cfg.max_cost_inr_per_case is not None:
            ok = mean_inr_per_case <= b_cfg.max_cost_inr_per_case
            budget_results.append(
                BudgetCheckResult(
                    "cost_per_case",
                    round(mean_inr_per_case, 4),
                    b_cfg.max_cost_inr_per_case,
                    "INR",
                    ok,
                )
            )
            if not ok:
                block_reasons.append(
                    f"Mean cost INR {mean_inr_per_case:.4f}/case exceeds budget {b_cfg.max_cost_inr_per_case:.4f}"
                )
        if b_cfg.max_run_list_cost_inr is not None:
            ok = total_inr <= b_cfg.max_run_list_cost_inr
            budget_results.append(
                BudgetCheckResult(
                    "run_list_cost", round(total_inr, 4), b_cfg.max_run_list_cost_inr, "INR", ok
                )
            )
            if not ok:
                block_reasons.append(
                    f"Total list cost INR {total_inr:.4f} exceeds budget {b_cfg.max_run_list_cost_inr:.4f}"
                )
        if b_cfg.max_p95_latency_s is not None:
            ok = p95_lat_s <= b_cfg.max_p95_latency_s
            budget_results.append(
                BudgetCheckResult(
                    "p95_latency", round(p95_lat_s, 3), b_cfg.max_p95_latency_s, "s", ok
                )
            )
            if not ok:
                block_reasons.append(
                    f"p95 latency {p95_lat_s:.3f}s exceeds budget {b_cfg.max_p95_latency_s:.3f}s"
                )

    # 4. Paired statistical comparisons with Holm step-down across gated metrics
    raw_entries: list[dict[str, object]] = []
    gated_pvals: list[float] = []
    gated_indices: list[int] = []

    for idx, m_cfg in enumerate(config.metrics):
        base_map, base_clusters, _ = _aggregate_case_scores(base_samples, m_cfg.name)
        head_map, head_clusters, head_epochs = _aggregate_case_scores(head_samples, m_cfg.name)
        common_ids = sorted(set(base_map) & set(head_map))
        if not common_ids:
            return GateReport(
                decision="incomparable",
                exit_code=2,
                reasons=[
                    f"No overlapping case_ids between base and head for metric '{m_cfg.name}'"
                ],
            )

        base_arr = [base_map[cid] for cid in common_ids]
        head_arr = [head_map[cid] for cid in common_ids]
        clusters = [head_clusters.get(cid) or base_clusters.get(cid) for cid in common_ids]
        higher = m_cfg.direction == "higher_is_better"

        boot = paired_bootstrap_ci(
            base_arr,
            head_arr,
            clusters=clusters,
            higher_is_better=higher,
            resamples=config.gate.resamples,
            alpha=config.gate.family_alpha,
            seed=config.gate.seed,
            method="percentile",
        )
        dz = cohens_dz(base_arr, head_arr, higher_is_better=higher)

        if config.gate.decision_test == "sign_flip":
            pval = paired_sign_flip_pvalue(
                base_arr,
                head_arr,
                higher_is_better=higher,
                resamples=config.gate.resamples,
                seed=config.gate.seed,
            )
        else:
            # One-sided paired bootstrap proportion of resampled mean deltas >= 0
            rng = np.random.default_rng(config.gate.seed)
            diffs = np.asarray(head_arr) - np.asarray(base_arr)
            if not higher:
                diffs = -diffs
            idx_mat = rng.integers(0, len(diffs), size=(config.gate.resamples, len(diffs)))
            boot_means = np.mean(diffs[idx_mat], axis=1)
            pval = (int(np.sum(boot_means >= 0.0)) + 1.0) / (config.gate.resamples + 1.0)

        diffs_signed = np.asarray(head_arr) - np.asarray(base_arr)
        if not higher:
            diffs_signed = -diffs_signed
        paired_sd = float(np.std(diffs_signed, ddof=1)) if len(diffs_signed) > 1 else 0.0
        # Use conservative fallback SD if base & head are identical (zero observed delta SD)
        if paired_sd == 0.0:
            paired_sd = math.sqrt(0.08 / max(1, head_epochs))

        raw_entries.append(
            {
                "cfg": m_cfg,
                "base_mean": float(np.mean(base_arr)),
                "head_mean": float(np.mean(head_arr)),
                "delta": boot.estimate,
                "ci_low": boot.ci_low,
                "ci_high": boot.ci_high,
                "dz": dz,
                "p_val": pval,
                "n": len(common_ids),
                "paired_sd": paired_sd,
            }
        )
        if m_cfg.role == "gated":
            gated_indices.append(idx)
            gated_pvals.append(pval)

    holm_outcomes = holm_bonferroni(gated_pvals, family_alpha=config.gate.family_alpha)
    holm_by_idx = {
        g_idx: outcome for g_idx, outcome in zip(gated_indices, holm_outcomes, strict=True)
    }

    comparisons: list[ComparisonResult] = []
    has_warn = False

    for idx, item in enumerate(raw_entries):
        m_cfg = item["cfg"]
        assert isinstance(m_cfg, GatedMetricConfig)
        delta = float(item["delta"])  # type: ignore[arg-type]
        p_val = float(item["p_val"])  # type: ignore[arg-type]
        n_items = int(item["n"])  # type: ignore[arg-type]
        paired_sd = float(item["paired_sd"])  # type: ignore[arg-type]

        if m_cfg.role == "gated":
            rejected, step_alpha = holm_by_idx[idx]
        else:
            step_alpha = config.gate.family_alpha
            rejected = p_val <= step_alpha

        mde_80 = minimum_detectable_effect(
            n=n_items,
            alpha=step_alpha,
            power=0.80,
            paired_sd=paired_sd,
            scale_to_points=100.0,
        )

        drop_pts = -delta * 100.0
        decision: ComparisonDecision = "pass"
        reason = "Within paired statistical parity"

        if rejected and delta < 0.0:
            active_waivers = [
                w
                for w in config.allowed_regressions
                if w.metric == m_cfg.name and w.expires_on >= eval_date
            ]
            matching_waiver = next(
                (w for w in active_waivers if drop_pts <= w.max_drop_points), None
            )
            if m_cfg.role == "warn":
                decision = "warn"
                has_warn = True
                reason = f"Non-blocking warn slice regressed by {drop_pts:.2f} pts (p={p_val:.4f})"
            elif matching_waiver is not None:
                decision = "warn"
                has_warn = True
                reason = (
                    f"Waived regression ({drop_pts:.2f} <= {matching_waiver.max_drop_points:.2f} pts "
                    f"until {matching_waiver.expires_on.isoformat()}): {matching_waiver.reason}"
                )
            else:
                decision = "block"
                reason = (
                    f"Significant regression of {drop_pts:.2f} pts "
                    f"(p={p_val:.4f} <= Holm alpha={step_alpha:.4f})"
                )
                block_reasons.append(f"{m_cfg.name}: {reason}")
        elif delta < 0.0 and mde_80 > config.suite.target_mde_points:
            reason = (
                f"No statistically significant drop; note suite MDE80 ({mde_80:.1f} pts) "
                f"> target ({config.suite.target_mde_points:.1f} pts)"
            )

        comparisons.append(
            ComparisonResult(
                base_commit=base_results.commit_sha,
                metric=m_cfg.name,
                base_value=round(float(item["base_mean"]), 6),  # type: ignore[arg-type]
                head_value=round(float(item["head_mean"]), 6),  # type: ignore[arg-type]
                delta=round(delta, 6),
                paired_ci_low=round(float(item["ci_low"]), 6),  # type: ignore[arg-type]
                paired_ci_high=round(float(item["ci_high"]), 6),  # type: ignore[arg-type]
                effect_size_points=round(delta * 100.0, 3),
                cohens_dz=round(float(item["dz"]), 4) if item["dz"] is not None else None,  # type: ignore[arg-type]
                test_name=f"paired_{config.gate.decision_test}_one_sided",
                p_value=round(p_val, 6),
                holm_alpha=round(step_alpha, 6),
                mde_80=round(mde_80, 2),
                decision=decision,
                reason=reason,
            )
        )

    if block_reasons:
        return GateReport(
            decision="block",
            exit_code=1,
            reasons=block_reasons,
            comparisons=comparisons,
            invariants=inv_results,
            budgets=budget_results,
            calibration_notes=cal_notes,
        )

    final_decision: ComparisonDecision = "warn" if has_warn else "pass"
    return GateReport(
        decision=final_decision,
        exit_code=0,
        reasons=["All gated metrics, calibration checks, invariants, and budgets passed"],
        comparisons=comparisons,
        invariants=inv_results,
        budgets=budget_results,
        calibration_notes=cal_notes,
    )


def render_gate_markdown(report: GateReport, *, suite: str) -> str:
    """Render a concise GitHub Step Summary / terminal Markdown report."""
    lines = [
        f"## Holdout Gate Verdict: `{report.decision.upper()}` (suite `{suite}`, exit `{report.exit_code}`)",
        "",
    ]
    if report.reasons:
        lines.append("**Reasons:**")
        for r in report.reasons:
            lines.append(f"- {r}")
        lines.append("")

    if report.comparisons:
        lines.extend(
            [
                "| Metric | Base | Head | Delta (pts) [95% CI] | p-value (Holm alpha) | MDE80 (pts) | Decision |",
                "|---|---:|---:|---:|---:|---:|---|",
            ]
        )
        for c in report.comparisons:
            ci_lo = c.paired_ci_low * 100.0
            ci_hi = c.paired_ci_high * 100.0
            lines.append(
                f"| `{c.metric}` | {c.base_value:.3f} | {c.head_value:.3f} | "
                f"{c.effect_size_points:+.2f} [{ci_lo:+.2f}, {ci_hi:+.2f}] | "
                f"{c.p_value:.4f} ({c.holm_alpha:.4f}) | {c.mde_80:.2f} | `{c.decision}` |"
            )
        lines.append("")

    if report.calibration_notes:
        lines.append("**Judge Calibration:** " + "; ".join(report.calibration_notes))
        lines.append("")

    if report.invariants:
        inv_txt = ", ".join(
            f"`{i.name}`={i.violations}/{i.max_allowed} ({'PASS' if i.passed else 'FAIL'})"
            for i in report.invariants
        )
        lines.append(f"**Invariants:** {inv_txt}")
        lines.append("")

    if report.budgets:
        b_txt = ", ".join(
            f"`{b.name}`={b.observed}{b.unit}/{b.limit}{b.unit} ({'PASS' if b.passed else 'FAIL'})"
            for b in report.budgets
        )
        lines.append(f"**Budgets:** {b_txt}")
        lines.append("")

    return "\n".join(lines)
