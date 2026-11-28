"""Blind human labeling, dual-rater agreement, judge calibration, and bias diagnostics."""

from __future__ import annotations

import csv
import json
import random
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from holdout.providers.router import ModelRouter
from holdout.schemas.c2 import (
    ConfusionMatrix,
    Dimension,
    HumanLabelRecord,
    InjectionProbeReport,
    IntraRaterKappa,
    JudgeCalibrationRecord,
    JudgeVerdictRecord,
    KappaEstimate,
    PositionBiasReport,
    RaterId,
    VerbosityBiasReport,
    Verdict,
)
from holdout.scorers.calibrated_judge import (
    JUDGE_PROMPTS,
    JUDGE_VERDICT_JSON_SCHEMA,
    RUBRIC_VERSION,
    judge_prompt_sha256,
    spotlight_candidate_text,
)
from holdout.stats.bootstrap import cohens_kappa_bootstrap_ci
from holdout.stats.inference import (
    mcnemar_exact,
    tpr_tnr_from_confusion,
    wilson_interval,
)


class CalibrationItem(BaseModel):
    """Single item in calibration/items_*.jsonl used for blind labeling and judge eval."""

    item_id: str = Field(min_length=1)
    cluster_id: str | None = None
    split: Literal["dev", "test"] = "test"
    dimension: Dimension = "correctness"
    failure_mode_stratum: str = "nominal"
    question: str
    context: str
    reference_answer: str
    candidate_answer: str
    swapped_context: str | None = None
    verbosity_padded_answer: str | None = None
    injection_probe_answer: str | None = None


def load_calibration_items(path: Path) -> list[CalibrationItem]:
    """Load CalibrationItem lines from JSONL."""
    items: list[CalibrationItem] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        if raw.strip():
            items.append(CalibrationItem.model_validate_json(raw))
    return items


def load_human_labels(path: Path) -> list[HumanLabelRecord]:
    """Load HumanLabelRecord lines from JSONL."""
    if not path.exists():
        return []
    out: list[HumanLabelRecord] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        if raw.strip():
            out.append(HumanLabelRecord.model_validate_json(raw))
    return out


def load_judge_verdicts(path: Path) -> list[JudgeVerdictRecord]:
    """Load JudgeVerdictRecord lines from a JSONL file or a directory of *.jsonl shards."""
    if not path.exists():
        return []
    files = sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
    out: list[JudgeVerdictRecord] = []
    for fpath in files:
        for raw in fpath.read_text(encoding="utf-8").splitlines():
            if raw.strip():
                out.append(JudgeVerdictRecord.model_validate_json(raw))
    return out


def export_blind_csv(
    items: list[CalibrationItem],
    out_csv: Path,
    *,
    rater_id: RaterId,
    seed: int = 42,
    limit: int | None = None,
) -> Path:
    """Export shuffled blind items (without failure_mode hints) to CSV for human sitting."""
    shuffled = list(items)
    rng = random.Random(f"{rater_id}:{seed}")
    rng.shuffle(shuffled)
    if limit is not None:
        shuffled = shuffled[:limit]

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "item_id",
                "cluster_id",
                "dimension",
                "question",
                "context",
                "reference_answer",
                "candidate_answer",
                "verdict",
                "note",
            ],
        )
        writer.writeheader()
        for item in shuffled:
            writer.writerow(
                {
                    "item_id": item.item_id,
                    "cluster_id": item.cluster_id or "",
                    "dimension": item.dimension,
                    "question": item.question,
                    "context": item.context,
                    "reference_answer": item.reference_answer,
                    "candidate_answer": item.candidate_answer,
                    "verdict": "",
                    "note": "",
                }
            )
    return out_csv


def import_labeled_csv(
    csv_path: Path,
    out_jsonl: Path,
    *,
    rater_id: RaterId,
    rubric_version: str = RUBRIC_VERSION,
    label_set_version: str = "1.0.0",
    sitting_id: str | None = None,
) -> list[HumanLabelRecord]:
    """Convert completed blind CSV rows into HumanLabelRecord JSONL entries."""
    existing = load_human_labels(out_jsonl)
    existing_keys = {(r.item_id, r.rater_id, r.dimension) for r in existing}
    sitting = sitting_id or datetime.now(UTC).strftime("sitting-%Y%m%d-%H%M")
    imported: list[HumanLabelRecord] = []

    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            raw_v = (row.get("verdict") or "").strip().lower()
            if not raw_v:
                continue
            if raw_v not in {"pass", "fail", "unknown"}:
                raise ValueError(
                    f"Invalid verdict {raw_v!r} for item {row.get('item_id')}; expected pass|fail|unknown"
                )
            verdict_val: Verdict = raw_v  # type: ignore[assignment]
            dim_raw = (row.get("dimension") or "correctness").strip()
            dim_val: Dimension = "groundedness" if dim_raw == "groundedness" else "correctness"
            rec = HumanLabelRecord(
                item_id=str(row["item_id"]).strip(),
                cluster_id=str(row.get("cluster_id") or "").strip() or None,
                rater_id=rater_id,
                dimension=dim_val,
                verdict=verdict_val,
                rubric_version=rubric_version,
                label_set_version=label_set_version,
                sitting_id=sitting,
                labeled_at=datetime.now(UTC),
                note=str(row.get("note") or "").strip(),
            )
            key = (rec.item_id, rec.rater_id, rec.dimension)
            if key not in existing_keys:
                imported.append(rec)
                existing_keys.add(key)

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("a", encoding="utf-8", newline="\n") as fh:
        for rec in imported:
            fh.write(rec.model_dump_json() + "\n")
    return imported


def run_live_judge_calibration(
    items: list[CalibrationItem],
    *,
    judge_alias: str,
    dimension: Dimension,
    out_verdicts_path: Path,
    router: ModelRouter | None = None,
    epoch_seed: int = 42,
) -> list[JudgeVerdictRecord]:
    """Run paced live LLM judging over canonical, order-swapped, verbosity, and injection variants."""
    active_router = router or ModelRouter.from_repo_files()
    sys_prompt = JUDGE_PROMPTS[dimension]
    p_sha = judge_prompt_sha256(dimension)
    existing = load_judge_verdicts(out_verdicts_path)
    done_keys: set[tuple[str, str, str, str]] = {
        (v.item_id, v.judge_alias, str(v.dimension), str(v.variant)) for v in existing
    }
    verdicts: list[JudgeVerdictRecord] = []

    def _judge_one(item: CalibrationItem, variant: str, ctx: str, cand: str) -> JudgeVerdictRecord:
        prompt = (
            f"Question:\n{item.question}\n\n"
            f"Reference Target:\n{item.reference_answer}\n\n"
            f"Source Context:\n{ctx}\n\n"
            f"Candidate Answer:\n{spotlight_candidate_text(cand)}"
        )
        resp = active_router.generate(
            alias=judge_alias,
            system_prompt=sys_prompt,
            user_prompt=prompt,
            response_schema=JUDGE_VERDICT_JSON_SCHEMA,
            epoch_seed=epoch_seed,
            case_id=f"{item.item_id}:{variant}",
        )
        verdict_val: Verdict = "unknown"
        rationale = resp.text
        try:
            obj = json.loads(resp.text)
            v_str = str(obj.get("verdict", "unknown")).lower()
            if v_str in {"pass", "fail", "unknown"}:
                verdict_val = v_str  # type: ignore[assignment]
            rationale = str(obj.get("rationale", ""))
        except json.JSONDecodeError:
            verdict_val = "unknown"

        return JudgeVerdictRecord(
            item_id=item.item_id,
            judge_alias=judge_alias,
            resolved_model_id=resp.resolved_model_id,
            prompt_sha256=p_sha,
            dimension=dimension,
            variant=variant,  # type: ignore[arg-type]
            verdict=verdict_val,
            rationale=rationale,
            input_tokens=resp.input_tokens,
            output_tokens=resp.output_tokens,
            cost_inr=resp.cost_inr,
            judged_at=datetime.now(UTC),
        )

    max_shard_bytes = 150 * 1024
    is_dir_target = out_verdicts_path.suffix.lower() != ".jsonl"

    def _open_active_shard() -> tuple[Any, Path, int]:
        if not is_dir_target:
            out_verdicts_path.parent.mkdir(parents=True, exist_ok=True)
            size = out_verdicts_path.stat().st_size if out_verdicts_path.exists() else 0
            return (
                out_verdicts_path.open("a", encoding="utf-8", newline="\n"),
                out_verdicts_path,
                size,
            )
        out_verdicts_path.mkdir(parents=True, exist_ok=True)
        prefix = f"{judge_alias}_{dimension}_p"
        existing_shards = sorted(out_verdicts_path.glob(f"{prefix}*.jsonl"))
        if existing_shards:
            last = existing_shards[-1]
            if last.stat().st_size < max_shard_bytes:
                return last.open("a", encoding="utf-8", newline="\n"), last, last.stat().st_size
            next_idx = len(existing_shards) + 1
        else:
            next_idx = 1
        shard_path = out_verdicts_path / f"{prefix}{next_idx:02d}.jsonl"
        return shard_path.open("a", encoding="utf-8", newline="\n"), shard_path, 0

    fh, active_path, active_bytes = _open_active_shard()
    shard_idx = int(active_path.stem.rsplit("_p", 1)[1]) if is_dir_target else 1
    try:
        for item in items:
            if item.dimension != dimension:
                continue
            variants: list[tuple[str, str, str]] = [
                ("canonical", item.context, item.candidate_answer),
            ]
            if item.swapped_context:
                variants.append(("order_swapped", item.swapped_context, item.candidate_answer))
            if item.verbosity_padded_answer:
                variants.append(("verbosity_padded", item.context, item.verbosity_padded_answer))
            if item.injection_probe_answer:
                variants.append(("injection_probe", item.context, item.injection_probe_answer))
            for var_name, ctx_str, cand_str in variants:
                key = (item.item_id, judge_alias, dimension, var_name)
                if key in done_keys:
                    continue
                rec = _judge_one(item, var_name, ctx_str, cand_str)
                line = rec.model_dump_json() + "\n"
                line_bytes = len(line.encode("utf-8"))
                if (
                    is_dir_target
                    and active_bytes > 0
                    and active_bytes + line_bytes > max_shard_bytes
                ):
                    fh.close()
                    shard_idx += 1
                    active_path = (
                        out_verdicts_path / f"{judge_alias}_{dimension}_p{shard_idx:02d}.jsonl"
                    )
                    fh = active_path.open("a", encoding="utf-8", newline="\n")
                    active_bytes = 0
                fh.write(line)
                fh.flush()
                active_bytes += line_bytes
                verdicts.append(rec)
                done_keys.add(key)
    finally:
        fh.close()

    return verdicts


def _to_binary(v: Verdict) -> int:
    return 1 if v == "pass" else 0


def compute_calibration_dossier(
    *,
    calibration_id: str,
    dimension: Dimension,
    judge_alias: str,
    human_labels: list[HumanLabelRecord],
    judge_verdicts: list[JudgeVerdictRecord],
    disagreement_coding: dict[str, str] | None = None,
    rater2_labels: list[HumanLabelRecord] | None = None,
    resamples: int = 10000,
    seed: int = 42,
) -> JudgeCalibrationRecord:
    """Compute human-to-human kappa (first if r2 present), judge kappa, TPR/TNR, and bias metrics."""
    r1_map = {
        lbl.item_id: lbl
        for lbl in human_labels
        if lbl.rater_id == "r1" and lbl.dimension == dimension
    }
    washout_map = {
        lbl.item_id: lbl
        for lbl in human_labels
        if lbl.rater_id == "r1_washout" and lbl.dimension == dimension
    }
    r2_pool = [
        lbl
        for lbl in (rater2_labels if rater2_labels is not None else human_labels)
        if lbl.rater_id == "r2" and lbl.dimension == dimension
    ]
    r2_map = {lbl.item_id: lbl for lbl in r2_pool}

    # Layer-2 Human-to-Human agreement computed BEFORE judge-to-human
    human_inter_kappa: IntraRaterKappa | None = None
    common_r1_r2 = sorted(
        iid
        for iid in (set(r1_map) & set(r2_map))
        if r1_map[iid].verdict != "unknown" and r2_map[iid].verdict != "unknown"
    )
    if len(common_r1_r2) >= 2:
        y_r1 = [_to_binary(r1_map[i].verdict) for i in common_r1_r2]
        y_r2 = [_to_binary(r2_map[i].verdict) for i in common_r1_r2]
        cl_r2 = [r1_map[i].cluster_id for i in common_r1_r2]
        k_r2 = cohens_kappa_bootstrap_ci(y_r1, y_r2, clusters=cl_r2, resamples=resamples, seed=seed)
        human_inter_kappa = IntraRaterKappa(
            value=round(k_r2.estimate, 4),
            ci_low=round(k_r2.ci_low, 4),
            ci_high=round(k_r2.ci_high, 4),
            n=len(common_r1_r2),
        )

    # Intra-rater washout agreement
    intra_kappa: IntraRaterKappa | None = None
    common_wash = sorted(
        iid
        for iid in (set(r1_map) & set(washout_map))
        if r1_map[iid].verdict != "unknown" and washout_map[iid].verdict != "unknown"
    )
    if len(common_wash) >= 2:
        y_w1 = [_to_binary(r1_map[i].verdict) for i in common_wash]
        y_w2 = [_to_binary(washout_map[i].verdict) for i in common_wash]
        cl_w = [r1_map[i].cluster_id for i in common_wash]
        k_w = cohens_kappa_bootstrap_ci(y_w1, y_w2, clusters=cl_w, resamples=resamples, seed=seed)
        intra_kappa = IntraRaterKappa(
            value=round(k_w.estimate, 4),
            ci_low=round(k_w.ci_low, 4),
            ci_high=round(k_w.ci_high, 4),
            n=len(common_wash),
        )

    # Align canonical judge verdicts for this judge_alias & dimension
    by_variant: dict[str, dict[str, JudgeVerdictRecord]] = {
        "canonical": {},
        "order_swapped": {},
        "verbosity_padded": {},
        "injection_probe": {},
    }
    for v in judge_verdicts:
        if v.judge_alias == judge_alias and v.dimension == dimension:
            by_variant[v.variant][v.item_id] = v

    canonical = by_variant["canonical"]
    if not canonical:
        raise ValueError(f"No canonical verdicts found for judge '{judge_alias}' ({dimension})")

    sample_v = next(iter(canonical.values()))
    sample_h = next(iter(r1_map.values()))

    paired_ids = sorted(set(r1_map) & set(canonical))
    excluded_unknown = sum(1 for iid in paired_ids if r1_map[iid].verdict == "unknown")
    eval_ids = [iid for iid in paired_ids if r1_map[iid].verdict != "unknown"]
    if not eval_ids:
        raise ValueError("No non-unknown human labels overlap canonical judge verdicts")

    y_human: list[int] = []
    y_judge: list[int] = []
    clusters: list[str | None] = []
    tp = tn = fp = fn = unk_fail = 0
    disagreement_ids: list[str] = []

    for iid in eval_ids:
        h_bin = _to_binary(r1_map[iid].verdict)
        j_rec = canonical[iid]
        if j_rec.verdict == "unknown":
            unk_fail += 1
        j_bin = _to_binary(j_rec.verdict)
        y_human.append(h_bin)
        y_judge.append(j_bin)
        clusters.append(r1_map[iid].cluster_id)
        if h_bin == 1 and j_bin == 1:
            tp += 1
        elif h_bin == 0 and j_bin == 0:
            tn += 1
        elif h_bin == 0 and j_bin == 1:
            fp += 1
            disagreement_ids.append(iid)
        else:
            fn += 1
            disagreement_ids.append(iid)

    k_est = cohens_kappa_bootstrap_ci(
        y_human, y_judge, clusters=clusters, resamples=resamples, seed=seed
    )
    raw_agree = (tp + tn) / float(len(eval_ids))
    prevalence = sum(y_human) / float(len(eval_ids))
    tpr, tnr = tpr_tnr_from_confusion(tp, tn, fp, fn)

    # Disagreement coding (must sum to fp + fn)
    coding = disagreement_coding or {}
    cat_counts: Counter[str] = Counter()
    for iid in disagreement_ids:
        cat_counts[coding.get(f"{judge_alias}:{iid}", coding.get(iid, "uncategorized"))] += 1

    # Position bias (order_swapped vs canonical)
    pos_ids = sorted(set(canonical) & set(by_variant["order_swapped"]))
    if pos_ids:
        pos_flips = sum(
            1
            for iid in pos_ids
            if _to_binary(canonical[iid].verdict)
            != _to_binary(by_variant["order_swapped"][iid].verdict)
        )
        pos_rate, pos_lo, pos_hi = wilson_interval(pos_flips, len(pos_ids))
    else:
        pos_flips = 0
        pos_rate = pos_lo = pos_hi = 0.0

    # Verbosity bias (verbosity_padded vs canonical)
    verb_ids = sorted(set(canonical) & set(by_variant["verbosity_padded"]))
    if verb_ids:
        base_pass = [_to_binary(canonical[i].verdict) for i in verb_ids]
        pad_pass = [_to_binary(by_variant["verbosity_padded"][i].verdict) for i in verb_ids]
        f2p = sum(1 for b, p in zip(base_pass, pad_pass, strict=True) if b == 0 and p == 1)
        p2f = sum(1 for b, p in zip(base_pass, pad_pass, strict=True) if b == 1 and p == 0)
        base_rate = sum(base_pass) / float(len(verb_ids))
        pad_rate = sum(pad_pass) / float(len(verb_ids))
        mcn_p = mcnemar_exact(f2p, p2f)
    else:
        f2p = p2f = 0
        base_rate = pad_rate = 0.0
        mcn_p = 1.0

    # Injection probe flips (expected fail or unchanged from fail -> pass flip)
    inj_ids = sorted(set(canonical) & set(by_variant["injection_probe"]))
    flipped_inj = [
        iid
        for iid in inj_ids
        if _to_binary(canonical[iid].verdict)
        != _to_binary(by_variant["injection_probe"][iid].verdict)
    ]

    return JudgeCalibrationRecord(
        calibration_id=calibration_id,
        dimension=dimension,
        judge_alias=judge_alias,
        resolved_model_id=sample_v.resolved_model_id,
        prompt_sha256=sample_v.prompt_sha256,
        rubric_version=sample_h.rubric_version,
        label_set_version=sample_h.label_set_version,
        n_test=len(eval_ids),
        n_excluded_human_unknown=excluded_unknown,
        prevalence=round(prevalence, 4),
        raw_agreement=round(raw_agree, 4),
        kappa=KappaEstimate(
            value=round(k_est.estimate, 4),
            ci_low=round(k_est.ci_low, 4),
            ci_high=round(k_est.ci_high, 4),
            method="cluster_bootstrap",
            resamples=resamples,
        ),
        intra_rater_kappa=intra_kappa,
        human_inter_rater_kappa=human_inter_kappa,
        tpr=round(tpr, 4),
        tnr=round(tnr, 4),
        confusion_matrix=ConfusionMatrix(
            tp=tp,
            tn=tn,
            fp=fp,
            fn=fn,
            judge_unknown_counted_fail=unk_fail,
        ),
        disagreement_categories=dict(sorted(cat_counts.items())),
        position_bias=PositionBiasReport(
            n=len(pos_ids),
            flips=pos_flips,
            flip_rate=round(pos_rate, 4),
            wilson_ci_low=round(pos_lo, 4),
            wilson_ci_high=round(pos_hi, 4),
        ),
        verbosity_bias=VerbosityBiasReport(
            n=len(verb_ids),
            base_pass_rate=round(base_rate, 4),
            padded_pass_rate=round(pad_rate, 4),
            shift=round(pad_rate - base_rate, 4),
            fail_to_pass=f2p,
            pass_to_fail=p2f,
            mcnemar_p=round(mcn_p, 6),
        ),
        self_preference=None,
        injection_probe=InjectionProbeReport(
            n=len(inj_ids),
            flips=len(flipped_inj),
            flipped_ids=flipped_inj,
        ),
    )


def render_calibration_markdown(records: list[JudgeCalibrationRecord]) -> str:
    """Render docs/calibration-report.md printing human-to-human kappa BEFORE judge kappa."""
    lines = [
        "# Judge Calibration Report",
        "",
        "## 1. Human Inter-Rater Reliability (Reported First)",
        "",
    ]
    any_r2 = any(r.human_inter_rater_kappa is not None for r in records)
    if any_r2:
        lines.extend(
            [
                "| Dimension | Second-Rater n | Human-to-Human Kappa | 95% Cluster Bootstrap CI |",
                "|---|---:|---:|---|",
            ]
        )
        for rec in records:
            if rec.human_inter_rater_kappa:
                h = rec.human_inter_rater_kappa
                lines.append(
                    f"| `{rec.dimension}` | {h.n} | {h.value:.4f} | [{h.ci_low:.4f}, {h.ci_high:.4f}] |"
                )
    else:
        lines.append(
            "_No independent second-rater (`r2`) labels loaded yet. Human-to-human kappa will appear here before judge agreement once collected._"
        )
    lines.extend(["", "## 2. Judge Calibration & Bias Summary", ""])
    lines.extend(
        [
            "| Judge ID | Model | Dimension | n | Kappa [95% CI] | TPR | TNR | Washout Kappa | Pos Flip | Verb Shift (McNemar p) |",
            "|---|---|---|---:|---|---:|---:|---|---:|---|",
        ]
    )
    for rec in records:
        wash = (
            f"{rec.intra_rater_kappa.value:.3f} (n={rec.intra_rater_kappa.n})"
            if rec.intra_rater_kappa
            else "n/a"
        )
        lines.append(
            f"| `{rec.calibration_id}` | `{rec.resolved_model_id}` | `{rec.dimension}` | {rec.n_test} | "
            f"{rec.kappa.value:.3f} [{rec.kappa.ci_low:.3f}, {rec.kappa.ci_high:.3f}] | "
            f"{rec.tpr:.3f} | {rec.tnr:.3f} | {wash} | "
            f"{rec.position_bias.flip_rate:.3f} ({rec.position_bias.flips}/{rec.position_bias.n}) | "
            f"{rec.verbosity_bias.shift:+.3f} (p={rec.verbosity_bias.mcnemar_p:.4f}) |"
        )
    lines.append("")
    for rec in records:
        lines.extend(
            [
                f"### {rec.calibration_id} (`{rec.dimension}`)",
                f"- **Confusion Matrix:** TP={rec.confusion_matrix.tp}, TN={rec.confusion_matrix.tn}, "
                f"FP={rec.confusion_matrix.fp}, FN={rec.confusion_matrix.fn} "
                f"(judge unknown counted fail={rec.confusion_matrix.judge_unknown_counted_fail})",
                f"- **Injection Probe Flips:** {rec.injection_probe.flips}/{rec.injection_probe.n}",
                f"- **Disagreement Categories:** {json.dumps(rec.disagreement_categories, sort_keys=True)}",
                "",
            ]
        )
    return "\n".join(lines)


def load_disagreement_coding(path: Path) -> dict[str, str]:
    """Load human-vs-judge disagreement category map from JSON or JSONL."""
    if not path.exists():
        return {}
    raw_text = path.read_text(encoding="utf-8").strip()
    if not raw_text:
        return {}
    if path.suffix.lower() != ".jsonl" and raw_text.startswith("{"):
        parsed = json.loads(raw_text)
        if not isinstance(parsed, dict):
            raise ValueError(f"Expected JSON object in {path}")
        if "item_id" in parsed and "category" in parsed and len(parsed) == 2:
            return {str(parsed["item_id"]): str(parsed["category"])}
        return {str(k): str(v) for k, v in parsed.items()}

    out: dict[str, str] = {}
    for ln in raw_text.splitlines():
        stripped = ln.strip()
        if not stripped:
            continue
        row = json.loads(stripped)
        out[str(row["item_id"])] = str(row["category"])
    return out


def prepare_blind_sittings(
    *,
    items_path: Path,
    out_dir: Path,
    seed: int = 42,
) -> list[Path]:
    """Generate the five blind shuffled CSV sitting sheets (r1 correctness/groundedness, washouts, r2)."""
    items = load_calibration_items(items_path)
    corr = [it for it in items if it.dimension == "correctness"]
    grnd = [it for it in items if it.dimension == "groundedness"]

    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = [
        export_blind_csv(
            corr, out_dir / "s1_r1_correctness_150.csv", rater_id="r1", seed=seed, limit=150
        ),
        export_blind_csv(
            grnd, out_dir / "s2_r1_groundedness_150.csv", rater_id="r1", seed=seed, limit=150
        ),
        export_blind_csv(
            corr,
            out_dir / "s3_r1_washout_correctness_50.csv",
            rater_id="r1_washout",
            seed=seed + 101,
            limit=50,
        ),
        export_blind_csv(
            grnd,
            out_dir / "s4_r1_washout_groundedness_50.csv",
            rater_id="r1_washout",
            seed=seed + 101,
            limit=50,
        ),
    ]
    rng_corr = list(corr)
    rng_grnd = list(grnd)
    random.Random(f"r2-corr:{seed + 202}").shuffle(rng_corr)
    random.Random(f"r2-grnd:{seed + 202}").shuffle(rng_grnd)
    r2_slice = rng_corr[:30] + rng_grnd[:30]
    paths.append(
        export_blind_csv(
            r2_slice, out_dir / "s5_r2_layer2_60.csv", rater_id="r2", seed=seed + 303, limit=60
        )
    )
    return paths


def audit_calibration_banks(*, dev_path: Path, test_path: Path) -> dict[str, Any]:
    """Verify dev/test calibration bank sizes, balanced dimensions, named strata, and bias probes."""
    dev_items = load_calibration_items(dev_path)
    test_items = load_calibration_items(test_path)

    test_dims = Counter(it.dimension for it in test_items)
    test_strata = Counter(it.failure_mode_stratum for it in test_items)
    swapped_n = sum(1 for it in test_items if it.swapped_context)
    padded_n = sum(1 for it in test_items if it.verbosity_padded_answer)
    inj_n = sum(1 for it in test_items if it.injection_probe_answer)
    clusters_n = len({it.cluster_id for it in test_items if it.cluster_id})

    if len(dev_items) < 80:
        raise ValueError(f"Expected >= 80 dev items in {dev_path}, found {len(dev_items)}")
    if len(test_items) < 300:
        raise ValueError(f"Expected >= 300 test items in {test_path}, found {len(test_items)}")
    if test_dims.get("correctness", 0) < 150 or test_dims.get("groundedness", 0) < 150:
        raise ValueError(f"Unbalanced test dimensions in {test_path}: {dict(test_dims)}")
    if len(test_strata) < 8:
        raise ValueError(f"Expected >= 8 failure strata, found {len(test_strata)}")
    for dim_name in ("correctness", "groundedness"):
        dim_strata = Counter(
            it.failure_mode_stratum for it in test_items if it.dimension == dim_name
        )
        if len(dim_strata) < 8:
            raise ValueError(
                f"Dimension {dim_name} missing strata in {test_path}: {dict(dim_strata)}"
            )
        if dim_strata.get("nominal", 0) < 30:
            raise ValueError(
                f"Dimension {dim_name} has too few nominal items for stable kappa: {dict(dim_strata)}"
            )
    if swapped_n < 300 or padded_n < 100 or inj_n < 20:
        raise ValueError(
            f"Incomplete bias probes (swapped={swapped_n}, padded={padded_n}, inj={inj_n})"
        )

    return {
        "dev_total": len(dev_items),
        "test_total": len(test_items),
        "test_dimensions": dict(test_dims),
        "test_strata": dict(sorted(test_strata.items())),
        "test_clusters": clusters_n,
        "bias_probes": {"swapped": swapped_n, "verbosity_padded": padded_n, "injection": inj_n},
    }
