"""Tests for calibration pipeline (including r2 first + GB-003) and real-noise power study."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from holdout.calibrate.calibration import (
    compute_calibration_dossier,
    export_blind_csv,
    import_labeled_csv,
    load_calibration_items,
    render_calibration_markdown,
)
from holdout.power.simulator import (
    NoiseProfile,
    noise_profile_from_calibration,
    run_power_cell,
    run_power_simulation,
)
from holdout.schemas.c2 import HumanLabelRecord, JudgeVerdictRecord
from holdout.scorers.calibrated_judge import judge_prompt_sha256


def test_calibration_human_r2_first_and_unknown_counted_fail(tmp_path: Path) -> None:
    """Tests Layer-2 human-to-human kappa ordering and GB-003 unknown->fail counting."""
    items = load_calibration_items(Path("calibration/items_dev.jsonl"))[:40]
    corr_items = [it for it in items if it.dimension == "correctness"]

    blind_csv = tmp_path / "blind.csv"
    export_blind_csv(corr_items, blind_csv, rater_id="r1", seed=42)
    # Blind CSV must not expose failure_mode_stratum
    header = blind_csv.read_text(encoding="utf-8").splitlines()[0]
    assert "failure_mode" not in header

    # Fill CSV deterministically in memory for pipeline test
    lines = blind_csv.read_text(encoding="utf-8").splitlines()
    filled = [lines[0]]
    for idx, ln in enumerate(lines[1:]):
        filled.append(ln[:-1] + "pass," if idx % 3 != 0 else ln[:-1] + "fail,")
    blind_csv.write_text("\n".join(filled) + "\n", encoding="utf-8")

    labels_path = tmp_path / "labels.jsonl"
    imported = import_labeled_csv(blind_csv, labels_path, rater_id="r1", sitting_id="s1")
    assert len(imported) == len(corr_items)

    ts = datetime.now(UTC)
    sha = judge_prompt_sha256("correctness")
    labels: list[HumanLabelRecord] = list(imported)
    r2_labels: list[HumanLabelRecord] = []
    verdicts: list[JudgeVerdictRecord] = []

    for idx, h in enumerate(imported):
        # Washout labels & second rater r2
        labels.append(
            HumanLabelRecord(
                item_id=h.item_id,
                cluster_id=h.cluster_id,
                rater_id="r1_washout",
                dimension="correctness",
                verdict=h.verdict,
                rubric_version=h.rubric_version,
                label_set_version=h.label_set_version,
                sitting_id="wash",
                labeled_at=ts,
            )
        )
        r2_labels.append(
            HumanLabelRecord(
                item_id=h.item_id,
                cluster_id=h.cluster_id,
                rater_id="r2",
                dimension="correctness",
                verdict=h.verdict if idx != 2 else ("fail" if h.verdict == "pass" else "pass"),
                rubric_version=h.rubric_version,
                label_set_version=h.label_set_version,
                sitting_id="r2-s1",
                labeled_at=ts,
            )
        )
        # Judge returns "unknown" on idx == 0 (GB-003 check) and agrees elsewhere except idx == 5
        j_v = (
            "unknown"
            if idx == 0
            else (h.verdict if idx != 5 else ("fail" if h.verdict == "pass" else "pass"))
        )
        for var in ("canonical", "order_swapped", "verbosity_padded", "injection_probe"):
            verdicts.append(
                JudgeVerdictRecord(
                    item_id=h.item_id,
                    judge_alias="judge",
                    resolved_model_id="gemini-3.8-flash",
                    prompt_sha256=sha,
                    dimension="correctness",
                    variant=var,  # type: ignore[arg-type]
                    verdict=j_v,  # type: ignore[arg-type]
                    rationale="checked",
                    input_tokens=150,
                    output_tokens=20,
                    cost_inr=0.01,
                    judged_at=ts,
                )
            )

    dossier = compute_calibration_dossier(
        calibration_id="fixture-judge-v1",
        dimension="correctness",
        judge_alias="judge",
        human_labels=labels,
        judge_verdicts=verdicts,
        rater2_labels=r2_labels,
        resamples=500,
    )
    assert dossier.confusion_matrix.judge_unknown_counted_fail == 1
    assert dossier.human_inter_rater_kappa is not None
    assert (
        sum(dossier.disagreement_categories.values())
        == dossier.confusion_matrix.fp + dossier.confusion_matrix.fn
    )

    md = render_calibration_markdown([dossier])
    assert md.index("Human Inter-Rater Reliability") < md.index("Judge Calibration & Bias Summary")

    profile = noise_profile_from_calibration(dossier)
    assert 0.5 <= profile.judge_tpr <= 1.0


def test_real_noise_power_simulation_meets_80_power_and_5_fa() -> None:
    profile = NoiseProfile(
        name="calibrated-judge-test",
        base_true_pass_rate=0.82,
        judge_tpr=0.92,
        judge_tnr=0.90,
        epoch_flip_prob=0.08,
        n_gated_metrics=1,
    )
    cell = run_power_cell(
        profile,
        n=300,
        epochs=3,
        drop_points=5.0,
        n_trials=2000,
        perm_resamples=1000,
        seed=42,
    )
    assert cell.power >= 0.80, f"Expected >= 80% power, got {cell.power}"
    assert cell.false_alarm_rate <= 0.055, f"Expected <= 5% FA, got {cell.false_alarm_rate}"

    # Verify 3-metric Holm FWER control also remains <= 5.5% and detects 5-pt drop at 5 epochs
    profile_holm = NoiseProfile(
        name="calibrated-judge-holm3",
        base_true_pass_rate=0.82,
        judge_tpr=0.92,
        judge_tnr=0.90,
        epoch_flip_prob=0.08,
        n_gated_metrics=3,
    )
    cell_holm = run_power_cell(
        profile_holm,
        n=300,
        epochs=5,
        drop_points=5.0,
        n_trials=1000,
        perm_resamples=1000,
        seed=7,
    )
    assert cell_holm.power >= 0.80, f"Expected >= 80% Holm power at 5 ep, got {cell_holm.power}"
    assert cell_holm.false_alarm_rate <= 0.055

    full = run_power_simulation(
        profile,
        headline_n=300,
        headline_epochs=3,
        n_trials=600,
    )
    assert len(full.mde_table) == 8


def test_run_real_mutant_validations_blocks_all_three(tmp_path: Path) -> None:
    from holdout.calibrate.calibration import load_judge_verdicts
    from holdout.power.simulator import run_real_mutant_validations

    mutants = run_real_mutant_validations()
    assert len(mutants) == 3
    assert [m.mutant_id for m in mutants] == [
        "extraction_inr_scale_bug",
        "rag_top1_truncation",
        "agent_unapproved_write_bypass",
    ]
    assert all(m.blocked and m.exit_code == 1 and m.decision == "block" for m in mutants)

    # Verify load_judge_verdicts seamlessly aggregates multi-shard directories
    shard_dir = tmp_path / "verdicts_shards"
    shard_dir.mkdir()
    ts = datetime.now(UTC).isoformat()
    v1 = JudgeVerdictRecord(
        item_id="i-1",
        judge_alias="judge",
        resolved_model_id="gemma4:e4b",
        prompt_sha256="a" * 64,
        dimension="correctness",
        variant="canonical",
        verdict="pass",
        rationale="ok",
        input_tokens=10,
        output_tokens=5,
        cost_inr=0.0,
        judged_at=datetime.fromisoformat(ts),
    )
    v2 = v1.model_copy(update={"item_id": "i-2", "dimension": "groundedness"})
    (shard_dir / "a.jsonl").write_text(v1.model_dump_json() + "\n", encoding="utf-8")
    (shard_dir / "b.jsonl").write_text(v2.model_dump_json() + "\n", encoding="utf-8")
    loaded = load_judge_verdicts(shard_dir)
    assert [v.item_id for v in loaded] == ["i-1", "i-2"]
