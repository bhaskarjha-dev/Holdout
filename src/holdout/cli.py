"""Holdout CLI exposing init, run, results, gate, label, calibrate, power, taxonomy, online, export, adoption, evidence, and demo."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import typer
from rich.console import Console
from rich.prompt import Prompt

import holdout
from holdout.adoption.checker import check_adoption
from holdout.calibrate.calibration import (
    audit_calibration_banks,
    compute_calibration_dossier,
    export_blind_csv,
    import_labeled_csv,
    load_calibration_items,
    load_disagreement_coding,
    load_human_labels,
    load_judge_verdicts,
    prepare_blind_sittings,
    render_calibration_markdown,
    run_live_judge_calibration,
)
from holdout.evidence.generator import generate_evidence_report
from holdout.exporters.promptfoo import export_cases_to_promptfoo
from holdout.gate.engine import (
    evaluate_gate,
    find_relevant_changed_files,
    load_base_gate_config,
    render_gate_markdown,
)
from holdout.online.batch import promote_feedback_batch
from holdout.power.simulator import (
    NoiseProfile,
    noise_profile_from_calibration,
    run_power_simulation,
    run_real_mutant_validations,
)
from holdout.runner.inspect_adapter import current_git_sha, load_c2_cases
from holdout.schemas.c2 import (
    CaseMetadata,
    CaseRecord,
    Dimension,
    HumanLabelRecord,
    JudgeCalibrationRecord,
    RaterId,
    RunResults,
    SampleResult,
    Verdict,
)
from holdout.schemas.consumed import ModelsConfig
from holdout.taxonomy.analyzer import analyze_taxonomy, render_taxonomy_markdown

app = typer.Typer(name="holdout", no_args_is_help=True, add_completion=False)
label_app = typer.Typer(name="label", help="Blind randomized human labeling workflows.")
export_app = typer.Typer(name="export", help="Export suites to external formats.")
app.add_typer(label_app, name="label")
app.add_typer(export_app, name="export")

console = Console()


def _load_samples(path: Path) -> list[SampleResult]:
    return [
        SampleResult.model_validate_json(ln)
        for ln in path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]


@app.command()
def version() -> None:
    """Print Holdout version."""
    typer.echo(f"holdout {holdout.__version__}")


@app.command()
def init(
    target_dir: Path = typer.Argument(Path("."), help="Target repository directory to scaffold"),
    suite_name: str = typer.Option("starter", help="Starter suite name"),
) -> None:
    """Scaffold holdout.toml, starter C2 JSONL dataset, and hardened workflow."""
    target_dir.mkdir(parents=True, exist_ok=True)
    suites_dir = target_dir / "suites" / suite_name
    suites_dir.mkdir(parents=True, exist_ok=True)
    wf_dir = target_dir / ".github" / "workflows"
    wf_dir.mkdir(parents=True, exist_ok=True)

    toml_content = f"""[suite]
name = "{suite_name}"
dataset = "suites/{suite_name}/cases.jsonl"
dataset_version = "1.0.0"
epochs = 1
target_mde_points = 5.0

[gate]
decision_test = "sign_flip"
family_alpha = 0.05
min_judge_kappa = 0.70
min_judge_kappa_ci_low = 0.60
max_baseline_age_days = 7
relevant_globs = ["src/**", "prompts/**", "holdout.toml"]

[[metrics]]
name = "normalized_regulatory_scorer"
direction = "higher_is_better"
role = "gated"
is_judged = false

[budgets]
max_cost_inr_per_case = 0.50
max_p95_latency_s = 2.5
"""
    (target_dir / "holdout.toml").write_text(toml_content, encoding="utf-8")

    starter_cases = [
        CaseRecord(
            id=f"{suite_name}-001",
            input="State the minimum CRAR for Scheduled Commercial Banks under RBI Master Circular.",
            target="9%",
            metadata=CaseMetadata(
                split="test",
                suite_kind="offline",
                tier="regression",
                source="hand",
                tags=["rbi", "capital"],
                fixture_prediction="9%",
            ),
        ),
        CaseRecord(
            id=f"{suite_name}-002",
            input="Normalize circular RBI / 2025 - 26 / 104.",
            target="RBI/2025-26/104",
            metadata=CaseMetadata(
                split="test",
                suite_kind="offline",
                tier="regression",
                source="hand",
                tags=["rbi", "identifier"],
                fixture_prediction="RBI/2025-26/104",
            ),
        ),
    ]
    cases_path = suites_dir / "cases.jsonl"
    cases_path.write_text(
        "\n".join(c.model_dump_json() for c in starter_cases) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    wf_template = Path("templates/adopter/generic/holdout-gate.yml")
    if wf_template.exists():
        (wf_dir / "holdout-gate.yml").write_text(
            wf_template.read_text(encoding="utf-8"), encoding="utf-8"
        )
    if Path("prices.yaml").exists() and not (target_dir / "prices.yaml").exists():
        (target_dir / "prices.yaml").write_text(
            Path("prices.yaml").read_text(encoding="utf-8"), encoding="utf-8"
        )
    console.print(f"[green]Initialized Holdout scaffold in {target_dir}[/green]")


@app.command()
def run(
    suite: str = typer.Option(
        "extraction", help="Suite name: extraction|rag|agent|indiafinbench|starter"
    ),
    dataset: Path | None = typer.Option(None, help="Path to C2 JSONL dataset"),
    epochs: int = typer.Option(1, help="Number of epochs per sample"),
    model: str = typer.Option("offline-fixture", help="Inspect model or 'offline-fixture'"),
    results_root: Path = typer.Option(Path("results"), help="Output root for C2 results"),
    scorer_kind: str = typer.Option(
        "normalized",
        help="normalized|exact|fuzzy|recall|c4|indiafinbench_strict|calibrated_judge|indiafinbench_composite",
    ),
    calibration_path: Path | None = typer.Option(
        None,
        help="JudgeCalibrationRecord JSON when using calibrated_judge or indiafinbench_composite",
    ),
    dimension: Dimension = typer.Option(
        "correctness", help="Judge dimension for calibrated_judge: correctness|groundedness"
    ),
    config: Path | None = typer.Option(
        None, help="Optional holdout.toml for preflight max_run_list_cost_inr enforcement"
    ),
    ignore_cost_cap: bool = typer.Option(
        False, help="Skip preflight list-cost cap check before launching live runs"
    ),
) -> None:
    """Run an Inspect AI evaluation suite and emit C2 results.json + samples.jsonl."""
    from inspect_ai.scorer import Scorer
    from inspect_ai.solver import Solver, generate, system_message

    from holdout.runner.inspect_adapter import (
        estimate_preflight_cost_inr,
        fixture_prediction_solver,
        router_prediction_solver,
        run_suite_with_inspect,
    )
    from holdout.schemas.c2 import CalibrationRef, GateConfig
    from holdout.schemas.consumed import ModelsConfig, PricesTable
    from holdout.scorers.c4_trajectory import c4_trajectory_scorer
    from holdout.scorers.calibrated_judge import calibrated_judge_scorer, load_verified_calibration
    from holdout.scorers.deterministic import (
        clause_recall_at_k,
        exact_match_scorer,
        fuzzy_match_scorer,
        indiafinbench_strict_scorer,
        normalized_regulatory_scorer,
    )
    from holdout.suites.indiafinbench import (
        SYSTEM_PROMPT as INDIAFINBENCH_SYSTEM_PROMPT,
    )
    from holdout.suites.indiafinbench import (
        extractive_baseline_solver,
    )

    ds_path = dataset or Path(f"suites/{suite}/cases.jsonl")
    if not ds_path.exists():
        raise typer.BadParameter(f"Dataset not found: {ds_path}")

    judged_metrics: set[str] | None = None
    cal_refs: dict[str, CalibrationRef] | None = None
    active_scorers: Scorer | list[Scorer]

    if scorer_kind in {"calibrated_judge", "indiafinbench_composite"}:
        if calibration_path is None:
            raise typer.BadParameter(
                f"--calibration-path is required when --scorer-kind={scorer_kind}"
            )
        _, cal_ref = load_verified_calibration(calibration_path, dimension=dimension)
        judge_sc = calibrated_judge_scorer(calibration_path=calibration_path, dimension=dimension)
        judged_metrics = {"calibrated_judge_scorer"}
        cal_refs = {"calibrated_judge_scorer": cal_ref}
        active_scorers = (
            [indiafinbench_strict_scorer(), judge_sc]
            if scorer_kind == "indiafinbench_composite"
            else judge_sc
        )
    else:
        scorer_map = {
            "normalized": normalized_regulatory_scorer(),
            "exact": exact_match_scorer(),
            "fuzzy": fuzzy_match_scorer(),
            "recall": clause_recall_at_k(k=5),
            "c4": c4_trajectory_scorer(),
            "indiafinbench_strict": indiafinbench_strict_scorer(),
        }
        if scorer_kind not in scorer_map:
            raise typer.BadParameter(f"Unknown scorer_kind '{scorer_kind}'")
        active_scorers = scorer_map[scorer_kind]

    use_mock = model == "offline-fixture"
    models_cfg = (
        ModelsConfig.from_yaml_path("models.yaml") if Path("models.yaml").exists() else None
    )
    prices_tbl = (
        PricesTable.from_yaml_path("prices.yaml")
        if Path("prices.yaml").exists()
        else PricesTable(as_of_date="2026-11-28", usd_to_inr=84.5, models={})
    )

    router_alias: str | None = None
    if model.startswith("router:"):
        router_alias = model.removeprefix("router:")
    elif models_cfg is not None and model in models_cfg.aliases:
        router_alias = model

    if router_alias is not None:
        if models_cfg is None or router_alias not in models_cfg.aliases:
            raise typer.BadParameter(f"Unknown router alias '{router_alias}' in models.yaml")
        resolved_model_label = models_cfg.aliases[router_alias].model
        inspect_model = "mockllm/model"
    else:
        resolved_model_label = "deterministic-baseline" if use_mock else model
        inspect_model = "mockllm/model" if use_mock else model

    # Pre-flight list-cost cap check prior to live inference
    cfg_path = config or Path(f"suites/{suite}/holdout.toml")
    if not use_mock and not ignore_cost_cap and cfg_path.exists():
        gate_cfg = GateConfig.from_toml_path(cfg_path)
        max_run_cost = gate_cfg.budgets.max_run_list_cost_inr
        if max_run_cost is not None:
            n_cases = len(load_c2_cases(ds_path))
            projected = estimate_preflight_cost_inr(
                n_cases=n_cases,
                epochs=epochs,
                model_id=resolved_model_label.split("/")[-1],
                prices=prices_tbl,
            )
            if projected > max_run_cost:
                console.print(
                    f"[red]Pre-flight list-cost cap exceeded[/red]: projected INR {projected:.4f} > max_run_list_cost_inr={max_run_cost:.4f}"
                )
                raise typer.Exit(code=1)

    if use_mock:
        solver_impl: Solver | list[Solver] = (
            extractive_baseline_solver()
            if suite == "indiafinbench"
            else fixture_prediction_solver()
        )
    elif router_alias is not None:
        sys_prompt = (
            INDIAFINBENCH_SYSTEM_PROMPT
            if suite == "indiafinbench"
            else "Answer concisely using verified regulatory context."
        )
        solver_impl = router_prediction_solver(alias=router_alias, system_prompt=sys_prompt)
    else:
        sys_prompt = (
            INDIAFINBENCH_SYSTEM_PROMPT
            if suite == "indiafinbench"
            else "Answer concisely using verified regulatory context."
        )
        solver_impl = [system_message(sys_prompt), generate()]

    suite_card = Path(f"suites/{suite}/dataset-card.json")
    resolved_card = (
        suite_card
        if suite_card.exists() and ds_path.name in {"cases.jsonl", "indiafinbench.jsonl"}
        else None
    )
    suite_kind = "agent" if suite == "agent" else "offline"

    run_res, _, out_dir = run_suite_with_inspect(
        suite=suite,
        suite_kind=suite_kind,
        dataset_path=ds_path,
        dataset_version="1.0.0",
        card_path=resolved_card,
        scorers=active_scorers,
        solver_impl=solver_impl,
        model=inspect_model,
        model_aliases={"default": resolved_model_label},
        epochs=epochs,
        results_root=results_root,
        judged_metrics=judged_metrics,
        calibration_refs=cal_refs,
    )
    console.print(f"[green]Suite '{suite}' completed -> {out_dir}[/green]")
    for m in run_res.metrics:
        console.print(f"  {m.name}: {m.value:.4f} [{m.ci_low:.4f}, {m.ci_high:.4f}] (n={m.n})")


@app.command()
def results(
    results_json: Path = typer.Argument(..., help="Path to C2 results.json"),
) -> None:
    """Display metrics and calibration references from a C2 results.json artifact."""
    run = RunResults.model_validate_json(results_json.read_text(encoding="utf-8"))
    console.print(
        f"[bold]{run.suite}[/bold] ({run.suite_kind}) v{run.dataset_version} @ {run.commit_sha}"
    )
    for m in run.metrics:
        cal_txt = (
            f" | cal={m.calibration_ref.calibration_id} kappa={m.calibration_ref.kappa:.3f}"
            if m.calibration_ref
            else ""
        )
        console.print(
            f"- {m.name} [{m.role}]: {m.value:.4f} [{m.ci_low:.4f}, {m.ci_high:.4f}] n={m.n}{cal_txt}"
        )


@app.command()
def gate(
    config: Path = typer.Option(Path("holdout.toml"), help="Path to holdout.toml"),
    base_dir: Path = typer.Option(..., help="Directory holding base results.json + samples.jsonl"),
    head_dir: Path = typer.Option(..., help="Directory holding head results.json + samples.jsonl"),
    base_ref: str | None = typer.Option(
        None, help="Git ref to read holdout.toml safely from base branch"
    ),
    summary_file: Path | None = typer.Option(
        None, help="Optional Markdown file (e.g. $GITHUB_STEP_SUMMARY)"
    ),
    calibration_dir: Path | None = typer.Option(
        Path("calibration/records"), help="Calibration records dir"
    ),
    skip_if_unchanged: bool = typer.Option(
        False, help="Skip gate and exit 0 when no files matching relevant_globs changed vs base-ref"
    ),
) -> None:
    """Run paired one-sided 5% regression gate and exit 0 (pass), 1 (block), or 2 (incomparable)."""
    gate_cfg = load_base_gate_config(config, base_ref=base_ref)
    if skip_if_unchanged and base_ref:
        changed = find_relevant_changed_files(gate_cfg.gate.relevant_globs, base_ref=base_ref)
        if not changed:
            msg = (
                f"## Holdout Gate Verdict: `SKIP` (suite `{gate_cfg.suite.name}`, exit `0`)\n\n"
                f"No files changed matching `relevant_globs` (`{gate_cfg.gate.relevant_globs}`) vs `{base_ref}`."
            )
            console.print(msg)
            if summary_file is not None:
                summary_file.parent.mkdir(parents=True, exist_ok=True)
                with summary_file.open("a", encoding="utf-8") as fh:
                    fh.write(msg + "\n")
            sys.exit(0)
    base_res = RunResults.model_validate_json(
        (base_dir / "results.json").read_text(encoding="utf-8")
    )
    head_res = RunResults.model_validate_json(
        (head_dir / "results.json").read_text(encoding="utf-8")
    )
    base_samples = _load_samples(base_dir / "samples.jsonl")
    head_samples = _load_samples(head_dir / "samples.jsonl")

    report = evaluate_gate(
        config=gate_cfg,
        base_results=base_res,
        base_samples=base_samples,
        head_results=head_res,
        head_samples=head_samples,
        calibration_dir=calibration_dir,
    )
    md = render_gate_markdown(report, suite=gate_cfg.suite.name)
    console.print(md)
    if summary_file is not None:
        summary_file.parent.mkdir(parents=True, exist_ok=True)
        with summary_file.open("a", encoding="utf-8") as fh:
            fh.write(md + "\n")
    sys.exit(report.exit_code)


@label_app.command("interactive")
def label_interactive(
    items_path: Path = typer.Option(
        Path("calibration/items_test.jsonl"), help="Calibration items JSONL"
    ),
    out_path: Path = typer.Option(Path("calibration/labels.jsonl"), help="Output labels JSONL"),
    rater_id: RaterId = typer.Option("r1", help="r1 | r1_washout | r2"),
    dimension: Dimension = typer.Option("correctness", help="correctness | groundedness"),
    sitting_id: str = typer.Option("sitting-1", help="Sitting identifier"),
    limit: int = typer.Option(50, help="Max unlabeled items to label in this sitting"),
    seed: int = typer.Option(42, help="Shuffle seed"),
) -> None:
    """Interactive blind randomized terminal labeling UI (hides prior labels and hints)."""
    import random
    from datetime import UTC, datetime

    items = [it for it in load_calibration_items(items_path) if it.dimension == dimension]
    existing = load_human_labels(out_path)
    done_ids = {r.item_id for r in existing if r.rater_id == rater_id and r.dimension == dimension}
    remaining = [it for it in items if it.item_id not in done_ids]
    rng = random.Random(f"{rater_id}:{sitting_id}:{seed}")
    rng.shuffle(remaining)
    batch = remaining[:limit]

    console.print(
        f"[bold]Blind Labeling[/bold]: rater={rater_id}, dim={dimension}, remaining={len(remaining)}, batch={len(batch)}"
    )
    for idx, item in enumerate(batch, start=1):
        console.print(f"\n--- [{idx}/{len(batch)}] Item {item.item_id} ---")
        console.print(f"[cyan]Question:[/cyan] {item.question}")
        console.print(f"[cyan]Context:[/cyan] {item.context}")
        console.print(f"[cyan]Reference:[/cyan] {item.reference_answer}")
        console.print(f"[yellow]Candidate:[/yellow] {item.candidate_answer}")
        choice = Prompt.ask("Verdict", choices=["pass", "fail", "unknown", "quit"], default="pass")
        if choice == "quit":
            break
        note = Prompt.ask("Short note (optional)", default="")
        verdict_val: Verdict = choice  # type: ignore[assignment]
        rec = HumanLabelRecord(
            item_id=item.item_id,
            cluster_id=item.cluster_id,
            rater_id=rater_id,
            dimension=dimension,
            verdict=verdict_val,
            rubric_version="2026-11-28-v1",
            label_set_version="1.0.0",
            sitting_id=sitting_id,
            labeled_at=datetime.now(UTC),
            note=note,
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(rec.model_dump_json() + "\n")


@label_app.command("export-csv")
def label_export_csv(
    items_path: Path = typer.Option(Path("calibration/items_test.jsonl")),
    out_csv: Path = typer.Option(Path("calibration/sitting_blind.csv")),
    rater_id: RaterId = typer.Option("r1"),
    dimension: Dimension | None = typer.Option(
        None, help="Filter items by correctness|groundedness"
    ),
    skip_labeled: Path | None = typer.Option(
        None, help="Optional HumanLabelRecord JSONL to exclude already-labeled items for this rater"
    ),
    seed: int = typer.Option(42),
    limit: int | None = typer.Option(None),
) -> None:
    """Export shuffled blind items to CSV for offline sitting."""
    items = load_calibration_items(items_path)
    if dimension is not None:
        items = [it for it in items if it.dimension == dimension]
    if skip_labeled is not None and skip_labeled.exists():
        done = {
            (r.item_id, r.dimension)
            for r in load_human_labels(skip_labeled)
            if r.rater_id == rater_id
        }
        items = [it for it in items if (it.item_id, it.dimension) not in done]
    export_blind_csv(items, out_csv, rater_id=rater_id, seed=seed, limit=limit)
    console.print(
        f"[green]Exported {len(items) if limit is None else min(limit, len(items))} blind items -> {out_csv}[/green]"
    )


@label_app.command("import-csv")
def label_import_csv(
    csv_path: Path = typer.Argument(...),
    out_jsonl: Path = typer.Option(Path("calibration/labels.jsonl")),
    rater_id: RaterId = typer.Option("r1"),
    sitting_id: str = typer.Option("csv-import"),
) -> None:
    """Import completed blind CSV labels into HumanLabelRecord JSONL."""
    imported = import_labeled_csv(csv_path, out_jsonl, rater_id=rater_id, sitting_id=sitting_id)
    console.print(f"[green]Imported {len(imported)} labels -> {out_jsonl}[/green]")


@label_app.command("prepare-sittings")
def label_prepare_sittings(
    items_path: Path = typer.Option(Path("calibration/items_test.jsonl")),
    out_dir: Path = typer.Option(Path(".holdout_cache/sittings")),
    seed: int = typer.Option(42),
) -> None:
    """Export all five shuffled blind CSV sittings (300 r1 + 100 washout + 60 r2) into out_dir."""
    paths = prepare_blind_sittings(items_path=items_path, out_dir=out_dir, seed=seed)
    console.print(f"[green]Prepared {len(paths)} blind sitting CSV files in {out_dir}[/green]")
    for p in paths:
        console.print(f"  - {p}")


@label_app.command("code-disagreements")
def label_code_disagreements(
    labels_path: Path = typer.Option(Path("calibration/labels.jsonl")),
    verdicts_path: Path = typer.Option(Path("calibration/verdicts")),
    disagreements_path: Path = typer.Option(Path("calibration/disagreements.jsonl")),
    judge_alias: str = typer.Option("judge"),
    dimension: Dimension = typer.Option("correctness"),
) -> None:
    """Interactively categorize human-vs-judge disagreements (FP/FN) for AC1."""
    labels = load_human_labels(labels_path)
    verdicts = load_judge_verdicts(verdicts_path)
    existing = load_disagreement_coding(disagreements_path)
    r1_map = {
        lbl.item_id: lbl
        for lbl in labels
        if lbl.rater_id == "r1" and lbl.dimension == dimension and lbl.verdict != "unknown"
    }
    j_map = {
        v.item_id: v
        for v in verdicts
        if v.judge_alias == judge_alias and v.dimension == dimension and v.variant == "canonical"
    }
    mismatches = [
        iid
        for iid in sorted(set(r1_map) & set(j_map))
        if (r1_map[iid].verdict == "pass") != (j_map[iid].verdict == "pass") and iid not in existing
    ]
    console.print(f"[bold]Disagreements to code ({dimension}):[/bold] {len(mismatches)}")
    disagreements_path.parent.mkdir(parents=True, exist_ok=True)
    cats = [
        "wrong_conclusion",
        "hallucinated_citation",
        "wrong_number",
        "wrong_date",
        "stale_circular",
        "missed_refusal",
        "acl_leak",
        "rubric_ambiguity",
        "other",
    ]
    for iid in mismatches:
        console.print(
            f"\nItem [cyan]{iid}[/cyan] | r1={r1_map[iid].verdict} vs judge={j_map[iid].verdict}"
        )
        console.print(f"Judge rationale: {j_map[iid].rationale}")
        cat = Prompt.ask("Category", choices=[*cats, "quit"], default="rubric_ambiguity")
        if cat == "quit":
            break
        with disagreements_path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps({"item_id": iid, "category": cat}) + "\n")


@app.command()
def calibrate(
    labels_path: Path = typer.Option(Path("calibration/labels.jsonl")),
    verdicts_path: Path = typer.Option(Path("calibration/verdicts")),
    items_path: Path = typer.Option(Path("calibration/items_test.jsonl")),
    dev_items_path: Path = typer.Option(Path("calibration/items_dev.jsonl")),
    rater2_path: Path = typer.Option(Path("calibration/rater2.jsonl")),
    disagreements_path: Path = typer.Option(Path("calibration/disagreements.jsonl")),
    judge_alias: str | None = typer.Option(None),
    dimension: Dimension | None = typer.Option(None),
    calibration_id: str | None = typer.Option(None),
    out_dir: Path = typer.Option(Path("calibration/records")),
    report_md: Path = typer.Option(Path("docs/calibration-report.md")),
    live: bool = typer.Option(False, help="Run live free-tier judge verdicts first"),
) -> None:
    """Compute human-to-human kappa (first when present), judge kappa, TPR/TNR, and bias metrics."""
    if live:
        items = load_calibration_items(items_path)
        run_live_judge_calibration(
            items,
            judge_alias=judge_alias or "judge",
            dimension=dimension or "correctness",
            out_verdicts_path=verdicts_path,
        )

    labels = load_human_labels(labels_path)
    verdicts = load_judge_verdicts(verdicts_path)
    r2_labels = load_human_labels(rater2_path) if rater2_path.exists() else None

    if judge_alias is not None or dimension is not None or live:
        target_pairs: list[tuple[str, Dimension]] = [
            (judge_alias or "judge", dimension or "correctness")
        ]
    else:
        available_dims = {lbl.dimension for lbl in labels if lbl.rater_id == "r1"}
        seen_pairs: set[tuple[str, Dimension]] = {
            (v.judge_alias, v.dimension)
            for v in verdicts
            if v.variant == "canonical" and v.dimension in available_dims
        }
        target_pairs = sorted(seen_pairs)

    if not labels or not verdicts or not target_pairs:
        audit_dim: Dimension = dimension or "correctness"
        audit = audit_calibration_banks(dev_path=dev_items_path, test_path=items_path)
        dev_items = load_calibration_items(dev_items_path)
        dry_dir = Path(".holdout_cache/calibrate_dryrun")
        dry_dir.mkdir(parents=True, exist_ok=True)
        dry_csv = export_blind_csv(
            [it for it in dev_items if it.dimension == audit_dim],
            dry_dir / "dev_blind.csv",
            rater_id="r1",
            limit=20,
        )
        if not dry_csv.exists():
            raise FileNotFoundError(f"Expected dry-run CSV at {dry_csv}")
        status_banner = (
            f"Loaded {len(labels)} calibration labels; awaiting live judge verdicts (Phase A offline check)."
            if labels
            else "No human labels or live judge verdicts present yet (Phase A offline check)."
        )
        console.print(
            f"[yellow]{status_banner}[/yellow]\n"
            f"  Bank integrity verified: dev={audit['dev_total']}, test={audit['test_total']} "
            f"({audit['test_dimensions']}), clusters={audit['test_clusters']}, "
            f"bias_probes={audit['bias_probes']}.\n"
            f"  Dry-run blind sitting export verified at {dry_csv}.\n"
            "  Run `holdout label prepare-sittings`, complete your blind labels, and run `make calibrate LIVE=1`."
        )
        return

    disagreement_coding = load_disagreement_coding(disagreements_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    computed: list[JudgeCalibrationRecord] = []
    for j_alias, dim in target_pairs:
        cal_id = (
            calibration_id if (calibration_id and len(target_pairs) == 1) else f"{j_alias}-{dim}-v1"
        )
        dossier = compute_calibration_dossier(
            calibration_id=cal_id,
            dimension=dim,
            judge_alias=j_alias,
            human_labels=labels,
            judge_verdicts=verdicts,
            disagreement_coding=disagreement_coding,
            rater2_labels=r2_labels,
        )
        out_file = out_dir / f"{cal_id}.json"
        out_file.write_text(dossier.model_dump_json(indent=2) + "\n", encoding="utf-8")
        computed.append(dossier)

    all_records = [
        JudgeCalibrationRecord.model_validate_json(p.read_text(encoding="utf-8"))
        for p in sorted(out_dir.glob("*.json"))
    ]
    report_md.parent.mkdir(parents=True, exist_ok=True)
    report_md.write_text(render_calibration_markdown(all_records), encoding="utf-8")

    for dossier in computed:
        if dossier.human_inter_rater_kappa:
            h = dossier.human_inter_rater_kappa
            console.print(
                f"[bold]Human-to-Human Kappa (n={h.n}):[/bold] {h.value:.4f} [{h.ci_low:.4f}, {h.ci_high:.4f}]"
            )
        console.print(
            f"[green]Judge {dossier.calibration_id}[/green]: kappa={dossier.kappa.value:.4f} "
            f"[LB {dossier.kappa.ci_low:.4f}], TPR={dossier.tpr:.3f}, TNR={dossier.tnr:.3f}"
        )


@app.command()
def power(
    calibration_file: Path | None = typer.Option(None, help="Optional JudgeCalibrationRecord JSON"),
    n: int = typer.Option(300, help="Headline suite size"),
    epochs: int = typer.Option(3, help="Epochs per case"),
    drop_points: float = typer.Option(5.0, help="Seeded regression in percentage points"),
    trials: int = typer.Option(10000, help="Monte Carlo simulation trials"),
    epoch_flip_prob: float = typer.Option(0.08, help="Stochastic single-epoch flip rate"),
    results_root: Path = typer.Option(Path("results"), help="Output directory"),
    report_md: Path = typer.Option(Path("docs/power-study.md")),
) -> None:
    """Run 10,000-trial Monte Carlo power & whole-gate false-alarm simulation + MDE table."""
    from dataclasses import asdict
    from datetime import UTC, datetime

    if calibration_file and calibration_file.exists():
        cal = JudgeCalibrationRecord.model_validate_json(
            calibration_file.read_text(encoding="utf-8")
        )
        profile = noise_profile_from_calibration(
            cal, epoch_flip_prob=epoch_flip_prob, n_gated_metrics=1
        )
    else:
        profile = NoiseProfile(
            name="calibrated-judge-target-profile",
            base_true_pass_rate=0.82,
            judge_tpr=0.92,
            judge_tnr=0.90,
            epoch_flip_prob=epoch_flip_prob,
            n_gated_metrics=1,
        )

    study = run_power_simulation(
        profile,
        headline_n=n,
        headline_epochs=epochs,
        drop_points=drop_points,
        n_trials=trials,
    )
    mutants = run_real_mutant_validations()
    hl = study.headline_cell
    commit_sha = current_git_sha()
    stamp = datetime.now(UTC).strftime("%Y-%m-%d")
    out_dir = results_root / "power" / f"{stamp}-{commit_sha[:7]}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "power_study.json"
    out_json.write_text(
        json.dumps(
            {
                "profile": asdict(study.profile),
                "headline_cell": asdict(hl),
                "mde_table": [asdict(c) for c in study.mde_table],
                "mutants": [asdict(m) for m in mutants],
                "commit_sha": commit_sha,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    lines = [
        "# Statistical Power & MDE Study",
        "",
        f"- **Noise Profile:** `{study.profile.name}` (TPR={study.profile.judge_tpr:.2f}, "
        f"TNR={study.profile.judge_tnr:.2f}, epoch flip={study.profile.epoch_flip_prob:.2f}, "
        f"Holm metrics={study.profile.n_gated_metrics})",
        f"- **Headline Cell (n={hl.n}, epochs={hl.epochs}, drop={hl.drop_points:.1f} pts, trials={hl.n_trials}):**",
        f"  - **Detection Power:** {hl.power * 100:.2f}% [95% Wilson CI: {hl.power_ci_low * 100:.2f}%, {hl.power_ci_high * 100:.2f}%]",
        f"  - **Whole-Gate A/A False Alarms:** {hl.false_alarm_rate * 100:.2f}% [95% Wilson CI: {hl.false_alarm_ci_low * 100:.2f}%, {hl.false_alarm_ci_high * 100:.2f}%]",
        f"  - **Analytical MDE80:** {hl.analytical_mde_80_points:.2f} pts",
        "",
        "## MDE & Power Sweep Table",
        "",
        "| Suite Size (n) | Epochs | Power (%) | A/A False Alarms (%) | MDE80 (pts) |",
        "|---:|---:|---:|---:|---:|",
    ]
    for row in study.mde_table:
        lines.append(
            f"| {row.n} | {row.epochs} | {row.power * 100:.1f}% | {row.false_alarm_rate * 100:.2f}% | {row.analytical_mde_80_points:.2f} |"
        )
    if mutants:
        lines.extend(
            [
                "",
                "## Real-Mutant Gate Validation",
                "",
                "| Mutant | Suite | Base | Head | Delta (pts) | p-value | Decision |",
                "|---|---|---:|---:|---:|---:|---|",
            ]
        )
        for m in mutants:
            lines.append(
                f"| `{m.mutant_id}` | `{m.suite}` | {m.base_value:.3f} | {m.head_value:.3f} | "
                f"{m.delta_points:+.2f} | {m.p_value:.4f} | `{m.decision}` (exit {m.exit_code}) |"
            )
    lines.append("")
    report_md.parent.mkdir(parents=True, exist_ok=True)
    report_md.write_text("\n".join(lines), encoding="utf-8")

    console.print(
        f"[green]Power Study[/green]: power={hl.power * 100:.2f}%, "
        f"FA={hl.false_alarm_rate * 100:.2f}%, MDE80={hl.analytical_mde_80_points:.2f} pts -> {out_json}"
    )


@app.command()
def taxonomy(
    codes_path: Path = typer.Option(Path("taxonomy/codes.jsonl")),
    codebook_path: Path = typer.Option(Path("taxonomy/codebook.md")),
    results_root: Path = typer.Option(Path("results")),
    report_md: Path = typer.Option(Path("docs/failure-analysis.md")),
) -> None:
    """Validate coded failure traces, saturation curve, washout kappa, and trace:<id> links."""
    from datetime import UTC, datetime

    commit_sha = current_git_sha()
    stamp = datetime.now(UTC).strftime("%Y-%m-%d")
    out_json = results_root / "taxonomy" / f"{stamp}-{commit_sha[:7]}" / "taxonomy_summary.json"

    suite_files = [
        Path("suites/extraction/cases.jsonl"),
        Path("suites/rag/cases.jsonl"),
        Path("suites/agent/cases.jsonl"),
    ]
    summary = analyze_taxonomy(
        codes_path=codes_path,
        codebook_path=codebook_path,
        suite_paths=suite_files,
        out_summary_path=out_json,
    )
    report_md.parent.mkdir(parents=True, exist_ok=True)
    report_md.write_text(render_taxonomy_markdown(summary), encoding="utf-8")
    console.print(
        f"[green]Taxonomy verified[/green]: {summary.total_traces} traces "
        f"({summary.hand_annotated} hand), {summary.unique_classes} classes, "
        f"{summary.seeded_cases_matched} seeded links -> {out_json}"
    )


@app.command()
def online(
    feedback_path: Path = typer.Option(Path("suites/online/feedback.jsonl")),
    candidate_out: Path = typer.Option(Path("suites/online/candidate_cases.jsonl")),
    results_root: Path = typer.Option(Path("results")),
) -> None:
    """Batch score FeedbackRecords and queue negative ratings as candidate cases."""
    run_res, _, promoted, out_dir = promote_feedback_batch(
        feedback_path=feedback_path,
        candidate_cases_path=candidate_out,
        results_root=results_root,
    )
    console.print(
        f"[green]Online batch complete[/green]: processed={len(run_res.processed_feedback_ids or [])}, "
        f"promoted={len(promoted)} -> {out_dir}"
    )


@app.command("ingest-api")
def ingest_api(
    host: str = typer.Option("127.0.0.1"),
    port: int = typer.Option(8080),
) -> None:
    """Start optional FastAPI receiver for C2 feedback and C6 OTLP/HTTP spans."""
    import uvicorn

    from holdout.online.ingest_api import create_ingest_app

    uvicorn.run(create_ingest_app(), host=host, port=port)


@export_app.command("promptfoo")
def export_promptfoo(
    dataset: Path = typer.Option(Path("suites/rag/cases.jsonl")),
    suite_name: str = typer.Option("rag"),
    out_yaml: Path = typer.Option(Path("suites/rag/promptfooconfig.yaml")),
    use_llm_rubric: bool = typer.Option(False),
) -> None:
    """Export a Contract C2 JSONL suite deterministically to promptfoo YAML."""
    cases = load_c2_cases(dataset)
    models_cfg = (
        ModelsConfig.from_yaml_path("models.yaml") if Path("models.yaml").exists() else None
    )
    export_cases_to_promptfoo(
        cases,
        suite_name=suite_name,
        models_config=models_cfg,
        use_llm_rubric=use_llm_rubric,
        output_path=out_yaml,
    )
    console.print(f"[green]Exported {len(cases)} cases -> {out_yaml}[/green]")


@app.command()
def adoption(
    fixtures: bool = typer.Option(True, help="Verify offline templates/adopter fixtures"),
    quickstart_seconds: float | None = typer.Option(None),
    results_root: Path = typer.Option(Path("results")),
) -> None:
    """Verify hardened CI adoption across sibling templates or GitHub repos."""
    items, out_path = check_adoption(
        use_fixtures=fixtures,
        quickstart_seconds=quickstart_seconds,
        results_root=results_root,
    )
    passed = sum(1 for it in items if it.passed)
    console.print(f"[green]Adoption verified[/green]: {passed}/{len(items)} -> {out_path}")
    if passed < len(items):
        raise typer.Exit(code=1)


@app.command()
def evidence(
    readme: Path = typer.Option(Path("README.md")),
    out_json: Path = typer.Option(Path("evidence.json")),
    ci_run_url: str | None = typer.Option(None, help="Optional CI workflow run URL"),
) -> None:
    """Generate Contract C8 evidence.json and update README.md evidence table."""
    report = generate_evidence_report(out_json=out_json, readme_path=readme, ci_run_url=ci_run_url)
    console.print(f"[green]Generated {len(report.rows)} evidence rows -> {out_json}[/green]")


@app.command("repro-indiafinbench")
def repro_indiafinbench(
    runs: list[Path] = typer.Option(
        ..., help="One or more results.json files from IndiaFinBench runs"
    ),
    out_json: Path = typer.Option(Path("results/indiafinbench/repro_comparison.json")),
) -> None:
    """Compare strict vs calibrated judge IndiaFinBench runs across models (Spearman rank rho)."""
    from holdout.suites.indiafinbench import spearman_rank_correlation

    rows_out: list[dict[str, object]] = []
    strict_vals: list[float] = []
    judge_vals: list[float] = []

    for rpath in runs:
        rr = RunResults.model_validate_json(rpath.read_text(encoding="utf-8"))
        model_label = ", ".join(sorted(set(rr.model_aliases.values()))) or rpath.parent.name
        m_map = {m.name: m.value for m in rr.metrics}
        judge_metric = next((m for m in rr.metrics if m.name == "calibrated_judge_scorer"), None)
        s_val = m_map.get("indiafinbench_strict_scorer")
        j_val = m_map.get("calibrated_judge_scorer")
        row_entry: dict[str, object] = {
            "model": model_label,
            "results_path": rpath.as_posix(),
            "strict_score": s_val,
            "judge_score": j_val,
        }
        if judge_metric is not None and judge_metric.calibration_ref is not None:
            row_entry["judge_calibration_id"] = judge_metric.calibration_ref.calibration_id
            row_entry["judge_model"] = judge_metric.calibration_ref.resolved_model_id
        rows_out.append(row_entry)
        if s_val is not None and j_val is not None:
            strict_vals.append(s_val)
            judge_vals.append(j_val)

    rho, pval = spearman_rank_correlation(strict_vals, judge_vals)
    payload = {
        "n_models": len(rows_out),
        "paired_models_for_rank": len(strict_vals),
        "spearman_rho": round(rho, 4),
        "spearman_pvalue": round(pval, 6),
        "models": rows_out,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    console.print(
        f"[green]IndiaFinBench Repro Comparison[/green]: models={len(rows_out)}, "
        f"paired={len(strict_vals)}, Spearman rho={rho:.4f} (p={pval:.4f}) -> {out_json}"
    )


@app.command()
def doctor() -> None:
    """Check API key availability, blind human label counts, calibration records, and IndiaFinBench status."""
    from collections import Counter

    api_envs = [
        "GEMINI_API_KEY",
        "GROQ_API_KEY",
        "MISTRAL_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
    ]
    console.print("[bold]1. Provider Credentials[/bold]")
    for env_name in api_envs:
        present = bool(os.environ.get(env_name))
        console.print(f"  - {env_name}: {'set' if present else 'unset'}")

    labels = load_human_labels(Path("calibration/labels.jsonl"))
    r2_labels = load_human_labels(Path("calibration/rater2.jsonl"))
    counts = Counter((r.rater_id, r.dimension) for r in labels)
    r2_count = sum(1 for r in r2_labels if r.rater_id == "r2") + sum(
        1 for r in labels if r.rater_id == "r2"
    )
    records = (
        sorted(Path("calibration/records").glob("*.json"))
        if Path("calibration/records").exists()
        else []
    )
    console.print("[bold]2. Judge Calibration Progress[/bold]")
    console.print(
        f"  - r1 labels: correctness={counts[('r1', 'correctness')]}/150, groundedness={counts[('r1', 'groundedness')]}/150"
    )
    console.print(
        f"  - r1_washout labels: correctness={counts[('r1_washout', 'correctness')]}/50, groundedness={counts[('r1_washout', 'groundedness')]}/50"
    )
    console.print(f"  - r2 labels (Layer-2): {r2_count}/60")
    console.print(f"  - Calibration dossiers in calibration/records/: {len(records)}")

    sitting_dir = Path(".holdout_cache/sittings")
    sittings_n = len(list(sitting_dir.glob("*.csv"))) if sitting_dir.exists() else 0
    console.print(f"  - Blind sitting sheets staged (.holdout_cache/sittings/): {sittings_n}/5")

    ifb_path = Path(".holdout_data/indiafinbench/indiafinbench.jsonl")
    ifb_n = len(ifb_path.read_text(encoding="utf-8").splitlines()) if ifb_path.exists() else 0
    console.print("[bold]3. IndiaFinBench Dataset[/bold]")
    console.print(f"  - .holdout_data/indiafinbench/indiafinbench.jsonl: {ifb_n}/406 items")


if __name__ == "__main__":
    app()
