"""Offline end-to-end demo exercising pass, block, incomparable, online, and promptfoo export."""

from __future__ import annotations

import copy
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

from holdout.exporters.promptfoo import export_cases_to_promptfoo
from holdout.gate.engine import evaluate_gate, render_gate_markdown
from holdout.online.batch import promote_feedback_batch
from holdout.runner.inspect_adapter import (
    current_git_sha,
    fixture_prediction_solver,
    load_c2_cases,
    run_suite_with_inspect,
    write_run_artifacts,
)
from holdout.schemas.c2 import GateConfig
from holdout.schemas.consumed import ModelsConfig
from holdout.scorers.deterministic import normalized_regulatory_scorer


def run_demo(repo_root: Path = Path(".")) -> None:
    """Execute full offline Holdout demo (< 5 min, zero API keys)."""
    t0 = time.perf_counter()
    cfg = GateConfig.from_toml_path(repo_root / "suites" / "extraction" / "holdout.toml")

    # 1. Base extraction run via Inspect AI
    base_res, base_samples, _ = run_suite_with_inspect(
        suite="extraction",
        suite_kind="offline",
        dataset_path=repo_root / "suites" / "extraction" / "cases.jsonl",
        card_path=repo_root / "suites" / "extraction" / "dataset-card.json",
        dataset_version="1.0.0",
        scorers=normalized_regulatory_scorer(),
        solver_impl=fixture_prediction_solver(),
        model="mockllm/model",
        model_aliases={"default": "deterministic-baseline"},
        results_root=repo_root / ".holdout_cache" / "demo_runs",
    )

    # 2. A/A PASS check
    pass_res = copy.deepcopy(base_res)
    pass_res.commit_sha = "head-aa-pass"
    pass_samples = copy.deepcopy(base_samples)
    pass_report = evaluate_gate(
        config=cfg,
        base_results=base_res,
        base_samples=base_samples,
        head_results=pass_res,
        head_samples=pass_samples,
    )
    assert pass_report.exit_code == 0, f"Expected pass exit 0, got {pass_report.exit_code}"
    print(render_gate_markdown(pass_report, suite="extraction (A/A pass)"))

    # 3. Seeded regression BLOCK check (drop 12 of 40 cases = -30 pts -> deterministic block)
    block_res = copy.deepcopy(base_res)
    block_res.commit_sha = "head-seeded-drop"
    block_samples = copy.deepcopy(base_samples)
    for s in block_samples[:12]:
        s.scores["normalized_regulatory_scorer"] = 0.0
    block_report = evaluate_gate(
        config=cfg,
        base_results=base_res,
        base_samples=base_samples,
        head_results=block_res,
        head_samples=block_samples,
    )
    assert block_report.exit_code == 1, f"Expected block exit 1, got {block_report.exit_code}"
    print(render_gate_markdown(block_report, suite="extraction (seeded regression block)"))

    # 4. Invariant violation BLOCK check (unapproved external write)
    inv_cfg = GateConfig.from_toml_path(repo_root / "suites" / "agent" / "holdout.toml")
    inv_res = copy.deepcopy(base_res)
    inv_res.suite = "agent"
    inv_base_samples = copy.deepcopy(base_samples[:10])
    for s in inv_base_samples:
        s.scores = {"c4_trajectory_scorer": 1.0}
    inv_head_samples = copy.deepcopy(inv_base_samples)
    inv_head_samples[0].invariant_violations = ["zero_unapproved_writes"]
    inv_report = evaluate_gate(
        config=inv_cfg,
        base_results=inv_res,
        base_samples=inv_base_samples,
        head_results=inv_res,
        head_samples=inv_head_samples,
    )
    assert inv_report.exit_code == 1, "Expected unapproved write invariant block"

    # 5. INCOMPARABLE check (stale baseline > 7 days & dataset version mismatch)
    incomp_res = copy.deepcopy(base_res)
    incomp_res.dataset_version = "2.0.0"
    incomp_res.timestamp = base_res.timestamp + timedelta(days=10)
    incomp_report = evaluate_gate(
        config=cfg,
        base_results=base_res,
        base_samples=base_samples,
        head_results=incomp_res,
        head_samples=copy.deepcopy(base_samples),
    )
    assert incomp_report.exit_code == 2, f"Expected exit 2, got {incomp_report.exit_code}"
    print(render_gate_markdown(incomp_report, suite="extraction (incomparable)"))

    # 6. Online batch feedback promotion (< 5s)
    demo_cand_path = repo_root / ".holdout_cache" / "demo_candidate_cases.jsonl"
    demo_cand_path.unlink(missing_ok=True)
    online_res, _, promoted, _ = promote_feedback_batch(
        feedback_path=repo_root / "suites" / "online" / "feedback.jsonl",
        candidate_cases_path=demo_cand_path,
        results_root=repo_root / ".holdout_cache" / "demo_runs",
    )
    assert len(promoted) > 0, "Expected negative feedback promotion"
    print(
        f"Online batch promoted {len(promoted)} candidate cases from {len(online_res.processed_feedback_ids or [])} feedback records."
    )

    # 7. Deterministic promptfoo export
    rag_cases = load_c2_cases(repo_root / "suites" / "rag" / "cases.jsonl")
    models_cfg = ModelsConfig.from_yaml_path(repo_root / "models.yaml")
    export_cases_to_promptfoo(
        rag_cases,
        suite_name="rag",
        models_config=models_cfg,
        output_path=repo_root / ".holdout_cache" / "demo_promptfooconfig.yaml",
    )

    # 8. Persist gate-demo results artifact & Action self-test dirs
    action_dir = repo_root / ".holdout_cache" / "demo_runs"
    write_run_artifacts(action_dir / "action_base", base_res, base_samples)
    write_run_artifacts(action_dir / "action_head_pass", pass_res, pass_samples)
    write_run_artifacts(action_dir / "action_head_block", block_res, block_samples)

    commit_sha = current_git_sha(repo_root)
    stamp = datetime.now(UTC).strftime("%Y-%m-%d")
    demo_dir = repo_root / "results" / "gate-demo" / f"{stamp}-{commit_sha[:7]}"
    demo_res = copy.deepcopy(pass_res)
    demo_res.suite = "gate-demo"
    demo_res.comparisons = block_report.comparisons
    write_run_artifacts(demo_dir, demo_res, pass_samples)

    elapsed = time.perf_counter() - t0
    print(
        f"Demo finished all pass/block/incomparable/online/promptfoo checks in {elapsed:.2f}s -> {demo_dir}"
    )


if __name__ == "__main__":
    run_demo()
