"""Clean-workspace quickstart verification targeting < 10 min wall-clock onboarding."""

from __future__ import annotations

import copy
import shutil
import tempfile
import time
from pathlib import Path

from holdout.adoption.checker import check_adoption
from holdout.cli import init as cli_init
from holdout.gate.engine import evaluate_gate
from holdout.runner.inspect_adapter import fixture_prediction_solver, run_suite_with_inspect
from holdout.schemas.c2 import GateConfig
from holdout.scorers.deterministic import normalized_regulatory_scorer


def verify_quickstart(repo_root: Path = Path(".")) -> float:
    """Scaffold a fresh temp project, run starter eval + gate, and record timing."""
    repo_root = repo_root.resolve()
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="holdout-qs-") as tmp:
        ws = Path(tmp) / "sample-repo"
        ws.mkdir(parents=True, exist_ok=True)
        # Copy templates so holdout init can scaffold workflow
        tpl_src = repo_root / "templates"
        if tpl_src.exists():
            shutil.copytree(tpl_src, ws / "templates")

        cwd_before = Path.cwd()
        try:
            import os

            os.chdir(ws)
            cli_init(target_dir=ws, suite_name="starter")
            cfg = GateConfig.from_toml_path(ws / "holdout.toml")
            base_res, base_samples, _ = run_suite_with_inspect(
                suite="starter",
                suite_kind="offline",
                dataset_path=ws / "suites" / "starter" / "cases.jsonl",
                dataset_version="1.0.0",
                scorers=normalized_regulatory_scorer(),
                solver_impl=fixture_prediction_solver(),
                model="mockllm/model",
                model_aliases={"default": "deterministic-baseline"},
                prices_path=repo_root / "prices.yaml",
                log_dir=ws / ".logs",
                results_root=ws / "results",
            )
            head_res = copy.deepcopy(base_res)
            report = evaluate_gate(
                config=cfg,
                base_results=base_res,
                base_samples=base_samples,
                head_results=head_res,
                head_samples=copy.deepcopy(base_samples),
            )
            assert report.exit_code == 0
        finally:
            os.chdir(cwd_before)

    elapsed = round(time.perf_counter() - t0, 2)
    assert elapsed < 600.0, f"Quickstart took {elapsed}s (>= 600s limit)"
    check_adoption(
        fixtures_dir=repo_root / "templates" / "adopter",
        use_fixtures=True,
        quickstart_seconds=elapsed,
        results_root=repo_root / "results",
    )
    print(f"Quickstart onboarding verified in {elapsed:.2f}s (< 600s).")
    return elapsed


if __name__ == "__main__":
    verify_quickstart()
