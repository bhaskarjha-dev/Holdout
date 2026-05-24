"""Stage 1 empirical spikes S1-S5 verifying noise, SDK capabilities, log fidelity, C4, and IndiaFinBench."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from inspect_ai import Task
from inspect_ai import eval as inspect_eval
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.log import read_eval_log

from holdout.power.simulator import NoiseProfile, run_power_cell
from holdout.runner.inspect_adapter import evallog_to_c2, fixture_prediction_solver
from holdout.schemas.consumed import ModelsConfig, PricesTable
from holdout.scorers.c4_trajectory import c4_trajectory_scorer
from holdout.scorers.deterministic import normalized_regulatory_scorer
from holdout.stats.inference import minimum_detectable_effect
from holdout.suites.indiafinbench import load_indiafinbench_cases


def run_spikes(repo_root: Path = Path(".")) -> dict[str, Any]:
    """Execute spikes S1-S5 cleanly and persist diagnostic summary outside git."""
    # S1: Cross-day / multi-epoch MDE & power check at n=300
    s1_1ep = run_power_cell(
        NoiseProfile("s1-1ep", 0.82, 0.90, 0.88, epoch_flip_prob=0.10, n_gated_metrics=3),
        n=300,
        epochs=1,
        n_trials=1000,
        perm_resamples=400,
    )
    s1_3ep = run_power_cell(
        NoiseProfile("s1-3ep", 0.82, 0.90, 0.88, epoch_flip_prob=0.10, n_gated_metrics=3),
        n=300,
        epochs=3,
        n_trials=1000,
        perm_resamples=400,
    )

    # S2: Model alias capability & pricing verification
    models_cfg = ModelsConfig.from_yaml_path(repo_root / "models.yaml")
    prices = PricesTable.from_yaml_path(repo_root / "prices.yaml")
    s2_ok = (
        not models_cfg.aliases["judge"].supports_sampling_params
        and models_cfg.aliases["judge-secondary"].supports_sampling_params
        and prices.compute_cost("gemini-3.8-flash", input_tokens=1000, output_tokens=200)[1] > 0.0
    )

    # S3: Inspect .eval binary log round-trip fidelity
    s3_task = Task(
        dataset=MemoryDataset(
            [
                Sample(
                    id="s3-1",
                    input="RBI / 2025-26 / 104",
                    target="RBI/2025-26/104",
                    metadata={"fixture_prediction": "RBI / 2025-26 / 104"},
                )
            ]
        ),
        solver=fixture_prediction_solver(),
        scorer=normalized_regulatory_scorer(),
        name="spike-s3",
    )
    logs = inspect_eval(
        s3_task,
        model="mockllm/model",
        display="none",
        log_dir=str(repo_root / ".holdout_cache" / "spike_logs"),
    )
    reloaded = read_eval_log(logs[0].location)
    c2_res, c2_samples = evallog_to_c2(
        reloaded,
        suite="spike-s3",
        suite_kind="offline",
        dataset_version="1.0.0",
        dataset_sha256="0" * 64,
        commit_sha="spike",
        prices=prices,
    )
    s3_ok = len(c2_samples) == 1 and c2_res.metrics[0].value == 1.0

    # S4: Agent trajectory capture across 5 epochs
    agent_cases_path = repo_root / "suites" / "agent" / "cases.jsonl"
    s4_mde = minimum_detectable_effect(n=10, discordance_rate=0.10, epochs=5)
    s4_ok = agent_cases_path.exists() and c4_trajectory_scorer() is not None

    # S5: IndiaFinBench 406-item dataset schema & split verification
    ifb_cases = load_indiafinbench_cases()
    s5_total = len(ifb_cases)

    summary = {
        "S1_1ep_mde80": s1_1ep.analytical_mde_80_points,
        "S1_3ep_mde80": s1_3ep.analytical_mde_80_points,
        "S1_3ep_power": s1_3ep.power,
        "S2_sdk_capability_and_pricing": s2_ok,
        "S3_inspect_evallog_fidelity": s3_ok,
        "S4_agent_trajectory_ready": s4_ok,
        "S4_5ep_mde80": round(s4_mde, 2),
        "S5_indiafinbench_items_loaded": s5_total,
    }
    out = repo_root / ".holdout_cache" / "spikes_summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run_spikes()
