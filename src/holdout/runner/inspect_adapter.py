"""Inspect AI dataset loader, execution bridge, and .eval -> Contract C2 exporter."""

from __future__ import annotations

import asyncio
import hashlib
import json
import subprocess
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import inspect_ai
import numpy as np
from inspect_ai import Epochs, Task
from inspect_ai import eval as inspect_eval
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.log import EvalLog, read_eval_log
from inspect_ai.model import (
    ChatMessageAssistant,
    ChatMessageSystem,
    ChatMessageUser,
    GenerateConfig,
)
from inspect_ai.scorer import Scorer, pass_at, pass_k
from inspect_ai.solver import Solver, generate, solver

import holdout
from holdout.schemas.c2 import (
    CalibrationRef,
    CaseRecord,
    DatasetCard,
    MetricResult,
    RunResults,
    SampleResult,
    SuiteKind,
)
from holdout.schemas.consumed import PricesTable
from holdout.stats.bootstrap import bootstrap_ci


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def current_git_sha(repo_root: Path | None = None) -> str:
    """Return current HEAD commit SHA or 'uncommitted' when no commits exist."""
    proc = subprocess.run(
        ["git", "rev-parse", "--short=12", "HEAD"],
        cwd=repo_root or Path.cwd(),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0 and proc.stdout.strip():
        return proc.stdout.strip()
    return "000000000000"


def load_c2_cases(dataset_path: Path, *, split: str | None = None) -> list[CaseRecord]:
    """Load and validate Contract C2 CaseRecords from a JSONL file."""
    cases: list[CaseRecord] = []
    for line_no, raw in enumerate(dataset_path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw.strip()
        if not stripped:
            continue
        case = CaseRecord.model_validate_json(stripped)
        if split is None or case.metadata.split == split:
            cases.append(case)
        if not case.id:
            raise ValueError(f"Missing id at {dataset_path}:{line_no}")
    return cases


def load_c2_dataset(
    dataset_path: Path,
    *,
    card_path: Path | None = None,
    split: str | None = None,
    name: str | None = None,
) -> tuple[MemoryDataset, list[CaseRecord], str]:
    """Convert a Contract C2 JSONL dataset into an Inspect AI MemoryDataset."""
    file_sha = sha256_file(dataset_path)
    if card_path is not None and card_path.exists():
        card = DatasetCard.model_validate_json(card_path.read_text(encoding="utf-8"))
        if card.sha256 != file_sha and split is None:
            raise ValueError(
                f"Dataset SHA-256 mismatch for {dataset_path}: card={card.sha256}, actual={file_sha}"
            )

    cases = load_c2_cases(dataset_path, split=split)
    samples: list[Sample] = []
    for case in cases:
        if isinstance(case.input, str):
            sample_input: str | list[Any] = case.input
        else:
            msgs: list[Any] = []
            for m in case.input:
                if m.role == "system":
                    msgs.append(ChatMessageSystem(content=m.content))
                elif m.role == "assistant":
                    msgs.append(ChatMessageAssistant(content=m.content))
                else:
                    msgs.append(ChatMessageUser(content=m.content))
            sample_input = msgs

        if isinstance(case.target, dict):
            sample_target: str | list[str] = json.dumps(case.target, sort_keys=True)
        else:
            sample_target = case.target

        meta = case.metadata.model_dump(mode="json")
        samples.append(
            Sample(
                id=case.id,
                input=sample_input,
                target=sample_target,
                metadata=meta,
            )
        )
    return MemoryDataset(samples=samples, name=name or dataset_path.stem), cases, file_sha


@solver
def fixture_prediction_solver(*, field: str = "fixture_prediction") -> Solver:
    """Offline Inspect AI solver that replays a recorded or fixture output from Sample metadata."""

    async def solve(state: Any, generate: Any) -> Any:
        pred = state.metadata.get(field)
        if pred is None:
            pred = ""
        elif not isinstance(pred, str):
            pred = json.dumps(pred, sort_keys=True)
        state.output.completion = pred
        state.messages.append(ChatMessageAssistant(content=pred))
        return state

    return solve


def estimate_preflight_cost_inr(
    *,
    n_cases: int,
    epochs: int,
    model_id: str,
    prices: PricesTable,
    avg_input_tokens: int = 450,
    avg_output_tokens: int = 160,
) -> float:
    """Estimate upper-bound INR list cost before launching a live suite run."""
    _, per_call_inr = prices.compute_cost(
        model_id,
        input_tokens=avg_input_tokens,
        output_tokens=avg_output_tokens,
        cached_tokens=0,
    )
    return round(per_call_inr * max(0, n_cases) * max(1, epochs), 6)


@solver
def router_prediction_solver(
    *,
    alias: str,
    system_prompt: str = "",
    router: Any | None = None,
    seed: int = 42,
) -> Solver:
    """Inspect AI solver delegating generation through Holdout's C5 ModelRouter."""
    from holdout.providers.router import ModelRouter

    holder: list[ModelRouter] = []
    if router is not None:
        holder.append(router)

    async def solve(state: Any, generate: Any) -> Any:
        _ = generate
        if not holder:
            holder.append(ModelRouter.from_repo_files())
        active_router = holder[0]
        epoch_val = int(getattr(state, "epoch", 1) or 1)
        resp = await asyncio.to_thread(
            active_router.generate,
            alias=alias,
            system_prompt=system_prompt,
            user_prompt=state.input_text,
            epoch_seed=seed + epoch_val - 1,
            case_id=str(getattr(state, "sample_id", "")),
        )
        state.output.completion = resp.text
        state.messages.append(ChatMessageAssistant(content=resp.text))
        if isinstance(state.metadata, dict):
            state.metadata["router_usage"] = {
                "model_id": resp.resolved_model_id,
                "input_tokens": resp.input_tokens,
                "cached_tokens": resp.cached_tokens,
                "output_tokens": resp.output_tokens,
            }
        return state

    return solve


def _score_to_float(val: Any) -> float:
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, bool):
        return 1.0 if val else 0.0
    if isinstance(val, str):
        upper = val.strip().upper()
        if upper in {"C", "CORRECT", "TRUE", "PASS", "1"}:
            return 1.0
        if upper in {"P", "PARTIAL"}:
            return 0.5
        return 0.0
    return 0.0


def evallog_to_c2(
    eval_log: EvalLog,
    *,
    suite: str,
    suite_kind: SuiteKind,
    dataset_version: str,
    dataset_sha256: str,
    commit_sha: str,
    prices: PricesTable,
    model_aliases: dict[str, str] | None = None,
    metric_roles: dict[str, str] | None = None,
    judged_metrics: set[str] | None = None,
    calibration_refs: dict[str, CalibrationRef] | None = None,
    resamples: int = 10000,
    seed: int = 42,
) -> tuple[RunResults, list[SampleResult]]:
    """Convert an Inspect AI EvalLog (loaded via read_eval_log) into C2 RunResults + SampleResults."""
    aliases = dict(model_aliases or {})
    if not aliases:
        aliases["default"] = eval_log.eval.model

    roles = metric_roles or {}
    judged = judged_metrics or set()
    cal_refs = calibration_refs or {}

    sample_results: list[SampleResult] = []
    metric_case_scores: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    case_clusters: dict[str, str | None] = {}
    epochs_seen = 1

    for sample in eval_log.samples or []:
        cid = str(sample.id)
        epoch = sample.epoch or 1
        epochs_seen = max(epochs_seen, epoch)
        cluster = sample.metadata.get("cluster") if isinstance(sample.metadata, dict) else None
        case_clusters[cid] = str(cluster) if cluster is not None else None

        scores_dict: dict[str, float] = {}
        violations: list[str] = []
        if sample.scores:
            for scorer_name, sc in sample.scores.items():
                if isinstance(sc.value, dict):
                    for sub_k, sub_v in sc.value.items():
                        full_name = f"{scorer_name}.{sub_k}"
                        val = _score_to_float(sub_v)
                        scores_dict[full_name] = val
                        metric_case_scores[full_name][cid].append(val)
                else:
                    val = _score_to_float(sc.value)
                    scores_dict[scorer_name] = val
                    metric_case_scores[scorer_name][cid].append(val)
                if sc.metadata and isinstance(sc.metadata.get("invariant_violations"), list):
                    for v in sc.metadata["invariant_violations"]:
                        violations.append(str(v))

        in_tok = 0
        cached_tok = 0
        out_tok = 0
        cost_usd = 0.0
        cost_inr = 0.0
        for model_key, usage in (sample.model_usage or {}).items():
            c_read = usage.input_tokens_cache_read or 0
            c_write = usage.input_tokens_cache_write or 0
            tot_in = usage.input_tokens + c_read + c_write
            in_tok += tot_in
            cached_tok += c_read
            out_tok += usage.output_tokens
            lookup_id = model_key.split("/")[-1]
            usd, inr = prices.compute_cost(
                lookup_id,
                input_tokens=tot_in,
                output_tokens=usage.output_tokens,
                cached_tokens=c_read,
            )
            cost_usd += usd
            cost_inr += inr

        # Allow local router or offline fixture traces to carry token accounting when model_usage is empty
        if in_tok == 0 and isinstance(sample.metadata, dict):
            fu = sample.metadata.get("router_usage") or sample.metadata.get("fixture_usage")
            if isinstance(fu, dict):
                in_tok = int(fu.get("input_tokens", 0))
                cached_tok = int(fu.get("cached_tokens", 0))
                out_tok = int(fu.get("output_tokens", 0))
                m_id = str(fu.get("model_id", "deterministic-baseline"))
                cost_usd, cost_inr = prices.compute_cost(
                    m_id,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    cached_tokens=cached_tok,
                )

        latency_ms = round(float(sample.total_time or 0.0) * 1000.0, 2)
        sample_results.append(
            SampleResult(
                case_id=cid,
                epoch=epoch,
                scores=scores_dict,
                invariant_violations=list(dict.fromkeys(violations)),
                input_tokens=in_tok,
                cached_tokens=cached_tok,
                output_tokens=out_tok,
                cost_usd=round(cost_usd, 8),
                cost_inr=round(cost_inr, 6),
                latency_ms=latency_ms,
                trace_id=sample.uuid or f"{suite}-{cid}-e{epoch}",
                cluster=case_clusters[cid],
            )
        )

    metrics: list[MetricResult] = []
    for metric_name, per_case in sorted(metric_case_scores.items()):
        cids = sorted(per_case.keys())
        case_means = [float(np.mean(per_case[cid])) for cid in cids]
        clusters = [case_clusters.get(cid) for cid in cids]
        interval = bootstrap_ci(
            case_means,
            clusters=clusters,
            resamples=resamples,
            seed=seed,
            method="percentile",
        )
        role_str = roles.get(metric_name, "gated")
        role_val = role_str if role_str in {"gated", "warn", "invariant", "budget"} else "gated"
        is_judged = metric_name in judged
        metrics.append(
            MetricResult(
                name=metric_name,
                role=role_val,  # type: ignore[arg-type]
                value=round(interval.estimate, 6),
                ci_low=round(interval.ci_low, 6),
                ci_high=round(interval.ci_high, 6),
                ci_method=interval.method,
                resamples=interval.resamples,
                n=len(cids),
                epochs=epochs_seen,
                seeds=[seed],
                is_judged=is_judged,
                calibration_ref=cal_refs.get(metric_name) if is_judged else None,
            )
        )

    log_uri = eval_log.location if eval_log.location else None
    log_sha = (
        sha256_file(Path(eval_log.location))
        if eval_log.location and Path(eval_log.location).exists()
        else None
    )

    run_res = RunResults(
        suite=suite,
        suite_kind=suite_kind,
        dataset_version=dataset_version,
        dataset_sha256=dataset_sha256,
        commit_sha=commit_sha,
        timestamp=datetime.now(UTC),
        inspect_version=inspect_ai.__version__,
        holdout_version=holdout.__version__,
        model_aliases=aliases,
        price_table_date=prices.as_of_date,
        log_uri=log_uri,
        log_sha256=log_sha,
        metrics=metrics,
    )
    return run_res, sample_results


def write_run_artifacts(
    out_dir: Path,
    run_results: RunResults,
    samples: list[SampleResult],
) -> tuple[Path, Path]:
    """Write canonical results.json and samples.jsonl inside out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.json"
    samples_path = out_dir / "samples.jsonl"
    results_path.write_text(
        run_results.model_dump_json(indent=2) + "\n",
        encoding="utf-8",
    )
    with samples_path.open("w", encoding="utf-8", newline="\n") as fh:
        for s in samples:
            fh.write(s.model_dump_json() + "\n")
    return results_path, samples_path


def run_suite_with_inspect(
    *,
    suite: str,
    suite_kind: SuiteKind,
    dataset_path: Path,
    dataset_version: str,
    scorers: Scorer | list[Scorer],
    solver_impl: Solver | list[Solver] | None = None,
    model: str = "mockllm/model",
    model_aliases: dict[str, str] | None = None,
    epochs: int = 1,
    sandbox: str | tuple[str, str] | None = None,
    card_path: Path | None = None,
    split: str | None = None,
    prices_path: Path = Path("prices.yaml"),
    log_dir: Path = Path(".holdout_cache/eval_logs"),
    results_root: Path = Path("results"),
    metric_roles: dict[str, str] | None = None,
    judged_metrics: set[str] | None = None,
    calibration_refs: dict[str, CalibrationRef] | None = None,
    config: GenerateConfig | None = None,
    resamples: int = 10000,
    seed: int = 42,
) -> tuple[RunResults, list[SampleResult], Path]:
    """Execute an Inspect AI Task and write C2 results.json and samples.jsonl."""
    dataset, _, dataset_sha = load_c2_dataset(
        dataset_path, card_path=card_path, split=split, name=suite
    )
    reducers: list[Any] | None = None
    if epochs > 1:
        reducers = ["mean", pass_at(1), pass_k(epochs)]
    task_epochs = Epochs(epochs, reducers) if epochs > 1 else 1

    active_solver: Solver | list[Solver] = (
        solver_impl
        if solver_impl is not None
        else (fixture_prediction_solver() if model == "mockllm/model" else [generate()])
    )
    task = Task(
        dataset=dataset,
        solver=active_solver,
        scorer=scorers,
        epochs=task_epochs,
        sandbox=sandbox,
        name=suite,
        config=config or GenerateConfig(),
    )
    log_dir.mkdir(parents=True, exist_ok=True)
    logs = inspect_eval(
        task,
        model=model,
        display="none",
        log_dir=str(log_dir),
    )
    if not logs:
        raise RuntimeError(f"Inspect AI produced no EvalLog for suite '{suite}'")

    raw_loc = logs[0].location
    reloaded_log = read_eval_log(raw_loc) if raw_loc and Path(raw_loc).exists() else logs[0]
    if reloaded_log.status != "success":
        err_msg = reloaded_log.error.message if reloaded_log.error else reloaded_log.status
        raise RuntimeError(
            f"Inspect AI evaluation failed for suite '{suite}' (status={reloaded_log.status}): {err_msg}"
        )
    if prices_path.exists():
        prices = PricesTable.from_yaml_path(prices_path)
    else:
        prices = PricesTable(as_of_date="2026-11-28", usd_to_inr=84.5, models={})
    commit_sha = current_git_sha()

    run_res, sample_rows = evallog_to_c2(
        reloaded_log,
        suite=suite,
        suite_kind=suite_kind,
        dataset_version=dataset_version,
        dataset_sha256=dataset_sha,
        commit_sha=commit_sha,
        prices=prices,
        model_aliases=model_aliases,
        metric_roles=metric_roles,
        judged_metrics=judged_metrics,
        calibration_refs=calibration_refs,
        resamples=resamples,
        seed=seed,
    )
    expected_samples = len(dataset) * epochs
    if len(sample_rows) != expected_samples:
        raise RuntimeError(
            f"Inspect AI evaluation incomplete for suite '{suite}': "
            f"completed {len(sample_rows)}/{expected_samples} samples"
        )
    stamp = datetime.now(UTC).strftime("%Y-%m-%d")
    out_dir = results_root / suite / f"{stamp}-{commit_sha[:7]}"
    write_run_artifacts(out_dir, run_res, sample_rows)
    return run_res, sample_rows, out_dir
