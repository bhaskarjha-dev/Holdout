"""Cross-platform runner mirroring all Makefile targets cleanly on Windows and Linux."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def _run(cmd: list[str]) -> None:
    print("+", " ".join(cmd))
    res = subprocess.run(cmd, check=False)
    if res.returncode != 0:
        raise SystemExit(res.returncode)


def main() -> None:
    if len(sys.argv) < 2:
        print(
            "Usage: python scripts/tasks.py <setup|check|test|demo|data|calibrate|power|taxonomy|quickstart|adoption|eval|evidence>"
        )
        raise SystemExit(2)

    target = sys.argv[1]
    suite = os.environ.get("SUITE", "extraction")
    live = os.environ.get("LIVE", "0") == "1"

    if target == "setup":
        _run(["uv", "sync", "--dev", "--python", "3.13"])
    elif target == "test":
        _run(["uv", "run", "--no-sync", "pytest"])
    elif target == "check":
        _run(["uv", "run", "--no-sync", "ruff", "format", "--check", "src", "tests", "scripts"])
        _run(["uv", "run", "--no-sync", "ruff", "check", "src", "tests", "scripts"])
        _run(["uv", "run", "--no-sync", "pyrefly", "check"])
        _run(["uv", "run", "--no-sync", "zizmor", ".github", "action.yml", "templates/adopter"])
        _run(["uv", "run", "--no-sync", "python", "scripts/hygiene_check.py"])
        _run(["uv", "run", "--no-sync", "pytest"])
    elif target == "data":
        _run(["uv", "run", "--no-sync", "python", "scripts/build_suites.py"])
        _run(["uv", "run", "--no-sync", "python", "scripts/fetch_indiafinbench.py"])
    elif target == "demo":
        _run(["uv", "run", "--no-sync", "python", "scripts/demo.py"])
    elif target == "calibrate":
        cmd = ["uv", "run", "--no-sync", "holdout", "calibrate"]
        if live:
            cmd.append("--live")
        _run(cmd)
    elif target == "power":
        cmd = ["uv", "run", "--no-sync", "holdout", "power"]
        cal_file = Path("calibration/records/judge-local-gemma4-correctness-v1.json")
        if cal_file.exists():
            cmd.extend(["--calibration-file", str(cal_file)])
        _run(cmd)
    elif target == "taxonomy":
        _run(["uv", "run", "--no-sync", "holdout", "taxonomy"])
    elif target == "quickstart":
        _run(["uv", "run", "--no-sync", "python", "scripts/quickstart.py"])
    elif target == "adoption":
        _run(["uv", "run", "--no-sync", "holdout", "adoption", "--fixtures"])
    elif target == "eval":
        if suite == "online":
            _run(["uv", "run", "--no-sync", "holdout", "online"])
        elif suite == "gate-demo":
            _run(["uv", "run", "--no-sync", "python", "scripts/demo.py"])
        elif suite == "indiafinbench":
            ds = (
                ".holdout_data/indiafinbench/indiafinbench.jsonl"
                if Path(".holdout_data/indiafinbench/indiafinbench.jsonl").exists()
                else "suites/indiafinbench/smoke_cases.jsonl"
            )
            _run(
                [
                    "uv",
                    "run",
                    "--no-sync",
                    "holdout",
                    "run",
                    "--suite",
                    "indiafinbench",
                    "--dataset",
                    ds,
                    "--scorer-kind",
                    "indiafinbench_strict",
                ]
            )
        elif suite == "agent":
            _run(
                [
                    "uv",
                    "run",
                    "--no-sync",
                    "holdout",
                    "run",
                    "--suite",
                    "agent",
                    "--epochs",
                    "5",
                    "--scorer-kind",
                    "c4",
                ]
            )
        elif suite == "rag":
            _run(
                [
                    "uv",
                    "run",
                    "--no-sync",
                    "holdout",
                    "run",
                    "--suite",
                    "rag",
                    "--scorer-kind",
                    "recall",
                ]
            )
        else:
            _run(
                [
                    "uv",
                    "run",
                    "--no-sync",
                    "holdout",
                    "run",
                    "--suite",
                    suite,
                    "--scorer-kind",
                    "normalized",
                ]
            )
    elif target == "evidence":
        _run(["uv", "run", "--no-sync", "holdout", "evidence"])
    else:
        print(f"Unknown target: {target}")
        raise SystemExit(2)


if __name__ == "__main__":
    main()
