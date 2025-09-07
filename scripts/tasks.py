"""Cross-platform task runner for Holdout."""

import subprocess
import sys


def main() -> None:
    t = sys.argv[1] if len(sys.argv) > 1 else "check"
    if t == "test":
        raise SystemExit(subprocess.call(["uv", "run", "--no-sync", "pytest"]))
    if t == "check":
        for cmd in (
            ["uv", "run", "--no-sync", "ruff", "format", "--check", "src", "tests", "scripts"],
            ["uv", "run", "--no-sync", "ruff", "check", "src", "tests", "scripts"],
            ["uv", "run", "--no-sync", "pyrefly", "check"],
            ["uv", "run", "--no-sync", "python", "scripts/hygiene_check.py"],
            ["uv", "run", "--no-sync", "pytest"],
        ):
            if subprocess.call(cmd) != 0:
                raise SystemExit(1)


if __name__ == "__main__":
    main()
