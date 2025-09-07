"""Repository hygiene, privacy, and secret scan verifier."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

FORBIDDEN_TERMS = [
    re.compile(r"\blitellm\b", re.IGNORECASE),
    re.compile(r"\blangfuse\b", re.IGNORECASE),
    re.compile(r"\bragas\b", re.IGNORECASE),
    re.compile(r"\bkramak\b", re.IGNORECASE),
    re.compile(r"my-career", re.IGNORECASE),
    re.compile(r"\.spec/", re.IGNORECASE),
    re.compile(r"CONTRACT\.md", re.IGNORECASE),
]

SECRET_PATTERNS = [
    re.compile(r"AIza[0-9A-Za-z\-_]{35}"),
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
    re.compile(r"ghp_[A-Za-z0-9]{36}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
]

FORBIDDEN_EXTS = {".eval", ".sqlite", ".sqlite3", ".db", ".ncu-rep", ".pdf", ".parquet"}
MAX_TEXT_BYTES = 200 * 1024


def run_hygiene_check(repo_root: Path = Path(".")) -> int:
    """Verify git exclusions, zero forbidden terms/dependencies, zero secrets, and zero binary bloat."""
    errors: list[str] = []

    gitignore = (
        (repo_root / ".gitignore").read_text(encoding="utf-8")
        if (repo_root / ".gitignore").exists()
        else ""
    )
    exclude_path = repo_root / ".git" / "info" / "exclude"
    check_local_exclude = (repo_root / ".spec").exists() or (repo_root / "CONTRACT.md").exists()
    exclude = exclude_path.read_text(encoding="utf-8") if exclude_path.exists() else ""
    for required in (".spec/", "CONTRACT.md"):
        if required not in gitignore:
            errors.append(f".gitignore missing exclusion: {required}")
        if check_local_exclude and required not in exclude:
            errors.append(f".git/info/exclude missing exclusion: {required}")

    tracked = subprocess.run(
        ["git", "ls-files"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    for line in tracked.stdout.splitlines():
        if line.startswith(".spec/") or line == "CONTRACT.md":
            errors.append(f"Private file tracked by git: {line}")

    scan_roots = [
        "src",
        "tests",
        "scripts",
        "docs",
        "templates",
        ".github",
        "suites",
        "taxonomy",
        "calibration",
        "contracts",
        "results",
    ]
    candidate_files: list[Path] = []
    for root_name in scan_roots:
        p = repo_root / root_name
        if p.exists():
            candidate_files.extend(x for x in p.rglob("*") if x.is_file())
    for top in (
        "README.md",
        "AGENTS.md",
        "pyproject.toml",
        "action.yml",
        "Makefile",
        "prices.yaml",
        "models.yaml",
    ):
        tp = repo_root / top
        if tp.exists():
            candidate_files.append(tp)

    for fpath in candidate_files:
        rel = fpath.relative_to(repo_root).as_posix()
        if fpath.suffix.lower() in FORBIDDEN_EXTS:
            errors.append(f"Forbidden binary/data artifact in repo path: {rel}")
            continue
        if fpath.stat().st_size > MAX_TEXT_BYTES:
            errors.append(f"Artifact exceeds 200 KB limit ({fpath.stat().st_size} bytes): {rel}")
            continue
        try:
            text = fpath.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue

        # Allow hygiene_check.py itself to list pattern literals
        if rel != "scripts/hygiene_check.py":
            for pat in FORBIDDEN_TERMS:
                if pat.search(text):
                    # Allow negative policy mention in AGENTS.md / PROCESS.md / tests for litellm/langfuse
                    if pat.pattern in {
                        r"\blitellm\b",
                        r"\blangfuse\b",
                        r"\bragas\b",
                        r"\bkramak\b",
                    } and (
                        rel in {"AGENTS.md", "docs/PROCESS.md", "docs/architecture.md", "README.md"}
                        or rel.startswith("docs/adr/")
                        or rel.startswith("tests/")
                    ):
                        continue
                    errors.append(f"Forbidden reference ({pat.pattern}) in {rel}")
        for sp in SECRET_PATTERNS:
            if sp.search(text):
                errors.append(f"Potential secret pattern matched in {rel}")
        if (
            rel == "README.md"
            or rel == "AGENTS.md"
            or (rel.startswith("docs/") and rel.endswith(".md"))
        ):
            if "\u2014" in text:
                errors.append(f"Em dash found in outward doc {rel}")
            if " -> " in text or "\u2192" in text:
                errors.append(f"Prose arrow found in outward doc {rel}")

    if errors:
        for err in errors:
            print(f"[HYGIENE FAIL] {err}", file=sys.stderr)
        return 1
    print(
        f"Hygiene check passed across {len(candidate_files)} files (zero leaks, secrets, or bloat)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(run_hygiene_check())
