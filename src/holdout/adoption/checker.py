"""Verify hardened CI workflow adoption across adopter templates or live GitHub repos."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from holdout.runner.inspect_adapter import current_git_sha
from holdout.schemas.c2 import GateConfig

_SHA_USES_RE = re.compile(
    r"uses:\s+([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)?)@([A-Za-z0-9_.-]+)"
)


@dataclass(frozen=True)
class AdoptionCheckItem:
    """Verification outcome for one adopter repository or starter kit."""

    repo: str
    has_holdout_toml: bool
    has_permissions_empty: bool
    all_actions_sha_pinned: bool
    uses_oidc_no_fork_secrets: bool
    no_pull_request_target: bool
    passed: bool
    notes: str


def verify_workflow_hardening(workflow_text: str) -> tuple[bool, bool, bool, bool, list[str]]:
    """Audit GitHub Actions YAML text for SHA pins, permissions: {}, OIDC, and fork-PR safety."""
    notes: list[str] = []
    has_perm_empty = bool(
        re.search(r"^\s*permissions:\s*\{\s*\}", workflow_text, flags=re.MULTILINE)
    )
    if not has_perm_empty:
        notes.append("Missing top-level permissions: {}")

    no_prt = "pull_request_target" not in workflow_text
    if not no_prt:
        notes.append("Forbidden pull_request_target trigger found")

    all_sha = True
    for match in _SHA_USES_RE.finditer(workflow_text):
        ref = match.group(2)
        if not re.fullmatch(r"[0-9a-f]{40}", ref):
            all_sha = False
            notes.append(f"Action {match.group(1)}@{ref} is not pinned to 40-char commit SHA")

    # Fork PRs must not receive repository secrets directly
    has_secret_guard = (
        "github.event.pull_request.head.repo.fork == false" in workflow_text
        or "secrets." not in workflow_text
    )
    if not has_secret_guard:
        notes.append("Workflow uses secrets without fork-PR exclusion guard")

    return has_perm_empty, all_sha, has_secret_guard, no_prt, notes


def check_adoption(
    *,
    fixtures_dir: Path = Path("templates/adopter"),
    repos: list[str] | None = None,
    use_fixtures: bool = True,
    quickstart_seconds: float | None = None,
    results_root: Path = Path("results"),
) -> tuple[list[AdoptionCheckItem], Path]:
    """Audit adopter workflows either from local templates/fixtures or public GitHub API."""
    items: list[AdoptionCheckItem] = []

    if use_fixtures:
        for sub in sorted(p for p in fixtures_dir.iterdir() if p.is_dir()):
            toml_path = sub / "holdout.toml"
            wf_path = sub / "holdout-gate.yml"
            has_toml = False
            if toml_path.exists():
                GateConfig.from_toml_path(toml_path)
                has_toml = True
            if wf_path.exists():
                wf_txt = wf_path.read_text(encoding="utf-8")
                perm_ok, sha_ok, fork_ok, prt_ok, notes = verify_workflow_hardening(wf_txt)
            else:
                perm_ok = sha_ok = fork_ok = prt_ok = False
                notes = ["Missing holdout-gate.yml"]
            passed = has_toml and perm_ok and sha_ok and fork_ok and prt_ok
            items.append(
                AdoptionCheckItem(
                    repo=f"bhaskarjha-dev/{sub.name}",
                    has_holdout_toml=has_toml,
                    has_permissions_empty=perm_ok,
                    all_actions_sha_pinned=sha_ok,
                    uses_oidc_no_fork_secrets=fork_ok,
                    no_pull_request_target=prt_ok,
                    passed=passed,
                    notes="; ".join(notes) if notes else "Hardened checks passed",
                )
            )
    else:
        targets = repos or ["bhaskarjha-dev/citeright", "bhaskarjha-dev/dutybound"]
        with httpx.Client(timeout=10.0, headers={"User-Agent": "holdout-adoption"}) as client:
            for repo in targets:
                toml_resp = client.get(
                    f"https://raw.githubusercontent.com/{repo}/main/holdout.toml"
                )
                wf_resp = client.get(
                    f"https://raw.githubusercontent.com/{repo}/main/.github/workflows/holdout-gate.yml"
                )
                has_toml = toml_resp.status_code == 200
                if wf_resp.status_code == 200:
                    perm_ok, sha_ok, fork_ok, prt_ok, notes = verify_workflow_hardening(
                        wf_resp.text
                    )
                else:
                    perm_ok = sha_ok = fork_ok = prt_ok = False
                    notes = [f"Workflow HTTP {wf_resp.status_code}"]
                passed = has_toml and perm_ok and sha_ok and fork_ok and prt_ok
                items.append(
                    AdoptionCheckItem(
                        repo=repo,
                        has_holdout_toml=has_toml,
                        has_permissions_empty=perm_ok,
                        all_actions_sha_pinned=sha_ok,
                        uses_oidc_no_fork_secrets=fork_ok,
                        no_pull_request_target=prt_ok,
                        passed=passed,
                        notes="; ".join(notes) if notes else "Hardened checks passed",
                    )
                )

    commit_sha = current_git_sha()
    stamp = datetime.now(UTC).strftime("%Y-%m-%d")
    out_dir = results_root / "adoption" / f"{stamp}-{commit_sha[:7]}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "adoption.json"
    payload: dict[str, Any] = {
        "mode": "fixtures" if use_fixtures else "github_live",
        "generated_at": datetime.now(UTC).isoformat(),
        "commit_sha": commit_sha,
        "verified_count": sum(1 for it in items if it.passed),
        "total_count": len(items),
        "quickstart_seconds": quickstart_seconds,
        "items": [asdict(it) for it in items],
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return items, out_path
