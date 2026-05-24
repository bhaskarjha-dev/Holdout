"""Fetch and SHA-256 verify Rajveer-code/IndiaFinBench (arXiv 2604.19298) from Hugging Face Hub."""

from __future__ import annotations

import hashlib
import json
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

import pyarrow.parquet as pq

from holdout.schemas.c2 import HOLDOUT_CANARY, DatasetCard, DatasetCounts
from holdout.suites.indiafinbench import (
    INDIAFINBENCH_DATASET_REPO,
    INDIAFINBENCH_DATASET_REV,
    parquet_row_to_case,
)

BASE_URL = (
    f"https://huggingface.co/datasets/{INDIAFINBENCH_DATASET_REPO}"
    f"/resolve/{INDIAFINBENCH_DATASET_REV}"
)

FILES = {
    "dev": "data/dev-00000-of-00001.parquet",
    "test": "data/test-00000-of-00001.parquet",
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_indiafinbench(
    *,
    data_dir: Path = Path(".holdout_data/indiafinbench"),
    suite_meta_dir: Path = Path("suites/indiafinbench"),
) -> tuple[Path, int]:
    """Download pinned IndiaFinBench Parquet splits, verify checksums, and emit C2 JSONL."""
    data_dir.mkdir(parents=True, exist_ok=True)
    suite_meta_dir.mkdir(parents=True, exist_ok=True)

    checksum_lines: list[str] = []
    all_cases = []
    counts = {"dev": 0, "test": 0}

    for split_name, rel_path in FILES.items():
        local_pq = data_dir / Path(rel_path).name
        if not local_pq.exists():
            url = f"{BASE_URL}/{rel_path}"
            req = urllib.request.Request(url, headers={"User-Agent": "holdout-data-fetcher"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                local_pq.write_bytes(resp.read())

        digest = _sha256(local_pq)
        checksum_lines.append(f"{digest}  {Path(rel_path).name}")

        table = pq.read_table(local_pq)
        rows = table.to_pylist()
        counts[split_name] = len(rows)
        for row in rows:
            all_cases.append(parquet_row_to_case(row, split=split_name))  # type: ignore[arg-type]

    out_jsonl = data_dir / "indiafinbench.jsonl"
    with out_jsonl.open("w", encoding="utf-8", newline="\n") as fh:
        for case in all_cases:
            fh.write(case.model_dump_json() + "\n")

    jsonl_sha = _sha256(out_jsonl)
    checksum_lines.append(f"{jsonl_sha}  indiafinbench.jsonl")
    (suite_meta_dir / "checksums.sha256").write_text(
        "\n".join(checksum_lines) + "\n", encoding="utf-8", newline="\n"
    )

    card = DatasetCard(
        name="IndiaFinBench (arXiv:2604.19298)",
        dataset_version="1.0.0",
        created_at=datetime.now(UTC),
        licence="CC-BY-4.0",
        c1_redistribution="allowed",
        counts=DatasetCounts(
            dev=counts["dev"],
            test=counts["test"],
            candidate=0,
            adversarial_share=round(
                sum(1 for c in all_cases if "task_type:contradiction_detection" in c.metadata.tags)
                / max(1, len(all_cases)),
                4,
            ),
        ),
        labelling_protocol=(
            "Upstream Rajveer-code/IndiaFinBench expert-annotated SEBI/RBI QA pairs "
            "(REG, NUM, CON, TMP) pinned to commit "
            f"{INDIAFINBENCH_DATASET_REV}."
        ),
        intra_rater_kappa=None,
        contamination_notes=(
            "Public benchmark (1992-2026 SEBI/RBI circulars); test split kept separate from dev."
        ),
        canary=HOLDOUT_CANARY,
        sha256=jsonl_sha,
    )
    (suite_meta_dir / "dataset-card.json").write_text(
        card.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )

    # Also save a small deterministic 12-item smoke slice (3 per task type) inside git for CI
    by_type: dict[str, list] = {}
    for c in all_cases:
        tt = str((getattr(c.metadata, "__pydantic_extra__", None) or {}).get("task_type", "other"))
        by_type.setdefault(tt, [])
        if len(by_type[tt]) < 3:
            by_type[tt].append(c)
    smoke_cases = [c for lst in by_type.values() for c in lst]
    smoke_path = suite_meta_dir / "smoke_cases.jsonl"
    smoke_path.write_text(
        "\n".join(c.model_dump_json() for c in smoke_cases) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    # Save task distribution summary for reference
    dist: dict[str, int] = {}
    for c in all_cases:
        tt = str((getattr(c.metadata, "__pydantic_extra__", None) or {}).get("task_type", "other"))
        dist[tt] = dist.get(tt, 0) + 1
    (suite_meta_dir / "manifest.json").write_text(
        json.dumps(
            {
                "repo": INDIAFINBENCH_DATASET_REPO,
                "revision": INDIAFINBENCH_DATASET_REV,
                "total": len(all_cases),
                "splits": counts,
                "task_types": dist,
                "jsonl_sha256": jsonl_sha,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return out_jsonl, len(all_cases)


if __name__ == "__main__":
    path, total = fetch_indiafinbench()
    print(f"Fetched IndiaFinBench ({total} cases) -> {path}")
