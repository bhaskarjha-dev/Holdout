"""Reference Inspect AI task adapters for built-in suites and IndiaFinBench."""

from holdout.suites.indiafinbench import (
    INDIAFINBENCH_DATASET_REPO,
    INDIAFINBENCH_DATASET_REV,
    indiafinbench_task,
    load_indiafinbench_cases,
    spearman_rank_correlation,
)

__all__ = [
    "INDIAFINBENCH_DATASET_REPO",
    "INDIAFINBENCH_DATASET_REV",
    "indiafinbench_task",
    "load_indiafinbench_cases",
    "spearman_rank_correlation",
]
