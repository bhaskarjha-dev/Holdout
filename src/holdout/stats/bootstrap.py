"""Case-level and cluster-aware paired bootstrap confidence intervals."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.stats import norm


@dataclass(frozen=True)
class BootstrapInterval:
    """Point estimate and confidence interval returned by bootstrap routines."""

    estimate: float
    ci_low: float
    ci_high: float
    method: str
    resamples: int


def _cluster_indices(clusters: Sequence[str | None] | None, n: int) -> list[np.ndarray]:
    if clusters is None or all(c is None for c in clusters):
        return [np.array([i], dtype=np.int64) for i in range(n)]
    grouped: dict[str, list[int]] = defaultdict(list)
    for idx, cid in enumerate(clusters):
        key = cid if cid is not None else f"__solo_{idx}"
        grouped[key].append(idx)
    return [np.array(idxs, dtype=np.int64) for idxs in grouped.values()]


def _bca_bounds(
    stat_obs: float,
    boot_stats: np.ndarray,
    jack_stats: np.ndarray,
    alpha: float,
) -> tuple[float, float] | None:
    """Compute BCa bounds; return None when degenerate so caller falls back cleanly."""
    if np.all(boot_stats == boot_stats[0]) or np.all(jack_stats == jack_stats[0]):
        return None
    prop_less = float(np.mean(boot_stats < stat_obs))
    if prop_less <= 0.0 or prop_less >= 1.0:
        return None
    z0 = float(norm.ppf(prop_less))
    jack_mean = float(np.mean(jack_stats))
    diff = jack_mean - jack_stats
    denom = 6.0 * float(np.sum(diff**2)) ** 1.5
    if denom == 0.0:
        return None
    acc = float(np.sum(diff**3)) / denom

    def _adj_q(z_alpha: float) -> float:
        inner = z0 + z_alpha
        denom_inner = 1.0 - acc * inner
        if denom_inner <= 0.0:
            return float("nan")
        return float(norm.cdf(z0 + inner / denom_inner))

    q_low = _adj_q(float(norm.ppf(alpha / 2.0)))
    q_high = _adj_q(float(norm.ppf(1.0 - alpha / 2.0)))
    if math.isnan(q_low) or math.isnan(q_high):
        return None
    q_low = min(max(q_low, 0.0), 1.0)
    q_high = min(max(q_high, 0.0), 1.0)
    low, high = np.quantile(boot_stats, [q_low, q_high])
    return float(low), float(high)


def _resample_means(
    arr: np.ndarray,
    cluster_groups: list[np.ndarray],
    resamples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    n_clusters = len(cluster_groups)
    is_unclustered = n_clusters == len(arr) and all(len(g) == 1 for g in cluster_groups)
    if is_unclustered:
        # Vectorized chunked resampling keeps 10k resamples under ~15 ms for n=300
        idx = rng.integers(0, len(arr), size=(resamples, len(arr)))
        return np.mean(arr[idx], axis=1)

    out = np.empty(resamples, dtype=np.float64)
    for b in range(resamples):
        chosen = rng.integers(0, n_clusters, size=n_clusters)
        parts = [arr[cluster_groups[c]] for c in chosen]
        out[b] = float(np.mean(np.concatenate(parts)))
    return out


def bootstrap_ci(
    values: Sequence[float],
    *,
    clusters: Sequence[str | None] | None = None,
    resamples: int = 10000,
    alpha: float = 0.05,
    seed: int = 42,
    method: str = "percentile",
) -> BootstrapInterval:
    """Compute a case-level or cluster bootstrap confidence interval for a sample mean."""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        raise ValueError("Cannot compute bootstrap CI on empty sequence")
    obs = float(np.mean(arr))
    if n == 1:
        return BootstrapInterval(obs, obs, obs, method, resamples)

    groups = _cluster_indices(clusters, n)
    rng = np.random.default_rng(seed)
    boot = _resample_means(arr, groups, resamples, rng)

    chosen_method = method
    if method == "bca":
        jack = np.array(
            [float(np.mean(np.delete(arr, grp))) for grp in groups if len(arr) > len(grp)],
            dtype=np.float64,
        )
        bounds = _bca_bounds(obs, boot, jack, alpha) if len(jack) > 1 else None
        if bounds is not None:
            return BootstrapInterval(obs, bounds[0], bounds[1], "bca", resamples)
        chosen_method = "percentile"

    low, high = np.quantile(boot, [alpha / 2.0, 1.0 - alpha / 2.0])
    return BootstrapInterval(obs, float(low), float(high), chosen_method, resamples)


def paired_bootstrap_ci(
    base_values: Sequence[float],
    head_values: Sequence[float],
    *,
    clusters: Sequence[str | None] | None = None,
    higher_is_better: bool = True,
    resamples: int = 10000,
    alpha: float = 0.05,
    seed: int = 42,
    method: str = "percentile",
) -> BootstrapInterval:
    """Compute paired bootstrap CI on quality-signed deltas (head - base)."""
    if len(base_values) != len(head_values):
        raise ValueError(
            f"Paired arrays must have equal length (got {len(base_values)} vs {len(head_values)})"
        )
    base_arr = np.asarray(base_values, dtype=np.float64)
    head_arr = np.asarray(head_values, dtype=np.float64)
    deltas = head_arr - base_arr if higher_is_better else base_arr - head_arr
    return bootstrap_ci(
        deltas.tolist(),
        clusters=clusters,
        resamples=resamples,
        alpha=alpha,
        seed=seed,
        method=method,
    )


def ratio_bootstrap_ci(
    numerators: Sequence[float],
    denominators: Sequence[float],
    *,
    clusters: Sequence[str | None] | None = None,
    resamples: int = 10000,
    alpha: float = 0.05,
    seed: int = 42,
) -> BootstrapInterval:
    """Compute paired case/cluster bootstrap CI for a ratio of sums (e.g., INR per pass, micro-F1)."""
    if len(numerators) != len(denominators):
        raise ValueError("numerators and denominators must have equal length")
    num = np.asarray(numerators, dtype=np.float64)
    den = np.asarray(denominators, dtype=np.float64)
    if len(num) == 0 or float(np.sum(den)) == 0.0:
        raise ValueError("Cannot compute ratio bootstrap when denominator sum is zero or empty")
    obs = float(np.sum(num) / np.sum(den))
    groups = _cluster_indices(clusters, len(num))
    rng = np.random.default_rng(seed)

    is_unclustered = len(groups) == len(num) and all(len(g) == 1 for g in groups)
    if is_unclustered:
        idx = rng.integers(0, len(num), size=(resamples, len(num)))
        sum_num = np.sum(num[idx], axis=1)
        sum_den = np.sum(den[idx], axis=1)
        valid = sum_den != 0.0
        boot = np.where(valid, sum_num / np.where(valid, sum_den, 1.0), obs)
    else:
        boot = np.empty(resamples, dtype=np.float64)
        for b in range(resamples):
            chosen = rng.integers(0, len(groups), size=len(groups))
            idxs = np.concatenate([groups[c] for c in chosen])
            d_sum = float(np.sum(den[idxs]))
            boot[b] = float(np.sum(num[idxs]) / d_sum) if d_sum != 0.0 else obs

    low, high = np.quantile(boot, [alpha / 2.0, 1.0 - alpha / 2.0])
    return BootstrapInterval(obs, float(low), float(high), "ratio_percentile", resamples)


def cohens_kappa_bootstrap_ci(
    y_true: Sequence[int | str],
    y_pred: Sequence[int | str],
    *,
    clusters: Sequence[str | None] | None = None,
    resamples: int = 10000,
    alpha: float = 0.05,
    seed: int = 42,
) -> BootstrapInterval:
    """Compute cluster-bootstrap 95% confidence interval for Cohen's kappa."""
    from holdout.stats.inference import cohens_kappa

    if len(y_true) != len(y_pred) or len(y_true) == 0:
        raise ValueError("y_true and y_pred must be non-empty and of equal length")
    y_t = list(y_true)
    y_p = list(y_pred)
    obs = cohens_kappa(y_t, y_p)
    groups = _cluster_indices(clusters, len(y_t))
    rng = np.random.default_rng(seed)
    boot = np.empty(resamples, dtype=np.float64)

    for b in range(resamples):
        chosen = rng.integers(0, len(groups), size=len(groups))
        sample_t: list[int | str] = []
        sample_p: list[int | str] = []
        for c in chosen:
            for idx in groups[c]:
                sample_t.append(y_t[int(idx)])
                sample_p.append(y_p[int(idx)])
        boot[b] = cohens_kappa(sample_t, sample_p)

    low, high = np.quantile(boot, [alpha / 2.0, 1.0 - alpha / 2.0])
    return BootstrapInterval(obs, float(low), float(high), "cluster_bootstrap", resamples)
