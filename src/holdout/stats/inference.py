"""Hypothesis tests, agreement metrics, MDE calculation, and Holm-Bonferroni control."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from scipy.stats import binomtest, norm


def cohens_kappa(y_true: Sequence[int | str], y_pred: Sequence[int | str]) -> float:
    """Compute chance-corrected Cohen's kappa for two raters over identical items."""
    if len(y_true) != len(y_pred):
        raise ValueError("Rater sequences must have equal length")
    n = len(y_true)
    if n == 0:
        raise ValueError("Cannot compute Cohen's kappa on empty sequences")
    labels = sorted(set(y_true) | set(y_pred), key=str)
    idx_map = {lbl: i for i, lbl in enumerate(labels)}
    k = len(labels)
    mat = np.zeros((k, k), dtype=np.float64)
    for a, b in zip(y_true, y_pred, strict=True):
        mat[idx_map[a], idx_map[b]] += 1.0
    p_o = float(np.trace(mat)) / n
    row_marginals = np.sum(mat, axis=1) / n
    col_marginals = np.sum(mat, axis=0) / n
    p_e = float(np.sum(row_marginals * col_marginals))
    denom = 1.0 - p_e
    if denom == 0.0:
        return 1.0 if p_o == 1.0 else 0.0
    return (p_o - p_e) / denom


def wilson_interval(
    successes: int, total: int, *, alpha: float = 0.05
) -> tuple[float, float, float]:
    """Return (proportion, ci_low, ci_high) using Wilson's score interval."""
    if total <= 0:
        raise ValueError("total must be positive")
    if successes < 0 or successes > total:
        raise ValueError("successes must lie in [0, total]")
    p = successes / total
    z = float(norm.ppf(1.0 - alpha / 2.0))
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p)) / total + z2 / (4.0 * total * total))) / denom
    return p, max(0.0, center - half), min(1.0, center + half)


def mcnemar_exact(fail_to_pass: int, pass_to_fail: int) -> float:
    """Exact two-sided binomial McNemar p-value on discordant counts."""
    n_disc = fail_to_pass + pass_to_fail
    if n_disc == 0:
        return 1.0
    res = binomtest(k=min(fail_to_pass, pass_to_fail), n=n_disc, p=0.5, alternative="two-sided")
    return float(res.pvalue)


def tpr_tnr_from_confusion(tp: int, tn: int, fp: int, fn: int) -> tuple[float, float]:
    """Compute true-positive rate (sensitivity) and true-negative rate (specificity)."""
    pos = tp + fn
    neg = tn + fp
    tpr = tp / pos if pos > 0 else 0.0
    tnr = tn / neg if neg > 0 else 0.0
    return tpr, tnr


def paired_sign_flip_pvalue(
    base_values: Sequence[float],
    head_values: Sequence[float],
    *,
    higher_is_better: bool = True,
    resamples: int = 10000,
    seed: int = 42,
) -> float:
    """One-sided paired sign-flip permutation p-value testing for regression (H1: delta < 0)."""
    if len(base_values) != len(head_values):
        raise ValueError("base_values and head_values must have equal length")
    if len(base_values) == 0:
        raise ValueError("Cannot run sign-flip test on empty arrays")

    base_arr = np.asarray(base_values, dtype=np.float64)
    head_arr = np.asarray(head_values, dtype=np.float64)
    deltas = head_arr - base_arr if higher_is_better else base_arr - head_arr
    nonzero = deltas[deltas != 0.0]
    m = len(nonzero)
    if m == 0:
        return 1.0

    obs_sum = float(np.sum(nonzero))
    # Exact enumeration when <= 12 non-zero pairs (at most 4096 sign patterns)
    if m <= 12:
        bits = np.arange(1 << m, dtype=np.uint32)[:, None]
        signs = np.where(((bits >> np.arange(m, dtype=np.uint32)) & 1) == 1, 1.0, -1.0)
        perm_sums = signs @ nonzero
        # Use strict tie epsilon to avoid floating point rounding bias
        count_le = int(np.sum(perm_sums <= obs_sum + 1e-12))
        return count_le / float(1 << m)

    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=(resamples, m))
    perm_sums = signs @ nonzero
    count_le = int(np.sum(perm_sums <= obs_sum + 1e-12))
    # Phipson & Smyth (2010) valid permutation p-value
    return (count_le + 1.0) / (resamples + 1.0)


def cohens_dz(
    base_values: Sequence[float],
    head_values: Sequence[float],
    *,
    higher_is_better: bool = True,
) -> float | None:
    """Paired standardized mean difference d_z = mean(delta) / sd(delta)."""
    if len(base_values) != len(head_values) or len(base_values) < 2:
        return None
    base_arr = np.asarray(base_values, dtype=np.float64)
    head_arr = np.asarray(head_values, dtype=np.float64)
    deltas = head_arr - base_arr if higher_is_better else base_arr - head_arr
    sd = float(np.std(deltas, ddof=1))
    if sd == 0.0:
        return None
    return float(np.mean(deltas)) / sd


def holm_bonferroni(
    p_values: Sequence[float],
    *,
    family_alpha: float = 0.05,
) -> list[tuple[bool, float]]:
    """Holm step-down procedure returning (rejected, step_alpha) in original input order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda pair: pair[1])
    results: list[tuple[bool, float]] = [(False, family_alpha)] * m
    still_rejecting = True
    for rank, (orig_idx, p_val) in enumerate(indexed):
        step_alpha = family_alpha / float(m - rank)
        if still_rejecting and p_val <= step_alpha:
            results[orig_idx] = (True, step_alpha)
        else:
            still_rejecting = False
            results[orig_idx] = (False, step_alpha)
    return results


def minimum_detectable_effect(
    *,
    n: int,
    alpha: float = 0.05,
    power: float = 0.80,
    paired_sd: float | None = None,
    discordance_rate: float | None = None,
    epochs: int = 1,
    scale_to_points: float = 100.0,
) -> float:
    """Analytical MDE at target one-sided alpha and power in percentage points."""
    if n <= 0 or epochs <= 0:
        raise ValueError("n and epochs must be positive")
    z_alpha = float(norm.ppf(1.0 - alpha))
    z_beta = float(norm.ppf(power))
    if paired_sd is not None:
        sd = max(0.0, paired_sd)
        se = sd / math.sqrt(n)
    elif discordance_rate is not None:
        # Paired binary flip rate scaled across multi-epoch averaging
        se = math.sqrt(max(0.0, discordance_rate) / (n * epochs))
    else:
        raise ValueError("Provide either paired_sd or discordance_rate")
    return (z_alpha + z_beta) * se * scale_to_points
