"""Monte Carlo power and whole-gate A/A false-alarm simulator grounded in real judge noise."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

from holdout.schemas.c2 import JudgeCalibrationRecord
from holdout.stats.inference import holm_bonferroni, minimum_detectable_effect, wilson_interval


@dataclass(frozen=True)
class NoiseProfile:
    """Measured evaluation noise parameters driving Monte Carlo simulations."""

    name: str
    base_true_pass_rate: float
    judge_tpr: float
    judge_tnr: float
    epoch_flip_prob: float
    judge_repeat_flip_prob: float = 0.02
    n_gated_metrics: int = 1
    metric_correlation: float = 0.35


@dataclass(frozen=True)
class PowerCellResult:
    """Simulated power and false-alarm summary for one (n, epochs, drop) cell."""

    n: int
    epochs: int
    drop_points: float
    n_trials: int
    power: float
    power_ci_low: float
    power_ci_high: float
    false_alarm_rate: float
    false_alarm_ci_low: float
    false_alarm_ci_high: float
    analytical_mde_80_points: float
    measured_paired_sd: float


@dataclass(frozen=True)
class PowerStudyResult:
    """Full power study output including target 300-item verdict and MDE sweep table."""

    profile: NoiseProfile
    headline_cell: PowerCellResult
    mde_table: list[PowerCellResult]


def noise_profile_from_calibration(
    record: JudgeCalibrationRecord,
    *,
    epoch_flip_prob: float = 0.08,
    judge_repeat_flip_prob: float = 0.02,
    n_gated_metrics: int = 1,
) -> NoiseProfile:
    """Derive a NoiseProfile directly from a frozen JudgeCalibrationRecord."""
    return NoiseProfile(
        name=f"{record.judge_alias}:{record.dimension}",
        base_true_pass_rate=max(0.05, min(0.95, record.prevalence)),
        judge_tpr=max(0.5, min(1.0, record.tpr)),
        judge_tnr=max(0.5, min(1.0, record.tnr)),
        epoch_flip_prob=max(0.0, min(0.5, epoch_flip_prob)),
        judge_repeat_flip_prob=max(0.0, min(0.2, judge_repeat_flip_prob)),
        n_gated_metrics=max(1, min(3, n_gated_metrics)),
    )


def _simulate_epoch_scores(
    rng: np.random.Generator,
    *,
    n_trials: int,
    n: int,
    epochs: int,
    true_pass_rate: float,
    judge_tpr: float,
    judge_tnr: float,
    borderline_width: float,
    judge_repeat_flip_prob: float,
    latent_u: np.ndarray,
    judge_v: np.ndarray,
) -> np.ndarray:
    """Simulate (n_trials, n) case-averaged observed judge scores without shrinkage bias.

    Items inside the borderline band around true_pass_rate execute at p=0.50 across epochs,
    while stable pass/fail items execute near 0.98/0.02, preserving exact mean pass rate
    while reproducing realistic stochastic run-to-run discordance and judge confusion.
    """
    half_band = borderline_width / 2.0
    p_item = np.where(
        latent_u < (true_pass_rate - half_band),
        1.0,
        np.where(latent_u < (true_pass_rate + half_band), 0.50, 0.0),
    )
    obs_acc = np.zeros((n_trials, n), dtype=np.float64)
    for _ in range(epochs):
        model_pass = rng.random((n_trials, n)) < p_item
        # Systematic per-item judge error from measured TPR/TNR + residual call jitter
        judge_det = np.where(model_pass, judge_v < judge_tpr, judge_v >= judge_tnr)
        if judge_repeat_flip_prob > 0.0:
            jitter = rng.random((n_trials, n)) < judge_repeat_flip_prob
            judge_obs = np.where(jitter, ~judge_det, judge_det)
        else:
            judge_obs = judge_det
        obs_acc += judge_obs.astype(np.float64)
    return obs_acc / float(epochs)


def _batched_sign_flip_pvalues(
    deltas: np.ndarray,
    *,
    perm_resamples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Compute one-sided sign-flip permutation p-values vectorized across n_trials."""
    n_trials, n = deltas.shape
    pvals = np.ones(n_trials, dtype=np.float64)
    nonzero_mask = np.any(deltas != 0.0, axis=1)
    if not np.any(nonzero_mask):
        return pvals

    active = deltas[nonzero_mask]
    m_active = active.shape[0]
    batch_size = 250
    out_active = np.empty(m_active, dtype=np.float64)
    signs = rng.choice(
        np.array([-1.0, 1.0], dtype=np.float32),
        size=(n, perm_resamples),
    )

    for start in range(0, m_active, batch_size):
        chunk = active[start : start + batch_size].astype(np.float32)
        obs = np.sum(chunk, axis=1, keepdims=True)
        perm_sums = chunk @ signs
        counts = np.sum(perm_sums <= obs + 1e-6, axis=1)
        out_active[start : start + batch_size] = (counts + 1.0) / (perm_resamples + 1.0)

    pvals[nonzero_mask] = out_active
    return pvals


def run_power_cell(
    profile: NoiseProfile,
    *,
    n: int,
    epochs: int,
    drop_points: float = 5.0,
    n_trials: int = 10000,
    perm_resamples: int = 1000,
    family_alpha: float = 0.05,
    seed: int = 42,
) -> PowerCellResult:
    """Simulate n_trials A/A (null) and seeded-regression (H1) runs under real judge noise."""
    rng = np.random.default_rng(seed)
    drop = drop_points / 100.0
    m = profile.n_gated_metrics
    # A borderline band of width 2 * epoch_flip_prob produces ~epoch_flip_prob single-epoch flips
    borderline_width = min(0.40, max(0.02, profile.epoch_flip_prob * 1.8))

    aa_pvals = np.ones((n_trials, m), dtype=np.float64)
    h1_pvals = np.ones((n_trials, m), dtype=np.float64)
    paired_sds: list[float] = []

    z_shared_aa = rng.standard_normal((n_trials, n))
    z_shared_h1 = rng.standard_normal((n_trials, n))

    for metric_idx in range(m):
        if m == 1:
            u_aa = rng.random((n_trials, n))
            u_h1 = rng.random((n_trials, n))
        else:
            # Exact Gaussian copula preserves Uniform(0, 1) marginals across correlated metrics
            rho = max(0.0, min(0.99, profile.metric_correlation))
            orth = float(np.sqrt(1.0 - rho * rho))
            u_aa = norm.cdf(rho * z_shared_aa + orth * rng.standard_normal((n_trials, n)))
            u_h1 = norm.cdf(rho * z_shared_h1 + orth * rng.standard_normal((n_trials, n)))

        v_aa = rng.random((n_trials, n))
        v_h1 = rng.random((n_trials, n))

        base_aa = _simulate_epoch_scores(
            rng,
            n_trials=n_trials,
            n=n,
            epochs=epochs,
            true_pass_rate=profile.base_true_pass_rate,
            judge_tpr=profile.judge_tpr,
            judge_tnr=profile.judge_tnr,
            borderline_width=borderline_width,
            judge_repeat_flip_prob=profile.judge_repeat_flip_prob,
            latent_u=u_aa,
            judge_v=v_aa,
        )
        head_aa = _simulate_epoch_scores(
            rng,
            n_trials=n_trials,
            n=n,
            epochs=epochs,
            true_pass_rate=profile.base_true_pass_rate,
            judge_tpr=profile.judge_tpr,
            judge_tnr=profile.judge_tnr,
            borderline_width=borderline_width,
            judge_repeat_flip_prob=profile.judge_repeat_flip_prob,
            latent_u=u_aa,
            judge_v=v_aa,
        )
        deltas_aa = head_aa - base_aa
        if metric_idx == 0:
            paired_sds = [float(np.std(row, ddof=1)) for row in deltas_aa]
        aa_pvals[:, metric_idx] = _batched_sign_flip_pvalues(
            deltas_aa, perm_resamples=perm_resamples, rng=rng
        )

        # Seed true regression onto primary gated metric (index 0); keep secondary metrics at H0
        p_head_h1 = max(0.0, profile.base_true_pass_rate - (drop if metric_idx == 0 else 0.0))
        base_h1 = _simulate_epoch_scores(
            rng,
            n_trials=n_trials,
            n=n,
            epochs=epochs,
            true_pass_rate=profile.base_true_pass_rate,
            judge_tpr=profile.judge_tpr,
            judge_tnr=profile.judge_tnr,
            borderline_width=borderline_width,
            judge_repeat_flip_prob=profile.judge_repeat_flip_prob,
            latent_u=u_h1,
            judge_v=v_h1,
        )
        head_h1 = _simulate_epoch_scores(
            rng,
            n_trials=n_trials,
            n=n,
            epochs=epochs,
            true_pass_rate=p_head_h1,
            judge_tpr=profile.judge_tpr,
            judge_tnr=profile.judge_tnr,
            borderline_width=borderline_width,
            judge_repeat_flip_prob=profile.judge_repeat_flip_prob,
            latent_u=u_h1,
            judge_v=v_h1,
        )
        h1_pvals[:, metric_idx] = _batched_sign_flip_pvalues(
            head_h1 - base_h1, perm_resamples=perm_resamples, rng=rng
        )

    if m == 1:
        aa_blocks = int(np.sum(aa_pvals[:, 0] <= family_alpha))
        h1_blocks = int(np.sum(h1_pvals[:, 0] <= family_alpha))
    else:
        aa_blocks = 0
        h1_blocks = 0
        for t in range(n_trials):
            aa_res = holm_bonferroni(aa_pvals[t].tolist(), family_alpha=family_alpha)
            if any(rej for rej, _ in aa_res):
                aa_blocks += 1
            h1_res = holm_bonferroni(h1_pvals[t].tolist(), family_alpha=family_alpha)
            if any(rej for rej, _ in h1_res):
                h1_blocks += 1

    fa_rate, fa_low, fa_high = wilson_interval(aa_blocks, n_trials)
    pwr, pwr_low, pwr_high = wilson_interval(h1_blocks, n_trials)
    mean_sd = float(np.mean(paired_sds)) if paired_sds else 0.0
    mde = minimum_detectable_effect(
        n=n,
        alpha=family_alpha / float(m),
        power=0.80,
        paired_sd=mean_sd,
        scale_to_points=100.0,
    )

    return PowerCellResult(
        n=n,
        epochs=epochs,
        drop_points=drop_points,
        n_trials=n_trials,
        power=round(pwr, 4),
        power_ci_low=round(pwr_low, 4),
        power_ci_high=round(pwr_high, 4),
        false_alarm_rate=round(fa_rate, 4),
        false_alarm_ci_low=round(fa_low, 4),
        false_alarm_ci_high=round(fa_high, 4),
        analytical_mde_80_points=round(mde, 2),
        measured_paired_sd=round(mean_sd, 4),
    )


def build_mde_table(
    profile: NoiseProfile,
    *,
    suite_sizes: tuple[int, ...] = (40, 100, 200, 300),
    epoch_counts: tuple[int, ...] = (1, 3),
    drop_points: float = 5.0,
    n_trials: int = 2000,
    seed: int = 42,
) -> list[PowerCellResult]:
    """Sweep suite sizes and epoch counts to generate an MDE/power planning table."""
    rows: list[PowerCellResult] = []
    offset = 0
    for n_val in suite_sizes:
        for ep in epoch_counts:
            rows.append(
                run_power_cell(
                    profile,
                    n=n_val,
                    epochs=ep,
                    drop_points=drop_points,
                    n_trials=n_trials,
                    perm_resamples=600,
                    seed=seed + offset,
                )
            )
            offset += 1
    return rows


def run_power_simulation(
    profile: NoiseProfile,
    *,
    headline_n: int = 300,
    headline_epochs: int = 3,
    drop_points: float = 5.0,
    n_trials: int = 10000,
    seed: int = 42,
) -> PowerStudyResult:
    """Run the 10,000-trial headline power study plus multi-size MDE sweep."""
    headline = run_power_cell(
        profile,
        n=headline_n,
        epochs=headline_epochs,
        drop_points=drop_points,
        n_trials=n_trials,
        perm_resamples=1000,
        seed=seed,
    )
    table = build_mde_table(profile, drop_points=drop_points, n_trials=2000, seed=seed + 100)
    return PowerStudyResult(profile=profile, headline_cell=headline, mde_table=table)
