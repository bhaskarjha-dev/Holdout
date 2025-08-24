"""Known-answer, Hypothesis, and scipy/statsmodels parity tests for stats engine."""

from __future__ import annotations

from typing import cast

import numpy as np
import pytest
import statsmodels.stats.inter_rater as sm_ir
import statsmodels.stats.proportion as sm_prop
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.stats import binomtest

from holdout.stats.bootstrap import (
    bootstrap_ci,
    cohens_kappa_bootstrap_ci,
    paired_bootstrap_ci,
    ratio_bootstrap_ci,
)
from holdout.stats.inference import (
    cohens_dz,
    cohens_kappa,
    holm_bonferroni,
    mcnemar_exact,
    minimum_detectable_effect,
    paired_sign_flip_pvalue,
    wilson_interval,
)


@given(
    tp=st.integers(min_value=1, max_value=80),
    tn=st.integers(min_value=1, max_value=80),
    fp=st.integers(min_value=0, max_value=30),
    fn=st.integers(min_value=0, max_value=30),
)
@settings(max_examples=50)
def test_cohens_kappa_parity_with_statsmodels(tp: int, tn: int, fp: int, fn: int) -> None:
    y_true = [1] * tp + [0] * tn + [0] * fp + [1] * fn
    y_pred = [1] * tp + [0] * tn + [1] * fp + [0] * fn
    table = np.array([[tn, fp], [fn, tp]], dtype=np.float64)
    expected = cast(float, sm_ir.cohens_kappa(table, return_results=False))
    got = cohens_kappa(y_true, y_pred)
    assert got == pytest.approx(expected, abs=1e-9)


@given(
    n=st.integers(min_value=5, max_value=500),
    k=st.integers(min_value=0, max_value=500),
)
@settings(max_examples=50)
def test_wilson_interval_parity_with_statsmodels(n: int, k: int) -> None:
    k_clamped = min(k, n)
    prop, lo, hi = wilson_interval(k_clamped, n, alpha=0.05)
    sm_lo, sm_hi = sm_prop.proportion_confint(k_clamped, n, alpha=0.05, method="wilson")
    assert prop == pytest.approx(k_clamped / n)
    assert lo == pytest.approx(float(sm_lo), abs=1e-9)
    assert hi == pytest.approx(float(sm_hi), abs=1e-9)


def test_mcnemar_exact_parity_with_scipy() -> None:
    for b, c in [(0, 0), (3, 12), (8, 8), (1, 15)]:
        expected = 1.0 if (b + c == 0) else float(binomtest(min(b, c), b + c, 0.5).pvalue)
        assert mcnemar_exact(b, c) == pytest.approx(expected, abs=1e-12)


def test_paired_sign_flip_exact_and_mc() -> None:
    # Identical arrays -> p = 1.0
    assert paired_sign_flip_pvalue([1.0, 0.0, 1.0], [1.0, 0.0, 1.0]) == 1.0

    # Small exact case: 8 discordant drops (0 -> 1 in base, 1 -> 0 in head => delta=-1)
    base_small = [1.0] * 10
    head_small = [0.0] * 8 + [1.0] * 2
    p_exact = paired_sign_flip_pvalue(base_small, head_small)
    assert p_exact == pytest.approx(1.0 / (1 << 8), abs=1e-9)

    # Large array regression (n=300, 18 drops, 3 gains -> net -5 pts)
    base = [1.0] * 250 + [0.0] * 50
    head = [1.0] * 232 + [0.0] * 18 + [1.0] * 3 + [0.0] * 47
    p_large = paired_sign_flip_pvalue(base, head, resamples=5000, seed=42)
    assert p_large < 0.01

    # Lower-is-better latency regression (head latency increases)
    p_lat = paired_sign_flip_pvalue([1.0] * 40, [1.5] * 40, higher_is_better=False)
    assert p_lat < 0.001


def test_bootstrap_intervals_and_cluster_behavior() -> None:
    vals = [1.0] * 80 + [0.0] * 20
    ci_pct = bootstrap_ci(vals, resamples=2000, seed=42, method="percentile")
    assert ci_pct.estimate == pytest.approx(0.80)
    assert 0.70 < ci_pct.ci_low < ci_pct.estimate < ci_pct.ci_high < 0.90

    ci_bca = bootstrap_ci(vals, resamples=2000, seed=42, method="bca")
    assert ci_bca.method == "bca"
    assert ci_bca.ci_low < ci_bca.estimate < ci_bca.ci_high

    # Degenerate zero-variance array falls back cleanly without crashing
    ci_const = bootstrap_ci([1.0] * 20, resamples=500, method="bca")
    assert ci_const.ci_low == 1.0 and ci_const.ci_high == 1.0

    # Clustered items yield wider or properly clustered CI
    clusters = [f"doc-{i // 5}" for i in range(100)]
    ci_cl = bootstrap_ci(vals, clusters=clusters, resamples=2000, seed=7)
    assert ci_cl.ci_low < ci_cl.estimate < ci_cl.ci_high

    # Paired bootstrap & ratio bootstrap
    p_ci = paired_bootstrap_ci([1.0] * 50, [0.9] * 50, resamples=1000)
    assert p_ci.estimate == pytest.approx(-0.1)

    r_ci = ratio_bootstrap_ci([0.5, 0.5, 1.0, 1.0] * 10, [1.0, 0.0, 1.0, 1.0] * 10, resamples=1000)
    assert r_ci.estimate == pytest.approx(1.0)

    k_ci = cohens_kappa_bootstrap_ci([1, 1, 0, 0] * 25, [1, 1, 0, 1] * 25, resamples=1000)
    assert 0.2 < k_ci.ci_low < k_ci.estimate < k_ci.ci_high < 0.9


def test_holm_bonferroni_and_mde_and_dz() -> None:
    # Step-down stopping: second p=0.03 > 0.025 stops rejection of third p=0.04
    res = holm_bonferroni([0.005, 0.03, 0.04], family_alpha=0.05)
    assert res[0] == (True, pytest.approx(0.05 / 3.0))
    assert res[1] == (False, pytest.approx(0.025))
    assert res[2] == (False, pytest.approx(0.05))

    mde_1ep = minimum_detectable_effect(n=300, discordance_rate=0.10, epochs=1)
    mde_3ep = minimum_detectable_effect(n=300, discordance_rate=0.10, epochs=3)
    assert mde_3ep < mde_1ep
    assert mde_3ep < 5.0

    assert cohens_dz([1.0] * 10, [1.0] * 10) is None
    dz = cohens_dz([1.0, 2.0, 3.0, 4.0], [2.0, 3.5, 4.0, 5.5])
    assert dz is not None and dz > 0.0
