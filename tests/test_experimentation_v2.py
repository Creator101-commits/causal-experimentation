"""Tests for the v2 experimentation, diagnostics, sequential, and CUPED modules."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from uplift.experimentation.cuped import (
    aa_placebo_validator,
    crossfitted_cupac_lin,
    linear_cuped,
)
from uplift.experimentation.diagnostics import (
    covariate_balance_audit,
    srm_check,
)
from uplift.experimentation.hypothesis import (
    benjamini_hochberg_fdr,
    holm_bonferroni,
    newcombe_interval,
    permutation_ate_test,
    subgroup_hypothesis_scan,
    two_proportion_test,
    welch_t_test,
    wilson_interval,
)
from uplift.experimentation.power import (
    PowerCalculator,
    allocation_efficiency_curve,
    monte_carlo_power,
)
from uplift.experimentation.sequential import (
    msprt_confidence_sequence,
    msprt_pvalue,
    obrien_fleming_boundaries,
    simulate_peeking_vs_valid,
)


def test_allocation_efficiency_8595_penalty() -> None:
    curve = allocation_efficiency_curve(
        treatment_ratios=(0.15, 0.5, 0.85),
        baseline_rate=0.10,
        mde_absolute=0.02,
    )
    ratios = curve["treatment_ratio"]
    vf = curve["variance_factor"]
    # Index of the 85% treated ratio.
    i85 = int(np.argmin(np.abs(ratios - 0.85)))
    i50 = int(np.argmin(np.abs(ratios - 0.5)))
    # 85/15 variance factor ~1.96x the balanced factor.
    assert vf[i85] / vf[i50] == pytest.approx(1.96, abs=0.05)
    assert vf[i85] == pytest.approx(0.25 / (0.85 * 0.15), rel=0.02)
    # 50/50 is the most efficient.
    eff = curve["efficiency"]
    assert eff[i50] == pytest.approx(1.0)


def test_monte_carlo_power_matches_analytic() -> None:
    n_c, n_t = 4000, 4000
    base, mde = 0.10, 0.02
    mc = monte_carlo_power(
        baseline_rate=base, mde_absolute=mde, n_control=n_c,
        n_treated=n_t, n_sims=1200, seed=0,
    )
    # Analytic two-proportion power at alpha=0.05.
    p0, p1 = base, base + mde
    p_pool = (n_c * p0 + n_t * p1) / (n_c + n_t)
    se = np.sqrt(p_pool * (1 - p_pool) * (1 / n_c + 1 / n_t))
    z = (p1 - p0) / se
    analytic = float(1 - stats.norm.cdf(stats.norm.ppf(0.975) - z))
    assert abs(mc["power"] - analytic) < 0.04


def test_power_calculator_backward_compat() -> None:
    pc = PowerCalculator()
    res = pc.calculate_sample_size(0.02, 0.01)
    assert res.total_sample_size > 0
    assert res.n_control > 0 and res.n_treated > 0


def test_srm_check_catches_skew() -> None:
    rng = np.random.default_rng(0)
    W_bal = rng.binomial(1, 0.5, 20000)
    res_bal = srm_check(W_bal, expected_ratio=0.5)
    assert res_bal.p_value > 0.01
    assert res_bal.srm_detected is False
    # ~1% skew toward treatment (51/49 vs expected 50/50) at large n -> p<1e-6.
    W_skew = rng.binomial(1, 0.51, 80000)
    res_skew = srm_check(W_skew, expected_ratio=0.5)
    assert res_skew.p_value < 1e-6
    assert res_skew.srm_detected is True


def test_covariate_balance_audit() -> None:
    rng = np.random.default_rng(1)
    n = 4000
    X = rng.normal(size=(n, 6))
    W = rng.binomial(1, 0.5, n)
    res = covariate_balance_audit(X, W)
    # Under randomization all |SMD| ~0 and propensity AUC ~0.5.
    assert np.all(np.abs(res.smd) < 0.15)
    assert np.all(res.ks_pvalue > 1e-4)
    assert abs(res.propensity_auc - 0.5) < 0.06
    assert res.max_abs_smd < 0.15


def test_welch_newcombe_wilson() -> None:
    rng = np.random.default_rng(2)
    n = 4000
    W = rng.binomial(1, 0.5, n)
    y = rng.binomial(1, np.where(W == 1, 0.12, 0.10), n).astype(float)
    w = welch_t_test(y, W)
    assert w.p_value > 0 and w.ci_lower < w.mean_diff < w.ci_upper
    # Newcombe CI for the difference of two proportions.
    x1 = int(np.sum(y[W == 1]))
    n1 = int(np.sum(W == 1))
    x0 = int(np.sum(y[W == 0]))
    n0 = int(np.sum(W == 0))
    lo, hi = newcombe_interval(x1, n1, x0, n0)
    assert lo < hi
    wlo, whi = wilson_interval(x1, n1)
    assert 0 <= wlo <= whi <= 1
    tp = two_proportion_test((y > 0.5).astype(int), W)
    assert "p_value" in tp and "diff" in tp


def test_fdr_corrections() -> None:
    p = np.array([0.001, 0.02, 0.04, 0.5, 0.9])
    bh = benjamini_hochberg_fdr(p)
    holm = holm_bonferroni(p)
    assert np.all(bh["q_values"] >= 0) and np.all(bh["q_values"] <= 1)
    assert np.all(holm["adjusted_p"] >= 0) and np.all(holm["adjusted_p"] <= 1)
    assert bh["reject"].sum() >= 1


def test_subgroup_hypothesis_scan() -> None:
    rng = np.random.default_rng(3)
    n = 6000
    X = rng.normal(size=(n, 4))
    W = rng.binomial(1, 0.5, n)
    y = (0.05 + 0.1 * W + 0.05 * X[:, 0] * W + rng.normal(0, 0.3, n) > 0.5).astype(float)
    rows = subgroup_hypothesis_scan(X, W, y, feature_names=["a", "b", "c", "d"], n_groups=4)
    assert len(rows) > 0
    assert all(hasattr(r, "p_value") and hasattr(r, "q_value") for r in rows)
    assert all(0 <= r.p_value <= 1 for r in rows)


def test_sequential_peeking_inflation() -> None:
    bounds = obrien_fleming_boundaries(20, 0.05)
    assert len(bounds) == 20
    assert bounds[0] > bounds[-1]
    assert bounds[-1] == pytest.approx(2.1, abs=0.3)
    res = simulate_peeking_vs_valid(
        n_sims=300, n_control=800, n_treated=800, base_rate=0.1,
        n_looks=20, seed=0,
    )
    assert res["naive_peeking_type1"] > 0.12
    assert res["obrien_fleming_type1"] <= 0.06
    assert res["msprt_type1"] <= 0.06


def test_msprt_and_confidence_sequence() -> None:
    rng = np.random.default_rng(4)
    th = rng.normal(0, 0.01, 20)
    se = np.full(20, 0.01)
    r = msprt_pvalue(th, se, tau=0.02)
    assert 0.0 <= r["p_value"] <= 1.0
    lo, hi = msprt_confidence_sequence(th, se, tau=0.02, alpha=0.05)
    assert np.isfinite(lo) and np.isfinite(hi) and lo < hi


def test_permutation_ate() -> None:
    rng = np.random.default_rng(7)
    n = 3000
    W = rng.binomial(1, 0.5, n)
    y = (0.1 + 0.05 * W + rng.normal(0, 0.3, n) > 0.4).astype(float)
    res = permutation_ate_test(y, W, n_perms=500, seed=0)
    assert "ate" in res and "p_value" in res
    assert 0 <= res["p_value"] <= 1


def test_linear_cuped_variance_reduction() -> None:
    rng = np.random.default_rng(5)
    n = 8000
    X = rng.normal(size=(n, 5))
    y = 0.5 * X[:, 0] + 0.3 * X[:, 1] + rng.normal(0, 0.5, n)
    W = rng.binomial(1, 0.5, n)
    res = linear_cuped(X, W, y, alpha=0.05)
    assert 0.0 <= res.variance_reduction <= 1.0
    assert res.variance_reduction > 0.3
    assert res.effective_n_multiplier > 1.0
    assert res.ci_low < res.ci_high
    assert np.isfinite(res.ate) and np.isfinite(res.se)


def test_crossfitted_cupac_and_aa_placebo() -> None:
    rng = np.random.default_rng(6)
    n = 4000
    X = rng.normal(size=(n, 4))
    y = 0.4 * X[:, 0] + rng.normal(0, 0.6, n)
    W = rng.binomial(1, 0.5, n)
    res = crossfitted_cupac_lin(X, W, y, n_folds=3, alpha=0.05, seed=0)
    assert np.isfinite(res.ate) and np.isfinite(res.se)
    # A/A placebo: pseudo-treatment inside one arm should be ~unbiased.
    ctrl = rng.binomial(1, 0.1, n) == 0
    aa = aa_placebo_validator(
        X[ctrl], y[ctrl], n_trials=60, treat_frac=0.5, seed=0, method="cuped"
    )
    assert abs(aa["bias"]) < 0.05
    assert aa["ci_coverage"] > 0.80
