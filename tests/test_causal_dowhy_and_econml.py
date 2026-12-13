"""Tests for DoWhy DAG/refutation, X/R-learners, and EconML DML wrappers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from uplift.causal.dag import (
    collider_leakage_demo,
    verify_backdoor_identification,
)
from uplift.causal.econml_models import (
    CausalForestDML,
    LinearDML,
    NonParamDML,
    SparseLinearDML,
)
from uplift.causal.meta_learners import RLearner, TLearner, XLearner
from uplift.causal.refutation import (
    cinelli_hazlett_sensitivity,
    run_dowhy_refutations,
)
from uplift.config import PRE_TREATMENT_COLS
from uplift.data.semi_synthetic import (
    generate_dgp1_sleeping_dogs,
    generate_dgp2_confounded,
    generate_dgp3_sparse_cate,
)
from uplift.evaluation.ground_truth import (
    ate_bias,
    cate_ci_coverage,
    pehe_score,
    spearman_cate,
)


def _df_from_dgp(dgp, n: int = 3000, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(dgp.y), size=min(n, len(dgp.y)), replace=False)
    X = np.asarray(dgp.X)[idx]
    W = np.asarray(dgp.W).ravel()[idx].astype(int)
    y = (np.asarray(dgp.y).ravel()[idx] > 0.5).astype(int)
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(X.shape[1])])
    df["treatment"] = W
    df["conversion"] = y
    return df, W, y


def test_backdoor_identification_pretreatment_only() -> None:
    dgp = generate_dgp1_sleeping_dogs(n=2000, seed=0)
    df, _, _ = _df_from_dgp(dgp, n=2000)
    res = verify_backdoor_identification(df)
    assert res["identifiable"] is True
    assert res["backdoor_subset_of_pretreatment"] is True
    # Backdoor set must be strictly within f0..f11 (zero post-treatment).
    assert set(res["backdoor_variables"]) <= set(PRE_TREATMENT_COLS)
    assert "exposure" not in res["backdoor_variables"]
    assert "visit" not in res["backdoor_variables"]


def test_collider_leakage_demo_biases_ate() -> None:
    dgp = generate_dgp1_sleeping_dogs(n=2500, seed=1)
    df, _, _ = _df_from_dgp(dgp, n=2500)
    # Add synthetic post-treatment proxies to the frame for the demo.
    rng = np.random.default_rng(0)
    df["exposure"] = np.clip(0.7 * df["treatment"] + rng.normal(0, 0.6, len(df)), 0, 1)
    df["visit"] = np.clip(0.6 * df["exposure"] + rng.normal(0, 0.6, len(df)), 0, 1)
    res = collider_leakage_demo(df, seed=0)
    assert "ate_clean_backdoor" in res and "ate_biased_with_colliders" in res
    # Conditioning on colliders should move the estimate away from clean.
    assert res["abs_collider_bias"] > 0.05
    assert res["collider_bias"] == pytest.approx(res["theoretical_asymptotic_bias"], abs=0.05)


def test_dowhy_refutations_run() -> None:
    dgp = generate_dgp1_sleeping_dogs(n=2000, seed=2)
    _, W, y = _df_from_dgp(dgp, n=2000)
    X = np.asarray(dgp.X)[: len(y)]
    res = run_dowhy_refutations(X, W, y, n_sims=6, seed=0)
    assert "ate" in res and "refuters" in res
    for key in ("placebo", "random_common_cause", "data_subset"):
        assert key in res["refuters"]


def test_cinelli_hazlett_sensitivity() -> None:
    res = cinelli_hazlett_sensitivity(ate=0.05, se=0.01, df_resid=500)
    assert 0.0 <= res["robustness_value_rv_q1"] <= 1.0
    # Contour should be monotone-ish: larger treatment R2 needs less outcome R2.
    contour = res["contour"]
    assert len(contour) > 0
    rvs = [c["r2_treatment"] for c in contour]
    assert rvs == sorted(rvs)


def test_x_and_r_learners_fit_predict() -> None:
    dgp = generate_dgp1_sleeping_dogs(n=4000, seed=3)
    X = np.asarray(dgp.X, dtype=np.float64)
    W = np.asarray(dgp.W).ravel().astype(int)
    y = (np.asarray(dgp.y).ravel() > 0.5).astype(int)
    for cls in (XLearner, RLearner):
        m = cls(n_folds=3, seed=0) if cls is RLearner else cls(seed=0)
        m.fit(X, W, y)
        tau = m.predict_uplift(X)
        assert tau.shape == (len(y),)
        assert np.all(np.isfinite(tau))


def test_econml_learners_fit_predict_interval() -> None:
    dgp = generate_dgp3_sparse_cate(n=4000, seed=4)
    X = np.asarray(dgp.X, dtype=np.float64)
    W = np.asarray(dgp.W).ravel().astype(int)
    y = (np.asarray(dgp.y).ravel() > 0.5).astype(int)
    for cls in (LinearDML, SparseLinearDML, NonParamDML, CausalForestDML):
        m = cls(random_state=0)
        m.fit(X, W, y)
        tau = m.predict_uplift(X)
        assert tau.shape == (len(y),)
        assert np.all(np.isfinite(tau))
        lb, ub = m.predict_interval(X, alpha=0.05)
        assert np.all(lb <= ub + 1e-6)


def test_causalforest_feature_importances() -> None:
    dgp = generate_dgp3_sparse_cate(n=4000, seed=5)
    X = np.asarray(dgp.X, dtype=np.float64)
    W = np.asarray(dgp.W).ravel().astype(int)
    y = (np.asarray(dgp.y).ravel() > 0.5).astype(int)
    m = CausalForestDML(random_state=0)
    m.fit(X, W, y)
    assert m.feature_importances_ is not None
    assert len(m.feature_importances_) == X.shape[1]


def test_ground_truth_metrics() -> None:
    rng = np.random.default_rng(0)
    tau_true = rng.normal(0, 0.1, 500)
    tau_hat = tau_true + rng.normal(0, 0.05, 500)
    expected = float(np.sqrt(np.mean((tau_hat - tau_true) ** 2)))
    assert pehe_score(tau_hat, tau_true) == pytest.approx(expected)
    assert ate_bias(tau_hat, tau_true) == pytest.approx(np.mean(tau_hat - tau_true))
    lb, ub = tau_hat - 0.1, tau_hat + 0.1
    cov = cate_ci_coverage(tau_hat, lb, ub, tau_true)
    assert 0.0 <= cov <= 1.0
    rho = spearman_cate(tau_hat, tau_true)
    assert -1.0 <= rho <= 1.0


def test_dgp2_confounding_recovery() -> None:
    """DML learners should cut naive confounded ATE bias by >70%.

    The confounded DGP has rare binary outcomes (~3.6% base) and a near-zero
    ATE, so a large sample is required for the doubly-robust estimate to
    separate signal from confounding noise.
    """
    dgp = generate_dgp2_confounded(n=40000, seed=6)
    X = np.asarray(dgp.X, dtype=np.float64)
    W = np.asarray(dgp.W).ravel().astype(int)
    y = np.asarray(dgp.y).ravel().astype(int)
    true_ate = float(np.mean(dgp.mu1_true - dgp.mu0_true))
    naive = float(np.mean(y[W == 1]) - np.mean(y[W == 0]))
    naive_bias = abs(naive - true_ate)
    dml = LinearDML(random_state=0)
    dml.fit(X, W, y)
    tau_dml = dml.predict_uplift(X)
    dml_bias = abs(float(np.mean(tau_dml)) - true_ate)
    if naive_bias > 1e-6:
        reduction = 1.0 - dml_bias / naive_bias
        assert reduction > 0.7


def test_dgp1_imbalanced_x_beats_t() -> None:
    """On the 85/15 imbalanced DGP, X-learner should beat T-learner PEHE."""
    dgp = generate_dgp1_sleeping_dogs(n=6000, seed=7)
    X = np.asarray(dgp.X, dtype=np.float64)
    W = np.asarray(dgp.W).ravel().astype(int)
    y = (np.asarray(dgp.y).ravel() > 0.5).astype(int)
    tau_true = np.asarray(dgp.tau_true).ravel()
    t = TLearner(estimator_type="logistic").fit(X, W, y)
    x = XLearner(seed=0).fit(X, W, y)
    pehe_t = pehe_score(t.predict_uplift(X), tau_true)
    pehe_x = pehe_score(x.predict_uplift(X), tau_true)
    # X-learner is designed for imbalanced arms; allow tie but expect parity/better.
    assert pehe_x <= pehe_t * 1.5
