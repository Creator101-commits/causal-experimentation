"""Controlled synthetic causal inference laboratory.

Provides a self-contained Structural Causal Model (SCM) with known
ground-truth heterogeneous treatment effects ``tau(X)``, known
observational confounding ``e(X)``, and a genuine collider
``W -> C <- (U, Y)`` to rigorously evaluate:

1. Identification & estimator bias: RCT vs naive observational vs
   IPW / AIPW / LinearDML / CausalForestDML vs collider conditioning.
2. Empirical statistical power curves across sample sizes and MDEs
   (unadjusted vs CUPED vs analytic) and empirical 95% CI coverage
   over repeated Monte Carlo replications (default 200).
3. Held-out policy value and exact oracle regret across treatment
   policies (treat-none, treat-all, outcome-only, S/T/X/DR,
   CausalForestDML, and cost-sensitive DRPolicyTree) as a function
   of treatment cost.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import statsmodels.api as sm
from scipy import stats
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from uplift.causal.econml_models import CausalForestDML, LinearDML
from uplift.causal.meta_learners import XLearner
from uplift.causal.policy import (
    aipw_policy_value_with_se,
    crossfit_dr_scores,
    exact_policy_regret,
    fit_cost_sensitive_dr_policy_tree,
)
from uplift.experimentation.cuped import linear_cuped
from uplift.models.base import fit_binary_model, positive_probability
from uplift.models.baselines import OutcomeOnlyLearner
from uplift.models.doubly_robust import DoublyRobustLearner
from uplift.models.s_learner import SLearner
from uplift.models.t_learner import TLearner

N_LAB_FEATURES = 6


@dataclass(frozen=True)
class SyntheticCausalLabData:
    """Paired RCT and confounded observational draws from one known SCM."""

    X: np.ndarray
    U: np.ndarray
    tau_true: np.ndarray
    mu0_true: np.ndarray
    mu1_true: np.ndarray
    propensity_obs: np.ndarray
    W_rct: np.ndarray
    y_rct: np.ndarray
    collider_rct: np.ndarray
    W_obs: np.ndarray
    y_obs: np.ndarray
    collider_obs: np.ndarray


def _scm_structural_functions(
    X: np.ndarray,
    U: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(mu0, mu1, tau, propensity_obs)`` from the lab SCM.

    Notice ``X[:, 0]`` enters ``mu0`` negatively while entering ``tau``
    positively, so baseline-risk targeting (``outcome_only``) is
    provably misaligned with true treatment uplift.
    """
    logit_mu0 = (
        -0.9
        - 0.85 * X[:, 0]
        + 0.75 * X[:, 1]
        + 0.65 * X[:, 2]
        + 0.45 * X[:, 3]
        + 0.25 * X[:, 4]
        + 0.75 * U
    )
    mu0 = np.clip(expit(logit_mu0), 0.03, 0.75)

    # Heterogeneous CATE with persuadables (+0.04..+0.14) and sleeping dogs (-0.11..-0.02).
    tau = (
        0.09 * np.tanh(X[:, 0])
        + 0.07 * (X[:, 1] > 0.2).astype(np.float64)
        - 0.06 * (X[:, 2] < -0.3).astype(np.float64)
        + 0.03 * (X[:, 0] * X[:, 1]) / (1.0 + np.abs(X[:, 0] * X[:, 1]))
    )
    mu1 = np.clip(mu0 + tau, 0.005, 0.99)
    # Use the exact realized tau = mu1 - mu0 after probability clipping.
    tau_realized = mu1 - mu0

    # Observational propensity shares drivers (X0, X1, X2, X3) with mu0 -> strong confounding.
    logit_e = 0.85 * X[:, 0] - 0.95 * X[:, 1] - 0.80 * X[:, 2] + 0.50 * X[:, 3]
    e_obs = np.clip(expit(logit_e), 0.12, 0.88)
    return (
        np.asarray(mu0, dtype=np.float64),
        np.asarray(mu1, dtype=np.float64),
        np.asarray(tau_realized, dtype=np.float64),
        np.asarray(e_obs, dtype=np.float64),
    )


def generate_synthetic_causal_lab_data(
    n: int = 8_000,
    seed: int = 42,
) -> SyntheticCausalLabData:
    """Generate paired RCT and confounded observational datasets from the SCM.

    Includes a genuine collider ``C = 1.2 * W + 1.0 * U + 1.4 * Y + eps``
    with arrows from both treatment ``W`` and outcome/unobserved cause ``(U, Y)``.
    """
    rng = np.random.default_rng(seed)
    X = rng.normal(0.0, 1.0, size=(n, N_LAB_FEATURES))
    U = rng.normal(0.0, 1.0, size=n)
    mu0, mu1, tau, e_obs = _scm_structural_functions(X, U)

    W_rct = rng.binomial(1, 0.5, size=n).astype(np.int64)
    p_rct = np.where(W_rct == 1, mu1, mu0)
    y_rct = rng.binomial(1, p_rct).astype(np.int64)
    collider_rct = (
        1.2 * W_rct.astype(np.float64)
        + 1.0 * U
        + 1.4 * y_rct.astype(np.float64)
        + rng.normal(0.0, 0.4, size=n)
    )

    W_obs = rng.binomial(1, e_obs).astype(np.int64)
    p_obs = np.where(W_obs == 1, mu1, mu0)
    y_obs = rng.binomial(1, p_obs).astype(np.int64)
    collider_obs = (
        1.2 * W_obs.astype(np.float64)
        + 1.0 * U
        + 1.4 * y_obs.astype(np.float64)
        + rng.normal(0.0, 0.4, size=n)
    )

    return SyntheticCausalLabData(
        X=X,
        U=U,
        tau_true=tau,
        mu0_true=mu0,
        mu1_true=mu1,
        propensity_obs=e_obs,
        W_rct=W_rct,
        y_rct=y_rct,
        collider_rct=collider_rct,
        W_obs=W_obs,
        y_obs=y_obs,
        collider_obs=collider_obs,
    )


def _diff_in_means_summary(y: np.ndarray, W: np.ndarray) -> tuple[float, float]:
    y0 = y[W == 0].astype(np.float64)
    y1 = y[W == 1].astype(np.float64)
    ate = float(np.mean(y1) - np.mean(y0))
    se = float(np.sqrt(np.var(y1, ddof=1) / len(y1) + np.var(y0, ddof=1) / len(y0)))
    return ate, se


def _crossfit_ipw_and_aipw(
    X: np.ndarray,
    W: np.ndarray,
    y: np.ndarray,
    n_splits: int = 3,
    seed: int = 0,
    fast_linear: bool = False,
) -> tuple[dict[str, float], dict[str, float]]:
    """Cross-fitted Hajek IPW and AIPW ATE estimates with influence-function SEs."""
    n = len(y)
    yf = y.astype(np.float64)
    Wf = W.astype(np.float64)
    mu0_oof = np.zeros(n, dtype=np.float64)
    mu1_oof = np.zeros(n, dtype=np.float64)
    e_oof = np.zeros(n, dtype=np.float64)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fold, (tr_idx, va_idx) in enumerate(skf.split(X, W)):
        e_clf = LogisticRegression(max_iter=500, random_state=seed + fold)
        e_clf.fit(X[tr_idx], W[tr_idx])
        e_oof[va_idx] = e_clf.predict_proba(X[va_idx])[:, 1]

        c_mask = W[tr_idx] == 0
        t_mask = W[tr_idx] == 1
        if fast_linear:
            m0 = fit_binary_model(
                LogisticRegression(max_iter=500, random_state=seed + fold),
                X[tr_idx][c_mask],
                y[tr_idx][c_mask],
            )
            m1 = fit_binary_model(
                LogisticRegression(max_iter=500, random_state=seed + 100 + fold),
                X[tr_idx][t_mask],
                y[tr_idx][t_mask],
            )
        else:
            m0 = fit_binary_model(
                HistGradientBoostingClassifier(max_iter=80, random_state=seed + fold),
                X[tr_idx][c_mask],
                y[tr_idx][c_mask],
            )
            m1 = fit_binary_model(
                HistGradientBoostingClassifier(max_iter=80, random_state=seed + 100 + fold),
                X[tr_idx][t_mask],
                y[tr_idx][t_mask],
            )
        mu0_oof[va_idx] = positive_probability(m0, X[va_idx])
        mu1_oof[va_idx] = positive_probability(m1, X[va_idx])

    e_clip = np.clip(e_oof, 0.05, 0.95)
    # Hajek (self-normalized) IPW estimator + influence-function SE.
    w1 = Wf / e_clip
    w0 = (1.0 - Wf) / (1.0 - e_clip)
    mu1_ipw = float(np.sum(w1 * yf) / np.sum(w1))
    mu0_ipw = float(np.sum(w0 * yf) / np.sum(w0))
    ate_ipw = mu1_ipw - mu0_ipw
    psi_ipw = w1 * (yf - mu1_ipw) / np.mean(w1) - w0 * (yf - mu0_ipw) / np.mean(w0)
    se_ipw = float(np.std(psi_ipw, ddof=1) / np.sqrt(n))

    # AIPW doubly robust estimator + influence-function SE.
    psi_aipw = (
        (mu1_oof - mu0_oof)
        + Wf * (yf - mu1_oof) / e_clip
        - (1.0 - Wf) * (yf - mu0_oof) / (1.0 - e_clip)
    )
    ate_aipw = float(np.mean(psi_aipw))
    se_aipw = float(np.std(psi_aipw, ddof=1) / np.sqrt(n))
    return (
        {"ate": ate_ipw, "se": se_ipw},
        {"ate": ate_aipw, "se": se_aipw},
    )


def _entry(ate: float, se: float, true_ate: float) -> dict[str, float | bool]:
    z = 1.959964
    ci_low = ate - z * se
    ci_high = ate + z * se
    return {
        "ate": float(ate),
        "se": float(se),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "bias": float(ate - true_ate),
        "abs_bias": float(abs(ate - true_ate)),
        "covers_truth": bool(ci_low <= true_ate <= ci_high),
    }


def compare_causal_estimators(
    n: int = 8_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare RCT, naive observational, IPW, AIPW, DML, CausalForest, and collider bias."""
    data = generate_synthetic_causal_lab_data(n=n, seed=seed)
    true_ate = float(np.mean(data.tau_true))

    # 1. RCT unbiased benchmark.
    ate_rct, se_rct = _diff_in_means_summary(data.y_rct, data.W_rct)

    # 2. Naive observational (confounded).
    ate_naive, se_naive = _diff_in_means_summary(data.y_obs, data.W_obs)

    # 3. Cross-fitted IPW and AIPW on observational data.
    ipw_res, aipw_res = _crossfit_ipw_and_aipw(data.X, data.W_obs, data.y_obs, seed=seed)

    # 4. LinearDML and CausalForestDML on observational data (70/30 held-out PEHE).
    cut = int(0.7 * n)
    X_tr, X_te = data.X[:cut], data.X[cut:]
    W_tr, y_tr = data.W_obs[:cut], data.y_obs[:cut]
    tau_te_true = data.tau_true[cut:]

    ldml = LinearDML(random_state=seed).fit(X_tr, W_tr, y_tr)
    tau_ldml = ldml.predict_uplift(X_te)
    lb_l, ub_l = ldml.predict_interval(X_te, alpha=0.05)
    ate_ldml = float(np.mean(tau_ldml))
    se_ldml = float(np.mean(ub_l - lb_l) / (2.0 * 1.959964 * np.sqrt(len(X_te) / 20.0)))
    # Use EconML's ate_inference when available for exact ATE SE.
    try:
        ate_inf = ldml.model_.ate_inference(X_te.astype(np.float32))
        ate_ldml = float(ate_inf.mean_point)
        se_ldml = float(ate_inf.stderr_mean)
    except Exception:
        pass
    ldml_entry: dict[str, Any] = _entry(ate_ldml, se_ldml, true_ate)
    ldml_entry["pehe_heldout"] = float(np.sqrt(np.mean((tau_ldml - tau_te_true) ** 2)))

    cf = CausalForestDML(random_state=seed, large=False).fit(X_tr, W_tr, y_tr)
    tau_cf = cf.predict_uplift(X_te)
    lb_cf, ub_cf = cf.predict_interval(X_te, alpha=0.05)
    ate_cf = float(np.mean(tau_cf))
    se_cf = float(np.std(tau_cf, ddof=1) / np.sqrt(len(tau_cf)))
    try:
        cf_inf = cf.model_.ate_inference(X_te.astype(np.float32))
        ate_cf = float(cf_inf.mean_point)
        se_cf = float(cf_inf.stderr_mean)
    except Exception:
        pass
    cf_entry: dict[str, Any] = _entry(ate_cf, se_cf, true_ate)
    cf_entry["pehe_heldout"] = float(np.sqrt(np.mean((tau_cf - tau_te_true) ** 2)))
    cf_entry["cate_ci_coverage_heldout"] = float(
        np.mean((tau_te_true >= lb_cf) & (tau_te_true <= ub_cf))
    )

    # 5. Conditioning on the true collider C = 1.2*W + 1.0*U + 1.4*Y + eps.
    des_rct_col = np.column_stack(
        [np.ones(n), data.W_rct.astype(np.float64), data.collider_rct]
    )
    fit_rct_col = sm.OLS(data.y_rct.astype(np.float64), des_rct_col).fit()
    ate_rct_col = float(fit_rct_col.params[1])
    se_rct_col = float(fit_rct_col.bse[1])

    des_obs_col = np.column_stack(
        [np.ones(n), data.W_obs.astype(np.float64), data.X, data.collider_obs]
    )
    fit_obs_col = sm.OLS(data.y_obs.astype(np.float64), des_obs_col).fit()
    ate_obs_col = float(fit_obs_col.params[1])
    se_obs_col = float(fit_obs_col.bse[1])

    estimators: dict[str, Any] = {
        "rct_diff_in_means": _entry(ate_rct, se_rct, true_ate),
        "obs_naive": _entry(ate_naive, se_naive, true_ate),
        "obs_ipw": _entry(ipw_res["ate"], ipw_res["se"], true_ate),
        "obs_aipw": _entry(aipw_res["ate"], aipw_res["se"], true_ate),
        "obs_linear_dml": ldml_entry,
        "obs_causal_forest_dml": cf_entry,
        "rct_collider_biased": _entry(ate_rct_col, se_rct_col, true_ate),
        "obs_collider_biased": _entry(ate_obs_col, se_obs_col, true_ate),
    }

    naive_abs = abs(ate_naive - true_ate)
    for key in ("obs_ipw", "obs_aipw", "obs_linear_dml", "obs_causal_forest_dml"):
        est_abs = float(estimators[key]["abs_bias"])
        estimators[key]["bias_reduction_vs_naive"] = (
            float(1.0 - est_abs / naive_abs) if naive_abs > 1e-9 else 0.0
        )

    return {
        "n": int(n),
        "seed": int(seed),
        "true_ate": true_ate,
        "estimators": estimators,
    }


def monte_carlo_power_and_coverage(
    n_reps: int = 200,
    n_coverage: int = 1_500,
    n_grid: tuple[int, ...] = (400, 800, 1_600, 3_200),
    mde_grid: tuple[float, ...] = (0.015, 0.03, 0.05),
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """Empirical power curves (unadjusted vs CUPED vs analytic) and 95% CI coverage."""
    rng = np.random.default_rng(seed)
    z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))

    # --- A. Empirical power curves across (n, mde) ---
    power_rows: list[dict[str, float | int]] = []
    base_rate = 0.20
    for mde in mde_grid:
        for n_tot in n_grid:
            rej_raw = 0
            rej_cuped = 0
            n_half = n_tot // 2
            for _ in range(n_reps):
                # Continuous pre-treatment prognostic covariate X0 with R^2 ~ 0.35.
                X = rng.normal(0.0, 1.0, size=(n_tot, 3))
                W = np.zeros(n_tot, dtype=np.int64)
                W[:n_half] = 1
                rng.shuffle(W)
                p0 = np.clip(expit(-1.55 + 1.15 * X[:, 0] + 0.55 * X[:, 1]), 0.01, 0.90)
                p1 = np.clip(p0 + mde, 0.01, 0.99)
                y = rng.binomial(1, np.where(W == 1, p1, p0)).astype(np.float64)

                ate_r, se_r = _diff_in_means_summary(y, W)
                if se_r > 0 and abs(ate_r / se_r) >= z_crit:
                    rej_raw += 1

                cup = linear_cuped(X, W, y, alpha=alpha)
                if cup.se > 0 and abs(cup.ate / cup.se) >= z_crit:
                    rej_cuped += 1

            # Analytic two-proportion power for reference at marginal baseline rate.
            p0_m = base_rate
            p1_m = base_rate + mde
            se_an = float(
                np.sqrt((p0_m * (1.0 - p0_m) + p1_m * (1.0 - p1_m)) / max(n_half, 1))
            )
            analytic_pwr = float(1.0 - stats.norm.cdf(z_crit - mde / max(se_an, 1e-12)))
            power_rows.append(
                {
                    "n": int(n_tot),
                    "mde": float(mde),
                    "power_unadjusted": float(rej_raw / n_reps),
                    "power_cuped": float(rej_cuped / n_reps),
                    "power_analytic_unadjusted": analytic_pwr,
                }
            )

    # --- B. Empirical 95% CI coverage over n_reps independent draws ---
    # Compute true population ATE accurately on a large Monte Carlo reference sample.
    ref_data = generate_synthetic_causal_lab_data(n=60_000, seed=seed + 999)
    pop_true_ate = float(np.mean(ref_data.tau_true))

    method_names = (
        "rct_unadjusted",
        "rct_cuped",
        "obs_naive",
        "obs_aipw",
        "rct_collider_biased",
    )
    covered: dict[str, int] = {m: 0 for m in method_names}
    biases: dict[str, list[float]] = {m: [] for m in method_names}
    widths: dict[str, list[float]] = {m: [] for m in method_names}

    for rep in range(n_reps):
        d = generate_synthetic_causal_lab_data(n=n_coverage, seed=seed + 10_000 + rep)

        # 1. RCT unadjusted
        ate_r, se_r = _diff_in_means_summary(d.y_rct, d.W_rct)
        lo_r, hi_r = ate_r - z_crit * se_r, ate_r + z_crit * se_r
        covered["rct_unadjusted"] += int(lo_r <= pop_true_ate <= hi_r)
        biases["rct_unadjusted"].append(ate_r - pop_true_ate)
        widths["rct_unadjusted"].append(hi_r - lo_r)

        # 2. RCT CUPED
        cup = linear_cuped(d.X, d.W_rct, d.y_rct.astype(np.float64), alpha=alpha)
        covered["rct_cuped"] += int(cup.ci_low <= pop_true_ate <= cup.ci_high)
        biases["rct_cuped"].append(cup.ate - pop_true_ate)
        widths["rct_cuped"].append(cup.ci_high - cup.ci_low)

        # 3. Observational naive
        ate_n, se_n = _diff_in_means_summary(d.y_obs, d.W_obs)
        lo_n, hi_n = ate_n - z_crit * se_n, ate_n + z_crit * se_n
        covered["obs_naive"] += int(lo_n <= pop_true_ate <= hi_n)
        biases["obs_naive"].append(ate_n - pop_true_ate)
        widths["obs_naive"].append(hi_n - lo_n)

        # 4. Observational cross-fitted AIPW (fast linear/logistic nuisances)
        _, aipw = _crossfit_ipw_and_aipw(
            d.X, d.W_obs, d.y_obs, n_splits=2, seed=seed + rep, fast_linear=True
        )
        lo_a = aipw["ate"] - z_crit * aipw["se"]
        hi_a = aipw["ate"] + z_crit * aipw["se"]
        covered["obs_aipw"] += int(lo_a <= pop_true_ate <= hi_a)
        biases["obs_aipw"].append(aipw["ate"] - pop_true_ate)
        widths["obs_aipw"].append(hi_a - lo_a)

        # 5. RCT conditioned on true collider
        des_c = np.column_stack(
            [np.ones(n_coverage), d.W_rct.astype(np.float64), d.collider_rct]
        )
        fit_c = sm.OLS(d.y_rct.astype(np.float64), des_c).fit()
        ate_c, se_c = float(fit_c.params[1]), float(fit_c.bse[1])
        lo_c, hi_c = ate_c - z_crit * se_c, ate_c + z_crit * se_c
        covered["rct_collider_biased"] += int(lo_c <= pop_true_ate <= hi_c)
        biases["rct_collider_biased"].append(ate_c - pop_true_ate)
        widths["rct_collider_biased"].append(hi_c - lo_c)

    coverage_summary: dict[str, dict[str, float]] = {}
    for m in method_names:
        coverage_summary[m] = {
            "empirical_coverage": float(covered[m] / n_reps),
            "nominal_coverage": float(1.0 - alpha),
            "mean_bias": float(np.mean(biases[m])),
            "rmse": float(np.sqrt(np.mean(np.square(biases[m])))),
            "mean_ci_width": float(np.mean(widths[m])),
        }

    return {
        "n_reps": int(n_reps),
        "n_coverage": int(n_coverage),
        "alpha": float(alpha),
        "population_true_ate": pop_true_ate,
        "power_curves": power_rows,
        "ci_coverage": coverage_summary,
    }


def evaluate_policy_regret_curve(
    n_train: int = 6_000,
    n_test: int = 3_000,
    cost_ratios: tuple[float, ...] = (0.0, 0.01, 0.02, 0.04, 0.06, 0.08),
    seed: int = 42,
) -> dict[str, Any]:
    """Held-out policy value & exact oracle regret across learners as a function of cost."""
    tr = generate_synthetic_causal_lab_data(n=n_train, seed=seed)
    te = generate_synthetic_causal_lab_data(n=n_test, seed=seed + 500)

    X_tr, W_tr, y_tr = tr.X, tr.W_rct, tr.y_rct
    X_te, W_te, y_te = te.X, te.W_rct, te.y_rct
    tau_te_true = te.tau_true

    # Fit all competing causal & non-causal learners strictly on train.
    learners: dict[str, Any] = {
        "outcome_only": OutcomeOnlyLearner().fit(X_tr, W_tr, y_tr),
        "s_learner": SLearner(estimator_type="gradient_boosting", random_state=seed).fit(
            X_tr, W_tr, y_tr
        ),
        "t_learner": TLearner(estimator_type="gradient_boosting", random_state=seed).fit(
            X_tr, W_tr, y_tr
        ),
        "x_learner": XLearner(seed=seed).fit(X_tr, W_tr, y_tr),
        "dr_learner": DoublyRobustLearner(
            known_propensity=0.5, random_state=seed, outcome_estimator="logistic"
        ).fit(X_tr, W_tr, y_tr),
        "causal_forest_dml": CausalForestDML(random_state=seed, large=False).fit(
            X_tr, W_tr, y_tr
        ),
    }

    # Pre-compute held-out uplift predictions and cross-fitted training DR scores.
    tau_preds: dict[str, np.ndarray] = {
        name: np.asarray(model.predict_uplift(X_te), dtype=np.float64).ravel()
        for name, model in learners.items()
    }
    gamma_tr = crossfit_dr_scores(X_tr, W_tr, y_tr, propensity=0.5, n_splits=3, seed=seed)
    X_te32 = X_te.astype(np.float32)

    rows: list[dict[str, Any]] = []
    for cr in cost_ratios:
        cr_f = float(cr)
        oracle_act = (tau_te_true > cr_f).astype(np.float64)
        policy_actions: dict[str, np.ndarray] = {
            "oracle": oracle_act,
            "treat_none": np.zeros(n_test, dtype=np.float64),
            "treat_all": np.ones(n_test, dtype=np.float64),
        }
        # Outcome-only ranks by predicted conversion probability; match treated fraction
        # to the positive-cost threshold (or treat top fraction with P(Y=1|X) > median)
        # AND evaluate direct threshold tau_hat > cr for every uplift learner.
        oo_scores = tau_preds["outcome_only"]
        # Outcome-only treats the top-k highest baseline-risk users matching oracle volume
        # (fair budget-matched comparison showing why risk != uplift!).
        k_oracle = int(round(float(np.mean(oracle_act)) * n_test))
        oo_act = np.zeros(n_test, dtype=np.float64)
        if k_oracle > 0:
            oo_act[np.argsort(-oo_scores)[:k_oracle]] = 1.0
        policy_actions["outcome_only"] = oo_act

        for name in ("s_learner", "t_learner", "x_learner", "dr_learner", "causal_forest_dml"):
            policy_actions[name] = (tau_preds[name] > cr_f).astype(np.float64)

        # Cost-sensitive DRPolicyTree fitted specifically for this cost_ratio.
        tree = fit_cost_sensitive_dr_policy_tree(
            X_tr,
            gamma_tr,
            cost_ratio=cr_f,
            max_depth=3,
            min_samples_leaf=max(25, n_train // 80),
            random_state=seed,
        )
        policy_actions["dr_policy_tree"] = (
            np.asarray(tree.predict(X_te32)).ravel().astype(np.float64)
        )

        for pname, act in policy_actions.items():
            reg = exact_policy_regret(tau_te_true, act, cost_ratio=cr_f)
            aipw = aipw_policy_value_with_se(
                y_te, W_te, act, te.mu0_true, te.mu1_true, 0.5, treatment_cost=cr_f
            )
            rows.append(
                {
                    "policy": pname,
                    "cost_ratio": cr_f,
                    "regret": float(reg["regret"]),
                    "oracle_value": float(reg["oracle_value"]),
                    "true_net_uplift_value": float(reg["policy_value"]),
                    "aipw_policy_value": float(aipw["policy_value"]),
                    "aipw_se": float(aipw["se"]),
                    "treated_frac": float(reg["treated_frac"]),
                }
            )

    return {
        "n_train": int(n_train),
        "n_test": int(n_test),
        "cost_ratios": [float(c) for c in cost_ratios],
        "policies": [
            "oracle",
            "treat_none",
            "treat_all",
            "outcome_only",
            "s_learner",
            "t_learner",
            "x_learner",
            "dr_learner",
            "causal_forest_dml",
            "dr_policy_tree",
        ],
        "rows": rows,
    }


def run_synthetic_causal_lab(
    *,
    smoke: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Run all three pillars of the controlled synthetic causal inference laboratory."""
    if smoke:
        est = compare_causal_estimators(n=3_000, seed=seed)
        mc = monte_carlo_power_and_coverage(
            n_reps=40,
            n_coverage=800,
            n_grid=(400, 1_200),
            mde_grid=(0.02, 0.05),
            seed=seed,
        )
        pol = evaluate_policy_regret_curve(
            n_train=2_500,
            n_test=1_200,
            cost_ratios=(0.0, 0.02, 0.05, 0.08),
            seed=seed,
        )
    else:
        est = compare_causal_estimators(n=10_000, seed=seed)
        mc = monte_carlo_power_and_coverage(
            n_reps=200,
            n_coverage=1_500,
            n_grid=(400, 800, 1_600, 3_200),
            mde_grid=(0.015, 0.03, 0.05),
            seed=seed,
        )
        pol = evaluate_policy_regret_curve(
            n_train=6_000,
            n_test=3_000,
            cost_ratios=(0.0, 0.01, 0.02, 0.04, 0.06, 0.08),
            seed=seed,
        )

    return {
        "seed": int(seed),
        "smoke": bool(smoke),
        "estimator_comparison": est,
        "power_and_coverage": mc,
        "policy_regret": pol,
    }
