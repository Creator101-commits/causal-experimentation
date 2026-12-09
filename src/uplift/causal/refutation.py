"""DoWhy refutation tests and exact Cinelli-Hazlett (2020) sensitivity analysis."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from uplift.causal.dag import OUTCOME, TREATMENT, build_causal_model


def _to_df(
    X: np.ndarray | pd.DataFrame,
    treatment: np.ndarray | pd.Series,
    y: np.ndarray | pd.Series,
) -> pd.DataFrame:
    X_arr = np.asarray(X, dtype=np.float64)
    W_arr = np.asarray(treatment).ravel().astype(np.int64)
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    cols = [f"f{i}" for i in range(X_arr.shape[1])]
    df = pd.DataFrame(X_arr, columns=cols)
    df[TREATMENT] = W_arr
    df[OUTCOME] = y_arr
    return df


def ols_backdoor_summary(
    X: np.ndarray | pd.DataFrame,
    treatment: np.ndarray | pd.Series,
    y: np.ndarray | pd.Series,
) -> dict[str, float | int]:
    """Backdoor-adjusted OLS estimate, SE, t-stat, and residual df.

    Uses normal-equation QR / OLS on ``[1, W, X]`` so it scales cleanly
    to millions of rows for Cinelli-Hazlett sensitivity inputs.
    """
    X_arr = np.asarray(X, dtype=np.float64)
    W_arr = np.asarray(treatment, dtype=np.float64).ravel()
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    n, p = X_arr.shape
    design = np.column_stack([np.ones(n, dtype=np.float64), W_arr, X_arr])
    fit = sm.OLS(y_arr, design).fit()
    ate = float(fit.params[1])
    se = float(fit.bse[1])
    df_resid = int(fit.df_resid)
    t_stat = ate / se if se > 0 else 0.0
    p_val = float(fit.pvalues[1])
    return {
        "n_rows": int(n),
        "n_covariates": int(p),
        "ate": ate,
        "se": se,
        "t_stat": float(t_stat),
        "p_value": p_val,
        "df_resid": df_resid,
    }


def run_dowhy_refutations(
    X: np.ndarray | pd.DataFrame,
    treatment: np.ndarray | pd.Series,
    y: np.ndarray | pd.Series,
    n_sims: int = 20,
    seed: int = 42,
) -> dict[str, object]:
    """Run placebo, random-common-cause, and data-subset refuters.

    Each refuter perturbs the data and re-estimates the ATE; a robust
    causal estimate stays near the original while refuted estimates
    drift. Returns the original estimate, its OLS SE/t-stat/df, and
    per-refuter summaries.
    """
    df = _to_df(X, treatment, y)
    ols_stats = ols_backdoor_summary(X, treatment, y)
    model = build_causal_model(df)
    estimand = model.identify_effect(proceed_when_unidentifiable=False)
    estimate = model.estimate_effect(estimand, method_name="backdoor.linear_regression")
    ate = float(estimate.value)

    refuters: dict[str, object] = {}
    placebo = model.refute_estimate(
        estimand,
        estimate,
        method_name="placebo_treatment_refuter",
        placebo_type="permute",
        num_simulations=n_sims,
    )
    refuters["placebo"] = {
        "estimated_effect": float(placebo.estimated_effect),
        "new_effect": float(placebo.new_effect),
        "p_value": float(placebo.refutation_result["p_value"]),
    }
    rcc = model.refute_estimate(
        estimand, estimate, method_name="random_common_cause", num_simulations=n_sims
    )
    refuters["random_common_cause"] = {
        "estimated_effect": float(rcc.estimated_effect),
        "new_effect": float(getattr(rcc, "new_effect", float("nan"))),
        "p_value": float(rcc.refutation_result.get("p_value", float("nan"))),
    }
    subset = model.refute_estimate(
        estimand,
        estimate,
        method_name="data_subset_refuter",
        subset_fraction=0.8,
        num_simulations=n_sims,
    )
    refuters["data_subset"] = {
        "estimated_effect": float(subset.estimated_effect),
        "new_effect": float(getattr(subset, "new_effect", float("nan"))),
        "p_value": float(subset.refutation_result.get("p_value", float("nan"))),
    }
    return {
        "n_rows": int(ols_stats["n_rows"]),
        "ate": ate,
        "se": float(ols_stats["se"]),
        "t_stat": float(ols_stats["t_stat"]),
        "p_value": float(ols_stats["p_value"]),
        "df_resid": int(ols_stats["df_resid"]),
        "refuters": refuters,
        "seed": seed,
        "n_sims": n_sims,
    }


def cinelli_hazlett_bias_factor(r2_treatment: float, r2_outcome: float) -> float:
    """Exact Cinelli & Hazlett (2020) bias factor.

    ``BF = sqrt(R^2_{Y ~ Z | D, X} * R^2_{D ~ Z | X} / (1 - R^2_{D ~ Z | X}))``.
    """
    if not (0.0 <= r2_treatment < 1.0):
        raise ValueError("r2_treatment must lie in [0, 1).")
    if not (0.0 <= r2_outcome <= 1.0):
        raise ValueError("r2_outcome must lie in [0, 1].")
    return float(math.sqrt(r2_outcome * r2_treatment / (1.0 - r2_treatment)))


def cinelli_hazlett_bias(
    se: float,
    df_resid: int,
    r2_treatment: float,
    r2_outcome: float,
) -> float:
    """Exact Cinelli & Hazlett (2020) omitted-variable bias magnitude.

    ``|bias| = se(tau_hat) * sqrt(df) * BF``.
    """
    if se <= 0.0:
        raise ValueError("se must be positive.")
    if df_resid < 2:
        raise ValueError("df_resid must be >= 2.")
    bf = cinelli_hazlett_bias_factor(r2_treatment, r2_outcome)
    return float(se * math.sqrt(df_resid) * bf)


def cinelli_hazlett_adjusted(
    ate: float,
    se: float,
    df_resid: int,
    r2_treatment: float,
    r2_outcome: float,
) -> dict[str, float]:
    """Exact bias-adjusted estimate, SE, and t-statistic (Cinelli & Hazlett 2020)."""
    bias = cinelli_hazlett_bias(se, df_resid, r2_treatment, r2_outcome)
    sign = 1.0 if ate >= 0.0 else -1.0
    adj_ate = float(ate - sign * bias)
    adj_se = float(
        se * math.sqrt(((1.0 - r2_outcome) / (1.0 - r2_treatment)) * (df_resid / (df_resid - 1)))
    )
    adj_t = float(adj_ate / adj_se) if adj_se > 0.0 else float("inf")
    return {
        "bias": bias,
        "adjusted_ate": adj_ate,
        "adjusted_se": adj_se,
        "adjusted_t": adj_t,
    }


def _rv_from_f(f_val: float) -> float:
    """Positive root of ``rv^2 / (1 - rv) = f_val^2``:
    ``RV = 0.5 * (sqrt(f^4 + 4*f^2) - f^2)``."""
    if f_val <= 0.0:
        return 0.0
    f2 = f_val * f_val
    return float(0.5 * (math.sqrt(f2 * f2 + 4.0 * f2) - f2))


def cinelli_hazlett_rv(
    ate: float,
    se: float,
    df_resid: int,
    q: float = 1.0,
) -> float:
    """Exact Cinelli & Hazlett (2020) Robustness Value ``RV_q``.

    ``f_q = q * |t_hat| / sqrt(df)``,
    ``RV_q = 0.5 * (sqrt(f_q^4 + 4*f_q^2) - f_q^2)``.
    """
    if df_resid < 2:
        raise ValueError("df_resid must be >= 2.")
    if se <= 0.0:
        raise ValueError("se must be positive.")
    if q < 0.0:
        raise ValueError("q must be non-negative.")
    t_abs = abs(ate) / se
    f_q = q * t_abs / math.sqrt(df_resid)
    return _rv_from_f(f_q)


def cinelli_hazlett_rv_alpha(
    ate: float,
    se: float,
    df_resid: int,
    q: float = 1.0,
    alpha: float = 0.05,
) -> float:
    """Exact Cinelli & Hazlett (2020) Robustness Value ``RV_{q, alpha}``.

    Minimum equal partial-R2 ``(R^2_{D~Z|X} = R^2_{Y~Z|D,X} = RV_{q,alpha})``
    that brings the two-sided ``(1 - alpha)`` confidence bound to ``(1 - q) * ate``
    (for ``q = 1``, rendering the estimate statistically insignificant at ``alpha``).
    """
    if df_resid < 2:
        raise ValueError("df_resid must be >= 2.")
    if se <= 0.0:
        raise ValueError("se must be positive.")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie in (0, 1).")
    if q < 0.0:
        raise ValueError("q must be non-negative.")
    t_abs = abs(ate) / se
    f_q = q * t_abs / math.sqrt(df_resid)
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=df_resid - 1))
    f_q_alpha = f_q - t_crit / math.sqrt(df_resid - 1)
    if f_q_alpha <= 0.0:
        return 0.0
    return _rv_from_f(f_q_alpha)


def cinelli_hazlett_sensitivity(
    ate: float,
    se: float,
    df_resid: int,
    r2_grid: np.ndarray | None = None,
    q: float = 1.0,
    alpha: float = 0.05,
    benchmark_r2: float = 0.0,
) -> dict[str, object]:
    """Exact Cinelli & Hazlett (2020) omitted-variable bias sensitivity analysis.

    Returns exact ``RV_q``, ``RV_{q,alpha}``, partial ``R^2_{Y~D|X}``,
    ``t``-statistic, critical ``t``-value, and the zero-effect contour
    ``R^2_{Y~Z|D,X} = f_q^2 * (1 - R^2_{D~Z|X}) / R^2_{D~Z|X}``.
    """
    if df_resid < 2:
        raise ValueError("df_resid must be >= 2.")
    if se <= 0.0:
        raise ValueError("se must be positive.")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie in (0, 1).")
    if r2_grid is None:
        r2_grid = np.linspace(0.0, 0.9, 19)
    r2_grid = np.asarray(r2_grid, dtype=np.float64)

    t_stat = float(ate / se)
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=df_resid - 1))
    f_q = float(q * abs(t_stat) / math.sqrt(df_resid))
    f_q_sq = f_q * f_q
    partial_r2_yd_x = float((t_stat * t_stat) / (t_stat * t_stat + df_resid))

    rv_q1 = cinelli_hazlett_rv(ate, se, df_resid, q=q)
    rv_q1_alpha = cinelli_hazlett_rv_alpha(ate, se, df_resid, q=q, alpha=alpha)

    contours: list[dict[str, float | bool]] = []
    for rt_val in r2_grid:
        rt = float(rt_val)
        if rt <= 0.0:
            ry_unclipped = float("inf") if f_q_sq > 0.0 else 0.0
            ry_clipped = 1.0 if f_q_sq > 0.0 else 0.0
            feasible = f_q_sq == 0.0
        elif rt >= 1.0:
            ry_unclipped = 0.0
            ry_clipped = 0.0
            feasible = True
        else:
            ry_unclipped = f_q_sq * (1.0 - rt) / rt
            feasible = ry_unclipped <= 1.0
            ry_clipped = float(min(max(ry_unclipped, 0.0), 1.0))
        contours.append(
            {
                "r2_treatment": rt,
                "r2_outcome_zero": float(ry_clipped),
                "feasible": bool(feasible),
            }
        )

    out: dict[str, object] = {
        "ate": float(ate),
        "se": float(se),
        "t_stat": t_stat,
        "t_critical": t_crit,
        "df_resid": int(df_resid),
        "q": float(q),
        "alpha": float(alpha),
        "f_q": f_q,
        "partial_r2_yd_x": partial_r2_yd_x,
        "robustness_value_rv_q1": float(rv_q1),
        "robustness_value_rv_q1_alpha": float(rv_q1_alpha),
        "contour": contours,
    }
    if benchmark_r2 > 0.0 and benchmark_r2 < 1.0:
        out["benchmark_adjusted"] = cinelli_hazlett_adjusted(
            ate, se, df_resid, benchmark_r2, benchmark_r2
        )
    return out
