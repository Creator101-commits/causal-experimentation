"""DoWhy refutation tests and Cinelli-Hazlett sensitivity analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd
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
    drift. Returns the original estimate plus per-refuter summaries.
    """
    df = _to_df(X, treatment, y)
    model = build_causal_model(df)
    estimand = model.identify_effect(proceed_when_unidentifiable=False)
    estimate = model.estimate_effect(estimand, method_name="backdoor.linear_regression")
    ate = float(estimate.value)

    refuters: dict[str, object] = {}
    placebo = model.refute_estimate(
        estimand, estimate, method_name="placebo_treatment_refuter", placebo_type="permute"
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
        estimand, estimate, method_name="data_subset_refuter", subset_fraction=0.8,
        num_simulations=n_sims,
    )
    refuters["data_subset"] = {
        "estimated_effect": float(subset.estimated_effect),
        "new_effect": float(getattr(subset, "new_effect", float("nan"))),
        "p_value": float(subset.refutation_result.get("p_value", float("nan"))),
    }
    return {"ate": ate, "refuters": refuters, "seed": seed, "n_sims": n_sims}


def cinelli_hazlett_sensitivity(
    ate: float,
    se: float,
    df_resid: int,
    r2_grid: np.ndarray | None = None,
    benchmark_r2: float = 0.0,
) -> dict[str, object]:
    """Cinelli-Hazlett (2020) sensitivity for omitted variable bias.

    For an unobserved confounder explaining ``R2`` of treatment and
    ``R2`` of outcome, returns the adjusted ATE, the robustness value
    ``RV_{q=1}`` (the confounder strength needed to explain away the
    effect entirely), and the contour where the effect vanishes.
    """
    if df_resid < 2:
        raise ValueError("df_resid must be >= 2.")
    if se <= 0:
        raise ValueError("se must be positive.")
    if r2_grid is None:
        r2_grid = np.linspace(0.0, 0.9, 19)
    r2_grid = np.asarray(r2_grid, dtype=np.float64)

    f2 = float(stats.f.ppf(0.95, 1, df_resid))  # partial F scale
    # Bias factor for a confounder with partial R2s (Cinelli-Hazlett eq).
    # adjusted_ate = ate - sign(ate)*se*sqrt(f2 * df * r2_t*r2_y / ((1-r2_t)(1-r2_y)))
    contours: list[dict[str, float]] = []
    for rt in r2_grid:
        # Solve for ry that zeroes the adjusted estimate (contour).
        # |bias| = se * sqrt( f2*df_resid * rt*ry / ((1-rt)*(1-ry)) ) = |ate|
        target = (ate / se) ** 2 / (f2 * df_resid)
        ry_star = _solve_ry(target, rt)
        contours.append({"r2_treatment": float(rt), "r2_outcome_zero": float(ry_star)})

    # Robustness value RV_{q=1}: the common R2 (r2_t = r2_y = RV) that
    # reduces the estimate to exactly zero.
    rv = _robustness_value(ate, se, df_resid, q=1.0)
    return {
        "ate": float(ate),
        "se": float(se),
        "df_resid": int(df_resid),
        "robustness_value_rv_q1": float(rv),
        "contour": contours,
        "partial_r2_f_scale": f2,
    }


def _solve_ry(target: float, rt: float) -> float:
    """Solve ``rt*ry/((1-rt)*(1-ry)) = target`` for ``ry`` in [0, 1)."""
    if rt <= 0 or target < 0:
        return 0.0
    # rt*ry = target*(1-rt)*(1-ry) = target*(1-rt) - target*(1-rt)*ry
    # ry*(rt + target*(1-rt)) = target*(1-rt)
    denom = rt + target * (1 - rt)
    if denom <= 0:
        return float("nan")
    ry = target * (1 - rt) / denom
    return float(min(max(ry, 0.0), 0.999999))


def _bias_for_r2(ate: float, se: float, df_resid: int, rt: float, ry: float) -> float:
    f2 = float(stats.f.ppf(0.95, 1, df_resid))
    if rt >= 1 or ry >= 1:
        return float("inf")
    bias = se * np.sqrt(f2 * df_resid * rt * ry / ((1 - rt) * (1 - ry)))
    return float(ate - np.sign(ate) * bias)


def _robustness_value(ate: float, se: float, df_resid: int, q: float) -> float:
    """Common partial-R2 (r2_t = r2_y = RV) reducing |ATE| by factor q."""
    f2 = float(stats.f.ppf(0.95, 1, df_resid))
    # Want adjusted = ate*(1-q) i.e. bias = ate*q  (for q=1 -> zero)
    target_bias = abs(ate) * q
    # target_bias = se*sqrt(f2*df*RV^2/(1-RV)^2) = se*sqrt(f2*df)*RV/(1-RV)
    k = target_bias / (se * np.sqrt(f2 * df_resid))
    if k >= 1:
        return 1.0
    return float(k / (1 + k))
