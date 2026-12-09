"""CUPED and cross-fitted CUPAC/Lin variance reduction.

CUPED (Deng et al. 2013) projects the outcome onto pre-treatment
covariates pooled across arms (never conditioning on treatment) and
subtracts the fitted component, shrinking the ATE standard error by
``sqrt(1 - R^2)``. CUPAC/Lin (Lin 2013) replaces the linear projection
with a cross-fitted ML predictor ``m_hat(X)`` plugged into the
centered interacted OLS ``Y ~ 1 + W + m_c + W*m_c`` with HC3 errors.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold


@dataclass(frozen=True)
class CupedResult:
    """Variance-reduction summary for one adjustment method."""

    ate: float
    se: float
    ci_low: float
    ci_high: float
    variance_reduction: float
    ci_width_reduction: float
    effective_n_multiplier: float


def _ate_se(y: np.ndarray, W: np.ndarray) -> tuple[float, float, float, float]:
    """Diff-in-means ATE with unpooled SE and normal CI at 95%."""
    c, t = y[W == 0], y[W == 1]
    m0, m1 = float(np.mean(c)), float(np.mean(t))
    v0 = float(np.var(c, ddof=1)) if len(c) > 1 else 0.0
    v1 = float(np.var(t, ddof=1)) if len(t) > 1 else 0.0
    se = float(np.sqrt(v0 / len(c) + v1 / len(t)))
    return m1 - m0, se, m1 - m0 - 1.959964 * se, m1 - m0 + 1.959964 * se


def linear_cuped(
    X: np.ndarray | pd.DataFrame,
    W: np.ndarray | pd.Series,
    y: np.ndarray | pd.Series,
    alpha: float = 0.05,
) -> CupedResult:
    """Multivariate linear CUPED with pooled (arm-agnostic) projection.

    ``theta*`` solves ``min_theta ||y - X_c theta||^2`` on ALL rows
    regardless of treatment, then ``Y_adj = y - X_c theta*``. The ATE is
    the diff-in-means of ``Y_adj``; variance reduction is measured
    against the unadjusted estimator on the same data.
    """
    X_arr = np.asarray(X, dtype=np.float64)
    W_arr = np.asarray(W).ravel().astype(np.int64)
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    if X_arr.ndim != 2 or X_arr.shape[0] != len(W_arr) or len(y_arr) != len(W_arr):
        raise ValueError("X, W, and y must be aligned.")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie in (0, 1).")

    Xc = X_arr - X_arr.mean(axis=0)
    # Pooled OLS projection of y on covariates (never uses W).
    theta, *_ = np.linalg.lstsq(Xc, y_arr, rcond=None)
    y_adj = y_arr - Xc @ theta

    ate_raw, se_raw, lo_raw, hi_raw = _ate_se(y_arr, W_arr)
    ate, se, lo, hi = _ate_se(y_adj, W_arr)
    z = float(stats.norm.ppf(1.0 - alpha / 2.0))
    lo, hi = ate - z * se, ate + z * se
    vr = 1.0 - (se / se_raw) ** 2 if se_raw > 0 else 0.0
    width_raw = hi_raw - lo_raw
    width_adj = hi - lo
    ci_wr = 1.0 - width_adj / width_raw if width_raw > 0 else 0.0
    return CupedResult(
        ate=float(ate),
        se=float(se),
        ci_low=float(lo),
        ci_high=float(hi),
        variance_reduction=float(max(vr, 0.0)),
        ci_width_reduction=float(max(ci_wr, 0.0)),
        effective_n_multiplier=float(1.0 / max(1.0 - vr, 1e-9)),
    )


def _make_m_hat(seed: int = 42, binary: bool = False) -> Any:
    """Cross-fitted outcome predictor factory (LightGBM, CPU-safe)."""
    try:
        if binary:
            from lightgbm import LGBMClassifier

            return LGBMClassifier(
                n_estimators=120,
                learning_rate=0.05,
                num_leaves=15,
                min_child_samples=60,
                reg_lambda=5.0,
                subsample=0.9,
                colsample_bytree=0.9,
                random_state=seed,
                n_jobs=1,
                verbose=-1,
            )
        from lightgbm import LGBMRegressor

        return LGBMRegressor(
            n_estimators=120,
            learning_rate=0.08,
            num_leaves=15,
            min_child_samples=40,
            reg_lambda=2.0,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=seed,
            n_jobs=1,
            verbose=-1,
        )
    except Exception:
        return LinearRegression()


def crossfitted_cupac_lin(
    X: np.ndarray | pd.DataFrame,
    W: np.ndarray | pd.Series,
    y: np.ndarray | pd.Series,
    n_folds: int = 5,
    alpha: float = 0.05,
    seed: int = 42,
) -> CupedResult:
    """Cross-fitted ML CUPAC / Lin (2013) estimator with HC3 errors.

    Fits ``m_hat(X) = E[Y|X]`` out-of-fold (pooled, treatment-blind),
    centers it, then runs OLS ``Y ~ 1 + W + m_c + W*m_c`` and reads the
    treatment coefficient as the ATE with heteroskedasticity-robust HC3
    standard errors.
    """
    X_arr = np.asarray(X, dtype=np.float64)
    W_arr = np.asarray(W).ravel().astype(np.int64)
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    if X_arr.ndim != 2 or X_arr.shape[0] != len(W_arr) or len(y_arr) != len(W_arr):
        raise ValueError("X, W, and y must be aligned.")
    n = len(y_arr)
    n_folds = max(2, min(n_folds, n))

    uniq_y = np.unique(y_arr)
    is_binary = len(uniq_y) == 2 and bool(np.all(np.isin(uniq_y, [0.0, 1.0])))

    m_oof = np.zeros(n, dtype=np.float64)
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for tr_idx, va_idx in kf.split(X_arr):
        use_clf = is_binary and len(np.unique(y_arr[tr_idx])) == 2
        model = _make_m_hat(seed, binary=use_clf)
        if use_clf:
            model.fit(X_arr[tr_idx], y_arr[tr_idx].astype(np.int64))
            m_oof[va_idx] = model.predict_proba(X_arr[va_idx])[:, 1]
        else:
            model.fit(X_arr[tr_idx], y_arr[tr_idx])
            m_oof[va_idx] = model.predict(X_arr[va_idx])
    m_c = m_oof - float(np.mean(m_oof))

    # Lin (2013): Y ~ 1 + W + m_c + W*m_c ; coefficient on W is the ATE.
    Wf = W_arr.astype(np.float64)
    design = np.column_stack([np.ones(n), Wf, m_c, Wf * m_c])
    ols = sm.OLS(y_arr, design).fit(cov_type="HC3")
    ate = float(ols.params[1])
    se = float(ols.bse[1])
    from scipy import stats as _stats

    z = float(_stats.norm.ppf(1.0 - alpha / 2.0))
    lo, hi = ate - z * se, ate + z * se

    ate_raw, se_raw, lo_raw, hi_raw = _ate_se(y_arr, W_arr)
    vr = 1.0 - (se / se_raw) ** 2 if se_raw > 0 else 0.0
    width_raw = hi_raw - lo_raw
    width_adj = hi - lo
    ci_wr = 1.0 - width_adj / width_raw if width_raw > 0 else 0.0
    return CupedResult(
        ate=ate,
        se=se,
        ci_low=float(lo),
        ci_high=float(hi),
        variance_reduction=float(max(vr, 0.0)),
        ci_width_reduction=float(max(ci_wr, 0.0)),
        effective_n_multiplier=float(1.0 / max(1.0 - vr, 1e-9)),
    )


def aa_placebo_validator(
    X_control: np.ndarray | pd.DataFrame,
    y_control: np.ndarray | pd.Series,
    n_trials: int = 200,
    treat_frac: float = 0.5,
    seed: int = 42,
    method: str = "cuped",
    alpha: float = 0.05,
) -> dict[str, Any]:
    """A/A placebo validation inside a single (control) arm.

    Repeatedly assigns a random pseudo-treatment split, applies the
    chosen adjustment, and reports the empirical bias, 95% CI coverage
    of zero, and Type-I error (fraction of CIs excluding zero).
    """
    if method not in ("cuped", "cupac"):
        raise ValueError("method must be 'cuped' or 'cupac'")
    if not 0.0 < treat_frac < 1.0:
        raise ValueError("treat_frac must lie in (0, 1).")
    X_arr = np.asarray(X_control, dtype=np.float64)
    y_arr = np.asarray(y_control, dtype=np.float64).ravel()
    n = len(y_arr)
    if X_arr.shape[0] != n or n < 20:
        raise ValueError("Need at least 20 aligned control rows.")

    rng = np.random.default_rng(seed)
    ates: list[float] = []
    covered = 0
    rejected = 0
    for _ in range(n_trials):
        W = (rng.random(n) < treat_frac).astype(np.int64)
        if len(np.unique(W)) < 2:
            continue
        if method == "cuped":
            res = linear_cuped(X_arr, W, y_arr, alpha=alpha)
        else:
            res = crossfitted_cupac_lin(X_arr, W, y_arr, alpha=alpha, seed=seed)
        ates.append(res.ate)
        if res.ci_low <= 0.0 <= res.ci_high:
            covered += 1
        else:
            rejected += 1
    m = len(ates)
    return {
        "method": method,
        "n_trials": float(m),
        "bias": float(np.mean(ates)) if m else float("nan"),
        "mean_ate": float(np.mean(ates)) if m else float("nan"),
        "ci_coverage": covered / m if m else float("nan"),
        "type1_error": rejected / m if m else float("nan"),
        "alpha": float(alpha),
    }
