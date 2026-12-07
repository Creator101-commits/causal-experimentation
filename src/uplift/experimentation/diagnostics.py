"""Experiment diagnostics: Sample Ratio Mismatch and covariate balance."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold


@dataclass(frozen=True)
class SRMResult:
    """Chi-square goodness-of-fit test of the observed treatment share."""

    n_total: int
    n_treated: int
    observed_ratio: float
    expected_ratio: float
    chi2_stat: float
    p_value: float
    srm_detected: bool


def srm_check(
    treatment: np.ndarray | pd.Series,
    expected_ratio: float = 0.85,
    alpha: float = 0.05,
) -> SRMResult:
    """Chi-square test that the observed treatment fraction matches the
    design ratio (default the Criteo 85/15 split)."""
    W = np.asarray(treatment).ravel()
    if not np.all(np.isin(W, [0, 1])):
        raise ValueError("treatment must be a binary vector.")
    n = len(W)
    if n == 0:
        raise ValueError("treatment must be nonempty.")
    if not 0.0 < expected_ratio < 1.0 or not 0.0 < alpha < 1.0:
        raise ValueError("expected_ratio and alpha must lie in (0, 1).")
    n_t = int(np.sum(W == 1))
    n_c = n - n_t
    e_t = n * expected_ratio
    e_c = n * (1.0 - expected_ratio)
    # Guard degenerate expected cells; with real traffic both are large.
    chi2 = ((n_t - e_t) ** 2) / max(e_t, 1e-12) + ((n_c - e_c) ** 2) / max(
        e_c, 1e-12
    )
    p_value = float(stats.chi2.sf(chi2, df=1))
    return SRMResult(
        n_total=n,
        n_treated=n_t,
        observed_ratio=float(n_t / n),
        expected_ratio=float(expected_ratio),
        chi2_stat=float(chi2),
        p_value=p_value,
        srm_detected=bool(p_value < alpha),
    )


@dataclass(frozen=True)
class BalanceAudit:
    """Per-feature balance diagnostics plus an omnibus propensity AUC."""

    feature_names: list[str]
    smd: np.ndarray
    ks_stat: np.ndarray
    ks_pvalue: np.ndarray
    propensity_auc: float
    max_abs_smd: float
    mean_ks_stat: float


def _smd(c: np.ndarray, t: np.ndarray) -> float:
    """Standardized mean difference (treated minus control, signed)."""
    v0 = float(np.var(c, ddof=1)) if len(c) > 1 else 0.0
    v1 = float(np.var(t, ddof=1)) if len(t) > 1 else 0.0
    pooled = math.sqrt((v0 + v1) / 2.0)
    if pooled <= 0:
        return 0.0 if np.mean(t) == np.mean(c) else float("inf")
    return float((np.mean(t) - np.mean(c)) / pooled)


def covariate_balance_audit(
    X: np.ndarray | pd.DataFrame,
    treatment: np.ndarray | pd.Series,
    feature_names: list[str] | None = None,
    n_splits: int = 5,
    seed: int = 42,
    max_rows: int | None = None,
) -> BalanceAudit:
    """Balance audit across pre-treatment covariates.

    Per feature reports the signed SMD, the two-sample KS statistic and
    p-value, and an omnibus 5-fold cross-validated logistic propensity
    AUC (expected ~0.500 under correct randomization). A large AUC or
    |SMD| flags residual confounding/imbalance.
    """
    if isinstance(X, pd.DataFrame):
        names = list(X.columns)
        X_arr = X.to_numpy(dtype=np.float64)
    else:
        X_arr = np.asarray(X, dtype=np.float64)
        names = feature_names or [f"f{i}" for i in range(X_arr.shape[1])]
    W = np.asarray(treatment).ravel().astype(np.int64)
    if X_arr.ndim != 2 or X_arr.shape[0] != len(W):
        raise ValueError("X and treatment must be aligned.")
    if not np.all(np.isin(W, [0, 1])):
        raise ValueError("treatment must be binary.")
    if len(np.unique(W)) != 2:
        raise ValueError("Both treatment arms must be present.")

    if max_rows is not None and len(W) > max_rows:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(len(W), size=max_rows, replace=False))
        X_arr = X_arr[idx]
        W = W[idx]

    c = X_arr[W == 0]
    t = X_arr[W == 1]
    smd = np.array([_smd(c[:, j], t[:, j]) for j in range(X_arr.shape[1])])
    ks_stat = np.zeros(X_arr.shape[1])
    ks_p = np.zeros(X_arr.shape[1])
    for j in range(X_arr.shape[1]):
        res = stats.ks_2samp(c[:, j], t[:, j])
        ks_stat[j] = float(res.statistic)
        ks_p[j] = float(res.pvalue)

    # Omnibus propensity balance AUC via cross-validated logistic fit.
    min_arm = int(min(np.sum(W == 0), np.sum(W == 1)))
    n_splits_eff = min(n_splits, min_arm)
    auc = float("nan")
    if n_splits_eff >= 2 and X_arr.shape[1] > 0:
        skf = StratifiedKFold(n_splits=n_splits_eff, shuffle=True, random_state=seed)
        oof = np.zeros(len(W), dtype=np.float64)
        for tr_idx, va_idx in skf.split(X_arr, W):
            if len(np.unique(W[tr_idx])) < 2:
                continue
            clf = LogisticRegression(max_iter=500, random_state=seed)
            clf.fit(X_arr[tr_idx], W[tr_idx])
            oof[va_idx] = clf.predict_proba(X_arr[va_idx])[:, 1]
        if len(np.unique(oof)) > 1:
            auc = float(roc_auc_score(W, oof))

    return BalanceAudit(
        feature_names=names,
        smd=smd,
        ks_stat=ks_stat,
        ks_pvalue=ks_p,
        propensity_auc=auc,
        max_abs_smd=float(np.max(np.abs(smd))),
        mean_ks_stat=float(np.mean(ks_stat)),
    )
