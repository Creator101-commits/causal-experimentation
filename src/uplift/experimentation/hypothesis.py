"""Hypothesis tests and multiple-testing correction for experiments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from uplift.data.schema import FEATURE_COLUMNS


@dataclass(frozen=True)
class WelchTestResult:
    """Welch two-sample t-test with confidence interval for the mean gap."""

    mean_diff: float
    se: float
    t_stat: float
    df: float
    p_value: float
    ci_lower: float
    ci_upper: float


def _split_arms(
    y: np.ndarray, W: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    W_arr = np.asarray(W).ravel()
    if y_arr.shape != W_arr.shape:
        raise ValueError("y and W must be aligned vectors.")
    if not np.all(np.isin(W_arr, [0, 1])):
        raise ValueError("W must be binary.")
    c = y_arr[W_arr == 0]
    t = y_arr[W_arr == 1]
    if len(c) < 2 or len(t) < 2:
        raise ValueError("Both arms need at least two observations.")
    return c, t


def welch_t_test(
    y: np.ndarray | pd.Series,
    W: np.ndarray | pd.Series,
    alpha: float = 0.05,
) -> WelchTestResult:
    """Welch's unequal-variance two-sample t-test on a (possibly
    continuous) outcome; returns the treated-minus-control mean gap."""
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie in (0, 1).")
    c, t = _split_arms(np.asarray(y), np.asarray(W))
    m0, m1 = float(np.mean(c)), float(np.mean(t))
    v0, v1 = float(np.var(c, ddof=1)), float(np.var(t, ddof=1))
    n0, n1 = len(c), len(t)
    se = float(np.sqrt(v0 / n0 + v1 / n1))
    if se <= 0:
        return WelchTestResult(m1 - m0, 0.0, 0.0, float(n0 + n1 - 2), 1.0, m1 - m0, m1 - m0)
    t_stat = (m1 - m0) / se
    df = (v0 / n0 + v1 / n1) ** 2 / (
        (v0 / n0) ** 2 / (n0 - 1) + (v1 / n1) ** 2 / (n1 - 1)
    )
    p_value = float(2.0 * stats.t.sf(abs(t_stat), df=df))
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=df))
    diff = m1 - m0
    return WelchTestResult(
        mean_diff=diff,
        se=se,
        t_stat=float(t_stat),
        df=float(df),
        p_value=p_value,
        ci_lower=float(diff - t_crit * se),
        ci_upper=float(diff + t_crit * se),
    )


def wilson_interval(
    successes: int, n: int, alpha: float = 0.05
) -> tuple[float, float]:
    """Wilson score interval for a single binomial proportion."""
    if n <= 0:
        raise ValueError("n must be positive.")
    z = float(stats.norm.ppf(1.0 - alpha / 2.0))
    p = successes / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * np.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))
    return float(center - half), float(center + half)


def newcombe_interval(
    x1: int, n1: int, x0: int, n0: int, alpha: float = 0.05
) -> tuple[float, float]:
    """Newcombe hybrid score CI for the difference of two proportions.

    Method 10: combines Wilson intervals for each arm without assuming
    equal variances, robust for rare events and unequal allocation.
    Returns the treated-minus-control difference interval.
    """
    if n1 <= 0 or n0 <= 0:
        raise ValueError("Both arms need positive sample sizes.")
    l1, u1 = wilson_interval(x1, n1, alpha)
    l0, u0 = wilson_interval(x0, n0, alpha)
    p1, p0 = x1 / n1, x0 / n0
    diff = p1 - p0
    lower = diff - np.sqrt((p1 - l1) ** 2 + (u0 - p0) ** 2)
    upper = diff + np.sqrt((u1 - p1) ** 2 + (p0 - l0) ** 2)
    return float(lower), float(upper)


def two_proportion_test(
    y: np.ndarray | pd.Series,
    W: np.ndarray | pd.Series,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Pooled two-proportion z-test for binary outcomes."""
    y_arr = np.asarray(y).ravel()
    W_arr = np.asarray(W).ravel()
    c = y_arr[W_arr == 0]
    t = y_arr[W_arr == 1]
    if len(c) < 2 or len(t) < 2:
        raise ValueError("Both arms need at least two observations.")
    p0 = float(np.mean(c))
    p1 = float(np.mean(t))
    p_pool = float((np.sum(c) + np.sum(t)) / (len(c) + len(t)))
    se = float(np.sqrt(p_pool * (1 - p_pool) * (1 / len(c) + 1 / len(t))))
    z = (p1 - p0) / se if se > 0 else 0.0
    p_value = float(2.0 * stats.norm.sf(abs(z)))
    return {"diff": p1 - p0, "z": float(z), "p_value": p_value, "se": se}


def permutation_ate_test(
    y: np.ndarray | pd.Series,
    W: np.ndarray | pd.Series,
    n_perms: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Fisher-style permutation test for the ATE (diff in means).

    Two-sided p-value with the standard +1 correction.
    """
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    W_arr = np.asarray(W).ravel().astype(np.int64)
    if len(y_arr) != len(W_arr) or not np.all(np.isin(W_arr, [0, 1])):
        raise ValueError("y and binary W must be aligned.")
    n1 = int(np.sum(W_arr == 1))
    n0 = len(W_arr) - n1
    if n1 == 0 or n0 == 0:
        raise ValueError("Both arms must be nonempty.")
    obs = float(np.mean(y_arr[W_arr == 1]) - np.mean(y_arr[W_arr == 0]))
    rng = np.random.default_rng(seed)
    count = 0
    for _ in range(n_perms):
        perm = rng.permutation(W_arr)
        d = float(np.mean(y_arr[perm == 1]) - np.mean(y_arr[perm == 0]))
        if abs(d) >= abs(obs) - 1e-15:
            count += 1
    p_value = (count + 1) / (n_perms + 1)
    return {"ate": obs, "p_value": float(p_value), "n_perms": float(n_perms)}


def benjamini_hochberg_fdr(
    pvalues: np.ndarray | list[float], alpha: float = 0.05
) -> dict[str, Any]:
    """Benjamini-Hochberg FDR control.

    Returns ``q_values`` (adjusted p-values) and ``reject`` mask at
    ``alpha``.
    """
    p = np.asarray(pvalues, dtype=np.float64).ravel()
    if np.any((p < 0) | (p > 1)):
        raise ValueError("p-values must lie in [0, 1].")
    m = len(p)
    order = np.argsort(p)
    ranked = p[order]
    # q_i = min_{j>=i} (m/j * p_(j)), enforced monotone.
    q_sorted = ranked * m / (np.arange(m) + 1)
    q_sorted = np.minimum.accumulate(q_sorted[::-1])[::-1]
    q_sorted = np.clip(q_sorted, 0.0, 1.0)
    q = np.empty(m)
    q[order] = q_sorted
    reject = q <= alpha
    return {"q_values": q, "reject": reject, "alpha": float(alpha)}


def holm_bonferroni(
    pvalues: np.ndarray | list[float], alpha: float = 0.05
) -> dict[str, Any]:
    """Holm step-down family-wise error control.

    Returns ``adjusted_p`` and ``reject`` mask at ``alpha``.
    """
    p = np.asarray(pvalues, dtype=np.float64).ravel()
    if np.any((p < 0) | (p > 1)):
        raise ValueError("p-values must lie in [0, 1].")
    m = len(p)
    order = np.argsort(p)
    ranked = p[order]
    # Holm adjusted: adj_(i) = max_{j<=i} min(1, (m-j+1)*p_(j)).
    adj_sorted = np.maximum.accumulate(
        np.minimum(1.0, (m - np.arange(m)) * ranked)
    )
    adj = np.empty(m)
    adj[order] = adj_sorted
    reject = adj <= alpha
    return {"adjusted_p": adj, "reject": reject, "alpha": float(alpha)}


@dataclass(frozen=True)
class SubgroupResult:
    """One covariate-slice hypothesis test row."""

    feature: str
    slice_label: str
    n: int
    n_treated: int
    n_control: int
    treated_rate: float
    control_rate: float
    uplift: float
    p_value: float
    q_value: float
    significant: bool


def subgroup_hypothesis_scan(
    X: np.ndarray | pd.DataFrame,
    W: np.ndarray | pd.Series,
    y: np.ndarray | pd.Series,
    feature_names: list[str] | None = None,
    n_groups: int = 4,
    alpha: float = 0.05,
) -> list[SubgroupResult]:
    """Scan treatment-effect heterogeneity across covariate slices.

    Each feature is split into ``n_groups`` equal-count quantile bins
    (quartiles by default); inside every slice a two-proportion
    z-test compares treated vs control conversion. P-values are then
    FDR-controlled with Benjamini-Hochberg across all slices.
    """
    if isinstance(X, pd.DataFrame):
        names = list(X.columns)
        X_arr = X.to_numpy(dtype=np.float64)
    else:
        X_arr = np.asarray(X, dtype=np.float64)
        names = feature_names or list(FEATURE_COLUMNS[: X_arr.shape[1]])
    W_arr = np.asarray(W).ravel().astype(np.int64)
    y_arr = np.asarray(y).ravel()
    if X_arr.shape[0] != len(W_arr) or len(y_arr) != len(W_arr):
        raise ValueError("X, W, and y must be aligned.")
    if n_groups < 2:
        raise ValueError("n_groups must be at least 2.")

    rows: list[dict[str, Any]] = []
    pvals: list[float] = []
    for j, fname in enumerate(names):
        col = X_arr[:, j]
        # Equal-count quantile bins via rank order (robust to ties).
        order = np.argsort(col, kind="stable")
        bins = np.array_split(order, n_groups)
        for g, idx in enumerate(bins, start=1):
            if len(idx) == 0:
                continue
            w_g = W_arr[idx]
            y_g = y_arr[idx]
            n_t = int(np.sum(w_g == 1))
            n_c = int(np.sum(w_g == 0))
            if n_t < 2 or n_c < 2:
                continue
            p_t = float(np.mean(y_g[w_g == 1]))
            p_c = float(np.mean(y_g[w_g == 0]))
            tt = two_proportion_test(y_g, w_g)
            pvals.append(float(tt["p_value"]))
            rows.append(
                {
                    "feature": fname,
                    "slice_label": f"Q{g}",
                    "n": int(len(idx)),
                    "n_treated": n_t,
                    "n_control": n_c,
                    "treated_rate": p_t,
                    "control_rate": p_c,
                    "uplift": p_t - p_c,
                    "p_value": float(tt["p_value"]),
                }
            )

    if not rows:
        return []
    fdr = benjamini_hochberg_fdr(np.asarray(pvals), alpha=alpha)
    out: list[SubgroupResult] = []
    for row, q, rej in zip(rows, fdr["q_values"], fdr["reject"], strict=True):
        out.append(
            SubgroupResult(
                feature=str(row["feature"]),
                slice_label=str(row["slice_label"]),
                n=int(row["n"]),
                n_treated=int(row["n_treated"]),
                n_control=int(row["n_control"]),
                treated_rate=float(row["treated_rate"]),
                control_rate=float(row["control_rate"]),
                uplift=float(row["uplift"]),
                p_value=float(row["p_value"]),
                q_value=float(q),
                significant=bool(rej),
            )
        )
    return out
