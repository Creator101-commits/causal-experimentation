"""Semi-synthetic ground-truth CATE data-generating processes.

Three pre-registered DGPs pair realistic heavy-tailed correlated
covariates (either supplied Criteo ``f0``-``f11`` rows or a synthetic
factor model) with known structural equations, so every meta-learner can
be scored on exact PEHE, ATE bias, CATE interval coverage, and policy
regret. Individual counterfactuals are never claimed on real RCT data;
these DGPs exist precisely to measure CATE recovery against truth.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import expit

N_FEATURES = 12
BASE_RATE = 0.035


@dataclass
class SemiSyntheticDGP:
    """One simulated semi-synthetic experiment with known ground truth."""

    X: np.ndarray
    W: np.ndarray
    y: np.ndarray
    tau_true: np.ndarray
    mu0_true: np.ndarray
    mu1_true: np.ndarray
    propensity_true: np.ndarray
    name: str


def _standardize(X: np.ndarray) -> np.ndarray:
    """Column z-score; keeps skew/kurtosis, fixes coefficient scale."""
    sd = X.std(axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    return np.asarray((X - X.mean(axis=0)) / sd, dtype=np.float64)


def _synthetic_covariates(n: int, seed: int) -> np.ndarray:
    """Heavy-tailed correlated 12-feature covariate matrix.

    A 4-factor model with Student-t factors and idiosyncratic noise,
    followed by deterministic per-column nonlinear transforms that
    reproduce the skewness and kurtosis typical of anonymized Criteo
    features, then column standardization.
    """
    rng = np.random.default_rng(seed)
    n_factors = 4
    factors = rng.standard_t(df=5.0, size=(n, n_factors))
    loadings = rng.normal(loc=0.0, scale=0.7, size=(n_factors, N_FEATURES))
    noise = rng.standard_t(df=6.0, size=(n, N_FEATURES)) * 0.6
    X = factors @ loadings + noise
    for j in range(N_FEATURES):
        col = X[:, j]
        if j % 4 == 0:
            X[:, j] = np.sign(col) * np.abs(col) ** 1.5
        elif j % 4 == 1:
            X[:, j] = np.expm1(np.clip(col / 3.0, -2.0, 2.0))
        elif j % 4 == 2:
            X[:, j] = 3.0 * np.tanh(col)
        # j % 4 == 3 keeps the raw heavy-tailed factor value
    return _standardize(X)


def _resolve_covariates(
    n: int, X_base: np.ndarray | None, seed: int
) -> np.ndarray:
    """Use supplied covariate rows when given, else synthesize them."""
    if X_base is not None:
        X = np.asarray(X_base, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != N_FEATURES:
            raise ValueError(
                f"X_base must have shape (n, {N_FEATURES}), got {X.shape}"
            )
        if len(X) < n:
            raise ValueError(f"X_base has {len(X)} rows but n={n} requested")
        return _standardize(X[:n].copy())
    return _synthetic_covariates(n, seed)


def _baseline_mu0(X: np.ndarray, variant: int) -> np.ndarray:
    """Non-linear baseline conversion probability E[Y(0) | X]."""
    if variant == 1:
        g = (
            0.7 * np.tanh(X[:, 0])
            + 0.5 * np.tanh(X[:, 1] - 0.3 * X[:, 2])
            - 0.4 * np.tanh(X[:, 3])
            + 0.3 * X[:, 4] * X[:, 5] / (1.0 + np.abs(X[:, 4] * X[:, 5]))
            + 0.25 * np.sin(X[:, 6] + X[:, 7])
            - 0.2 * np.tanh(X[:, 8])
        )
    elif variant == 2:
        # Confounded DGP shares drivers with the propensity score so that
        # naive difference-in-means is badly biased.
        g = (
            0.9 * np.tanh(X[:, 0])
            + 0.6 * np.tanh(X[:, 1])
            - 0.5 * np.tanh(X[:, 2])
            + 0.4 * X[:, 3] * X[:, 4] / (1.0 + np.abs(X[:, 3] * X[:, 4]))
            + 0.3 * np.sin(X[:, 5] + 0.5 * X[:, 6])
            - 0.25 * np.tanh(X[:, 7])
        )
    else:
        # Sparse-CATE DGP: all 12 covariates drive the baseline.
        g = (
            0.5 * np.tanh(X[:, 0])
            + 0.4 * np.tanh(X[:, 1] + X[:, 2])
            - 0.35 * np.tanh(X[:, 3])
            + 0.3 * X[:, 4] * X[:, 5] / (1.0 + np.abs(X[:, 4] * X[:, 5]))
            + 0.25 * np.sin(X[:, 6])
            - 0.2 * np.tanh(X[:, 7] - X[:, 8])
            + 0.15 * X[:, 9] * X[:, 10] / (1.0 + np.abs(X[:, 9] * X[:, 10]))
            - 0.1 * np.tanh(X[:, 11])
        )
    scale = expit(g)
    mu0 = BASE_RATE * scale / max(float(np.mean(scale)), 1e-12)
    return np.asarray(np.clip(mu0, 0.001, 0.6))


def _persuadability_score(X: np.ndarray) -> np.ndarray:
    """Scalar non-linear score whose quantiles define CATE regions."""
    return np.asarray(
        0.55 * np.tanh(X[:, 0])
        + 0.35 * np.tanh(X[:, 1] + 0.4 * X[:, 2])
        - 0.30 * np.tanh(X[:, 3] * X[:, 4] / (1.0 + np.abs(X[:, 3] * X[:, 4])))
        + 0.25 * np.tanh(X[:, 5] - 0.5 * X[:, 6])
        + 0.20 * np.sin(X[:, 7] + 0.3 * X[:, 8])
    )


def _tau_dgp1(X: np.ndarray) -> np.ndarray:
    """Sleeping-dogs CATE: ~55% positive, ~25% near-zero, ~20% negative.

    Region membership is fixed by the 20th/45th percentiles of the
    persuadability score, so the population shares are exact by
    construction. Magnitudes vary smoothly inside each region.
    """
    s = _persuadability_score(X)
    q20, q45 = np.quantile(s, [0.20, 0.45])
    smin, smax = float(s.min()), float(s.max())
    span = max(smax - smin, 1e-12)

    tau = np.empty(len(X), dtype=np.float64)
    neg = s <= q20
    mid = (s > q20) & (s <= q45)
    pos = s > q45

    # Strictly negative sleeping dogs: -0.010 .. -0.004.
    u_neg = (s[neg] - smin) / span
    tau[neg] = -(0.004 + 0.006 * u_neg)
    # Near-zero band: tiny non-negative effects in [0, ~0.0016] so that
    # strictly negative tau is exactly the 20% sleeping-dog region.
    center = 0.5 * (q20 + q45)
    width = max(q45 - q20, 1e-12)
    tau[mid] = 0.0008 * (1.0 + np.tanh(4.0 * (s[mid] - center) / width))
    # Positive persuadables: +0.004 .. +0.012.
    pmax = max(float(s[pos].max()), q45 + 1e-12)
    u_pos = (s[pos] - q45) / max(pmax - q45, 1e-12)
    tau[pos] = 0.004 + 0.008 * u_pos
    return tau


def _tau_dgp2(X: np.ndarray) -> np.ndarray:
    """Moderate heterogeneous CATE for the confounded observational DGP."""
    return np.asarray(
        0.006 * np.tanh(X[:, 0])
        + 0.004 * (X[:, 1] > 0.5)
        - 0.003 * np.tanh(X[:, 2])
        + 0.002 * X[:, 3] * X[:, 4] / (1.0 + np.abs(X[:, 3] * X[:, 4]))
    )


def _tau_dgp3(X: np.ndarray) -> np.ndarray:
    """Sparse CATE driven only by f0, f1, f2; all 12 drive mu0."""
    return np.asarray(
        0.009 * (X[:, 0] > 0.4)
        + 0.006 * (X[:, 1] * X[:, 2] > 0.3)
        - 0.004 * (X[:, 2] < -0.6)
        + 0.001 * np.tanh(X[:, 0] - X[:, 1])
    )


def _propensity_dgp2(X: np.ndarray) -> np.ndarray:
    """Confounded observational propensity in [0.10, 0.90]."""
    alpha = np.array(
        [1.1, -0.9, 0.8, -0.7, 0.6, -0.5, 0.4, -0.3, 0.3, -0.2, 0.2, -0.15]
    )
    logit_e = -0.3 + X @ alpha
    return np.asarray(np.clip(expit(logit_e), 0.10, 0.90))


def _assemble(
    name: str,
    X: np.ndarray,
    e: np.ndarray,
    tau: np.ndarray,
    variant: int,
    seed: int,
) -> SemiSyntheticDGP:
    rng = np.random.default_rng(seed + 1000)
    mu0 = _baseline_mu0(X, variant)
    mu1 = np.clip(mu0 + tau, 0.001, 0.95)
    W = rng.binomial(1, e).astype(np.int64)
    p_obs = np.where(W == 1, mu1, mu0)
    y = rng.binomial(1, p_obs).astype(np.int64)
    return SemiSyntheticDGP(
        X=X,
        W=W,
        y=y,
        tau_true=tau,
        mu0_true=mu0,
        mu1_true=mu1,
        propensity_true=e,
        name=name,
    )


def generate_dgp1_sleeping_dogs(
    n: int,
    X_base: np.ndarray | None = None,
    seed: int = 42,
) -> SemiSyntheticDGP:
    """Randomized 85/15 DGP with ~55% positive / ~25% near-zero / ~20%
    strictly negative ('sleeping dogs') CATE regions."""
    X = _resolve_covariates(n, X_base, seed)
    e = np.full(n, 0.85)
    return _assemble("dgp1_sleeping_dogs", X, e, _tau_dgp1(X), 1, seed)


def generate_dgp2_confounded(
    n: int,
    X_base: np.ndarray | None = None,
    seed: int = 42,
) -> SemiSyntheticDGP:
    """Observational DGP with covariate-dependent propensity in [0.10, 0.90]
    that induces large naive difference-in-means bias while preserving
    positivity/overlap."""
    X = _resolve_covariates(n, X_base, seed + 7)
    e = _propensity_dgp2(X)
    return _assemble("dgp2_confounded", X, e, _tau_dgp2(X), 2, seed)


def generate_dgp3_sparse_cate(
    n: int,
    X_base: np.ndarray | None = None,
    seed: int = 42,
) -> SemiSyntheticDGP:
    """Randomized DGP where only f0/f1/f2 drive tau(X) while all 12
    covariates drive the baseline outcome."""
    X = _resolve_covariates(n, X_base, seed + 13)
    e = np.full(n, 0.5)
    return _assemble("dgp3_sparse_cate", X, e, _tau_dgp3(X), 3, seed)


def generate_dgp(
    name: str,
    n: int,
    X_base: np.ndarray | None = None,
    seed: int = 42,
) -> SemiSyntheticDGP:
    """Dispatch by DGP name."""
    if name == "dgp1_sleeping_dogs":
        return generate_dgp1_sleeping_dogs(n, X_base, seed)
    if name == "dgp2_confounded":
        return generate_dgp2_confounded(n, X_base, seed)
    if name == "dgp3_sparse_cate":
        return generate_dgp3_sparse_cate(n, X_base, seed)
    raise ValueError(f"Unknown DGP {name!r}")


DGP_GENERATORS = {
    "dgp1_sleeping_dogs": generate_dgp1_sleeping_dogs,
    "dgp2_confounded": generate_dgp2_confounded,
    "dgp3_sparse_cate": generate_dgp3_sparse_cate,
}


def naive_diff_in_means(dgp: SemiSyntheticDGP) -> float:
    """Unadjusted difference in means (biased under confounding)."""
    return float(np.mean(dgp.y[dgp.W == 1]) - np.mean(dgp.y[dgp.W == 0]))


def true_ate(dgp: SemiSyntheticDGP) -> float:
    """Population ATE = mean of true CATE over the covariate sample."""
    return float(np.mean(dgp.tau_true))
