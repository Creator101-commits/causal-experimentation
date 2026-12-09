"""Ground-truth CATE evaluation on semi-synthetic DGPs (strictly out-of-sample)."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats
from sklearn.model_selection import StratifiedShuffleSplit

from uplift.data.semi_synthetic import (
    SemiSyntheticDGP,
    generate_dgp1_sleeping_dogs,
    generate_dgp2_confounded,
    generate_dgp3_sparse_cate,
)


def pehe_score(tau_hat: np.ndarray, tau_true: np.ndarray) -> float:
    """Precision in Estimation of Heterogeneous Effects (RMSE of tau)."""
    t = np.asarray(tau_hat, dtype=np.float64).ravel()
    tt = np.asarray(tau_true, dtype=np.float64).ravel()
    if t.shape != tt.shape:
        raise ValueError("tau_hat and tau_true must be aligned.")
    return float(np.sqrt(np.mean((t - tt) ** 2)))


def ate_bias(tau_hat: np.ndarray, tau_true: np.ndarray) -> float:
    """Bias of the estimated ATE (mean tau) vs true ATE."""
    return float(np.mean(np.asarray(tau_hat).ravel()) - np.mean(np.asarray(tau_true).ravel()))


def cate_ci_coverage(
    tau_hat: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    tau_true: np.ndarray,
) -> float:
    """Fraction of units whose true tau falls inside the predicted CI."""
    th = np.asarray(tau_true, dtype=np.float64).ravel()
    lower = np.asarray(lb, dtype=np.float64).ravel()
    upper = np.asarray(ub, dtype=np.float64).ravel()
    if not (len(th) == len(lower) == len(upper)):
        raise ValueError("Inputs must be aligned.")
    return float(np.mean((th >= lower) & (th <= upper)))


def spearman_cate(tau_hat: np.ndarray, tau_true: np.ndarray) -> float:
    """Spearman rank correlation between estimated and true CATE."""
    th = np.asarray(tau_hat, dtype=np.float64).ravel()
    tt = np.asarray(tau_true, dtype=np.float64).ravel()
    if len(th) < 3:
        return float("nan")
    rho, _ = stats.spearmanr(th, tt)
    return float(rho)


_DGP_GENERATORS = {
    "dgp1_sleeping_dogs": generate_dgp1_sleeping_dogs,
    "dgp2_confounded": generate_dgp2_confounded,
    "dgp3_sparse_cate": generate_dgp3_sparse_cate,
}


def _learner_registry(seed: int = 0) -> dict[str, Any]:
    """Matched GBDT-nuisance learner suite for fair apples-to-apples comparison."""
    from uplift.causal.econml_models import (
        CausalForestDML,
        LinearDML,
        NonParamDML,
        SparseLinearDML,
    )
    from uplift.causal.meta_learners import RLearner, XLearner
    from uplift.models.s_learner import SLearner
    from uplift.models.t_learner import TLearner

    return {
        "S": SLearner(estimator_type="gradient_boosting", random_state=seed),
        "T": TLearner(estimator_type="gradient_boosting", random_state=seed),
        "X": XLearner(n_folds=3, seed=seed),
        "R": RLearner(n_folds=5, seed=seed),
        "LinearDML": LinearDML(random_state=seed),
        "SparseLinearDML": SparseLinearDML(random_state=seed),
        "NonParamDML": NonParamDML(random_state=seed),
        "CausalForestDML": CausalForestDML(random_state=seed, large=False),
    }


def evaluate_one_dgp(
    dgp: SemiSyntheticDGP,
    learner_names: list[str] | None = None,
    seed: int = 0,
    test_size: float = 0.30,
) -> dict[str, dict[str, Any]]:
    """Fit each learner on the 70% train split and score strictly out-of-sample
    on the 30% test split.
    """
    if not (0.05 <= test_size <= 0.50):
        raise ValueError("test_size must lie in [0.05, 0.50].")
    X = np.asarray(dgp.X, dtype=np.float64)
    W = np.asarray(dgp.W).ravel().astype(int)
    y = np.asarray(dgp.y).ravel().astype(int)
    tau_true = np.asarray(dgp.tau_true, dtype=np.float64).ravel()

    # Disjoint stratified train/test split (stratified by W x y when possible, else W).
    strata = W * 2 + (y > 0).astype(int)
    if np.min(np.bincount(strata)) < 2:
        strata = W
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    tr_idx, te_idx = next(splitter.split(X, strata))
    assert len(set(tr_idx.tolist()) & set(te_idx.tolist())) == 0

    X_tr, W_tr, y_tr = X[tr_idx], W[tr_idx], y[tr_idx]
    X_te, tau_true_te = X[te_idx], tau_true[te_idx]

    registry = _learner_registry(seed=seed)
    names = learner_names or list(registry.keys())
    out: dict[str, dict[str, Any]] = {}
    for name in names:
        learner = registry[name]
        try:
            learner.fit(X_tr, W_tr, y_tr)
            tau_hat_te = np.asarray(learner.predict_uplift(X_te), dtype=np.float64).ravel()
            row: dict[str, Any] = {
                "pehe": pehe_score(tau_hat_te, tau_true_te),
                "ate_bias": ate_bias(tau_hat_te, tau_true_te),
                "spearman": spearman_cate(tau_hat_te, tau_true_te),
                "mean_tau_hat": float(np.mean(tau_hat_te)),
                "mean_tau_true": float(np.mean(tau_true_te)),
                "n_train": int(len(tr_idx)),
                "n_test": int(len(te_idx)),
                "out_of_sample": True,
            }
            # Held-out CI coverage only when the model produces non-degenerate intervals.
            if hasattr(learner, "predict_interval"):
                try:
                    lb, ub = learner.predict_interval(X_te, alpha=0.05)
                    width = float(np.mean(ub - lb))
                    if width > 1e-12:
                        row["ci_coverage"] = cate_ci_coverage(tau_hat_te, lb, ub, tau_true_te)
                        row["ci_width"] = width
                    else:
                        row["ci_coverage"] = None
                        row["ci_width"] = None
                except Exception:
                    row["ci_coverage"] = None
                    row["ci_width"] = None
            out[name] = row
        except Exception as exc:  # record failure, do not silently pass
            out[name] = {"error": str(exc)}
    return out


def evaluate_semi_synthetic_suite(
    X_base: np.ndarray | None = None,
    n_rows: int = 20000,
    seed: int = 42,
    learner_names: list[str] | None = None,
    test_size: float = 0.30,
) -> dict[str, object]:
    """Run all learners across all 3 DGPs strictly out-of-sample and return a nested report."""
    results: dict[str, dict[str, dict[str, Any]]] = {}
    for name, gen in _DGP_GENERATORS.items():
        dgp = gen(n=n_rows, X_base=X_base, seed=seed)
        results[name] = evaluate_one_dgp(
            dgp, learner_names=learner_names, seed=seed, test_size=test_size
        )
    return {
        "n_rows": int(n_rows),
        "test_size": float(test_size),
        "evaluation_split": "out_of_sample_70_30",
        "base_learner_family": "HistGradientBoosting (matched across S/T/X/R/DML/CF)",
        "seed": int(seed),
        "dgps": list(_DGP_GENERATORS.keys()),
        "learners": list(results[list(results)[0]].keys()) if results else [],
        "results": results,
    }
