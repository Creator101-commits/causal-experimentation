"""Ground-truth CATE evaluation on semi-synthetic DGPs."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats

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


def _learner_registry() -> dict[str, Any]:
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
        "S": SLearner(),
        "T": TLearner(),
        "X": XLearner(n_folds=3, seed=0),
        "R": RLearner(n_folds=5, seed=0),
        "LinearDML": LinearDML(random_state=0),
        "SparseLinearDML": SparseLinearDML(random_state=0),
        "NonParamDML": NonParamDML(random_state=0),
        "CausalForestDML": CausalForestDML(random_state=0, large=False),
    }


def evaluate_one_dgp(
    dgp: SemiSyntheticDGP,
    learner_names: list[str] | None = None,
    seed: int = 0,
) -> dict[str, dict[str, float]]:
    """Fit each learner on a DGP and score CATE recovery vs tau_true."""
    X = np.asarray(dgp.X, dtype=np.float64)
    W = np.asarray(dgp.W).ravel().astype(int)
    y = np.asarray(dgp.y).ravel().astype(float)
    tau_true = np.asarray(dgp.tau_true, dtype=np.float64).ravel()

    registry = _learner_registry()
    names = learner_names or list(registry.keys())
    out: dict[str, dict[str, Any]] = {}
    for name in names:
        learner = registry[name]
        try:
            learner.fit(X, W, y)
            tau_hat = learner.predict_uplift(X)
            row: dict[str, Any] = {
                "pehe": pehe_score(tau_hat, tau_true),
                "ate_bias": ate_bias(tau_hat, tau_true),
                "spearman": spearman_cate(tau_hat, tau_true),
                "mean_tau_hat": float(np.mean(tau_hat)),
                "mean_tau_true": float(np.mean(tau_true)),
            }
            # CI coverage where the model exposes predict_interval.
            if hasattr(learner, "predict_interval"):
                try:
                    lb, ub = learner.predict_interval(X, alpha=0.05)
                    row["ci_coverage"] = cate_ci_coverage(tau_hat, lb, ub, tau_true)
                    row["ci_width"] = float(np.mean(ub - lb))
                except Exception:
                    row["ci_coverage"] = float("nan")
            out[name] = row
        except Exception as exc:  # record failure, do not silently pass
            out[name] = {"error": str(exc)}
    return out


def evaluate_semi_synthetic_suite(
    X_base: np.ndarray | None = None,
    n_rows: int = 20000,
    seed: int = 42,
    learner_names: list[str] | None = None,
) -> dict[str, object]:
    """Run all learners across all 3 DGPs and return a nested report."""
    results: dict[str, dict[str, dict[str, float]]] = {}
    for name, gen in _DGP_GENERATORS.items():
        dgp = gen(n=n_rows, X_base=X_base, seed=seed)
        results[name] = evaluate_one_dgp(dgp, learner_names=learner_names, seed=seed)
    return {
        "n_rows": int(n_rows),
        "seed": int(seed),
        "dgps": list(_DGP_GENERATORS.keys()),
        "learners": list(results[list(results)[0]].keys()) if results else [],
        "results": results,
    }
