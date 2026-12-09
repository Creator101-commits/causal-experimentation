"""X-learner and R-learner meta-learners on top of BaseUpliftLearner."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold

from uplift.models.base import BaseUpliftLearner, fit_binary_model, positive_probability
from uplift.models.baselines import OutcomeOnlyLearner
from uplift.models.doubly_robust import DoublyRobustLearner
from uplift.models.s_learner import SLearner
from uplift.models.t_learner import TLearner

__all__ = [
    "SLearner",
    "TLearner",
    "DoublyRobustLearner",
    "OutcomeOnlyLearner",
    "XLearner",
    "RLearner",
]


def _calibrated_outcomes_from_tau(
    mu0_raw: np.ndarray,
    tau: np.ndarray,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Return calibrated ``(mu0, mu1)`` anchored on ``mu0_raw`` with ``mu1 - mu0 == tau``.

    When ``|tau| <= 1 - 2*eps``, shifts ``mu0`` only as needed to keep both
    ``mu0`` and ``mu1 = mu0 + tau`` strictly inside ``[eps, 1 - eps]`` while
    preserving exact ``mu1 - mu0 == tau``.
    """
    m0 = np.asarray(mu0_raw, dtype=np.float64).ravel()
    t = np.asarray(tau, dtype=np.float64).ravel()
    lo = np.maximum(eps, eps - t)
    hi = np.minimum(1.0 - eps, 1.0 - eps - t)
    feasible = lo <= hi
    mu0 = np.where(
        feasible,
        np.clip(m0, np.minimum(lo, hi), np.maximum(lo, hi)),
        np.clip(m0, eps, 1.0 - eps),
    )
    mu1 = mu0 + t
    return np.asarray(mu0, dtype=np.float64), np.asarray(mu1, dtype=np.float64)


class XLearner(BaseUpliftLearner):
    """X-learner (Kunzel et al. 2019) for imbalanced treatment arms.

    Fits arm-specific outcome models ``mu0, mu1``, imputes treatment
    effects ``D1 = y1 - mu0(x1)`` and ``D0 = mu1(x0) - y0``, fits
    ``tau1, tau0`` on each, then blends with propensity weighting
    ``tau = e * tau0 + (1 - e) * tau1``.
    """

    def __init__(
        self,
        outcome_model: Any | None = None,
        effect_model: Any | None = None,
        propensity_model: Any | None = None,
        n_folds: int = 3,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.outcome_model = outcome_model
        self.effect_model = effect_model
        self.propensity_model = propensity_model
        self.n_folds = n_folds
        self.seed = seed
        self._mu0: Any = None
        self._mu1: Any = None
        self._tau0: Any = None
        self._tau1: Any = None
        self._e_model: Any = None

    def fit(
        self,
        X: np.ndarray | pd.DataFrame,
        treatment: np.ndarray | pd.Series,
        y: np.ndarray | pd.Series,
    ) -> XLearner:
        X_arr, W_arr, y_arr = self._prepare_inputs(X, treatment, y)
        assert W_arr is not None and y_arr is not None
        W = W_arr.astype(int)
        # Always clone supplied estimators so arm models never alias one another.
        self._mu0 = (
            clone(self.outcome_model)
            if self.outcome_model is not None
            else self._default_outcome(self.seed)
        )
        self._mu1 = (
            clone(self.outcome_model)
            if self.outcome_model is not None
            else self._default_outcome(self.seed + 1)
        )
        self._tau0 = (
            clone(self.effect_model) if self.effect_model is not None else Ridge(alpha=1.0)
        )
        self._tau1 = (
            clone(self.effect_model) if self.effect_model is not None else Ridge(alpha=1.0)
        )
        self._e_model = (
            clone(self.propensity_model)
            if self.propensity_model is not None
            else LogisticRegression(max_iter=1000, random_state=self.seed)
        )

        idx0 = W == 0
        idx1 = W == 1
        self._mu0 = fit_binary_model(self._mu0, X_arr[idx0], y_arr[idx0])
        self._mu1 = fit_binary_model(self._mu1, X_arr[idx1], y_arr[idx1])
        self._e_model.fit(X_arr, W)

        mu0_all = positive_probability(self._mu0, X_arr)
        mu1_all = positive_probability(self._mu1, X_arr)
        # Imputed effects on each arm.
        d1 = y_arr[idx1] - mu0_all[idx1]
        d0 = mu1_all[idx0] - y_arr[idx0]
        self._tau1.fit(X_arr[idx1], d1)
        self._tau0.fit(X_arr[idx0], d0)
        self.is_fitted_ = True
        return self

    def predict_outcomes(
        self, X: np.ndarray | pd.DataFrame
    ) -> tuple[np.ndarray, np.ndarray]:
        self._check_is_fitted()
        X_arr, _, _ = self._prepare_inputs(X)
        mu0_raw = positive_probability(self._mu0, X_arr)
        tau = self.predict_uplift(X_arr)
        return _calibrated_outcomes_from_tau(mu0_raw, tau)

    def predict_uplift(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        self._check_is_fitted()
        X_arr, _, _ = self._prepare_inputs(X)
        tau0 = self._tau0.predict(X_arr)
        tau1 = self._tau1.predict(X_arr)
        e = self._e_model.predict_proba(X_arr)[:, 1]
        return np.asarray(e * tau0 + (1.0 - e) * tau1, dtype=np.float64)

    @staticmethod
    def _default_outcome(seed: int = 0) -> Any:
        return HistGradientBoostingClassifier(max_iter=100, random_state=seed)


class RLearner(BaseUpliftLearner):
    """R-learner (Nie & Wager 2021) minimizing the Robinson R-loss.

    Cross-fits ``m_hat(X) = E[Y|X]`` and ``e_hat(X) = E[W|X]`` out-of-fold,
    then regresses the transformed outcome ``(Y - m)/(W - e)`` weighted by
    ``(W - e)^2`` to recover ``tau(X)``.
    """

    def __init__(
        self,
        outcome_model: Any | None = None,
        propensity_model: Any | None = None,
        effect_model: Any | None = None,
        n_folds: int = 5,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.outcome_model = outcome_model
        self.propensity_model = propensity_model
        self.effect_model = effect_model
        self.n_folds = n_folds
        self.seed = seed
        self._tau_model: Any = None
        self._mu0_model: Any = None
        self._m_oof: np.ndarray | None = None
        self._e_oof: np.ndarray | None = None

    def fit(
        self,
        X: np.ndarray | pd.DataFrame,
        treatment: np.ndarray | pd.Series,
        y: np.ndarray | pd.Series,
    ) -> RLearner:
        X_arr, W_arr, y_arr = self._prepare_inputs(X, treatment, y)
        assert W_arr is not None and y_arr is not None
        W = W_arr.astype(int)
        n = len(y_arr)
        n_folds = max(2, min(self.n_folds, n))

        m_hat = np.zeros(n)
        e_hat = np.zeros(n)
        kf = KFold(n_splits=n_folds, shuffle=True, random_state=self.seed)
        for tr, va in kf.split(X_arr):
            m = (
                clone(self.outcome_model)
                if self.outcome_model is not None
                else HistGradientBoostingRegressor(max_iter=100, random_state=self.seed)
            )
            m.fit(X_arr[tr], y_arr[tr].astype(float))
            m_hat[va] = m.predict(X_arr[va])
            e = (
                clone(self.propensity_model)
                if self.propensity_model is not None
                else LogisticRegression(max_iter=1000, random_state=self.seed)
            )
            e.fit(X_arr[tr], W[tr])
            e_hat[va] = e.predict_proba(X_arr[va])[:, 1]
        e_hat = np.clip(e_hat, 0.02, 0.98)

        # R-loss: minimize sum (Y - m - (W - e)*tau(X))^2
        # => weighted regression of (Y-m)/(W-e) with weights (W-e)^2.
        resid = y_arr.astype(float) - m_hat
        diff = W.astype(float) - e_hat
        mask = np.abs(diff) > 1e-3
        pseudo = resid[mask] / diff[mask]
        weights = diff[mask] ** 2
        self._tau_model = (
            clone(self.effect_model)
            if self.effect_model is not None
            else HistGradientBoostingRegressor(max_iter=100, random_state=self.seed)
        )
        self._tau_model.fit(X_arr[mask], pseudo, sample_weight=weights)

        # Fit calibrated baseline control outcome model for predict_outcomes().
        idx0 = W == 0
        self._mu0_model = fit_binary_model(
            HistGradientBoostingClassifier(max_iter=100, random_state=self.seed),
            X_arr[idx0],
            y_arr[idx0],
        )
        self._m_oof = m_hat
        self._e_oof = e_hat
        self.is_fitted_ = True
        return self

    def predict_uplift(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        self._check_is_fitted()
        X_arr, _, _ = self._prepare_inputs(X)
        return np.asarray(self._tau_model.predict(X_arr), dtype=np.float64)

    def predict_outcomes(
        self, X: np.ndarray | pd.DataFrame
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return calibrated potential outcomes anchored on control baseline ``mu0(X)``."""
        self._check_is_fitted()
        X_arr, _, _ = self._prepare_inputs(X)
        tau = self.predict_uplift(X_arr)
        mu0_raw = positive_probability(self._mu0_model, X_arr)
        return _calibrated_outcomes_from_tau(mu0_raw, tau)
