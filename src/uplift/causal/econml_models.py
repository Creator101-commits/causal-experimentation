"""EconML Double/Debiased ML wrappers exposing a BaseUpliftLearner API."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from uplift.models.base import BaseUpliftLearner, fit_binary_model, positive_probability


def _default_clf(seed: int = 0) -> Any:
    return HistGradientBoostingClassifier(max_iter=100, random_state=seed)


def _default_reg(seed: int = 0) -> Any:
    return HistGradientBoostingRegressor(max_iter=100, random_state=seed)


class _EconMLBase(BaseUpliftLearner):
    """Shared plumbing for EconML wrappers."""

    def __init__(self, random_state: int = 42, n_splits: int = 2) -> None:
        super().__init__()
        self.random_state = random_state
        self.n_splits = n_splits
        self.model_: Any = None
        self._mu0_model: Any = None
        self.feature_importances_: np.ndarray | None = None

    def _build(self, X: np.ndarray) -> Any:  # pragma: no cover - overridden
        raise NotImplementedError

    def fit(
        self,
        X: np.ndarray | pd.DataFrame,
        treatment: np.ndarray | pd.Series,
        y: np.ndarray | pd.Series,
    ) -> _EconMLBase:
        X_arr, W_arr, y_arr = self._prepare_inputs(X, treatment, y)
        assert W_arr is not None and y_arr is not None
        # EconML wants float32 for memory safety on large frames.
        X32 = np.asarray(X_arr, dtype=np.float32)
        Wf = W_arr.astype(np.float32)
        yf = y_arr.astype(np.float32)
        model = self._build(X32)
        model.fit(yf, Wf, X=X32, W=None)
        self.model_ = model

        # Fit calibrated baseline control outcome model mu0(X) = E[Y(0) | X]
        # so predict_outcomes returns valid probabilities (mu0, mu0 + tau)
        # rather than uncalibrated (-0.5*tau, +0.5*tau).
        ctrl = W_arr == 0
        self._mu0_model = fit_binary_model(
            _default_clf(self.random_state),
            X_arr[ctrl],
            y_arr[ctrl],
        )
        self._extract_feature_importances()
        self.is_fitted_ = True
        return self

    def _extract_feature_importances(self) -> None:
        m = self.model_
        fi = getattr(m, "feature_importances_", None)
        if fi is not None:
            self.feature_importances_ = np.asarray(fi, dtype=np.float64)

    def predict_uplift(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        self._check_is_fitted()
        X_arr, _, _ = self._prepare_inputs(X)
        X32 = np.asarray(X_arr, dtype=np.float32)
        return np.asarray(self.model_.effect(X32), dtype=np.float64).ravel()

    def predict_interval(
        self, X: np.ndarray | pd.DataFrame, alpha: float = 0.05
    ) -> tuple[np.ndarray, np.ndarray]:
        self._check_is_fitted()
        X_arr, _, _ = self._prepare_inputs(X)
        X32 = np.asarray(X_arr, dtype=np.float32)
        try:
            lb, ub = self.model_.effect_interval(X32, alpha=alpha)
        except (AttributeError, ValueError):
            # Some final learners (e.g. a generic NonParamDML model_final)
            # expose only point estimates; fall back to a degenerate interval
            # at the point estimate rather than failing the whole pipeline.
            tau = self.predict_uplift(X_arr)
            return tau.copy(), tau.copy()
        return np.asarray(lb, dtype=np.float64).ravel(), np.asarray(ub, dtype=np.float64).ravel()

    def predict_outcomes(
        self, X: np.ndarray | pd.DataFrame
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return calibrated ``(clip(mu0, eps, 1-eps), clip(mu0 + tau, eps, 1-eps))``."""
        self._check_is_fitted()
        X_arr, _, _ = self._prepare_inputs(X)
        tau = self.predict_uplift(X_arr)
        mu0_raw = positive_probability(self._mu0_model, X_arr)
        eps = 1e-6
        mu0 = np.clip(mu0_raw, eps, 1.0 - eps)
        mu1 = np.clip(mu0 + tau, eps, 1.0 - eps)
        return np.asarray(mu0, dtype=np.float64), np.asarray(mu1, dtype=np.float64)


class LinearDMLModel(_EconMLBase):
    """EconML LinearDML with gradient-boosted nuisance models."""

    def _build(self, X: np.ndarray) -> Any:
        from econml.dml import LinearDML

        return LinearDML(
            model_y=_default_reg(self.random_state),
            model_t=_default_clf(self.random_state),
            random_state=self.random_state,
            cv=self.n_splits,
            discrete_treatment=True,
        )


class SparseLinearDMLModel(_EconMLBase):
    """EconML SparseLinearDML for high-dimensional sparse CATE."""

    def _build(self, X: np.ndarray) -> Any:
        from econml.dml import SparseLinearDML

        return SparseLinearDML(
            model_y=_default_reg(self.random_state),
            model_t=_default_clf(self.random_state),
            random_state=self.random_state,
            cv=self.n_splits,
            featurizer=None,
            alpha=0.01,
            discrete_treatment=True,
        )


class NonParamDMLModel(_EconMLBase):
    """EconML NonParamDML with gradient-boosted nuisances."""

    def _build(self, X: np.ndarray) -> Any:
        from econml.dml import NonParamDML

        return NonParamDML(
            model_y=_default_reg(self.random_state),
            model_t=_default_clf(self.random_state),
            model_final=HistGradientBoostingRegressor(
                max_iter=100, random_state=self.random_state
            ),
            random_state=self.random_state,
            cv=self.n_splits,
            discrete_treatment=True,
        )


class CausalForestDMLModel(_EconMLBase):
    """EconML CausalForestDML with honest inference and CIs."""

    def __init__(
        self, random_state: int = 42, n_splits: int = 2, large: bool = False
    ) -> None:
        super().__init__(random_state=random_state, n_splits=n_splits)
        self.large = large

    def _build(self, X: np.ndarray) -> Any:
        from econml.dml import CausalForestDML

        n = X.shape[0]
        if self.large or n > 20000:
            return CausalForestDML(
                model_y=_default_reg(self.random_state),
                model_t=_default_clf(self.random_state),
                n_estimators=400,
                max_samples=0.2,
                min_samples_leaf=500,
                honest=True,
                inference=True,
                random_state=self.random_state,
                cv=self.n_splits,
                discrete_treatment=True,
            )
        return CausalForestDML(
            model_y=_default_reg(self.random_state),
            model_t=_default_clf(self.random_state),
            n_estimators=200,
            max_samples=0.5,
            min_samples_leaf=20,
            honest=True,
            inference=True,
            random_state=self.random_state,
            cv=self.n_splits,
            discrete_treatment=True,
        )


# Convenience aliases used by the evaluation suite and CLI.
LinearDML = LinearDMLModel
SparseLinearDML = SparseLinearDMLModel
NonParamDML = NonParamDMLModel
CausalForestDML = CausalForestDMLModel
