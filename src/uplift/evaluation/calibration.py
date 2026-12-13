"""Uplift calibration across quantile bins."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class UpliftCalibrationBin:
    """Statistics for one quantile calibration bin."""

    bin_index: int
    n_samples: int
    n_treated: int
    n_control: int
    mean_predicted_uplift: float
    observed_uplift: float
    treated_rate: float
    control_rate: float
    calibration_gap: float


def compute_uplift_calibration(
    y_true: np.ndarray | pd.Series,
    treatment: np.ndarray | pd.Series,
    predicted_uplift: np.ndarray | pd.Series,
    n_bins: int = 5,
) -> list[UpliftCalibrationBin]:
    """Evaluate alignment between predicted CATE and observed randomized lift across bins."""
    y = np.asarray(y_true, dtype=int)
    W = np.asarray(treatment, dtype=int)
    tau = np.asarray(predicted_uplift, dtype=np.float64)

    # Stable rank splits preserve counts even for discrete, tied scores.
    results: list[UpliftCalibrationBin] = []
    for i, in_bin in enumerate(np.array_split(np.argsort(tau, kind="stable"), n_bins)):
        n_bin = len(in_bin)
        if n_bin == 0:
            continue

        y_b = y[in_bin]
        W_b = W[in_bin]
        n_t = int(np.sum(W_b == 1))
        n_c = int(np.sum(W_b == 0))

        p_t = float(np.mean(y_b[W_b == 1])) if n_t > 0 else float("nan")
        p_c = float(np.mean(y_b[W_b == 0])) if n_c > 0 else float("nan")
        obs_lift = p_t - p_c

        pred_mean = float(np.mean(tau[in_bin]))
        gap = abs(pred_mean - obs_lift)

        results.append(
            UpliftCalibrationBin(
                bin_index=i + 1,
                n_samples=n_bin,
                n_treated=n_t,
                n_control=n_c,
                mean_predicted_uplift=pred_mean,
                observed_uplift=obs_lift,
                treated_rate=p_t,
                control_rate=p_c,
                calibration_gap=gap,
            )
        )

    return results
