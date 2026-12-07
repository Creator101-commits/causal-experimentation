"""Statistical power analysis and minimum detectable effect calculations."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class PowerResult:
    """Result of power or sample size calculation."""

    baseline_rate: float
    target_rate: float
    mde_absolute: float
    mde_relative: float
    alpha: float
    power: float
    n_control: int
    n_treated: int
    total_sample_size: int


class PowerCalculator:
    """Calculations for prospective experiment power and sample size."""

    @staticmethod
    def calculate_sample_size(
        baseline_rate: float,
        mde_absolute: float,
        alpha: float = 0.05,
        power: float = 0.80,
        treatment_ratio: float = 0.85,
    ) -> PowerResult:
        """Calculate required sample size for unequal allocation.

        Parameters
        ----------
        baseline_rate : float
            Control group conversion rate (e.g. 0.04).
        mde_absolute : float
            Minimum absolute risk difference to detect (e.g. 0.005).
        alpha : float, default=0.05
            Significance level (two-sided).
        power : float, default=0.80
            Statistical power (1 - beta).
        treatment_ratio : float, default=0.85
            Fraction of total traffic assigned to treatment.
        """
        p0 = baseline_rate
        p1 = baseline_rate + mde_absolute
        if not 0 < alpha < 1 or not 0.5 < power < 1 or not 0 < treatment_ratio < 1:
            raise ValueError("Require alpha and allocation in (0, 1), and power in (0.5, 1).")
        if mde_absolute == 0:
            raise ValueError("mde_absolute must be nonzero.")
        if not (0.0 < p0 < 1.0 and 0.0 < p1 < 1.0):
            raise ValueError("Baseline and target conversion rates must be strictly within (0, 1).")

        z_alpha = float(stats.norm.ppf(1.0 - alpha / 2.0))
        z_beta = float(stats.norm.ppf(power))

        # Allocation ratio r = n1 / n0
        r = treatment_ratio / (1.0 - treatment_ratio)
        p_bar = (p0 + r * p1) / (1.0 + r)
        v_null = (1.0 + 1.0 / r) * p_bar * (1.0 - p_bar)
        v_alt = p0 * (1.0 - p0) + (p1 * (1.0 - p1)) / r

        delta = abs(p1 - p0)
        n0 = ((z_alpha * math.sqrt(v_null) + z_beta * math.sqrt(v_alt)) / delta) ** 2
        n_control = math.ceil(n0)
        n_treated = math.ceil(n_control * r)

        return PowerResult(
            baseline_rate=p0,
            target_rate=p1,
            mde_absolute=mde_absolute,
            mde_relative=mde_absolute / p0,
            alpha=alpha,
            power=power,
            n_control=n_control,
            n_treated=n_treated,
            total_sample_size=n_control + n_treated,
        )

    @staticmethod
    def calculate_power(
        n_control: int,
        n_treated: int,
        baseline_rate: float,
        mde_absolute: float,
        alpha: float = 0.05,
    ) -> float:
        """Calculate achieved statistical power given fixed sample sizes."""
        if n_control <= 0 or n_treated <= 0:
            raise ValueError("Sample sizes must be positive integers.")

        p0 = baseline_rate
        p1 = baseline_rate + mde_absolute
        if not 0 < alpha < 1 or not (0 < p0 < 1 and 0 < p1 < 1):
            raise ValueError("alpha and outcome probabilities must be in (0, 1).")
        r = n_treated / n_control
        p_bar = (n_control * p0 + n_treated * p1) / (n_control + n_treated)

        v_null = (1.0 + 1.0 / r) * p_bar * (1.0 - p_bar)
        v_alt = p0 * (1.0 - p0) + (p1 * (1.0 - p1)) / r

        z_alpha = float(stats.norm.ppf(1.0 - alpha / 2.0))
        delta = abs(p1 - p0)

        mean = delta * math.sqrt(n_control) / math.sqrt(v_alt)
        critical = z_alpha * math.sqrt(v_null / v_alt)
        return float(stats.norm.sf(critical - mean) + stats.norm.cdf(-critical - mean))

    @staticmethod
    def calculate_mde(
        n_control: int,
        n_treated: int,
        baseline_rate: float,
        alpha: float = 0.05,
        power: float = 0.80,
    ) -> float:
        """Calculate minimum detectable effect (MDE) given fixed sample sizes."""
        z_alpha = float(stats.norm.ppf(1.0 - alpha / 2.0))
        z_beta = float(stats.norm.ppf(power))
        if n_control <= 0 or n_treated <= 0 or not 0 < baseline_rate < 1:
            raise ValueError("Require positive sample sizes and baseline_rate in (0, 1).")
        if not 0 < alpha < 1 or not 0.5 < power < 1:
            raise ValueError("Require alpha in (0, 1) and power in (0.5, 1).")
        r = n_treated / n_control

        # Approximate variance under baseline
        var_approx = baseline_rate * (1.0 - baseline_rate) * (1.0 + 1.0 / r)
        se = math.sqrt(var_approx / n_control)
        return float((z_alpha + z_beta) * se)


def allocation_efficiency_curve(
    treatment_ratios: tuple[float, ...] | list[float] | np.ndarray,
    baseline_rate: float,
    mde_absolute: float,
    alpha: float = 0.05,
    power: float = 0.80,
) -> dict[str, object]:
    """Required total sample size vs treatment allocation ratio.

    For a two-proportion z-test the variance of the difference scales as
    ``1 / (p_treat * (1 - p_treat))``, so the 85/15 Criteo split carries a
    ``0.25 / (0.85 * 0.15) = 1.96x`` variance penalty relative to a 50/50
    split. Returns per-ratio ``variance_factor`` (relative to balanced),
    ``efficiency`` (``p(1-p)/0.25``), and ``total_n``.
    """
    ratios = np.asarray(list(treatment_ratios), dtype=np.float64)
    if np.any((ratios <= 0) | (ratios >= 1)):
        raise ValueError("treatment ratios must lie strictly within (0, 1).")
    ref = PowerCalculator.calculate_sample_size(
        baseline_rate, mde_absolute, alpha=alpha, power=power,
        treatment_ratio=0.5,
    )
    var_factor = 0.25 / (ratios * (1.0 - ratios))
    total_n = np.array(
        [
            PowerCalculator.calculate_sample_size(
                baseline_rate, mde_absolute, alpha=alpha, power=power,
                treatment_ratio=float(r),
            ).total_sample_size
            for r in ratios
        ],
        dtype=np.float64,
    )
    return {
        "treatment_ratio": ratios,
        "variance_factor": var_factor,
        "efficiency": ratios * (1.0 - ratios) / 0.25,
        "total_n": total_n,
        "balanced_total_n": float(ref.total_sample_size),
    }


def monte_carlo_power(
    baseline_rate: float,
    mde_absolute: float,
    n_control: int,
    n_treated: int,
    alpha: float = 0.05,
    n_sims: int = 2000,
    seed: int = 0,
) -> dict[str, float]:
    """Empirical power of the pooled two-proportion z-test by simulation.

    Draws ``n_sims`` independent experiments under the alternative
    (control rate ``baseline_rate``, treated rate
    ``baseline_rate + mde_absolute``) and returns the rejection rate at
    ``alpha`` plus the standard error of that rate.
    """
    if n_control <= 0 or n_treated <= 0 or n_sims <= 0:
        raise ValueError("Sample sizes and n_sims must be positive.")
    p0 = float(baseline_rate)
    p1 = float(baseline_rate + mde_absolute)
    if not (0.0 < p0 < 1.0 and 0.0 < p1 < 1.0):
        raise ValueError("Rates must lie strictly within (0, 1).")
    rng = np.random.default_rng(seed)
    z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))
    reject = 0
    for _ in range(n_sims):
        c0 = rng.binomial(n_control, p0)
        c1 = rng.binomial(n_treated, p1)
        phat0 = c0 / n_control
        phat1 = c1 / n_treated
        p_pool = (c0 + c1) / (n_control + n_treated)
        se = math.sqrt(p_pool * (1.0 - p_pool) * (1.0 / n_control + 1.0 / n_treated))
        if se <= 0:
            continue
        z = abs(phat1 - phat0) / se
        if z > z_crit:
            reject += 1
    rate = reject / n_sims
    return {
        "power": float(rate),
        "se": float(math.sqrt(rate * (1.0 - rate) / n_sims)),
        "n_sims": float(n_sims),
        "alpha": float(alpha),
        "mde_absolute": float(mde_absolute),
        "n_control": float(n_control),
        "n_treated": float(n_treated),
    }
