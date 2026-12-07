"""Sequential testing: peeking inflation, O'Brien-Fleming, and mSPRT.

Naive repeated significance testing at every look inflates the Type-I
error far above the nominal level. This module provides the classical
O'Brien-Fleming alpha-spending boundary and the always-valid mixture
SPRT (mSPRT) confidence sequence/p-value of Johari, Pekelis & Walsh
(2017), plus a simulator that contrasts naive peeking against both
valid procedures under the A/A null.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class SequentialResult:
    """Outcome of one sequential-monitoring path."""

    rejected: bool
    first_reject_look: int | None
    max_stat: float


def _obf_first_passage_prob(
    boundary: float, n_looks: int, n_grid: int = 320
) -> float:
    """P( exists k : |B(t_k)| > boundary ) for standard Brownian motion.

    The O'Brien-Fleming boundary is constant ``c`` on the score scale
    ``B(t) = Z(t) * sqrt(t)``. ``B`` is observed only at the ``n_looks``
    equally spaced information times, so the score values form a Markov
    chain with independent ``N(0, 1/n_looks)`` increments. The survivor
    density on ``(-c, c)`` is propagated on a grid and the mass leaving
    the band at each look is the first-passage probability.
    """
    K = n_looks
    dt = 1.0 / K
    sd = math.sqrt(dt)
    edges = np.linspace(-boundary, boundary, n_grid + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    # Transition matrix T[j, i] = P(B_{k} in cell j | B_{k-1} = centers[i]).
    # Gaussian CDF differences; rows outside the band are dropped (they
    # are the absorbed/crossed mass).
    z_hi = (edges[1:, None] - centers[None, :]) / sd
    z_lo = (edges[:-1, None] - centers[None, :]) / sd
    trans = stats.norm.cdf(z_hi) - stats.norm.cdf(z_lo)

    mass = np.zeros(n_grid)
    mass[int(np.argmin(np.abs(centers)))] = 1.0
    crossed = 0.0
    for _ in range(K):
        new_mass = trans @ mass
        crossed += float(mass.sum() - new_mass.sum())
        mass = new_mass
    return min(1.0, crossed)


@lru_cache(maxsize=8)
def obrien_fleming_boundaries(
    n_looks: int = 20, alpha: float = 0.05
) -> np.ndarray:
    """Exact O'Brien-Fleming critical values at equally spaced looks.

    Finds the constant score-scale boundary ``c`` whose discrete-time
    first-passage probability equals ``alpha`` (the Lan-DeMets
    O'Brien-Fleming spending rule), then returns the equivalent
    critical values ``c / sqrt(t_k)`` on the standardized Z scale with
    ``t_k = k / n_looks``. Early looks are extremely conservative and
    the final-look boundary relaxes toward the fixed-horizon value.
    """
    if n_looks < 1:
        raise ValueError("n_looks must be positive.")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie in (0, 1).")
    # Bisect the score-scale boundary c: larger c -> smaller crossing prob.
    lo, hi = 1.0, 6.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if _obf_first_passage_prob(mid, n_looks) > alpha:
            lo = mid
        else:
            hi = mid
    c = 0.5 * (lo + hi)
    t = (np.arange(1, n_looks + 1, dtype=np.float64)) / n_looks
    return c / np.sqrt(t)


def _diff_in_means_se(
    y_t: np.ndarray, y_c: np.ndarray
) -> tuple[float, float]:
    """Pooled-proportion z ingredients for one look."""
    n1, n0 = len(y_t), len(y_c)
    if n1 == 0 or n0 == 0:
        return 0.0, 0.0
    p1 = float(np.mean(y_t))
    p0 = float(np.mean(y_c))
    p_pool = (float(np.sum(y_t)) + float(np.sum(y_c))) / (n1 + n0)
    se = math.sqrt(p_pool * (1.0 - p_pool) * (1.0 / n1 + 1.0 / n0))
    return p1 - p0, se


def _unpooled_se(y_t: np.ndarray, y_c: np.ndarray) -> float:
    """Unpooled standard error of the difference in proportions."""
    n1, n0 = len(y_t), len(y_c)
    if n1 < 2 or n0 < 2:
        return float("nan")
    p1 = float(np.mean(y_t))
    p0 = float(np.mean(y_c))
    return math.sqrt(p1 * (1 - p1) / n1 + p0 * (1 - p0) / n0)


def msprt_martingale(
    theta_hat: np.ndarray | list[float],
    se: np.ndarray | list[float],
    tau: float = 0.005,
    theta0: float = 0.0,
) -> np.ndarray:
    """Gaussian-mixture SPRT e-value path for H0: theta = theta0.

    For ``theta_hat_k ~ N(theta, se_k^2)`` and a Gaussian mixing
    distribution ``N(theta0, tau^2)`` over the alternative, the mixture
    likelihood ratio is

        M_k = sqrt(se_k^2 / (se_k^2 + tau^2))
              * exp( (theta_hat_k - theta0)^2 * tau^2
                      / (2 * se_k^2 * (se_k^2 + tau^2)) )

    ``M_k`` is a nonnegative martingale under H0, so ``1 / max_k M_k`` is
    an always-valid p-value and ``{theta0 : max_k M_k(theta0) <= 1/alpha}``
    is an always-valid confidence sequence.
    """
    th = np.asarray(theta_hat, dtype=np.float64)
    s = np.asarray(se, dtype=np.float64)
    if th.shape != s.shape or th.ndim != 1 or len(th) == 0:
        raise ValueError("theta_hat and se must be aligned nonempty vectors.")
    if np.any(~np.isfinite(s)) or np.any(s <= 0):
        raise ValueError("se must be positive and finite at every look.")
    if tau <= 0:
        raise ValueError("tau must be positive.")
    var = s * s
    log_m = 0.5 * np.log(var / (var + tau * tau)) + (
        (th - theta0) ** 2 * tau * tau / (2.0 * var * (var + tau * tau))
    )
    return np.exp(log_m)


def msprt_pvalue(
    theta_hat: np.ndarray | list[float],
    se: np.ndarray | list[float],
    tau: float = 0.005,
    alpha: float = 0.05,
) -> dict[str, float | int | None]:
    """Always-valid mSPRT p-value for H0: theta = 0.

    Returns the p-value ``1 / max_k M_k``, the look attaining the maximum,
    and the running-max statistic.
    """
    m = msprt_martingale(theta_hat, se, tau=tau, theta0=0.0)
    max_m = float(np.max(m))
    argmax = int(np.argmax(m))
    return {
        "p_value": float(min(1.0, 1.0 / max_m)),
        "max_martingale": max_m,
        "first_exceed_look": argmax + 1 if max_m >= 1.0 / alpha else None,
        "n_looks": len(m),
        "rejected": bool(max_m >= 1.0 / alpha),
    }


def msprt_confidence_sequence(
    theta_hat: np.ndarray | list[float],
    se: np.ndarray | list[float],
    tau: float = 0.005,
    alpha: float = 0.05,
    n_grid: int = 200,
) -> tuple[float, float]:
    """Always-valid two-sided confidence sequence at the final look.

    Inverts the mixture martingale: the interval is the set of theta0
    values never rejected by ``max_k M_k(theta0) <= 1/alpha``. Solved by
    scanning a grid around the estimates and refining the boundary by
    bisection on the monotone tail.
    """
    th = np.asarray(theta_hat, dtype=np.float64)
    s = np.asarray(se, dtype=np.float64)
    if len(th) == 0:
        raise ValueError("empty look sequence")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie in (0, 1).")
    threshold = 1.0 / alpha
    # Search window: final estimate plus/minus a generous multiple of the
    # smallest standard error, widened to cover the whole path range.
    center = float(th[-1])
    half = max(
        8.0 * float(np.min(s)),
        float(np.max(np.abs(th - center))) + 8.0 * float(np.min(s)),
        1e-6,
    )
    def max_m(theta0: float) -> float:
        return float(np.max(msprt_martingale(th, s, tau=tau, theta0=theta0)))

    def inside(theta0: float) -> bool:
        return max_m(theta0) <= threshold

    # The accepted set is an interval containing the data-consistent
    # region; locate its edges by scanning outward grids then bisecting.
    lo_grid = np.linspace(center - half, center, n_grid)
    hi_grid = np.linspace(center, center + half, n_grid)
    lo_acc = [float(g) for g in lo_grid if inside(float(g))]
    hi_acc = [float(g) for g in hi_grid if inside(float(g))]
    if not lo_acc or not hi_acc:
        all_grid = np.concatenate([lo_grid, hi_grid])
        acc = [float(g) for g in all_grid if inside(float(g))]
        if not acc:
            return float("nan"), float("nan")
        return min(acc), max(acc)
    lo_bound = min(lo_acc)
    hi_bound = max(hi_acc)

    def refine(inner: float, outer: float) -> float:
        a, b = inner, outer
        for _ in range(40):
            mid = 0.5 * (a + b)
            if inside(mid):
                a = mid
            else:
                b = mid
        return 0.5 * (a + b)

    below = lo_grid[lo_grid < lo_bound]
    above = hi_grid[hi_grid > hi_bound]
    lo_edge = lo_bound
    if len(below):
        lo_edge = refine(lo_bound, float(below.max()))
    hi_edge = hi_bound
    if len(above):
        hi_edge = refine(hi_bound, float(above.min()))
    return float(lo_edge), float(hi_edge)


def simulate_sequential_looks(
    y_control: np.ndarray,
    y_treated: np.ndarray,
    n_looks: int = 20,
    alpha: float = 0.05,
    tau: float = 0.005,
) -> dict[str, SequentialResult]:
    """Evaluate naive, O'Brien-Fleming, and mSPRT on one data path.

    ``y_control``/``y_treated`` are the full outcome vectors in a random
    (time) order; look ``k`` uses the first ``round(k/K)`` fraction of
    each arm, reproducing the correlated partial-sum structure of real
    sequential monitoring.
    """
    yc = np.asarray(y_control, dtype=np.int64)
    yt = np.asarray(y_treated, dtype=np.int64)
    n0, n1 = len(yc), len(yt)
    bounds = obrien_fleming_boundaries(n_looks, alpha)
    z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))
    naive_rej = False
    obf_rej = False
    msprt_rej = False
    naive_look = obf_look = None
    theta_path: list[float] = []
    se_path: list[float] = []
    z_path: list[float] = []

    for k in range(1, n_looks + 1):
        frac = k / n_looks
        i0 = max(1, int(round(frac * n0)))
        i1 = max(1, int(round(frac * n1)))
        i0 = min(i0, n0)
        i1 = min(i1, n1)
        yc_k = yc[:i0]
        yt_k = yt[:i1]
        diff, se_pool = _diff_in_means_se(yt_k, yc_k)
        z = diff / se_pool if se_pool > 0 else 0.0
        z_path.append(z)
        theta_path.append(diff)
        se_u = _unpooled_se(yt_k, yc_k)
        se_path.append(se_u if np.isfinite(se_u) and se_u > 0 else np.nan)
        if not naive_rej and abs(z) > z_crit:
            naive_rej = True
            naive_look = k
        if not obf_rej and abs(z) > bounds[k - 1]:
            obf_rej = True
            obf_look = k

    # mSPRT over looks with valid SEs.
    th = np.asarray(theta_path)
    se = np.asarray(se_path)
    valid = np.isfinite(se) & (se > 0)
    msprt_stat = 0.0
    msprt_look = None
    if valid.any():
        m = msprt_martingale(th[valid], se[valid], tau=tau, theta0=0.0)
        msprt_stat = float(np.max(m))
        if msprt_stat >= 1.0 / alpha:
            msprt_rej = True
            msprt_look = int(np.argmax(m)) + 1

    return {
        "naive": SequentialResult(naive_rej, naive_look, max(abs(z) for z in z_path)),
        "obrien_fleming": SequentialResult(obf_rej, obf_look, max(abs(z) for z in z_path)),
        "msprt": SequentialResult(msprt_rej, msprt_look, msprt_stat),
    }


def simulate_peeking_vs_valid(
    n_sims: int = 500,
    n_control: int = 2000,
    n_treated: int = 2000,
    base_rate: float = 0.05,
    n_looks: int = 20,
    alpha: float = 0.05,
    tau: float = 0.005,
    seed: int = 42,
    effect: float = 0.0,
) -> dict[str, float]:
    """A/A (or A/B with ``effect``) Type-I / rejection-rate comparison.

    Each simulated experiment draws Bernoulli outcomes for both arms at
    ``base_rate`` (control) and ``base_rate + effect`` (treated), shuffles
    them into a random time order, and applies naive fixed-horizon
    peeking, O'Brien-Fleming boundaries, and the always-valid mSPRT.
    Under ``effect=0`` the returned rates are empirical Type-I errors.
    """
    if n_sims <= 0 or n_looks < 2:
        raise ValueError("n_sims must be positive and n_looks >= 2.")
    rng = np.random.default_rng(seed)
    p0 = float(base_rate)
    p1 = float(base_rate + effect)
    if not (0 < p0 < 1 and 0 < p1 < 1):
        raise ValueError("rates must lie in (0, 1)")

    naive_rej = obf_rej = msprt_rej = 0
    for _ in range(n_sims):
        yc = rng.binomial(1, p0, size=n_control).astype(np.int64)
        yt = rng.binomial(1, p1, size=n_treated).astype(np.int64)
        rng.shuffle(yc)
        rng.shuffle(yt)
        res = simulate_sequential_looks(
            yc, yt, n_looks=n_looks, alpha=alpha, tau=tau
        )
        naive_rej += int(res["naive"].rejected)
        obf_rej += int(res["obrien_fleming"].rejected)
        msprt_rej += int(res["msprt"].rejected)

    return {
        "naive_peeking_type1": naive_rej / n_sims,
        "obrien_fleming_type1": obf_rej / n_sims,
        "msprt_type1": msprt_rej / n_sims,
        "n_sims": float(n_sims),
        "n_looks": float(n_looks),
        "alpha": float(alpha),
        "effect": float(effect),
    }
