"""Frozen protocol constants for the v2 causal experimentation platform."""

from __future__ import annotations

PROTOCOL_V2 = "causal-platform-v2"

# Strictly pre-treatment covariates permitted as model and CUPED inputs.
PRE_TREATMENT_COLS: tuple[str, ...] = tuple(f"f{i}" for i in range(12))

# Post-treatment mediators/colliders: hard-rejected everywhere except the
# isolated, labeled DoWhy collider-bias demonstration.
FORBIDDEN_POST_TREATMENT: frozenset[str] = frozenset({"exposure", "visit"})

# Criteo Uplift v2.1 published randomized protocol assignment probability (85/15 split).
# SRM must ALWAYS be tested against this independent design rate, never empirical W.mean().
CRITEO_DESIGN_PROPENSITY = 0.85
CRITEO_KNOWN_PROPENSITY = 0.85

# Cost-to-value ratios c_treat / v for the cost-sensitive policy frontier.
COST_VALUE_RATIOS: tuple[float, ...] = (
    0.0,
    0.0005,
    0.001,
    0.0015,
    0.002,
    0.003,
)

# Fraction of population targeted by the random-budget reference policy.
BUDGET_GRID: tuple[float, ...] = (0.05, 0.10, 0.20, 0.30, 0.50, 0.75)

SEEDS: tuple[int, ...] = (0, 1, 2)
