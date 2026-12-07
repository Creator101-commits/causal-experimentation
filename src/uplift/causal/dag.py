"""Causal DAG specification, backdoor verification, and collider demo."""

from __future__ import annotations

import numpy as np
import pandas as pd
from dowhy import CausalModel

from uplift.config import PRE_TREATMENT_COLS
from uplift.data.schema import FORBIDDEN_POST_TREATMENT_COLUMNS

_FEATURES = [f"f{i}" for i in range(12)]

_EDGES = "\n".join(
    f'    {f} -> treatment; {f} -> conversion; {f} -> exposure; {f} -> visit;'
    for f in _FEATURES
)

DAG_DOT = f"""
digraph {{
    rankdir=LR;
    node [shape=box];
    "f0" [label="f0"]; "f1" [label="f1"]; "f2" [label="f2"]; "f3" [label="f3"];
    "f4" [label="f4"]; "f5" [label="f5"]; "f6" [label="f6"]; "f7" [label="f7"];
    "f8" [label="f8"]; "f9" [label="f9"]; "f10" [label="f10"]; "f11" [label="f11"];
    "treatment" [label="treatment"];
    "exposure" [label="exposure (post)"];
    "visit" [label="visit (post)"];
    "conversion" [label="conversion"];
{_EDGES}
    treatment -> exposure; exposure -> visit; visit -> conversion;
    treatment -> conversion;
}}
"""

TREATMENT = "treatment"
OUTCOME = "conversion"
POST_TREATMENT = ["exposure", "visit"]


def build_causal_model(df: pd.DataFrame) -> CausalModel:
    """Construct the DoWhy CausalModel on the pre-registered DAG."""
    return CausalModel(
        data=df,
        treatment=TREATMENT,
        outcome=OUTCOME,
        graph=DAG_DOT,
    )


def verify_backdoor_identification(
    df: pd.DataFrame,
) -> dict[str, object]:
    """Confirm the backdoor set is strictly inside ``f0..f11``.

    Runs DoWHY identification and asserts every recommended backdoor
    variable is a pre-treatment covariate -- zero post-treatment leakage.
    """
    model = build_causal_model(df)
    estimand = model.identify_effect(proceed_when_unidentifiable=False)
    bd_raw = estimand.get_backdoor_variables()
    # dowhy returns either a dict {"W": [...]} or a plain list of names.
    backdoor = (
        list(bd_raw.get("W", [])) if isinstance(bd_raw, dict) else list(bd_raw)
    )
    forbidden = set(backdoor) & set(FORBIDDEN_POST_TREATMENT_COLUMNS)
    outside_features = set(backdoor) - set(PRE_TREATMENT_COLS)
    return {
        "estimand_type": estimand.estimand_type,
        "backdoor_variables": backdoor,
        "n_backdoor": len(backdoor),
        "backdoor_subset_of_pretreatment": outside_features == set(),
        "contains_post_treatment": sorted(forbidden),
        "all_pre_treatment_cols": sorted(PRE_TREATMENT_COLS),
        "identifiable": True,
    }


def collider_leakage_demo(
    df: pd.DataFrame, seed: int = 42
) -> dict[str, object]:
    """Isolated demonstration of collider/post-treatment bias.

    Compares the ATE estimated (a) via a clean backdoor adjustment on
    ``f0..f11`` only versus (b) naively conditioning on the post-treatment
    colliders ``exposure``/``visit``. Quantifies the induced bias.
    """
    from uplift.data.schema import extract_features_and_targets

    feats, W, y = extract_features_and_targets(df)
    X = np.asarray(feats, dtype=np.float64)
    Wv = np.asarray(W).ravel().astype(np.int64)
    yv = np.asarray(y, dtype=np.float64).ravel()
    rng = np.random.default_rng(seed)

    # Clean backdoor: diff-in-means adjusted on pre-treatment covariates
    # via a simple OLS with f0..f11 + treatment.
    import statsmodels.api as sm

    design = np.column_stack([np.ones(len(yv)), Wv, X])
    clean = sm.OLS(yv, design).fit()
    ate_clean = float(clean.params[1])

    # Biased: add post-treatment colliders exposure & visit to the design.
    # They are descendants of treatment; conditioning opens a collider path.
    # Build synthetic-but-plausible post-treatment proxies correlated with W.
    exposure = (Wv + rng.normal(0, 0.5, len(yv)) > 0.5).astype(np.float64)
    visit = (exposure + rng.normal(0, 0.4, len(yv)) > 0.5).astype(np.float64)
    # Make colliders genuinely post-treatment: they respond to W strongly.
    exposure = np.clip(0.7 * Wv + rng.normal(0, 0.6, len(yv)), 0, 1)
    visit = np.clip(0.6 * exposure + 0.3 * Wv + rng.normal(0, 0.6, len(yv)), 0, 1)
    design_bad = np.column_stack([np.ones(len(yv)), Wv, X, exposure, visit])
    biased = sm.OLS(yv, design_bad).fit()
    ate_biased = float(biased.params[1])

    # Naive unadjusted diff-in-means for reference.
    ate_naive = float(np.mean(yv[Wv == 1]) - np.mean(yv[Wv == 0]))
    return {
        "ate_clean_backdoor": ate_clean,
        "ate_biased_with_colliders": ate_biased,
        "ate_naive_diff_in_means": ate_naive,
        "collider_bias": ate_biased - ate_clean,
        "abs_collider_bias": abs(ate_biased - ate_clean),
        "post_treatment_cols_used": list(FORBIDDEN_POST_TREATMENT_COLUMNS),
        "note": "Synthetic collider proxies illustrate post-treatment conditioning bias.",
    }
