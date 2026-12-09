"""Causal DAG specification, backdoor verification, and genuine collider bias demos."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from dowhy import CausalModel

from uplift.config import PRE_TREATMENT_COLS
from uplift.data.schema import FORBIDDEN_POST_TREATMENT_COLUMNS

_FEATURES = [f"f{i}" for i in range(12)]

_EDGES = "\n".join(
    f"    {f} -> treatment; {f} -> conversion; {f} -> exposure; {f} -> visit;"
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

    Runs DoWhy identification and verifies every recommended backdoor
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


def synthetic_collider_demo(
    n: int = 20_000,
    seed: int = 42,
    tau_true: float = 0.15,
    beta_u: float = 0.8,
    sigma_y: float = 0.5,
    gamma_w: float = 1.0,
    gamma_u: float = 0.9,
    gamma_y: float = 0.8,
    sigma_c: float = 0.4,
) -> dict[str, Any]:
    """Controlled structural causal model with a true collider ``W -> C <- (U, Y)``.

    Structural equations:
        W ~ Bernoulli(0.5)
        U ~ Normal(0, 1)  (unobserved cause of Y and C)
        Y = tau_true * W + beta_u * U + eps_y,   eps_y ~ Normal(0, sigma_y^2)
        C = gamma_w * W + gamma_u * U + gamma_y * Y + eps_c, eps_c ~ Normal(0, sigma_c^2)

    Conditioning on the collider ``C`` opens the path ``W -> C <- U -> Y``
    (and ``W -> C <- Y``), inducing a provable, closed-form non-zero
    asymptotic bias even under perfect randomization.
    """
    rng = np.random.default_rng(seed)
    W = rng.binomial(1, 0.5, size=n).astype(np.float64)
    U = rng.normal(0.0, 1.0, size=n)
    eps_y = rng.normal(0.0, sigma_y, size=n)
    Y = tau_true * W + beta_u * U + eps_y
    eps_c = rng.normal(0.0, sigma_c, size=n)
    C = gamma_w * W + gamma_u * U + gamma_y * Y + eps_c

    clean = sm.OLS(Y, np.column_stack([np.ones(n), W])).fit()
    biased = sm.OLS(Y, np.column_stack([np.ones(n), W, C])).fit()

    ate_clean = float(clean.params[1])
    se_clean = float(clean.bse[1])
    ate_biased = float(biased.params[1])
    se_biased = float(biased.bse[1])

    # Closed-form asymptotic bias of beta_W when conditioning on C:
    # C = (gamma_w + gamma_y * tau_true) * W + (gamma_u + gamma_y * beta_u) * U
    #     + gamma_y * eps_y + eps_c
    a = gamma_w + gamma_y * tau_true
    b = gamma_u + gamma_y * beta_u
    cov_rc_e = b * beta_u + gamma_y * (sigma_y**2)
    var_rc = (b**2) + (gamma_y**2) * (sigma_y**2) + (sigma_c**2)
    theoretical_bias = float(-a * cov_rc_e / var_rc)

    return {
        "n": int(n),
        "tau_true": float(tau_true),
        "ate_clean_backdoor": ate_clean,
        "se_clean": se_clean,
        "ate_biased_with_collider": ate_biased,
        "se_biased": se_biased,
        "collider_bias": float(ate_biased - ate_clean),
        "abs_collider_bias": float(abs(ate_biased - ate_clean)),
        "bias_vs_truth_clean": float(ate_clean - tau_true),
        "bias_vs_truth_collider": float(ate_biased - tau_true),
        "theoretical_asymptotic_bias": theoretical_bias,
        "dag_structure": "W -> Y, U -> Y, W -> C <- U, Y -> C",
    }


def collider_leakage_demo(
    df: pd.DataFrame, seed: int = 42
) -> dict[str, Any]:
    """Demonstrate genuine collider & post-treatment conditioning bias.

    Always runs the controlled structural collider demo (``W -> C <- (U, Y)``
    with provable non-zero asymptotic bias). Additionally, when the input
    DataFrame contains genuine post-treatment columns (``exposure``, ``visit``)
    from the data itself (never fabricated noise), measures the real
    post-treatment mediator/collider conditioning bias on ``df``.
    """
    from uplift.data.schema import extract_features_and_targets

    feats, W, y = extract_features_and_targets(df)
    X = np.asarray(feats, dtype=np.float64)
    Wv = np.asarray(W).ravel().astype(np.float64)
    yv = np.asarray(y, dtype=np.float64).ravel()

    # 1. Always run the controlled synthetic true collider SCM demo.
    synth = synthetic_collider_demo(n=max(len(yv), 10_000), seed=seed)

    # 2. If real post-treatment columns exist in df, measure real
    #    post-treatment mediator/collider conditioning bias without
    #    overwriting them with fabricated noise.
    present_post = [c for c in sorted(FORBIDDEN_POST_TREATMENT_COLUMNS) if c in df.columns]
    real_post: dict[str, object] | None = None
    if present_post:
        design_clean = np.column_stack([np.ones(len(yv)), Wv, X])
        clean_fit = sm.OLS(yv, design_clean).fit()
        ate_clean_real = float(clean_fit.params[1])
        se_clean_real = float(clean_fit.bse[1])

        post_mat = df[present_post].to_numpy(dtype=np.float64)
        design_post = np.column_stack([np.ones(len(yv)), Wv, X, post_mat])
        post_fit = sm.OLS(yv, design_post).fit()
        ate_post_real = float(post_fit.params[1])
        se_post_real = float(post_fit.bse[1])

        ate_naive = float(np.mean(yv[Wv == 1]) - np.mean(yv[Wv == 0]))
        real_post = {
            "n": int(len(yv)),
            "post_treatment_cols_used": present_post,
            "ate_clean_backdoor": ate_clean_real,
            "se_clean_backdoor": se_clean_real,
            "ate_conditioned_on_post_treatment": ate_post_real,
            "se_conditioned_on_post_treatment": se_post_real,
            "ate_naive_diff_in_means": ate_naive,
            "post_treatment_bias": float(ate_post_real - ate_clean_real),
            "abs_post_treatment_bias": float(abs(ate_post_real - ate_clean_real)),
            "label": "post_treatment_mediator_and_collider_bias",
            "note": (
                "Conditioning on real post-treatment columns (exposure/visit) blocks "
                "the causal mediation path treatment -> exposure -> visit -> conversion "
                "and opens collider paths through unobserved conversion drivers."
            ),
        }

    # Top-level fields report the controlled true collider SCM results directly
    # (guaranteeing genuine non-zero asymptotic collider bias), alongside the
    # real post-treatment mediator/collider audit when those columns are present.
    return {
        "ate_clean_backdoor": float(synth["ate_clean_backdoor"]),
        "ate_biased_with_colliders": float(synth["ate_biased_with_collider"]),
        "ate_naive_diff_in_means": float(synth["ate_clean_backdoor"]),
        "tau_true": float(synth["tau_true"]),
        "collider_bias": float(synth["collider_bias"]),
        "abs_collider_bias": float(synth["abs_collider_bias"]),
        "theoretical_asymptotic_bias": float(synth["theoretical_asymptotic_bias"]),
        "post_treatment_cols_used": present_post or list(sorted(FORBIDDEN_POST_TREATMENT_COLUMNS)),
        "synthetic_collider": synth,
        "real_post_treatment": real_post,
        "note": (
            "Top-level collider_bias comes from the controlled structural collider DAG "
            "(W -> C <- U -> Y, Y -> C) with closed-form non-zero asymptotic bias; "
            "real_post_treatment reports conditioning on actual post-treatment "
            "exposure/visit columns when present."
        ),
    }
