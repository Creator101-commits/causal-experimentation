"""End-to-end uplift benchmark on the Criteo partitions.

Pipeline: load typed Parquet partitions, screen candidate learners on the
validation partition only, freeze the analysis plan, then evaluate the
selected models and baselines exactly once on the frozen test partition.
"""

from __future__ import annotations

import hashlib
import json
import pickle
import re
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss

from uplift.config import PROTOCOL_V2
from uplift.data.schema import FEATURE_COLUMNS
from uplift.evaluation.calibration import compute_uplift_calibration
from uplift.evaluation.policy_value import (
    budget_policy_values,
    constant_policy_values,
)
from uplift.evaluation.uplift_metrics import (
    auuc_score,
    boundary_areas,
    build_sorted_prefix,
    resampled_curve,
    uplift_at_cutoff,
)
from uplift.evaluation.weighted_bootstrap import paired_poisson_bootstrap
from uplift.experimentation.ab_test import ABTestAnalyzer
from uplift.experimentation.analysis_plan import (
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    CALIBRATION_BINS,
    TARGETING_BUDGETS,
    XGB_GRID,
    build_analysis_plan,
    now_epoch_ns,
    write_analysis_plan,
)
from uplift.experimentation.power import PowerCalculator
from uplift.models.baselines import (
    OutcomeOnlyLearner,
    RandomPolicy,
    TreatAllPolicy,
    TreatNonePolicy,
)
from uplift.models.doubly_robust import DoublyRobustLearner
from uplift.models.s_learner import SLearner
from uplift.models.t_learner import TLearner

BUDGETS = TARGETING_BUDGETS
N_BINS = CALIBRATION_BINS
STOCHASTIC_SEEDS = (0, 1, 2)
# Learners with a genuine uplift estimate: ranking metrics, uplift
# calibration, and outcome-model scores all apply to these families.
UPLIFT_FAMILIES = {
    "s_logistic", "t_logistic", "s_xgb", "t_xgb", "dr_logistic", "dr_xgb",
    "x_learner", "r_learner", "linear_dml", "nonparam_dml", "causal_forest_dml",
}


class _CappedLearner:
    """Stratified train-row wrapper so heavy DML/Forest learners stay within RAM."""

    def __init__(self, inner: Any, max_rows: int, seed: int = 0) -> None:
        self.inner = inner
        self.max_rows = max_rows
        self.seed = seed
        self.fit_rows_: int = 0

    def fit(self, X: np.ndarray, W: np.ndarray, y: np.ndarray) -> _CappedLearner:
        n = len(y)
        if n > self.max_rows:
            rng = np.random.default_rng(self.seed)
            strata = W.astype(np.int64) * 2 + y.astype(np.int64)
            parts: list[np.ndarray] = []
            for code in np.unique(strata):
                idx = np.flatnonzero(strata == code)
                k = max(1, int(round(self.max_rows * len(idx) / n)))
                parts.append(rng.choice(idx, size=min(k, len(idx)), replace=False))
            sel = np.sort(np.concatenate(parts))
            X, W, y = X[sel], W[sel], y[sel]
        self.fit_rows_ = len(y)
        self.inner.fit(X, W, y)
        return self

    def predict_uplift(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.inner.predict_uplift(X), dtype=np.float64)

    def predict_outcomes(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mu0, mu1 = self.inner.predict_outcomes(X)
        return np.asarray(mu0, dtype=np.float64), np.asarray(mu1, dtype=np.float64)


def _stratified_cap(
    X: np.ndarray, W: np.ndarray, y: np.ndarray, max_rows: int, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministically cap a partition while preserving W x y strata."""
    n = len(y)
    if n <= max_rows:
        return X, W, y
    rng = np.random.default_rng(seed)
    strata = W.astype(np.int64) * 2 + y.astype(np.int64)
    parts: list[np.ndarray] = []
    for code in np.unique(strata):
        idx = np.flatnonzero(strata == code)
        k = max(1, int(round(max_rows * len(idx) / n)))
        parts.append(rng.choice(idx, size=min(k, len(idx)), replace=False))
    sel = np.sort(np.concatenate(parts))
    return X[sel], W[sel], y[sel]


def _load_partition(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (X float64, W int, y int) for one Parquet partition."""
    df = pd.read_parquet(path, columns=FEATURE_COLUMNS + ["treatment", "conversion"])
    X = df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    W = df["treatment"].to_numpy(dtype=np.int64)
    y = df["conversion"].to_numpy(dtype=np.int64)
    return X, W, y


def _outcome_model_metrics(
    y: np.ndarray, W: np.ndarray, mu0: np.ndarray, mu1: np.ndarray
) -> dict[str, float | None]:
    """Log loss and Brier for mu0 on controls and mu1 on treated rows."""
    eps = 1e-15
    out: dict[str, float | None] = {}
    for arm, mu in ((0, mu0), (1, mu1)):
        mask = arm == W
        yy = y[mask]
        pp = np.clip(np.asarray(mu, dtype=np.float64)[mask], eps, 1.0 - eps)
        if len(yy) == 0 or len(np.unique(yy)) < 2:
            out[f"mu{arm}_logloss"] = None
            out[f"mu{arm}_brier"] = None
        else:
            out[f"mu{arm}_logloss"] = float(log_loss(yy, pp))
            out[f"mu{arm}_brier"] = float(brier_score_loss(yy, pp))
    return out


@dataclass
class Candidate:
    """A model candidate: a name plus a factory producing a fitted learner.

    ``kind`` is ``"ranking"`` for score-based models or ``"const_policy"``
    for the degenerate treat-none/treat-all policies, which have no
    ranking and therefore no AUUC/Qini/uplift@k or calibration.
    ``seeds`` lists the stochastic seeds to evaluate; ``None`` uses the
    learner default.
    """

    name: str
    factory: Callable[[int | None], Any]
    family: str
    kind: str = "ranking"
    seeds: tuple[int | None, ...] = (None,)


def _seeded(seed: int | None, default: int = 42) -> int:
    return default if seed is None else seed


def _xgb_params(depth: int, lr: float) -> dict[str, Any]:
    return {
        "max_depth": depth,
        "learning_rate": lr,
        "n_estimators": int(XGB_GRID["n_estimators_max"]),
    }


def _s_xgb_factory(params: dict[str, Any]) -> Callable[[int | None], SLearner]:
    def make(seed: int | None) -> SLearner:
        return SLearner(
            "xgboost",
            random_state=_seeded(seed),
            xgb_params=params,
            xgb_early_stopping=True,
        )

    return make


def _t_xgb_factory(params: dict[str, Any]) -> Callable[[int | None], TLearner]:
    def make(seed: int | None) -> TLearner:
        return TLearner(
            "xgboost",
            random_state=_seeded(seed),
            xgb_params=params,
            xgb_early_stopping=True,
        )

    return make


def _dr_xgb_factory(
    params: dict[str, Any], propensity: float
) -> Callable[[int | None], DoublyRobustLearner]:
    def make(seed: int | None) -> DoublyRobustLearner:
        return DoublyRobustLearner(
            known_propensity=propensity,
            random_state=_seeded(seed),
            outcome_estimator="xgboost",
            xgb_params=params,
            xgb_early_stopping=True,
        )

    return make


def build_candidates(propensity: float) -> tuple[list[Candidate], list[Candidate]]:
    """Return (fixed_candidates, xgb_grid_specs) for validation screening."""
    fixed = [
        Candidate(
            "treat_none",
            lambda seed: TreatNonePolicy(),
            "baseline",
            kind="const_policy",
        ),
        Candidate(
            "treat_all",
            lambda seed: TreatAllPolicy(),
            "baseline",
            kind="const_policy",
        ),
        Candidate(
            "random",
            lambda seed: RandomPolicy(random_state=seed if seed is not None else 0),
            "baseline",
            seeds=STOCHASTIC_SEEDS,
        ),
        Candidate(
            "outcome_only",
            lambda seed: OutcomeOnlyLearner(),
            "baseline",
        ),
        Candidate(
            "s_learner_logistic",
            lambda seed: SLearner("logistic", random_state=_seeded(seed)),
            "s_logistic",
        ),
        Candidate(
            "t_learner_logistic",
            lambda seed: TLearner("logistic", random_state=_seeded(seed)),
            "t_logistic",
        ),
        Candidate(
            "dr_logistic",
            lambda seed: DoublyRobustLearner(
                known_propensity=propensity,
                random_state=_seeded(seed),
                outcome_estimator="logistic",
            ),
            "dr_logistic",
            seeds=STOCHASTIC_SEEDS,
        ),
    ]
    grid = []
    for depth in XGB_GRID["max_depth"]:
        for lr in XGB_GRID["learning_rate"]:
            params = _xgb_params(int(depth), float(lr))
            grid.append(
                Candidate(
                    f"s_learner_xgb_d{depth}_lr{lr}",
                    _s_xgb_factory(params),
                    "s_xgb",
                    seeds=STOCHASTIC_SEEDS,
                )
            )
            grid.append(
                Candidate(
                    f"t_learner_xgb_d{depth}_lr{lr}",
                    _t_xgb_factory(params),
                    "t_xgb",
                    seeds=STOCHASTIC_SEEDS,
                )
            )
    return fixed, grid


def _select_xgb(
    grid: list[Candidate],
    X_tr: np.ndarray,
    W_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    W_va: np.ndarray,
    y_va: np.ndarray,
    propensity: float,
) -> tuple[dict[str, Candidate], pd.DataFrame]:
    """Fit each grid candidate on train, score on validation, keep best/family."""
    rows: list[dict[str, Any]] = []
    best: dict[str, tuple[float, Candidate]] = {}
    for cand in grid:
        t0 = time.time()
        # Screening uses the first declared stochastic seed.
        model = cand.factory(cand.seeds[0])
        model.fit(X_tr, W_tr, y_tr)
        tau = model.predict_uplift(X_va)
        val_auuc = float(auuc_score(y_va, W_va, tau))
        elapsed = time.time() - t0
        rows.append(
            {
                "name": cand.name,
                "family": cand.family,
                "seed": cand.seeds[0],
                "val_auuc": val_auuc,
                "fit_seconds": elapsed,
            }
        )
        fam = cand.family
        if fam not in best or val_auuc > best[fam][0]:
            best[fam] = (val_auuc, cand)
    sel = pd.DataFrame(rows).sort_values(["family", "val_auuc"], ascending=[True, False])
    return {fam: c for fam, (_, c) in best.items()}, sel


def run_ab_report(
    W_all: np.ndarray,
    y_all: np.ndarray,
    *,
    train_baseline_rate: float,
    train_n_control: int,
    train_n_treated: int,
) -> dict[str, Any]:
    """A/B analysis on the full dataset plus a train-based power/MDE table."""
    ab = ABTestAnalyzer.analyze(W_all, y_all)
    control_rate = float(np.mean(y_all[W_all == 0]))
    treated_rate = float(np.mean(y_all[W_all == 1]))
    n_c = int(np.sum(W_all == 0))
    n_t = int(np.sum(W_all == 1))
    power = PowerCalculator.calculate_power(
        n_control=train_n_control,
        n_treated=train_n_treated,
        baseline_rate=train_baseline_rate,
        mde_absolute=ab.absolute_lift,
    )
    return {
        "n_control": n_c,
        "n_treated": n_t,
        "control_rate": control_rate,
        "treated_rate": treated_rate,
        "absolute_lift": ab.absolute_lift,
        "absolute_lift_ci": [ab.ci_lower, ab.ci_upper],
        "relative_lift": ab.relative_lift,
        "p_value": ab.p_value,
        "number_needed_to_treat": ab.number_needed_to_treat,
        "power_at_observed_effect": {
            "power": power,
            "baseline_rate": train_baseline_rate,
            "n_control": train_n_control,
            "n_treated": train_n_treated,
            "mde_absolute": ab.absolute_lift,
        },
    }


def run_benchmark(
    data_dir: Path,
    out_dir: Path,
    *,
    max_train: int | None = None,
    max_val: int | None = None,
    max_test: int | None = None,
    n_boot: int = BOOTSTRAP_RESAMPLES,
    boot_seed: int = BOOTSTRAP_SEED,
    do_bootstrap: bool = True,
    run_v2: bool = True,
) -> dict[str, Any]:
    """Run the full benchmark; write artifacts under ``out_dir``.

    ``max_*`` cap partition sizes for the smoke run; ``None`` uses all rows.
    ``run_v2`` additionally runs the experimentation/CUPED/DoWhy/
    semi-synthetic/policy pillars and writes the v2 artifacts.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    sel_dir = out_dir / "selection"
    sel_dir.mkdir(exist_ok=True)
    t_start = time.time()
    timings: dict[str, float] = {}

    # ---- Load train + validation ONLY (NEVER read test.parquet before freeze)
    t0 = time.time()
    X_tr, W_tr, y_tr = _load_partition(data_dir / "train.parquet")
    X_va, W_va, y_va = _load_partition(data_dir / "validation.parquet")
    if max_train is not None:
        X_tr, W_tr, y_tr = _stratified_cap(X_tr, W_tr, y_tr, max_train, seed=42)
    if max_val is not None:
        X_va, W_va, y_va = _stratified_cap(X_va, W_va, y_va, max_val, seed=43)
    timings["load_train_val_seconds"] = time.time() - t0

    data_manifest = json.loads((data_dir / "manifest.json").read_text())
    propensity = float(data_manifest["known_propensity"])
    data_manifest_sha = hashlib.sha256(
        json.dumps(data_manifest, sort_keys=True).encode()
    ).hexdigest()

    # ---- Validation screening -------------------------------------------
    fixed, grid = build_candidates(propensity)
    t0 = time.time()
    selected_xgb, sel_df = _select_xgb(
        grid, X_tr, W_tr, y_tr, X_va, W_va, y_va, propensity
    )
    timings["validation_seconds"] = time.time() - t0
    sel_df.to_csv(sel_dir / "xgboost_selection.csv", index=False)

    # Fixed candidates also get a validation AUUC for the selection table.
    fixed_rows: list[dict[str, Any]] = []
    for cand in fixed:
        model = cand.factory(cand.seeds[0])
        model.fit(X_tr, W_tr, y_tr)
        tau = model.predict_uplift(X_va)
        fixed_rows.append(
            {"name": cand.name, "family": cand.family,
             "val_auuc": float(auuc_score(y_va, W_va, tau))}
        )
    pd.DataFrame(fixed_rows).to_csv(sel_dir / "fixed_selection.csv", index=False)

    # ---- Assemble complete candidate list BEFORE freezing analysis plan --
    candidates: list[Candidate] = list(fixed)
    for cand in selected_xgb.values():
        candidates.append(cand)
    t_xgb = selected_xgb.get("t_xgb")
    if t_xgb is not None:
        m = re.search(r"d(\d+)_lr([\d.]+)", t_xgb.name)
        if m:
            params = _xgb_params(int(m.group(1)), float(m.group(2)))
            candidates.append(
                Candidate(
                    "dr_xgboost",
                    _dr_xgb_factory(params, propensity),
                    "dr_xgb",
                    seeds=STOCHASTIC_SEEDS,
                )
            )

    is_smoke = max_test is not None
    v2_fit_rows: dict[str, int] = {}
    if run_v2:
        from uplift.causal.econml_models import (
            CausalForestDML,
            LinearDML,
            NonParamDML,
        )
        from uplift.causal.meta_learners import RLearner, XLearner

        dml_cap = 20_000 if is_smoke else 500_000
        cf_cap = 15_000 if is_smoke else 250_000
        v2_seeds: tuple[int | None, ...] = (0,) if is_smoke else STOCHASTIC_SEEDS
        candidates.extend(
            [
                Candidate(
                    "x_learner",
                    lambda seed: _CappedLearner(
                        XLearner(seed=_seeded(seed)),
                        max_rows=dml_cap,
                        seed=_seeded(seed),
                    ),
                    "x_learner",
                    seeds=v2_seeds,
                ),
                Candidate(
                    "r_learner",
                    lambda seed: _CappedLearner(
                        RLearner(seed=_seeded(seed)),
                        max_rows=dml_cap,
                        seed=_seeded(seed),
                    ),
                    "r_learner",
                    seeds=v2_seeds,
                ),
                Candidate(
                    "linear_dml",
                    lambda seed: _CappedLearner(
                        LinearDML(random_state=_seeded(seed)),
                        max_rows=dml_cap,
                        seed=_seeded(seed),
                    ),
                    "linear_dml",
                    seeds=v2_seeds,
                ),
                Candidate(
                    "nonparam_dml",
                    lambda seed: _CappedLearner(
                        NonParamDML(random_state=_seeded(seed)),
                        max_rows=dml_cap,
                        seed=_seeded(seed),
                    ),
                    "nonparam_dml",
                    seeds=v2_seeds,
                ),
                Candidate(
                    "causal_forest_dml",
                    lambda seed: _CappedLearner(
                        CausalForestDML(
                            random_state=_seeded(seed),
                            large=not is_smoke,
                        ),
                        max_rows=cf_cap,
                        seed=_seeded(seed),
                    ),
                    "causal_forest_dml",
                    seeds=v2_seeds,
                ),
            ]
        )

    # ---- Freeze analysis plan BEFORE test.parquet is ever opened ---------
    from uplift.config import COST_VALUE_RATIOS, CRITEO_DESIGN_PROPENSITY

    if "design_propensity" in data_manifest:
        srm_expected_ratio = float(data_manifest["design_propensity"])
    elif abs(propensity - CRITEO_DESIGN_PROPENSITY) < 0.005:
        srm_expected_ratio = CRITEO_DESIGN_PROPENSITY
    else:
        srm_expected_ratio = propensity

    selected_configs: dict[str, Any] = {
        c.name: {
            "name": c.name,
            "family": c.family,
            "kind": c.kind,
            "seeds": list(c.seeds),
        }
        for c in candidates
    }
    plan = build_analysis_plan(
        selected_configs=selected_configs,
        known_propensity=propensity,
        data_manifest_sha256=data_manifest_sha,
        extra={
            "srm_expected_ratio": srm_expected_ratio,
            "run_v2": bool(run_v2),
            "policy_config": {
                "cost_value_ratios": list(COST_VALUE_RATIOS),
                "dr_policy_tree_depths": [2, 3, 4],
                "dr_policy_tree_cost_sensitive": True,
            },
        },
    )
    plan_path = out_dir / "analysis_plan.json"
    p_sha = write_analysis_plan(plan, plan_path)
    card_write_epoch = now_epoch_ns()

    # ---- First and ONLY read of frozen test.parquet (strictly after freeze)
    t_test_load = time.time()
    X_te, W_te, y_te = _load_partition(data_dir / "test.parquet")
    first_test_read_epoch = now_epoch_ns()  # Completion of the first read, not a second clock poll.
    if max_test is not None:
        X_te, W_te, y_te = _stratified_cap(X_te, W_te, y_te, max_test, seed=44)
    timings["load_test_seconds"] = time.time() - t_test_load
    timings["load_seconds"] = (
        timings["load_train_val_seconds"] + timings["load_test_seconds"]
    )

    # ---- Full dataset for the A/B report (after plan freeze) -------------
    t0 = time.time()
    W_all = np.concatenate([W_tr, W_va, W_te])
    y_all = np.concatenate([y_tr, y_va, y_te])
    train_baseline = float(np.mean(y_tr[W_tr == 0])) if np.any(W_tr == 0) else 0.0
    ab_report = run_ab_report(
        W_all, y_all,
        train_baseline_rate=train_baseline,
        train_n_control=int(np.sum(W_tr == 0)),
        train_n_treated=int(np.sum(W_tr == 1)),
    )
    timings["ab_report_seconds"] = time.time() - t0

    # ---- Frozen test evaluation (exactly once) ---------------------------
    y_te_f = y_te.astype(np.float64)
    W_te_f = W_te.astype(np.float64)
    train_treated_mean = float(np.mean(y_tr[W_tr == 1])) if np.any(W_tr == 1) else 0.0
    train_control_mean = float(np.mean(y_tr[W_tr == 0])) if np.any(W_tr == 0) else 0.0
    const_vals = constant_policy_values(
        y_te,
        W_te,
        propensity,
        train_treated_mean=train_treated_mean,
        train_control_mean=train_control_mean,
    )

    test_rows: list[dict[str, Any]] = []
    curves_out: dict[str, dict[str, Any]] = {}
    cal_out: dict[str, dict[str, Any]] = {}
    scores_seed0: dict[str, np.ndarray] = {}
    policy_vectors: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    tau_seed0: dict[str, np.ndarray] = {}
    t_xgb_model_seed0: Any = None
    t0 = time.time()
    for cand in candidates:
        for seed in cand.seeds:
            model = cand.factory(seed)
            t_fit = time.time()
            model.fit(X_tr, W_tr, y_tr)
            if isinstance(model, _CappedLearner) and cand.name not in v2_fit_rows:
                v2_fit_rows[cand.name] = int(model.fit_rows_)
            tau = np.asarray(model.predict_uplift(X_te), dtype=np.float64)
            mu = model.predict_outcomes(X_te)
            elapsed = time.time() - t_fit
            row: dict[str, Any] = {
                "name": cand.name,
                "family": cand.family,
                "seed": seed,
                "runtime_seconds": float(elapsed),
                "model_size_bytes": int(len(pickle.dumps(model))),
            }
            if cand.kind == "const_policy":
                vals = const_vals[cand.name]
                for est in ("ipw", "dr"):
                    for k in BUDGETS:
                        tag = f"{int(round(k * 100))}"
                        row[f"{est}_policy_value_{tag}"] = vals[est]
            else:
                sp = build_sorted_prefix(y_te, W_te, tau)
                auuc, qini = boundary_areas(sp)
                row["auuc"] = float(auuc)
                row["qini"] = float(qini)
                for k in BUDGETS:
                    tag = f"{int(round(k * 100))}"
                    row[f"uplift_at_{tag}"] = float(uplift_at_cutoff(sp, k))
                row.update(
                    budget_policy_values(
                        y_te, W_te, tau, BUDGETS, propensity,
                        mu0=mu[0], mu1=mu[1], prefix=sp,
                    )
                )
                fracs, ug, qq = resampled_curve(sp, n_bins=100)
                curves_out.setdefault(cand.name, {})[str(seed)] = {
                    "fracs": fracs.tolist(),
                    "uplift_gain": ug.tolist(),
                    "qini": qq.tolist(),
                }
                if cand.family in UPLIFT_FAMILIES:
                    cal = compute_uplift_calibration(y_te, W_te, tau, n_bins=N_BINS)
                    cal_out.setdefault(cand.name, {})[str(seed)] = [
                        asdict(b) for b in cal
                    ]
                    row["calibration_mean_gap"] = float(
                        np.nanmean([b.calibration_gap for b in cal]) if cal else np.nan
                    )
                    row.update(_outcome_model_metrics(y_te, W_te, mu[0], mu[1]))
            test_rows.append(row)
            if seed == cand.seeds[0] and cand.kind == "ranking":
                scores_seed0[cand.name] = tau
                tau_seed0[cand.name] = tau
                mu0, mu1 = mu
                e = float(propensity)
                policy_vectors[cand.name] = {
                    "ipw": (W_te_f * y_te_f / e,
                            (1.0 - W_te_f) * y_te_f / (1.0 - e)),
                    "dr": (
                        mu1 + W_te_f * (y_te_f - mu1) / e,
                        mu0 + (1.0 - W_te_f) * (y_te_f - mu0) / (1.0 - e),
                    ),
                }
                if cand.family == "t_xgb" and t_xgb_model_seed0 is None:
                    t_xgb_model_seed0 = model
    timings["test_eval_seconds"] = time.time() - t0
    test_df = pd.DataFrame(test_rows)
    test_df.to_csv(out_dir / "test_metrics.csv", index=False)

    metric_keys = sorted(
        {k for r in test_rows for k, v in r.items()
         if k not in ("name", "family", "seed")
         and isinstance(v, (int, float)) and not isinstance(v, bool)}
    )
    seed_summary: dict[str, Any] = {}
    rows_by_name: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in test_rows:
        rows_by_name[r["name"]].append(r)
    for name, rows in rows_by_name.items():
        summary: dict[str, Any] = {}
        for key in metric_keys:
            num_vals = [r[key] for r in rows if isinstance(r.get(key), (int, float))]
            if not num_vals:
                continue
            arr = np.asarray(num_vals, dtype=np.float64)
            summary[key] = {
                "mean": float(arr.mean()),
                "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
                "min": float(arr.min()),
                "max": float(arr.max()),
                "n_seeds": len(rows),
            }
        seed_summary[name] = summary

    # Random-targeting reference line for the Qini panel: the expected
    # curve under random ordering is linear to the full-population Qini.
    ref_sp = build_sorted_prefix(y_te, W_te, np.zeros(len(y_te)))
    _, _, ref_qini_curve = resampled_curve(ref_sp, n_bins=100)
    random_line = {
        "fracs": np.linspace(0.0, 1.0, 101).tolist(),
        "qini": ref_qini_curve.tolist(),
    }

    # Failure analysis: T-XGB gain importances pick the top-3 features.
    top_features = _top_gain_features(t_xgb_model_seed0)
    feature_slices = _feature_slices(
        X_te, y_te, W_te, tau_seed0, top_features
    ) if top_features else {}

    # ---- Paired bootstrap CIs -------------------------------------------
    boot: dict[str, Any] = {"enabled": do_bootstrap, "resamples": n_boot, "seed": boot_seed}
    if do_bootstrap and scores_seed0:
        t0 = time.time()
        e = float(propensity)
        a_vec = W_te_f * y_te_f / e
        b_vec = (1.0 - W_te_f) * y_te_f / (1.0 - e)
        tn_dr_vec = train_control_mean + (1.0 - W_te_f) * (y_te_f - train_control_mean) / (1.0 - e)
        ta_dr_vec = train_treated_mean + W_te_f * (y_te_f - train_treated_mean) / e
        const_series = {
            "policy_treat_none": {
                **{f"ipw_policy_value_{t}": b_vec for t in ("10", "20", "30")},
                **{f"dr_policy_value_{t}": tn_dr_vec for t in ("10", "20", "30")},
            },
            "policy_treat_all": {
                **{f"ipw_policy_value_{t}": a_vec for t in ("10", "20", "30")},
                **{f"dr_policy_value_{t}": ta_dr_vec for t in ("10", "20", "30")},
            },
        }
        result = paired_poisson_bootstrap(
            y_te, W_te, scores_seed0, n_boot=n_boot, seed=boot_seed,
            policy_vectors=policy_vectors, const_series=const_series,
        )
        boot["models"] = {}
        for name in list(scores_seed0) + ["policy_treat_none", "policy_treat_all"]:
            entry: dict[str, Any] = {"point": result.point[name], "ci": {}}
            for metric in result.point[name]:
                if metric in result.metrics[name]:
                    lo, hi = result.ci(metric, name)
                    entry["ci"][metric] = [lo, hi]
            boot["models"][name] = entry
        # Paired differences vs the best validation baseline (outcome_only)
        # and vs the logistic T-learner; bootstrap uses seed-0 scores.
        refs = [n for n in ("outcome_only", "t_learner_logistic") if n in scores_seed0]
        boot["paired_diffs"] = {}
        for name in scores_seed0:
            entry_diffs: dict[str, Any] = {}
            for ref in refs:
                if name == ref:
                    continue
                for metric in ("auuc", "qini"):
                    mean, lo, hi = result.paired_diff(metric, name, ref)
                    entry_diffs[f"{name}_minus_{ref}_{metric}"] = {
                        "mean": mean,
                        "ci": [lo, hi],
                        "crosses_zero": bool(lo <= 0.0 <= hi),
                    }
            boot["paired_diffs"][name] = entry_diffs
        # Policy gains vs the constant treat-all value and vs random.
        boot["policy_gains"] = {}
        for name in scores_seed0:
            gains: dict[str, Any] = {}
            for est in ("ipw", "dr"):
                for k in BUDGETS:
                    tag = f"{int(round(k * 100))}"
                    metric = f"{est}_policy_value_{tag}"
                    for gain_ref, label in (
                        ("policy_treat_all", "treat_all"),
                        ("random", "random"),
                    ):
                        if name == gain_ref:
                            continue
                        mean, lo, hi = result.paired_diff(metric, name, gain_ref)
                        gains[f"{est}_gain_vs_{label}_{tag}"] = {
                            "mean": mean, "ci": [lo, hi]
                        }
            boot["policy_gains"][name] = gains
        timings["bootstrap_seconds"] = time.time() - t0

    # ---- v2 pillars (experimentation / CUPED / DoWhy / semi-synth / policy / lab)
    v2_artifacts: dict[str, Any] = {}
    if run_v2:
        t0 = time.time()
        nuisance_model = t_xgb_model_seed0
        if nuisance_model is None:
            nuisance_model = TLearner("logistic", random_state=0).fit(X_tr, W_tr, y_tr)
        mu0_te_ref, mu1_te_ref = nuisance_model.predict_outcomes(X_te)
        v2_artifacts = _run_v2_stage(
            out_dir=out_dir,
            data_dir=data_dir,
            X_tr=X_tr, W_tr=W_tr, y_tr=y_tr,
            X_te=X_te, W_te=W_te, y_te=y_te,
            propensity=propensity,
            srm_expected_ratio=srm_expected_ratio,
            plan=plan,
            smoke=is_smoke,
            tau_seed0=tau_seed0,
            mu0_te=np.asarray(mu0_te_ref, dtype=np.float64),
            mu1_te=np.asarray(mu1_te_ref, dtype=np.float64),
        )
        timings["v2_seconds"] = time.time() - t0

    # ---- Manifest ---------------------------------------------------------
    ordering_ok = card_write_epoch < first_test_read_epoch
    manifest = {
        "git_sha": _git_sha(),
        "protocol": PROTOCOL_V2,
        "protocol_version": plan["protocol_version"],
        "analysis_plan_sha256": p_sha,
        "card_write_epoch": card_write_epoch,
        "first_test_read_epoch": first_test_read_epoch,
        "ordering_ok": bool(ordering_ok),
        "known_propensity": propensity,
        "srm_expected_ratio": srm_expected_ratio,
        "timings": timings,
        "total_seconds": time.time() - t_start,
        "v2": bool(run_v2),
        "v2_fit_rows": v2_fit_rows,
        "partition_sizes": {
            "train": int(len(y_tr)), "validation": int(len(y_va)), "test": int(len(y_te)),
        },
        "xgboost_device": _xgb_device(),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    metrics = {
        "analysis_plan": plan,
        "ab_report": ab_report,
        "test_metrics": test_rows,
        "seed_summary": seed_summary,
        "curves": curves_out,
        "random_qini_line": random_line,
        "calibration_bins": cal_out,
        "failure_analysis": {
            "uplift_deciles": cal_out,
            "top_t_xgb_features": top_features,
            "feature_slices": feature_slices,
        },
        "bootstrap": boot,
        "data_manifest": data_manifest,
        "v2": v2_artifacts.get("summary", {}),
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(_jsonable(metrics), indent=2, default=str) + "\n"
    )
    _write_report(
        out_dir,
        manifest,
        test_df,
        ab_report,
        sel_df,
        v2_artifacts,
        seed_summary=seed_summary,
        bootstrap=boot,
    )
    return manifest


def _run_v2_stage(
    *,
    out_dir: Path,
    X_tr: np.ndarray,
    W_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    W_te: np.ndarray,
    y_te: np.ndarray,
    propensity: float,
    plan: dict[str, Any],
    smoke: bool,
    data_dir: Path | None = None,
    srm_expected_ratio: float | None = None,
    tau_seed0: dict[str, np.ndarray] | None = None,
    mu0_te: np.ndarray | None = None,
    mu1_te: np.ndarray | None = None,
) -> dict[str, Any]:
    """Run the v2 experimentation/CUPED/DoWhy/semi-synth/policy/lab pillars.

    Writes ``experimentation_audit.json``, ``dowhy_refutation.json``,
    ``semi_synthetic_pehe.json``, ``policy_frontier.json``, and
    ``synthetic_causal_lab.json`` and returns a summary for
    ``metrics.json``/``report.md``. Sizes are reduced on smoke runs so the
    stage stays CPU-friendly.
    """

    from uplift.causal.dag import (
        collider_leakage_demo,
        verify_backdoor_identification,
    )
    from uplift.causal.policy import (
        aipw_policy_value_with_se,
        cost_sensitive_policy_frontier,
        exact_policy_regret,
    )
    from uplift.causal.refutation import (
        cinelli_hazlett_sensitivity,
        run_dowhy_refutations,
    )
    from uplift.causal.synthetic_lab import run_synthetic_causal_lab
    from uplift.config import PROTOCOL_V2, SEEDS
    from uplift.data.semi_synthetic import generate_dgp1_sleeping_dogs
    from uplift.evaluation.ground_truth import evaluate_semi_synthetic_suite
    from uplift.experimentation.cuped import (
        aa_placebo_validator,
        crossfitted_cupac_lin,
        linear_cuped,
    )
    from uplift.experimentation.diagnostics import (
        covariate_balance_audit,
        srm_check,
    )
    from uplift.experimentation.hypothesis import (
        benjamini_hochberg_fdr,
        holm_bonferroni,
        newcombe_interval,
        permutation_ate_test,
        subgroup_hypothesis_scan,
        two_proportion_test,
        welch_t_test,
        wilson_interval,
    )
    from uplift.experimentation.power import (
        allocation_efficiency_curve,
        monte_carlo_power,
    )
    from uplift.experimentation.sequential import simulate_peeking_vs_valid

    rng = np.random.default_rng(0)
    n_tr = len(y_tr)
    y_tr_f = y_tr.astype(np.float64)
    cupac_cap = 6_000 if smoke else 200_000
    c_idx = (
        rng.choice(n_tr, size=cupac_cap, replace=False)
        if n_tr > cupac_cap
        else np.arange(n_tr)
    )
    Xc, Wc, yc = X_tr[c_idx], W_tr[c_idx], y_tr_f[c_idx]

    audit: dict[str, Any] = {"protocol": PROTOCOL_V2}

    # ---- Experimentation diagnostics (independent design ratio for SRM) -
    expected_srm = float(
        srm_expected_ratio if srm_expected_ratio is not None else propensity
    )
    audit["srm"] = srm_check(W_tr, expected_ratio=expected_srm)
    audit["covariate_balance"] = covariate_balance_audit(Xc, Wc)
    base_rate = float(np.mean(y_tr_f[W_tr == 0])) if np.any(W_tr == 0) else 0.05
    audit["allocation_efficiency"] = allocation_efficiency_curve(
        treatment_ratios=tuple(np.linspace(0.05, 0.95, 19)),
        baseline_rate=base_rate,
        mde_absolute=0.01,
    )
    n_c_sub = int(np.sum(Wc == 0))
    n_t_sub = int(np.sum(Wc == 1))
    audit["monte_carlo_power"] = monte_carlo_power(
        baseline_rate=base_rate,
        mde_absolute=0.01,
        n_control=n_c_sub,
        n_treated=n_t_sub,
        n_sims=500 if smoke else 1000,
        seed=0,
    )
    audit["sequential_peeking"] = simulate_peeking_vs_valid(
        n_sims=200 if smoke else 1000,
        n_control=min(n_c_sub, 5000),
        n_treated=min(n_t_sub, 5000),
        base_rate=base_rate,
        n_looks=10 if smoke else 20,
        seed=0,
    )
    audit["welch_t_test"] = welch_t_test(y_tr_f, W_tr)
    x1 = int(np.sum(y_tr_f[W_tr == 1] > 0.5))
    n1 = int(np.sum(W_tr == 1))
    x0 = int(np.sum(y_tr_f[W_tr == 0] > 0.5))
    n0 = int(np.sum(W_tr == 0))
    audit["wilson_interval_treated"] = wilson_interval(x1, n1)
    audit["newcombe_ci_diff"] = newcombe_interval(x1, n1, x0, n0)
    audit["two_proportion"] = two_proportion_test((y_tr_f > 0.5).astype(int), W_tr)
    perm_cap = min(len(yc), 20_000)
    audit["permutation_ate"] = permutation_ate_test(
        yc[:perm_cap], Wc[:perm_cap], n_perms=500 if smoke else 1000, seed=0
    )
    audit["cuped"] = asdict(linear_cuped(X_tr, W_tr, y_tr_f))
    audit["cupac_lin"] = asdict(
        crossfitted_cupac_lin(Xc, Wc, yc, n_folds=3 if smoke else 5, seed=0)
    )
    ctrl_idx = np.flatnonzero(Wc == 0)
    if len(ctrl_idx) >= 200:
        aa_cap = min(len(ctrl_idx), 10_000)
        audit["aa_placebo"] = aa_placebo_validator(
            Xc[ctrl_idx[:aa_cap]], yc[ctrl_idx[:aa_cap]],
            n_trials=100 if smoke else 1000,
            treat_frac=0.5, seed=0, method="cuped",
        )
    feat_names = [f"f{i}" for i in range(min(12, Xc.shape[1]))]
    subgroup_rows = subgroup_hypothesis_scan(
        Xc, Wc, yc, feature_names=feat_names, n_groups=8 if smoke else 24,
    )
    audit["subgroup_scan"] = [asdict(r) for r in subgroup_rows]
    pvals = np.asarray([r.p_value for r in subgroup_rows]) if subgroup_rows else np.asarray([1.0])
    if len(pvals):
        audit["fdr_bh"] = benjamini_hochberg_fdr(pvals)
        audit["fdr_holm"] = holm_bonferroni(pvals)

    for key, size in (("covariate_balance", len(yc)), ("cupac_lin", len(yc)),
                      ("cuped", n_tr), ("permutation_ate", perm_cap), ("srm", n_tr)):
        audit[key] = {**_jsonable(audit[key]), "n": size}
    if "aa_placebo" in audit:
        audit["aa_placebo"]["n"] = aa_cap
    (out_dir / "experimentation_audit.json").write_text(
        json.dumps(_jsonable(audit), indent=2, default=str) + "\n"
    )

    # ---- DoWhy DAG + refutation -----------------------------------------
    dowhy_out: dict[str, Any] = {"protocol": PROTOCOL_V2}
    n_dowhy = min(len(yc), 4000 if smoke else 20000)
    d_idx = rng.choice(len(yc), size=n_dowhy, replace=False)
    Xd = np.asarray(Xc[d_idx], dtype=np.float64)
    Wd = Wc[d_idx].astype(int)
    yd = (yc[d_idx] > 0.5).astype(int)
    cols = [f"f{i}" for i in range(Xd.shape[1])]
    df_dowhy = pd.DataFrame(Xd, columns=cols)
    df_dowhy["treatment"] = Wd
    df_dowhy["conversion"] = yd
    # Load genuine post-treatment columns (exposure/visit) from train.parquet
    # when available, never fabricating synthetic noise columns.
    if data_dir is not None and (data_dir / "train.parquet").exists():
        import pyarrow.parquet as pq

        pq_cols = set(pq.read_schema(data_dir / "train.parquet").names)
        real_post_cols = [c for c in ("exposure", "visit") if c in pq_cols]
        if real_post_cols:
            tbl = pq.read_table(
                data_dir / "train.parquet",
                columns=cols + ["treatment", "conversion"] + real_post_cols,
            )
            full_df = tbl.to_pandas()
            if len(full_df) > n_dowhy:
                full_df = full_df.sample(n=n_dowhy, random_state=0).reset_index(drop=True)
            df_dowhy = full_df
            Xd = df_dowhy[cols].to_numpy(dtype=np.float64)
            Wd = df_dowhy["treatment"].to_numpy(dtype=int)
            yd = (df_dowhy["conversion"].to_numpy(dtype=np.float64) > 0.5).astype(int)

    dowhy_out["backdoor_identification"] = verify_backdoor_identification(df_dowhy)
    dowhy_out["collider_demo"] = collider_leakage_demo(df_dowhy, seed=0)
    dowhy_out["refutations"] = run_dowhy_refutations(
        Xd, Wd, yd, n_sims=10 if smoke else 25, seed=0,
    )
    adjusted = dowhy_out["refutations"]
    dowhy_out["cinelli_hazlett"] = cinelli_hazlett_sensitivity(
        ate=adjusted["ate"], se=adjusted["se"], df_resid=adjusted["df_resid"],
    )
    (out_dir / "dowhy_refutation.json").write_text(
        json.dumps(_jsonable(dowhy_out), indent=2, default=str) + "\n"
    )

    # ---- Semi-synthetic ground-truth CATE suite (real Criteo covariates) -
    semi_out: dict[str, Any] = {"protocol": PROTOCOL_V2}
    n_rows = min(len(X_tr), 4_000 if smoke else 50_000)
    learners = (
        ["S", "T", "X", "R", "LinearDML", "CausalForestDML"]
        if smoke
        else [
            "S", "T", "X", "R", "LinearDML", "SparseLinearDML",
            "NonParamDML", "CausalForestDML",
        ]
    )
    base_idx = rng.choice(len(X_tr), size=n_rows, replace=False) if len(X_tr) > n_rows else None
    X_base = X_tr[base_idx] if base_idx is not None else X_tr
    semi_out["suite"] = evaluate_semi_synthetic_suite(
        X_base=X_base, n_rows=n_rows, seed=0, learner_names=learners
    )
    (out_dir / "semi_synthetic_pehe.json").write_text(
        json.dumps(_jsonable(semi_out), indent=2, default=str) + "\n"
    )

    # ---- Cost-sensitive policy frontier on REAL test CATE predictions ----
    policy_out: dict[str, Any] = {"protocol": PROTOCOL_V2}
    cap_tr = min(len(y_tr), 8_000 if smoke else 250_000)
    pidx = (
        rng.choice(len(y_tr), size=cap_tr, replace=False)
        if len(y_tr) > cap_tr
        else np.arange(len(y_tr))
    )
    Xp, Wp, yp = X_tr[pidx], W_tr[pidx], y_tr_f[pidx]
    tau_by_model: dict[str, np.ndarray] = {}
    if tau_seed0:
        for mname, tau_arr in tau_seed0.items():
            if mname not in ("random", "treat_none", "treat_all", "outcome_only"):
                tau_by_model[mname] = np.asarray(tau_arr, dtype=np.float64)
    if not tau_by_model or mu0_te is None or mu1_te is None:
        t_fallback = TLearner("logistic", random_state=0).fit(Xp, Wp, yp)
        tau_by_model["t_learner_logistic"] = t_fallback.predict_uplift(X_te)
        m0_f, m1_f = t_fallback.predict_outcomes(X_te)
        mu0_te = np.asarray(m0_f, dtype=np.float64)
        mu1_te = np.asarray(m1_f, dtype=np.float64)

    reference = "t_learner_logistic"
    if reference not in tau_by_model:
        reference = sorted(tau_by_model)[0]
    act = (tau_by_model[reference] > 0.0).astype(np.float64)
    policy_out["aipw_reference"] = aipw_policy_value_with_se(
        y_te, W_te, act, mu0_te, mu1_te, propensity
    )
    policy_out["aipw_reference"]["model"] = reference
    policy_out["tree_train_n"] = cap_tr
    policy_out["frontier"] = cost_sensitive_policy_frontier(
        y_tr=yp, W_tr=Wp, X_tr=Xp,
        y_te=y_te, W_te=W_te, X_te=X_te,
        tau_by_model=tau_by_model,
        mu0_te=mu0_te, mu1_te=mu1_te,
        propensity=propensity,
    )
    dgp = generate_dgp1_sleeping_dogs(n=min(4000, cap_tr), seed=0)
    split = int(0.7 * len(dgp.y))
    fitted = TLearner("logistic", random_state=0).fit(
        dgp.X[:split], dgp.W[:split], dgp.y[:split]
    )
    policy_out["exact_regret"] = {
        "model": "t_learner_logistic",
        **exact_policy_regret(dgp.tau_true[split:], fitted.predict_uplift(dgp.X[split:]) > 0),
    }
    (out_dir / "policy_frontier.json").write_text(
        json.dumps(_jsonable(policy_out), indent=2, default=str) + "\n"
    )

    # ---- Controlled synthetic causal inference laboratory ----------------
    lab_out: dict[str, Any] = {
        "protocol": PROTOCOL_V2,
        **run_synthetic_causal_lab(smoke=smoke, seed=42),
    }
    (out_dir / "synthetic_causal_lab.json").write_text(
        json.dumps(_jsonable(lab_out), indent=2, default=str) + "\n"
    )

    summary = {
        "protocol": PROTOCOL_V2,
        "seeds": list(SEEDS),
        "artifacts": [
            "experimentation_audit.json",
            "dowhy_refutation.json",
            "semi_synthetic_pehe.json",
            "policy_frontier.json",
            "synthetic_causal_lab.json",
        ],
        "smoke": bool(smoke),
    }
    return {
        "summary": summary,
        "audit": audit,
        "dowhy": dowhy_out,
        "semi": semi_out,
        "policy": policy_out,
        "synthetic_lab": lab_out,
    }


def _jsonable(obj: Any) -> Any:
    """Recursively convert numpy/pandas/dataclass scalars to JSON-native."""
    if is_dataclass(obj) and not isinstance(obj, type):
        return _jsonable(asdict(obj))
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, float) and (np.isnan(obj) or np.isinf(obj)):
        return None
    return obj


def _xgb_device() -> str:
    from uplift.models.xgboost import DEFAULT_XGB_PARAMS

    return str(DEFAULT_XGB_PARAMS.get("device", "cpu"))


def _git_sha() -> str:
    import os
    import subprocess

    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[3],
            text=True,
        ).strip()
    except Exception:
        return os.environ.get("GIT_SHA", "unknown")


def _xgb_gain_scores(model: Any) -> dict[str, float]:
    """Summed split-gain importances over a learner's arm models."""
    total: dict[str, float] = {}
    for attr in ("model_treated", "model_control", "model"):
        m = getattr(model, attr, None)
        if m is None:
            continue
        inner = getattr(m, "inner", m)
        get_booster = getattr(inner, "get_booster", None)
        if get_booster is None:
            continue
        try:
            scores = get_booster().get_score(importance_type="gain")
        except Exception:
            continue
        for key, val in scores.items():
            total[key] = total.get(key, 0.0) + float(val)
    return total


def _top_gain_features(model: Any, n: int = 3) -> list[str]:
    """Top-``n`` feature names by summed T-learner XGBoost gain."""
    if model is None:
        return []
    scores = _xgb_gain_scores(model)
    if not scores:
        return []
    return [k for k, _ in sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:n]]


def _feature_slices(
    X: np.ndarray,
    y: np.ndarray,
    W: np.ndarray,
    tau_by_model: dict[str, np.ndarray],
    features: list[str],
    n_slices: int = 10,
) -> dict[str, list[dict[str, Any]]]:
    """Equal-count quantile slices per feature with arm rates and uplift."""
    col_index = {name: i for i, name in enumerate(FEATURE_COLUMNS)}
    out: dict[str, list[dict[str, Any]]] = {}
    for fname in features:
        j = col_index.get(fname)
        if j is None:
            continue
        order = np.argsort(X[:, j], kind="stable")
        rows: list[dict[str, Any]] = []
        for i, idx in enumerate(np.array_split(order, n_slices), start=1):
            if len(idx) == 0:
                continue
            yt = y[idx]
            wt = W[idx]
            n_t = int(np.sum(wt == 1))
            n_c = int(np.sum(wt == 0))
            p_t = float(np.mean(yt[wt == 1])) if n_t else None
            p_c = float(np.mean(yt[wt == 0])) if n_c else None
            rows.append(
                {
                    "slice": i,
                    "n": int(len(idx)),
                    "treated_rate": p_t,
                    "control_rate": p_c,
                    "observed_uplift": (
                        p_t - p_c if p_t is not None and p_c is not None else None
                    ),
                    "mean_predicted_uplift": {
                        name: float(tau[idx].mean())
                        for name, tau in tau_by_model.items()
                    },
                }
            )
        out[fname] = rows
    return out


def _write_report(
    out_dir: Path,
    manifest: dict[str, Any],
    test_df: pd.DataFrame,
    ab: dict[str, Any],
    sel_df: pd.DataFrame,
    v2_artifacts: dict[str, Any] | None = None,
    *,
    seed_summary: dict[str, Any] | None = None,
    bootstrap: dict[str, Any] | None = None,
) -> None:
    lines = [
        "# Uplift Benchmark Report",
        "",
        f"- git_sha: `{manifest['git_sha']}`",
        f"- protocol: `{manifest['protocol']}`",
        f"- ordering_ok: `{manifest['ordering_ok']}`",
        f"- known_propensity: `{manifest['known_propensity']:.4f}`",
        f"- srm_expected_ratio: "
        f"`{manifest.get('srm_expected_ratio', manifest['known_propensity']):.4f}`",
        "",
        "## A/B report (full dataset)",
        "",
        f"- control rate: {ab['control_rate']:.5f} (n={ab['n_control']})",
        f"- treated rate: {ab['treated_rate']:.5f} (n={ab['n_treated']})",
        f"- absolute lift: {ab['absolute_lift']:.5f} "
        f"CI [{ab['absolute_lift_ci'][0]:.5f}, {ab['absolute_lift_ci'][1]:.5f}]",
        f"- relative lift: {ab['relative_lift']:.2%}",
        f"- p-value: {ab['p_value']:.3e}",
        "",
        "## Test metrics (frozen, single read — all seeds)",
        "",
        "| model | seed | AUUC | Qini | uplift@20 | ipw@20 | dr@20 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]

    def _fmt(v: Any, spec: str = ".4f") -> str:
        try:
            if v is None or (isinstance(v, float) and np.isnan(v)):
                return "n/a"
            return format(float(v), spec)
        except (TypeError, ValueError):
            return "n/a"

    for _, r in test_df.iterrows():
        seed_label = r.get("seed")
        if seed_label is None or (
            isinstance(seed_label, float) and np.isnan(seed_label)
        ):
            seed_label = "-"
        lines.append(
            f"| {r['name']} | {seed_label} | {_fmt(r.get('auuc'))} | "
            f"{_fmt(r.get('qini'), '.2f')} | {_fmt(r.get('uplift_at_20'))} | "
            f"{_fmt(r.get('ipw_policy_value_20'), '.5f')} | "
            f"{_fmt(r.get('dr_policy_value_20'), '.5f')} |"
        )

    if bootstrap and bootstrap.get("paired_diffs"):
        lines += ["", f"## Paired Poisson Bootstrap Differences (Seed 0, "
                  f"{bootstrap['resamples']} resamples)", "",
                  "| Contrast | Mean | 95% CI | Crosses zero |", "|---|---:|---|---|"]
        for contrasts in bootstrap["paired_diffs"].values():
            for label, diff in contrasts.items():
                lo, hi = diff["ci"]
                spec = "+.2f" if label.endswith("_qini") else "+.6f"
                lines.append(f"| {label} | {diff['mean']:{spec}} | [{lo:{spec}}, {hi:{spec}}] "
                             f"| {diff['crosses_zero']} |")

    if seed_summary:
        lines += [
            "",
            "## Multi-seed summary (mean +/- std across all seeds)",
            "",
            "| model | n_seeds | AUUC mean | AUUC std | Qini mean | Qini std |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for mname, mstats in seed_summary.items():
            auuc_s = mstats.get("auuc", {}) if isinstance(mstats, dict) else {}
            qini_s = mstats.get("qini", {}) if isinstance(mstats, dict) else {}
            n_seeds = auuc_s.get("n_seeds", qini_s.get("n_seeds", 1))
            lines.append(
                f"| {mname} | {n_seeds} | "
                f"{_fmt(auuc_s.get('mean'))} | {_fmt(auuc_s.get('std'))} | "
                f"{_fmt(qini_s.get('mean'), '.2f')} | {_fmt(qini_s.get('std'), '.2f')} |"
            )

    if v2_artifacts:
        v2_artifacts = _jsonable(v2_artifacts)
        lines += ["", "## v2 Experimentation & Causal Pillars", ""]
        summary = v2_artifacts.get("summary", {})
        lines.append(f"- protocol: `{summary.get('protocol', 'n/a')}`")
        lines.append(f"- artifacts: {', '.join(summary.get('artifacts', []))}")
        audit = v2_artifacts.get("audit", {})
        if audit:
            srm = audit.get("srm", {})
            cuped = audit.get("cuped", {})
            lines += [
                "",
                "### Experimentation audit",
                "",
                f"- SRM p-value (vs design ratio): {_fmt(srm.get('p_value'), '.3e')}",
                f"- CUPED variance reduction: "
                f"{_fmt(cuped.get('variance_reduction'), '.3f')}",
                f"- CUPED effective-n multiplier: "
                f"{_fmt(cuped.get('effective_n_multiplier'), '.2f')}",
            ]
        dowhy = v2_artifacts.get("dowhy", {})
        if dowhy and "error" not in dowhy:
            bi = dowhy.get("backdoor_identification", {})
            lines += [
                "",
                "### DoWhy causal DAG",
                "",
                "- backdoor subset of pre-treatment: "
                f"`{bi.get('backdoor_subset_of_pretreatment')}`",
                f"- n backdoor vars: {_fmt(bi.get('n_backdoor'), '.0f')}",
            ]
        semi = v2_artifacts.get("semi", {})
        if semi and "error" not in semi:
            lines += ["", "### Semi-synthetic CATE recovery (strictly out-of-sample)", ""]
            suite = semi.get("suite", {}).get("results", {})
            for dgp_name, learners in suite.items():
                best = min(
                    ((v.get("pehe"), k) for k, v in learners.items() if "pehe" in v),
                    default=(None, "-"),
                )
                lines.append(f"- {dgp_name}: best OOS PEHE {_fmt(best[0])} ({best[1]})")
        lab = v2_artifacts.get("synthetic_lab", {})
        if lab and "estimator_comparison" in lab:
            est = lab["estimator_comparison"]
            lines += [
                "",
                "### Controlled Synthetic Causal Lab",
                "",
                f"- True ATE: {_fmt(est.get('true_ate'))}",
            ]
            for name, value in est["estimators"].items():
                lines.append(f"- {name}: {_fmt(value['ate'])}")
    (out_dir / "report.md").write_text("\n".join(lines) + "\n")
