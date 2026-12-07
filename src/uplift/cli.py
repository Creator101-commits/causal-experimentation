"""Command-line interface for experimentation and uplift modeling."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import typer

from uplift import __version__
from uplift.data.schema import extract_features_and_targets
from uplift.data.split import train_val_test_split_uplift
from uplift.data.synthetic import generate_synthetic_uplift_data
from uplift.evaluation.policy_value import compute_policy_assignment, doubly_robust_policy_value
from uplift.evaluation.uplift_metrics import auuc_score, qini_score, uplift_at_k
from uplift.experimentation.ab_test import ABTestAnalyzer
from uplift.experimentation.power import PowerCalculator
from uplift.models.baselines import OutcomeOnlyLearner, RandomPolicy, TreatAllPolicy
from uplift.models.doubly_robust import DoublyRobustLearner
from uplift.models.s_learner import SLearner
from uplift.models.t_learner import TLearner
from uplift.reporting.tables import (
    format_ab_test_table,
    format_model_comparison_table,
    format_power_table,
)

app = typer.Typer(help="Experimentation and Uplift Modeling CLI.", no_args_is_help=True)


@app.command()
def version() -> None:
    """Print the installed package version."""
    typer.echo(__version__)


@app.command()
def power(
    baseline_rate: float = typer.Option(0.04, help="Control conversion rate (e.g. 0.04)."),  # noqa: B008
    mde: float = typer.Option(0.005, help="Absolute minimum detectable effect (e.g. 0.005)."),  # noqa: B008
    alpha: float = typer.Option(0.05, help="Two-sided alpha."),  # noqa: B008
    target_power: float = typer.Option(0.80, help="Target power (1 - beta)."),  # noqa: B008
    treatment_ratio: float = typer.Option(0.85, help="Treatment allocation ratio."),  # noqa: B008
) -> None:
    """Run prospective power analysis and sample size determination."""
    res = PowerCalculator.calculate_sample_size(
        baseline_rate=baseline_rate,
        mde_absolute=mde,
        alpha=alpha,
        power=target_power,
        treatment_ratio=treatment_ratio,
    )
    typer.echo(format_power_table(res))


@app.command()
def ab_test(
    samples: int = typer.Option(5000, help="Number of samples to generate for A/B test."),  # noqa: B008
    alpha: float = typer.Option(0.05, help="Significance level."),  # noqa: B008
) -> None:
    """Run randomized A/B experiment evaluation and covariate balance audit."""
    df = generate_synthetic_uplift_data(n_samples=samples, random_state=42)
    res = ABTestAnalyzer.analyze(df["treatment"], df["conversion"], alpha=alpha)
    typer.echo("\nSynthetic Randomized A/B Test Results:")
    typer.echo(format_ab_test_table(res))

    X, W, _ = extract_features_and_targets(df)
    smds = ABTestAnalyzer.check_covariate_balance(X, W)
    max_smd = max(smds.values())
    typer.echo(f"\nCovariate Balance: Max SMD = {max_smd:.4f} (< 0.10 indicates balanced arms)")


@app.command()
def compare(
    samples: int = typer.Option(6000, help="Sample size for benchmark comparison."),  # noqa: B008
) -> None:
    """Benchmark baselines, S-Learner, T-Learner, and Doubly Robust estimators."""
    df = generate_synthetic_uplift_data(n_samples=samples, random_state=42)
    train_df, val_df, test_df = train_val_test_split_uplift(df, random_state=42)

    X_tr, W_tr, y_tr = extract_features_and_targets(train_df)
    X_te, W_te, y_te = extract_features_and_targets(test_df)

    models = {
        "Random": RandomPolicy(),
        "Constant ATE ranking": TreatAllPolicy(),
        "OutcomeOnly": OutcomeOnlyLearner(),
        "S-Learner (Logistic)": SLearner(estimator_type="logistic"),
        "T-Learner (Logistic)": TLearner(estimator_type="logistic"),
        "Doubly Robust (AIPW)": DoublyRobustLearner(known_propensity=0.85),
    }

    nuisance = TLearner().fit(X_tr, W_tr, y_tr)
    mu0_pred, mu1_pred = nuisance.predict_outcomes(X_te)
    results: dict[str, dict[str, float]] = {}

    for name, model in models.items():
        model.fit(X_tr, W_tr, y_tr)
        tau_pred = model.predict_uplift(X_te)

        actions_20 = compute_policy_assignment(tau_pred, budget_fraction=0.20)
        dr_val = doubly_robust_policy_value(
            y_te, W_te, actions_20, mu0_pred, mu1_pred, propensity=0.85
        )

        results[name] = {
            "auuc": auuc_score(y_te, W_te, tau_pred),
            "qini": qini_score(y_te, W_te, tau_pred),
            "uplift@10%": uplift_at_k(y_te, W_te, tau_pred, k=0.10),
            "uplift@20%": uplift_at_k(y_te, W_te, tau_pred, k=0.20),
            "policy_value_20%": dr_val,
        }

    typer.echo("\nSynthetic Uplift Modeling Benchmark Results:")
    typer.echo(format_model_comparison_table(results))


@app.command("prepare-data")
def prepare_data(
    out: Path = typer.Option(..., "--out", help="Output directory for partitions."),  # noqa: B008
    data_dir: Path = typer.Option(  # noqa: B008
        Path("data/criteo"), "--data-dir", help="Where to cache the source CSV."
    ),
) -> None:
    """Download, validate, and partition the Criteo uplift dataset."""
    from uplift.data.criteo import download_criteo, prepare_criteo

    csv_path = download_criteo(data_dir)
    manifest = prepare_criteo(csv_path, out)
    typer.echo(
        f"Prepared {manifest['n_rows']} rows -> {out} "
        f"(treatment={manifest['observed_treatment_rate']:.4f}, "
        f"conversion={manifest['observed_conversion_rate']:.5f}, "
        f"duplicates={manifest['duplicate_rows']})"
    )


@app.command()
def benchmark(
    data: Path = typer.Option(..., "--data", help="Prepared data directory."),  # noqa: B008
    out: Path = typer.Option(..., "--out", help="Output directory for artifacts."),  # noqa: B008
    max_train: int | None = typer.Option(None, "--max-train"),  # noqa: B008
    max_val: int | None = typer.Option(None, "--max-val"),  # noqa: B008
    max_test: int | None = typer.Option(None, "--max-test"),  # noqa: B008
    no_bootstrap: bool = typer.Option(False, "--no-bootstrap"),  # noqa: B008
) -> None:
    """Run the frozen uplift benchmark on prepared partitions."""
    from uplift.experimentation.benchmark import run_benchmark

    manifest = run_benchmark(
        data,
        out,
        max_train=max_train,
        max_val=max_val,
        max_test=max_test,
        do_bootstrap=not no_bootstrap,
    )
    typer.echo(
        f"Benchmark complete -> {out} "
        f"(ordering_ok={manifest['ordering_ok']}, "
        f"total={manifest['total_seconds']:.1f}s)"
    )


@app.command()
def report(
    output_file: Path | None = typer.Option(  # noqa: B008
        None,
        "--output",
        "-o",
        help="Optional path to write markdown report to.",
    ),
    samples: int = typer.Option(6000, help="Sample size for report."),  # noqa: B008
) -> None:
    """Generate and display complete research report."""
    df = generate_synthetic_uplift_data(n_samples=samples, random_state=42)
    train_df, _, test_df = train_val_test_split_uplift(df, random_state=42)

    ab_res = ABTestAnalyzer.analyze(df["treatment"], df["conversion"])
    power_res = PowerCalculator.calculate_sample_size(0.04, 0.005)

    X_tr, W_tr, y_tr = extract_features_and_targets(train_df)
    X_te, W_te, y_te = extract_features_and_targets(test_df)

    models = {
        "Random": RandomPolicy(),
        "Constant ATE ranking": TreatAllPolicy(),
        "OutcomeOnly": OutcomeOnlyLearner(),
        "S-Learner": SLearner(estimator_type="logistic"),
        "T-Learner": TLearner(estimator_type="logistic"),
        "Doubly Robust": DoublyRobustLearner(known_propensity=0.85),
    }

    nuisance = TLearner().fit(X_tr, W_tr, y_tr)
    mu0_pred, mu1_pred = nuisance.predict_outcomes(X_te)
    comp_results: dict[str, dict[str, float]] = {}
    for name, model in models.items():
        model.fit(X_tr, W_tr, y_tr)
        tau_pred = model.predict_uplift(X_te)
        actions_20 = compute_policy_assignment(tau_pred, budget_fraction=0.20)
        dr_val = doubly_robust_policy_value(
            y_te, W_te, actions_20, mu0_pred, mu1_pred, propensity=0.85
        )
        comp_results[name] = {
            "auuc": auuc_score(y_te, W_te, tau_pred),
            "qini": qini_score(y_te, W_te, tau_pred),
            "uplift@10%": uplift_at_k(y_te, W_te, tau_pred, k=0.10),
            "uplift@20%": uplift_at_k(y_te, W_te, tau_pred, k=0.20),
            "policy_value_20%": dr_val,
        }

    report_text = f"""# Experimentation & Uplift Modeling Research Report

Data source: seeded synthetic observations, not the Criteo dataset.
All policies in the table target the top 20%; constant ATE is a ranking baseline.
No train/validation tuning or Criteo result is claimed.

## Prospective Power Analysis

{format_power_table(power_res)}

## Randomized A/B Experiment Analysis

{format_ab_test_table(ab_res)}

## Uplift Benchmark Evaluation

{format_model_comparison_table(comp_results)}
"""
    if output_file is not None:
        output_file.parent.mkdir(parents=True, exist_ok=True)
        output_file.write_text(report_text, encoding="utf-8")
        typer.echo(f"Saved report to {output_file}")
    else:
        typer.echo(report_text)


def _dgp_arrays(dgp_name: str, n: int, seed: int) -> tuple[Any, Any, Any, Any]:
    """Return (X, W, y_float, dgp) for a named semi-synthetic DGP."""
    import numpy as np

    from uplift.data import semi_synthetic as ss

    gen = {
        "dgp1": ss.generate_dgp1_sleeping_dogs,
        "dgp2": ss.generate_dgp2_confounded,
        "dgp3": ss.generate_dgp3_sparse_cate,
    }[dgp_name]
    dgp = gen(n=n, seed=seed)
    return np.asarray(dgp.X), np.asarray(dgp.W).ravel(), np.asarray(dgp.y).ravel(), dgp


@app.command("ab-audit")
def ab_audit(
    samples: int = typer.Option(20000, help="Rows for the audit."),  # noqa: B008
    seed: int = typer.Option(42, help="Random seed."),  # noqa: B008
    dgp: str = typer.Option("dgp1", help="Semi-synthetic DGP: dgp1|dgp2|dgp3."),  # noqa: B008
    out: Path | None = typer.Option(None, "--out", help="Optional JSON output path."),  # noqa: B008
) -> None:
    """Run SRM check, covariate balance audit, and Welch t-test on a DGP."""
    import json

    import numpy as np

    from uplift.experimentation.diagnostics import (
        covariate_balance_audit,
        srm_check,
    )
    from uplift.experimentation.hypothesis import welch_t_test

    X, W, y, _ = _dgp_arrays(dgp, samples, seed)
    y_bin = (y > np.median(y)).astype(int) if y.max() > 1.5 else (y > 0.5).astype(int)
    feat = [f"f{i}" for i in range(X.shape[1])]
    srm = srm_check(W, expected_ratio=0.85)
    bal = covariate_balance_audit(X, W, feature_names=feat, max_rows=20000)
    welch = welch_t_test(y_bin.astype(float), W)
    result = {
        "dgp": dgp,
        "n": int(len(W)),
        "srm": {k: (float(v) if isinstance(v, (int, float)) else v) for k, v in vars(srm).items()},
        "balance": {
            "max_abs_smd": float(bal.max_abs_smd),
            "mean_ks_stat": float(bal.mean_ks_stat),
            "propensity_auc": float(bal.propensity_auc),
        },
        "welch": {k: float(v) for k, v in vars(welch).items() if isinstance(v, (int, float))},
    }
    typer.echo(json.dumps(result, indent=2, default=str))
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2, default=str))


@app.command("cuped")
def cuped(
    samples: int = typer.Option(30000, help="Rows for CUPED/CUPAC."),  # noqa: B008
    seed: int = typer.Option(42, help="Random seed."),  # noqa: B008
    dgp: str = typer.Option("dgp1", help="Semi-synthetic DGP."),  # noqa: B008
    placebo_trials: int = typer.Option(40, help="A/A placebo trials."),  # noqa: B008
    out: Path | None = typer.Option(None, "--out", help="Optional JSON output path."),  # noqa: B008
) -> None:
    """Run linear CUPED, cross-fitted CUPAC/Lin, and an A/A placebo check."""
    import json

    from uplift.experimentation.cuped import (
        aa_placebo_validator,
        crossfitted_cupac_lin,
        linear_cuped,
    )

    X, W, y, _ = _dgp_arrays(dgp, samples, seed)
    lin = linear_cuped(X, W, y)
    cupac = crossfitted_cupac_lin(X, W, y, n_folds=5, seed=seed)
    control = W == 0
    placebo = aa_placebo_validator(
        X[control], y[control], n_trials=placebo_trials, seed=seed
    )
    result = {
        "dgp": dgp,
        "linear_cuped": {k: float(v) for k, v in vars(lin).items()},
        "crossfitted_cupac_lin": {k: float(v) for k, v in vars(cupac).items()},
        "aa_placebo": placebo,
    }
    typer.echo(json.dumps(result, indent=2, default=str))
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2, default=str))


@app.command("dowhy-audit")
def dowhy_audit(
    samples: int = typer.Option(6000, help="Rows for the causal audit."),  # noqa: B008
    seed: int = typer.Option(42, help="Random seed."),  # noqa: B008
    n_sims: int = typer.Option(10, help="Refuter simulations."),  # noqa: B008
    out: Path | None = typer.Option(None, "--out", help="Optional JSON output path."),  # noqa: B008
) -> None:
    """Run DoWhy DAG backdoor check, collider demo, refutations, and sensitivity."""
    import json

    import numpy as np
    import pandas as pd

    from uplift.causal.dag import (
        collider_leakage_demo,
        verify_backdoor_identification,
    )
    from uplift.causal.refutation import (
        cinelli_hazlett_sensitivity,
        run_dowhy_refutations,
    )
    from uplift.data.semi_synthetic import generate_dgp1_sleeping_dogs

    dgp = generate_dgp1_sleeping_dogs(n=samples, seed=seed)
    X = np.asarray(dgp.X)
    W = np.asarray(dgp.W).ravel().astype(int)
    y = (np.asarray(dgp.y).ravel() > 0.5).astype(int)
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(X.shape[1])])
    df["treatment"] = W
    df["conversion"] = y
    rng = np.random.default_rng(seed)
    df["exposure"] = np.clip(0.7 * W + rng.normal(0, 0.6, len(df)), 0, 1)
    df["visit"] = np.clip(0.6 * df["exposure"] + rng.normal(0, 0.6, len(df)), 0, 1)

    backdoor = verify_backdoor_identification(df)
    collider = collider_leakage_demo(df, seed=seed)
    refuters = run_dowhy_refutations(X, W, y, n_sims=n_sims, seed=seed)
    ate_v = refuters.get("ate", 0.0)
    se_v = refuters.get("se", 0.01)
    ate = float(ate_v) if isinstance(ate_v, (int, float)) else 0.0
    se = float(se_v) if isinstance(se_v, (int, float)) else 0.01
    se = se if se != 0.0 else 0.01
    sens = cinelli_hazlett_sensitivity(ate=ate, se=se, df_resid=max(len(y) - X.shape[1] - 2, 10))
    result = {
        "backdoor": backdoor,
        "collider": collider,
        "refuters": refuters,
        "cinelli_hazlett": sens,
    }
    typer.echo(json.dumps(result, indent=2, default=str))
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2, default=str))


@app.command("semi-synth")
def semi_synth(
    n: int = typer.Option(4000, help="Rows per DGP."),  # noqa: B008
    seed: int = typer.Option(42, help="Random seed."),  # noqa: B008
    dgp: str = typer.Option("all", help="dgp1|dgp2|dgp3|all."),  # noqa: B008
    out: Path | None = typer.Option(None, "--out", help="Optional JSON output path."),  # noqa: B008
) -> None:
    """Evaluate CATE recovery (PEHE/ATE bias) on semi-synthetic ground-truth DGPs."""
    import json

    from uplift.data import semi_synthetic as ss
    from uplift.evaluation.ground_truth import evaluate_one_dgp

    gens = {
        "dgp1": ss.generate_dgp1_sleeping_dogs,
        "dgp2": ss.generate_dgp2_confounded,
        "dgp3": ss.generate_dgp3_sparse_cate,
    }
    names = list(gens) if dgp == "all" else [dgp]
    result: dict[str, object] = {}
    for name in names:
        d = gens[name](n=n, seed=seed)
        result[name] = {
            "true_ate": ss.true_ate(d),
            "naive_diff_in_means": ss.naive_diff_in_means(d),
            "learners": evaluate_one_dgp(d, seed=seed),
        }
    typer.echo(json.dumps(result, indent=2, default=str))
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2, default=str))


@app.command("policy")
def policy(
    samples: int = typer.Option(8000, help="Rows for policy frontier."),  # noqa: B008
    seed: int = typer.Option(42, help="Random seed."),  # noqa: B008
    dgp: str = typer.Option("dgp1", help="Semi-synthetic DGP."),  # noqa: B008
    out: Path | None = typer.Option(None, "--out", help="Optional JSON output path."),  # noqa: B008
) -> None:
    """Evaluate AIPW policy value and the cost-sensitive policy frontier."""
    import json

    import numpy as np

    from uplift.causal.meta_learners import TLearner
    from uplift.causal.policy import (
        cost_sensitive_policy_frontier,
        exact_policy_regret,
    )
    from uplift.data import semi_synthetic as ss

    gen = {
        "dgp1": ss.generate_dgp1_sleeping_dogs,
        "dgp2": ss.generate_dgp2_confounded,
        "dgp3": ss.generate_dgp3_sparse_cate,
    }[dgp]
    d = gen(n=samples, seed=seed)
    X = np.asarray(d.X, dtype=np.float64)
    W = np.asarray(d.W).ravel().astype(int)
    y = np.asarray(d.y).ravel()
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(y))
    cut = int(0.7 * len(y))
    tr, te = perm[:cut], perm[cut:]

    learner = TLearner()
    learner.fit(X[tr], W[tr], y[tr])
    tau_te = learner.predict_uplift(X[te])
    mu0_tr = learner._mu0.predict(X[tr]) if hasattr(learner, "_mu0") else np.zeros(len(tr))
    mu1_tr = learner._mu1.predict(X[tr]) if hasattr(learner, "_mu1") else np.zeros(len(tr))
    mu0_te = learner._mu0.predict(X[te]) if hasattr(learner, "_mu0") else np.zeros(len(te))
    mu1_te = learner._mu1.predict(X[te]) if hasattr(learner, "_mu1") else np.zeros(len(te))
    propensity = np.full(len(te), 0.85)

    frontier = cost_sensitive_policy_frontier(
        y[tr], W[tr], X[tr], y[te], W[te], X[te],
        tau_by_model={"t_learner": tau_te},
        mu0_tr=mu0_tr, mu1_tr=mu1_tr, mu0_te=mu0_te, mu1_te=mu1_te,
        propensity=propensity,
    )
    tau_true_te = np.asarray(d.tau_true).ravel()[te]
    regret = exact_policy_regret(tau_true_te, (tau_te > 0).astype(int))
    result = {"dgp": dgp, "frontier": frontier, "exact_regret_t_learner": regret}
    typer.echo(json.dumps(result, indent=2, default=str))
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2, default=str))


@app.callback()
def _main() -> None:
    """Run Uplift Modeling commands."""


if __name__ == "__main__":
    app()
