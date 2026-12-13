"""Tests for cost-sensitive policy valuation and the v2 benchmark stage."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from uplift.causal.policy import (
    aipw_policy_value_with_se,
    cost_sensitive_policy_frontier,
    exact_policy_regret,
)


def _simulate_policy_data(seed: int = 0, n: int = 4000):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 6))
    e = 1 / (1 + np.exp(-0.8 * X[:, 0]))
    tau = 0.05 + 0.1 * (X[:, 0] > 0)
    mu0 = np.clip(0.1 + 0.05 * X[:, 1], 0, 0.8)
    mu1 = mu0 + tau
    W = rng.binomial(1, e).astype(int)
    p = np.where(W == 1, mu1, mu0)
    y = rng.binomial(1, np.clip(p, 0, 1)).astype(float)
    return X, W, y, tau, mu0, mu1, e


def test_aipw_policy_value_unbiased() -> None:
    X, W, y, tau, mu0, mu1, e = _simulate_policy_data()
    # Treat-all policy: AIPW value should be close to mean(mu1).
    act = np.ones(len(y))
    res = aipw_policy_value_with_se(y, W, act, mu0, mu1, e)
    true_val = float(np.mean(mu1))
    assert abs(res["policy_value"] - true_val) < 0.03
    assert res["ci_low"] < res["policy_value"] < res["ci_high"]
    assert res["se"] > 0


def test_aipw_double_robustness_wrong_propensity() -> None:
    """AIPW stays ~unbiased when outcome models are correct even if the
    propensity is misspecified (double robustness)."""
    X, W, y, tau, mu0, mu1, e_true = _simulate_policy_data()
    # Use a deliberately wrong constant propensity.
    e_wrong = np.full(len(y), 0.5)
    act = (tau > 0.08).astype(float)
    res = aipw_policy_value_with_se(y, W, act, mu0, mu1, e_wrong)
    # With correct mu0/mu1 the AIPW value is consistent regardless of e.
    assert np.std(e_true) > 0.1
    assert abs(res["policy_value"] - np.mean(np.where(act, mu1, mu0))) < 0.03
    assert res["se"] > 0


def test_exact_policy_regret() -> None:
    rng = np.random.default_rng(0)
    tau_true = rng.normal(0, 0.1, 1000)
    oracle_act = (tau_true > 0).astype(float)
    res = exact_policy_regret(tau_true, oracle_act, cost_ratio=0.0)
    # Oracle policy has zero regret.
    assert res["regret"] == pytest.approx(0.0, abs=1e-9)
    # Treat-none has positive regret when some tau > 0.
    res_none = exact_policy_regret(tau_true, np.zeros(1000), cost_ratio=0.0)
    assert res_none["regret"] > 0


def test_cost_sensitive_frontier_runs() -> None:
    X, W, y, tau, mu0, mu1, e = _simulate_policy_data(n=3000)
    n_te = 1500
    tau_by_model = {"oracle": tau[n_te:]}
    crs = (0.0, 0.08, 0.12)
    res = cost_sensitive_policy_frontier(
        y_tr=y[:n_te], W_tr=W[:n_te], X_tr=X[:n_te],
        y_te=y[n_te:], W_te=W[n_te:], X_te=X[n_te:],
        tau_by_model=tau_by_model,
        mu0_te=mu0[n_te:], mu1_te=mu1[n_te:],
        propensity=0.5,
        cost_ratios=crs,
    )
    assert "frontier" in res and "tree_rules" in res
    rows = res["frontier"]
    policies = {r["policy"] for r in rows}
    assert {"treat_none", "treat_all", "cate_threshold", "dr_policy_tree"} <= policies
    # treat_all net policy value decreases linearly by exactly delta_cr.
    ta = {r["cost_ratio"]: r["policy_value"] for r in rows if r["policy"] == "treat_all"}
    assert set(ta) == set(crs)
    assert ta[0.08] == pytest.approx(ta[0.0] - 0.08, abs=1e-9)
    assert ta[0.12] == pytest.approx(ta[0.0] - 0.12, abs=1e-9)
    # At cr=0.12 (between tau_low=0.05 and tau_high=0.15), selective oracle beats treat_all.
    sel = [
        r["policy_value"]
        for r in rows
        if r["policy"] == "cate_threshold" and r["cost_ratio"] == 0.12
    ][0]
    assert sel > ta[0.12]


def _make_smoke_data(tmp_path: Path) -> Path:
    import pandas as pd

    from uplift.data.schema import FEATURE_COLUMNS

    data = tmp_path / "data"
    data.mkdir()
    for name, n, seed in [("train", 1500, 1), ("validation", 500, 2), ("test", 500, 3)]:
        rng = np.random.default_rng(seed)
        X = rng.normal(size=(n, 12))
        W = (rng.random(n) < 0.8).astype(np.int64)
        p = 0.02 + 0.01 * X[:, 1] + 0.08 * W * (X[:, 0] > 0)
        y = (rng.random(n) < np.clip(p, 0, 1)).astype(np.int64)
        df = pd.DataFrame(X, columns=FEATURE_COLUMNS)
        df["treatment"] = W
        df["conversion"] = y
        df["visit"] = ((rng.random(n) < 0.9) & (W == 1)).astype(np.int64)
        df["exposure"] = (rng.random(n) < 0.5).astype(np.int64)
        df.to_parquet(data / f"{name}.parquet", index=False)
    manifest = {
        "known_propensity": 0.8,
        "n_rows": 2500,
        "observed_treatment_rate": 0.8,
        "observed_conversion_rate": 0.02,
        "source_sha256": "fixture",
        "split_counts": {"train": 1500, "validation": 500, "test": 500},
    }
    (data / "manifest.json").write_text(json.dumps(manifest))
    return data


def test_run_benchmark_v2_artifacts(tmp_path: Path) -> None:
    from uplift.experimentation.benchmark import run_benchmark

    data = _make_smoke_data(tmp_path)
    out = tmp_path / "bench"
    manifest = run_benchmark(
        data, out, max_train=1200, max_val=400, max_test=400,
        n_boot=5, do_bootstrap=False, run_v2=True,
    )
    assert manifest["ordering_ok"] is True
    assert manifest["protocol"] == "causal-platform-v2"
    for fname in (
        "analysis_plan.json", "manifest.json", "metrics.json",
        "test_metrics.csv", "report.md",
        "experimentation_audit.json", "dowhy_refutation.json",
        "semi_synthetic_pehe.json", "policy_frontier.json", "synthetic_causal_lab.json",
    ):
        assert (out / fname).exists(), fname
    policy = json.loads((out / "policy_frontier.json").read_text())
    assert policy["aipw_reference"]["model"] == "t_learner_logistic"
    assert policy["exact_regret"]["regret"] > 0
    assert all(row["model"] != "outcome_only" for row in policy["frontier"]["frontier"])
    audit = json.loads((out / "dowhy_refutation.json").read_text())
    assert audit["cinelli_hazlett"]["se"] == pytest.approx(audit["refutations"]["se"])
    report = (out / "report.md").read_text().split("### Controlled Synthetic Causal Lab")[1]
    assert "obs_aipw" in report and "n/a" not in report
    # Zero "error" keys recursively across the JSON artifacts.
    for fname in (
        "experimentation_audit.json", "dowhy_refutation.json",
        "semi_synthetic_pehe.json", "policy_frontier.json", "synthetic_causal_lab.json",
    ):
        payload = json.loads((out / fname).read_text())

        def _has_error(o):
            if isinstance(o, dict):
                return "error" in o or any(_has_error(v) for v in o.values())
            if isinstance(o, list):
                return any(_has_error(v) for v in o)
            return False

        assert not _has_error(payload), fname
    import os
    import subprocess
    import sys

    import pandas as pd

    test_df = pd.read_csv(out / "test_metrics.csv")
    names = set(test_df["name"])
    for expected in ("x_learner", "r_learner", "linear_dml", "nonparam_dml", "causal_forest_dml"):
        assert expected in names, expected
    fig_out = tmp_path / "v2_fig.png"
    env = {**os.environ, "UPLIFT_RESULTS_DIR": str(out), "UPLIFT_FIGURE_OUT": str(fig_out)}
    repo_root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [sys.executable, str(repo_root / "scripts" / "render_figure.py")],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert fig_out.exists() and fig_out.stat().st_size > 10_000


def test_run_benchmark_v2_disabled_backward_compat(tmp_path: Path) -> None:
    from uplift.experimentation.benchmark import run_benchmark

    data = _make_smoke_data(tmp_path)
    out = tmp_path / "bench_v1"
    manifest = run_benchmark(
        data, out, max_train=800, max_val=300, max_test=300,
        n_boot=5, do_bootstrap=False, run_v2=False,
    )
    assert manifest["ordering_ok"] is True
    # v1 artifacts still produced; v2-only artifacts absent.
    assert (out / "analysis_plan.json").exists()
    assert not (out / "experimentation_audit.json").exists()
