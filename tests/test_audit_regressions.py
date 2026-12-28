import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from uplift.causal.synthetic_lab import generate_synthetic_causal_lab_data
from uplift.cli import _dgp_arrays, app
from uplift.evaluation.calibration import compute_uplift_calibration
from uplift.experimentation.benchmark import _xgb_device


def test_synthetic_lab_counterfactuals_and_assignment() -> None:
    data = generate_synthetic_causal_lab_data(n=5000, seed=42)
    np.testing.assert_allclose(data.tau_true, data.mu1_true - data.mu0_true)
    assert np.std(data.propensity_obs) > 0.05
    assert np.corrcoef(data.propensity_obs, data.W_obs)[0, 1] > 0.1
    assert abs(np.corrcoef(data.propensity_obs, data.W_rct)[0, 1]) < 0.05


def test_calibration_ties_and_missing_arms() -> None:
    bins = compute_uplift_calibration(np.ones(10), np.repeat([0, 1], 5), np.zeros(10), 5)
    assert [b.n_samples for b in bins] == [2] * 5
    assert np.isnan(bins[0].observed_uplift)
    assert bins[2].observed_uplift == 0


@pytest.mark.parametrize("name", ["dgp1", "dgp2", "dgp3"])
def test_realized_effects_and_assignment(name: str) -> None:
    *_, dgp = _dgp_arrays(name, 2000, 42)
    np.testing.assert_allclose(dgp.tau_true, dgp.mu1_true - dgp.mu0_true)
    result = CliRunner().invoke(app, ["ab-audit", "--dgp", name, "--samples", "2000"])
    assert result.exit_code == 0, result.exception
    srm = json.loads(result.output)["srm"]
    if name == "dgp2":
        assert "not_applicable" in srm
    else:
        assert srm["expected_ratio"] == (0.5 if name == "dgp3" else 0.85)


def test_policy_cli_observational(tmp_path: Path) -> None:
    path = tmp_path / "policy.json"
    result = CliRunner().invoke(app, ["policy", "--dgp", "dgp2", "--out", str(path)])
    assert result.exit_code == 0, result.exception
    assert json.loads(path.read_text())["frontier"]["frontier"]


def test_artifact_chain(monkeypatch: pytest.MonkeyPatch) -> None:
    from uplift.models.xgboost import DEFAULT_XGB_PARAMS

    root = Path(__file__).resolve().parents[1] / "results"
    data = json.loads((root / "data-manifest.json").read_text())
    plan = json.loads((root / "analysis_plan.json").read_text())
    assert (
        hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
        == (plan["data_manifest_sha256"])
    )
    assert "device" not in DEFAULT_XGB_PARAMS
    assert _xgb_device() == "cpu"
    monkeypatch.setitem(DEFAULT_XGB_PARAMS, "device", "cuda")
    assert _xgb_device() == "cuda"
    monkeypatch.delitem(DEFAULT_XGB_PARAMS, "device", raising=False)
    assert _xgb_device() == "cpu"
