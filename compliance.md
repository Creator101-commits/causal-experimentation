# Compliance & Remediation Checklist — `causal-experimentation`

## Local remediation status

Local pytest: 93 passed. Ruff and mypy over `src` passed. No new production benchmark was run. The original findings below describe the baseline; unchecked items still require implementation or verification. Local tests do not establish the validity of archived metrics.

Kaggle CPU: rerun Criteo, policy, calibration, sensitivity and synthetic studies. Verify all seeds, hashes and timestamp stability. The historical selection and manifest files were resynchronized; no new evaluation was substituted.

## Overview & Baseline

- **Audit Target**: `/Users/sreeharshak/Dev/python/causal-experimentation` (audited at `HEAD = 7e5a3e3`, benchmark artifacts produced from `5968cef`)
- **Total Issues**: **24** (**4 High**, **12 Medium**, **8 Low**)
- **Baseline Verification Status**:
  - `pytest`: **2 failed, 84 passed, 177 warnings** (`test_run_benchmark_v2_artifacts` and `test_run_benchmark_v2_disabled_backward_compat` fail on macOS due to `ISSUE-01`)
  - `ruff check .`: **Passed** (0 issues)
  - `mypy src` (`strict = true`): **Passed** (0 issues across 35 source files)
  - `git status`: clean working tree
- **Execution Scope Split (Local Fixes vs. Full Kaggle Re-run)**:
  - **Local-only fixes (no full 13.98M Criteo re-run required)**: `ISSUE-01`, `ISSUE-02`, `ISSUE-03`, `ISSUE-04` (README + figure + code), `ISSUE-05` (code fix + regenerating `report.md` from existing JSON or on next run), `ISSUE-06` (syncing `data-manifest.json` from `metrics.json["data_manifest"]` and `xgboost_selection.csv` from `artifacts/kaggle/v2/benchmark/selection/xgboost_selection.csv` if not re-running), `ISSUE-08`, `ISSUE-13`, `ISSUE-14`, `ISSUE-16`, `ISSUE-18`, `ISSUE-19`, `ISSUE-21`, `ISSUE-22`, `ISSUE-24`.
  - **Code fixes that only materialize in `results/*.json` after a fresh full Kaggle benchmark re-run**: `ISSUE-07`, `ISSUE-09`, `ISSUE-10`, `ISSUE-11`, `ISSUE-12`, `ISSUE-15`, `ISSUE-17`, `ISSUE-20`, `ISSUE-23` (plus `ISSUE-05` / `ISSUE-06` cleanly regenerated end-to-end). Fix all code and tests locally first, commit, then trigger one clean Kaggle re-run via `scripts/kaggle_run.sh` (or clearly note in `README.md` if an older `git_sha` artifact is intentionally retained).

---

## Guardrails for the Fixing Agent

1. **NEVER fabricate or hand-edit numeric outputs in `results/`**: Every metric in `results/*.json`, `results/test_metrics.csv`, and `results/selection/*.csv` must come directly from an authentic, reproducible pipeline run. (The sole exception for non-rerun sync is copying exact, unmodified outputs already produced by the same Kaggle run `5968cef` in `metrics.json["data_manifest"]` and `artifacts/kaggle/v2/benchmark/selection/xgboost_selection.csv`.)
2. **Single source of truth**: `README.md`, `results/report.md`, and `image.png` must be strictly derived from the committed `results/*.json` and `results/*.csv` files. Re-render `image.png` with `uv run --with matplotlib python scripts/render_figure.py` after any figure or `results/` change.
3. **Commit code BEFORE running Kaggle**: `scripts/kaggle_run.sh` archives `HEAD` and verifies `manifest.json["git_sha"] == HEAD`. Never run a benchmark on a dirty working tree.
4. **Regression tests for every bug fix**: Every bug fix below must include a targeted regression test (not a mock-heavy or tautological assertion).
5. **Track progress**: Check off each `- [ ]` / `### [ ] ISSUE-XX` item only after both the fix and its verification command pass.

---

## High-Severity Issues

### [ ] ISSUE-01: Fix back-to-back `time.time_ns()` race causing `ordering_ok=False` and 2 pytest failures on macOS
- **Category**: Bug
- **Requires Benchmark Re-run**: No (code + test fix; future benchmark runs will automatically benefit)
- **Locations**:
  - `src/uplift/experimentation/benchmark.py:551-561,805`
  - `src/uplift/experimentation/analysis_plan.py:91-100`
  - `tests/test_policy_and_v2_benchmark.py:139,196`
  - `.github/workflows/ci.yml:16`
- **Problem**:
  `benchmark.py:552-556` executes:
  ```python
  p_sha = write_analysis_plan(plan, plan_path)
  card_write_epoch = now_epoch_ns()

  # ---- First and ONLY read of frozen test.parquet (strictly after freeze)
  first_test_read_epoch = now_epoch_ns()
  ```
  and `benchmark.py:805` checks `ordering_ok = card_write_epoch < first_test_read_epoch`. On macOS (Apple Silicon), `time.time_ns()` has 1-microsecond (1,000 ns) resolution, so two consecutive calls with zero intervening work frequently return the identical integer (`card_write_epoch == first_test_read_epoch`). This causes `ordering_ok` to evaluate to `False`, breaking both `test_run_benchmark_v2_artifacts` and `test_run_benchmark_v2_disabled_backward_compat` locally and flaking `macos-latest` CI. Additionally, `first_test_read_epoch` is captured *before* `_load_partition(data_dir / "test.parquet")` is called.
- **Required Fix**:
  1. Record `card_write_epoch` inside or immediately after `write_analysis_plan(plan, plan_path)` (e.g., after `fsync`/file write finishes) and record `first_test_read_epoch` immediately when opening/reading `test.parquet` (using a monotonic high-resolution clock `time.perf_counter_ns()` for ordering or ensuring `first_test_read_epoch` is taken after/during the `test.parquet` read, and comparing `card_write_epoch <= first_test_read_epoch` or using `time.monotonic_ns()` / `time.perf_counter_ns()` plus a real file-read barrier).
  2. If strict `<` is required by downstream checks (`tests/test_benchmark_e2e.py:131` asserts `manifest["card_write_epoch"] < manifest["first_test_read_epoch"]`), capture `card_write_epoch` before `plan_path.write_text(...)` completes (or right after writing) and capture `first_test_read_epoch` right after opening/reading `test.parquet` (or use `time.perf_counter_ns()`, which has ~41 ns resolution on Apple Silicon, and if equal advance or record the actual post-write / pre-read timestamps with a verified file `stat().st_mtime_ns` / `perf_counter_ns` check).
  3. Add a unit test verifying `ordering_ok` is deterministically `True` across repeated back-to-back calls on macOS.
- **Verification**:
  - `uv run pytest -q tests/test_policy_and_v2_benchmark.py tests/test_benchmark_e2e.py` passes with 0 failures across 5 consecutive runs.

---

### [x] ISSUE-02: Reconcile and disclose Criteo covariate imbalance, 5.3-sigma CUPED ATE shift, and AIPW baseline discrepancy
- **Category**: Methodology / README & Claims
- **Requires Benchmark Re-run**: No (disclosure + diagnostic clarification in `README.md` and `report.md`; optional code check in `diagnostics.py`)
- **Locations**:
  - `README.md:5,13,16-17,80`
  - `results/experimentation_audit.json:27-72,114-135`
  - `results/policy_frontier.json:13-34`
  - `results/test_metrics.csv:2-3`
  - `src/uplift/experimentation/diagnostics.py:87-156`
- **Problem**:
  `README.md:5,13` describes Criteo Uplift v2.1 as a randomized trial with unadjusted ATE `+0.115 pp` (`95% CI [0.108, 0.122]`) and line `16` cites `propensity AUC 0.5076, max |SMD| = 0.0518` without noting that on `n = 8,387,755` rows, an SMD of `0.0518` (`f3`: `-0.0518`, `f6`: `-0.0441`; KS `p = 2.95e-6` for `f6` and `p = 5.09e-5` for `f3` even on the 200k subsample) is a real, well-documented residual imbalance in Criteo v2.1. Because of this imbalance:
  - Linear CUPED on `train` (`results/experimentation_audit.json:128-135`) shifts the ATE from `+0.001152` (Welch `95% CI [0.001065, 0.001239]`) down to `+0.000918` (`95% CI [0.000836, 0.001000]`)—a **5.3-SE discrepancy with completely disjoint CIs**.
  - AIPW policy evaluation with the `t_xgb` outcome nuisance (`results/policy_frontier.json:17,28`) yields `treat_none = 0.002054` and `treat_all = 0.003047` (difference `+0.000993`), whereas the unadjusted constant policies in `results/test_metrics.csv:2-3` are `treat_none = 0.001936` and `treat_all = 0.003089` (difference `+0.001153`).
- **Required Fix**:
  1. Explicitly disclose in `README.md` Section 1 (around lines `13-17`) that while Criteo v2.1 has zero SRM (`p = 0.999` vs. 85/15), it exhibits statistically significant residual pre-treatment covariate imbalance (`max |SMD| = 0.0518` on `f3`, `f6` KS `p = 2.95e-6`, propensity AUC `0.5076`), which causes covariate-adjusted estimators (linear CUPED ATE `+0.092 pp` `[0.084, 0.100]`, AIPW `treat_all - treat_none = +0.099 pp`) to differ meaningfully from the unadjusted diff-in-means ATE (`+0.115 pp`).
  2. In `README.md:80`, explain why the AIPW `treat_none` baseline is `+0.002054` (covariate-adjusted AIPW using the `t_xgb` nuisance on `2,795,918` test rows) vs. the raw control rate `0.001936`.
  3. Optionally surface `cuped.ate` and `welch_t_test.mean_diff` side-by-side in `_write_report()` (`benchmark.py:1361-1375`) so `report.md` flags any significant ATE shift under covariate adjustment.
- **Verification**:
  - Verify every number added to `README.md` matches `results/experimentation_audit.json`, `results/policy_frontier.json`, and `results/test_metrics.csv` via a read-only Python verification script.

---

### [x] ISSUE-03: Report paired Poisson bootstrap confidence intervals in `README.md` and `results/report.md`
- **Category**: README & Claims / Methodology
- **Requires Benchmark Re-run**: No (data already exists in `results/metrics.json["bootstrap"]["paired_diffs"]`)
- **Locations**:
  - `README.md:20-40`
  - `src/uplift/experimentation/benchmark.py:1280-1354`
  - `results/metrics.json` (`bootstrap.paired_diffs`)
  - `results/report.md:17-75`
- **Problem**:
  The benchmark spent `2,465.5s` (41 minutes) running 500 paired Poisson(1) bootstrap resamples on seed 0 (`results/manifest.json:18`), yet none of those CIs are reported in `README.md` or `results/report.md` (in fact `benchmark.py:1289` accepts `bootstrap: dict[str, Any] | None = None` in `_write_report()` and never uses it!). Omitting them conceals a critical statistical nuance:
  - `s_learner_xgb_d4_lr0.05` vs. `outcome_only` (seed 0): Qini diff `+41.88`, 95% CI `[-4.67, +88.18]` (`crosses_zero: true`); AUUC diff `+0.000018`, CI `[-0.000002, +0.000037]` (`crosses_zero: true`).
  - `s_learner_xgb_d4_lr0.05` vs. `t_learner_logistic` (seed 0): Qini diff `+24.64`, 95% CI `[-25.80, +74.03]` (`crosses_zero: true`).
  - `causal_forest_dml` vs. `outcome_only` (seed 0): Qini diff `+39.00`, 95% CI `[+8.93, +70.43]` (`crosses_zero: false`, statistically significant even when fit on 250k rows vs. 8.39M); vs. `t_learner_logistic`: `+21.77`, CI `[-20.13, +60.90]` (`crosses_zero: true`).
- **Required Fix**:
  1. Wire the unused `bootstrap` parameter in `_write_report()` (`src/uplift/experimentation/benchmark.py:1289`) to emit a "Paired Poisson Bootstrap Differences (Seed 0, 500 resamples)" markdown table showing `model - outcome_only` and `model - t_learner_logistic` Qini/AUUC diffs, 95% CIs, and `crosses_zero`.
  2. Add a concise paragraph or table column in `README.md` Section 1 reporting these exact paired bootstrap CIs and clearly explaining that on Criteo, baseline conversion propensity (`outcome_only`, Qini `1080.3`) is strongly correlated with uplift, so `s_learner_xgb` seed-0 Qini gain over `outcome_only` is positive (`+41.9`) but its 95% CI `[-4.7, +88.2]` crosses zero (while `causal_forest_dml` `[+8.9, +70.4]` is strictly positive)—contrasting directly with the controlled synthetic lab where `outcome_only` fails.
- **Verification**:
  - Run a test asserting `_write_report()` renders the paired bootstrap section when `bootstrap` is provided, and verify `README.md` values against `results/metrics.json["bootstrap"]["paired_diffs"]`.

---

### [ ] ISSUE-04: Fix policy frontier cherry-picking in `README.md`, exclude `outcome_only` from `cate_threshold`, and stop plotting a post-hoc test-set envelope as `"Best CATE"`
- **Category**: README & Claims / Methodology / Bug
- **Requires Benchmark Re-run**: Choice — `README.md` disclosure and `scripts/render_figure.py` fix work immediately on existing `results/policy_frontier.json`; excluding `outcome_only` from `cate_threshold` in `benchmark.py` takes effect on the next benchmark run.
- **Locations**:
  - `README.md:80`
  - `src/uplift/experimentation/benchmark.py:1085-1088`
  - `scripts/render_figure.py:788-811`
  - `results/policy_frontier.json`
- **Problem**:
  1. **Selective reporting in `README.md:80`**: At `cost/value = 0.002`, README cites `s_learner_xgb` (`+0.002767`) and `causal_forest_dml` (`+0.002719`), omitting that simpler `t_learner_logistic` (`+0.002748`, #2) and `s_learner_logistic` (`+0.002724`, #3) outperform `causal_forest_dml`, naive `outcome_only` (`+0.002697`) outperforms `dr_xgboost`/`t_learner_xgb`/`linear_dml`/`r_learner`/`x_learner`/`nonparam_dml`, and `dr_policy_tree` fails completely on Criteo (`depth_2 = 0.002054` treating `0.0%`, `depth_3 = 0.002043`, `depth_4 = 0.002008`—all `<= treat_none`).
  2. **Category error in `benchmark.py:1085-1088`**: `benchmark.py` only skips `("random", "treat_none", "treat_all")` when populating `tau_by_model`, so `outcome_only` (which outputs predicted conversion probability `P(Y=1|X)`, NOT a CATE estimate `tau(X)`) is thresholded with `P(Y=1|X) > cost_ratio` and labeled `policy: "cate_threshold"` in `policy_frontier.json:146-200`.
  3. **Post-hoc test-set envelope in `scripts/render_figure.py:803-805`**: Panel (e) computes `"Best CATE"` as `max(policy_value)` across ALL `cate_threshold` models (including `outcome_only`) *separately at each `cost_ratio` on the test set* (mixing `t_learner_logistic` at `cr=0.0` with `s_learner_xgb_d4_lr0.05` at `cr >= 0.0005`), rather than plotting a single validation-selected learner.
- **Required Fix**:
  1. In `src/uplift/experimentation/benchmark.py:1085-1088`, exclude `"outcome_only"` from `cate_threshold` (or evaluate it under a distinct `"outcome_only_budget_matched"` / `"risk_threshold"` policy label so it is never conflated with CATE thresholding).
  2. In `scripts/render_figure.py:788-811`, replace the post-hoc pointwise `"Best CATE"` test-set max with the single validation-selected best uplift model (e.g., `s_learner_xgb_d4_lr0.05`, read from `results/selection/xgboost_selection.csv` or `analysis_plan.json`) and label it explicitly (e.g., `"S-XGB (val-selected)"`), plus optionally plot `t_learner_logistic` or `causal_forest_dml`. Re-render `image.png`.
  3. In `README.md:80`, report the Criteo policy frontier honestly: include `t_learner_logistic` (`+0.002748`), note that `DRPolicyTree` collapses to `<= treat_none` (`0.002008–0.002054`) under Criteo's sparse 0.3% conversion rate on the 50k subsample, and note why `outcome_only` performs competitively on Criteo (`+0.002697`) compared to the synthetic lab (`-0.00535`).
- **Verification**:
  - `uv run --with matplotlib python scripts/render_figure.py` succeeds with 0 figure check failures.
  - Inspect Panel (e) of `image.png` to confirm the legend names a single validation-selected model, not `"Best CATE"`.

---

## Medium-Severity Issues

### [x] ISSUE-05: Fix `_write_report()` key-path bug that prints `n/a` for all Controlled Synthetic Causal Lab estimators in `results/report.md`
- **Category**: Bug
- **Requires Benchmark Re-run**: No (fix code + add test; regenerate `report.md` cleanly on next run or via a dedicated helper script reading committed JSONs)
- **Locations**:
  - `src/uplift/experimentation/benchmark.py:1396-1409`
  - `results/report.md:99-105`
  - `results/synthetic_causal_lab.json:5-89`
- **Problem**:
  `results/report.md:102-105` currently reads:
  ```markdown
  - True ATE: 0.0070
  - RCT diff-in-means: n/a
  - Naive observational (confounded): n/a
  - Observational AIPW (adjusted): n/a
  - Unobserved confounding AIPW: n/a
  ```
  Root cause: `benchmark.py:1398` sets `est = lab["estimator_comparison"]` and then looks up `est.get("rct_diff_in_means")`, `est.get("obs_naive")`, `est.get("obs_aipw")`, and `est.get("unobserved_confounding_aipw")` directly on `est`, whereas `synthetic_lab.py:345-350` nests them inside `est["estimators"]` and does not have an `unobserved_confounding_aipw` key (the collider estimator is `rct_collider_biased` / `obs_collider_biased`).
- **Required Fix**:
  1. In `src/uplift/experimentation/benchmark.py:1396-1409`, read `ests = est.get("estimators", {})` and report `rct_diff_in_means`, `obs_naive`, `obs_ipw`, `obs_aipw`, `obs_linear_dml`, `obs_causal_forest_dml`, and `rct_collider_biased` (removing the non-existent `unobserved_confounding_aipw` lookup).
  2. Add a regression assertion in `tests/test_policy_and_v2_benchmark.py` checking that `report.md` contains finite formatted numbers (not `n/a`) for all synthetic causal lab estimators.
- **Verification**:
  - `uv run pytest -q tests/test_policy_and_v2_benchmark.py` passes and verifies `"RCT diff-in-means: n/a"` is NOT in generated `report.md`.

---

### [x] ISSUE-06: Sync stale `results/data-manifest.json` (broken SHA-256 chain) and stale `results/selection/xgboost_selection.csv`
- **Category**: Provenance
- **Requires Benchmark Re-run**: No (exact matching files already exist in `results/metrics.json["data_manifest"]` and `artifacts/kaggle/v2/benchmark/selection/xgboost_selection.csv`, or will be refreshed automatically on a full re-run)
- **Locations**:
  - `results/data-manifest.json`
  - `results/analysis_plan.json:9`
  - `results/metrics.json` (`data_manifest`)
  - `results/selection/xgboost_selection.csv`
  - `artifacts/kaggle/v2/benchmark/selection/xgboost_selection.csv`
- **Problem**:
  1. `results/data-manifest.json` is stale from initial commit `c7f0ccb`: it lacks `"design_propensity": 0.85` (added in `5968cef`), so its canonical SHA-256 (`5f9dfd08082a164d6282fdcce95c46f330f8a45aa3b5b9b0fe617e8bb10fd95a`) does **not** match `results/analysis_plan.json:9`'s `data_manifest_sha256` (`f8653ccbb6eebd704d73e98b9e8b87b4a903c97a2d88e5fb8c2603eaf4896c32`). Meanwhile `results/metrics.json["data_manifest"]` *does* include `"design_propensity": 0.85` and hashes to `f8653ccb...`.
  2. `results/selection/xgboost_selection.csv` still has Dec 7 `fit_seconds` (`246.14s`, etc.) instead of the Dec 9 Kaggle v2 run's `fit_seconds` (`274.46s`, etc.) in `artifacts/kaggle/v2/benchmark/selection/xgboost_selection.csv`.
- **Required Fix**:
  1. Update `results/data-manifest.json` from `results/metrics.json["data_manifest"]` (or from a fresh Kaggle run) so its canonical `json.dumps(..., sort_keys=True)` SHA-256 equals `results/analysis_plan.json["data_manifest_sha256"]`.
  2. Sync `results/selection/xgboost_selection.csv` with the exact Kaggle run's `selection/xgboost_selection.csv`.
  3. Add a verification check (in a test or sign-off script) that verifies `sha256(results/data-manifest.json) == results/analysis_plan.json["data_manifest_sha256"]` and `plan_sha256(results/analysis_plan.json) == results/manifest.json["analysis_plan_sha256"]`.
- **Verification**:
  - Read-only Python check confirms both SHA-256 digests match `True` and `diff -rq results artifacts/kaggle/v2/benchmark` shows zero unexpected diffs.

---

### [ ] ISSUE-07: Fix Cinelli-Hazlett SE mismatch in `benchmark.py` (mixing covariate-adjusted OLS ATE with unadjusted A/B SE)
- **Category**: Methodology / Bug
- **Requires Benchmark Re-run**: Yes (to refresh `results/dowhy_refutation.json` and `README.md:79`)
- **Locations**:
  - `src/uplift/experimentation/benchmark.py:1042-1050`
  - `src/uplift/causal/refutation.py:62-126`
  - `results/dowhy_refutation.json:84-88,109-120`
- **Problem**:
  `run_dowhy_refutations()` returns the exact covariate-adjusted OLS `ate` (`0.00108861`), `se` (`0.00093758`), `t_stat` (`1.1611`), and `df_resid` (`19986`). However, `benchmark.py:1045-1050` ignores `dowhy_out["refutations"]["se"]` and instead calls `ab_dowhy = ABTestAnalyzer.analyze(Wd, yd)` to pass the **unadjusted** A/B `se_diff` (`0.00093075`) alongside the covariate-adjusted OLS `ate` and `df_resid = 19986`. Consequently, `dowhy_refutation.json` reports two different `se` and `t_stat` values (`0.00093758 / 1.1611` under `refutations` vs. `0.00093075 / 1.1696` under `cinelli_hazlett`).
- **Required Fix**:
  1. In `src/uplift/experimentation/benchmark.py:1045-1050`, extract `ate`, `se`, and `df_resid` directly from `dowhy_out["refutations"]` (falling back to `ols_backdoor_summary(Xd, Wd, yd)` only if missing), and remove the mismatched `ABTestAnalyzer.analyze(Wd, yd)` call for Cinelli-Hazlett.
  2. Add a regression test verifying `dowhy_out["cinelli_hazlett"]["se"] == pytest.approx(dowhy_out["refutations"]["se"])` and `t_stat` equality.
- **Verification**:
  - `uv run pytest -q tests/test_policy_and_v2_benchmark.py tests/test_causal_dowhy_and_econml.py` passes with exact `se`/`t_stat`/`df_resid` agreement between `refutations` and `cinelli_hazlett`.

---

### [x] ISSUE-08: Fix broken `uplift policy` and `uplift ab-audit` CLI subcommands
- **Category**: CLI & Packaging / Bug
- **Requires Benchmark Re-run**: No
- **Locations**:
  - `src/uplift/cli.py:271-276,451-465`
  - `tests/test_cli.py`
- **Problem**:
  1. In `src/uplift/cli.py:451-457` (`policy` command):
     ```python
     learner = TLearner()
     learner.fit(X[tr], W[tr], y[tr])
     tau_te = learner.predict_uplift(X[te])
     mu0_tr = learner._mu0.predict(X[tr]) if hasattr(learner, "_mu0") else np.zeros(len(tr))
     ```
     `TLearner` does NOT have `_mu0` or `_mu1` attributes (it stores `model_control` / `model_treated` and exposes `predict_outcomes(X)`), so `mu0_tr`, `mu1_tr`, `mu0_te`, and `mu1_te` silently fall back to all-zeros!
  2. `cli.py:458` hardcodes `propensity = np.full(len(te), 0.85)` even when `--dgp dgp2` (confounded observational propensity in `[0.10, 0.90]`) or `--dgp dgp3` (50/50 randomized) is passed.
  3. `cli.py:274` (`ab-audit` command) hardcodes `srm_check(W, expected_ratio=0.85)` even for `--dgp dgp2` or `--dgp dgp3` (which have `mean(W) != 0.85`), causing false-positive SRM alarms on valid DGPs.
- **Required Fix**:
  1. In `cli.py:454-457`, use `mu0_tr, mu1_tr = learner.predict_outcomes(X[tr])` and `mu0_te, mu1_te = learner.predict_outcomes(X[te])`.
  2. In `cli.py:458`, use `d.propensity_true[te]` (and `propensity_tr=d.propensity_true[tr]`) from the generated `SemiSyntheticDGP` (or cross-fitted estimated propensity if evaluating observational adjustment).
  3. In `cli.py:274`, derive `expected_ratio` from the selected DGP (`0.85` for `dgp1`, `0.5` for `dgp3`, and for observational `dgp2` either skip/label SRM as N/A or compare against `float(np.mean(dgp.propensity_true))`).
  4. Add CLI tests in `tests/test_cli.py` covering `ab-audit`, `cuped`, `dowhy-audit`, `semi-synth`, and `policy` (asserting non-zero nuisance predictions and valid propensity handling).
- **Verification**:
  - `uv run pytest -q tests/test_cli.py` passes including the new v2 CLI subcommand tests.

---

### [ ] ISSUE-09: Eliminate unused `mu0_tr`/`mu1_tr` nuisance refitting in `cost_sensitive_policy_frontier` and investigate `DRPolicyTree` collapse on Criteo
- **Category**: Bug / Dead Code & Hygiene / Methodology
- **Requires Benchmark Re-run**: Yes (if changing `DRPolicyTree` training cap/nuisance on Criteo)
- **Locations**:
  - `src/uplift/experimentation/benchmark.py:1077-1124`
  - `src/uplift/causal/policy.py:177-291`
- **Problem**:
  `benchmark.py:1097-1124` fits 3-fold stratified `TLearner("logistic")` on `Xp` (`50,000` rows) to produce cross-fitted `mu0_tr` and `mu1_tr` and passes them into `cost_sensitive_policy_frontier(...)`. Inside `policy.py:177-291`, `mu0_tr` and `mu1_tr` are **completely ignored**; instead line `260` calls `crossfit_dr_scores(Xtr, Wtr, ytr, ...)` which fits `HistGradientBoostingClassifier` from scratch on 50k rows (where control has only ~7,500 rows and ~15 conversions total -> ~10 conversions per fold!). The resulting `gamma_tr` pseudo-outcomes are overwhelmed by variance, causing `DRPolicyTree` (`depth_2/3/4`) to treat 0% or perform worse than `treat_none` on Criteo (`results/policy_frontier.json`).
- **Required Fix**:
  1. Either remove the dead `mu0_tr`/`mu1_tr` parameters from `cost_sensitive_policy_frontier` (and the redundant 3-fold loop in `benchmark.py:1097-1109`) OR actually use supplied cross-fitted `(mu0_tr, mu1_tr)` when provided (computing `gamma_tr` directly from them rather than refitting).
  2. For rare binary outcomes like Criteo (`0.29%` conversion), increase `cap_tr` for `DRPolicyTree` (e.g., `250_000`–`500_000` stratified rows on full runs, with regularized `min_samples_leaf` and/or regularized logistic/GBDT nuisances) OR honestly document in `README.md` why shallow `DRPolicyTree` struggles under extreme 0.3% outcome sparsity.
  3. Add a unit test verifying `cost_sensitive_policy_frontier` respects/uses its arguments cleanly without dead parameters.
- **Verification**:
  - `uv run pytest -q tests/test_policy_and_v2_benchmark.py` and `uv run mypy src` pass cleanly.

---

### [ ] ISSUE-10: Fix meaningless `aipw_reference` and trivial self-oracle `exact_regret` in `policy_frontier.json`
- **Category**: Bug / Methodology
- **Requires Benchmark Re-run**: Yes (to regenerate `results/policy_frontier.json`)
- **Locations**:
  - `src/uplift/experimentation/benchmark.py:1111-1128`
  - `results/policy_frontier.json:3-10` and `exact_regret`
- **Problem**:
  1. `benchmark.py:1111-1115` picks `first_tau = next(iter(tau_by_model.values()))` and evaluates `act = (first_tau > 0.0)`. Because `tau_seed0` preserves candidate insertion order, `first_tau` is `outcome_only` (whose predicted probability `P(Y=1|X)` is strictly positive for all users), so `aipw_reference` has `treated_frac: 1.0` and is literally identical to `treat_all` at `cost_ratio = 0.0` (`0.003047`).
  2. `benchmark.py:1125-1128` runs `exact_policy_regret(dgp.tau_true, (dgp.tau_true > 0.0), cost_ratio=0.0)`, evaluating the **oracle against itself**—which trivially produces `regret: 0.0` by identity and provides zero diagnostic information.
- **Required Fix**:
  1. Select a meaningful, explicitly named reference uplift model (e.g., the validation-selected top uplift model such as `s_learner_xgb_d4_lr0.05` or `t_learner_logistic`, storing `"model": ref_name` inside `aipw_reference`).
  2. For `policy_out["exact_regret"]`, evaluate a real fitted learner on a held-out split of `dgp1_sleeping_dogs` (e.g., compare `treat_all`, `outcome_only`, and a fitted `TLearner`/`DRLearner` against oracle), or remove the redundant key since `synthetic_causal_lab.json` already evaluates full multi-learner held-out policy regret.
  3. Add a test asserting `aipw_reference` names a genuine uplift learner and `exact_regret` is not evaluating oracle-vs-oracle.
- **Verification**:
  - `uv run pytest -q tests/test_policy_and_v2_benchmark.py` passes and inspects `policy_frontier.json["aipw_reference"]` and `exact_regret`.

---

### [ ] ISSUE-11: Fix `compute_uplift_calibration` bin collapse on tied predictions and empty-arm `0.0` fallback
- **Category**: Bug / Methodology
- **Requires Benchmark Re-run**: Yes (to regenerate `calibration_bins` and `calibration_mean_gap` in `results/metrics.json` & `test_metrics.csv`)
- **Locations**:
  - `src/uplift/evaluation/calibration.py:26-77`
  - `results/analysis_plan.json:8,18`
  - `results/metrics.json` (`calibration_bins.r_learner`, `calibration_bins.nonparam_dml`)
- **Problem**:
  `results/analysis_plan.json:8,18` specifies `10` `"equal-count bins of predicted uplift vs observed treated-minus-control rate"`. However, `calibration.py:37-49` uses value-threshold quantile edges `(tau > bin_edges[i]) & (tau <= bin_edges[i + 1])` and skips empty bins. On Criteo `results/metrics.json`, heavy point-mass ties in `HistGradientBoosting` predictions caused **`r_learner` to collapse to `[3, 2, 2]` bins** and **`nonparam_dml` to collapse to `[2, 2, 2]` bins** instead of 10! Furthermore, lines `56-57` silently impute `p_t = 0.0` or `p_c = 0.0` if an arm has `0` observations in a bin, producing a fabricated `observed_uplift` and `calibration_gap` instead of `NaN`/`None` or skipping.
- **Required Fix**:
  1. Partition into true equal-count bins via rank order (`np.array_split(np.argsort(tau, kind="stable"), n_bins)`—or tie-aware rank splitting with documented deterministic tie-breaking, matching `benchmark.py:1250-1252` and `hypothesis.py:260-261`) so `len(bins) == n_bins` even under ties.
  2. If `n_t == 0` or `n_c == 0` in a bin, return `float("nan")` (or skip the bin cleanly rather than fabricating `0.0`), and use `np.nanmean` when aggregating `calibration_mean_gap`.
  3. Add a unit test in `tests/test_evaluation.py` with heavily tied `tau` predictions verifying all `n_bins` bins are returned and empty-arm bins do not fabricate `0.0` uplift.
- **Verification**:
  - `uv run pytest -q tests/test_evaluation.py tests/test_tie_aware_metrics.py` passes.

---

### [ ] ISSUE-12: Store realized `tau_true = mu1 - mu0` after probability clipping in `semi_synthetic.py`
- **Category**: Methodology / Bug
- **Requires Benchmark Re-run**: Yes (to refresh `results/semi_synthetic_pehe.json` and `README.md:75-78`)
- **Locations**:
  - `src/uplift/data/semi_synthetic.py:204-219`
- **Problem**:
  In `semi_synthetic.py:205-214`:
  ```python
  mu0 = _baseline_mu0(X, variant)
  mu1 = np.clip(mu0 + tau, 0.001, 0.95)
  ...
  return SemiSyntheticDGP(..., tau_true=tau, mu0_true=mu0, mu1_true=mu1, ...)
  ```
  Whenever `mu0 + tau` falls outside `[0.001, 0.95]`, the outcome-generating probabilities use clipped `mu1`, so the true conditional treatment effect `E[Y(1) - Y(0) | X]` is `mu1 - mu0`, NOT unclipped `tau`. On `dgp2_confounded`, `0.89%` of rows clip even on synthetic covariates (and potentially more on heavy-tailed Criteo covariates). Note that `src/uplift/causal/synthetic_lab.py:98` already fixed this exact bug (`tau_realized = mu1 - mu0`), while `semi_synthetic.py` still stores unclipped `tau`.
- **Required Fix**:
  1. Set `tau_true=mu1 - mu0` in `_assemble()` (`src/uplift/data/semi_synthetic.py:214`).
  2. Add a unit test verifying `np.allclose(dgp.tau_true, dgp.mu1_true - dgp.mu0_true)` across all three DGPs (`dgp1`, `dgp2`, `dgp3`), including extreme covariate inputs that trigger clipping.
- **Verification**:
  - `uv run pytest -q tests/test_causal_dowhy_and_econml.py` passes with the new invariant test.

---

### [ ] ISSUE-13: Replace broken/tautological test assertions in causal and policy test suites
- **Category**: Testing
- **Requires Benchmark Re-run**: No
- **Locations**:
  - `tests/test_policy_and_v2_benchmark.py:42-52` (`test_aipw_double_robustness_wrong_propensity`)
  - `tests/test_causal_dowhy_and_econml.py:62-73` (`test_collider_leakage_demo_biases_ate`)
  - `tests/test_causal_dowhy_and_econml.py:171-183` (`test_dgp1_imbalanced_x_beats_t`)
- **Problem**:
  1. `test_aipw_double_robustness_wrong_propensity` claims to test AIPW double robustness under a misspecified propensity, but `_simulate_policy_data()` uses `e = np.full(n, 0.5)` and the test sets `e_wrong = np.full(len(y), 0.5)` (identical to `e_true`!) and only asserts `np.isfinite(res["policy_value"])` and `res["se"] > 0`—never checking unbiasedness against the true policy value.
  2. `test_collider_leakage_demo_biases_ate` line `72` asserts `assert res["abs_collider_bias"] >= 0.0`—a mathematical tautology since `abs(...) >= 0` is always true.
  3. `test_dgp1_imbalanced_x_beats_t` evaluates PEHE **in-sample** on the training matrix `X` and asserts `pehe_x <= pehe_t * 1.5` (allowing X-learner to be up to 50% *worse* than T-learner, contradicting its docstring).
- **Required Fix**:
  1. In `test_aipw_double_robustness_wrong_propensity`, simulate confounded/non-constant propensity (e.g., `e_true = expit(0.8 * X[:, 0])`), pass a genuinely wrong constant propensity (e.g., `e_wrong = np.full(n, 0.25)`), and assert `abs(res["policy_value"] - true_policy_val) < 0.03` (plus verify a second case with correct `e_true` and wrong `mu0`/`mu1`).
  2. In `test_collider_leakage_demo_biases_ate`, assert `abs(res["collider_bias"] - res["theoretical_asymptotic_bias"]) < 0.05` and `res["abs_collider_bias"] > 0.3`, and verify `res["real_post_treatment"]` is populated.
  3. In `test_dgp1_imbalanced_x_beats_t`, split `dgp` into disjoint train/test sets (70/30), match base learners (or use `gradient_boosting` T-learner vs. `XLearner`), evaluate OOS PEHE, and assert `pehe_x < pehe_t` (with a tight, honest bound).
- **Verification**:
  - `uv run pytest -q tests/test_policy_and_v2_benchmark.py tests/test_causal_dowhy_and_econml.py` passes cleanly.

---

### [ ] ISSUE-14: Add dedicated unit tests for `synthetic_lab.py` and assert `synthetic_causal_lab.json` in `test_run_benchmark_v2_artifacts`
- **Category**: Testing
- **Requires Benchmark Re-run**: No
- **Locations**:
  - `src/uplift/causal/synthetic_lab.py` (646 lines, 0 direct tests)
  - `tests/test_policy_and_v2_benchmark.py:141-152`
- **Problem**:
  `src/uplift/causal/synthetic_lab.py` (646 lines) backs all of `README.md` Section 2, yet has **zero** dedicated unit tests (`grep synthetic_lab tests/` returns no matches). Furthermore, `test_run_benchmark_v2_artifacts` (`tests/test_policy_and_v2_benchmark.py:141-152`) checks 9 artifact filenames and skips `synthetic_causal_lab.json` from both its existence check and its recursive `"error"` check.
- **Required Fix**:
  1. Create `tests/test_synthetic_lab.py` testing:
     - `generate_synthetic_causal_lab_data`: exact `tau_true == mu1_true - mu0_true`, propensity bounds `[0.12, 0.88]`, strong observational confounding (`abs(naive_obs - true_ate) > 0.10`), balanced RCT.
     - `compare_causal_estimators`: `obs_aipw` cuts naive bias by `> 80%` and covers truth; `rct_collider_biased` flips sign / has large bias (`abs_bias > 0.15`); `obs_causal_forest_dml` returns finite `pehe_heldout` and `cate_ci_coverage_heldout`.
     - `monte_carlo_power_and_coverage` (small `n_reps=25`): CUPED RMSE <= unadjusted RMSE (or higher power at high MDE); `obs_naive` and `rct_collider_biased` coverage near 0%; `rct_unadjusted` and `obs_aipw` coverage near 95% (e.g., `>= 0.75` at 25 reps).
     - `evaluate_policy_regret_curve`: `oracle` regret == 0.0, causal learners (`dr_learner`/`x_learner`) beat `outcome_only` and `treat_all` at `cost_ratio = 0.02`.
  2. Add `"synthetic_causal_lab.json"` to both filename tuples in `tests/test_policy_and_v2_benchmark.py:141-152`.
- **Verification**:
  - `uv run pytest -q tests/test_synthetic_lab.py tests/test_policy_and_v2_benchmark.py` passes cleanly.

---

### [ ] ISSUE-15: Tag explicit sample sizes (`n`) inside `experimentation_audit.json` sub-blocks and disclose subsample caps in `README.md`
- **Category**: Methodology / Provenance / README & Claims
- **Requires Benchmark Re-run**: Choice — disclose current subsample sizes (`8,387,755` vs `200,000` vs `20,000` vs `10,000`) in `README.md` immediately; add `"n"` fields in `benchmark.py` for the next re-run.
- **Locations**:
  - `src/uplift/experimentation/benchmark.py:931-998`
  - `results/experimentation_audit.json`
  - `README.md:14-18`
- **Problem**:
  `results/experimentation_audit.json` silently runs different diagnostics on wildly different sample sizes without recording `n` in each block:
  - `srm`, `welch_t_test`, `two_proportion`, `cuped`: full `train` (`n = 8,387,755`; `cuped se = 4.19e-5`)
  - `covariate_balance`, `cupac_lin`, `subgroup_scan`: `n = 200,000` (`cupac_lin se = 2.86e-4`, 6.8x larger SE than `cuped`!)
  - `permutation_ate`: `n = 20,000` (`ate = 0.000653`, `p = 0.597`, completely non-significant despite full-data `p = 0.0`)
  - `aa_placebo`: `n = 10,000` control rows
  In `README.md:16-17`, `covariate_balance` and `CUPAC-Lin` are presented right below `n = 8,387,755` without stating they ran on a 200k subsample (so readers may mistakenly compare CUPED on 8.39M rows with CUPAC-Lin on 200k rows as if they were apples-to-apples!).
- **Required Fix**:
  1. In `benchmark.py:931-998`, record `"n"` (or `"n_rows"`) explicitly inside `covariate_balance`, `cuped`, `cupac_lin`, `permutation_ate`, `aa_placebo`, and `subgroup_scan` (and ideally also run linear CUPED on the exact same 200k `Xc, Wc, yc` slice as `cupac_lin` for a true apples-to-apples CUPED vs. CUPAC-Lin comparison).
  2. In `README.md:15-17`, state the exact sample size for each diagnostic (`SRM & linear CUPED: n = 8,387,755 train`; `covariate balance & CUPAC-Lin: n = 200,000 subsample`; `A/A placebo: 1,000 trials on n = 10,000 control rows`).
- **Verification**:
  - Inspect `experimentation_audit.json` produced by `test_run_benchmark_v2_artifacts` to confirm `"n"` is present in each sub-block, and verify `README.md` matches `benchmark.py` caps.

---

### [x] ISSUE-16: Disclose Criteo's 1,259,545 exact duplicate rows (9.01%) and row-level splitting policy in `README.md`
- **Category**: Methodology / README & Claims
- **Requires Benchmark Re-run**: No
- **Locations**:
  - `src/uplift/data/criteo.py:195-245`
  - `results/data-manifest.json:10-11`
  - `README.md:9-13`
- **Problem**:
  `prepare_criteo` detects `1,259,545` exact duplicate rows across all 16 columns (9.01% of `13,979,592` rows, logged in `data-manifest.json:11` and the Kaggle log line `107`), and `stratified_partition_indices` splits row-by-row across train/val/test without deduplication. Because Criteo Uplift v2.1 has no user IDs and heavy feature discretization/defaults, keeping all rows is standard in the Criteo benchmark literature, *but* leaving 9.01% exact duplicates completely unmentioned in `README.md` invites skepticism about train/test leakage from an experienced interviewer.
- **Required Fix**:
  1. Add a one-sentence methodological note in `README.md` Section 1 disclosing the `1,259,545` (9.01%) identical feature-outcome rows detected by `prepare-data` and explaining why standard Criteo v2.1 protocol retains all 13,979,592 rows (no user identifier exists; identical anonymized feature buckets represent distinct impressions rather than guaranteed duplicate users).
- **Verification**:
  - Confirm `1,259,545` matches `results/data-manifest.json["duplicate_rows"]` and `results/metrics.json["data_manifest"]["duplicate_rows"]`.

---

## Low-Severity & Polish Issues

### [ ] ISSUE-17: Fix misleading `"xgboost_device": "cuda"` in `manifest.json` when XGBoost actually runs on CPU
- **Category**: Bug / Provenance
- **Requires Benchmark Re-run**: Yes (to refresh `results/manifest.json:35`)
- **Locations**:
  - `src/uplift/models/xgboost.py:12-22,57,95-101`
  - `src/uplift/experimentation/benchmark.py:823,1183-1189`
  - `kaggle/kernel-metadata.json:8`
  - `results/manifest.json:35`
- **Problem**:
  `kaggle/kernel-metadata.json:8` has `"enable_gpu": "false"`, and `DEFAULT_XGB_PARAMS` in `src/uplift/models/xgboost.py:12-22` never passes `device="cuda"` to `XGBClassifier`—so XGBoost genuinely runs on CPU (`tree_method="hist"`). Yet `_cuda_available()` (`xgboost.py:99`) checks `xgb.build_info().get("USE_CUDA", False)` (whether the wheel was *compiled* with CUDA support, which is `True` for Linux PyPI wheels even on CPU-only machines!), causing `results/manifest.json:35` to falsely claim `"xgboost_device": "cuda"`.
- **Required Fix**:
  1. Report the *actual configured runtime device* (`DEFAULT_XGB_PARAMS.get("device", "cpu")`), or if GPU acceleration is intended when a real CUDA device exists, probe actual runtime CUDA availability (e.g., fitting a 2-row `XGBClassifier(device="cuda")` in a `try/except`) and pass `device="cuda"` into `make_xgb_classifier` only when that probe succeeds.
  2. Add a unit test ensuring `_xgb_device()` returns `"cpu"` when `XGBClassifier` is configured for CPU.
- **Verification**:
  - `uv run pytest -q tests/test_models.py` and `uv run python -c "from uplift.experimentation.benchmark import _xgb_device; print(_xgb_device())"` outputs `"cpu"` on CPU-only machines.

---

### [x] ISSUE-18: Align package version between `pyproject.toml` (`0.2.0`) and `uplift.__version__` (`0.1.0`)
- **Category**: CLI & Packaging
- **Requires Benchmark Re-run**: No
- **Locations**:
  - `pyproject.toml:3` (`version = "0.2.0"`)
  - `src/uplift/__init__.py:16` (`__version__ = "0.1.0"`)
  - `tests/test_cli.py:14-17` (`assert "0.1.0" in res.output`)
- **Problem**:
  `pyproject.toml` bumped the package version to `0.2.0`, but `src/uplift/__init__.py:16` and `tests/test_cli.py:17` still hardcode `"0.1.0"`, so `uplift version` contradicts installed package metadata (`importlib.metadata.version("causal-experimentation")`).
- **Required Fix**:
  1. Update `src/uplift/__init__.py:16` to `"0.2.0"` (or read dynamically via `importlib.metadata.version("causal-experimentation")` with fallback `"0.2.0"`).
  2. Update `tests/test_cli.py:17` to assert `uplift.__version__` (and `"0.2.0"`).
- **Verification**:
  - `uv run uplift version` prints `0.2.0` and `uv run pytest -q tests/test_cli.py` passes.

---

### [x] ISSUE-19: Fix hardcoded `+` sign in `format_ab_test_table` that prints `+-...%` for negative lifts
- **Category**: Bug
- **Requires Benchmark Re-run**: No
- **Locations**:
  - `src/uplift/reporting/tables.py:13,22`
- **Problem**:
  `tables.py:13` formats `f"+{result.absolute_lift * 100:.3f}%"` and line `22` formats `f"+{result.relative_lift * 100:.2f}%"`. When a treatment has negative lift, this renders `+-0.500%` and `+-12.50%`.
- **Required Fix**:
  1. Replace `+{...:.3f}` / `+{...:.2f}` with `{...:+.3f}` / `{...:+.2f}`.
  2. Add a unit test checking `format_ab_test_table` with a negative `ABTestResult` does not contain `"+-"`.
- **Verification**:
  - `uv run pytest -q tests/test_ab_test.py` passes with negative-lift formatting test.

---

### [ ] ISSUE-20: Plot a smooth curve for Allocation Efficiency in Panel (a) of `image.png`
- **Category**: Polish / Visualization
- **Requires Benchmark Re-run**: Choice — `scripts/render_figure.py` can draw the analytical parabola `p(1-p)/0.25` immediately with markers at `(0.15, 0.5, 0.85)`; `benchmark.py:949` can also compute a denser grid for future runs.
- **Locations**:
  - `src/uplift/experimentation/benchmark.py:948-952`
  - `scripts/render_figure.py:719-734`
  - `image.png` (Panel a)
- **Problem**:
  `benchmark.py:949` evaluates `allocation_efficiency_curve` at only 3 points `(0.15, 0.5, 0.85)`, and `render_figure.py:723` connects those 3 points with straight line segments—producing a sharp tent/triangle instead of the smooth inverted parabola `p(1-p)/0.25`.
- **Required Fix**:
  1. In `benchmark.py:949`, pass a denser grid (e.g., `np.linspace(0.05, 0.95, 19)` including `0.15, 0.5, 0.85`).
  2. In `scripts/render_figure.py:719-734`, plot the smooth analytical curve `p * (1 - p) / 0.25` across `np.linspace(0.05, 0.95, 91)` and overlay circle markers at the exact evaluated ratios from `experimentation_audit.json`. Re-render `image.png`.
- **Verification**:
  - `uv run --with matplotlib python scripts/render_figure.py` succeeds and Panel (a) shows a smooth parabola with highlighted 85/15 and 50/50 points.

---

### [ ] ISSUE-21: Fix stale docstrings and leftover cross-repo reference
- **Category**: Dead Code & Hygiene
- **Requires Benchmark Re-run**: No
- **Locations**:
  - `src/uplift/experimentation/analysis_plan.py:4-5`
  - `scripts/render_figure.py:3-7`
  - `src/uplift/evaluation/bootstrap.py:1`
- **Problem**:
  1. `analysis_plan.py:4-5` states `"mirroring the frozen-protocol pattern used by the recommender benchmark."` (leftover reference to another repository).
  2. `scripts/render_figure.py:3-7` documents the old 7-panel v1 figure (`(a) Qini curves ... (g) observed uplift by decile`), even though `_render_v2()` produces the 6-panel v2 `image.png`.
  3. `src/uplift/evaluation/bootstrap.py:1` says `"Paired bootstrap confidence intervals"`, whereas `compute_bootstrap_ci` is single-model (unpaired) multinomial bootstrap.
- **Required Fix**:
  Update all three docstrings to accurately describe the current standalone codebase.
- **Verification**:
  - `grep -rn "recommender" src/ scripts/ tests/ README.md` returns zero matches; `uv run ruff check .` passes.

---

### [ ] ISSUE-22: Clean up dead code and redundant variables across `src/`
- **Category**: Dead Code & Hygiene
- **Requires Benchmark Re-run**: No
- **Locations**:
  - `src/uplift/reporting/tables.py:64-76` (`format_calibration_table` — unused everywhere)
  - `src/uplift/config.py:17,30` (`CRITEO_KNOWN_PROPENSITY`, `BUDGET_GRID` — unused everywhere)
  - `src/uplift/evaluation/uplift_metrics.py:229-261` (`curve_from_prefix`, `_curve_from_sorted` — unused legacy helpers)
  - `src/uplift/experimentation/benchmark.py:595,597,654-655` (duplicate `scores_seed0` and `tau_seed0` dicts storing identical `(name, tau)` pairs)
  - `src/uplift/evaluation/bootstrap.py` (`compute_bootstrap_ci` unused in `src/`, only tested in `tests/test_evaluation.py:68-79`)
- **Required Fix**:
  1. Remove or consolidate dead internal helpers (`curve_from_prefix`, `_curve_from_sorted`, duplicate `tau_seed0`, unused config constants `CRITEO_KNOWN_PROPENSITY` and `BUDGET_GRID`).
  2. Either wire `format_calibration_table` into `cli.py`/`tables` with a unit test, or remove it if not part of the public API.
  3. Either remove `bootstrap.py` (if superseded by `weighted_bootstrap.py`) or clearly document it as a standalone single-model utility.
- **Verification**:
  - `uv run ruff check .`, `uv run mypy src`, and `uv run pytest -q` all pass.

---

### [ ] ISSUE-23: Fix inverted monotonicity in negative sleeping-dog region of `_tau_dgp1`
- **Category**: Methodology / Polish
- **Requires Benchmark Re-run**: Yes (only if regenerating `semi_synthetic_pehe.json`)
- **Locations**:
  - `src/uplift/data/semi_synthetic.py:152-154`
- **Problem**:
  In `_tau_dgp1`:
  ```python
  u_neg = (s[neg] - smin) / span
  tau[neg] = -(0.004 + 0.006 * u_neg)
  ```
  When the persuadability score `s` is lowest (`s == smin`), `u_neg == 0` so `tau = -0.004`, whereas near the boundary `q20`, `u_neg` is larger so `tau` becomes *more* negative (up to `-0.010`), inverting the intended monotone relationship with persuadability `s` inside the sleeping-dog region.
- **Required Fix**:
  1. Normalize `u_neg = (q20 - s[neg]) / max(q20 - smin, 1e-12)` so `s == smin` gets `tau = -0.010` and `s == q20` gets `tau = -0.004` (monotonically increasing with `s` across all three regions).
  2. Add a unit test verifying `tau` in `dgp1_sleeping_dogs` is monotonically non-decreasing with `_persuadability_score(X)`.
- **Verification**:
  - `uv run pytest -q tests/test_causal_dowhy_and_econml.py` passes with monotonicity check.

---

### [ ] ISSUE-24: Document Kaggle slug portability and suppress/fix avoidable runtime warnings
- **Category**: CLI & Packaging / Polish
- **Requires Benchmark Re-run**: No
- **Locations**:
  - `kaggle/kernel-metadata.json:2,11`
  - `kaggle_smoke/kernel-metadata.json:2,11`
  - `src/uplift/experimentation/cuped.py:158-164`
  - `src/uplift/causal/econml_models.py:125-136` (`alpha=0.01` warning in EconML `SparseLinearDML`)
- **Problem**:
  1. `kaggle/kernel-metadata.json` and `kaggle_smoke/kernel-metadata.json` hardcode `sreeharshak101/...` (normal for the author's Kaggle account, but third-party reproducers need a note or template guidance).
  2. The Kaggle log (`artifacts/kaggle/v2/causal-inference-platform-benchmark.log:110-139`) and pytest output (`177 warnings`) emit avoidable warnings:
     - `LGBMClassifier` feature-name mismatch warning (`cuped.py:158-164`, passing ndarray vs DataFrame or numpy array consistency).
     - `SparseLinearDML` warning (`econml_models.py:134`): `"Setting a suboptimal alpha can lead to miscalibrated confidence intervals. We recommend setting alpha='auto' for optimality."`
- **Required Fix**:
  1. Check `SparseLinearDML` with `alpha="auto"` (or document why `alpha=0.01` is pinned if needed for speed/stability).
  2. Ensure `cuped.py` passes consistent NumPy arrays (`X_arr`) to `LGBMClassifier.fit` and `predict_proba` (fixing any DataFrame/ndarray mismatch that triggers the sklearn warning).
  3. Add a brief comment in `scripts/kaggle_run.sh` or `README.md` noting that third-party users running on Kaggle should replace `sreeharshak101` in `kaggle/kernel-metadata.json` with their own Kaggle username.
- **Verification**:
  - `uv run pytest -q` runs with reduced/clean warnings and 0 failures.

---

## Final Sign-Off Checklist

Run every command below and confirm all checks pass before marking remediation complete:

- [x] **All unit & integration tests pass (0 failures)**:
  ```bash
  uv run pytest -q
  ```
- [ ] **No macOS timestamp flakiness (5 consecutive runs of benchmark tests)**:
  ```bash
  for i in 1 2 3 4 5; do uv run pytest -q --no-cov tests/test_policy_and_v2_benchmark.py tests/test_benchmark_e2e.py || exit 1; done
  ```
- [x] **Linter passes cleanly**:
  ```bash
  uv run ruff check .
  ```
- [x] **Strict MyPy passes cleanly**:
  ```bash
  uv run mypy src
  ```
- [ ] **CLI smoke check passes (version = `0.2.0`, v2 commands work)**:
  ```bash
  uv run uplift version
  uv run uplift policy --samples 600 --dgp dgp1 > /dev/null
  uv run uplift ab-audit --samples 600 --dgp dgp3 > /dev/null
  ```
- [ ] **Artifact hash chain & numerical consistency check passes**:
  ```bash
  uv run python -c "
  import hashlib, json
  from pathlib import Path
  from uplift.experimentation.analysis_plan import plan_sha256
  dm = json.loads(Path('results/data-manifest.json').read_text())
  ap = json.loads(Path('results/analysis_plan.json').read_text())
  mf = json.loads(Path('results/manifest.json').read_text())
  assert hashlib.sha256(json.dumps(dm, sort_keys=True).encode()).hexdigest() == ap['data_manifest_sha256']
  assert plan_sha256(ap) == mf['analysis_plan_sha256']
  assert 'RCT diff-in-means: n/a' not in Path('results/report.md').read_text()
  print('Artifact integrity OK')
  "
  ```
- [ ] **Figure re-renders cleanly with zero layout check failures**:
  ```bash
  uv run --with matplotlib python scripts/render_figure.py
  ```
- [ ] **README vs. `results/` verified**: Every number in `README.md` matches the committed `results/*.json` and `results/*.csv`, paired bootstrap CIs and Criteo caveats are honestly disclosed, and no unverified or hand-edited numbers exist.
- [ ] **Git hygiene**: `git status` shows only intentional changes; if a fresh Kaggle benchmark was run, code was committed *before* launching `scripts/kaggle_run.sh` so `results/manifest.json["git_sha"]` matches the benchmarked commit.
