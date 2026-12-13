# Causal Inference & Experimentation Laboratory

> Distinguishing prediction, correlation, and causation across randomized trials, observational confounding, and cost-sensitive targeting

Does a treatment actually cause conversions, how badly do confounding and collider conditioning corrupt causal estimates, and which users should be treated once treatment carries a cost? This project combines the **13,979,592-row Criteo Uplift randomized trial** with a **controlled synthetic causal laboratory** (known ground-truth treatment effects, confounding, and collider bias) to benchmark experimentation diagnostics (independent-design SRM, covariate balance, CUPED/CUPAC variance reduction, sequential testing), multi-seed uplift meta-learners (S/T/X/R, DR, EconML LinearDML/NonParamDML/CausalForestDML), DoWhy DAG identification and Cinelli-Hazlett sensitivity analysis, strictly out-of-sample semi-synthetic PEHE evaluation, and held-out Doubly Robust policy optimization.

![Causal platform results: allocation efficiency, pre-treatment covariate balance, CUPED/CUPAC variance reduction, strictly out-of-sample semi-synthetic PEHE, cost-sensitive AIPW policy frontier, and sequential Type-I error](image.png)

## 1. Full 13.98M Criteo Uplift Experiment (`results/metrics.json`, `results/report.md`)

The tables describe the archived run. Calibration, sensitivity, policy evaluation and semi-synthetic estimates need a fresh run with the revised estimators; the archived numbers do not validate those changes.

Executed end-to-end on Kaggle (`protocol: causal-platform-v2`, `ordering_ok: true`, runtime `9,453.9s` / 2.63h, partitions `train = 8,387,755` / `val = 2,795,919` / `test = 2,795,918`, total `13,979,592` rows; EconML/v2 learners fit on stratified caps `500,000` rows, `CausalForestDML` `250,001`).

- **Full A/B effect:** control `0.194%` (`n = 2,096,937`) vs treated `0.309%` (`n = 11,882,655`), ATE `+0.115 pp` (`95% CI [0.108, 0.122]`, `+59.45%` relative lift, `p = 0.000e+00`).
- **Experimentation audit (`results/experimentation_audit.json`):**
  - Independent design-ratio SRM (`expected = 0.85`, `observed = 0.85000015`, `n = 8,387,755`): `chi2 = 1.46e-6`, `p = 0.999` (no SRM).
  - Pre-treatment covariate balance (`f0..f11`): propensity AUC `0.5076`, max `|SMD| = 0.0518`, mean KS `0.0074`.
  - SRM is not a balance test. On 200,000 rows, f3 has SMD -0.0518 and f6 KS p = 2.95e-6. On 8,387,755 training rows, the unadjusted +0.115 pp [0.106, 0.124] moves to +0.092 pp [0.084, 0.100] after linear CUPED (about 5.3 unadjusted SEs). Residual imbalance makes adjustment consequential. CUPAC-Lin uses 200,000 rows, permutation 20,000 and A/A 10,000 controls. Row-level splitting retains 1,259,545 exact duplicates (9.01%); identical rows can cross splits.
  - Variance reduction: linear CUPED cuts ATE variance by `10.93%` (`1.123x` effective sample size; 1,000x A/A placebo coverage `96.1%`, Type-I `3.9%`); cross-fitted CUPAC-Lin achieves `0.57%` on this sparse binary outcome (honestly reported alongside CUPED).
  - Sequential testing (1,000 sims, 20 looks, `alpha = 0.05`): naive peeking inflates Type-I error to `17.6%`, while O'Brien-Fleming (`4.2%`) and always-valid mSPRT (`0.3%`) maintain nominal control.

### Multi-Seed Test Uplift Results (All Seeds Reported, Frozen Single Read on 2,795,918 Test Rows)

Rather than cherry-picking the best seed, every stochastic learner is evaluated across all 3 seeds (`0, 1, 2`):

Seed-0 paired Poisson bootstrap (500 draws): S-XGB Qini gains vs outcome-only and logistic T are +41.88 [-4.67, +88.18] and +24.64 [-25.80, +74.03]. Both intervals include zero. The corresponding forest gains are +39.00 [+8.93, +70.43] and +21.77 [-20.13, +60.90]. Baseline conversion is informative here, unlike in the controlled lab.

| Model | Seeds | AUUC (mean +/- sd) | Qini (mean +/- sd) | Seed 0 / 1 / 2 Qini |
| :--- | ---: | ---: | ---: | :--- |
| **`s_learner_xgb_d4_lr0.05`** | 3 | **0.0011 +/- 0.0000** | **1136.50 +/- 12.00** | 1124.3 / 1148.3 / 1136.9 |
| **`causal_forest_dml`** | 3 | **0.0010 +/- 0.0000** | **1110.76 +/- 20.86** | 1120.2 / 1125.2 / 1086.9 |
| `t_learner_logistic` | 1 | 0.0010 | 1097.72 | 1097.7 |
| `s_learner_logistic` | 1 | 0.0010 | 1080.65 | 1080.7 |
| `outcome_only` | 1 | 0.0010 | 1080.27 | 1080.3 |
| `dr_xgboost` | 3 | 0.0010 +/- 0.0000 | 1080.01 +/- 0.10 | 1079.9 / 1080.0 / 1080.1 |
| `dr_logistic` | 3 | 0.0010 +/- 0.0000 | 1078.39 +/- 0.22 | 1078.5 / 1078.6 / 1078.1 |
| `linear_dml` | 3 | 0.0010 +/- 0.0000 | 1011.81 +/- 47.95 | 1065.0 / 972.0 / 998.5 |
| `x_learner` | 3 | 0.0010 +/- 0.0000 | 956.59 +/- 39.17 | 961.3 / 915.3 / 993.2 |
| `t_learner_xgb_d4_lr0.05` | 3 | 0.0009 +/- 0.0000 | 841.04 +/- 34.28 | 802.8 / 851.4 / 868.9 |
| `nonparam_dml` | 3 | 0.0008 +/- 0.0001 | 522.72 +/- 157.94 | 653.4 / 567.5 / 347.2 |
| `r_learner` | 3 | 0.0008 +/- 0.0001 | 465.56 +/- 207.12 | 704.6 / 339.6 / 352.4 |
| `random` | 3 | 0.0006 +/- 0.0000 | -21.68 +/- 44.13 | -69.3 / +17.9 / -13.6 |

*Variance finding:* Reporting all seeds exposes substantial seed variance in flexible residualization learners (`r_learner` SD `207.1`, `nonparam_dml` SD `157.9`) under Criteo's 0.3% rare-conversion regime, whereas `s_learner_xgb` (`SD 12.0`), `causal_forest_dml` (`SD 20.9`), and `dr_xgboost` (`SD 0.10`) remain stable across seeds.

## 2. Controlled Synthetic Causal Lab: RCT vs Observational vs Confounded (`results/synthetic_causal_lab.json`)

Using a known structural DGP (`n = 10,000`, `true_ate = +0.0070`) plus 200-replication Monte Carlo power and 95%-CI coverage simulations (`n = 1,500`, `alpha = 0.05`), the lab demonstrates why correlation and collider conditioning fail while proper causal adjustment recovers truth:

| Estimator / Regime | Estimated ATE | Bias vs Truth | Bias Red. vs Naive | 200-Rep 95% CI Coverage |
| :--- | ---: | ---: | ---: | ---: |
| `rct_diff_in_means` (randomized) | +0.0119 | +0.0048 | — | **95.0%** |
| `rct_cuped` (randomized + CUPED) | — | -0.0022 (mean) | — | 91.5% (RMSE 0.0241 vs 0.0264) |
| **`obs_naive` (confounded)** | **-0.1554** | **-0.1624** | 0.0% | **0.0%** (wrong sign!) |
| `obs_ipw` (adjusted observational) | +0.0178 | +0.0108 | 93.3% | — |
| **`obs_aipw` (doubly robust)** | **+0.0030** | **-0.0040** | **97.5%** | **95.5%** |
| `obs_linear_dml` | +0.0142 | +0.0072 | 95.6% | (held-out PEHE `0.0511`) |
| `obs_causal_forest_dml` | +0.0133 | +0.0063 | 96.1% | (held-out PEHE `0.0505`, CATE CI `88.4%`) |
| **`rct_collider_biased` (collider)** | **-0.2514** | **-0.2584** | — | **0.0%** (RCT sign flipped!) |

### Held-Out Cost-Sensitive Policy Regret (`n_train = 6,000`, `n_test = 3,000`, `cost_ratio = 0.02`)

| Policy | True Held-Out Net Uplift | Regret vs Oracle | Treated Fraction |
| :--- | ---: | ---: | ---: |
| `oracle` | +0.02418 | 0.00000 | 40.2% |
| **`dr_learner`** | **+0.02088** | **0.00330** | **37.9%** |
| **`x_learner`** | **+0.02047** | **0.00371** | **34.5%** |
| `causal_forest_dml` | +0.01856 | 0.00562 | 44.1% |
| `dr_policy_tree` | +0.01660 | 0.00758 | 35.3% |
| `s_learner` | +0.01250 | 0.01168 | 31.0% |
| `treat_none` | +0.00000 | 0.02418 | 0.0% |
| `outcome_only` (prediction-only) | **-0.00535** | 0.02952 | 40.2% |
| `treat_all` | **-0.01092** | 0.03510 | 100.0% |

Predicting conversion probability (`outcome_only`) destroys value (`-0.00535` net) under treatment cost because high-propensity converters would have converted anyway; causal CATE targeting (`dr_learner`, `x_learner`) captures `86%` of oracle net value.

## 3. Out-of-Sample Semi-Synthetic PEHE, DoWhy & Criteo Policy Frontier

- **Strictly out-of-sample semi-synthetic CATE recovery (`results/semi_synthetic_pehe.json`, 70/30 split of 50,000 Criteo covariate rows, matched `HistGradientBoosting` base learners):**
  - `dgp1_sleeping_dogs`: `CausalForestDML` achieves best OOS PEHE `0.0048` (Spearman `0.835`, 95%-CI coverage `89.0%`), ahead of `X` (`0.0095`), `LinearDML` (`0.0104`), `S` (`0.0132`), and `T` (`0.0468`).
  - `dgp2_confounded`: `CausalForestDML` achieves best OOS PEHE `0.0039` (Spearman `0.820`, coverage `88.8%`), ahead of `S` (`0.0093`) and `LinearDML` (`0.0093`, coverage `95.2%`).
  - `dgp3_sparse_cate`: `S` (`0.0052`) and `CausalForestDML` (`0.0053`) lead, while residualized `R` (`0.0134`) and `T` (`0.0144`) degrade under sparse signal.
- **DoWhy DAG, collider bias & Cinelli-Hazlett sensitivity (`results/dowhy_refutation.json`):** Backdoor identification selects strictly pre-treatment `f0..f11` (`12` variables, zero post-treatment); conditioning on post-treatment `exposure`/`visit` on Criteo shifts ATE by `-9.07e-4` (and `-0.585` vs theoretical `-0.596` on the structural collider DAG); placebo (`p = 0.47`), random common cause (`p = 0.38`), and data subset (`p = 0.47`) refuters pass; exact Cinelli-Hazlett sensitivity (`n = 20,000`, `df = 19,986`, `partial R2 = 6.84e-5`) yields `RV_q=1 = 0.00824` (`RV_q=1,alpha=0.05 = 0.0` at this 20k subsample where `t = 1.17 < 1.96`).
- **Criteo held-out AIPW policy frontier (`results/policy_frontier.json`, `2,795,918` test rows):** At `cost/value = 0.002`, `treat_all` falls to `+0.001047` (below `treat_none` `+0.002054`), whereas `s_learner_xgb` reaches `+0.002767` (`+34.7%` over `treat_none`, treating `6.9%` of users) and `causal_forest_dml` reaches `+0.002719` (`11.5%` treated). Logistic T reaches `+0.002748`; the DR trees do not beat treat-none at this cost. The adjusted `t_xgb` AIPW baseline (`0.002054`, vs raw control `0.001936`) standardizes across test covariates; adjusted treat-all minus treat-none is +0.099 pp before costs.

## Run It

```bash
uv sync
uv run ruff check .
uv run mypy src
uv run pytest -q
uv run --with matplotlib python scripts/render_figure.py
```

The displayed run predates the policy, calibration, sensitivity and synthetic effect corrections. To reproduce under another Kaggle account, replace `sreeharshak101` in the launcher and both kernel metadata files.
