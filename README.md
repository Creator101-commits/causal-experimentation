# Causal Inference & Experimentation Platform

> Experimentation, CUPED, causal ML, and policy optimization

Does a marketing treatment actually cause conversions, how much faster
can variance reduction detect it, and which customers should be treated
once treatment has a cost? This project builds a causal inference and
experimentation platform benchmarked on the Criteo Uplift randomized trial:
power analysis, SRM and balance diagnostics, sequential testing, CUPED
and ML-adjusted CUPAC variance reduction, S/T/X/R meta-learners, EconML
Double Machine Learning and Causal Forests, DoWhy DAG refutation,
semi-synthetic ground-truth PEHE evaluation, and Doubly Robust treatment
policy optimization.

![Causal platform v2 results: allocation efficiency, covariate balance, CUPED variance reduction, semi-synthetic PEHE, the AIPW policy frontier, and sequential type-I error](image.png)

The figure shows the verified v2 pillars on the full Criteo run: (a)
allocation efficiency versus the Criteo 85/15 split, (b) pre-treatment
covariate balance `|SMD|`, (c) CUPED and CUPAC-Lin variance reduction,
(d) semi-synthetic mean PEHE across 8 learners, (e) the cost-sensitive
AIPW policy frontier, and (f) sequential peeking versus
O'Brien-Fleming and mSPRT Type-I error.

## Verified results (full 13.98M Criteo v2 Kaggle run)

Run metadata: `protocol: causal-platform-v2`, `ordering_ok: true`,
runtime `9,606s` (2.67h), partitions `train = 8,387,755` /
`val = 2,795,919` / `test = 2,795,918` (total 13,979,592 rows; v2
learners fit on stratified caps `500,000` rows, `CausalForestDML`
`250,001`). Full A/B: control `0.194%` (n=2,096,937) vs treated
`0.309%` (n=11,882,655), ATE `+0.115 pp [0.108, 0.122]` (+59.45%
relative, `p = 0.000e+00`).

Test table (500-resample bootstrap 95% CIs on 2,795,918 test rows):

| model | AUUC [95% CI] | Qini [95% CI] | DR@20 |
| :--- | :--- | :--- | :--- |
| S-XGB (d4, lr=0.05) | 0.00105 [0.00090, 0.00119] | 1124.3 [955.3, 1294.6] | 0.00301 |
| CausalForestDML (EconML) | 0.00104 [0.00090, 0.00119] | 1120.2 [959.3, 1276.7] | 0.00305 |
| T-logistic | 0.00103 [0.00089, 0.00117] | 1097.7 [931.9, 1261.7] | 0.00298 |
| S-logistic | 0.00103 [0.00088, 0.00117] | 1080.7 [910.9, 1245.0] | 0.00297 |
| outcome-only | 0.00103 [0.00088, 0.00117] | 1080.3 [910.4, 1244.6] | 0.00298 |
| DR-XGBoost | 0.00103 [0.00088, 0.00117] | 1079.9 [916.0, 1246.4] | 0.00299 |
| DR-logistic | 0.00103 [0.00088, 0.00117] | 1078.5 [914.1, 1243.4] | 0.00298 |
| LinearDML (EconML) | 0.00102 [0.00088, 0.00116] | 1065.0 [898.4, 1233.7] | 0.00302 |
| X-learner | 0.00101 [0.00088, 0.00115] | 1049.1 [884.3, 1215.6] | 0.00298 |
| T-XGB (d4, lr=0.05) | 0.00091 [0.00077, 0.00104] | 802.8 [614.2, 972.1] | 0.00288 |
| R-learner | 0.00087 [0.00074, 0.00100] | 704.6 [534.5, 858.9] | 0.00282 |
| NonParamDML | 0.00085 [0.00072, 0.00097] | 653.4 [474.3, 802.3] | 0.00280 |
| random | 0.00055 [0.00046, 0.00064] | -69.3 [-165.7, 37.5] | 0.00206 |

Key verified v2 findings:

- **Experimentation audit**: SRM `p = 1.000` (observed `0.850000` vs
  expected `0.850000`, `n = 8,387,755`), balance propensity AUC
  `0.5076`, max `|SMD| = 0.0518`, mean KS `0.0074`.
- **Sequential testing** (1,000 sims, 20 looks, alpha = 0.05): naive
  peeking inflates Type-I error to `17.6%`, while O'Brien-Fleming
  (`4.2%`) and always-valid mSPRT (`0.3%`) maintain nominal control.
- **Variance reduction**: linear CUPED cuts ATE variance by `10.93%`
  (`1.123x` effective sample size; 1,000x A/A placebo coverage `96.1%`,
  Type-I `3.9%`); cross-fitted CUPAC/Lin achieves `2.94%`.
- **DoWhy DAG and refutations**: backdoor identification selects
  strictly pre-treatment `f0..f11` (12 variables, zero post-treatment);
  conditioning on colliders (`visit`, `exposure`) injects `-5.22e-4`
  bias; placebo (`p = 0.94`), random common cause (`p = 0.45`), and
  data subset (`p = 0.32`) refuters pass.
- **Semi-synthetic ground-truth PEHE** (50,000 rows on real Criteo
  covariates): `CausalForestDML` wins DGP1 sleeping dogs (`0.0041`,
  95%-CI coverage `94.8%`) and DGP2 confounded (`0.0022`, coverage
  `99.2%`, Spearman `0.898`); `X-learner` wins DGP3 sparse CATE
  (`0.0039`, followed by `CausalForestDML` `0.0041`).
- **Cost-sensitive AIPW policy frontier**: at `cost/value = 0.002`,
  `treat_all` drops net value to `+0.001047` (below `treat_none`
  `+0.002054`), whereas `S-XGB` CATE targeting reaches `+0.002767`
  (`+34.7%` over `treat_none`) while treating only `6.9%` of users
  (`CausalForestDML` `+0.002719` at `11.5%` treated).

## How it works

```text
Criteo 13.98M (sha256, f0..f11 only) + Semi-Synthetic DGPs
-> SRM/SMD audit & CUPED/CUPAC + sequential testing
-> S/T/X/R + EconML DML & CausalForestDML + DoWhy refutations
-> freeze analysis_plan.json & DRPolicyTree on val
-> single test read -> AUUC/Qini + PEHE/coverage + DR policy frontier
```

## Run it

```bash
uv sync
uv run pytest
uv run ruff check .
uv run mypy src
```

Full runs execute on Kaggle CPU or Colab Pro High-RAM:

```bash
scripts/kaggle_run.sh --smoke
scripts/kaggle_run.sh
```

## Notes

- Criteo Uplift v2 is CC BY-NC-SA (non-commercial); archived v1 outputs
  live in `Creator101-commits/ml-artifacts-archive`.
