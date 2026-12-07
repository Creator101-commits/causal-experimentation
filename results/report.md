# Uplift Benchmark Report

- git_sha: `f4b6ca390cef3e3acd2bd82ec99c28d585c6d3d64cde9f28228e5ef07328dc73`
- protocol: `causal-platform-v2`
- ordering_ok: `True`
- known_propensity: `0.8500`

## A/B report (full dataset)

- control rate: 0.00194 (n=2096937)
- treated rate: 0.00309 (n=11882655)
- absolute lift: 0.00115 CI [0.00108, 0.00122]
- relative lift: 59.45%
- p-value: 0.000e+00

## Test metrics (frozen, single read)

| model | seed | AUUC | Qini | uplift@20 | ipw@20 | dr@20 |
| --- | --- | --- | --- | --- | --- | --- |
| treat_none | - | n/a | n/a | n/a | 0.00194 | 0.00194 |
| treat_all | - | n/a | n/a | n/a | 0.00309 | 0.00309 |
| random | 0.0 | 0.0005 | -69.27 | 0.0011 | 0.00215 | 0.00206 |
| random | 1.0 | 0.0006 | 17.88 | 0.0011 | 0.00215 | 0.00218 |
| random | 2.0 | 0.0006 | -13.64 | 0.0010 | 0.00214 | 0.00197 |
| outcome_only | - | 0.0010 | 1080.27 | 0.0049 | 0.00302 | 0.00298 |
| s_learner_logistic | - | 0.0010 | 1080.65 | 0.0049 | 0.00302 | 0.00297 |
| t_learner_logistic | - | 0.0010 | 1097.72 | 0.0049 | 0.00303 | 0.00298 |
| dr_logistic | 0.0 | 0.0010 | 1078.46 | 0.0048 | 0.00303 | 0.00298 |
| dr_logistic | 1.0 | 0.0010 | 1078.56 | 0.0048 | 0.00303 | 0.00298 |
| dr_logistic | 2.0 | 0.0010 | 1078.14 | 0.0048 | 0.00303 | 0.00298 |
| s_learner_xgb_d4_lr0.05 | 0.0 | 0.0010 | 1124.30 | 0.0051 | 0.00305 | 0.00301 |
| s_learner_xgb_d4_lr0.05 | 1.0 | 0.0011 | 1148.29 | 0.0051 | 0.00306 | 0.00301 |
| s_learner_xgb_d4_lr0.05 | 2.0 | 0.0011 | 1136.91 | 0.0051 | 0.00306 | 0.00302 |
| t_learner_xgb_d4_lr0.05 | 0.0 | 0.0009 | 802.78 | 0.0044 | 0.00291 | 0.00288 |
| t_learner_xgb_d4_lr0.05 | 1.0 | 0.0009 | 851.41 | 0.0045 | 0.00293 | 0.00289 |
| t_learner_xgb_d4_lr0.05 | 2.0 | 0.0009 | 868.93 | 0.0045 | 0.00294 | 0.00291 |
| dr_xgboost | 0.0 | 0.0010 | 1079.92 | 0.0048 | 0.00303 | 0.00299 |
| dr_xgboost | 1.0 | 0.0010 | 1079.99 | 0.0048 | 0.00303 | 0.00299 |
| dr_xgboost | 2.0 | 0.0010 | 1080.12 | 0.0048 | 0.00303 | 0.00299 |
| x_learner | 0.0 | 0.0010 | 1049.15 | 0.0049 | 0.00303 | 0.00298 |
| x_learner | 1.0 | 0.0010 | 918.47 | 0.0046 | 0.00296 | 0.00293 |
| x_learner | 2.0 | 0.0009 | 816.76 | 0.0042 | 0.00288 | 0.00286 |
| r_learner | 0.0 | 0.0009 | 704.61 | 0.0043 | 0.00284 | 0.00282 |
| r_learner | 1.0 | 0.0007 | 339.63 | 0.0030 | 0.00256 | 0.00256 |
| r_learner | 2.0 | 0.0007 | 352.44 | 0.0029 | 0.00251 | 0.00251 |
| linear_dml | 0.0 | 0.0010 | 1065.02 | 0.0049 | 0.00303 | 0.00302 |
| linear_dml | 1.0 | 0.0010 | 971.95 | 0.0046 | 0.00297 | 0.00296 |
| linear_dml | 2.0 | 0.0010 | 998.45 | 0.0047 | 0.00300 | 0.00299 |
| nonparam_dml | 0.0 | 0.0008 | 653.44 | 0.0041 | 0.00279 | 0.00280 |
| nonparam_dml | 1.0 | 0.0008 | 567.49 | 0.0039 | 0.00277 | 0.00277 |
| nonparam_dml | 2.0 | 0.0007 | 347.23 | 0.0030 | 0.00255 | 0.00255 |
| causal_forest_dml | 0.0 | 0.0010 | 1120.21 | 0.0051 | 0.00306 | 0.00305 |
| causal_forest_dml | 1.0 | 0.0010 | 1125.23 | 0.0050 | 0.00304 | 0.00303 |
| causal_forest_dml | 2.0 | 0.0010 | 1086.85 | 0.0050 | 0.00304 | 0.00303 |

## v2 Experimentation & Causal Pillars

- protocol: `causal-platform-v2`
- artifacts: experimentation_audit.json, dowhy_refutation.json, semi_synthetic_pehe.json, policy_frontier.json

### Experimentation audit

- SRM p-value: 1.000e+00
- CUPED variance reduction: 0.109
- CUPED effective-n multiplier: 1.12

### DoWhy causal DAG

- backdoor subset of pre-treatment: `True`
- n backdoor vars: 12

### Semi-synthetic CATE recovery

- dgp1_sleeping_dogs: best PEHE 0.0041 (CausalForestDML)
- dgp2_confounded: best PEHE 0.0022 (CausalForestDML)
- dgp3_sparse_cate: best PEHE 0.0039 (X)
