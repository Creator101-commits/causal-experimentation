# Uplift Benchmark Report

- git_sha: `5968cef3352cb08e1ee1da2d3627d5cc50f4b66a`
- protocol: `causal-platform-v2`
- ordering_ok: `True`
- known_propensity: `0.8500`
- srm_expected_ratio: `0.8500`

## A/B report (full dataset)

- control rate: 0.00194 (n=2096937)
- treated rate: 0.00309 (n=11882655)
- absolute lift: 0.00115 CI [0.00108, 0.00122]
- relative lift: 59.45%
- p-value: 0.000e+00

## Test metrics (frozen, single read — all seeds)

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
| x_learner | 0.0 | 0.0010 | 961.34 | 0.0046 | 0.00296 | 0.00289 |
| x_learner | 1.0 | 0.0010 | 915.27 | 0.0046 | 0.00295 | 0.00289 |
| x_learner | 2.0 | 0.0010 | 993.17 | 0.0046 | 0.00298 | 0.00293 |
| r_learner | 0.0 | 0.0009 | 704.61 | 0.0043 | 0.00284 | 0.00285 |
| r_learner | 1.0 | 0.0007 | 339.63 | 0.0030 | 0.00256 | 0.00264 |
| r_learner | 2.0 | 0.0007 | 352.44 | 0.0029 | 0.00251 | 0.00258 |
| linear_dml | 0.0 | 0.0010 | 1065.02 | 0.0049 | 0.00303 | 0.00295 |
| linear_dml | 1.0 | 0.0010 | 971.95 | 0.0046 | 0.00297 | 0.00291 |
| linear_dml | 2.0 | 0.0010 | 998.45 | 0.0047 | 0.00300 | 0.00294 |
| nonparam_dml | 0.0 | 0.0008 | 653.44 | 0.0041 | 0.00279 | 0.00281 |
| nonparam_dml | 1.0 | 0.0008 | 567.49 | 0.0039 | 0.00277 | 0.00274 |
| nonparam_dml | 2.0 | 0.0007 | 347.23 | 0.0030 | 0.00255 | 0.00260 |
| causal_forest_dml | 0.0 | 0.0010 | 1120.21 | 0.0051 | 0.00306 | 0.00300 |
| causal_forest_dml | 1.0 | 0.0010 | 1125.23 | 0.0050 | 0.00304 | 0.00292 |
| causal_forest_dml | 2.0 | 0.0010 | 1086.85 | 0.0050 | 0.00304 | 0.00299 |

## Paired Poisson Bootstrap Differences (Seed 0, 500 resamples)

| Contrast | Mean | 95% CI | Crosses zero |
|---|---:|---|---|
| random_minus_outcome_only_auuc | -0.000481 | [-0.000564, -0.000404] | False |
| random_minus_outcome_only_qini | -1152.35 | [-1352.22, -968.29] | False |
| random_minus_t_learner_logistic_auuc | -0.000488 | [-0.000574, -0.000412] | False |
| random_minus_t_learner_logistic_qini | -1169.58 | [-1376.34, -990.68] | False |
| outcome_only_minus_t_learner_logistic_auuc | -0.000007 | [-0.000017, +0.000003] | True |
| outcome_only_minus_t_learner_logistic_qini | -17.23 | [-41.45, +5.88] | True |
| s_learner_logistic_minus_outcome_only_auuc | +0.000000 | [-0.000000, +0.000001] | True |
| s_learner_logistic_minus_outcome_only_qini | +0.39 | [-0.54, +1.41] | True |
| s_learner_logistic_minus_t_learner_logistic_auuc | -0.000007 | [-0.000017, +0.000003] | True |
| s_learner_logistic_minus_t_learner_logistic_qini | -16.84 | [-41.20, +5.79] | True |
| t_learner_logistic_minus_outcome_only_auuc | +0.000007 | [-0.000003, +0.000017] | True |
| t_learner_logistic_minus_outcome_only_qini | +17.23 | [-5.88, +41.45] | True |
| dr_logistic_minus_outcome_only_auuc | -0.000002 | [-0.000013, +0.000010] | True |
| dr_logistic_minus_outcome_only_qini | -2.50 | [-28.48, +25.99] | True |
| dr_logistic_minus_t_learner_logistic_auuc | -0.000009 | [-0.000025, +0.000006] | True |
| dr_logistic_minus_t_learner_logistic_qini | -19.73 | [-57.99, +16.03] | True |
| s_learner_xgb_d4_lr0.05_minus_outcome_only_auuc | +0.000018 | [-0.000002, +0.000037] | True |
| s_learner_xgb_d4_lr0.05_minus_outcome_only_qini | +41.88 | [-4.67, +88.18] | True |
| s_learner_xgb_d4_lr0.05_minus_t_learner_logistic_auuc | +0.000011 | [-0.000010, +0.000032] | True |
| s_learner_xgb_d4_lr0.05_minus_t_learner_logistic_qini | +24.64 | [-25.80, +74.03] | True |
| t_learner_xgb_d4_lr0.05_minus_outcome_only_auuc | -0.000118 | [-0.000180, -0.000057] | False |
| t_learner_xgb_d4_lr0.05_minus_outcome_only_qini | -282.67 | [-429.45, -135.43] | False |
| t_learner_xgb_d4_lr0.05_minus_t_learner_logistic_auuc | -0.000125 | [-0.000187, -0.000063] | False |
| t_learner_xgb_d4_lr0.05_minus_t_learner_logistic_qini | -299.91 | [-448.02, -150.00] | False |
| dr_xgboost_minus_outcome_only_auuc | -0.000001 | [-0.000012, +0.000011] | True |
| dr_xgboost_minus_outcome_only_qini | -1.07 | [-27.11, +26.97] | True |
| dr_xgboost_minus_t_learner_logistic_auuc | -0.000008 | [-0.000024, +0.000007] | True |
| dr_xgboost_minus_t_learner_logistic_qini | -18.31 | [-56.42, +17.80] | True |
| x_learner_minus_outcome_only_auuc | -0.000050 | [-0.000087, -0.000011] | False |
| x_learner_minus_outcome_only_qini | -119.47 | [-206.62, -26.14] | False |
| x_learner_minus_t_learner_logistic_auuc | -0.000057 | [-0.000095, -0.000017] | False |
| x_learner_minus_t_learner_logistic_qini | -136.70 | [-227.69, -40.68] | False |
| r_learner_minus_outcome_only_auuc | -0.000160 | [-0.000226, -0.000097] | False |
| r_learner_minus_outcome_only_qini | -381.40 | [-537.57, -231.48] | False |
| r_learner_minus_t_learner_logistic_auuc | -0.000167 | [-0.000229, -0.000105] | False |
| r_learner_minus_t_learner_logistic_qini | -398.63 | [-546.79, -251.25] | False |
| linear_dml_minus_outcome_only_auuc | -0.000007 | [-0.000023, +0.000011] | True |
| linear_dml_minus_outcome_only_qini | -15.29 | [-54.08, +25.82] | True |
| linear_dml_minus_t_learner_logistic_auuc | -0.000014 | [-0.000033, +0.000005] | True |
| linear_dml_minus_t_learner_logistic_qini | -32.52 | [-77.83, +12.23] | True |
| nonparam_dml_minus_outcome_only_auuc | -0.000181 | [-0.000242, -0.000127] | False |
| nonparam_dml_minus_outcome_only_qini | -432.10 | [-575.78, -302.38] | False |
| nonparam_dml_minus_t_learner_logistic_auuc | -0.000188 | [-0.000247, -0.000132] | False |
| nonparam_dml_minus_t_learner_logistic_qini | -449.33 | [-589.04, -313.30] | False |
| causal_forest_dml_minus_outcome_only_auuc | +0.000017 | [+0.000004, +0.000030] | False |
| causal_forest_dml_minus_outcome_only_qini | +39.00 | [+8.93, +70.43] | False |
| causal_forest_dml_minus_t_learner_logistic_auuc | +0.000010 | [-0.000008, +0.000026] | True |
| causal_forest_dml_minus_t_learner_logistic_qini | +21.77 | [-20.13, +60.90] | True |

## Multi-seed summary (mean +/- std across all seeds)

| model | n_seeds | AUUC mean | AUUC std | Qini mean | Qini std |
| --- | --- | --- | --- | --- | --- |
| treat_none | 1 | n/a | n/a | n/a | n/a |
| treat_all | 1 | n/a | n/a | n/a | n/a |
| random | 3 | 0.0006 | 0.0000 | -21.68 | 44.13 |
| outcome_only | 1 | 0.0010 | 0.0000 | 1080.27 | 0.00 |
| s_learner_logistic | 1 | 0.0010 | 0.0000 | 1080.65 | 0.00 |
| t_learner_logistic | 1 | 0.0010 | 0.0000 | 1097.72 | 0.00 |
| dr_logistic | 3 | 0.0010 | 0.0000 | 1078.39 | 0.22 |
| s_learner_xgb_d4_lr0.05 | 3 | 0.0011 | 0.0000 | 1136.50 | 12.00 |
| t_learner_xgb_d4_lr0.05 | 3 | 0.0009 | 0.0000 | 841.04 | 34.28 |
| dr_xgboost | 3 | 0.0010 | 0.0000 | 1080.01 | 0.10 |
| x_learner | 3 | 0.0010 | 0.0000 | 956.59 | 39.17 |
| r_learner | 3 | 0.0008 | 0.0001 | 465.56 | 207.12 |
| linear_dml | 3 | 0.0010 | 0.0000 | 1011.81 | 47.95 |
| nonparam_dml | 3 | 0.0008 | 0.0001 | 522.72 | 157.94 |
| causal_forest_dml | 3 | 0.0010 | 0.0000 | 1110.76 | 20.86 |

## v2 Experimentation & Causal Pillars

- protocol: `causal-platform-v2`
- artifacts: experimentation_audit.json, dowhy_refutation.json, semi_synthetic_pehe.json, policy_frontier.json, synthetic_causal_lab.json

### Experimentation audit

- SRM p-value (vs design ratio): 9.990e-01
- CUPED variance reduction: 0.109
- CUPED effective-n multiplier: 1.12

### DoWhy causal DAG

- backdoor subset of pre-treatment: `True`
- n backdoor vars: 12

### Semi-synthetic CATE recovery (strictly out-of-sample)

- dgp1_sleeping_dogs: best OOS PEHE 0.0048 (CausalForestDML)
- dgp2_confounded: best OOS PEHE 0.0039 (CausalForestDML)
- dgp3_sparse_cate: best OOS PEHE 0.0052 (S)

### Controlled Synthetic Causal Lab

- True ATE: 0.0070
- rct_diff_in_means: 0.0119
- obs_naive: -0.1554
- obs_ipw: 0.0178
- obs_aipw: 0.0030
- obs_linear_dml: 0.0142
- obs_causal_forest_dml: 0.0133
- rct_collider_biased: -0.2514
- obs_collider_biased: -0.2440
