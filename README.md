# Causal Inference & Experimentation Laboratory

> Distinguishing prediction, correlation, and causation across randomized trials, observational confounding, and cost-sensitive targeting

Does a treatment actually cause conversions, how badly do confounding and collider conditioning corrupt causal estimates, and which users should be treated once treatment carries a cost? This project combines the **13,979,592-row Criteo Uplift randomized trial** with a **controlled synthetic causal laboratory** (known ground-truth treatment effects, confounding, and collider bias) to benchmark experimentation diagnostics (independent-design SRM, covariate balance, CUPED/CUPAC variance reduction, sequential testing), multi-seed uplift meta-learners (S/T/X/R, DR, EconML LinearDML/NonParamDML/CausalForestDML), DoWhy DAG identification and Cinelli-Hazlett sensitivity analysis, strictly out-of-sample semi-synthetic PEHE evaluation, and held-out Doubly Robust policy optimization.

![Causal platform results: allocation efficiency, pre-treatment covariate balance, CUPED/CUPAC variance reduction, strictly out-of-sample semi-synthetic PEHE, cost-sensitive AIPW policy frontier, and sequential Type-I error](image.png)

## Kaggle CPU results

[Full report](results/report.md) | [Frozen analysis plan](results/analysis_plan.json) | [Run manifest](results/manifest.json) | Source `69df3c465d2f`

On 13,979,592 Criteo rows, the unadjusted conversion-rate difference was +0.115 percentage points. SRM is not a balance test. On 200,000 rows, f3 has SMD -0.0518 and f6 KS p = 2.95e-6. On 8,387,755 training rows, the unadjusted +0.115 pp [0.106, 0.124] moves to +0.092 pp [0.084, 0.100] after linear CUPED (about 5.3 unadjusted SEs). Residual imbalance makes adjustment consequential. CUPAC-Lin uses 200,000 rows, permutation 20,000 and A/A 10,000 controls. Row-level splitting retains 1,259,545 exact duplicates (9.01%); identical rows can cross splits.

### Held-out uplift

| Model | Seeds | Mean AUUC | Mean Qini | Qini SD |
|---|---:|---:|---:|---:|
| `random` | 3 | 0.000567 | -21.68 | 44.13 |
| `outcome_only` | 1 | 0.001027 | 1080.27 | 0.00 |
| `s_learner_logistic` | 1 | 0.001027 | 1080.65 | 0.00 |
| `t_learner_logistic` | 1 | 0.001034 | 1097.72 | 0.00 |
| `dr_logistic` | 3 | 0.001025 | 1078.39 | 0.22 |
| `s_learner_xgb_d4_lr0.05` | 3 | 0.001051 | 1136.50 | 12.00 |
| `t_learner_xgb_d4_lr0.05` | 3 | 0.000927 | 841.04 | 34.28 |
| `dr_xgboost` | 3 | 0.001026 | 1080.01 | 0.10 |
| `x_learner` | 3 | 0.000975 | 956.59 | 39.17 |
| `r_learner` | 3 | 0.000770 | 465.56 | 207.12 |
| `linear_dml` | 3 | 0.000998 | 1011.81 | 47.95 |
| `nonparam_dml` | 3 | 0.000793 | 522.72 | 157.94 |
| `causal_forest_dml` | 3 | 0.001040 | 1110.76 | 20.86 |

Seed-0 paired Poisson bootstrap (500 draws), S-XGB Qini differences:

- Versus `outcome_only`: +41.88, 95% CI [-4.67, +88.18].
- Versus `t_learner_logistic`: +24.64, 95% CI [-25.80, +74.03].

Both intervals include zero. The outcome-only model scores risk, not incremental treatment effect; it is not a deployable cost-threshold policy. Compare all budgets in the [policy frontier](results/policy_frontier.json). Exact regret requires known potential outcomes; see the [synthetic lab](results/synthetic_causal_lab.json) and [held-out CATE study](results/semi_synthetic_pehe.json). The observational and randomized arms of the lab are distinct from Criteo. See also the [sensitivity and collider checks](results/dowhy_refutation.json).

## Run It

```bash
uv sync
uv run ruff check .
uv run mypy src
uv run pytest -q
uv run --with matplotlib python scripts/render_figure.py
```

Run `bash scripts/kaggle_run.sh` from a clean checkout. To reproduce under another Kaggle account, replace `sreeharshak101` in the launcher and both kernel metadata files.
