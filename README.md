# Causal Experimentation

Tests whether showing an ad actually causes more people to buy, and helps decide who is worth targeting when every ad costs money.

This project runs on **13.98 million** real ad-test rows from Criteo plus simulated datasets where the true effect is known, so we can check when simple averages go wrong and compare 13 targeting models.

![Causal experimentation results](image.png)

## Benchmarks

Run on Kaggle CPU (`69df3c465d2f`). [Full report](results/report.md) | [Analysis plan](results/analysis_plan.json) | [Manifest](results/manifest.json)

- **Overall ad lift:** +0.115 percentage points on all 13,979,592 rows.
- **Adjusting for group differences:** On 8,387,755 training rows, adjusting for starting user features shifts the lift from +0.115 pp to +0.092 pp because the two groups were not perfectly balanced (`f3` difference -0.0518, `f6` p = 2.95e-6).
- **Best targeting models** (higher Qini score = better at picking people the ad actually persuades):

| Model | Seeds | Mean AUUC | Mean Qini | Qini SD |
|---|---:|---:|---:|---:|
| `s_learner_xgb_d4_lr0.05` | 3 | 0.001051 | **1136.50** | 12.00 |
| `causal_forest_dml` | 3 | 0.001040 | 1110.76 | 20.86 |
| `t_learner_logistic` | 1 | 0.001034 | 1097.72 | 0.00 |
| `s_learner_logistic` | 1 | 0.001027 | 1080.65 | 0.00 |
| `outcome_only` | 1 | 0.001027 | 1080.27 | 0.00 |
| `dr_xgboost` | 3 | 0.001026 | 1080.01 | 0.10 |
| `dr_logistic` | 3 | 0.001025 | 1078.39 | 0.22 |
| `linear_dml` | 3 | 0.000998 | 1011.81 | 47.95 |
| `x_learner` | 3 | 0.000975 | 956.59 | 39.17 |
| `t_learner_xgb_d4_lr0.05` | 3 | 0.000927 | 841.04 | 34.28 |
| `nonparam_dml` | 3 | 0.000793 | 522.72 | 157.94 |
| `r_learner` | 3 | 0.000770 | 465.56 | 207.12 |
| `random` | 3 | 0.000567 | -21.68 | 44.13 |

**Important notes:**
- The top model (`s_learner_xgb_d4_lr0.05`) is ahead on average, but the 95% confidence ranges against `outcome_only` ([-4.67, +88.18]) and `t_learner_logistic` ([-25.80, +74.03]) both cross zero, so the gap is not statistically certain.
- 9.01% of rows (1,259,545) are exact duplicates and can appear in both train and test splits.
- Extra studies with known answers: [policy frontier](results/policy_frontier.json), [synthetic lab](results/synthetic_causal_lab.json), [semi-synthetic test](results/semi_synthetic_pehe.json), and [sensitivity checks](results/dowhy_refutation.json).

## Run it

```bash
uv sync
uv run pytest -q
uv run --with matplotlib python scripts/render_figure.py
```

To re-run the full Kaggle job from a clean checkout, run `bash scripts/kaggle_run.sh` (replace `sreeharshak101` with your own Kaggle username).
