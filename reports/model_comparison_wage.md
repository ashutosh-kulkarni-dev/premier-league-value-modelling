# Model comparison — wage

Held-out test season ('2025-26',) (n=1010). Trained on ('2023-24', '2024-25'). Same feature allowlist and `log1p` target for every model.

| model | r2_log | mae_log | mae_native | median_ape_pct | mean_ape_pct | spearman |
|---|---|---|---|---|---|---|
| lgbm (production) | 0.8072 | 0.3612 | 25147.0 | 24.31 | 46.59 | 0.8746 |
| xgb | 0.7996 | 0.3747 | 25739.0 | 26.2 | 47.25 | 0.8734 |
| catboost | 0.7958 | 0.3684 | 25258.0 | 25.26 | 52.73 | 0.875 |
| rf | 0.7364 | 0.4664 | 32432.0 | 33.19 | 48.94 | 0.8504 |
| elasticnet | 0.5907 | 0.6457 | 41127.0 | 47.05 | 52.83 | 0.8538 |
| median_by_position | -0.0141 | 0.8332 | 55162.0 | 49.44 | 411.1 | 0.0649 |
