# Model comparison — value

Held-out test season ('2025-26',) (n=1015). Trained on ('2023-24', '2024-25'). Same feature allowlist and `log1p` target for every model.

| model | r2_log | mae_log | mae_native | median_ape_pct | mean_ape_pct | spearman |
|---|---|---|---|---|---|---|
| lgbm (production) | 0.8294 | 0.3428 | 6266358.0 | 24.21 | 43.08 | 0.9043 |
| catboost | 0.8293 | 0.3413 | 6132975.0 | 23.66 | 44.13 | 0.9057 |
| xgb | 0.8226 | 0.3483 | 6339348.0 | 24.12 | 42.27 | 0.8995 |
| elasticnet | 0.7821 | 0.4008 | 8333594.0 | 28.64 | 51.18 | 0.8808 |
| rf | 0.7622 | 0.4186 | 7771504.0 | 29.2 | 51.69 | 0.8866 |
| median_by_position | 0.047 | 0.8616 | 15550585.0 | 55.56 | 243.46 | 0.1966 |
