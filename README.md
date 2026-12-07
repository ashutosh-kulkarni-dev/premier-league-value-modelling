![CI](https://github.com/ashutosh-kulkarni-dev/premier-league-value-modelling/actions/workflows/ci.yml/badge.svg)
# PL Insight — Premier League Player Value & Wage Model

A regression pipeline and static web app that predict Premier League players' **market value** (Transfermarkt €) and **weekly wage** from on-pitch performance and scouted football attributes, then flag players where the market diverges most from what measurable features predict.

> **Live demo:** https://premier-league-value-modelling-web.vercel.app/
---

## Headline metrics (season holdout)

Train on **2023-24 + 2024-25**, test on the held-out **2025-26** season. The test *season* is unseen, but about 70% of test rows are players who also appear (in an earlier season) in training, so metrics are also reported for players the model has never seen.

| Metric | Value model | Wage model |
|---|---:|---:|
| **R² (log target)** | **0.829** (95% CI 0.802–0.854) | **0.807** (95% CI 0.775–0.835) |
| MAE (log target) | 0.343 | 0.361 |
| MAE (native) | €6.3M | €25k / wk |
| **Median absolute % error** | **24.2%** | **24.3%** |
| Mean absolute % error | 43.1% | 46.6% |
| Spearman rank corr. | 0.904 | 0.875 |
| Test rows (2025-26, two snapshots per player) | 1,015 | 1,010 |
| — players **not** seen in training: R² / median % error | 0.787 / 27.7% (n=278) | 0.794 / 28.1% (n=312) |
| — players seen in training: R² / median % error | 0.846 / 22.5% (n=737) | 0.710 / 22.6% (n=698) |
| Production algorithm | LightGBM | LightGBM |

Breakdowns are written by `vw evaluate run` to `reports/metrics_{target}_lgbm_breakdown.json` (also split by start/end snapshot).

**Earlier versions of this README reported wage R² 0.839 / 13.5% median error.** Those figures came from a build that gave every season the *FM26* record, so each player had one wage across all three seasons and the same label appeared in train and test. With per-season FM data (below) the wage figures above are the honest ones.

**What the wage target is.** `wage_pw` is Football Manager's in-game wage, not a club-reported salary. The model partly learns FM's own relationship between ratings and wages, so treat the wage model as "FM-estimated wage", not real pay.

Mean APE is tail-heavy — a small subset of low-value players produce extreme relative errors — so the **median is the honest central-tendency measure**. Rank correlation (Spearman) is high, which is what matters for a mispricing ranking.

---

## What the app shows

A single-page web app (shareable hash URLs, light/dark mode) with these views:

- **Dashboard** — held-out R², MAE and typical % error; the verdict and confidence breakdowns; a predicted-vs-actual scatter; and a live mispricing feed.
- **Players** — a searchable, sortable, position-filterable index of the squad.
- **Player profile** — point prediction, confidence tier, SHAP top drivers, market-vs-model residual, full Transfermarkt bio, value-over-time chart, season-by-season stats, and career history.
- **Underpays / Overpays** — players the market prices most below / above the model, with filters (club, position, verdict, minutes, mispricing %).
- **Leaders** — highest model-valued players by positional area.
- **Teams** — squad value totals per club, and a per-club squad page.
- **Compare** — two players side by side, including a value-over-time overlay.
- **Insights / About** — global SHAP importance, how the model is built and validated, and what confidence means.

Each scored player (2025-26) carries a **point prediction**, a **confidence tier**, the **SHAP drivers** of that prediction, a **verdict label** (excellent / good / fair / poor from the |% error|), and the **market-vs-model residual** that drives the mispricing boards.

---

## Confidence

Each prediction shows a confidence tier — the model's **backtested typical error** for players in the same **positional area** (GK / defence / midfield / attack) and **value tier**, measured on the holdout. A scout reads it as "for players like this, the model is usually within X%." High / Medium / Low thresholds are calibrated **per area**, because attackers and goalkeepers are inherently harder to value than defenders. The confidence table ships in `meta.json` and is applied client-side.

---

## Data pipeline

Three data sources feed a per-season, per-snapshot master (two snapshots per season — pre-season "start" and end-of-season "end"). Only the **2025-26 Premier League** roster (20 clubs) is published to the app.

### Football Manager attributes (per season)
Attached by `src/value_wage/sources/fm_seasons.py` during `vw data build`; each season gets its own FM record, never another season's.

| Season | Source | Attributes | Wage | Current ability / potential | Contract date |
|---|---|---|---|---|---|
| 2023-24 | FMInside FM24 scrape | ✓ | ✓ | ✓ | ✓ |
| 2024-25 | FM24 in-game HTML export (editor-data updates) | ✓ | ✓ | midpoint of the player's FM24 and FM26 values (flagged in `ca_source`/`pa_source`; `VW_FM25_IMPUTE_RATINGS=false` turns it off) | ✗ — not available |
| 2025-26 | FMInside FM26 scrape | ✓ | ✓ | ✓ | ✓ |

- **Matching**: by FM id where the master has one, otherwise by unique normalised name (ambiguous names stay unmatched). Matched to an FM record: 94% of player-seasons in 2023-24, 88% in 2024-25, 94% in 2025-26 (2024-25 current ability is present for 77%, because some matched players have no FM24/FM26 rating to interpolate from). Name matches were checked against Transfermarkt birth dates (all within 3 years).
- **Dynamic potential**: FMInside publishes an exact potential for some players and only a range ("Potential between 65 and 80") for "dynamic potential" players. For dynamic players only, the range midpoint fills `potential` and `potential_is_dynamic` = 1; exact values are never changed. Ranges are parsed from saved pages with `vw data fm-ranges`.
- **2024-25 ratings are an interpolation.** FM25 was never released, so they use FM26 data, i.e. information from the test season's game edition (not its labels). Turning the imputation off lowers value-model holdout R² from 0.829 to 0.811 (median error 24.2% → 25.1%).
- **Contracts**: FM gives one contract date per database (one per season); 2024-25 has none, and mid-season renewals are not captured. A per-snapshot override file is supported (`data/raw/external/contracts_wages.csv`, schema in `sources/external_contracts.py`) but no such data is included.
- Goalkeeping attributes apply to GK rows only; outfield technical attributes are blank for most goalkeepers by design.

### Understat (per season)
- Minutes, matches, goals, assists, xG, non-penalty xG, xA, xG chain, xG buildup, key passes, shots — converted to per-90 rates during feature engineering.

### Transfermarkt (per snapshot date)
- **`players.csv`** → bio, primary position (`sub_position`), nationality
- **`player_valuations.csv`** → market value and current club at each snapshot (nearest datapoint within the season window), plus the full value-over-time trajectory
- **Target:** value = Transfermarkt `market_value_in_eur`; wage = FM `wage_pw` (TM doesn't publish wages reliably)
- **Primary position:** sourced from TM `sub_position`, mapped to the 8-bucket vocabulary {GK, CB, FB, DM, CM, AM, W, ST}, with a profile-scraper fallback for the handful TM misses

### FM ↔ Transfermarkt join
The FM/Understat master is joined to Transfermarkt by a **4–5 pass fuzzy matcher on normalised name + club** (`src/value_wage/sources/transfermarkt_kaggle.py`), progressively loosening criteria: exact name + club → club-set membership (handles loans) → unique name + age → token-subset (middle names) → distinctive-name, each with **per-season uniqueness guards** so common names (Emerson, Gabriel, Thiago) can't collide.

Name normalisation ASCII-folds **and transliterates baked-in Latin-extended letters** (Ø→o, æ→ae, ł→l, dotless ı→i, …), so players like "Ødegaard" are not silently dropped by naïve `encode("ascii","ignore")`. Unmatched rows (academy / fringe players with no TM Premier-League valuation) are kept as **predict-only** (NaN target) and shown with a "limited data" note.

---

## Feature set

The model consumes an explicit allowlist (`config/features.yaml`) — nothing enters the matrix via star-select. Current set: **55 features** (53 numeric + 2 categorical).

| Group | Count | Examples |
|---|---:|---|
| Biographical & availability | 7 | age, age_sq, height_cm, weak_foot, minutes, matches, log1p_minutes |
| Performance (Understat) | 8 | np_xg_p90, xa_p90, key_passes_p90, xg_chain_p90, xg_buildup_p90, shots_p90, log1p_goals, log1p_assists |
| FM technical | 10 | finishing, passing, dribbling, technique, marking, tackling, heading, long_shots, crossing, first_touch |
| FM mental | 14 | composure, decisions, vision, work_rate, positioning, teamwork, anticipation, leadership, concentration, determination, bravery, flair, aggression, off_the_ball |
| FM physical | 5 | pace, acceleration, strength, stamina, jumping_reach |
| FM aggregates | 7 | current_ability, potential, potential_gap, potential_is_dynamic, fm_technical_mean, fm_mental_mean, fm_physical_mean |
| Contract | 1 | months_to_contract_end |
| Market-era context (exogenous) | 1 | market_inflation_index (a 3-valued season-level constant, see below) |
| Categorical | 2 | primary_position, foot |

**Market-era feature (`market_inflation_index`) — non-leaky, but only a season label.** The index is the median Transfermarkt value of players in the other four big-5 leagues (La Liga, Bundesliga, Serie A, Ligue 1 — Premier League excluded), per season, scaled so 2023-24 = 1.0 (≈ 1.0 / 1.4 / 1.6). Because that reference population is disjoint from the PL players being predicted, it cannot leak the held-out season's PL values.

It should not be read as an inflation *adjustment*. It takes only three distinct values, one per season, so to the model it is a season identifier. The training seasons carry only 1.0 and 1.4; the held-out season's 1.6 lies outside that range, and tree models do not extrapolate — every split on the index treats 1.6 the same as the largest value seen in training (1.4). The model therefore learns the 2023-24 → 2024-25 price-level step but does not learn to scale predictions up for 2025-26; the market inflation that the test season shows is only partly captured, and the top end of the market reads low as a result (see Known limitations). Handling this properly needs a target or model that scales with the index (e.g. predicting value relative to the season index, or a linear/ratio term), which is not implemented.

The target and the FM money fields (`value_high`, `sell_value`, `release_clause`), along with any PL-cohort season aggregates derived from the targets, are **excluded** to prevent label leakage. The exclusion is enforced in `config/features.yaml`, in the training path (`_assert_no_leakage`), and by `tests/test_no_leakage.py`. Club and season identifiers are also excluded — they'd absorb the budget/market signal the project exists to explain.

---

## Modelling

- **Targets**: `log1p(market_value_eur)` and `log1p(wage_pw)` — right-skewed targets benefit from log-space training.
- **Algorithm**: LightGBM. LightGBM, XGBoost and CatBoost were each tuned with 50+ Optuna trials on the same CV. By the pre-declared rule (lowest CV log-MAE), LightGBM wins for value (0.414 vs 0.416 XGB, 0.425 CatBoost); for wage XGBoost is marginally ahead (0.432 vs 0.436 LightGBM, 0.448 CatBoost). The gap is within CV noise and LightGBM is kept for both targets as a single model family; the holdout was not used to choose. HistGradientBoosting has not been tuned in this version.
- **Split**: season-based — train **2023-24 + 2024-25**, test **2025-26** (held out). A **GroupKFold on `player_id`** for the inner CV stops the same player landing in both inner-train and inner-val.
- **Hyperparameters**: Optuna TPE sampler + MedianPruner; best parameters pinned.
- **Confidence**: backtested typical % error by positional area × value tier (see **Confidence** above).
- **Leakage guards**: the target, FM money fields, and PL-derived season factors are excluded and asserted by both the training path and the test suite.

### Baselines

The production GBM is benchmarked against two simpler reference models on the same features, split, and `log1p` target, plus a per-position-median sanity floor:

- **ElasticNet** (regularized linear, self-tuned `alpha` + `l1_ratio` over GroupKFold) — L2 absorbs the many correlated features; L1 zeros out irrelevant ones.
- **Random Forest** (bagged trees) — nonlinearity without boosting.

Held-out 2025-26 R² (log target):

| Model | Value R² | Wage R² |
|---|---:|---:|
| Median-by-position (floor) | 0.05 | −0.01 |
| ElasticNet | 0.78 | 0.59 |
| Random Forest | 0.76 | 0.74 |
| XGBoost (tuned) | 0.82 | 0.80 |
| CatBoost (tuned) | 0.83 | 0.80 |
| **LightGBM (production)** | **0.83** | **0.81** |

For value, the boosters beat the linear baseline by ~0.05 R²; most of the signal is captured linearly. The three tuned boosters are within ~0.01 R² of each other.

Reproduce with `vw compare run --target value|wage` (writes `reports/model_comparison_{target}.{csv,md}`).

---

## Known limitations

1. **Transfermarkt noise ceiling** — TM market values are crowdsourced; published studies place their inherent variance at ~20–30%. Part of the model's residual is this noise, not modelling error.
2. **Market drift is not modelled out-of-range** — the market inflated materially from 2024-25 to 2025-26, and *unevenly*: the most expensive players inflated more than squad players. `market_inflation_index` is a season-level constant (1.0 / 1.4 / 1.6) and trees cannot extrapolate beyond the 1.0–1.4 range seen in training, so it does not give the model the 2025-26 price level. The residual is visibly tier-dependent on the 2025-26 holdout: mean log residual (actual − predicted) is −0.39 for players under €5M, −0.01 for €5–15M, +0.08 for €15–40M and +0.25 for €40M+ (the model over-predicts cheap players and under-predicts expensive ones). Part of this is mechanical — tiers here are binned on the *actual* value, which by itself induces regression-to-the-mean — but it shows in the mispricing boards: all 20 of the top "undervalued" players are under €5M, and 14 of the top 20 "overvalued" are €15M or more. Read the boards as a ranking within a value band, not across the whole squad. Each future season will also fall outside the training range, so the index would need to be redesigned (not just recomputed) to help.
3. **Contract and wage history** — no source in this repo records the contract (or wage) in force at each snapshot. FM gives one value per season; 2024-25 has no contract date at all, so `months_to_contract_end` is missing for that season. Capology publishes per-season wage estimates (partly algorithmic) under a paid licence; it is not included.
4. **"Start" snapshot uses full-season stats** — the 1 Aug valuation is paired with that season's Understat output, which had not happened yet on 1 Aug. On the holdout the start and end snapshots score similarly (R² 0.811 vs 0.848), but a strict pre-season forecast would use prior-season stats.
5. **Feature coverage** — academy / fringe players absent from Transfermarkt's directory are kept as predict-only (no labelled target) and don't contribute to the metrics.

---

## Repository layout

```
├── config/            # YAML configs (feature allowlist, splits, model params)
├── data/
│   ├── raw/           # Source datasets — Transfermarkt Kaggle dump is gitignored
│   └── processed/     # Trained models, feature matrices, bridge/lookup tables
├── reports/           # SHAP CSVs, metrics, mispricing exports, figures
├── src/value_wage/    # Library code — data, sources, features, train, confidence, evaluate, export
├── tests/             # Pytest suite — split integrity, feature pipeline, join canaries, no-leakage guards
├── web/               # Static single-page app (vanilla HTML + JS, charts from CDN)
│   └── data/          # players.json (slim index), player/<id>.json (lazy detail), meta.json, mispricing.json
├── Makefile           # One-command targets: data, features, tune, train, evaluate, export, serve
├── pyproject.toml     # Project metadata and dependencies
└── vercel.json        # Static deploy config (serves web/)
```

### Web data contract
- **`players.json`** — a slim per-season row for every player: predictions, verdict, scalars, and a small bio subset (image, position, contract, TM values). Loaded on first paint.
- **`player/<id>.json`** — lazy per-player detail (full bio, career, season stats, value trajectory, SHAP), fetched on demand when a profile or comparison opens.
- **`meta.json`** — model metadata, metrics, global SHAP, feature list, and the per-area confidence table.
- **`mispricing.json`** — ranked under/over-paid boards per target.

See `web/README.md` for the full schema.

---

## Local development

```bash
# install
pip install -e ".[dev]"

# run the test suite
make test            # or: python -m pytest

# preview the app (serves web/ with the committed JSON bundle)
make serve           # or: python -m http.server 8000 --directory web
# then open http://localhost:8000/
```

Rebuilding the pipeline from raw data (`make data features tune train evaluate export`, or the `vw` CLI) requires the Transfermarkt Kaggle dump (`https://www.kaggle.com/datasets/davidcariboo/player-scores`), the FMInside pages for the three FM editions, and the Understat per-season aggregates. See the `Makefile` for the end-to-end targets.

---

## Tech stack

Python 3.13 · pandas · scikit-learn · LightGBM · SHAP · Optuna · pydantic · Typer CLI · requests + BeautifulSoup for scraping · pytest · vanilla HTML/JS for the app · Vercel for static hosting.

---

## Licence

See `LICENSE`.
