# Mandi Price Forecasting — Hubli Amaragol APMC

An end-to-end, leak-free 7-calendar-day forecasting and direction-classification system for **Onion (Puna variety)** at **Hubli (Amaragol) APMC, Karnataka**, built with chronological walk-forward validation, pooled evaluation, XGBoost, SHAP explainability, and a FastAPI prediction service.

## Problem & Approach
- **Goal:** Predict the genuinely observed `Modal_Price` (and 7-day Up / Down / Flat direction) exactly **7 calendar days ahead**.
- **Scope:** Isolated **Hubli (Amaragol) → Onion → Puna** (453 observed dates across a 737-day calendar grid from `2023-06-06` to `2025-06-11`; 38.5% non-observed gaps).
- **Leakage Guardrails:**
  - Non-observed days stay `NaN` in `Modal_Price` and are never used as evaluation targets.
  - Forward-filled prices (`modal_price_ffill`) are used strictly for past/current lag and momentum features.
  - Rolling means and standard deviations are computed strictly on actual observations (`Modal_Price`), preventing artificial stability across long gaps (30, 62, and 26 days).
  - Regression models predict the **7-day price change (`target_diff`)** instead of raw price to avoid tree-model extrapolation limits.
  - `days_since_last_obs` was dropped as a model feature (zero SHAP impact) and kept solely as an API staleness warning flag (`> 3 days`).

## Final 6 Model Features
1. `roll_mean_7_obs` — 7-day rolling mean on observed prices
2. `roll_std_7_obs` — 7-day rolling standard deviation on observed prices
3. `momentum_7` — 7-day price change
4. `momentum_14` — 14-day price change
5. `obs_count_7` — count of observed days in the last 7 calendar days
6. `rain_sum_14` — 14-day cumulative Hubli rainfall (Open-Meteo, mm)

*(Weather ablation showed `temp_max_mean_7` caused Fold 2 to spike due to unseen summer temperatures, so it was dropped.)*

## Honest Walk-Forward Results (5-Fold, `gap=7`, Pooled Across All 324 Predictions)

### 1. Regression (Exact 7-Day Price)
| Model | Pooled MAE (₹/q) | Pooled RMSE (₹/q) | Direction Acc (when moved) |
| :--- | :---: | :---: | :---: |
| Naive (`last price`) | ₹314.07 | ₹507.82 | 0.0% |
| **7-day obs mean** | **₹301.58** | **₹474.95** | 61.9% |
| XGBoost + `rain_sum_14` | ₹303.34 | ₹477.86 | **64.8%** |

**Takeaway:** Pooled across all 324 predictions, XGBoost beats naive persistence (₹303.34 vs. ₹314.07 MAE) and reaches **64.8%** directional accuracy when price moves, though it shows **no reliable MAE improvement** over the 7-day rolling mean (₹301.58) yet on this single-market, 2-year dataset. Unweighted fold averaging previously hid this because Fold 4 only had `n=27` rows.

### 2. Classification (7-Day Up / Down / Flat, ±5% Band)
| Model | Pooled Accuracy | Pooled Macro F1 | Fold Wins vs. Majority |
| :--- | :---: | :---: | :---: |
| Majority Baseline | 0.395 | 0.189 | — |
| **XGBoost + `rain_sum_14`** | **0.451** | **0.430** | **4 / 5** (1 tie) |

Per-class F1: `Up (>5%)`: **0.51** (`recall = 0.61`) | `Down (>5%)`: **0.46** (`precision = 0.53`) | `Flat (+/-5%)`: **0.32**.

## Explainability (SHAP)
Computed on the 409 valid training rows (`reports/shap_summary.png`):

| Feature | Mean \|SHAP\| (₹/Quintal) |
| :--- | :---: |
| `momentum_7` | ₹60.67 |
| `roll_mean_7_obs` | ₹41.06 |
| `rain_sum_14` | ₹34.54 |
| `momentum_14` | ₹31.28 |
| `roll_std_7_obs` | ₹19.83 |
| `obs_count_7` | ₹2.80 |
| `days_since_last_obs` | ₹0.00 *(dropped from final 6-feature audit)* |

![SHAP Summary Plot](reports/shap_summary.png)

## How to Run
```powershell
pip install -r requirements.txt
python src/honest_audit.py            # Pooled 324-row regression audit
python src/direction_classifier.py    # Pooled 324-row Up/Down/Flat classifier
uvicorn src.app:app --reload          # FastAPI server -> [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
```

## Untouched Post-June-2025 Holdout (Agmarknet 2.0)
Frozen models trained strictly on `2023-06-06` -> `2025-06-11` and scored **once** on unseen APMC Hubballi (Puna) prices (`2025-07-01` -> `2025-09-10`, `n=31` valid 7-day target rows from 5 exported monthly reports, including `Arrivals (Metric Tonnes)`):

| Model | Holdout MAE (Rs/q) | Holdout RMSE (Rs/q) |
| :--- | :---: | :---: |
| **7-day obs mean** | **Rs 186.83** | Rs 238.37 |
| Naive (`last price`) | Rs 193.55 | **Rs 235.55** |
| Frozen XGBoost (5 price features) | Rs 197.90 | Rs 244.99 |
| Frozen XGBoost + Bengaluru Arbitrage* | Rs 301.99 | Rs 355.97 |

- **Arrivals check:** Raw correlation between `Arrivals (Metric Tonnes)` and 7-day future price change across 51 observed days was `-0.025` (minimal linear signal).
- **Conclusion:** For rupee price prediction, the honest production baseline to ship is the **7-day observed rolling mean** (served as the primary forecast in `src/app.py`, with the `days_since_last_obs > 3` staleness flag).

### Holdout Classifier Result (Post-June-2025, `n=31`, +/-5% Band)
| Model | Holdout Acc | Holdout Macro F1 |
| :--- | :---: | :---: |
| Majority class | 0.387 | 0.186 |
| 7d trend continues | 0.258 | 0.245 |
| 7d obs-mean dir | 0.387 | 0.338 |
| **Frozen XGBoost (5 price features)** | **0.581** | **0.419** |

Per-class report (Frozen XGBoost): `Down (>5%)` precision **0.88**, recall `0.47` (`n=15`) | `Up (>5%)` recall **0.92**, precision `0.50` (`n=12`) | `Flat (+/-5%)` F1 **0.00** (`n=4`). Encouraging directional signal on strong swings, though `n=31` overlapping rows is still small.

### *Bengaluru Arbitrage Holdout — Inconclusive (Data Audit Catch)
Running `src/sanity_check_blr.py` showed the holdout Bengaluru series could **not** validly test generalization:
- **Kaggle (train):** `Bangalore` — 4 varieties (`Onion`, `Local`, `Bangalore-Samall`, `Puna`; 296 rows each), `Modal_Price` median **Rs 2,000/q** (range Rs 500–Rs 6,500).
- **Agmarknet 2.0 (holdout):** `Bengaluru APMC` — `Bangalore-Samall` **only** (114 rows), `Modal_Price` median **Rs 500/q** (range Rs 300–Rs 800).

Because of this variety and 4x price-scale mismatch, the `XGB + BLR` holdout error (`Rs 301.99` MAE) is logged as **inconclusive**, not a falsification of cross-market arbitrage.

## Data Setup (Raw Files Excluded from Git)
1. **Training data (`2023-06-06` -> `2025-06-11`):** Place `Agriculture_price_dataset.csv` into `data/raw/` and run preprocessing + Open-Meteo weather ingestion to generate `hubli_weather_daily.csv` and `data/processed/hubli_onion_puna_daily.csv`.
2. **Holdout data (`2025-07-01` -> `2025-09-10`):** From `https://agmarknet.gov.in` -> *Reports -> Date Wise Prices For Specified Commodity*, export **Karnataka -> Onion** month-by-month into `data/raw/` keeping the default `Date_wise_Prices_for_Specified_Commodity_*.csv` filename pattern.
