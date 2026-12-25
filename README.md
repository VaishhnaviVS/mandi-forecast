# Mandi Price Forecasting — Hubli Amaragol APMC

An end-to-end, leak-free 7-calendar-day modal price forecasting system for **Onion (Puna variety)** at **Hubli (Amaragol) APMC, Karnataka**, built with chronological walk-forward validation, XGBoost, SHAP explainability, and a FastAPI prediction service.

## Problem & Approach
- **Goal:** Predict the genuinely observed `Modal_Price` exactly **7 calendar days ahead**.
- **Scope:** Isolated **Hubli (Amaragol) → Onion → Puna** (453 observed dates across a 737-day calendar grid from `2023-06-06` to `2025-06-11`; 38.5% non-observed days).
- **Leakage Guardrails:**
  - Non-observed days are kept as `NaN` in `Modal_Price` and never used as evaluation targets.
  - Forward-filled prices (`modal_price_ffill`) are used strictly for past/current lag and momentum features.
  - Rolling means and standard deviations are computed strictly on actual observations (`Modal_Price`), preventing artificial stability across long gaps (30, 62, and 26 days).
  - Model predicts the **7-day price change (`target_diff`)** instead of raw price to avoid tree-model extrapolation limits.

## Dataset & Features
- **Price Data:** `Agriculture_price_dataset.csv` (737,392 total rows; 14,391 Karnataka rows).
- **Weather Data:** Daily Hubli weather fetched from Open-Meteo (`2023-06-06` to `2025-06-11`).
- **Final 7 Features:**
  - `roll_mean_7_obs`, `roll_std_7_obs` (7-day rolling mean/std on observed prices only)
  - `momentum_7`, `momentum_14` (7-day and 14-day price changes)
  - `obs_count_7`, `days_since_last_obs` (data freshness indicators)
  - `rain_sum_14` (14-day cumulative Hubli rainfall)

## Walk-Forward Results (5-Fold, `gap=7` Calendar Days)
Evaluated strictly on genuinely observed targets 7 calendar days ahead:

| Model | Target | Avg MAE (₹/Quintal) | Avg RMSE (₹/Quintal) |
| :--- | :--- | :---: | :---: |
| **Final XGBoost (6 core + `rain_sum_14`)** | 7-day change (`diff`) | **₹360.50** | ₹496.22 |
| 7-day obs-mean baseline | Raw price | ₹364.09 | **₹482.56** |
| Tuned XGBoost (6 core, price-only) | 7-day change (`diff`) | ₹367.69 | — |
| Ridge Regression (6 core, price-only) | 7-day change (`diff`) | ₹368.89 | — |
| XGBoost (unregularized) | 7-day change (`diff`) | ₹372.86 | ₹489.36 |
| XGBoost (unregularized) | Raw price | ₹405.42 | ₹540.96 |

*Key finding:* Controlled weather ablation showed `temp_max_mean_7` caused Fold 2 to spike due to unseen summer temperatures, so it was dropped. Keeping `rain_sum_14` lowered overall MAE below the baseline—especially during volatile periods (Fold 3: ₹443.61 vs ₹475.89; Fold 4: ₹728.95 vs ₹781.76)—with a slight RMSE trade-off from a few extreme spikes in Fold 4 (`n_eval=27`).

## Explainability (SHAP)
Mean absolute SHAP impact on the 7-day price-change prediction across the 409 valid training rows (`reports/shap_summary.png`):

| Feature | Mean \|SHAP\| (₹/Quintal) |
| :--- | :---: |
| `momentum_7` | ₹60.67 |
| `roll_mean_7_obs` | ₹41.06 |
| `rain_sum_14` | ₹34.54 |
| `momentum_14` | ₹31.28 |
| `roll_std_7_obs` | ₹19.83 |
| `obs_count_7` | ₹2.80 |
| `days_since_last_obs` | ₹0.00 |

![SHAP Summary Plot](reports/shap_summary.png)

## Project Structure
```text
mandi-forecast/
├── data/
│   ├── raw/                 # Raw Kaggle CSV & Open-Meteo weather CSV
│   └── processed/           # Clean daily calendar grid (hubli_onion_puna_daily.csv)
├── models/                  # Saved final model (hubli_onion_puna_xgb.json)
├── reports/                 # Generated SHAP summary plot
├── src/
│   ├── explore.py           # Raw schema & market/variety audit
│   ├── prepare_data.py      # Daily calendar grid & honest target prep
│   ├── data_diagnostics.py  # Gap, volatility & freshness checks
│   ├── check_fresh_vs_stale.py # Baseline error by freshness bucket
│   ├── baseline.py          # Chronological walk-forward baselines
│   ├── compare_models.py    # Price-only Ridge vs. tuned XGBoost
│   ├── fetch_weather.py     # Open-Meteo Hubli daily weather fetcher
│   ├── ablate_weather.py    # Controlled weather feature ablation
│   ├── train_final.py       # Final 5-fold eval & model export
│   ├── explain_shap.py      # SHAP importance & beeswarm plot
│   └── app.py               # FastAPI prediction service
├── DECISIONS.md             # Chronological engineering log & verified metrics
└── README.md
```

## How to Run
1. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```
2. **Start the FastAPI service:**
   ```powershell
   uvicorn src.app:app --reload
   ```
3. **Test endpoints:**
   - Health check: `GET http://127.0.0.1:8000/health`
   - Interactive docs & predictions: `http://127.0.0.1:8000/docs` (`POST /predict`)