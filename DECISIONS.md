"Selected Onion, Tomato, and Potato as candidate staples across major Karnataka APMCs (Bengaluru/Binny Mill, Hubballi, and Kolar) because they are widely tracked on Agmarknet and exhibit frequent price movement. Final market/crop inclusion will be determined after auditing historical coverage and missing-date rates in data/raw/."
## Decision 2: Data Audit & Final Market/Crop/Variety Selection
Audited `Agriculture_price_dataset.csv` (737,392 total rows; 14,391 Karnataka rows; 2023-06-06 to 2025-06-11):
- **Primary Scope:** Hubli (Amaragol) — **Onion**, **Puna** variety (453 records, 453 unique observed dates, 0 duplicates, FAQ grade).
- **Why variety-level isolation:** Multiple varieties are reported on the same date with different prices (e.g., on 2023-06-06, Puna was ₹780 and Telagi was ₹630). Mixing them without care corrupts the price series.
- **Secondary / Dropped:** Telagi (342 days) and Local (291 days) retained as secondary candidates. Tomato (61 days in Kolar, 81 days in Binny Mill; ends in 2023) and Kolar Onion (12 days) dropped due to insufficient history.

## Decision 3: Calendar Grid & Data Hygiene Rules
- Reindexed Puna onto a complete **737-day** daily calendar grid (2023-06-06 to 2025-06-11): **453 observed days**, **284 non-observed days (38.5%)**.
- **Non-observed dates** are not automatically assumed to be market holidays (could be closed, no arrivals, or missing reporting).
- **Strict target integrity:** `Modal_Price` stays `NaN` on non-observed days and is the *only* source used for evaluation targets. Forward-filled prices (`modal_price_ffill`) are used strictly for past/current lag features.
- **Gap & volatility findings:** 423 of 452 consecutive observation intervals are 1–2 days. Three extended gaps account for most staleness: 30 days (to 2024-07-06), 62 days (to 2025-02-06), and 26 days (to 2025-03-27). Average 7-calendar-day observed-to-observed move is ₹262.35 (14.8%; median ₹150.00; max ₹2,500.00).
- **Freshness check:** Baseline error jumps when the latest known price is stale (`0 days`: ₹243.45 MAE on 371 rows vs. `1–3 days`: ₹394.56 MAE on 52 rows).

## Decision 4: Walk-Forward Baseline & Price-Only ML Comparison
Evaluated using 5-fold `TimeSeriesSplit(n_splits=5, gap=7)` on the **full daily calendar grid** (so `gap=7` equals 7 calendar days), scoring only genuinely observed targets 7 calendar days ahead:
- **Initial baselines (ffill-based 7-calendar-day rolling mean):** Persistence MAE ₹373.46 (RMSE ₹517.39) | 7-calendar-day rolling mean MAE ₹346.21 (RMSE ₹470.08).
- **Honest rolling features (actual observations only, no ffill inflation) + price-only ML comparison:**
  - 7-day obs-mean baseline: **MAE ₹364.09 | RMSE ₹482.56**
  - XGBoost (raw price target): MAE ₹405.42 | RMSE ₹540.96 *(failed to extrapolate in Fold 1: ₹490.69 vs ₹264.56)*
  - XGBoost (7-day diff target, unregularized): MAE ₹372.86 | RMSE ₹489.36 *(fixed Fold 1 → ₹281.11)*
  - Ridge Regression (diff target, 6 core features): MAE ₹368.89
  - Tuned XGBoost (diff target, 6 core features): MAE ₹367.69
- **Key finding:** Both Ridge and tuned XGBoost beat the baseline in volatile folds (**Fold 3:** ₹447.35 / ₹453.04 vs ₹475.89; **Fold 4:** ₹751.23 / ₹745.79 vs ₹781.76) while trailing slightly in calmer folds. Price-only features are near their ceiling (~₹364–₹368 MAE).
- **Next step:** Add external Hubli daily weather data (Open-Meteo: max/min temperature, rainfall) to test whether real-world supply/weather signals break past the baseline.
## Decision 5: Weather Ablation & Final Model (XGBoost + rain_sum_14)
- **Ablation finding:** Adding `temp_max_mean_7` caused Fold 2 to explode (`XGB MAE: ₹330.34`, `Ridge MAE: ₹419.72`) due to unseen Hubli summer temperatures during training. Dropped `temp_max_mean_7`.
- **Kept `rain_sum_14`:** Lowered overall walk-forward MAE to **₹360.50** (and improved Fold 2 from ₹127.70 → ₹122.64).
- **Final 5-fold walk-forward results (7-calendar-day horizon, diff target):**
  - Baseline (7-day obs mean): **MAE ₹364.09 | RMSE ₹482.56**
  - Final XGBoost (+ `rain_sum_14`): **MAE ₹360.50 | RMSE ₹496.22**
- **Trade-off note:** Lower average MAE (especially during volatile Folds 3 & 4), slightly higher RMSE due to a few extreme spike errors in Fold 4 (n_eval=27).
- Saved final model trained on 409 rows to `models/hubli_onion_puna_xgb.json`.