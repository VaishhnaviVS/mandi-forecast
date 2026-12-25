from pathlib import Path
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import TimeSeriesSplit

DATA_PATH = Path("data/processed/hubli_onion_puna_daily.csv")
HORIZON = 7  # 7 calendar days

# 1. Load complete daily calendar grid (no rows dropped yet)
df = pd.read_csv(DATA_PATH, parse_dates=["date"])
df = df.sort_values("date").reset_index(drop=True)

# 2. Target: actual observed Modal_Price exactly 7 calendar days ahead
df["target_date"] = df["date"].shift(-HORIZON)
df["target_price"] = df["Modal_Price"].shift(-HORIZON)
df["target_is_observed"] = df["is_observed"].shift(-HORIZON)

# 3. Baselines using only past/current known information (ffill allowed for features only)
df["pred_persistence"] = df["modal_price_ffill"]
df["pred_rolling_7cal"] = df["modal_price_ffill"].rolling(window=7, min_periods=7).mean()

# 4. Walk-forward split on the FULL daily calendar timeline so gap=7 == 7 calendar days
tscv = TimeSeriesSplit(n_splits=5, gap=HORIZON)

results = []
for fold, (train_idx, test_idx) in enumerate(tscv.split(df), start=1):
    # Filter ONLY inside the test window to rows with a genuinely observed target
    # and a valid 7-calendar-day rolling mean
    test = df.iloc[test_idx].copy()
    test = test[
        (test["target_is_observed"] == 1)
        & test["target_price"].notna()
        & test["pred_persistence"].notna()
        & test["pred_rolling_7cal"].notna()
    ]

    if test.empty:
        continue

    y_true = test["target_price"]
    mae_pers = mean_absolute_error(y_true, test["pred_persistence"])
    rmse_pers = root_mean_squared_error(y_true, test["pred_persistence"])

    mae_roll = mean_absolute_error(y_true, test["pred_rolling_7cal"])
    rmse_roll = root_mean_squared_error(y_true, test["pred_rolling_7cal"])

    results.append({
        "fold": fold,
        "test_start": test["date"].min().date(),
        "test_end": test["date"].max().date(),
        "n_eval": len(test),
        "pers_mae": round(mae_pers, 2),
        "pers_rmse": round(rmse_pers, 2),
        "roll7cal_mae": round(mae_roll, 2),
        "roll7cal_rmse": round(rmse_roll, 2),
    })

res_df = pd.DataFrame(results)
print(f"Total calendar rows: {len(df)} | Horizon: {HORIZON} calendar days")
print("--- Walk-Forward Baseline Results (Rs / Quintal, Observed Targets Only) ---")
print(res_df.to_string(index=False))

print("\n--- Average Across Folds ---")
print(f"Persistence Baseline        -> MAE: ₹{res_df['pers_mae'].mean():.2f} | RMSE: ₹{res_df['pers_rmse'].mean():.2f}")
print(f"7-Calendar-Day Rolling Mean -> MAE: ₹{res_df['roll7cal_mae'].mean():.2f} | RMSE: ₹{res_df['roll7cal_rmse'].mean():.2f}")