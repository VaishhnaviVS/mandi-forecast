from pathlib import Path
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

DATA_PATH = Path("data/processed/hubli_onion_puna_daily.csv")
HORIZON = 7

df = pd.read_csv(DATA_PATH, parse_dates=["date"]).sort_values("date").reset_index(drop=True)

# Freshness at forecast origin
last_obs_date = df["date"].where(df["is_observed"] == 1).ffill()
df["days_since_last_obs"] = (df["date"] - last_obs_date).dt.days

# Honest rolling features using ACTUAL observations only (no ffill inflation)
df["roll_mean_7_obs"] = df["Modal_Price"].rolling(window=7, min_periods=1).mean()
df["obs_count_7"] = df["is_observed"].rolling(window=7, min_periods=1).sum()

# Target: genuinely observed price 7 calendar days ahead
df["target_price"] = df["Modal_Price"].shift(-HORIZON)
df["target_is_obs"] = df["is_observed"].shift(-HORIZON)

# Keep only rows where we have a genuinely observed target
eval_df = df[(df["target_is_obs"] == 1) & df["target_price"].notna()].dropna(
    subset=["modal_price_ffill", "roll_mean_7_obs"]
).copy()

# Bucket by freshness of the latest known price at forecast origin
eval_df["freshness_bucket"] = pd.cut(
    eval_df["days_since_last_obs"],
    bins=[-1, 0, 3, 7, 100],
    labels=["0 days (fresh)", "1-3 days", "4-7 days", "> 7 days (stale)"],
)

print("--- Baseline Errors by Price Freshness (Rs / Quintal) ---")
rows = []
for bucket, grp in eval_df.groupby("freshness_bucket", observed=False):
    if grp.empty:
        continue
    rows.append({
        "freshness": bucket,
        "n_eval": len(grp),
        "pers_mae": round(mean_absolute_error(grp["target_price"], grp["modal_price_ffill"]), 2),
        "pers_rmse": round(root_mean_squared_error(grp["target_price"], grp["modal_price_ffill"]), 2),
        "roll7_obs_mae": round(mean_absolute_error(grp["target_price"], grp["roll_mean_7_obs"]), 2),
        "roll7_obs_rmse": round(root_mean_squared_error(grp["target_price"], grp["roll_mean_7_obs"]), 2),
    })

print(pd.DataFrame(rows).to_string(index=False))