from pathlib import Path
import pandas as pd

DATA_PATH = Path("data/processed/hubli_onion_puna_daily.csv")
df = pd.read_csv(DATA_PATH, parse_dates=["date"]).sort_values("date").reset_index(drop=True)

# 1. Data freshness (days since last genuinely observed price)
last_obs_date = df["date"].where(df["is_observed"] == 1).ffill()
df["days_since_last_obs"] = (df["date"] - last_obs_date).dt.days

print("--- 1. Data Freshness (days_since_last_obs on all 737 calendar days) ---")
print(df["days_since_last_obs"].describe().round(2))
print("Days where latest known price is > 3 days old:", (df["days_since_last_obs"] > 3).sum())
print("Days where latest known price is > 7 days old:", (df["days_since_last_obs"] > 7).sum())

# 2. Gap distribution between consecutive genuinely observed dates
obs = df[df["is_observed"] == 1].copy()
obs["gap_days"] = obs["date"].diff().dt.days

print("\n--- 2. Gap Distribution (days between observed records) ---")
print(obs["gap_days"].value_counts().sort_index().head(10))

# 3. Price volatility (7-calendar-day change on genuinely observed target pairs)
df["target_price"] = df["Modal_Price"].shift(-7)
df["target_is_obs"] = df["is_observed"].shift(-7)
valid_7d = df[(df["is_observed"] == 1) & (df["target_is_obs"] == 1)].copy()
valid_7d["abs_change_7d"] = (valid_7d["target_price"] - valid_7d["Modal_Price"]).abs()
valid_7d["pct_change_7d"] = (valid_7d["abs_change_7d"] / valid_7d["Modal_Price"]) * 100

print("\n--- 3. Price Volatility (7-calendar-day move, observed -> observed) ---")
print(f"Avg 7-day absolute move : ₹{valid_7d['abs_change_7d'].mean():.2f}")
print(f"Median 7-day abs move   : ₹{valid_7d['abs_change_7d'].median():.2f}")
print(f"Max 7-day absolute move : ₹{valid_7d['abs_change_7d'].max():.2f}")
print(f"Avg 7-day % move        : {valid_7d['pct_change_7d'].mean():.1f}%")

# 4. Long missing periods (> 7 days between observations)
print("\n--- 4. Long Missing Periods (gap > 7 days) ---")
long_gaps = obs[obs["gap_days"] > 7][["date", "gap_days", "Modal_Price"]].copy()
print(long_gaps.to_string(index=False))