from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import shap
from xgboost import XGBRegressor

PRICE_PATH = Path("data/processed/hubli_onion_puna_daily.csv")
WEATHER_PATH = Path("data/raw/hubli_weather_daily.csv")
MODEL_PATH = Path("models/hubli_onion_puna_xgb.json")
OUT_PLOT = Path("reports/shap_summary.png")
OUT_PLOT.parent.mkdir(parents=True, exist_ok=True)
HORIZON = 7

# 1. Load data & build the exact same 7 features used in train_final.py
prices = pd.read_csv(PRICE_PATH, parse_dates=["date"])
weather = pd.read_csv(WEATHER_PATH, parse_dates=["date"])
df = prices.merge(weather, on="date", how="left").sort_values("date").reset_index(drop=True)

last_obs_date = df["date"].where(df["is_observed"] == 1).ffill()
df["days_since_last_obs"] = (df["date"] - last_obs_date).dt.days
df["obs_count_7"] = df["is_observed"].rolling(window=7, min_periods=1).sum()

s_ffill = df["modal_price_ffill"]
s_obs = df["Modal_Price"]

df["roll_mean_7_obs"] = s_obs.rolling(window=7, min_periods=1).mean()
df["roll_std_7_obs"] = s_obs.rolling(window=7, min_periods=2).std()
df["momentum_7"] = s_ffill - s_ffill.shift(7)
df["momentum_14"] = s_ffill - s_ffill.shift(14)
df["rain_sum_14"] = df["rain_mm"].rolling(window=14, min_periods=1).sum()

df["target_price"] = df["Modal_Price"].shift(-HORIZON)
df["target_is_obs"] = df["is_observed"].shift(-HORIZON)

FEATURES = [
    "roll_mean_7_obs",
    "roll_std_7_obs",
    "momentum_7",
    "momentum_14",
    "days_since_last_obs",
    "obs_count_7",
    "rain_sum_14",
]

X = df[(df["target_is_obs"] == 1) & df["target_price"].notna()].dropna(subset=FEATURES)[FEATURES]

# 2. Load saved XGBoost model & run TreeExplainer
model = XGBRegressor()
model.load_model(MODEL_PATH)

explainer = shap.TreeExplainer(model)
shap_values = explainer(X)

# 3. Print exact mean |SHAP| ranking (avg impact on 7-day price change in ₹/quintal)
importance = pd.DataFrame({
    "feature": FEATURES,
    "mean_abs_shap_rs": abs(shap_values.values).mean(axis=0).round(2),
}).sort_values("mean_abs_shap_rs", ascending=False)

print("--- SHAP Feature Importance (Avg Impact on 7-Day Price Change, ₹/Quintal) ---")
print(importance.to_string(index=False))

# 4. Save clean beeswarm plot
plt.figure(figsize=(9, 5))
shap.plots.beeswarm(shap_values, show=False)
plt.title("SHAP Impact on 7-Day Onion (Puna) Price Change - Hubli APMC")
plt.tight_layout()
plt.savefig(OUT_PLOT, dpi=150)
print(f"\nSaved SHAP summary plot to: {OUT_PLOT}")