from pathlib import Path
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

PRICE_PATH = Path("data/processed/hubli_onion_puna_daily.csv")
WEATHER_PATH = Path("data/raw/hubli_weather_daily.csv")
HORIZON = 7

# 1. Load and merge price + weather on date (exact 737-day calendar grid)
prices = pd.read_csv(PRICE_PATH, parse_dates=["date"])
weather = pd.read_csv(WEATHER_PATH, parse_dates=["date"])
df = prices.merge(weather, on="date", how="left").sort_values("date").reset_index(drop=True)

# 2. Honest, leak-free price features (same 6 core features as before)
last_obs_date = df["date"].where(df["is_observed"] == 1).ffill()
df["days_since_last_obs"] = (df["date"] - last_obs_date).dt.days
df["obs_count_7"] = df["is_observed"].rolling(window=7, min_periods=1).sum()

s_ffill = df["modal_price_ffill"]
s_obs = df["Modal_Price"]

df["roll_mean_7_obs"] = s_obs.rolling(window=7, min_periods=1).mean()
df["roll_std_7_obs"] = s_obs.rolling(window=7, min_periods=2).std()
df["momentum_7"] = s_ffill - s_ffill.shift(7)
df["momentum_14"] = s_ffill - s_ffill.shift(14)

# 3. Leak-free weather features (strictly past/current weather known on origin date)
df["rain_sum_7"] = df["rain_mm"].rolling(window=7, min_periods=1).sum()
df["rain_sum_14"] = df["rain_mm"].rolling(window=14, min_periods=1).sum()
df["temp_max_mean_7"] = df["temp_max"].rolling(window=7, min_periods=1).mean()

# 4. Target: genuine observed Modal_Price 7 calendar days ahead (diff target)
df["target_price"] = df["Modal_Price"].shift(-HORIZON)
df["target_is_obs"] = df["is_observed"].shift(-HORIZON)
df["target_diff"] = df["target_price"] - df["modal_price_ffill"]

FEATURES = [
    "roll_mean_7_obs",
    "roll_std_7_obs",
    "momentum_7",
    "momentum_14",
    "days_since_last_obs",
    "obs_count_7",
    "rain_sum_7",
    "rain_sum_14",
    "temp_max_mean_7",
]

tscv = TimeSeriesSplit(n_splits=5, gap=HORIZON)

results = []
for fold, (train_idx, test_idx) in enumerate(tscv.split(df), start=1):
    train = df.iloc[train_idx].copy()
    test = df.iloc[test_idx].copy()

    train = train[(train["target_is_obs"] == 1) & train["target_price"].notna()].dropna(subset=FEATURES)
    test = test[(test["target_is_obs"] == 1) & test["target_price"].notna()].dropna(subset=FEATURES)

    if train.empty or test.empty:
        continue

    y_true = test["target_price"]
    base_pred = test["roll_mean_7_obs"]

    ridge = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    ridge.fit(train[FEATURES], train["target_diff"])
    ridge_pred = test["modal_price_ffill"] + ridge.predict(test[FEATURES])

    xgb = XGBRegressor(
        n_estimators=60,
        max_depth=2,
        learning_rate=0.05,
        reg_lambda=5.0,
        subsample=0.8,
        random_state=42,
    )
    xgb.fit(train[FEATURES], train["target_diff"])
    xgb_pred = test["modal_price_ffill"] + xgb.predict(test[FEATURES])

    results.append({
        "fold": fold,
        "n_eval": len(test),
        "base_mae": round(mean_absolute_error(y_true, base_pred), 2),
        "ridge_mae": round(mean_absolute_error(y_true, ridge_pred), 2),
        "xgb_mae": round(mean_absolute_error(y_true, xgb_pred), 2),
    })

res_df = pd.DataFrame(results)
print("--- Fold-by-Fold MAE Comparison WITH Weather (Rs / Quintal) ---")
print(res_df.to_string(index=False))

print("\n--- Average MAE Across 5 Folds ---")
print(f"Baseline (7-day obs mean)   : ₹{res_df['base_mae'].mean():.2f}")
print(f"Ridge + Weather (diff)      : ₹{res_df['ridge_mae'].mean():.2f}")
print(f"XGBoost + Weather (diff)    : ₹{res_df['xgb_mae'].mean():.2f}")