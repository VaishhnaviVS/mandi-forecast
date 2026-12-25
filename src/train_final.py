from pathlib import Path
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBRegressor

PRICE_PATH = Path("data/processed/hubli_onion_puna_daily.csv")
WEATHER_PATH = Path("data/raw/hubli_weather_daily.csv")
MODEL_PATH = Path("models/hubli_onion_puna_xgb.json")
MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
HORIZON = 7

# 1. Load & merge on exact 737-day calendar grid
prices = pd.read_csv(PRICE_PATH, parse_dates=["date"])
weather = pd.read_csv(WEATHER_PATH, parse_dates=["date"])
df = prices.merge(weather, on="date", how="left").sort_values("date").reset_index(drop=True)

# 2. Winning leak-free feature set (Price core + rain_sum_14)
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

# 3. Target: genuine observed Modal_Price 7 calendar days ahead (diff target)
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
    "rain_sum_14",
]

# 4. Final 5-fold walk-forward evaluation
tscv = TimeSeriesSplit(n_splits=5, gap=HORIZON)
rows = []
for fold, (train_idx, test_idx) in enumerate(tscv.split(df), start=1):
    train = df.iloc[train_idx].copy()
    test = df.iloc[test_idx].copy()

    train = train[(train["target_is_obs"] == 1) & train["target_price"].notna()].dropna(subset=FEATURES)
    test = test[(test["target_is_obs"] == 1) & test["target_price"].notna()].dropna(subset=FEATURES)

    model = XGBRegressor(
        n_estimators=60,
        max_depth=2,
        learning_rate=0.05,
        reg_lambda=5.0,
        subsample=0.8,
        random_state=42,
    )
    model.fit(train[FEATURES], train["target_diff"])
    preds = test["modal_price_ffill"] + model.predict(test[FEATURES])

    y_true = test["target_price"]
    base_pred = test["roll_mean_7_obs"]

    rows.append({
        "fold": fold,
        "n_eval": len(test),
        "base_mae": round(mean_absolute_error(y_true, base_pred), 2),
        "xgb_mae": round(mean_absolute_error(y_true, preds), 2),
        "base_rmse": round(root_mean_squared_error(y_true, base_pred), 2),
        "xgb_rmse": round(root_mean_squared_error(y_true, preds), 2),
    })

res_df = pd.DataFrame(rows)
print("--- Final Walk-Forward Evaluation (XGBoost + rain_sum_14) ---")
print(res_df.to_string(index=False))
print(f"\nBaseline Avg -> MAE: ₹{res_df['base_mae'].mean():.2f} | RMSE: ₹{res_df['base_rmse'].mean():.2f}")
print(f"Final XGB    -> MAE: ₹{res_df['xgb_mae'].mean():.2f} | RMSE: ₹{res_df['xgb_rmse'].mean():.2f}")

# 5. Train final model on all valid observed target rows & save
full_train = df[(df["target_is_obs"] == 1) & df["target_price"].notna()].dropna(subset=FEATURES)
final_model = XGBRegressor(
    n_estimators=60,
    max_depth=2,
    learning_rate=0.05,
    reg_lambda=5.0,
    subsample=0.8,
    random_state=42,
)
final_model.fit(full_train[FEATURES], full_train["target_diff"])
final_model.save_model(MODEL_PATH)
print(f"\nSaved final model trained on {len(full_train)} rows to: {MODEL_PATH}")