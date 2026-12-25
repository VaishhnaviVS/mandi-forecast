from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBRegressor

PRICE_PATH = Path("data/processed/hubli_onion_puna_daily.csv")
WEATHER_PATH = Path("data/raw/hubli_weather_daily.csv")
HORIZON = 7

prices = pd.read_csv(PRICE_PATH, parse_dates=["date"])
weather = pd.read_csv(WEATHER_PATH, parse_dates=["date"])
df = prices.merge(weather, on="date", how="left").sort_values("date").reset_index(drop=True)

# Note: days_since_last_obs dropped as a model feature (zero SHAP); kept only for API freshness warning
df["obs_count_7"] = df["is_observed"].rolling(window=7, min_periods=1).sum()
df["roll_mean_7_obs"] = df["Modal_Price"].rolling(window=7, min_periods=1).mean()
df["roll_std_7_obs"] = df["Modal_Price"].rolling(window=7, min_periods=2).std()
df["momentum_7"] = df["modal_price_ffill"] - df["modal_price_ffill"].shift(7)
df["momentum_14"] = df["modal_price_ffill"] - df["modal_price_ffill"].shift(14)
df["rain_sum_14"] = df["rain_mm"].rolling(window=14, min_periods=1).sum()

df["target_price"] = df["Modal_Price"].shift(-HORIZON)
df["target_is_obs"] = df["is_observed"].shift(-HORIZON)
df["target_diff"] = df["target_price"] - df["modal_price_ffill"]

FEATURES = [
    "roll_mean_7_obs",
    "roll_std_7_obs",
    "momentum_7",
    "momentum_14",
    "obs_count_7",
    "rain_sum_14",
]

tscv = TimeSeriesSplit(n_splits=5, gap=HORIZON)

all_y, all_naive, all_mean7, all_xgb, all_now = [], [], [], [], []
fold_rows = []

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

    y_true = test["target_price"].values
    now_price = test["modal_price_ffill"].values
    pred_naive = now_price
    pred_mean7 = test["roll_mean_7_obs"].values
    pred_xgb = now_price + model.predict(test[FEATURES])

    all_y.extend(y_true)
    all_now.extend(now_price)
    all_naive.extend(pred_naive)
    all_mean7.extend(pred_mean7)
    all_xgb.extend(pred_xgb)

    fold_rows.append({
        "fold": fold,
        "n": len(test),
        "naive_mae": round(mean_absolute_error(y_true, pred_naive), 2),
        "mean7_mae": round(mean_absolute_error(y_true, pred_mean7), 2),
        "xgb_mae": round(mean_absolute_error(y_true, pred_xgb), 2),
    })

res = pd.DataFrame(fold_rows)
print("--- Fold-by-Fold MAE (Rs / Quintal) ---")
print(res.to_string(index=False))

all_y, all_now = np.array(all_y), np.array(all_now)
all_naive, all_mean7, all_xgb = np.array(all_naive), np.array(all_mean7), np.array(all_xgb)

print(f"\n--- Pooled Across ALL {len(all_y)} Predictions ---")
for name, preds in [
    ("Naive (last price)", all_naive),
    ("7-day obs mean    ", all_mean7),
    ("XGBoost + rain_14 ", all_xgb),
]:
    mae = mean_absolute_error(all_y, preds)
    rmse = root_mean_squared_error(all_y, preds)
    # Directional accuracy on rows where price actually moved
    moved = all_y != all_now
    dir_acc = ((preds[moved] - all_now[moved]) * (all_y[moved] - all_now[moved]) > 0).mean() * 100
    print(f"{name} | MAE: ₹{mae:6.2f} | RMSE: ₹{rmse:6.2f} | Direction Acc (when moved): {dir_acc:5.1f}%")