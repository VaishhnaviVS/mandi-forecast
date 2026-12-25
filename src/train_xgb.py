from pathlib import Path
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBRegressor

DATA_PATH = Path("data/processed/hubli_onion_puna_daily.csv")
HORIZON = 7

# 1. Load complete daily calendar grid
df = pd.read_csv(DATA_PATH, parse_dates=["date"]).sort_values("date").reset_index(drop=True)

# 2. Honest, leak-free features
last_obs_date = df["date"].where(df["is_observed"] == 1).ffill()
df["days_since_last_obs"] = (df["date"] - last_obs_date).dt.days
df["obs_count_7"] = df["is_observed"].rolling(window=7, min_periods=1).sum()
df["obs_count_14"] = df["is_observed"].rolling(window=14, min_periods=1).sum()

s_ffill = df["modal_price_ffill"]
for lag in [1, 2, 3, 7, 14]:
    df[f"lag_{lag}"] = s_ffill.shift(lag)

s_obs = df["Modal_Price"]
df["roll_mean_7_obs"] = s_obs.rolling(window=7, min_periods=1).mean()
df["roll_mean_14_obs"] = s_obs.rolling(window=14, min_periods=1).mean()
df["roll_std_7_obs"] = s_obs.rolling(window=7, min_periods=2).std()
df["roll_std_14_obs"] = s_obs.rolling(window=14, min_periods=2).std()

df["momentum_7"] = s_ffill - s_ffill.shift(7)
df["momentum_14"] = s_ffill - s_ffill.shift(14)

df["day_of_week"] = df["date"].dt.day_of_week
df["month"] = df["date"].dt.month

# 3. Target: 7-calendar-day PRICE CHANGE (fixes tree extrapolation problem)
df["target_price"] = df["Modal_Price"].shift(-HORIZON)
df["target_is_obs"] = df["is_observed"].shift(-HORIZON)
df["target_diff"] = df["target_price"] - df["modal_price_ffill"]

FEATURES = [
    "lag_1", "lag_2", "lag_3", "lag_7", "lag_14",
    "roll_mean_7_obs", "roll_mean_14_obs",
    "roll_std_7_obs", "roll_std_14_obs",
    "obs_count_7", "obs_count_14",
    "days_since_last_obs",
    "momentum_7", "momentum_14",
    "day_of_week", "month",
]

# 4. Walk-forward validation on the FULL daily calendar grid
tscv = TimeSeriesSplit(n_splits=5, gap=HORIZON)

results = []
for fold, (train_idx, test_idx) in enumerate(tscv.split(df), start=1):
    train = df.iloc[train_idx].copy()
    test = df.iloc[test_idx].copy()

    train = train[(train["target_is_obs"] == 1) & train["target_price"].notna()].dropna(subset=FEATURES)
    test = test[(test["target_is_obs"] == 1) & test["target_price"].notna()].dropna(subset=FEATURES)

    if train.empty or test.empty:
        continue

    model = XGBRegressor(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
    )
    model.fit(train[FEATURES], train["target_diff"])
    pred_diff = model.predict(test[FEATURES])
    pred_price = test["modal_price_ffill"] + pred_diff

    y_true = test["target_price"]
    base_preds = test["roll_mean_7_obs"]

    results.append({
        "fold": fold,
        "test_start": test["date"].min().date(),
        "test_end": test["date"].max().date(),
        "n_train": len(train),
        "n_eval": len(test),
        "base_mae": round(mean_absolute_error(y_true, base_preds), 2),
        "xgb_mae": round(mean_absolute_error(y_true, pred_price), 2),
        "base_rmse": round(root_mean_squared_error(y_true, base_preds), 2),
        "xgb_rmse": round(root_mean_squared_error(y_true, pred_price), 2),
    })

res_df = pd.DataFrame(results)
print("--- Walk-Forward Comparison: Baseline vs. XGBoost (Diff Target) ---")
print(res_df.to_string(index=False))

print("\n--- Average Across Folds ---")
print(f"Baseline (7-day obs mean) -> MAE: ₹{res_df['base_mae'].mean():.2f} | RMSE: ₹{res_df['base_rmse'].mean():.2f}")
print(f"XGBoost (diff target)     -> MAE: ₹{res_df['xgb_mae'].mean():.2f} | RMSE: ₹{res_df['xgb_rmse'].mean():.2f}")