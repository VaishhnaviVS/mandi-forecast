from pathlib import Path
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

PRICE_PATH = Path("data/processed/hubli_onion_puna_daily.csv")
WEATHER_PATH = Path("data/raw/hubli_weather_daily.csv")
HORIZON = 7

prices = pd.read_csv(PRICE_PATH, parse_dates=["date"])
weather = pd.read_csv(WEATHER_PATH, parse_dates=["date"])
df = prices.merge(weather, on="date", how="left").sort_values("date").reset_index(drop=True)

# Base price features
last_obs_date = df["date"].where(df["is_observed"] == 1).ffill()
df["days_since_last_obs"] = (df["date"] - last_obs_date).dt.days
df["obs_count_7"] = df["is_observed"].rolling(window=7, min_periods=1).sum()

s_ffill = df["modal_price_ffill"]
s_obs = df["Modal_Price"]

df["roll_mean_7_obs"] = s_obs.rolling(window=7, min_periods=1).mean()
df["roll_std_7_obs"] = s_obs.rolling(window=7, min_periods=2).std()
df["momentum_7"] = s_ffill - s_ffill.shift(7)
df["momentum_14"] = s_ffill - s_ffill.shift(14)

# Weather features
df["rain_sum_7"] = df["rain_mm"].rolling(window=7, min_periods=1).sum()
df["rain_sum_14"] = df["rain_mm"].rolling(window=14, min_periods=1).sum()
df["temp_max_mean_7"] = df["temp_max"].rolling(window=7, min_periods=1).mean()

# Target
df["target_price"] = df["Modal_Price"].shift(-HORIZON)
df["target_is_obs"] = df["is_observed"].shift(-HORIZON)
df["target_diff"] = df["target_price"] - df["modal_price_ffill"]

BASE_FEATS = [
    "roll_mean_7_obs",
    "roll_std_7_obs",
    "momentum_7",
    "momentum_14",
    "days_since_last_obs",
    "obs_count_7",
]

EXPERIMENTS = {
    "Price only": BASE_FEATS,
    "+ rain_sum_7": BASE_FEATS + ["rain_sum_7"],
    "+ rain_sum_14": BASE_FEATS + ["rain_sum_14"],
    "+ temp_max_mean_7": BASE_FEATS + ["temp_max_mean_7"],
}

tscv = TimeSeriesSplit(n_splits=5, gap=HORIZON)

summary = []
for name, feats in EXPERIMENTS.items():
    ridge_maes, xgb_maes, fold2_ridge, fold2_xgb = [], [], None, None
    for fold, (train_idx, test_idx) in enumerate(tscv.split(df), start=1):
        train = df.iloc[train_idx].copy()
        test = df.iloc[test_idx].copy()

        train = train[(train["target_is_obs"] == 1) & train["target_price"].notna()].dropna(subset=feats)
        test = test[(test["target_is_obs"] == 1) & test["target_price"].notna()].dropna(subset=feats)

        y_true = test["target_price"]

        ridge = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
        ridge.fit(train[feats], train["target_diff"])
        r_mae = mean_absolute_error(y_true, test["modal_price_ffill"] + ridge.predict(test[feats]))
        ridge_maes.append(r_mae)

        xgb = XGBRegressor(
            n_estimators=60,
            max_depth=2,
            learning_rate=0.05,
            reg_lambda=5.0,
            subsample=0.8,
            random_state=42,
        )
        xgb.fit(train[feats], train["target_diff"])
        x_mae = mean_absolute_error(y_true, test["modal_price_ffill"] + xgb.predict(test[feats]))
        xgb_maes.append(x_mae)

        if fold == 2:
            fold2_ridge, fold2_xgb = r_mae, x_mae

    summary.append({
        "experiment": name,
        "ridge_avg": round(sum(ridge_maes) / len(ridge_maes), 2),
        "ridge_f2": round(fold2_ridge, 2),
        "xgb_avg": round(sum(xgb_maes) / len(xgb_maes), 2),
        "xgb_f2": round(fold2_xgb, 2),
    })

print("--- Weather Feature Ablation (Baseline Avg MAE: ₹364.09) ---")
print(pd.DataFrame(summary).to_string(index=False))