from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, accuracy_score
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBRegressor, XGBClassifier

RAW_PATH = Path("data/raw/Agriculture_price_dataset.csv")
PRICE_PATH = Path("data/processed/hubli_onion_puna_daily.csv")
WEATHER_PATH = Path("data/raw/hubli_weather_daily.csv")
HORIZON = 7
THRESHOLD = 0.05

# 1. Load existing Hubli calendar grid + weather
prices = pd.read_csv(PRICE_PATH, parse_dates=["date"])
weather = pd.read_csv(WEATHER_PATH, parse_dates=["date"])
df = prices.merge(weather, on="date", how="left").sort_values("date").reset_index(drop=True)

# 2. Extract Hubli Puna Min/Max and Bangalore Onion daily series from raw CSV
raw = pd.read_csv(RAW_PATH)
raw["date"] = pd.to_datetime(raw["Price Date"], format="mixed", dayfirst=True)
ka_onion = raw[
    raw["STATE"].astype(str).str.contains("karnataka", case=False, na=False)
    & raw["Commodity"].astype(str).str.contains("onion", case=False, na=False)
].copy()

hubli_raw = (
    ka_onion[
        ka_onion["Market Name"].str.contains("hubli", case=False, na=False)
        & ka_onion["Variety"].str.contains("puna", case=False, na=False)
    ]
    .groupby("date")[["Min_Price", "Max_Price", "Modal_Price"]]
    .median()
    .reset_index()
    .rename(columns={"Min_Price": "hubli_min", "Max_Price": "hubli_max", "Modal_Price": "hubli_modal_raw"})
)

blr_raw = (
    ka_onion[ka_onion["Market Name"].str.contains("bangalore", case=False, na=False)]
    .groupby("date")["Modal_Price"]
    .median()
    .reset_index()
    .rename(columns={"Modal_Price": "blr_modal"})
)

df = df.merge(hubli_raw, on="date", how="left").merge(blr_raw, on="date", how="left")
df["hubli_min_ffill"] = df["hubli_min"].ffill()
df["hubli_max_ffill"] = df["hubli_max"].ffill()
df["blr_modal_ffill"] = df["blr_modal"].ffill()

# Core existing features
df["obs_count_7"] = df["is_observed"].rolling(window=7, min_periods=1).sum()
df["roll_mean_7_obs"] = df["Modal_Price"].rolling(window=7, min_periods=1).mean()
df["roll_std_7_obs"] = df["Modal_Price"].rolling(window=7, min_periods=2).std()
df["momentum_7"] = df["modal_price_ffill"] - df["modal_price_ffill"].shift(7)
df["momentum_14"] = df["modal_price_ffill"] - df["modal_price_ffill"].shift(14)
df["rain_sum_14"] = df["rain_mm"].rolling(window=14, min_periods=1).sum()

# NEW signals from raw CSV (intra-day spread + Bangalore arbitrage/momentum)
price_range = (df["hubli_max_ffill"] - df["hubli_min_ffill"]).replace(0, np.nan)
df["hubli_spread_pct"] = (df["hubli_max_ffill"] - df["hubli_min_ffill"]) / df["modal_price_ffill"]
df["hubli_modal_pos"] = ((df["modal_price_ffill"] - df["hubli_min_ffill"]) / price_range).fillna(0.5)
df["blr_spread_hubli"] = df["blr_modal_ffill"] - df["modal_price_ffill"]
df["blr_momentum_7"] = df["blr_modal_ffill"] - df["blr_modal_ffill"].shift(7)

# Targets
df["target_price"] = df["Modal_Price"].shift(-HORIZON)
df["target_is_obs"] = df["is_observed"].shift(-HORIZON)
df["target_diff"] = df["target_price"] - df["modal_price_ffill"]
df["target_pct"] = df["target_diff"] / df["modal_price_ffill"]

def label_dir(pct):
    if pct < -THRESHOLD:
        return 0
    elif pct > THRESHOLD:
        return 2
    return 1

df["target_dir"] = df["target_pct"].apply(label_dir)

OLD_FEATS = ["roll_mean_7_obs", "roll_std_7_obs", "momentum_7", "momentum_14", "obs_count_7", "rain_sum_14"]
NEW_SETS = {
    "Old 6 (baseline)     ": OLD_FEATS,
    "+ Hubli spread/pos   ": OLD_FEATS + ["hubli_spread_pct", "hubli_modal_pos"],
    "+ Bangalore arbitrage": OLD_FEATS + ["blr_spread_hubli", "blr_momentum_7"],
    "+ All 4 new signals  ": OLD_FEATS + ["hubli_spread_pct", "hubli_modal_pos", "blr_spread_hubli", "blr_momentum_7"],
}

tscv = TimeSeriesSplit(n_splits=5, gap=HORIZON)

print("--- Pooled 324-Row Comparison (Regression MAE & Direction Acc) ---")
for name, feats in NEW_SETS.items():
    y_reg, p_reg, y_clf, p_clf = [], [], [], []
    for train_idx, test_idx in tscv.split(df):
        train = df.iloc[train_idx].copy()
        test = df.iloc[test_idx].copy()
        train = train[(train["target_is_obs"] == 1) & train["target_price"].notna()].dropna(subset=feats)
        test = test[(test["target_is_obs"] == 1) & test["target_price"].notna()].dropna(subset=feats)

        reg = XGBRegressor(n_estimators=60, max_depth=2, learning_rate=0.05, reg_lambda=5.0, subsample=0.8, random_state=42)
        reg.fit(train[feats], train["target_diff"])
        y_reg.extend(test["target_price"].values)
        p_reg.extend(test["modal_price_ffill"].values + reg.predict(test[feats]))

        clf = XGBClassifier(n_estimators=60, max_depth=2, learning_rate=0.05, reg_lambda=5.0, subsample=0.8, eval_metric="mlogloss", random_state=42)
        clf.fit(train[feats], train["target_dir"])
        y_clf.extend(test["target_dir"].values)
        p_clf.extend(clf.predict(test[feats]))

    mae = mean_absolute_error(y_reg, p_reg)
    acc = accuracy_score(y_clf, p_clf)
    print(f"{name} | n={len(y_reg)} | MAE: ₹{mae:6.2f} (ref mean7: ₹301.58) | Clf Acc: {acc:.3f} (ref mean7: 0.438)")