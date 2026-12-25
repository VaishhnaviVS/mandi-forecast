from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBClassifier

PRICE_PATH = Path("data/processed/hubli_onion_puna_daily.csv")
WEATHER_PATH = Path("data/raw/hubli_weather_daily.csv")
HORIZON = 7
THRESHOLD = 0.05  # +/- 5% threshold for Up / Down / Flat

prices = pd.read_csv(PRICE_PATH, parse_dates=["date"])
weather = pd.read_csv(WEATHER_PATH, parse_dates=["date"])
df = prices.merge(weather, on="date", how="left").sort_values("date").reset_index(drop=True)

df["obs_count_7"] = df["is_observed"].rolling(window=7, min_periods=1).sum()
df["roll_mean_7_obs"] = df["Modal_Price"].rolling(window=7, min_periods=1).mean()
df["roll_std_7_obs"] = df["Modal_Price"].rolling(window=7, min_periods=2).std()
df["momentum_7"] = df["modal_price_ffill"] - df["modal_price_ffill"].shift(7)
df["momentum_14"] = df["modal_price_ffill"] - df["modal_price_ffill"].shift(14)
df["rain_sum_14"] = df["rain_mm"].rolling(window=14, min_periods=1).sum()

# Target: 7-day percentage return from latest known price
df["target_price"] = df["Modal_Price"].shift(-HORIZON)
df["target_is_obs"] = df["is_observed"].shift(-HORIZON)
df["target_pct"] = (df["target_price"] - df["modal_price_ffill"]) / df["modal_price_ffill"]

def label_direction(pct):
    if pct < -THRESHOLD:
        return 0  # Down
    elif pct > THRESHOLD:
        return 2  # Up
    return 1      # Flat

df["target_dir"] = df["target_pct"].apply(label_direction)

FEATURES = [
    "roll_mean_7_obs",
    "roll_std_7_obs",
    "momentum_7",
    "momentum_14",
    "obs_count_7",
    "rain_sum_14",
]

tscv = TimeSeriesSplit(n_splits=5, gap=HORIZON)

all_y, all_pred, all_majority = [], [], []
for fold, (train_idx, test_idx) in enumerate(tscv.split(df), start=1):
    train = df.iloc[train_idx].copy()
    test = df.iloc[test_idx].copy()

    train = train[(train["target_is_obs"] == 1) & train["target_price"].notna()].dropna(subset=FEATURES)
    test = test[(test["target_is_obs"] == 1) & test["target_price"].notna()].dropna(subset=FEATURES)

    # Majority-class baseline computed strictly on each training fold
    maj_class = int(train["target_dir"].mode()[0])
    pred_maj = np.full(len(test), maj_class)

    clf = XGBClassifier(
        n_estimators=60,
        max_depth=2,
        learning_rate=0.05,
        reg_lambda=5.0,
        subsample=0.8,
        eval_metric="mlogloss",
        random_state=42,
    )
    clf.fit(train[FEATURES], train["target_dir"])
    pred = clf.predict(test[FEATURES])

    all_y.extend(test["target_dir"].values)
    all_pred.extend(pred)
    all_majority.extend(pred_maj)

    print(
        f"Fold {fold} (n={len(test):2d}) | "
        f"Majority Acc: {accuracy_score(test['target_dir'], pred_maj):.3f} | "
        f"XGB Acc: {accuracy_score(test['target_dir'], pred):.3f}"
    )

print(f"\n--- Pooled Across ALL {len(all_y)} Predictions (+/-5% Band) ---")
print(f"Majority Baseline | Acc: {accuracy_score(all_y, all_majority):.3f} | Macro F1: {f1_score(all_y, all_majority, average='macro'):.3f}")
print(f"XGBoost + rain_14 | Acc: {accuracy_score(all_y, all_pred):.3f} | Macro F1: {f1_score(all_y, all_pred, average='macro'):.3f}")
print("\n--- Classification Report (XGBoost) ---")
print(classification_report(all_y, all_pred, target_names=["Down (>5%)", "Flat (+/-5%)", "Up (>5%)"], zero_division=0))