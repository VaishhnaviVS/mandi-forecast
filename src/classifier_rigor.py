from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBClassifier

PRICE_PATH = Path("data/processed/hubli_onion_puna_daily.csv")
WEATHER_PATH = Path("data/raw/hubli_weather_daily.csv")
HORIZON = 7
THRESHOLD = 0.05  # +/- 5% band

prices = pd.read_csv(PRICE_PATH, parse_dates=["date"])
weather = pd.read_csv(WEATHER_PATH, parse_dates=["date"])
df = prices.merge(weather, on="date", how="left").sort_values("date").reset_index(drop=True)

df["obs_count_7"] = df["is_observed"].rolling(window=7, min_periods=1).sum()
df["roll_mean_7_obs"] = df["Modal_Price"].rolling(window=7, min_periods=1).mean()
df["roll_std_7_obs"] = df["Modal_Price"].rolling(window=7, min_periods=2).std()
df["momentum_7"] = df["modal_price_ffill"] - df["modal_price_ffill"].shift(7)
df["momentum_14"] = df["modal_price_ffill"] - df["modal_price_ffill"].shift(14)
df["rain_sum_14"] = df["rain_mm"].rolling(window=14, min_periods=1).sum()

df["target_price"] = df["Modal_Price"].shift(-HORIZON)
df["target_is_obs"] = df["is_observed"].shift(-HORIZON)
df["target_pct"] = (df["target_price"] - df["modal_price_ffill"]) / df["modal_price_ffill"]

# Baseline signal columns (strictly past/current)
df["past_7d_pct"] = (df["modal_price_ffill"] - df["modal_price_ffill"].shift(7)) / df["modal_price_ffill"].shift(7)
df["mean7_implied_pct"] = (df["roll_mean_7_obs"] - df["modal_price_ffill"]) / df["modal_price_ffill"]

def label_dir(pct):
    if pct < -THRESHOLD:
        return 0  # Down
    elif pct > THRESHOLD:
        return 2  # Up
    return 1      # Flat

df["target_dir"] = df["target_pct"].apply(label_dir)

FEATURES = [
    "roll_mean_7_obs",
    "roll_std_7_obs",
    "momentum_7",
    "momentum_14",
    "obs_count_7",
    "rain_sum_14",
]

tscv = TimeSeriesSplit(n_splits=5, gap=HORIZON)

records = []
for fold, (train_idx, test_idx) in enumerate(tscv.split(df), start=1):
    train = df.iloc[train_idx].copy()
    test = df.iloc[test_idx].copy()

    train = train[(train["target_is_obs"] == 1) & train["target_price"].notna()].dropna(subset=FEATURES)
    test = test[(test["target_is_obs"] == 1) & test["target_price"].notna()].dropna(subset=FEATURES)

    maj_class = int(train["target_dir"].mode()[0])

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
    pred_xgb = clf.predict(test[FEATURES])

    for i, (_, row) in enumerate(test.iterrows()):
        records.append({
            "date": row["date"],
            "y": int(row["target_dir"]),
            "majority": maj_class,
            "trend_7d": label_dir(row["past_7d_pct"]),
            "mean7_dir": label_dir(row["mean7_implied_pct"]),
            "xgb": int(pred_xgb[i]),
        })

res = pd.DataFrame(records).sort_values("date").reset_index(drop=True)

print(f"--- Pooled Accuracy Across ALL {len(res)} Predictions (+/-5% Band) ---")
accs = {}
for col, name in [
    ("majority", "Majority class    "),
    ("trend_7d", "7d trend continues"),
    ("mean7_dir", "7d obs-mean dir   "),
    ("xgb", "XGBoost + rain_14 "),
]:
    acc = accuracy_score(res["y"], res[col])
    accs[col] = acc
    print(f"{name}: {acc:.3f}")

# Block bootstrap (14-day calendar chunks) comparing XGBoost vs best baseline
best_base_col = max(["majority", "trend_7d", "mean7_dir"], key=lambda c: accs[c])
res["correct_xgb"] = (res["xgb"] == res["y"]).astype(int)
res["correct_base"] = (res[best_base_col] == res["y"]).astype(int)

# Group into non-overlapping 14-day calendar blocks
res["block"] = ((res["date"] - res["date"].min()).dt.days // 14)
blocks = [grp[["correct_xgb", "correct_base"]].values for _, grp in res.groupby("block")]

rng = np.random.default_rng(42)
diffs = []
for _ in range(1000):
    sampled_idx = rng.integers(0, len(blocks), size=len(blocks))
    sample = np.vstack([blocks[j] for j in sampled_idx])
    diffs.append(sample[:, 0].mean() - sample[:, 1].mean())

low, high = np.percentile(diffs, [2.5, 97.5])
print(f"\n--- Block Bootstrap (1000x, 14-day blocks) ---")
print(f"XGBoost vs. best baseline ({best_base_col}):")
print(f"Point diff: {accs['xgb'] - accs[best_base_col]:+.3f}")
print(f"95% CI:     [{low:+.3f}, {high:+.3f}]")
if low > 0:
    print("Verdict: Statistically positive gain above 0 even after accounting for overlap.")
else:
    print("Verdict: CI includes 0 — gain could still be sampling noise on this 2-year dataset.")