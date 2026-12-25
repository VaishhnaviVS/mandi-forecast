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

prices = pd.read_csv(PRICE_PATH, parse_dates=["date"])
weather = pd.read_csv(WEATHER_PATH, parse_dates=["date"])
df = prices.merge(weather, on="date", how="left").sort_values("date").reset_index(drop=True)

raw = pd.read_csv(RAW_PATH)
raw["date"] = pd.to_datetime(raw["Price Date"], format="mixed", dayfirst=True)
ka_onion = raw[
    raw["STATE"].astype(str).str.contains("karnataka", case=False, na=False)
    & raw["Commodity"].astype(str).str.contains("onion", case=False, na=False)
].copy()

blr_raw = (
    ka_onion[ka_onion["Market Name"].str.contains("bangalore", case=False, na=False)]
    .groupby("date")["Modal_Price"]
    .median()
    .reset_index()
    .rename(columns={"Modal_Price": "blr_modal"})
)

df = df.merge(blr_raw, on="date", how="left")
df["blr_modal_ffill"] = df["blr_modal"].ffill()

# Core 6 + Bangalore arbitrage (2 new features)
df["obs_count_7"] = df["is_observed"].rolling(window=7, min_periods=1).sum()
df["roll_mean_7_obs"] = df["Modal_Price"].rolling(window=7, min_periods=1).mean()
df["roll_std_7_obs"] = df["Modal_Price"].rolling(window=7, min_periods=2).std()
df["momentum_7"] = df["modal_price_ffill"] - df["modal_price_ffill"].shift(7)
df["momentum_14"] = df["modal_price_ffill"] - df["modal_price_ffill"].shift(14)
df["rain_sum_14"] = df["rain_mm"].rolling(window=14, min_periods=1).sum()
df["blr_spread_hubli"] = df["blr_modal_ffill"] - df["modal_price_ffill"]
df["blr_momentum_7"] = df["blr_modal_ffill"] - df["blr_modal_ffill"].shift(7)

df["target_price"] = df["Modal_Price"].shift(-HORIZON)
df["target_is_obs"] = df["is_observed"].shift(-HORIZON)
df["target_diff"] = df["target_price"] - df["modal_price_ffill"]
df["target_pct"] = df["target_diff"] / df["modal_price_ffill"]
df["mean7_implied_pct"] = (df["roll_mean_7_obs"] - df["modal_price_ffill"]) / df["modal_price_ffill"]

def label_dir(pct):
    if pct < -THRESHOLD:
        return 0
    elif pct > THRESHOLD:
        return 2
    return 1

df["target_dir"] = df["target_pct"].apply(label_dir)

FEATS = [
    "roll_mean_7_obs", "roll_std_7_obs", "momentum_7", "momentum_14",
    "obs_count_7", "rain_sum_14", "blr_spread_hubli", "blr_momentum_7",
]

tscv = TimeSeriesSplit(n_splits=5, gap=HORIZON)
rows = []

for fold, (train_idx, test_idx) in enumerate(tscv.split(df), start=1):
    train = df.iloc[train_idx].copy()
    test = df.iloc[test_idx].copy()
    train = train[(train["target_is_obs"] == 1) & train["target_price"].notna()].dropna(subset=FEATS)
    test = test[(test["target_is_obs"] == 1) & test["target_price"].notna()].dropna(subset=FEATS)

    reg = XGBRegressor(n_estimators=60, max_depth=2, learning_rate=0.05, reg_lambda=5.0, subsample=0.8, random_state=42)
    reg.fit(train[FEATS], train["target_diff"])
    pred_reg = test["modal_price_ffill"].values + reg.predict(test[FEATS])

    clf = XGBClassifier(n_estimators=60, max_depth=2, learning_rate=0.05, reg_lambda=5.0, subsample=0.8, eval_metric="mlogloss", random_state=42)
    clf.fit(train[FEATS], train["target_dir"])
    pred_clf = clf.predict(test[FEATS])

    for i, (_, r) in enumerate(test.iterrows()):
        y_p = float(r["target_price"])
        rows.append({
            "fold": fold,
            "date": r["date"],
            "abs_err_xgb": abs(pred_reg[i] - y_p),
            "abs_err_m7": abs(float(r["roll_mean_7_obs"]) - y_p),
            "corr_xgb": int(pred_clf[i] == int(r["target_dir"])),
            "corr_m7": int(label_dir(r["mean7_implied_pct"]) == int(r["target_dir"])),
        })

res = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)

print("--- Fold-by-Fold: XGB+BLR vs 7d Obs Mean ---")
for f, grp in res.groupby("fold"):
    print(
        f"Fold {f} (n={len(grp):2d}) | "
        f"MAE XGB: ₹{grp['abs_err_xgb'].mean():6.2f} vs M7: ₹{grp['abs_err_m7'].mean():6.2f} | "
        f"Acc XGB: {grp['corr_xgb'].mean():.3f} vs M7: {grp['corr_m7'].mean():.3f}"
    )

# 14-day block bootstrap (1000x)
res["block"] = ((res["date"] - res["date"].min()).dt.days // 14)
blocks = [g[["abs_err_xgb", "abs_err_m7", "corr_xgb", "corr_m7"]].values for _, g in res.groupby("block")]

rng = np.random.default_rng(42)
mae_diffs, acc_diffs = [], []
for _ in range(1000):
    idx = rng.integers(0, len(blocks), size=len(blocks))
    s = np.vstack([blocks[j] for j in idx])
    mae_diffs.append(s[:, 0].mean() - s[:, 1].mean())  # negative = XGB better
    acc_diffs.append(s[:, 2].mean() - s[:, 3].mean())  # positive = XGB better

m_lo, m_hi = np.percentile(mae_diffs, [2.5, 97.5])
a_lo, a_hi = np.percentile(acc_diffs, [2.5, 97.5])

print(f"\n--- 14-Day Block Bootstrap (1000x, n={len(res)}) ---")
print(f"MAE diff (XGB - Mean7): {res['abs_err_xgb'].mean() - res['abs_err_m7'].mean():+.2f} | 95% CI: [{m_lo:+.2f}, {m_hi:+.2f}]")
print(f"Acc diff (XGB - Mean7): {res['corr_xgb'].mean() - res['corr_m7'].mean():+.3f} | 95% CI: [{a_lo:+.3f}, {a_hi:+.3f}]")