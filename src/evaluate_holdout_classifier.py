import glob
from pathlib import Path
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, classification_report
from xgboost import XGBClassifier

PRICE_PATH = Path("data/processed/hubli_onion_puna_daily.csv")
HORIZON = 7
THRESHOLD = 0.05  # +/- 5% band

def label_dir(pct):
    if pct < -THRESHOLD:
        return 0  # Down
    elif pct > THRESHOLD:
        return 2  # Up
    return 1      # Flat

def add_features(df):
    df = df.sort_values("date").reset_index(drop=True)
    df["is_observed"] = df["Modal_Price"].notna().astype(int)
    df["modal_price_ffill"] = df["Modal_Price"].ffill()
    df["obs_count_7"] = df["is_observed"].rolling(7, min_periods=1).sum()
    df["roll_mean_7_obs"] = df["Modal_Price"].rolling(7, min_periods=1).mean()
    df["roll_std_7_obs"] = df["Modal_Price"].rolling(7, min_periods=2).std()
    df["momentum_7"] = df["modal_price_ffill"] - df["modal_price_ffill"].shift(7)
    df["momentum_14"] = df["modal_price_ffill"] - df["modal_price_ffill"].shift(14)
    df["past_7d_pct"] = (df["modal_price_ffill"] - df["modal_price_ffill"].shift(7)) / df["modal_price_ffill"].shift(7)
    df["mean7_implied_pct"] = (df["roll_mean_7_obs"] - df["modal_price_ffill"]) / df["modal_price_ffill"]
    df["target_price"] = df["Modal_Price"].shift(-HORIZON)
    df["target_is_obs"] = df["is_observed"].shift(-HORIZON)
    df["target_pct"] = (df["target_price"] - df["modal_price_ffill"]) / df["modal_price_ffill"]
    df["target_dir"] = df["target_pct"].apply(label_dir)
    return df

FEATS = ["roll_mean_7_obs", "roll_std_7_obs", "momentum_7", "momentum_14", "obs_count_7"]

# 1. Train frozen classifier on pre-June-2025 data
train_df = add_features(pd.read_csv(PRICE_PATH, parse_dates=["date"]))
valid_train = train_df[(train_df["target_is_obs"] == 1) & train_df["target_price"].notna()].dropna(subset=FEATS)
maj_class = int(valid_train["target_dir"].mode()[0])

clf = XGBClassifier(
    n_estimators=60, max_depth=2, learning_rate=0.05, reg_lambda=5.0,
    subsample=0.8, eval_metric="mlogloss", random_state=42
)
clf.fit(valid_train[FEATS], valid_train["target_dir"])

# 2. Load Agmarknet 2.0 holdout CSVs (APMC Hubballi -> Puna)
records = []
for f in sorted(glob.glob("data/raw/Date_wise_Prices_for_Specified_Commodity_*.csv")):
    current_market = None
    with open(f, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith("Market Name"):
                current_market = line.split(":", 1)[1].strip()
                continue
            if line.startswith(("Date Wise", "Commodity", "Arrival Date")):
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 6 or current_market is None:
                continue
            records.append({
                "market": current_market,
                "date": pd.to_datetime(parts[0], format="%d/%m/%Y", errors="coerce"),
                "variety": parts[2],
                "Modal_Price": pd.to_numeric(parts[5], errors="coerce"),
            })

h_raw = pd.DataFrame(records).dropna(subset=["date", "Modal_Price"])
hubli_h = (
    h_raw[h_raw["market"].str.contains("hubballi|hubli", case=False) & h_raw["variety"].str.contains("puna", case=False)]
    .groupby("date")["Modal_Price"].median().reset_index()
)

grid = pd.DataFrame({"date": pd.date_range(hubli_h["date"].min(), hubli_h["date"].max(), freq="D")})
h_full = add_features(grid.merge(hubli_h, on="date", how="left"))
eval_h = h_full[(h_full["target_is_obs"] == 1) & h_full["target_price"].notna()].dropna(subset=FEATS).copy()

y = eval_h["target_dir"].values
preds = {
    "Majority class    ": [maj_class] * len(eval_h),
    "7d trend continues": eval_h["past_7d_pct"].apply(label_dir).values,
    "7d obs-mean dir   ": eval_h["mean7_implied_pct"].apply(label_dir).values,
    "Frozen XGBoost    ": clf.predict(eval_h[FEATS]),
}

print(f"--- Untouched Holdout Classifier Evaluation (n={len(eval_h)}, +/-5% band) ---")
for name, p in preds.items():
    print(f"{name} | Acc: {accuracy_score(y, p):.3f} | Macro F1: {f1_score(y, p, average='macro'):.3f}")

print("\n--- Classification Report (Frozen XGBoost) ---")
print(classification_report(y, preds["Frozen XGBoost    "], labels=[0, 1, 2],
                            target_names=["Down (>5%)", "Flat (+/-5%)", "Up (>5%)"], zero_division=0))