import glob
from pathlib import Path
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from xgboost import XGBRegressor

PRICE_PATH = Path("data/processed/hubli_onion_puna_daily.csv")
RAW_KAGGLE_PATH = Path("data/raw/Agriculture_price_dataset.csv")
HORIZON = 7

# 1. Load Agmarknet 2.0 holdout CSVs (Hubballi Puna + Bengaluru)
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
blr_h = (
    h_raw[h_raw["market"].str.contains("bengaluru|bangalore", case=False)]
    .groupby("date")["Modal_Price"].median().reset_index().rename(columns={"Modal_Price": "blr_modal"})
)

# 2. Train frozen XGBoost + BLR strictly on pre-June-2025 Kaggle data
train_df = pd.read_csv(PRICE_PATH, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
k_raw = pd.read_csv(RAW_KAGGLE_PATH)
k_raw["date"] = pd.to_datetime(k_raw["Price Date"], format="mixed", dayfirst=True)
blr_train = (
    k_raw[k_raw["STATE"].str.contains("karnataka", case=False, na=False)
          & k_raw["Commodity"].str.contains("onion", case=False, na=False)
          & k_raw["Market Name"].str.contains("bangalore", case=False, na=False)]
    .groupby("date")["Modal_Price"].median().reset_index().rename(columns={"Modal_Price": "blr_modal"})
)

def add_features(df):
    df = df.sort_values("date").reset_index(drop=True)
    df["is_observed"] = df["Modal_Price"].notna().astype(int)
    df["modal_price_ffill"] = df["Modal_Price"].ffill()
    df["blr_modal_ffill"] = df["blr_modal"].ffill()
    df["obs_count_7"] = df["is_observed"].rolling(7, min_periods=1).sum()
    df["roll_mean_7_obs"] = df["Modal_Price"].rolling(7, min_periods=1).mean()
    df["roll_std_7_obs"] = df["Modal_Price"].rolling(7, min_periods=2).std()
    df["momentum_7"] = df["modal_price_ffill"] - df["modal_price_ffill"].shift(7)
    df["momentum_14"] = df["modal_price_ffill"] - df["modal_price_ffill"].shift(14)
    df["blr_spread_hubli"] = df["blr_modal_ffill"] - df["modal_price_ffill"]
    df["blr_momentum_7"] = df["blr_modal_ffill"] - df["blr_modal_ffill"].shift(7)
    df["target_price"] = df["Modal_Price"].shift(-HORIZON)
    df["target_is_obs"] = df["is_observed"].shift(-HORIZON)
    df["target_diff"] = df["target_price"] - df["modal_price_ffill"]
    return df

FEATS = ["roll_mean_7_obs", "roll_std_7_obs", "momentum_7", "momentum_14", "obs_count_7", "blr_spread_hubli", "blr_momentum_7"]

train_full = add_features(train_df.merge(blr_train, on="date", how="left"))
valid_train = train_full[(train_full["target_is_obs"] == 1) & train_full["target_price"].notna()].dropna(subset=FEATS)

model = XGBRegressor(n_estimators=60, max_depth=2, learning_rate=0.05, reg_lambda=5.0, subsample=0.8, random_state=42)
model.fit(valid_train[FEATS], valid_train["target_diff"])

# 3. Score ONCE on untouched holdout
grid = pd.DataFrame({"date": pd.date_range(hubli_h["date"].min(), hubli_h["date"].max(), freq="D")})
h_full = add_features(grid.merge(hubli_h, on="date", how="left").merge(blr_h, on="date", how="left"))
eval_h = h_full[(h_full["target_is_obs"] == 1) & h_full["target_price"].notna()].dropna(subset=FEATS)

y = eval_h["target_price"].values
p_naive = eval_h["modal_price_ffill"].values
p_m7 = eval_h["roll_mean_7_obs"].values
p_xgb = eval_h["modal_price_ffill"].values + model.predict(eval_h[FEATS])

print(f"--- Untouched Holdout with Bengaluru Arbitrage (n={len(eval_h)}) ---")
for name, p in [("Naive (last price)", p_naive), ("7-day obs mean    ", p_m7), ("XGB + BLR (frozen)", p_xgb)]:
    print(f"{name} | MAE: ₹{mean_absolute_error(y, p):6.2f} | RMSE: ₹{root_mean_squared_error(y, p):6.2f}")