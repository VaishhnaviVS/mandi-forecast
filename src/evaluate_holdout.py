import glob
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from xgboost import XGBRegressor

PRICE_PATH = Path("data/processed/hubli_onion_puna_daily.csv")
WEATHER_PATH = Path("data/raw/hubli_weather_daily.csv")
RAW_KAGGLE_PATH = Path("data/raw/Agriculture_price_dataset.csv")
HORIZON = 7

# ---------------------------------------------------------
# 1. Parse Agmarknet 2.0 holdout CSV(s) (handles title rows & market sections)
# ---------------------------------------------------------
def parse_agmarknet_csvs(pattern="data/raw/Date_wise_Prices_for_Specified_Commodity_*.csv"):
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No Agmarknet holdout CSVs found matching {pattern}")

    records = []
    for f in files:
        current_market = None
        with open(f, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                if line.startswith("Market Name"):
                    # e.g. "Market Name : APMC Hubballi"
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
                    "arrivals_mt": pd.to_numeric(parts[1], errors="coerce"),
                    "variety": parts[2],
                    "min_price": pd.to_numeric(parts[3], errors="coerce"),
                    "max_price": pd.to_numeric(parts[4], errors="coerce"),
                    "Modal_Price": pd.to_numeric(parts[5], errors="coerce"),
                })

    out = pd.DataFrame(records).dropna(subset=["date", "Modal_Price"])
    return out, files

holdout_raw, files = parse_agmarknet_csvs()
print(f"Loaded {len(files)} holdout file(s), {len(holdout_raw)} total rows.")
print("Markets found:", sorted(holdout_raw["market"].unique())[:10])

hubli_holdout = (
    holdout_raw[
        holdout_raw["market"].str.contains("hubballi|hubli", case=False, na=False)
        & holdout_raw["variety"].str.contains("puna", case=False, na=False)
    ]
    .groupby("date")[["Modal_Price", "arrivals_mt"]]
    .median()
    .reset_index()
    .sort_values("date")
)
print(f"APMC Hubballi (Puna) holdout rows: {len(hubli_holdout)} | {hubli_holdout['date'].min().date()} -> {hubli_holdout['date'].max().date()}")

# Quick check: does Arrivals (Metric Tonnes) correlate with 7-day future price change?
if len(hubli_holdout) > 10:
    h_chk = hubli_holdout.copy()
    h_chk["future_7d_change"] = h_chk["Modal_Price"].shift(-7) - h_chk["Modal_Price"]
    corr = h_chk[["arrivals_mt", "future_7d_change"]].corr().iloc[0, 1]
    print(f"Raw correlation (Arrivals MT vs 7-day future price change): {corr:+.3f}")

# ---------------------------------------------------------
# 2. Freeze & train XGBoost strictly on pre-June-2025 training data
# ---------------------------------------------------------
train_df = pd.read_csv(PRICE_PATH, parse_dates=["date"])
weather_df = pd.read_csv(WEATHER_PATH, parse_dates=["date"])
train_df = train_df.merge(weather_df, on="date", how="left").sort_values("date").reset_index(drop=True)

train_df["obs_count_7"] = train_df["is_observed"].rolling(7, min_periods=1).sum()
train_df["roll_mean_7_obs"] = train_df["Modal_Price"].rolling(7, min_periods=1).mean()
train_df["roll_std_7_obs"] = train_df["Modal_Price"].rolling(7, min_periods=2).std()
train_df["momentum_7"] = train_df["modal_price_ffill"] - train_df["modal_price_ffill"].shift(7)
train_df["momentum_14"] = train_df["modal_price_ffill"] - train_df["modal_price_ffill"].shift(14)
train_df["rain_sum_14"] = train_df["rain_mm"].rolling(14, min_periods=1).sum()
train_df["target_price"] = train_df["Modal_Price"].shift(-HORIZON)
train_df["target_is_obs"] = train_df["is_observed"].shift(-HORIZON)
train_df["target_diff"] = train_df["target_price"] - train_df["modal_price_ffill"]

FEATURES = ["roll_mean_7_obs", "roll_std_7_obs", "momentum_7", "momentum_14", "obs_count_7"]

valid_train = train_df[(train_df["target_is_obs"] == 1) & train_df["target_price"].notna()].dropna(subset=FEATURES)
model = XGBRegressor(
    n_estimators=60, max_depth=2, learning_rate=0.05, reg_lambda=5.0, subsample=0.8, random_state=42
)
model.fit(valid_train[FEATURES], valid_train["target_diff"])

# ---------------------------------------------------------
# 3. Build continuous calendar grid for Holdout & score ONCE
# ---------------------------------------------------------
full_dates = pd.DataFrame({"date": pd.date_range(hubli_holdout["date"].min(), hubli_holdout["date"].max(), freq="D")})
h = full_dates.merge(hubli_holdout, on="date", how="left")
h["is_observed"] = h["Modal_Price"].notna().astype(int)
h["modal_price_ffill"] = h["Modal_Price"].ffill()
h["obs_count_7"] = h["is_observed"].rolling(7, min_periods=1).sum()
h["roll_mean_7_obs"] = h["Modal_Price"].rolling(7, min_periods=1).mean()
h["roll_std_7_obs"] = h["Modal_Price"].rolling(7, min_periods=2).std()
h["momentum_7"] = h["modal_price_ffill"] - h["modal_price_ffill"].shift(7)
h["momentum_14"] = h["modal_price_ffill"] - h["modal_price_ffill"].shift(14)
h["target_price"] = h["Modal_Price"].shift(-HORIZON)
h["target_is_obs"] = h["is_observed"].shift(-HORIZON)

eval_h = h[(h["target_is_obs"] == 1) & h["target_price"].notna()].dropna(subset=FEATURES).copy()
print(f"\n--- Untouched Post-June-2025 Holdout Evaluation (n={len(eval_h)} rows) ---")
if len(eval_h) == 0:
    print("Need at least 21+ days of holdout data (14 days for momentum_14 + 7-day horizon). Download 1-2 more months!")
else:
    y_true = eval_h["target_price"].values
    pred_naive = eval_h["modal_price_ffill"].values
    pred_mean7 = eval_h["roll_mean_7_obs"].values
    pred_xgb = eval_h["modal_price_ffill"].values + model.predict(eval_h[FEATURES])

    for name, preds in [
        ("Naive (last price)", pred_naive),
        ("7-day obs mean    ", pred_mean7),
        ("Frozen XGBoost    ", pred_xgb),
    ]:
        print(f"{name} | MAE: ₹{mean_absolute_error(y_true, preds):6.2f} | RMSE: ₹{root_mean_squared_error(y_true, preds):6.2f}")