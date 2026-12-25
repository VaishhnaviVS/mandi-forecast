from pathlib import Path
import pandas as pd
import requests

PRICE_PATH = Path("data/processed/hubli_onion_puna_daily.csv")
WEATHER_PATH = Path("data/raw/hubli_weather_daily.csv")
API_URL = "http://127.0.0.1:8000/predict"

prices = pd.read_csv(PRICE_PATH, parse_dates=["date"])
weather = pd.read_csv(WEATHER_PATH, parse_dates=["date"])
df = prices.merge(weather, on="date", how="left").sort_values("date").reset_index(drop=True)

# Same feature logic as train_final.py
last_obs_date = df["date"].where(df["is_observed"] == 1).ffill()
df["days_since_last_obs"] = (df["date"] - last_obs_date).dt.days
df["obs_count_7"] = df["is_observed"].rolling(window=7, min_periods=1).sum()
df["roll_mean_7_obs"] = df["Modal_Price"].rolling(window=7, min_periods=1).mean()
df["roll_std_7_obs"] = df["Modal_Price"].rolling(window=7, min_periods=2).std()
df["momentum_7"] = df["modal_price_ffill"] - df["modal_price_ffill"].shift(7)
df["momentum_14"] = df["modal_price_ffill"] - df["modal_price_ffill"].shift(14)
df["rain_sum_14"] = df["rain_mm"].rolling(window=14, min_periods=1).sum()
df["actual_7d_later"] = df["Modal_Price"].shift(-7)

# Pick 5 recent rows that have valid features AND a real observed price 7 days later
valid = df.dropna(subset=[
    "roll_mean_7_obs", "roll_std_7_obs", "momentum_7", "momentum_14",
    "rain_sum_14", "actual_7d_later"
]).tail(5)

for _, row in valid.iterrows():
    payload = {
        "latest_known_price": float(row["modal_price_ffill"]),
        "roll_mean_7_obs": float(row["roll_mean_7_obs"]),
        "roll_std_7_obs": float(row["roll_std_7_obs"]),
        "momentum_7": float(row["momentum_7"]),
        "momentum_14": float(row["momentum_14"]),
        "days_since_last_obs": int(row["days_since_last_obs"]),
        "obs_count_7": int(row["obs_count_7"]),
        "rain_sum_14": float(row["rain_sum_14"]),
    }
    res = requests.post(API_URL, json=payload).json()
    actual = float(row["actual_7d_later"])
    err = res["predicted_price_rs"] - actual
    print(
        f"Date: {row['date'].date()} | "
        f"Now: ₹{payload['latest_known_price']:.0f} | "
        f"Pred Change: ₹{res['predicted_change_rs']:+.2f} | "
        f"Pred 7d: ₹{res['predicted_price_rs']:.0f} | "
        f"Actual 7d: ₹{actual:.0f} | "
        f"Error: ₹{err:+.0f}"
    )