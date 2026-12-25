from pathlib import Path
import pandas as pd
import requests

OUT_PATH = Path("data/raw/hubli_weather_daily.csv")
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

# Hubli (Amaragol) coordinates & exact dataset date range
url = "https://archive-api.open-meteo.com/v1/archive"
params = {
    "latitude": 15.3647,
    "longitude": 75.1240,
    "start_date": "2023-06-06",
    "end_date": "2025-06-11",
    "daily": ["temperature_2m_max", "temperature_2m_min", "precipitation_sum"],
    "timezone": "Asia/Kolkata",
}

print("Fetching Hubli daily weather from Open-Meteo...")
resp = requests.get(url, params=params, timeout=30)
resp.raise_for_status()
data = resp.json()["daily"]

weather_df = pd.DataFrame({
    "date": pd.to_datetime(data["time"]),
    "temp_max": data["temperature_2m_max"],
    "temp_min": data["temperature_2m_min"],
    "rain_mm": data["precipitation_sum"],
})

weather_df.to_csv(OUT_PATH, index=False)
print(f"Saved {len(weather_df)} days to {OUT_PATH}")
print(weather_df.head(5).to_string(index=False))