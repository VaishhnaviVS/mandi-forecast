from pathlib import Path
import pandas as pd
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from xgboost import XGBRegressor

from src.db import get_conn, init_db, MARKET, VARIETY

MODEL_PATH = Path("models/hubli_onion_puna_xgb.json")

app = FastAPI(
    title="Mandi Price Forecast API",
    description="7-calendar-day modal price forecasting for Hubli Amaragol APMC (Onion - Puna). Primary forecast: 7-day observed rolling mean baseline.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

FEATURES = [
    "roll_mean_7_obs",
    "roll_std_7_obs",
    "momentum_7",
    "momentum_14",
    "obs_count_7",
    "rain_sum_14",
]

model = XGBRegressor()
if MODEL_PATH.exists():
    model.load_model(MODEL_PATH)
    HAS_MODEL = True
else:
    HAS_MODEL = False


def load_series_df() -> pd.DataFrame:
    init_db()
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT date, modal_price, is_observed
            FROM prices
            WHERE market = ? AND variety = ?
            ORDER BY date ASC
            """,
            (MARKET, VARIETY),
        ).fetchall()

    df = pd.DataFrame([dict(r) for r in rows])
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"])
    df["roll_mean_7_obs"] = df["modal_price"].rolling(7, min_periods=1).mean()
    return df


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/history")
def get_history(limit: int = Query(120, ge=7, le=1000)):
    df = load_series_df()
    if df.empty:
        return {"market": MARKET, "variety": VARIETY, "count": 0, "data": []}

    tail = df.tail(limit)
    data = [
        {
            "date": row["date"].strftime("%Y-%m-%d"),
            "modal_price": None if pd.isna(row["modal_price"]) else round(float(row["modal_price"]), 2),
            "is_observed": int(row["is_observed"]),
            "roll_mean_7_obs": None if pd.isna(row["roll_mean_7_obs"]) else round(float(row["roll_mean_7_obs"]), 2),
        }
        for _, row in tail.iterrows()
    ]
    return {"market": MARKET, "variety": VARIETY, "count": len(data), "data": data}


@app.get("/forecast/latest")
def forecast_latest():
    df = load_series_df()
    if df.empty:
        return {"error": "No price data found in SQLite. Run python src/db.py first."}

    latest_date = df["date"].iloc[-1]
    obs_df = df[df["is_observed"] == 1]
    last_obs_date = obs_df["date"].iloc[-1]
    last_obs_price = float(obs_df["modal_price"].iloc[-1])
    days_since_last_obs = int((latest_date - last_obs_date).days)
    roll_mean_7 = float(df["roll_mean_7_obs"].iloc[-1])

    return {
        "market": MARKET,
        "variety": VARIETY,
        "model_used": "7d_obs_mean_baseline",
        "latest_grid_date": latest_date.strftime("%Y-%m-%d"),
        "last_observed_date": last_obs_date.strftime("%Y-%m-%d"),
        "last_observed_price_rs": round(last_obs_price, 2),
        "predicted_price_rs": round(roll_mean_7, 2),
        "predicted_change_rs": round(roll_mean_7 - last_obs_price, 2),
        "days_since_last_obs": days_since_last_obs,
        "stale_data_warning": days_since_last_obs > 3,
    }


class ForecastRequest(BaseModel):
    latest_known_price: float = Field(..., example=1200.0)
    roll_mean_7_obs: float = Field(..., example=1185.0)
    roll_std_7_obs: float = Field(..., example=45.0)
    momentum_7: float = Field(..., example=50.0)
    momentum_14: float = Field(..., example=-20.0)
    obs_count_7: float = Field(..., example=5.0)
    rain_sum_14: float = Field(..., example=12.4)
    days_since_last_obs: int = Field(0, example=1)


@app.post("/predict")
def predict(req: ForecastRequest):
    primary_price = round(req.roll_mean_7_obs, 2)
    primary_change = round(primary_price - req.latest_known_price, 2)

    response = {
        "model_used": "7d_obs_mean_baseline",
        "predicted_price_rs": primary_price,
        "predicted_change_rs": primary_change,
        "stale_data_warning": req.days_since_last_obs > 3,
        "days_since_last_obs": req.days_since_last_obs,
    }

    if HAS_MODEL:
        row = pd.DataFrame([{f: getattr(req, f) for f in FEATURES}])
        xgb_diff = float(model.predict(row)[0])
        response["experimental_xgb_change_rs"] = round(xgb_diff, 2)
        response["experimental_xgb_price_rs"] = round(req.latest_known_price + xgb_diff, 2)

    return response