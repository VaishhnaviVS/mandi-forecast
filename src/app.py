from pathlib import Path
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field
from xgboost import XGBRegressor

MODEL_PATH = Path("models/hubli_onion_puna_xgb.json")
app = FastAPI(
    title="Hubli Onion (Puna) Price Forecasting API",
    description="7-calendar-day modal price forecasting for Hubli Amaragol APMC using XGBoost + 14-day rainfall.",
    version="1.0.0",
)

FEATURES = [
    "roll_mean_7_obs",
    "roll_std_7_obs",
    "momentum_7",
    "momentum_14",
    "days_since_last_obs",
    "obs_count_7",
    "rain_sum_14",
]

model = XGBRegressor()
model.load_model(MODEL_PATH)


class ForecastRequest(BaseModel):
    latest_known_price: float = Field(..., example=1200.0)
    roll_mean_7_obs: float = Field(..., example=1185.0)
    roll_std_7_obs: float = Field(..., example=85.5)
    momentum_7: float = Field(..., example=50.0)
    momentum_14: float = Field(..., example=100.0)
    days_since_last_obs: int = Field(0, example=0)
    obs_count_7: int = Field(6, example=6)
    rain_sum_14: float = Field(..., example=12.4)


@app.get("/health")
def health_check():
    return {"status": "ok", "model_loaded": MODEL_PATH.exists()}


@app.post("/predict")
def predict(req: ForecastRequest):
    row = pd.DataFrame([{k: getattr(req, k) for k in FEATURES}])
    pred_diff = float(model.predict(row)[0])
    pred_price = round(req.latest_known_price + pred_diff, 2)

    warning = None
    if req.days_since_last_obs > 3:
        warning = f"Latest price is {req.days_since_last_obs} days old; forecast accuracy degrades on stale data."

    return {
        "horizon_calendar_days": 7,
        "latest_known_price_rs": req.latest_known_price,
        "predicted_change_rs": round(pred_diff, 2),
        "predicted_price_rs": pred_price,
        "freshness_warning": warning,
    }