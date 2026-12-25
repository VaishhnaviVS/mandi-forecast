from pathlib import Path
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field
from xgboost import XGBRegressor

MODEL_PATH = Path("models/hubli_onion_puna_xgb.json")

app = FastAPI(
    title="Mandi Price Forecast API",
    description="7-calendar-day modal price forecasting for Hubli Amaragol APMC (Onion - Puna). Primary forecast: 7-day observed rolling mean baseline.",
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
    # Primary production forecast: 7-day observed rolling mean baseline
    primary_price = round(req.roll_mean_7_obs, 2)
    primary_change = round(primary_price - req.latest_known_price, 2)

    response = {
        "model_used": "7d_obs_mean_baseline",
        "predicted_price_rs": primary_price,
        "predicted_change_rs": primary_change,
        "stale_data_warning": req.days_since_last_obs > 3,
        "days_since_last_obs": req.days_since_last_obs,
    }

    # Optional experimental comparison (kept for transparency, not promoted)
    if HAS_MODEL:
        row = pd.DataFrame([{f: getattr(req, f) for f in FEATURES}])
        xgb_diff = float(model.predict(row)[0])
        response["experimental_xgb_change_rs"] = round(xgb_diff, 2)
        response["experimental_xgb_price_rs"] = round(req.latest_known_price + xgb_diff, 2)

    return response