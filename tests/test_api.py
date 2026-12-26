from fastapi.testclient import TestClient
from src.app import app

client = TestClient(app)


def test_health():
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok"}


def test_history():
    res = client.get("/history?limit=30")
    assert res.status_code == 200
    body = res.json()
    assert "data" in body
    assert len(body["data"]) <= 30
    if body["data"]:
        row = body["data"][0]
        assert {"date", "modal_price", "is_observed", "roll_mean_7_obs"}.issubset(row.keys())


def test_forecast_latest():
    res = client.get("/forecast/latest")
    assert res.status_code == 200
    body = res.json()
    assert body["model_used"] == "7d_obs_mean_baseline"
    assert "predicted_price_rs" in body
    assert "stale_data_warning" in body