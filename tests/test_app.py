
import sys
import os

sys.path.insert(
    0,
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

from app.app import app


def test_health_endpoint():
    client = app.test_client()
    response = client.get("/health")

    assert response.status_code == 200


def test_metrics_endpoint():
    client = app.test_client()
    response = client.get("/metrics")

    assert response.status_code == 200


def test_prediction_endpoint():
    client = app.test_client()

    response = client.post(
        "/predict",
        json={"forecast_days": 7}
    )

    assert response.status_code == 200

    data = response.get_json()

    assert len(data["predictions"]) == 7


def test_invalid_forecast_days():
    client = app.test_client()

    response = client.post(
        "/predict",
        json={"forecast_days": 100}
    )

    assert response.status_code == 400


def test_empty_json():
    client = app.test_client()

    response = client.post(
        "/predict",
        json={}
    )

    assert response.status_code == 200
