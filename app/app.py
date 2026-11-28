import os
import json
import time
import joblib
import numpy as np
import pandas as pd

from flask import Flask, request, jsonify
from statsmodels.tsa.arima.model import ARIMA

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(BASE_DIR, "models", "btc_arima_model.pkl")
METRICS_PATH = os.path.join(BASE_DIR, "models", "metrics.json")
DATA_PATH = os.path.join(BASE_DIR, "data", "btc_data.csv")

START_TIME = time.time()
MODEL_VERSION = "1.0"

# Load trained model
model = None

if os.path.exists(MODEL_PATH):
    model = joblib.load(MODEL_PATH)


@app.route("/health", methods=["GET"])
def health():
    return jsonify(
        {
            "status": "ok" if model is not None else "model_not_loaded",
            "uptime_seconds": round(time.time() - START_TIME, 2),
            "model_version": MODEL_VERSION,
        }
    ), (200 if model is not None else 503)

@app.route("/reload", methods=["POST"])
def reload_model():
    global model

    try:
        model_path = os.path.join(
            BASE_DIR, "models", "btc_arima_model.pkl"
        )

        model = joblib.load(model_path)

        return jsonify({
            "status": "success",
            "message": "Model reloaded successfully"
        }), 200

    except Exception as e:
        return jsonify({
            "status": "error",
            "message": str(e)
        }), 500


@app.route("/predict", methods=["POST"])
def predict():
    try:
        payload = request.get_json(silent=True)

        if not isinstance(payload, dict):
            return jsonify({"error": "Valid JSON object required"}), 400

        forecast_days = payload.get("forecast_days", 7)

        if (
            isinstance(forecast_days, bool)
            or not isinstance(forecast_days, int)
            or not 1 <= forecast_days <= 30
        ):
            return (
                jsonify({"error": "forecast_days must be an integer between 1 and 30"}),
                400,
            )

        historical_data = payload.get("historical_data")

        if historical_data is not None:
            if not isinstance(historical_data, list) or len(historical_data) < 100:
                return (
                    jsonify(
                        {
                            "error": "historical_data must be a list with at least 100 values"
                        }
                    ),
                    400,
                )

            try:
                values = np.array(historical_data, dtype=float)
            except (ValueError, TypeError):
                return (
                    jsonify({"error": "historical_data must contain numeric values"}),
                    400,
                )

            if not np.isfinite(values).all() or (values <= 0).any():
                return (
                    jsonify(
                        {"error": "Historical prices must be positive finite numbers"}
                    ),
                    400,
                )

            prediction_model = ARIMA(values, order=(5, 1, 0)).fit()

            forecast = prediction_model.forecast(steps=forecast_days)
            last_date = pd.Timestamp.now().normalize()

        else:
            if model is None:
                return jsonify({"error": "Model is not loaded"}), 503

            forecast = model.forecast(steps=forecast_days)

            data = pd.read_csv(DATA_PATH, index_col=0, parse_dates=True)
            last_date = pd.to_datetime(data.index[-1])

        future_dates = pd.date_range(
            start=last_date + pd.Timedelta(days=1), periods=forecast_days, freq="D"
        )

        predictions = []

        for date, price in zip(future_dates, forecast):
            predictions.append(
                {
                    "date": date.strftime("%Y-%m-%d"),
                    "predicted_close": round(float(price), 2),
                }
            )

        return (
            jsonify({"forecast_days": forecast_days, "predictions": predictions}),
            200,
        )

    except Exception:
        app.logger.exception("Prediction failed")
        return jsonify({"error": "Internal prediction error"}), 500


@app.route("/metrics", methods=["GET"])
def metrics():
    try:
        if not os.path.exists(METRICS_PATH):
            return jsonify({"error": "Metrics file not found"}), 404

        with open(METRICS_PATH, "r") as file:
            model_metrics = json.load(file)

        return jsonify(model_metrics), 200

    except Exception:
        app.logger.exception("Metrics retrieval failed")
        return jsonify({"error": "Unable to retrieve metrics"}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
