
import os
import json
import joblib
import pandas as pd

from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_FILE = os.path.join(BASE_DIR, "data", "btc_data.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(MODEL_DIR, exist_ok=True)

# Load Bitcoin data
data = pd.read_csv(DATA_FILE, index_col=0, parse_dates=True)

prices = data["Close"].dropna().astype(float)

if len(prices) < 100:
    raise ValueError("Not enough historical data to train model.")

print("Training Bitcoin forecasting model...")

# Keep last 7 days for testing
train_data = prices.iloc[:-7]
test_data = prices.iloc[-7:]

# Train evaluation model
evaluation_model = ARIMA(
    train_data,
    order=(5, 1, 0)
).fit()

# Predict last 7 days
test_predictions = evaluation_model.forecast(steps=7)

# Calculate metrics
mae = mean_absolute_error(test_data, test_predictions)

rmse = np.sqrt(
    mean_squared_error(test_data, test_predictions)
)

mape = np.mean(
    np.abs((test_data.values - test_predictions.values)
           / test_data.values)
) * 100

metrics = {
    "MAE": round(float(mae), 2),
    "RMSE": round(float(rmse), 2),
    "MAPE": round(float(mape), 2)
}

# Train final model on complete dataset
final_model = ARIMA(
    prices,
    order=(5, 1, 0)
).fit()

# Save trained model
model_path = os.path.join(MODEL_DIR, "btc_arima_model.pkl")
joblib.dump(final_model, model_path)

# Save metrics
metrics_path = os.path.join(MODEL_DIR, "metrics.json")

with open(metrics_path, "w") as file:
    json.dump(metrics, file, indent=4)

# Generate next 7 days forecast
forecast = final_model.forecast(steps=7)

future_dates = pd.date_range(
    start=prices.index[-1] + pd.Timedelta(days=1),
    periods=7,
    freq="D"
)

forecast_df = pd.DataFrame({
    "Date": future_dates,
    "Predicted_Close": forecast.values
})

forecast_path = os.path.join(MODEL_DIR, "forecast.csv")
forecast_df.to_csv(forecast_path, index=False)

print("\nModel Training Completed!")
print("\nModel Evaluation:")
print(f"MAE: {metrics['MAE']}")
print(f"RMSE: {metrics['RMSE']}")
print(f"MAPE: {metrics['MAPE']} %")

print("\n7-Day Bitcoin Forecast:")
print(forecast_df)

print(f"\nModel saved at: {model_path}")
