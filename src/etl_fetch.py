
import os
import yfinance as yf

# Project root directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Data directory
DATA_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)

# Download Bitcoin historical data
print("Downloading Bitcoin historical data...")

btc_data = yf.download(
    "BTC-USD",
    period="5y",
    interval="1d",
    auto_adjust=True,
    progress=False
)

if btc_data.empty:
    raise ValueError("No Bitcoin data downloaded!")

# Handle different yfinance column formats
if hasattr(btc_data.columns, "nlevels") and btc_data.columns.nlevels > 1:
    close_prices = btc_data["Close"]
    if hasattr(close_prices, "columns"):
        close_prices = close_prices.iloc[:, 0]
else:
    close_prices = btc_data["Close"]

# Save data
output_file = os.path.join(DATA_DIR, "btc_data.csv")

close_prices.rename("Close").to_frame().to_csv(output_file)

print("Data downloaded successfully!")
print(f"Total records: {len(btc_data)}")
print(f"Saved at: {output_file}")
print(btc_data.tail())
