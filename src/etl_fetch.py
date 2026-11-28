
import os
import yfinance as yf
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")

os.makedirs(DATA_DIR, exist_ok=True)

def fetch_btc_data():
    print("Downloading BTC-USD historical data...")

    data = yf.download(
        "BTC-USD",
        period="5y",
        interval="1d",
        auto_adjust=True,
        progress=False
    )

    if data.empty:
        raise ValueError("No Bitcoin data received from Yahoo Finance")

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    data = data.reset_index()

    required = ["Date", "Open", "High", "Low", "Close", "Volume"]
    data = data[required].copy()

    data = data.dropna()
    data = data.drop_duplicates(subset=["Date"])
    data = data.sort_values("Date")

    raw_file = os.path.join(DATA_DIR, "btc_raw_data.csv")
    close_file = os.path.join(DATA_DIR, "btc_data.csv")

    data.to_csv(raw_file, index=False)
    data[["Date", "Close"]].set_index("Date").to_csv(close_file)

    print(f"Raw data saved: {raw_file}")
    print(f"Close data saved: {close_file}")
    print(f"Total records: {len(data)}")

    return data

if __name__ == "__main__":
    fetch_btc_data()
