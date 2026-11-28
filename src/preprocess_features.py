
import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")

def preprocess_data():
    input_file = os.path.join(DATA_DIR, "btc_raw_data.csv")
    output_file = os.path.join(DATA_DIR, "btc_features.csv")

    df = pd.read_csv(input_file, parse_dates=["Date"])

    df = df.dropna()
    df = df.drop_duplicates(subset=["Date"])
    df = df.sort_values("Date")

    df["MA_7"] = df["Close"].rolling(window=7).mean()
    df["MA_30"] = df["Close"].rolling(window=30).mean()

    df["Daily_Return"] = df["Close"].pct_change()
    df["Volatility_7"] = df["Daily_Return"].rolling(window=7).std()

    df = df.dropna()

    df.to_csv(output_file, index=False)

    print("Feature engineering completed.")
    print(f"Features saved to: {output_file}")
    print(f"Total feature records: {len(df)}")

    return df

if __name__ == "__main__":
    preprocess_data()
