
from kfp import dsl, compiler
from kfp.dsl import Input, Output, Dataset, Model, Metrics


@dsl.component(
    base_image="python:3.12-slim",
    packages_to_install=["yfinance", "pandas"]
)
def fetch_btc_data(output_data: Output[Dataset]):
    import yfinance as yf
    import pandas as pd

    data = yf.download(
        "BTC-USD",
        period="5y",
        interval="1d",
        auto_adjust=True,
        progress=False
    )

    if data.empty:
        raise ValueError("No Bitcoin data downloaded")

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    data = data.reset_index()
    data = data[["Date", "Open", "High", "Low", "Close", "Volume"]]
    data = data.dropna().drop_duplicates(subset=["Date"])
    data = data.sort_values("Date")

    data.to_csv(output_data.path, index=False)


@dsl.component(
    base_image="python:3.12-slim",
    packages_to_install=["pandas"]
)
def preprocess_data(
    input_data: Input[Dataset],
    output_data: Output[Dataset]
):
    import pandas as pd

    df = pd.read_csv(input_data.path, parse_dates=["Date"])

    df = df.dropna()
    df = df.drop_duplicates(subset=["Date"])
    df = df.sort_values("Date")

    df["MA_7"] = df["Close"].rolling(7).mean()
    df["MA_30"] = df["Close"].rolling(30).mean()
    df["Daily_Return"] = df["Close"].pct_change()
    df["Volatility_7"] = df["Daily_Return"].rolling(7).std()

    df = df.dropna()
    df.to_csv(output_data.path, index=False)


@dsl.component(
    base_image="python:3.12-slim",
    packages_to_install=[
        "pandas",
        "numpy",
        "statsmodels",
        "scikit-learn",
        "joblib"
    ]
)
def train_and_evaluate(
    input_data: Input[Dataset],
    model_output: Output[Model],
    metrics_output: Output[Metrics]
):
    import pandas as pd
    import joblib

    from statsmodels.tsa.arima.model import ARIMA
    from sklearn.metrics import (
        mean_absolute_error,
        mean_squared_error
    )
    import numpy as np

    df = pd.read_csv(input_data.path)
    close = df["Close"].astype(float)

    train = close.iloc[:-7]
    test = close.iloc[-7:]

    model = ARIMA(train, order=(5, 1, 0)).fit()

    predictions = model.forecast(steps=len(test))

    mae = mean_absolute_error(test, predictions)
    rmse = np.sqrt(mean_squared_error(test, predictions))
    mape = np.mean(
        np.abs((test.values - predictions.values) / test.values)
    ) * 100

    joblib.dump(model, model_output.path)

    metrics_output.log_metric("MAE", float(mae))
    metrics_output.log_metric("RMSE", float(rmse))
    metrics_output.log_metric("MAPE", float(mape))


@dsl.pipeline(
    name="btc-forecast-mlops-pipeline",
    description="Bitcoin data fetching, preprocessing and model training"
)
def btc_forecast_pipeline():

    fetch_task = fetch_btc_data()

    preprocess_task = preprocess_data(
        input_data=fetch_task.outputs["output_data"]
    )

    train_task = train_and_evaluate(
        input_data=preprocess_task.outputs["output_data"]
    )


if __name__ == "__main__":
    compiler.Compiler().compile(
        pipeline_func=btc_forecast_pipeline,
        package_path="kubeflow/btc_pipeline.yaml"
    )

    print("Kubeflow pipeline compiled successfully!")
