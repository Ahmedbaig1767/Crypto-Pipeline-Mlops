
from datetime import datetime, timedelta

import requests

from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.operators.python import PythonOperator


default_args = {
    "owner": "btc-mlops",
    "depends_on_past": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
}


def reload_api_model():
    response = requests.post(
        "http://api:5000/reload",
        timeout=30
    )

    response.raise_for_status()
    print("Flask API model reload successful:", response.json())


with DAG(
    dag_id="btc_daily_etl_pipeline",
    default_args=default_args,
    description="Daily BTC data fetching, preprocessing and model retraining",
    start_date=datetime(2026, 1, 1),
    schedule="0 0 * * *",
    catchup=False,
    tags=["bitcoin", "mlops", "forecasting"],
) as dag:

    fetch_data = BashOperator(
        task_id="fetch_btc_data",
        bash_command="python /opt/airflow/src/etl_fetch.py",
    )

    preprocess = BashOperator(
        task_id="preprocess_and_feature_engineering",
        bash_command="python /opt/airflow/src/preprocess_features.py",
    )

    train_model = BashOperator(
        task_id="train_and_evaluate_model",
        bash_command="python /opt/airflow/src/train_forecast.py",
    )

    reload_model = PythonOperator(
        task_id="reload_flask_api_model",
        python_callable=reload_api_model,
    )

    fetch_data >> preprocess >> train_model >> reload_model
