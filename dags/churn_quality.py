from datetime import datetime, timezone
from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.models.param import Param
from pipeline.run import stage, STEPS


def execute_step(step, **context):
    return str(stage(step, context["params"]["model"]))


with DAG("bank_churn_quality", schedule=None, catchup=False, max_active_runs=1,
         start_date=datetime(2025, 1, 1, tzinfo=timezone.utc),
         params={"model": Param("logreg", enum=["logreg", "baseline"])}) as dag:
    previous = None
    for step in STEPS:
        task = PythonOperator(task_id=step, python_callable=execute_step, op_kwargs={"step": step})
        if previous is not None:
            previous >> task
        previous = task
