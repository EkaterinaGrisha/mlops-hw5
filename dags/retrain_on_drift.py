import shutil
from datetime import datetime, timedelta

from airflow.decorators import dag, task
from airflow.operators.empty import EmptyOperator
from airflow.sensors.filesystem import FileSensor

from src import config

INCOMING = config.DATA_DIR / "incoming"
PROCESSED = config.DATA_DIR / "processed"


# pycaret и mlflow импортируются внутри задач: scheduler перечитывает файл DAG
# каждые 30 секунд, и тяжёлый импорт на верхнем уровне тормозил бы парсинг
@dag(
    schedule="@daily",
    start_date=datetime(2026, 12, 1),
    catchup=False,
    max_active_runs=1,
    default_args={"retries": 0},
    tags=["hw5"],
)
def retrain_on_drift():
    wait_for_batch = FileSensor(
        task_id="wait_for_batch",
        filepath=str(INCOMING / "*.csv"),
        poke_interval=30,
        timeout=60 * 60,
        mode="reschedule",
        soft_fail=True,
    )

    # Батч сразу забирается из incoming: завтрашний прогон его не увидит, а путь
    # в processed не меняется и попадает в тег train_data новой модели.
    @task
    def take_batch():
        PROCESSED.mkdir(parents=True, exist_ok=True)
        batch = sorted(INCOMING.glob("*.csv"))[0]
        target = PROCESSED / f"{datetime.now():%Y%m%d_%H%M%S}_{batch.name}"
        shutil.move(batch, target)
        return str(target)

    @task
    def check_drift(batch):
        from src import drift, registry

        reference = config.ROOT / registry.latest("Production").tags["train_data"]
        report = drift.check_drift(reference, batch)
        return {key: report[key] for key in ("current", "max_psi", "max_psi_feature", "drift", "report_path")}

    @task.branch
    def branch_on_drift(result):
        return "train_automl" if result["drift"] else "no_drift"

    no_drift = EmptyOperator(task_id="no_drift")

    @task(execution_timeout=timedelta(minutes=30))
    def train_automl(result):
        from src.train import train

        return train(result["current"])

    # параметр не называется run_id: это имя переменной контекста Airflow
    @task
    def register_model(mlflow_run_id, result):
        from src import registry

        return registry.register(
            mlflow_run_id,
            drift_max_psi=result["max_psi"],
            drift_feature=result["max_psi_feature"],
            drift_report=result["report_path"],
        )

    @task
    def validate_and_stage(version):
        from src import registry

        return registry.stage_if_better(version)

    batch = take_batch()
    drift_result = check_drift(batch)
    train_run = train_automl(drift_result)
    validate_and_stage(register_model(train_run, drift_result))

    wait_for_batch >> batch
    branch_on_drift(drift_result) >> [no_drift, train_run]


retrain_on_drift()
