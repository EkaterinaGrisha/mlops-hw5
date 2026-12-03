import sys
from datetime import datetime
from pathlib import Path

import mlflow
import pandas as pd
from mlflow.models import infer_signature
from pycaret.classification import compare_models, predict_model, pull, save_model, setup

from src import config

HOLDOUT_SHARE = 0.2
METRICS = {"Accuracy": "accuracy", "AUC": "auc", "Recall": "recall", "Prec.": "precision", "F1": "f1"}


def train(data_path):
    """Подбирает модель через PyCaret, логирует её в MLflow и возвращает run_id."""
    data_path = Path(data_path).resolve()
    df = pd.read_csv(data_path)
    # Holdout берётся из конца батча, то есть из самых свежих звонков. В обучение он
    # не попадает, на нём registry.py сравнивает новую модель с Production.
    n_holdout = int(len(df) * HOLDOUT_SHARE)
    train_df, holdout_df = df.iloc[:-n_holdout], df.iloc[-n_holdout:]
    holdout_path = config.DATA_DIR / "holdout" / f"{data_path.stem}.csv"
    holdout_path.parent.mkdir(parents=True, exist_ok=True)
    holdout_df.to_csv(holdout_path, index=False)

    training_id = f"{data_path.stem}_{datetime.now():%Y%m%d_%H%M%S}"
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    setup(
        data=train_df,
        test_data=holdout_df,
        target=config.TARGET,
        session_id=config.RANDOM_SEED,
        fold=5,
        # Без перемешивания StratifiedKFold режет отсортированный по дате файл на
        # сплошные куски месяцев, макропризнаки внутри месяца почти константы,
        # и AUC на CV у всех моделей получается ниже 0.5.
        fold_shuffle=True,
        log_experiment=True,
        experiment_name=config.MLFLOW_EXPERIMENT,
        experiment_custom_tags={"training_id": training_id},
        verbose=False,
    )
    best = compare_models(sort=config.SORT_METRIC, budget_time=config.TRAIN_BUDGET_MIN, verbose=False)
    leaderboard = pull()
    # finalize_model не вызываем: он дообучил бы модель на holdout
    predict_model(best, verbose=False)
    holdout = pull().iloc[0]
    pipeline, _ = save_model(best, str(config.MODELS_DIR / training_id), verbose=False)

    leaderboard_path = config.MODELS_DIR / f"{training_id}_leaderboard.csv"
    leaderboard.to_csv(leaderboard_path)
    X_holdout = holdout_df.drop(columns=config.TARGET)

    # PyCaret оставляет открытым run "Session Initialized", без end_run start_run упадёт
    mlflow.end_run()
    with mlflow.start_run(run_name=f"best_{training_id}") as run:
        mlflow.set_tags({
            "training_id": training_id,
            "algorithm": type(best).__name__,
            "train_data": str(data_path.relative_to(config.ROOT)),
            "holdout_data": str(holdout_path.relative_to(config.ROOT)),
        })
        mlflow.log_params(best.get_params())
        mlflow.log_metrics({f"cv_{v}": leaderboard.iloc[0][k] for k, v in METRICS.items()})
        mlflow.log_metrics({f"holdout_{v}": holdout[k] for k, v in METRICS.items()})
        mlflow.log_artifact(str(leaderboard_path))
        mlflow.sklearn.log_model(
            pipeline, "model",
            signature=infer_signature(X_holdout, pipeline.predict_proba(X_holdout)),
        )
    return run.info.run_id


if __name__ == "__main__":
    print(train(sys.argv[1]))
