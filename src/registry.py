import sys

import mlflow
import pandas as pd
from mlflow import MlflowClient
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

from src import config

mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
client = MlflowClient()
NAME = config.MODEL_NAME
RUN_TAGS = ("training_id", "algorithm", "train_data", "holdout_data")


def latest(stage):
    versions = client.get_latest_versions(NAME, stages=[stage])
    return versions[0] if versions else None


def register(run_id, **extra_tags):
    """Регистрирует модель из run и переносит в версию теги и метрики run."""
    run = client.get_run(run_id)
    mv = mlflow.register_model(f"runs:/{run_id}/model", NAME)
    tags = {k: run.data.tags[k] for k in RUN_TAGS} | extra_tags
    for key, value in tags.items():
        client.set_model_version_tag(NAME, mv.version, key, str(value))
    metrics = ", ".join(f"{k}={v:.4f}" for k, v in sorted(run.data.metrics.items()))
    client.update_model_version(NAME, mv.version, description=f"{tags['algorithm']}; {metrics}")
    return mv.version


def evaluate(version, data):
    model = mlflow.sklearn.load_model(f"models:/{NAME}/{version}")
    y = data[config.TARGET]
    proba = model.predict_proba(data.drop(columns=config.TARGET))[:, 1]
    pred = (proba >= config.THRESHOLD).astype(int)
    metrics = {
        "auc": roc_auc_score(y, proba),
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred),
        "f1": f1_score(y, pred),
    }
    return {k: float(v) for k, v in metrics.items()}


def stage_if_better(version):
    """Переводит версию в Staging, если на holdout она не хуже Production по AUC."""
    mv = client.get_model_version(NAME, version)
    holdout = pd.read_csv(config.ROOT / mv.tags["holdout_data"])
    new = evaluate(version, holdout)
    prod = latest("Production")
    old = evaluate(prod.version, holdout) if prod else None

    for key, value in new.items():
        client.set_model_version_tag(NAME, version, f"gate_{key}", round(value, 4))
    if old:
        client.set_model_version_tag(NAME, version, "gate_production_version", prod.version)
        client.set_model_version_tag(NAME, version, "gate_production_auc", round(old["auc"], 4))

    passed = new["auc"] >= config.MIN_AUC and (old is None or new["auc"] >= old["auc"])
    client.set_model_version_tag(NAME, version, "gate_passed", passed)
    if passed:
        client.transition_model_version_stage(NAME, version, "Staging", archive_existing_versions=True)
    return {"passed": passed, "new": new, "production": old}


def promote(version):
    client.transition_model_version_stage(NAME, version, "Production", archive_existing_versions=True)


def reject(version):
    client.transition_model_version_stage(NAME, version, "Archived")


if __name__ == "__main__":
    action, version = sys.argv[1], sys.argv[2]
    {"promote": promote, "reject": reject}[action](version)
    print(f"{NAME} v{version}: {client.get_model_version(NAME, version).current_stage}")
