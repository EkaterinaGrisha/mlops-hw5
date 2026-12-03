import csv
import hashlib
import json
import threading
import time
import uuid
from datetime import datetime

import mlflow
import pandas as pd
from flask import Flask, jsonify, request

from src import config, registry

PREDICTIONS_LOG = config.LOGS_DIR / "predictions.csv"
FEEDBACK_LOG = config.LOGS_DIR / "feedback.csv"
PREDICTION_FIELDS = [
    "timestamp", "request_id", "user_id", "bucket", "variant", "model_version", "run_id",
    "b_share", "features", "probability", "prediction", "latency_ms",
]

app = Flask(__name__)
write_lock = threading.Lock()
state = {"b_share": config.B_SHARE, "models": {}}


def load_models():
    models = {}
    for variant, stage in (("A", "Production"), ("B", "Staging")):
        mv = registry.latest(stage)
        if mv is None:
            continue
        uri = f"models:/{config.MODEL_NAME}/{mv.version}"
        models[variant] = {
            "version": mv.version,
            "run_id": mv.run_id,
            "model": mlflow.sklearn.load_model(uri),
            "columns": mlflow.models.get_model_info(uri).signature.inputs.input_names(),
        }
    state["models"] = models


def bucket(user_id):
    # встроенный hash() для строк солится заново в каждом процессе, и после
    # рестарта пользователь попадал бы в другую группу; md5 стабилен
    return int(hashlib.md5(str(user_id).encode()).hexdigest(), 16) % 100


def append_row(path, fields, row):
    with write_lock:
        is_new = not path.exists()
        with open(path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            if is_new:
                writer.writeheader()
            writer.writerow(row)


@app.post("/predict")
def predict():
    payload = request.get_json()
    user_bucket = bucket(payload["user_id"])
    b_share = state["b_share"]
    # round нужен из-за float: 0.07 * 100 = 7.000000000000001, и B получил бы 8 бакетов
    variant = "B" if "B" in state["models"] and user_bucket < round(b_share * 100) else "A"
    model = state["models"][variant]

    started = time.perf_counter()
    X = pd.DataFrame([payload["features"]])[model["columns"]]
    proba = float(model["model"].predict_proba(X)[0, 1])
    latency_ms = (time.perf_counter() - started) * 1000

    row = {
        "timestamp": datetime.now().isoformat(timespec="milliseconds"),
        "request_id": uuid.uuid4().hex,
        "user_id": payload["user_id"],
        "bucket": user_bucket,
        "variant": variant,
        "model_version": model["version"],
        "run_id": model["run_id"],
        "b_share": b_share,
        "features": json.dumps(payload["features"], ensure_ascii=False),
        "probability": round(proba, 6),
        "prediction": int(proba >= config.THRESHOLD),
        "latency_ms": round(latency_ms, 2),
    }
    append_row(PREDICTIONS_LOG, PREDICTION_FIELDS, row)
    keys = ("request_id", "variant", "model_version", "probability", "prediction")
    return jsonify({k: row[k] for k in keys})


@app.post("/feedback")
def feedback():
    payload = request.get_json()
    row = {
        "timestamp": datetime.now().isoformat(timespec="milliseconds"),
        "request_id": payload["request_id"],
        "actual": int(payload["actual"]),
    }
    append_row(FEEDBACK_LOG, list(row), row)
    return jsonify(status="ok")


@app.route("/config", methods=["GET", "POST"])
def router_config():
    if request.method == "POST":
        b_share = float(request.get_json()["b_share"])
        if not 0 <= b_share <= 1:
            return jsonify(error="b_share must be in [0, 1]"), 400
        state["b_share"] = b_share
    return jsonify(b_share=state["b_share"])


@app.post("/reload")
def reload_models():
    load_models()
    return health()


@app.get("/health")
def health():
    versions = {v: m["version"] for v, m in state["models"].items()}
    return jsonify(models=versions, b_share=state["b_share"], threshold=config.THRESHOLD)


load_models()
