import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
LOGS_DIR = ROOT / "logs"
REPORTS_DIR = ROOT / "reports"

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5050")
MLFLOW_EXPERIMENT = os.getenv("MLFLOW_EXPERIMENT", "bank_marketing_retrain")
MODEL_NAME = os.getenv("MODEL_NAME", "bank_marketing_clf")

TARGET = "y"
RANDOM_SEED = int(os.getenv("RANDOM_SEED", 42))

SORT_METRIC = os.getenv("SORT_METRIC", "AUC")
TRAIN_BUDGET_MIN = float(os.getenv("TRAIN_BUDGET_MIN", 10))

MIN_AUC = float(os.getenv("MIN_AUC", 0.55))

COST_PER_CALL = float(os.getenv("COST_PER_CALL", 5))
REVENUE_PER_DEPOSIT = float(os.getenv("REVENUE_PER_DEPOSIT", 50))
# Звонок окупается, когда p * revenue > cost, отсюда порог классификации.
THRESHOLD = COST_PER_CALL / REVENUE_PER_DEPOSIT

B_SHARE = float(os.getenv("B_SHARE", 0.3))
ROUTER_URL = os.getenv("ROUTER_URL", "http://localhost:8000")

PSI_THRESHOLD = float(os.getenv("PSI_THRESHOLD", 0.2))
# календарные признаки меняются у любого нового периода и дают ложный drift
DRIFT_IGNORE = os.getenv("DRIFT_IGNORE", "month,day_of_week").split(",")
