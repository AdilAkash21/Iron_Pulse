import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
PROJECT_DIR = ROOT_DIR.parent
DATA_DIR = Path(os.environ.get("ML_DATA_DIR", str(PROJECT_DIR / "data")))
RAW_DATA_DIR = DATA_DIR / "raw"
UPLOADED_DATA_DIR = Path(
    os.environ.get(
        "ML_UPLOADED_DATA_DIR",
        str(DATA_DIR / "Uploaded files"),
    )
)
PROCESSED_DATA_DIR = DATA_DIR / "processed"
ARTIFACTS_DIR = Path(os.environ.get("ML_ARTIFACTS_DIR", str(ROOT_DIR / "artifacts")))
MODEL_DIR = ARTIFACTS_DIR / "models"
REPORTS_DIR = Path(os.environ.get("ML_REPORTS_DIR", str(PROJECT_DIR / "Reports")))
TRAINING_DATA_DIR = DATA_DIR / "training_sets"
DRIFT_FEED_DIR = Path(os.environ.get("ML_DRIFT_FEED_DIR", str(DATA_DIR / "drift_feed")))
DRIFT_POLL_INTERVAL_SECONDS = int(os.environ.get("ML_DRIFT_POLL_INTERVAL_SECONDS", "60"))
CORS_ORIGINS = [
    origin.strip().rstrip("/")
    for origin in os.environ.get(
        "ML_CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173",
    ).split(",")
    if origin.strip()
]

DATABASE_PATH = Path(os.environ.get("ML_DATABASE_PATH", str(DATA_DIR / "ml_platform.db")))
DEFAULT_DATASET_PATH = DATA_DIR / "Default.csv"
DEFAULT_DATASET_NAME = "default"
