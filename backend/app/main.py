import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.core.config import REPORTS_DIR, TRAINING_DATA_DIR
from app.database import init_db
from app.drift import configure_rul_drift_monitors, get_drift_status, run_drift_monitor, scan_drift_feeds
from app.analysis import analyze_dataset
from app.anomaly import detect_anomalies
from app.forecasting import forecast_sensor

from app.rul import get_rul_status
from app.schemas import (
    PredictionRequest,
    RULDatasetPredictionRequest,
    RULPredictionRequest,
    RULTrainRequest,
    TrainRequest,
)
from app.services import (
    build_experiment_report,
    build_report,
    compare_models,
    ensure_default_dataset,
    ensure_training_datasets,
    evaluate_model,
    get_experiments,
    get_explainability,
    get_overview,
    get_predictions,
    get_preprocessing_summary,
    list_datasets,
    predict_with_latest_model,
    predict_rul,
    predict_rul_dataset,
    refresh_legacy_upload_metadata,
    train_model,
    train_rul_model,
    upload_dataset,
)

REPORTS_DIR.mkdir(parents=True, exist_ok=True)
TRAINING_DATA_DIR.mkdir(parents=True, exist_ok=True)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    init_db()
    ensure_default_dataset()
    ensure_training_datasets()
    refresh_legacy_upload_metadata()
    drift_task = asyncio.create_task(run_drift_monitor())
    try:
        yield
    finally:
        drift_task.cancel()
        try:
            await drift_task
        except asyncio.CancelledError:
            logger.info("Stopped scheduled drift monitoring.")


app = FastAPI(title="IronPulse", version="0.1.0", lifespan=lifespan)
app.mount("/reports", StaticFiles(directory=str(REPORTS_DIR)), name="reports")
app.mount("/training-csvs", StaticFiles(directory=str(TRAINING_DATA_DIR)), name="training-csvs")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/rul/status")
def rul_status(dataset_id: int | None = None) -> dict:
    return get_rul_status(dataset_id)


@app.post("/api/rul/train")
def train_rul(request: RULTrainRequest) -> dict:
    return train_rul_model(request)


@app.post("/api/rul/predict")
def predict_rul_endpoint(request: RULPredictionRequest) -> dict:
    return predict_rul(request)


@app.post("/api/rul/predict/dataset")
def predict_rul_dataset_endpoint(request: RULDatasetPredictionRequest) -> dict:
    return predict_rul_dataset(request)


@app.get("/api/drift/status")
def drift_status(dataset_id: int | None = None) -> dict:
    return get_drift_status(dataset_id)


@app.post("/api/drift/configure")
def configure_drift() -> dict:
    return configure_rul_drift_monitors()


@app.post("/api/drift/check")
def check_drift() -> dict:
    return scan_drift_feeds()


@app.get("/api/datasets/{dataset_id}/analysis")
def dataset_analysis(dataset_id: int) -> dict:
    return analyze_dataset(dataset_id)


@app.post("/api/anomaly/detect")
def anomaly_detect(dataset_id: int, contamination: float = 0.05) -> dict:
    return detect_anomalies(dataset_id, contamination)


@app.post("/api/forecast/run")
def forecast_run(
    dataset_id: int,
    sensor_column: str,
    horizon: int = 10,
    lag_count: int = 3,
    machine_id: str | None = None,
) -> dict:
    return forecast_sensor(dataset_id, sensor_column, horizon, lag_count, machine_id)


@app.get("/api/datasets")
def datasets() -> list[dict]:
    return list_datasets()


@app.post("/api/datasets/upload")
def upload_csv(file: UploadFile = File(...)) -> dict:
    return upload_dataset(file)


@app.get("/api/overview")
def overview(dataset_id: int | None = None) -> dict:
    return get_overview(dataset_id)


@app.get("/api/preprocessing")
def preprocessing(dataset_id: int | None = None) -> dict:
    return get_preprocessing_summary(dataset_id)


@app.post("/api/compare")
def compare(dataset_id: int | None = None, algorithms: str | None = None) -> dict:
    requested = algorithms.split(",") if algorithms else None
    return compare_models(dataset_id, requested)


@app.get("/api/explainability")
def explainability(dataset_id: int | None = None, algorithm: str | None = None) -> dict:
    return get_explainability(dataset_id, algorithm)


@app.post("/api/report")
def report(dataset_id: int | None = None) -> dict:
    return build_report(dataset_id)


@app.get("/api/experiments")
def experiments() -> list[dict]:
    return get_experiments()


@app.post("/api/experiments/{experiment_id}/report")
def experiment_report(experiment_id: int) -> dict:
    return build_experiment_report(experiment_id)


@app.post("/api/train")
def train(
    dataset_id: int | None = None,
    algorithm: str = "logistic_regression",
    test_size: float = 0.2,
    random_state: int = 42,
    request: TrainRequest | None = None,
) -> dict:
    if request is not None:
        dataset_id = request.dataset_id if request.dataset_id is not None else dataset_id
        algorithm = request.algorithm
        test_size = request.test_size
        random_state = request.random_state
    return train_model(dataset_id, algorithm, test_size, random_state)


@app.post("/api/evaluate")
def evaluate(experiment_id: int, dataset_id: int) -> dict:
    return evaluate_model(experiment_id, dataset_id)


@app.post("/api/predict")
def predict(payload: PredictionRequest) -> dict:
    return predict_with_latest_model(payload)


@app.get("/api/predictions")
def predictions(limit: int = 50) -> list[dict]:
    return get_predictions(limit)
