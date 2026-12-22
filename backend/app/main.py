import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.core.config import (
    CORS_ORIGINS,
    MQTT_CLIENT_ID,
    MQTT_ENABLED,
    MQTT_HOST,
    MQTT_MACHINE_IDS,
    MQTT_PASSWORD,
    MQTT_PORT,
    MQTT_QUEUE_SIZE,
    MQTT_SHUTDOWN_DRAIN_SECONDS,
    MQTT_TLS_CA_CERT,
    MQTT_TLS_CLIENT_CERT,
    MQTT_TLS_CLIENT_KEY,
    MQTT_TLS_ENABLED,
    MQTT_TLS_INSECURE,
    MQTT_TOPIC_PREFIX,
    MQTT_USERNAME,
    PREDICTION_INTERVAL_SECONDS,
    SENSOR_SUMMARY_FLUSH_SECONDS,
    REPORTS_DIR,
    SENSOR_BUFFER_SECONDS,
    SENSOR_MAX_READINGS_PER_MACHINE,
    SENSOR_REQUIRED_WINDOW_SECONDS,
    SENSOR_STALE_AFTER_SECONDS,
    TRAINING_DATA_DIR,
)
from app.database import init_db
from app.alert_service import AlertService, router as alert_router, run_alert_monitor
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
from app.simulator import (
    create_simulator_from_environment,
    router as simulator_router,
)
from app.telemetry_ingestion import (
    RawTelemetryIngestionService,
    TelemetryIngestionService,
    router as ingestion_router,
)
from app.mqtt_service import MqttBridge, router as mqtt_router
from app.sensor_processing import SensorProcessor, router as sensor_router
from app.prediction_engine import (
    StreamingPredictionEngine,
    router as prediction_router,
)
from app.prediction_scheduler import (
    LivePredictionEventHub,
    PredictionScheduler,
    router as prediction_scheduler_router,
)
from app.streaming_storage import (
    finish_streaming_session,
    persist_completed_prediction,
    register_machines,
    router as streaming_storage_router,
    register_mqtt_machines,
    run_sensor_storage_worker,
    start_streaming_session,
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
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    init_db()
    ensure_default_dataset()
    ensure_training_datasets()
    refresh_legacy_upload_metadata()
    simulator = create_simulator_from_environment()
    await asyncio.to_thread(register_machines, simulator.status()["machines"])
    await asyncio.to_thread(register_mqtt_machines, MQTT_MACHINE_IDS)
    registered_machine_ids = tuple(dict.fromkeys((*simulator.machine_ids, *MQTT_MACHINE_IDS)))
    streaming_session_id = await asyncio.to_thread(
        start_streaming_session,
        data_source="simulated",
        configuration={
            "prediction_interval_seconds": PREDICTION_INTERVAL_SECONDS,
            "sensor_interval_seconds": simulator.interval_seconds,
            "machine_ids": list(registered_machine_ids),
        },
    )
    sensor_processor = SensorProcessor(
        machine_ids=registered_machine_ids,
        retention_seconds=SENSOR_BUFFER_SECONDS,
        required_history_seconds=SENSOR_REQUIRED_WINDOW_SECONDS,
        stale_after_seconds=SENSOR_STALE_AFTER_SECONDS,
        max_readings_per_machine=SENSOR_MAX_READINGS_PER_MACHINE,
    )
    prediction_engine = StreamingPredictionEngine()
    await prediction_engine.refresh()
    streaming_event_hub = LivePredictionEventHub()
    alert_service = AlertService(
        sensor_processor,
        publish=streaming_event_hub.publish_alert,
    )
    ingestion = TelemetryIngestionService(
        lambda machine_id: machine_id in registered_machine_ids,
        processor=sensor_processor.process,
        telemetry_publisher=streaming_event_hub.publish_telemetry,
        telemetry_observer=alert_service.process_telemetry,
    )
    raw_ingestion = RawTelemetryIngestionService(
        lambda machine_id: machine_id in registered_machine_ids,
    )
    prediction_scheduler = PredictionScheduler(
        sensor_processor,
        prediction_engine,
        interval_seconds=PREDICTION_INTERVAL_SECONDS,
        publish=streaming_event_hub.publish,
        on_prediction=alert_service.process_prediction,
        on_prediction_error=alert_service.process_prediction_error,
        persist=lambda result: persist_completed_prediction(
            result,
            session_id=streaming_session_id,
        ),
    )
    mqtt_bridge = None
    if MQTT_ENABLED:
        mqtt_bridge = MqttBridge(
            ingestion,
            host=MQTT_HOST,
            port=MQTT_PORT,
            queue_size=MQTT_QUEUE_SIZE,
            client_id=MQTT_CLIENT_ID,
            shutdown_drain_seconds=MQTT_SHUTDOWN_DRAIN_SECONDS,
            topic_prefix=MQTT_TOPIC_PREFIX,
            username=MQTT_USERNAME,
            password=MQTT_PASSWORD,
            tls_enabled=MQTT_TLS_ENABLED,
            tls_ca_cert=MQTT_TLS_CA_CERT,
            tls_client_cert=MQTT_TLS_CLIENT_CERT,
            tls_client_key=MQTT_TLS_CLIENT_KEY,
            tls_insecure=MQTT_TLS_INSECURE,
            registered_machine_ids=registered_machine_ids,
            raw_ingestion=raw_ingestion,
        )
        await mqtt_bridge.start()
        simulator.set_publisher(mqtt_bridge.publish_simulated)
    application.state.simulator = simulator
    application.state.sensor_processor = sensor_processor
    application.state.telemetry_ingestion = ingestion
    application.state.raw_telemetry_ingestion = raw_ingestion
    application.state.prediction_engine = prediction_engine
    application.state.prediction_scheduler = prediction_scheduler
    application.state.streaming_event_hub = streaming_event_hub
    application.state.alert_service = alert_service
    application.state.streaming_session_id = streaming_session_id
    application.state.mqtt_bridge = mqtt_bridge
    drift_task = asyncio.create_task(run_drift_monitor())
    alert_stop_event = asyncio.Event()
    alert_task = asyncio.create_task(
        run_alert_monitor(alert_service, alert_stop_event),
        name="machine-alert-monitor",
    )
    storage_stop_event = asyncio.Event()
    storage_task = asyncio.create_task(
        run_sensor_storage_worker(
            sensor_processor,
            streaming_session_id,
            storage_stop_event,
            interval_seconds=SENSOR_SUMMARY_FLUSH_SECONDS,
        ),
        name="streaming-storage-worker",
    )
    await prediction_scheduler.start()
    try:
        yield
    finally:
        alert_stop_event.set()
        await alert_task
        await simulator.shutdown()
        if mqtt_bridge is not None:
            await mqtt_bridge.stop()
        await prediction_scheduler.stop()
        sensor_processor.flush_minute_summaries()
        storage_stop_event.set()
        await storage_task
        drift_task.cancel()
        try:
            await drift_task
        except asyncio.CancelledError:
            logger.info("Stopped scheduled drift monitoring.")
        await asyncio.to_thread(finish_streaming_session, streaming_session_id)


app = FastAPI(title="IronPulse", version="0.1.0", lifespan=lifespan)
app.include_router(simulator_router)
app.include_router(ingestion_router)
app.include_router(mqtt_router)
app.include_router(sensor_router)
app.include_router(prediction_router)
app.include_router(prediction_scheduler_router)
app.include_router(streaming_storage_router)
app.include_router(alert_router)
app.mount("/reports", StaticFiles(directory=str(REPORTS_DIR)), name="reports")
app.mount("/training-csvs", StaticFiles(directory=str(TRAINING_DATA_DIR)), name="training-csvs")
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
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
