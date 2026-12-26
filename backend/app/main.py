import asyncio
import logging
import os
import shutil
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import timedelta
from pathlib import Path

from fastapi import FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.core.config import (
    ARTIFACTS_DIR,
    CORS_ORIGINS,
    DATABASE_BACKUP_DIR,
    DATABASE_PATH,
    DRIFT_FEED_DIR,
    LOW_DISK_SPACE_WARNING_BYTES,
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
    RAILWAY_ENVIRONMENT,
    REPORTS_DIR,
    SENSOR_ROLLING_WINDOW_READINGS,
    SENSOR_SUMMARY_FLUSH_SECONDS,
    SENSOR_BUFFER_SECONDS,
    SENSOR_MAX_READINGS_PER_MACHINE,
    SENSOR_REQUIRED_WINDOW_SECONDS,
    SENSOR_STALE_AFTER_SECONDS,
    SIMULATOR_HISTORY_CLEANUP_INTERVAL_SECONDS,
    SIMULATOR_HISTORY_RETENTION_HOURS,
    SIMULATOR_IDLE_CHECK_SECONDS,
    SIMULATOR_IDLE_TIMEOUT_SECONDS,
    TRAINING_DATA_DIR,
)
from app.database import init_db
from app.alert_service import AlertService, router as alert_router, run_alert_monitor
from app.analysis import analyze_dataset
from app.failure_forecasting import (
    get_future_failure_forecast_readiness,
    predict_latest_future_failure,
    train_future_failure_forecasts,
    train_future_failure_from_rul,
)
from app.health_index import HealthIndexTracker

from app.rul import get_rul_status
from app.schemas import (
    DatasetConfigurationRequest,
    FailureForecastTrainRequest,
    FeatureEngineeringMode,
    PredictionRequest,
    RULDatasetPredictionRequest,
    RULPredictionRequest,
    RULTrainRequest,
    TrainRequest,
)
from app.workflow_scope import (
    LIVE_MONITORING_SCOPE,
    OPERATIONS_SCOPE,
    WORKFLOW_SCOPES,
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
from app.records_api import router as records_router
from app.streaming_storage import (
    cleanup_old_simulator_history,
    finish_streaming_session,
    record_machine_operating_status,
    load_latest_health_state,
    persist_streaming_result,
    recover_interrupted_machine_runtimes,
    register_machines,
    router as streaming_storage_router,
    register_mqtt_machines,
    run_sensor_storage_worker,
    start_streaming_session,
    update_machine_runtime_statuses,
)
from app.services import (
    archive_uploaded_dataset,
    ensure_default_dataset,
    ensure_training_datasets,
    evaluate_model,
    get_experiments,
    get_overview,
    get_predictions,
    get_preprocessing_summary,
    list_datasets,
    predict_with_latest_model,
    predict_rul,
    predict_rul_dataset,
    predict_rul_dataset_tail,
    recommend_dataset_configuration,
    require_dataset_workflow_scope,
    refresh_legacy_upload_metadata,
    save_dataset_configuration,
    train_model,
    train_rul_model,
    upload_dataset,
)
from app.simulator_training import (
    ensure_simulator_failure_training_dataset,
    generate_simulator_rul_training_dataset,
    train_simulator_failure_classifier,
    train_simulator_future_failure_forecast,
)
from app.training_records import ensure_legacy_training_records, run_recorded_training

TRAINING_DATA_DIR.mkdir(parents=True, exist_ok=True)
logger = logging.getLogger(__name__)


def simulator_autostart_enabled() -> bool:
    if RAILWAY_ENVIRONMENT:
        return False
    return os.getenv("ML_SIMULATOR_AUTOSTART", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _remove_files(directory: Path, *, older_than_days: int | None = None) -> int:
    if not directory.exists():
        return 0

    removed_bytes = 0
    cutoff = None
    if older_than_days is not None:
        cutoff = time.time() - timedelta(days=older_than_days).total_seconds()

    for path in sorted(directory.rglob("*"), key=lambda item: str(item), reverse=True):
        try:
            if path.is_symlink():
                size = path.lstat().st_size
                path.unlink(missing_ok=True)
                removed_bytes += size
            elif path.is_file():
                if cutoff is not None and path.stat().st_mtime >= cutoff:
                    continue
                size = path.stat().st_size
                path.unlink(missing_ok=True)
                removed_bytes += size
            elif path.is_dir():
                try:
                    path.rmdir()
                except OSError:
                    continue
        except FileNotFoundError:
            continue
    return removed_bytes


def cleanup_generated_storage_before_startup() -> int:
    cleanup_bytes = 0
    if RAILWAY_ENVIRONMENT:
        cleanup_bytes += _remove_files(DATABASE_BACKUP_DIR)
        cleanup_bytes += _remove_files(DRIFT_FEED_DIR)
        cleanup_bytes += _remove_files(REPORTS_DIR, older_than_days=1)
        if DATABASE_PATH.parent.exists():
            disk = shutil.disk_usage(DATABASE_PATH.parent)
            if disk.free <= LOW_DISK_SPACE_WARNING_BYTES:
                cleanup_bytes += _remove_files(ARTIFACTS_DIR)
                cleanup_bytes += _remove_files(REPORTS_DIR)

    if cleanup_bytes:
        logger.warning(
            "Cleaned generated storage before startup",
            extra={"removed_bytes": cleanup_bytes},
        )
    return cleanup_bytes


async def run_live_storage_cleanup(
    stop_event: asyncio.Event,
    simulator_manager,
) -> None:
    if not RAILWAY_ENVIRONMENT:
        return

    loop = asyncio.get_running_loop()
    last_file_cleanup: float | None = None
    last_history_cleanup: float | None = None
    while not stop_event.is_set():
        now = loop.time()
        try:
            await simulator_manager.stop_if_idle(
                SIMULATOR_IDLE_TIMEOUT_SECONDS
            )
        except Exception:
            logger.exception("Live simulator idle check failed.")
        if last_file_cleanup is None or now - last_file_cleanup >= 3600:
            try:
                await asyncio.to_thread(cleanup_generated_storage_before_startup)
                last_file_cleanup = now
            except Exception:
                logger.exception("Live generated-storage cleanup failed.")
        if (
            last_history_cleanup is None
            or now - last_history_cleanup
            >= SIMULATOR_HISTORY_CLEANUP_INTERVAL_SECONDS
        ):
            try:
                await asyncio.to_thread(
                    cleanup_old_simulator_history,
                    SIMULATOR_HISTORY_RETENTION_HOURS,
                )
                last_history_cleanup = now
            except Exception:
                logger.exception("Live simulator history cleanup failed.")
        try:
            await asyncio.wait_for(
                stop_event.wait(),
                timeout=SIMULATOR_IDLE_CHECK_SECONDS,
            )
        except asyncio.TimeoutError:
            continue


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    cleanup_generated_storage_before_startup()
    init_db()
    ensure_legacy_training_records()
    await asyncio.to_thread(recover_interrupted_machine_runtimes)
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
        rolling_window_readings=SENSOR_ROLLING_WINDOW_READINGS,
        required_history_seconds=SENSOR_REQUIRED_WINDOW_SECONDS,
        stale_after_seconds=SENSOR_STALE_AFTER_SECONDS,
        max_readings_per_machine=SENSOR_MAX_READINGS_PER_MACHINE,
    )
    prediction_engine = StreamingPredictionEngine()
    await prediction_engine.refresh()
    forecast_status = prediction_engine.status()["future_failure_forecast"]
    has_live_forecast_model = bool(forecast_status["supported_horizons"])
    if not has_live_forecast_model:
        try:
            await asyncio.to_thread(
                run_recorded_training,
                training_job_id=None,
                model_type="future_failure_forecast",
                algorithm="logistic_regression",
                dataset_id=None,
                training_config={
                    "source_mode": "simulator",
                    "request": {},
                    "trigger": "application_startup",
                },
                execute=train_simulator_future_failure_forecast,
            )
            await prediction_engine.refresh()
        except Exception:
            logger.exception(
                "Could not automatically train the simulated live failure forecast."
            )
    health_tracker = HealthIndexTracker(state_loader=load_latest_health_state)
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
        machine_status_observer=record_machine_operating_status,
    )
    raw_ingestion = RawTelemetryIngestionService(
        lambda machine_id: machine_id in registered_machine_ids,
    )
    prediction_scheduler = PredictionScheduler(
        sensor_processor,
        prediction_engine,
        health_tracker=health_tracker,
        interval_seconds=PREDICTION_INTERVAL_SECONDS,
        publish=streaming_event_hub.publish,
        on_prediction=alert_service.process_prediction,
        on_prediction_error=alert_service.process_prediction_error,
        persist=lambda result: persist_streaming_result(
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
    else:
        simulator.set_publisher(ingestion.ingest_simulated)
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
    sensor_storage_lock = asyncio.Lock()
    application.state.sensor_storage_lock = sensor_storage_lock
    if simulator_autostart_enabled():
        await simulator.start()
        await asyncio.to_thread(
            update_machine_runtime_statuses,
            simulator.status()["machines"],
        )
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
            coordination_lock=sensor_storage_lock,
        ),
        name="streaming-storage-worker",
    )
    live_cleanup_stop_event = asyncio.Event()
    live_cleanup_task = asyncio.create_task(
        run_live_storage_cleanup(
            live_cleanup_stop_event,
            simulator,
        ),
        name="live-storage-cleanup",
    )
    await prediction_scheduler.start()
    try:
        yield
    finally:
        live_cleanup_stop_event.set()
        await live_cleanup_task
        alert_stop_event.set()
        await alert_task
        await simulator.shutdown()
        await asyncio.to_thread(
            update_machine_runtime_statuses,
            simulator.status()["machines"],
        )
        if mqtt_bridge is not None:
            await mqtt_bridge.stop()
        await prediction_scheduler.stop()
        sensor_processor.flush_minute_summaries()
        storage_stop_event.set()
        await storage_task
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
app.include_router(records_router)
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
async def train_rul(
    request: RULTrainRequest,
    http_request: Request,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
) -> dict:
    require_dataset_workflow_scope(request.dataset_id, OPERATIONS_SCOPE)
    result = await asyncio.to_thread(
        run_recorded_training,
        training_job_id=idempotency_key,
        model_type="rul_regression",
        algorithm=request.algorithm,
        dataset_id=request.dataset_id,
        training_config={
            "source_mode": "rul",
            "request": request.model_dump(mode="json"),
        },
        execute=lambda: train_rul_model(request),
    )
    prediction_engine = getattr(http_request.app.state, "prediction_engine", None)
    if prediction_engine is not None:
        await prediction_engine.refresh()
    return result


@app.post("/api/simulator/rul-training-data/generate")
async def generate_simulator_rul_training_data(http_request: Request) -> dict:
    result = await asyncio.to_thread(generate_simulator_rul_training_dataset)
    prediction_engine = getattr(http_request.app.state, "prediction_engine", None)
    if prediction_engine is not None:
        await prediction_engine.refresh()
    return result


@app.post("/api/simulator/failure-classifier/train")
async def train_simulator_failure_classifier_endpoint(
    http_request: Request,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
) -> dict:
    dataset = await asyncio.to_thread(ensure_simulator_failure_training_dataset)
    require_dataset_workflow_scope(dataset["id"], LIVE_MONITORING_SCOPE)
    training_request = TrainRequest(
        dataset_id=dataset["id"],
        algorithm="logistic_regression",
        test_size=0.2,
        random_state=42,
    )
    training = await asyncio.to_thread(
        run_recorded_training,
        training_job_id=idempotency_key,
        model_type="classification",
        algorithm=training_request.algorithm,
        dataset_id=dataset["id"],
        training_config={
            "source_mode": "simulator_failure_classifier",
            "workflow_scope": LIVE_MONITORING_SCOPE,
            "request": training_request.model_dump(mode="json"),
        },
        execute=lambda: train_simulator_failure_classifier(
            dataset["id"],
            dataset["failure_prevalence"],
        ),
    )
    prediction_engine = getattr(http_request.app.state, "prediction_engine", None)
    if prediction_engine is not None:
        await prediction_engine.refresh()
    return {"dataset": dataset, "training": training}


@app.post("/api/simulator/rul/train")
async def train_simulator_rul(
    http_request: Request,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
) -> dict:
    dataset = await asyncio.to_thread(generate_simulator_rul_training_dataset)
    require_dataset_workflow_scope(dataset["id"], LIVE_MONITORING_SCOPE)
    training_request = RULTrainRequest(
        dataset_id=dataset["id"],
        asset_column="Machine_ID",
        time_column="Cycle",
        target_column="RUL_cycles",
        target_unit="cycles",
        algorithm="random_forest_regressor",
        test_size=0.25,
        random_state=42,
    )
    result = await asyncio.to_thread(
        run_recorded_training,
        training_job_id=idempotency_key,
        model_type="rul_regression",
        algorithm=training_request.algorithm,
        dataset_id=dataset["id"],
        training_config={
            "source_mode": "simulator_rul",
            "workflow_scope": LIVE_MONITORING_SCOPE,
            "request": training_request.model_dump(mode="json"),
        },
        execute=lambda: train_rul_model(training_request),
    )
    prediction_engine = getattr(http_request.app.state, "prediction_engine", None)
    if prediction_engine is not None:
        await prediction_engine.refresh()
    return {"dataset": dataset, "training": result}


@app.post("/api/rul/predict")
def predict_rul_endpoint(request: RULPredictionRequest) -> dict:
    require_dataset_workflow_scope(request.dataset_id, OPERATIONS_SCOPE)
    return predict_rul(request)


@app.post("/api/rul/predict/dataset")
def predict_rul_dataset_endpoint(request: RULDatasetPredictionRequest) -> dict:
    require_dataset_workflow_scope(request.dataset_id, OPERATIONS_SCOPE)
    return predict_rul_dataset(request)


@app.post("/api/rul/predict/dataset-tail")
def predict_rul_dataset_tail_endpoint(request: RULDatasetPredictionRequest) -> dict:
    require_dataset_workflow_scope(request.dataset_id, OPERATIONS_SCOPE)
    return predict_rul_dataset_tail(request)


@app.get("/api/datasets/{dataset_id}/analysis")
def dataset_analysis(dataset_id: int) -> dict:
    require_dataset_workflow_scope(dataset_id, OPERATIONS_SCOPE)
    return analyze_dataset(dataset_id)


@app.get("/api/datasets/{dataset_id}/future-failure-forecast/readiness")
def future_failure_forecast_readiness(dataset_id: int) -> dict:
    require_dataset_workflow_scope(dataset_id, OPERATIONS_SCOPE)
    return get_future_failure_forecast_readiness(dataset_id)


@app.get("/api/datasets/{dataset_id}/mapping-recommendation")
def dataset_mapping_recommendation(dataset_id: int, task: str = "rul") -> dict:
    if task not in {"rul", "classification", "future_failure"}:
        raise HTTPException(status_code=422, detail="task must be rul, classification, or future_failure.")
    require_dataset_workflow_scope(dataset_id, OPERATIONS_SCOPE)
    return recommend_dataset_configuration(dataset_id, task)


@app.post("/api/failure-forecasts/train")
async def train_future_failure_forecast(
    payload: FailureForecastTrainRequest,
    http_request: Request,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
) -> dict:
    require_dataset_workflow_scope(payload.dataset_id, OPERATIONS_SCOPE)
    result = await asyncio.to_thread(
        run_recorded_training,
        training_job_id=idempotency_key,
        model_type="future_failure_forecast",
        algorithm=payload.algorithm,
        dataset_id=payload.dataset_id,
        training_config={
            "source_mode": "direct",
            "request": payload.model_dump(mode="json"),
        },
        execute=lambda: train_future_failure_forecasts(payload),
    )
    prediction_engine = getattr(http_request.app.state, "prediction_engine", None)
    if prediction_engine is not None:
        await prediction_engine.refresh()
    return result


@app.get("/api/datasets/{dataset_id}/future-failure-risk")
def future_failure_risk(
    dataset_id: int,
    horizon: float = 1,
    horizon_unit: str = "cycles",
) -> dict:
    require_dataset_workflow_scope(dataset_id, OPERATIONS_SCOPE)
    if horizon_unit not in {"cycles", "hours"}:
        raise HTTPException(
            status_code=422,
            detail="horizon_unit must be cycles or hours.",
        )
    return predict_latest_future_failure(
        dataset_id,
        horizon=horizon,
        horizon_unit=horizon_unit,
    )


@app.post("/api/failure-forecasts/train-from-rul")
async def train_future_failure_forecast_from_rul(
    payload: FailureForecastTrainRequest,
    http_request: Request,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
) -> dict:
    require_dataset_workflow_scope(payload.dataset_id, OPERATIONS_SCOPE)
    result = await asyncio.to_thread(
        run_recorded_training,
        training_job_id=idempotency_key,
        model_type="future_failure_forecast",
        algorithm=payload.algorithm,
        dataset_id=payload.dataset_id,
        training_config={
            "source_mode": "from_rul",
            "request": payload.model_dump(mode="json"),
        },
        execute=lambda: train_future_failure_from_rul(payload),
    )
    prediction_engine = getattr(http_request.app.state, "prediction_engine", None)
    if prediction_engine is not None:
        await prediction_engine.refresh()
    return result


@app.post("/api/simulator/failure-forecast/train")
async def train_simulator_failure_forecast(
    http_request: Request,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
) -> dict:
    result = await asyncio.to_thread(
        run_recorded_training,
        training_job_id=idempotency_key,
        model_type="future_failure_forecast",
        algorithm="logistic_regression",
        dataset_id=None,
        training_config={
            "source_mode": "simulator",
            "request": {},
            "trigger": "user_requested",
        },
        execute=train_simulator_future_failure_forecast,
    )
    prediction_engine = getattr(http_request.app.state, "prediction_engine", None)
    if prediction_engine is not None:
        await prediction_engine.refresh()
    return result


@app.put("/api/datasets/{dataset_id}/configuration")
async def dataset_configuration(
    dataset_id: int,
    request: DatasetConfigurationRequest,
    http_request: Request,
) -> dict:
    require_dataset_workflow_scope(dataset_id, OPERATIONS_SCOPE)
    await asyncio.to_thread(save_dataset_configuration, dataset_id, request)
    prediction_engine = getattr(http_request.app.state, "prediction_engine", None)
    if prediction_engine is not None:
        await prediction_engine.refresh()
    return await asyncio.to_thread(analyze_dataset, dataset_id)


@app.get("/api/datasets")
def datasets(workflow_scope: str | None = None) -> list[dict]:
    if workflow_scope is not None and workflow_scope not in WORKFLOW_SCOPES:
        raise HTTPException(
            status_code=422,
            detail=f"workflow_scope must be one of {sorted(WORKFLOW_SCOPES)}.",
        )
    return list_datasets(workflow_scope=workflow_scope)


@app.delete("/api/datasets/{dataset_id}")
async def remove_dataset(dataset_id: int, http_request: Request) -> dict:
    result = await asyncio.to_thread(archive_uploaded_dataset, dataset_id)
    prediction_engine = getattr(http_request.app.state, "prediction_engine", None)
    if prediction_engine is not None:
        await prediction_engine.refresh()
    return result


@app.post("/api/datasets/upload")
def upload_csv(
    file: UploadFile = File(...),
) -> dict:
    return upload_dataset(file)


@app.get("/api/overview")
def overview(dataset_id: int | None = None) -> dict:
    return get_overview(dataset_id)


@app.get("/api/preprocessing")
def preprocessing(dataset_id: int | None = None) -> dict:
    return get_preprocessing_summary(dataset_id)


@app.get("/api/experiments")
def experiments() -> list[dict]:
    return get_experiments()


@app.post("/api/train")
async def train(
    http_request: Request,
    dataset_id: int | None = None,
    algorithm: str = "logistic_regression",
    test_size: float = 0.2,
    random_state: int = 42,
    feature_set: FeatureEngineeringMode = "baseline",
    request: TrainRequest | None = None,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
) -> dict:
    if request is not None:
        dataset_id = request.dataset_id if request.dataset_id is not None else dataset_id
        algorithm = request.algorithm
        test_size = request.test_size
        random_state = request.random_state
        feature_set = request.feature_set
    if dataset_id is not None:
        require_dataset_workflow_scope(dataset_id, OPERATIONS_SCOPE)
    training_config = {
        "source_mode": "classification",
        "request": {
            "dataset_id": dataset_id,
            "algorithm": algorithm,
            "test_size": test_size,
            "random_state": random_state,
            "feature_set": feature_set,
        },
    }
    result = await asyncio.to_thread(
        run_recorded_training,
        training_job_id=idempotency_key,
        model_type="classification",
        algorithm=algorithm,
        dataset_id=dataset_id,
        training_config=training_config,
        execute=lambda: train_model(
            dataset_id,
            algorithm,
            test_size,
            random_state,
            feature_set,
        ),
    )
    prediction_engine = getattr(http_request.app.state, "prediction_engine", None)
    if prediction_engine is not None:
        await prediction_engine.refresh()
    return result


@app.post("/api/evaluate")
def evaluate(
    experiment_id: int,
    dataset_id: int,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
) -> dict:
    return run_recorded_training(
        training_job_id=idempotency_key,
        model_type="model_evaluation",
        algorithm="model evaluation",
        dataset_id=dataset_id,
        training_config={
            "source_mode": "evaluation",
            "request": {
                "experiment_id": experiment_id,
                "dataset_id": dataset_id,
            },
        },
        execute=lambda: evaluate_model(experiment_id, dataset_id),
    )


@app.post("/api/predict")
def predict(payload: PredictionRequest) -> dict:
    return predict_with_latest_model(payload)


@app.get("/api/predictions")
def predictions(limit: int = 50) -> list[dict]:
    return get_predictions(limit)
