import asyncio
import csv
import io
import json
import logging
import os
import shutil
import sqlite3
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from sqlalchemy import and_, exists, func, inspect, or_, text

from app.core.config import (
    ARTIFACTS_DIR,
    DATABASE_BACKUP_DIR,
    DATABASE_PATH,
    DIAGNOSTIC_RETENTION_DAYS,
    DRIFT_FEED_DIR,
    LOW_DISK_SPACE_WARNING_BYTES,
    RAILWAY_ENVIRONMENT,
    REPORTS_DIR,
    SIMULATOR_HISTORY_RETENTION_HOURS,
    UPLOADED_DATA_DIR,
)
from app.database import SessionLocal, engine
from app.models import (
    DiagnosticReadingRecord,
    MachineHealthRecord,
    MachineAlertRecord,
    MachineRecord,
    RawSensorReadingRecord,
    PredictionRecord,
    SensorSummaryRecord,
    StreamingPredictionRecord,
    StreamingSessionRecord,
)

router = APIRouter(tags=["streaming-storage"])
logger = logging.getLogger(__name__)


def _as_utc(value: datetime | str | None) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, str):
        value = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if value.tzinfo is None or value.utcoffset() is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _finish_machine_run(record: MachineRecord, ended_at: datetime) -> None:
    started_at = _as_utc(record.current_run_started_at)
    if started_at is not None:
        duration = max(0.0, (ended_at - started_at).total_seconds())
        record.cumulative_runtime_seconds = float(
            record.cumulative_runtime_seconds or 0.0
        ) + duration
        record.current_run_started_at = None


def _apply_machine_operating_status(
    record: MachineRecord,
    operating_status: str,
    observed_at: datetime,
) -> None:
    last_update = _as_utc(record.runtime_updated_at)
    if last_update is not None and observed_at < last_update:
        return

    was_running = record.current_run_started_at is not None
    is_running = operating_status == "running"
    if was_running and not is_running:
        _finish_machine_run(record, observed_at)
    elif is_running and not was_running:
        record.current_run_started_at = observed_at

    record.operating_status = operating_status
    record.runtime_updated_at = observed_at


def recover_interrupted_machine_runtimes() -> int:
    db = SessionLocal()
    recovered = 0
    now = datetime.now(timezone.utc)
    try:
        records = db.query(MachineRecord).all()
        for record in records:
            if record.current_run_started_at is not None:
                last_update = _as_utc(record.runtime_updated_at)
                started_at = _as_utc(record.current_run_started_at)
                _finish_machine_run(record, last_update or started_at or now)
                recovered += 1
            if record.operating_status == "running":
                record.operating_status = (
                    "registered" if record.data_source == "mqtt" else "stopped"
                )
            record.runtime_updated_at = now
        db.commit()
        return recovered
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def register_machines(machine_statuses: list[dict]) -> None:
    db = SessionLocal()
    try:
        observed_at = datetime.now(timezone.utc)
        for machine in machine_statuses:
            record = db.get(MachineRecord, machine["machine_id"])
            if record is None:
                record = MachineRecord(machine_id=machine["machine_id"])
                db.add(record)
            record.name = machine.get("name")
            record.equipment_type = machine.get("equipment_type")
            record.location = machine.get("location")
            record.machine_type = machine.get("machine_type")
            record.data_source = "simulated"
            _apply_machine_operating_status(record, machine["state"], observed_at)
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def update_machine_runtime_statuses(
    machine_statuses: list[dict],
    *,
    observed_at: datetime | None = None,
    default_data_source: str = "simulated",
) -> None:
    timestamp = _as_utc(observed_at) or datetime.now(timezone.utc)
    db = SessionLocal()
    try:
        for machine in machine_statuses:
            machine_id = machine["machine_id"]
            record = db.get(MachineRecord, machine_id)
            if record is None:
                record = MachineRecord(
                    machine_id=machine_id,
                    data_source=machine.get("data_source", default_data_source),
                )
                db.add(record)
            _apply_machine_operating_status(record, machine["state"], timestamp)
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def record_machine_operating_status(
    machine_id: str,
    operating_status: str,
    observed_at: datetime,
    data_source: str,
) -> None:
    update_machine_runtime_statuses(
        [{
            "machine_id": machine_id,
            "state": operating_status,
            "data_source": data_source,
        }],
        observed_at=observed_at,
        default_data_source=data_source,
    )


def get_machine_runtime_status(machine_ids: list[str]) -> dict[str, dict]:
    if not machine_ids:
        return {}
    db = SessionLocal()
    try:
        records = (
            db.query(MachineRecord)
            .filter(MachineRecord.machine_id.in_(machine_ids))
            .all()
        )
        return {
            record.machine_id: {
                "current_run_started_at": (
                    _as_utc(record.current_run_started_at).isoformat().replace(
                        "+00:00", "Z"
                    )
                    if record.current_run_started_at is not None
                    else None
                ),
                "cumulative_runtime_seconds": float(
                    record.cumulative_runtime_seconds or 0.0
                ),
            }
            for record in records
        }
    finally:
        db.close()


def cleanup_old_simulator_history(
    retention_hours: float = SIMULATOR_HISTORY_RETENTION_HOURS,
) -> dict[str, int]:
    if retention_hours < 0.25:
        raise ValueError("Simulator history retention cannot be below 0.25 hours")

    cutoff = (
        datetime.now(timezone.utc)
        - timedelta(hours=retention_hours)
    ).replace(tzinfo=None)
    db = SessionLocal()
    try:
        def delete_expired_history(
            model,
            timestamp_column,
            source_column=None,
            machine_source: bool = False,
        ) -> int:
            latest_query = db.query(
                model.machine_id.label("machine_id"),
                func.max(timestamp_column).label("latest_timestamp"),
            )
            delete_query = db.query(model)
            latest_ids_query = db.query(model.id)
            if machine_source:
                latest_query = latest_query.join(
                    MachineRecord,
                    MachineRecord.machine_id == model.machine_id,
                )
                latest_ids_query = latest_ids_query.join(
                    MachineRecord,
                    MachineRecord.machine_id == model.machine_id,
                )
                simulated_machine_ids = db.query(MachineRecord.machine_id).filter(
                    MachineRecord.data_source == "simulated"
                )
                delete_query = delete_query.filter(
                    model.machine_id.in_(simulated_machine_ids)
                )
            if source_column is not None:
                latest_query = latest_query.filter(source_column == "simulated")
                delete_query = delete_query.filter(source_column == "simulated")
                latest_ids_query = latest_ids_query.filter(
                    source_column == "simulated"
                )
            if machine_source:
                latest_query = latest_query.filter(
                    MachineRecord.data_source == "simulated"
                )
                latest_ids_query = latest_ids_query.filter(
                    MachineRecord.data_source == "simulated"
                )
            latest_timestamps = latest_query.group_by(model.machine_id).subquery()
            latest_ids = latest_ids_query.join(
                latest_timestamps,
                and_(
                    model.machine_id == latest_timestamps.c.machine_id,
                    timestamp_column == latest_timestamps.c.latest_timestamp,
                ),
            )
            return delete_query.filter(
                timestamp_column < cutoff,
                ~model.id.in_(latest_ids),
            ).delete(synchronize_session=False)

        removed = {
            "raw_sensor_readings": delete_expired_history(
                RawSensorReadingRecord,
                RawSensorReadingRecord.reading_timestamp,
                source_column=RawSensorReadingRecord.data_source,
            ),
            "streaming_predictions": delete_expired_history(
                StreamingPredictionRecord,
                StreamingPredictionRecord.prediction_timestamp,
                source_column=StreamingPredictionRecord.data_source,
            ),
            "machine_health": delete_expired_history(
                MachineHealthRecord,
                MachineHealthRecord.observation_timestamp,
                source_column=MachineHealthRecord.data_source,
            ),
            "sensor_summaries": delete_expired_history(
                SensorSummaryRecord,
                SensorSummaryRecord.interval_end,
                machine_source=True,
            ),
        }
        db.commit()
        return removed
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def clear_machine_history(machine_ids: list[str]) -> dict[str, int]:
    selected_ids = tuple(dict.fromkeys(machine_ids))
    if not selected_ids:
        raise ValueError("At least one machine ID is required.")

    db = SessionLocal()
    now = datetime.now(timezone.utc)
    try:
        removed = {
            "diagnostic_readings": db.query(DiagnosticReadingRecord)
            .filter(DiagnosticReadingRecord.machine_id.in_(selected_ids))
            .delete(synchronize_session=False),
            "machine_alerts": db.query(MachineAlertRecord)
            .filter(MachineAlertRecord.machine_id.in_(selected_ids))
            .delete(synchronize_session=False),
            "raw_sensor_readings": db.query(RawSensorReadingRecord)
            .filter(RawSensorReadingRecord.machine_id.in_(selected_ids))
            .delete(synchronize_session=False),
            "sensor_summaries": db.query(SensorSummaryRecord)
            .filter(SensorSummaryRecord.machine_id.in_(selected_ids))
            .delete(synchronize_session=False),
            "streaming_predictions": db.query(StreamingPredictionRecord)
            .filter(StreamingPredictionRecord.machine_id.in_(selected_ids))
            .delete(synchronize_session=False),
            "machine_health": db.query(MachineHealthRecord)
            .filter(MachineHealthRecord.machine_id.in_(selected_ids))
            .delete(synchronize_session=False),
        }
        machine_records = (
            db.query(MachineRecord)
            .filter(MachineRecord.machine_id.in_(selected_ids))
            .all()
        )
        for record in machine_records:
            record.operating_status = "stopped"
            record.current_run_started_at = None
            record.cumulative_runtime_seconds = 0.0
            record.runtime_updated_at = now
        db.commit()
        return removed
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


@router.get("/api/machines")
def machine_registry(request: Request) -> list[dict]:
    db = SessionLocal()
    try:
        records = db.query(MachineRecord).order_by(MachineRecord.machine_id).all()
        return [
            {
                "machine_id": record.machine_id,
                "name": record.name,
                "equipment_type": record.equipment_type,
                "location": record.location,
                "machine_type": record.machine_type,
                "data_source": record.data_source,
                "operating_status": record.operating_status,
                "current_run_started_at": (
                    _as_utc(record.current_run_started_at).isoformat().replace(
                        "+00:00", "Z"
                    )
                    if record.current_run_started_at is not None
                    else None
                ),
                "cumulative_runtime_seconds": float(
                    record.cumulative_runtime_seconds or 0.0
                ),
            }
            for record in records
        ]
    finally:
        db.close()


def register_mqtt_machines(machine_ids: tuple[str, ...]) -> None:
    db = SessionLocal()
    try:
        for machine_id in machine_ids:
            record = db.get(MachineRecord, machine_id)
            if record is None:
                record = MachineRecord(
                    machine_id=machine_id,
                    data_source="mqtt",
                    operating_status="registered",
                )
                db.add(record)
            else:
                record.data_source = "mqtt"
                if record.operating_status == "stopped":
                    record.operating_status = "registered"
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def start_streaming_session(
    *,
    data_source: str,
    configuration: dict,
) -> str:
    session_id = str(uuid4())
    db = SessionLocal()
    try:
        db.add(
            StreamingSessionRecord(
                id=session_id,
                data_source=data_source,
                status="running",
                configuration_json=json.dumps(
                    configuration,
                    allow_nan=False,
                    separators=(",", ":"),
                ),
            )
        )
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()
    return session_id


def finish_streaming_session(session_id: str, *, status: str = "stopped") -> None:
    db = SessionLocal()
    try:
        session = db.get(StreamingSessionRecord, session_id)
        if session is None:
            raise LookupError(f"Streaming session {session_id} was not found.")
        session.status = status
        session.ended_at = datetime.now(timezone.utc)
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def persist_streaming_result(
    result: dict,
    *,
    session_id: str,
    persist_prediction: bool = True,
    persist_health: bool = True,
) -> int | None:
    prediction_completed = (
        persist_prediction
        and result.get("prediction_status") == "completed"
    )
    health = result.get("health")
    health_status = health.get("status") if isinstance(health, dict) else None
    health_available = (
        persist_health
        and health_status in {
            "calibrating",
            "completed",
            "insufficient_data",
            "error",
        }
    )
    if not prediction_completed and not health_available:
        return None

    failure = result.get("failure_prediction", {})
    experiment_id = failure.get("experiment_id")
    db = SessionLocal()
    try:
        prediction_id = None
        if prediction_completed:
            prediction_record = StreamingPredictionRecord(
                session_id=session_id,
                machine_id=result["machine_id"],
                sequence_number=int(result["sequence_number"]),
                prediction_timestamp=datetime.fromisoformat(
                    result["prediction_timestamp"]
                ),
                experiment_id=experiment_id,
                dataset_id=failure.get("dataset_id"),
                data_source=result["data_source"],
                prediction_status=result["prediction_status"],
                failure_probability=failure.get("probability"),
                risk_category=failure.get("risk_category"),
                anomaly_score=result.get("anomaly_detection", {}).get("score"),
                forecast_json=json.dumps(
                    result.get("forecasting"),
                    allow_nan=False,
                    separators=(",", ":"),
                ),
                rul_estimate=result.get("rul", {}).get("estimate"),
                rul_status=result.get("rul", {}).get("status"),
                model_version=failure.get("model_version"),
                result_json=json.dumps(
                    result,
                    allow_nan=False,
                    separators=(",", ":"),
                ),
            )
            db.add(prediction_record)
            db.flush()
            prediction_id = prediction_record.id

        health_id = None
        if health_available:
            public_health = {
                key: value
                for key, value in health.items()
                if key != "state"
            }
            health_record = MachineHealthRecord(
                session_id=session_id,
                machine_id=result["machine_id"],
                sequence_number=int(result["sequence_number"]),
                observation_timestamp=datetime.fromisoformat(
                    health["observation_timestamp"]
                ),
                data_source=health["data_source"],
                status=health_status,
                health_index=health.get("health_index"),
                raw_health_index=health.get("raw_health_index"),
                previous_health_index=health.get("previous_health_index"),
                degradation_rate=health.get("degradation_rate"),
                degradation_rate_change=health.get("degradation_rate_change"),
                degradation_trend=health.get("degradation_trend"),
                baseline_status=health.get("baseline_status"),
                method=health.get("method"),
                model_version=health.get("model_version"),
                reliability=health.get("reliability"),
                observation_json=json.dumps(
                    public_health,
                    allow_nan=False,
                    separators=(",", ":"),
                ),
                state_json=json.dumps(
                    health.get("state") or {},
                    allow_nan=False,
                    separators=(",", ":"),
                ),
            )
            db.add(health_record)
            db.flush()
            health_id = health_record.id

        db.commit()
        if prediction_id is not None:
            return prediction_id
        return health_id
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def persist_completed_prediction(
    result: dict,
    *,
    session_id: str,
) -> int | None:
    return persist_streaming_result(
        result,
        session_id=session_id,
        persist_prediction=True,
        persist_health=False,
    )


def persist_minute_summary(summary: dict, *, session_id: str | None = None) -> int:
    interval_start = datetime.fromisoformat(summary["interval_start"])
    interval_end = datetime.fromisoformat(summary["interval_end"])
    summary_document = dict(summary)
    if session_id is not None:
        summary_document["source_session_ids"] = [session_id]
    db = SessionLocal()
    try:
        record = (
            db.query(SensorSummaryRecord)
            .filter(
                SensorSummaryRecord.machine_id == summary["machine_id"],
                SensorSummaryRecord.interval_start == interval_start,
            )
            .first()
        )
        if record is None:
            record = SensorSummaryRecord(
                machine_id=summary["machine_id"],
                session_id=session_id,
                interval_start=interval_start,
                interval_end=interval_end,
                valid_measurements=summary_document["valid_measurements"],
                summary_json=json.dumps(
                    summary_document,
                    allow_nan=False,
                    separators=(",", ":"),
                ),
            )
            db.add(record)
        else:
            existing = json.loads(record.summary_json)
            source_session_ids = existing.get("source_session_ids", [])
            if session_id is not None and session_id in source_session_ids:
                return record.id
            merged = _merge_minute_summaries(existing, summary_document)
            merged["source_session_ids"] = list(
                dict.fromkeys(source_session_ids + summary_document.get("source_session_ids", []))
            )
            existing_end = record.interval_end
            if existing_end.tzinfo is None:
                existing_end = existing_end.replace(tzinfo=timezone.utc)
            record.interval_end = max(existing_end, interval_end)
            record.valid_measurements = merged["valid_measurements"]
            record.summary_json = json.dumps(
                merged,
                allow_nan=False,
                separators=(",", ":"),
            )
        db.commit()
        db.refresh(record)
        return record.id
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def cleanup_expired_diagnostics(*, now: datetime | None = None) -> int:
    current_time = now or datetime.now(timezone.utc)
    cutoff = current_time - timedelta(days=DIAGNOSTIC_RETENTION_DAYS)
    db = SessionLocal()
    try:
        unresolved_alert = exists().where(
            MachineAlertRecord.id == DiagnosticReadingRecord.alert_id,
            MachineAlertRecord.status.in_(("open", "acknowledged")),
        )
        removed = (
            db.query(DiagnosticReadingRecord)
            .filter(
                or_(
                    DiagnosticReadingRecord.expires_at <= current_time,
                    (
                        DiagnosticReadingRecord.expires_at.is_(None)
                        & (DiagnosticReadingRecord.captured_at <= cutoff)
                    ),
                )
            )
            .filter(~unresolved_alert)
            .delete(synchronize_session=False)
        )
        db.commit()
        if removed:
            logger.info("Removed expired diagnostic readings", extra={"removed": removed})
        return removed
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


async def run_sensor_storage_worker(
    sensor_processor,
    session_id: str,
    stop_event: asyncio.Event,
    *,
    interval_seconds: float,
    coordination_lock: asyncio.Lock | None = None,
) -> None:
    shutdown_failures = 0
    last_cleanup = 0.0
    loop = asyncio.get_running_loop()
    while True:
        failed = False
        if coordination_lock is None:
            summaries = sensor_processor.pending_minute_summaries()
            for summary in summaries:
                try:
                    await asyncio.to_thread(
                        persist_minute_summary,
                        summary,
                        session_id=session_id,
                    )
                except Exception:
                    failed = True
                    logger.exception(
                        "Could not persist minute summary for machine %s",
                        summary["machine_id"],
                    )
                    continue
                sensor_processor.acknowledge_minute_summary(
                    summary["machine_id"],
                    datetime.fromisoformat(summary["interval_start"]),
                )
        else:
            async with coordination_lock:
                summaries = sensor_processor.pending_minute_summaries()
                for summary in summaries:
                    try:
                        await asyncio.to_thread(
                            persist_minute_summary,
                            summary,
                            session_id=session_id,
                        )
                    except Exception:
                        failed = True
                        logger.exception(
                            "Could not persist minute summary for machine %s",
                            summary["machine_id"],
                        )
                        continue
                    sensor_processor.acknowledge_minute_summary(
                        summary["machine_id"],
                        datetime.fromisoformat(summary["interval_start"]),
                    )

        if loop.time() - last_cleanup >= 3600:
            try:
                await asyncio.to_thread(cleanup_expired_diagnostics)
            except Exception:
                logger.exception("Scheduled diagnostic cleanup failed.")
            last_cleanup = loop.time()

        if stop_event.is_set():
            if not sensor_processor.pending_minute_summaries():
                return
            shutdown_failures = shutdown_failures + 1 if failed else 0
            if shutdown_failures >= 3:
                logger.error(
                    "Could not persist all minute summaries during shutdown; "
                    "unpersisted summaries remain in memory until process exit."
                )
                return
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=interval_seconds)
        except TimeoutError:
            continue


def _merge_minute_summaries(left: dict, right: dict) -> dict:
    left_count = left["valid_measurements"]
    right_count = right["valid_measurements"]
    total = left_count + right_count
    merged = dict(left)
    merged["valid_measurements"] = total
    merged["interval_end"] = max(left["interval_end"], right["interval_end"])
    merged_sensors = {}
    for field_name, left_sensor in left["sensors"].items():
        right_sensor = right["sensors"][field_name]
        left_mean = left_sensor["average"]
        right_mean = right_sensor["average"]
        average = (left_mean * left_count + right_mean * right_count) / total
        left_variance = left_sensor["standard_deviation"] ** 2
        right_variance = right_sensor["standard_deviation"] ** 2
        variance = (
            left_count * (left_variance + (left_mean - average) ** 2)
            + right_count * (right_variance + (right_mean - average) ** 2)
        ) / total
        first_value = left_sensor.get("first_value", right_sensor.get("first_value"))
        last_value = right_sensor.get("last_value", left_sensor.get("last_value"))
        interval_start = datetime.fromisoformat(merged["interval_start"])
        interval_end = datetime.fromisoformat(merged["interval_end"])
        elapsed = (interval_end - interval_start).total_seconds()
        merged_sensors[field_name] = {
            "minimum": min(left_sensor["minimum"], right_sensor["minimum"]),
            "maximum": max(left_sensor["maximum"], right_sensor["maximum"]),
            "average": average,
            "standard_deviation": variance**0.5,
            "trend_per_second": (
                (last_value - first_value) / elapsed
                if elapsed > 0
                else None
            ),
            "first_value": first_value,
            "last_value": last_value,
        }
    merged["sensors"] = merged_sensors
    return merged


def create_database_backup() -> Path:
    if not DATABASE_PATH.is_file():
        raise FileNotFoundError(f"Database does not exist: {DATABASE_PATH}")
    DATABASE_BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    destination = DATABASE_BACKUP_DIR / f"ironpulse-{timestamp}-{uuid4().hex[:8]}.sqlite3"
    temporary = destination.with_suffix(".sqlite3.tmp")
    source_connection = sqlite3.connect(str(DATABASE_PATH))
    backup_connection = sqlite3.connect(str(temporary))
    try:
        source_connection.backup(backup_connection)
        backup_connection.commit()
        check = backup_connection.execute("PRAGMA integrity_check").fetchone()
        if check is None or check[0] != "ok":
            raise sqlite3.DatabaseError("Database backup failed its integrity check.")
        backup_connection.close()
        backup_connection = None
        os.replace(temporary, destination)
        return destination
    except Exception:
        if temporary.exists():
            temporary.unlink()
        raise
    finally:
        source_connection.close()
        if backup_connection is not None:
            backup_connection.close()


def restore_database_backup(backup_path: str | Path) -> Path:
    source_path = Path(backup_path).resolve(strict=True)
    active_path = DATABASE_PATH.resolve()
    if source_path == active_path:
        raise ValueError("The active database cannot be used as its own restore source.")
    if not DATABASE_PATH.is_file():
        raise FileNotFoundError(f"Active database does not exist: {DATABASE_PATH}")

    check_connection = sqlite3.connect(f"file:{source_path.as_posix()}?mode=ro", uri=True)
    try:
        check = check_connection.execute("PRAGMA integrity_check").fetchone()
        if check is None or check[0] != "ok":
            raise sqlite3.DatabaseError("Restore source failed its integrity check.")
    finally:
        check_connection.close()

    create_database_backup()
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        prefix=f".{DATABASE_PATH.stem}-",
        suffix=".restore",
        dir=DATABASE_PATH.parent,
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
    source_connection = sqlite3.connect(f"file:{source_path.as_posix()}?mode=ro", uri=True)
    restore_connection = sqlite3.connect(str(temporary))
    try:
        source_connection.backup(restore_connection)
        restore_connection.commit()
        engine.dispose()
        restore_connection.close()
        restore_connection = None
        os.replace(temporary, DATABASE_PATH)
        return DATABASE_PATH
    except Exception:
        if temporary.exists():
            temporary.unlink()
        raise
    finally:
        source_connection.close()
        if restore_connection is not None:
            restore_connection.close()


def prediction_history_csv() -> str:
    db = SessionLocal()
    try:
        legacy_records = (
            db.query(PredictionRecord)
            .order_by(PredictionRecord.created_at, PredictionRecord.id)
            .all()
        )
        streaming_records = (
            db.query(StreamingPredictionRecord)
            .order_by(
                StreamingPredictionRecord.prediction_timestamp,
                StreamingPredictionRecord.id,
            )
            .all()
        )
        output = io.StringIO(newline="")
        writer = csv.writer(output)
        writer.writerow(
            [
                "prediction_id",
                "machine_id",
                "prediction_timestamp",
                "experiment_id",
                "dataset_id",
                "model_version",
                "failure_probability",
                "predicted_class",
                "risk_category",
                "data_source",
                "input_features",
                "health_index",
                "degradation_rate",
                "degradation_trend",
                "health_status",
                "health_reliability",
            ]
        )
        for record in legacy_records:
            details = json.loads(record.input_json)
            experiment = record.experiment
            writer.writerow(
                [
                    record.id,
                    details.get("machine_id", ""),
                    details.get("prediction_timestamp", record.created_at.isoformat()),
                    record.experiment_id,
                    experiment.dataset_id,
                    experiment.model_version,
                    record.failure_probability,
                    record.predicted_class,
                    record.risk_category,
                    details.get("data_source", ""),
                    json.dumps(
                        details.get("features", details),
                        ensure_ascii=True,
                        sort_keys=True,
                    ),
                    "",
                    "",
                    "",
                    "",
                    "",
                ]
            )
        for record in streaming_records:
            result = json.loads(record.result_json)
            health = result.get("health", {})
            writer.writerow(
                [
                    record.id,
                    record.machine_id,
                    record.prediction_timestamp.isoformat(),
                    record.experiment_id or "",
                    record.dataset_id or "",
                    record.model_version or "",
                    record.failure_probability,
                    result.get("failure_prediction", {}).get("predicted_class", ""),
                    record.risk_category or "",
                    record.data_source,
                    json.dumps(
                        result.get("input_features", {}),
                        ensure_ascii=True,
                        sort_keys=True,
                    ),
                    health.get("health_index", ""),
                    health.get("degradation_rate", ""),
                    health.get("degradation_trend", ""),
                    health.get("status", ""),
                    health.get("reliability", ""),
                ]
            )
        return output.getvalue()
    finally:
        db.close()


def _raise_storage_scan_error(error: OSError) -> None:
    raise error


def _directory_size_bytes(directory: Path) -> int:
    if not directory.exists():
        return 0
    if not directory.is_dir():
        raise NotADirectoryError(f"Storage path is not a directory: {directory}")

    size_bytes = 0
    for root, _, filenames in os.walk(
        directory,
        onerror=_raise_storage_scan_error,
        followlinks=False,
    ):
        for filename in filenames:
            path = Path(root) / filename
            try:
                if not path.is_symlink():
                    size_bytes += path.stat().st_size
            except FileNotFoundError:
                continue
    return size_bytes


def get_storage_status(sensor_processor) -> dict:
    db = SessionLocal()
    try:
        prediction_count = db.query(func.count(PredictionRecord.id)).scalar() or 0
        prediction_bytes = (
            db.query(
                func.coalesce(func.sum(func.length(PredictionRecord.input_json)), 0)
            ).scalar()
            or 0
        )
        streaming_prediction_count = (
            db.query(func.count(StreamingPredictionRecord.id)).scalar() or 0
        )
        streaming_prediction_bytes = (
            db.query(
                func.coalesce(
                    func.sum(func.length(StreamingPredictionRecord.result_json)),
                    0,
                )
            ).scalar()
            or 0
        )
        health_history_count = (
            db.query(func.count(MachineHealthRecord.id)).scalar() or 0
        )
        health_history_bytes = (
            db.query(
                func.coalesce(
                    func.sum(func.length(MachineHealthRecord.observation_json)),
                    0,
                )
            ).scalar()
            or 0
        )
        table_names = set(inspect(db.get_bind()).get_table_names())
        aggregate_bytes = 0
        if "sensor_summaries" in table_names:
            aggregate_bytes = (
                db.execute(
                    text(
                        "SELECT COALESCE(SUM(LENGTH(summary_json)), 0) "
                        "FROM sensor_summaries"
                    )
                ).scalar()
                or 0
            )
        diagnostic_bytes = 0
        if "diagnostic_readings" in table_names:
            diagnostic_bytes = (
                db.execute(
                    text(
                        "SELECT COALESCE(SUM(LENGTH(reading_json)), 0) "
                        "FROM diagnostic_readings"
                    )
                ).scalar()
                or 0
            )
    finally:
        db.close()

    database_size = sum(
        path.stat().st_size
        for path in (
            DATABASE_PATH,
            Path(f"{DATABASE_PATH}-wal"),
            Path(f"{DATABASE_PATH}-shm"),
        )
        if path.exists()
    )
    disk = shutil.disk_usage(DATABASE_PATH.parent)
    buffer_status = sensor_processor.status()
    raw_buffer_bytes = sum(
        machine["approximate_buffer_bytes"]
        for machine in buffer_status["machines"]
    )
    file_storage = {
        "uploaded_files_size_bytes": _directory_size_bytes(UPLOADED_DATA_DIR),
        "artifacts_size_bytes": _directory_size_bytes(ARTIFACTS_DIR),
        "reports_size_bytes": _directory_size_bytes(REPORTS_DIR),
        "backups_size_bytes": _directory_size_bytes(DATABASE_BACKUP_DIR),
        "drift_feed_size_bytes": _directory_size_bytes(DRIFT_FEED_DIR),
    }
    if disk.free <= LOW_DISK_SPACE_WARNING_BYTES:
        logger.warning(
            "Available disk space is below the configured warning threshold",
            extra={
                "available_bytes": disk.free,
                "warning_threshold_bytes": LOW_DISK_SPACE_WARNING_BYTES,
            },
        )
    return {
        "database_size_bytes": database_size,
        "raw_buffer_size_bytes": raw_buffer_bytes,
        "raw_buffer_readings": sum(
            machine["sample_count"] for machine in buffer_status["machines"]
        ),
        "aggregated_sensor_size_bytes": aggregate_bytes,
        "prediction_history_size_bytes": prediction_bytes + streaming_prediction_bytes,
        "prediction_history_records": prediction_count + streaming_prediction_count,
        "health_history_size_bytes": health_history_bytes,
        "health_history_records": health_history_count,
        "diagnostic_data_size_bytes": diagnostic_bytes,
        **file_storage,
        "additional_file_storage_size_bytes": sum(file_storage.values()),
        "disk_total_bytes": disk.total,
        "disk_used_bytes": disk.used,
        "available_disk_bytes": disk.free,
        "disk_space_warning": disk.free <= LOW_DISK_SPACE_WARNING_BYTES,
        "low_disk_warning_threshold_bytes": LOW_DISK_SPACE_WARNING_BYTES,
    }


def get_sensor_summary_history(
    *,
    machine_id: str | None = None,
    limit: int = 1440,
) -> list[dict]:
    if not 1 <= limit <= 100000:
        raise ValueError("limit must be between 1 and 100000")
    db = SessionLocal()
    try:
        query = db.query(SensorSummaryRecord)
        if machine_id is not None:
            query = query.filter(SensorSummaryRecord.machine_id == machine_id)
        records = (
            query.order_by(
                SensorSummaryRecord.interval_start.desc(),
                SensorSummaryRecord.id.desc(),
            )
            .limit(limit)
            .all()
        )
        return [json.loads(record.summary_json) for record in reversed(records)]
    finally:
        db.close()


def get_streaming_prediction_history(
    *,
    machine_id: str | None = None,
    limit: int = 1000,
) -> list[dict]:
    if not 1 <= limit <= 100000:
        raise ValueError("limit must be between 1 and 100000")
    db = SessionLocal()
    try:
        query = db.query(StreamingPredictionRecord)
        if machine_id is not None:
            query = query.filter(StreamingPredictionRecord.machine_id == machine_id)
        records = (
            query.order_by(
                StreamingPredictionRecord.prediction_timestamp.desc(),
                StreamingPredictionRecord.id.desc(),
            )
            .limit(limit)
            .all()
        )
        return [json.loads(record.result_json) for record in reversed(records)]
    finally:
        db.close()


def load_latest_health_state(machine_id: str) -> dict | None:
    db = SessionLocal()
    try:
        record = (
            db.query(MachineHealthRecord)
            .filter(MachineHealthRecord.machine_id == machine_id)
            .order_by(
                MachineHealthRecord.observation_timestamp.desc(),
                MachineHealthRecord.id.desc(),
            )
            .first()
        )
        if record is None:
            return None
        state = json.loads(record.state_json)
        return state if isinstance(state, dict) else None
    finally:
        db.close()


def get_streaming_health_history(
    *,
    machine_id: str | None = None,
    limit: int = 1000,
) -> list[dict]:
    if not 1 <= limit <= 100000:
        raise ValueError("limit must be between 1 and 100000")
    db = SessionLocal()
    try:
        query = db.query(MachineHealthRecord)
        if machine_id is not None:
            query = query.filter(MachineHealthRecord.machine_id == machine_id)
        records = (
            query.order_by(
                MachineHealthRecord.observation_timestamp.desc(),
                MachineHealthRecord.id.desc(),
            )
            .limit(limit)
            .all()
        )
        return [json.loads(record.observation_json) for record in reversed(records)]
    finally:
        db.close()


@router.get("/api/storage/status")
def storage_status(request: Request) -> dict:
    return get_storage_status(request.app.state.sensor_processor)


@router.post("/api/storage/backup")
async def backup_database_endpoint() -> dict:
    if RAILWAY_ENVIRONMENT:
        raise HTTPException(
            status_code=404,
            detail="Database backups are disabled on the hosted environment.",
        )
    path = await asyncio.to_thread(create_database_backup)
    return {"status": "completed", "filename": path.name, "size_bytes": path.stat().st_size}


@router.get("/api/streaming/sensor-summaries")
def sensor_summary_history(
    machine_id: str | None = None,
    limit: int = Query(default=1440, ge=1, le=100000),
) -> list[dict]:
    return get_sensor_summary_history(machine_id=machine_id, limit=limit)


@router.get("/api/streaming/prediction-history")
def streaming_prediction_history(
    machine_id: str | None = None,
    limit: int = Query(default=1000, ge=1, le=100000),
) -> list[dict]:
    return get_streaming_prediction_history(machine_id=machine_id, limit=limit)


@router.get("/api/streaming/health-history")
def streaming_health_history(
    machine_id: str | None = None,
    limit: int = Query(default=1000, ge=1, le=100000),
) -> list[dict]:
    return get_streaming_health_history(machine_id=machine_id, limit=limit)


@router.get("/api/streaming/predictions/export.csv")
def export_prediction_history() -> StreamingResponse:
    content = prediction_history_csv()
    return StreamingResponse(
        iter([content]),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="ironpulse-predictions.csv"'},
    )
