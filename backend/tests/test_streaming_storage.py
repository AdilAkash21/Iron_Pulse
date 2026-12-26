import json
import sqlite3
import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi import HTTPException
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.database import Base
from app.models import (
    DatasetRecord,
    DiagnosticReadingRecord,
    ExperimentRecord,
    MachineHealthRecord,
    MachineAlertRecord,
    MachineRecord,
    RawSensorReadingRecord,
    SensorSummaryRecord,
    StreamingSessionRecord,
    StreamingPredictionRecord,
)
from app.sensor_processing import SensorProcessor
from app.simulator import MachineSimulator, TelemetryMessage
from app import streaming_storage


def _isolated_storage(tmp_path: Path, monkeypatch):
    database_path = tmp_path / "ironpulse.sqlite3"
    database_engine = create_engine(
        f"sqlite:///{database_path}",
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(database_engine)
    monkeypatch.setattr(streaming_storage, "DATABASE_PATH", database_path)
    monkeypatch.setattr(streaming_storage, "DATABASE_BACKUP_DIR", tmp_path / "backups")
    monkeypatch.setattr(streaming_storage, "SessionLocal", sessionmaker(bind=database_engine))
    monkeypatch.setattr(streaming_storage, "engine", database_engine)
    return database_path, database_engine


def test_completed_prediction_is_saved_and_exported(tmp_path, monkeypatch) -> None:
    database_path, database_engine = _isolated_storage(tmp_path, monkeypatch)
    session_factory = streaming_storage.SessionLocal
    db = session_factory()
    try:
        dataset = DatasetRecord(
            name="AI4I",
            file_path=str(tmp_path / "dataset.csv"),
            source="official",
            target_column="Machine failure",
        )
        db.add(dataset)
        db.flush()
        experiment = ExperimentRecord(
            dataset_id=dataset.id,
            algorithm="logistic_regression",
            feature_columns_json='["Type"]',
            model_version="test-v1",
        )
        db.add(experiment)
        db.add(
            MachineRecord(
                machine_id="MACHINE_001",
                data_source="simulated",
                operating_status="running",
            )
        )
        session_id = "session-test"
        db.add(
            StreamingSessionRecord(
                id=session_id,
                data_source="simulated",
                status="running",
            )
        )
        db.commit()
        experiment_id = experiment.id
    finally:
        db.close()

    result = {
        "machine_id": "MACHINE_001",
        "sequence_number": 3,
        "prediction_timestamp": "2026-12-22T18:00:00+00:00",
        "data_source": "simulated",
        "input_features": {"Type": "L"},
        "prediction_status": "completed",
        "failure_prediction": {
            "status": "completed",
            "experiment_id": experiment_id,
            "probability": 0.25,
            "predicted_class": 0,
            "risk_category": "low",
            "model_version": "test-v1",
            "dataset_id": 1,
        },
    }

    prediction_id = streaming_storage.persist_completed_prediction(
        result,
        session_id=session_id,
    )
    csv_content = streaming_storage.prediction_history_csv()
    db = session_factory()
    try:
        saved = db.query(StreamingPredictionRecord).filter_by(id=prediction_id).one()
        input_details = json.loads(saved.result_json)
    finally:
        db.close()
        database_engine.dispose()

    assert prediction_id is not None
    assert input_details["machine_id"] == "MACHINE_001"
    assert "MACHINE_001" in csv_content
    assert "test-v1" in csv_content
    assert database_path.is_file()
    assert streaming_storage.persist_completed_prediction(
        {"prediction_status": "unsupported"},
        session_id=session_id,
    ) is None


def test_health_observation_is_persisted_separately_and_restored(
    tmp_path,
    monkeypatch,
) -> None:
    _, database_engine = _isolated_storage(tmp_path, monkeypatch)
    db = streaming_storage.SessionLocal()
    try:
        db.add(
            MachineRecord(
                machine_id="MACHINE_001",
                data_source="simulated",
                operating_status="running",
            )
        )
        db.add(
            StreamingSessionRecord(
                id="session-health",
                data_source="simulated",
                status="running",
            )
        )
        db.commit()
    finally:
        db.close()

    result = {
        "machine_id": "MACHINE_001",
        "sequence_number": 7,
        "prediction_timestamp": "2026-12-22T18:00:00+00:00",
        "data_source": "simulated",
        "prediction_status": "unsupported",
        "failure_prediction": {
            "status": "unsupported",
            "probability": None,
        },
        "health": {
            "machine_id": "MACHINE_001",
            "sequence_number": 7,
            "observation_timestamp": "2026-12-22T18:00:00+00:00",
            "data_source": "simulated",
            "status": "completed",
            "health_index": 86.5,
            "raw_health_index": 84.0,
            "previous_health_index": 90.0,
            "degradation_rate": 0.7,
            "degradation_rate_change": 0.1,
            "degradation_trend": "gradual",
            "baseline_status": "relative_reference",
            "method": "relative_sensor_distance",
            "model_version": "health-v1",
            "reliability": "relative_estimate",
            "reason": None,
            "state": {
                "baseline": {"temperature_c": {"median": 55.0}},
                "health_samples": [86.5],
                "previous_health_index": 86.5,
                "previous_timestamp": "2026-12-22T18:00:00+00:00",
            },
        },
    }

    health_id = streaming_storage.persist_streaming_result(
        result,
        session_id="session-health",
    )
    history = streaming_storage.get_streaming_health_history(
        machine_id="MACHINE_001",
    )
    restored_state = streaming_storage.load_latest_health_state("MACHINE_001")
    api = FastAPI()
    api.include_router(streaming_storage.router)
    with TestClient(api) as client:
        api_history = client.get(
            "/api/streaming/health-history",
            params={"machine_id": "MACHINE_001"},
        )

    db = streaming_storage.SessionLocal()
    try:
        record = db.query(MachineHealthRecord).filter_by(id=health_id).one()
    finally:
        db.close()
        database_engine.dispose()

    assert record.health_index == pytest.approx(86.5)
    assert record.degradation_trend == "gradual"
    assert history[0]["health_index"] == pytest.approx(86.5)
    assert history[0]["status"] == "completed"
    assert "state" not in history[0]
    assert restored_state["previous_health_index"] == pytest.approx(86.5)
    assert api_history.status_code == 200
    assert api_history.json()[0]["health_index"] == pytest.approx(86.5)


def test_backup_and_restore_preserve_database_snapshot(tmp_path, monkeypatch) -> None:
    database_path, database_engine = _isolated_storage(tmp_path, monkeypatch)
    connection = sqlite3.connect(database_path)
    try:
        connection.execute("CREATE TABLE sample (value TEXT NOT NULL)")
        connection.execute("INSERT INTO sample (value) VALUES ('before')")
        connection.commit()
    finally:
        connection.close()

    backup_path = streaming_storage.create_database_backup()
    connection = sqlite3.connect(database_path)
    try:
        connection.execute("UPDATE sample SET value = 'after'")
        connection.commit()
    finally:
        connection.close()

    restored_path = streaming_storage.restore_database_backup(backup_path)

    connection = sqlite3.connect(restored_path)
    try:
        restored_value = connection.execute("SELECT value FROM sample").fetchone()[0]
        integrity = connection.execute("PRAGMA integrity_check").fetchone()[0]
    finally:
        connection.close()

    assert restored_value == "before"
    assert integrity == "ok"
    assert len(list((tmp_path / "backups").glob("*.sqlite3"))) == 2
    database_engine.dispose()


def test_hosted_database_backup_endpoint_is_disabled(monkeypatch) -> None:
    monkeypatch.setattr(streaming_storage, "RAILWAY_ENVIRONMENT", True)

    async def exercise() -> None:
        with pytest.raises(HTTPException) as error:
            await streaming_storage.backup_database_endpoint()
        assert getattr(error.value, "status_code", None) == 404

    asyncio.run(exercise())


def test_storage_status_reports_buffer_and_database_bytes(tmp_path, monkeypatch) -> None:
    database_path, database_engine = _isolated_storage(tmp_path, monkeypatch)
    monkeypatch.setattr(streaming_storage, "UPLOADED_DATA_DIR", tmp_path / "uploads")
    monkeypatch.setattr(streaming_storage, "ARTIFACTS_DIR", tmp_path / "artifacts")
    monkeypatch.setattr(streaming_storage, "REPORTS_DIR", tmp_path / "reports")
    monkeypatch.setattr(streaming_storage, "DATABASE_BACKUP_DIR", tmp_path / "backups")
    monkeypatch.setattr(streaming_storage, "DRIFT_FEED_DIR", tmp_path / "drift_feed")
    for directory, filename, content in (
        (streaming_storage.UPLOADED_DATA_DIR, "dataset.csv", b"dataset"),
        (streaming_storage.ARTIFACTS_DIR, "model.bin", b"model artifact"),
        (streaming_storage.REPORTS_DIR, "report.json", b"report"),
        (streaming_storage.DATABASE_BACKUP_DIR, "backup.sqlite3", b"backup"),
        (streaming_storage.DRIFT_FEED_DIR, "feed.jsonl", b"drift"),
    ):
        directory.mkdir()
        (directory / filename).write_bytes(content)

    disk_usage = SimpleNamespace(
        total=500 * 1024 * 1024,
        used=331 * 1024 * 1024,
        free=169 * 1024 * 1024,
    )
    monkeypatch.setattr(streaming_storage.shutil, "disk_usage", lambda _: disk_usage)
    processor = SensorProcessor(("MACHINE_001",))
    reading = MachineSimulator("MACHINE_001", "L", seed=73).next_reading()
    processor.process(TelemetryMessage.model_validate(reading))

    status = streaming_storage.get_storage_status(processor)

    assert status["database_size_bytes"] > 0
    assert status["raw_buffer_size_bytes"] > 0
    assert status["raw_buffer_readings"] == 1
    assert status["prediction_history_records"] == 0
    assert status["uploaded_files_size_bytes"] == len(b"dataset")
    assert status["artifacts_size_bytes"] == len(b"model artifact")
    assert status["reports_size_bytes"] == len(b"report")
    assert status["backups_size_bytes"] == len(b"backup")
    assert status["drift_feed_size_bytes"] == len(b"drift")
    assert status["additional_file_storage_size_bytes"] == sum(
        status[key]
        for key in (
            "uploaded_files_size_bytes",
            "artifacts_size_bytes",
            "reports_size_bytes",
            "backups_size_bytes",
            "drift_feed_size_bytes",
        )
    )
    assert status["disk_used_bytes"] + status["available_disk_bytes"] == status["disk_total_bytes"]
    assert status["disk_space_warning"] is False

    disk_usage.used = 401 * 1024 * 1024
    disk_usage.free = 49 * 1024 * 1024
    low_space_status = streaming_storage.get_storage_status(processor)
    assert low_space_status["disk_space_warning"] is True
    database_engine.dispose()


def test_machine_registry_returns_asset_metadata(tmp_path, monkeypatch) -> None:
    database_path, database_engine = _isolated_storage(tmp_path, monkeypatch)
    db = streaming_storage.SessionLocal()
    try:
        db.add(
            MachineRecord(
                machine_id="MACHINE_001",
                name="Pump 1",
                equipment_type="Pump",
                location="Zone 1",
                machine_type="L",
                data_source="simulated",
                operating_status="running",
            )
        )
        db.commit()
    finally:
        db.close()

    api = FastAPI()
    api.include_router(streaming_storage.router)
    with TestClient(api) as client:
        response = client.get("/api/machines")

    assert response.status_code == 200
    assert response.json() == [{
        "machine_id": "MACHINE_001",
        "name": "Pump 1",
        "equipment_type": "Pump",
        "location": "Zone 1",
        "machine_type": "L",
        "data_source": "simulated",
        "operating_status": "running",
        "current_run_started_at": None,
        "cumulative_runtime_seconds": 0.0,
    }]
    database_engine.dispose()


def test_machine_runtime_accumulates_runs_and_recovers_without_counting_downtime(
    tmp_path,
    monkeypatch,
) -> None:
    _, database_engine = _isolated_storage(tmp_path, monkeypatch)
    db = streaming_storage.SessionLocal()
    try:
        db.add(
            MachineRecord(
                machine_id="MACHINE_001",
                data_source="simulated",
                operating_status="stopped",
            )
        )
        db.commit()
    finally:
        db.close()

    start = datetime(2026, 12, 22, 18, 0, tzinfo=timezone.utc)
    streaming_storage.record_machine_operating_status(
        "MACHINE_001", "running", start, "simulated"
    )
    streaming_storage.record_machine_operating_status(
        "MACHINE_001", "paused", start + timedelta(seconds=8), "simulated"
    )
    paused = streaming_storage.get_machine_runtime_status(["MACHINE_001"])["MACHINE_001"]
    assert paused["current_run_started_at"] is None
    assert paused["cumulative_runtime_seconds"] == pytest.approx(8)

    streaming_storage.record_machine_operating_status(
        "MACHINE_001", "running", start + timedelta(seconds=20), "simulated"
    )
    streaming_storage.record_machine_operating_status(
        "MACHINE_001", "running", start + timedelta(seconds=25), "simulated"
    )
    assert streaming_storage.recover_interrupted_machine_runtimes() == 1

    recovered = streaming_storage.get_machine_runtime_status(["MACHINE_001"])["MACHINE_001"]
    assert recovered["current_run_started_at"] is None
    assert recovered["cumulative_runtime_seconds"] == pytest.approx(13)
    database_engine.dispose()


def test_minute_summary_persistence_merges_restart_fragments_idempotently(
    tmp_path,
    monkeypatch,
) -> None:
    _, database_engine = _isolated_storage(tmp_path, monkeypatch)
    db = streaming_storage.SessionLocal()
    try:
        db.add(
            MachineRecord(
                machine_id="MACHINE_001",
                data_source="simulated",
                operating_status="stopped",
            )
        )
        db.add_all(
            [
                StreamingSessionRecord(id="session-first", data_source="simulated"),
                StreamingSessionRecord(id="session-second", data_source="simulated"),
            ]
        )
        db.commit()
    finally:
        db.close()
    first = {
        "machine_id": "MACHINE_001",
        "interval_start": "2026-12-22T18:00:00+00:00",
        "interval_end": "2026-12-22T18:00:30+00:00",
        "valid_measurements": 2,
        "sensors": {
            "temperature_c": {
                "minimum": 10.0,
                "maximum": 20.0,
                "average": 15.0,
                "standard_deviation": 5.0,
                "trend_per_second": 10 / 30,
                "first_value": 10.0,
                "last_value": 20.0,
            }
        },
    }
    second = {
        "machine_id": "MACHINE_001",
        "interval_start": "2026-12-22T18:00:00+00:00",
        "interval_end": "2026-12-22T18:00:45+00:00",
        "valid_measurements": 1,
        "sensors": {
            "temperature_c": {
                "minimum": 30.0,
                "maximum": 30.0,
                "average": 30.0,
                "standard_deviation": 0.0,
                "trend_per_second": None,
                "first_value": 30.0,
                "last_value": 30.0,
            }
        },
    }

    record_id = streaming_storage.persist_minute_summary(
        first,
        session_id="session-first",
    )
    streaming_storage.persist_minute_summary(second, session_id="session-second")
    streaming_storage.persist_minute_summary(second, session_id="session-second")
    history = streaming_storage.get_sensor_summary_history(machine_id="MACHINE_001")
    db = streaming_storage.SessionLocal()
    try:
        record = db.query(streaming_storage.SensorSummaryRecord).filter_by(id=record_id).one()
    finally:
        db.close()
        database_engine.dispose()

    assert len(history) == 1
    assert history[0]["valid_measurements"] == 3
    assert history[0]["sensors"]["temperature_c"]["average"] == pytest.approx(
        20.0
    )
    assert record.valid_measurements == 3


def test_simulator_history_cleanup_keeps_latest_and_real_machine_history(
    tmp_path,
    monkeypatch,
) -> None:
    _, database_engine = _isolated_storage(tmp_path, monkeypatch)
    db = streaming_storage.SessionLocal()
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    old = now - timedelta(hours=5)
    try:
        db.add_all(
            [
                MachineRecord(machine_id="SIM_001", data_source="simulated"),
                MachineRecord(machine_id="SIM_002", data_source="simulated"),
                MachineRecord(machine_id="REAL_001", data_source="sensor"),
            ]
        )
        db.add_all(
            [
                StreamingSessionRecord(id="session-sim-1", data_source="simulated"),
                StreamingSessionRecord(id="session-sim-2", data_source="simulated"),
                StreamingSessionRecord(id="session-real", data_source="sensor"),
            ]
        )
        db.flush()
        histories = (
            ("SIM_001", "session-sim-1", "simulated", [old, now]),
            ("SIM_002", "session-sim-2", "simulated", [old]),
            ("REAL_001", "session-real", "sensor", [old]),
        )
        for machine_id, session_id, data_source, timestamps in histories:
            for sequence_number, timestamp in enumerate(timestamps, start=1):
                db.add(
                    RawSensorReadingRecord(
                        machine_id=machine_id,
                        sequence_number=sequence_number,
                        reading_timestamp=timestamp,
                        data_source=data_source,
                        payload_json="{}",
                        readings_json="{}",
                    )
                )
                db.add(
                    StreamingPredictionRecord(
                        session_id=session_id,
                        machine_id=machine_id,
                        sequence_number=sequence_number,
                        prediction_timestamp=timestamp,
                        data_source=data_source,
                        prediction_status="completed",
                        result_json="{}",
                    )
                )
                db.add(
                    MachineHealthRecord(
                        session_id=session_id,
                        machine_id=machine_id,
                        sequence_number=sequence_number,
                        observation_timestamp=timestamp,
                        data_source=data_source,
                        status="completed",
                        degradation_trend="stable",
                        baseline_status="relative_reference",
                        method="relative_sensor_distance",
                        model_version="health-v1",
                        reliability="relative_estimate",
                        observation_json="{}",
                        state_json="{}",
                    )
                )
                db.add(
                    SensorSummaryRecord(
                        machine_id=machine_id,
                        session_id=session_id,
                        interval_start=timestamp - timedelta(minutes=1),
                        interval_end=timestamp,
                        valid_measurements=1,
                        summary_json="{}",
                    )
                )
        db.commit()
    finally:
        db.close()

    removed = streaming_storage.cleanup_old_simulator_history(retention_hours=3)

    db = streaming_storage.SessionLocal()
    try:
        for model in (
            RawSensorReadingRecord,
            StreamingPredictionRecord,
            MachineHealthRecord,
            SensorSummaryRecord,
        ):
            for machine_id in ("SIM_001", "SIM_002", "REAL_001"):
                assert db.query(model).filter_by(machine_id=machine_id).count() == 1
    finally:
        db.close()
        database_engine.dispose()

    assert removed == {
        "raw_sensor_readings": 1,
        "streaming_predictions": 1,
        "machine_health": 1,
        "sensor_summaries": 1,
    }


def test_clear_machine_history_removes_only_selected_machine_records(
    tmp_path,
    monkeypatch,
) -> None:
    _, database_engine = _isolated_storage(tmp_path, monkeypatch)
    db = streaming_storage.SessionLocal()
    timestamp = datetime.now(timezone.utc)
    try:
        db.add_all(
            [
                MachineRecord(
                    machine_id=machine_id,
                    data_source="simulated",
                    operating_status="running",
                    current_run_started_at=timestamp,
                    cumulative_runtime_seconds=120.0,
                )
                for machine_id in ("MACHINE_001", "MACHINE_002")
            ]
        )
        db.add_all(
            [
                StreamingSessionRecord(id="session-reset", data_source="simulated"),
                StreamingSessionRecord(id="session-preserved", data_source="simulated"),
            ]
        )
        db.flush()
        for machine_id, session_id in (
            ("MACHINE_001", "session-reset"),
            ("MACHINE_002", "session-preserved"),
        ):
            db.add(
                SensorSummaryRecord(
                    machine_id=machine_id,
                    session_id=session_id,
                    interval_start=timestamp,
                    interval_end=timestamp,
                    valid_measurements=1,
                    summary_json="{}",
                )
            )
            db.add(
                StreamingPredictionRecord(
                    session_id=session_id,
                    machine_id=machine_id,
                    sequence_number=1,
                    prediction_timestamp=timestamp,
                    data_source="simulated",
                    prediction_status="completed",
                    result_json="{}",
                )
            )
            db.add(
                MachineHealthRecord(
                    session_id=session_id,
                    machine_id=machine_id,
                    sequence_number=1,
                    observation_timestamp=timestamp,
                    data_source="simulated",
                    status="completed",
                    degradation_trend="stable",
                    baseline_status="relative_reference",
                    method="relative_sensor_distance",
                    model_version="health-v1",
                    reliability="relative_estimate",
                    observation_json="{}",
                    state_json="{}",
                )
            )
            db.add(
                RawSensorReadingRecord(
                    machine_id=machine_id,
                    sequence_number=1,
                    reading_timestamp=timestamp,
                    data_source="simulated",
                    payload_json="{}",
                    readings_json="{}",
                )
            )
            alert = MachineAlertRecord(
                machine_id=machine_id,
                category="test",
                severity="low",
                reason="test",
            )
            db.add(alert)
            db.flush()
            db.add(
                DiagnosticReadingRecord(
                    machine_id=machine_id,
                    alert_id=alert.id,
                    reason="test",
                    reading_timestamp=timestamp,
                    reading_json="{}",
                )
            )
        db.commit()
    finally:
        db.close()

    removed = streaming_storage.clear_machine_history(["MACHINE_001"])

    db = streaming_storage.SessionLocal()
    try:
        assert db.query(SensorSummaryRecord).filter_by(machine_id="MACHINE_001").count() == 0
        assert db.query(StreamingPredictionRecord).filter_by(machine_id="MACHINE_001").count() == 0
        assert db.query(MachineHealthRecord).filter_by(machine_id="MACHINE_001").count() == 0
        assert db.query(RawSensorReadingRecord).filter_by(machine_id="MACHINE_001").count() == 0
        assert db.query(MachineAlertRecord).filter_by(machine_id="MACHINE_001").count() == 0
        assert db.query(DiagnosticReadingRecord).filter_by(machine_id="MACHINE_001").count() == 0
        other_machine = db.get(MachineRecord, "MACHINE_002")
        reset_machine = db.get(MachineRecord, "MACHINE_001")
        assert db.query(SensorSummaryRecord).filter_by(machine_id="MACHINE_002").count() == 1
        assert other_machine.cumulative_runtime_seconds == 120.0
        assert reset_machine.cumulative_runtime_seconds == 0.0
        assert reset_machine.current_run_started_at is None
    finally:
        db.close()
        database_engine.dispose()

    assert removed == {
        "diagnostic_readings": 1,
        "machine_alerts": 1,
        "raw_sensor_readings": 1,
        "sensor_summaries": 1,
        "streaming_predictions": 1,
        "machine_health": 1,
    }
