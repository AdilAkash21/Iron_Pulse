import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, func
from sqlalchemy.orm import sessionmaker

from app import alert_service
from app.alert_service import AlertConfiguration, AlertService
from app.database import Base
from app.models import DiagnosticReadingRecord, MachineAlertRecord, MachineRecord
from app.prediction_scheduler import LivePredictionEventHub
from app.sensor_processing import SensorProcessor
from app.simulator import MachineSimulator, TelemetryMessage
from app import streaming_storage


def _isolated_service(tmp_path: Path, monkeypatch, *, config=None, stale_after=30):
    database_engine = create_engine(
        f"sqlite:///{tmp_path / 'alerts.sqlite3'}",
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(database_engine)
    session_factory = sessionmaker(bind=database_engine)
    monkeypatch.setattr(alert_service, "SessionLocal", session_factory)
    db = session_factory()
    try:
        db.add(
            MachineRecord(
                machine_id="MACHINE_001",
                data_source="simulated",
                operating_status="running",
            )
        )
        db.commit()
    finally:
        db.close()
    processor = SensorProcessor(("MACHINE_001",), stale_after_seconds=stale_after)
    event_hub = LivePredictionEventHub()
    service = AlertService(
        processor,
        publish=event_hub.publish_alert,
        configuration=config or AlertConfiguration(),
    )
    return database_engine, session_factory, processor, event_hub, service


def _reading(simulator: MachineSimulator) -> TelemetryMessage:
    return TelemetryMessage.model_validate(simulator.next_reading())


def test_sensor_alerts_are_deduplicated_acknowledgeable_and_resolvable(
    tmp_path,
    monkeypatch,
) -> None:
    async def exercise() -> None:
        database_engine, session_factory, processor, event_hub, service = _isolated_service(
            tmp_path,
            monkeypatch,
        )
        simulator = MachineSimulator("MACHINE_001", "L", seed=41)
        simulator.trigger_abnormal()
        abnormal = _reading(simulator)
        processor.process(abnormal)
        await service.process_telemetry(abnormal)
        await service.process_telemetry(abnormal)
        post_event = _reading(simulator)
        processor.process(post_event)
        await service.process_telemetry(post_event)

        db = session_factory()
        try:
            alert_count = db.query(func.count(MachineAlertRecord.id)).scalar()
            diagnostic_count = db.query(func.count(DiagnosticReadingRecord.id)).scalar()
            alert_id = db.query(MachineAlertRecord.id).scalar()
        finally:
            db.close()
        assert alert_count == 1
        assert diagnostic_count == 2
        assert event_hub.latest()[-1]["type"] == "alert"

        acknowledged = alert_service.update_alert_status(alert_id, action="acknowledge")
        await service.process_telemetry(abnormal)
        assert acknowledged["status"] == "acknowledged"
        assert alert_service.list_alerts()[0]["status"] == "acknowledged"

        simulator.restore_normal()
        normal = _reading(simulator)
        processor.process(normal)
        await service.process_telemetry(normal)
        assert alert_service.list_alerts()[0]["status"] == "resolved"

        simulator.trigger_abnormal()
        repeated = _reading(simulator)
        processor.process(repeated)
        await service.process_telemetry(repeated)
        assert len(alert_service.list_alerts()) == 2
        database_engine.dispose()

    asyncio.run(exercise())


def test_threshold_and_simulated_failure_alerts_are_advisory(tmp_path, monkeypatch) -> None:
    async def exercise() -> None:
        configuration = AlertConfiguration(
            temperature_max_c=20,
            vibration_max_mm_s=0,
            diagnostic_pre_event_seconds=0,
            diagnostic_post_event_seconds=0,
        )
        database_engine, _, processor, _, service = _isolated_service(
            tmp_path,
            monkeypatch,
            config=configuration,
        )
        simulator = MachineSimulator("MACHINE_001", "L", seed=42)
        simulator.set_scenario("failure")
        message = _reading(simulator)
        processor.process(message)
        await service.process_telemetry(message)

        alerts = alert_service.list_alerts()
        assert {alert["category"] for alert in alerts} == {
            "simulated_failure_event",
            "temperature_limit_exceeded",
            "vibration_limit_exceeded",
        }
        assert all("not confirmation" in alert["reason"] or "configured advisory" in alert["reason"] for alert in alerts)
        database_engine.dispose()

    asyncio.run(exercise())


def test_stale_data_and_prediction_failures_create_alerts(tmp_path, monkeypatch) -> None:
    async def exercise() -> None:
        database_engine, _, processor, _, service = _isolated_service(
            tmp_path,
            monkeypatch,
            stale_after=1,
        )
        simulator = MachineSimulator("MACHINE_001", "L", seed=43)
        reading = _reading(simulator).model_copy(
            update={"timestamp": datetime.now(timezone.utc) - timedelta(seconds=5)}
        )
        processor.process(reading)
        await service.monitor_stale_sensors()
        await service.process_prediction_error("MACHINE_001", 7, "RuntimeError")

        assert {
            alert["category"] for alert in alert_service.list_alerts()
        } == {"stale_sensor_data", "prediction_failure"}
        database_engine.dispose()

    asyncio.run(exercise())


def test_prediction_alerts_only_use_completed_compatible_outputs(tmp_path, monkeypatch) -> None:
    async def exercise() -> None:
        configuration = AlertConfiguration(
            failure_probability_threshold=0.9,
            low_rul_threshold=2,
            diagnostic_pre_event_seconds=0,
            diagnostic_post_event_seconds=0,
        )
        database_engine, _, processor, _, service = _isolated_service(
            tmp_path,
            monkeypatch,
            config=configuration,
        )
        now = datetime.now(timezone.utc).isoformat()
        await service.process_prediction(
            {
                "machine_id": "MACHINE_001",
                "prediction_timestamp": now,
                "prediction_status": "unsupported",
                "failure_prediction": {"status": "unsupported", "probability": None},
                "rul": {"status": "unsupported", "estimate": None},
            }
        )
        assert alert_service.list_alerts() == []

        await service.process_prediction(
            {
                "machine_id": "MACHINE_001",
                "sequence_number": 8,
                "prediction_timestamp": now,
                "prediction_status": "completed",
                "failure_prediction": {"status": "completed", "probability": 0.95},
                "rul": {"status": "completed", "estimate": 1.5, "unit": "hours"},
            }
        )
        alerts = alert_service.list_alerts()
        assert {alert["category"] for alert in alerts} == {
            "predicted_high_failure_risk",
            "low_predicted_rul",
        }
        assert all(alert["details"]["advisory"] is True for alert in alerts)
        database_engine.dispose()

    asyncio.run(exercise())


def test_alert_api_updates_configuration_and_lifecycle(tmp_path, monkeypatch) -> None:
    database_engine, _, processor, _, service = _isolated_service(tmp_path, monkeypatch)
    app = FastAPI()
    app.state.alert_service = service
    app.include_router(alert_service.router)
    simulator = MachineSimulator("MACHINE_001", "L", seed=44)
    simulator.trigger_abnormal()
    message = _reading(simulator)
    processor.process(message)
    asyncio.run(service.process_telemetry(message))
    alert_id = alert_service.list_alerts()[0]["id"]

    with TestClient(app) as client:
        updated_config = client.put(
            "/api/alerts/config",
            json={
                **service.config(),
                "failure_probability_threshold": 0.8,
            },
        )
        acknowledged = client.post(f"/api/alerts/{alert_id}/acknowledge")
        resolved = client.post(f"/api/alerts/{alert_id}/resolve")
        conflict = client.post(f"/api/alerts/{alert_id}/acknowledge")
        invalid_config = client.put(
            "/api/alerts/config",
            json={**service.config(), "failure_probability_threshold": 1.1},
        )

    assert updated_config.status_code == 200
    assert updated_config.json()["failure_probability_threshold"] == 0.8
    assert acknowledged.status_code == 200
    assert acknowledged.json()["status"] == "acknowledged"
    assert resolved.status_code == 200
    assert resolved.json()["status"] == "resolved"
    assert conflict.status_code == 409
    assert invalid_config.status_code == 422
    database_engine.dispose()


def test_diagnostic_cleanup_retains_evidence_until_alert_is_resolved(
    tmp_path,
    monkeypatch,
) -> None:
    database_engine, session_factory, _, _, _ = _isolated_service(tmp_path, monkeypatch)
    monkeypatch.setattr(streaming_storage, "SessionLocal", session_factory)
    now = datetime.now(timezone.utc)
    db = session_factory()
    try:
        alert = MachineAlertRecord(
            machine_id="MACHINE_001",
            active_event_key="MACHINE_001:abnormal_behavior",
            category="abnormal_behavior",
            severity="warning",
            reason="Advisory test event",
            details_json="{}",
            status="acknowledged",
        )
        db.add(alert)
        db.flush()
        db.add(
            DiagnosticReadingRecord(
                machine_id="MACHINE_001",
                alert_id=alert.id,
                reason="abnormal_behavior",
                reading_timestamp=now - timedelta(days=2),
                expires_at=now - timedelta(seconds=1),
                reading_json="{}",
            )
        )
        db.commit()
        alert_id = alert.id
    finally:
        db.close()

    assert streaming_storage.cleanup_expired_diagnostics(now=now) == 0
    db = session_factory()
    try:
        alert = db.get(MachineAlertRecord, alert_id)
        alert.status = "resolved"
        alert.active_event_key = None
        db.commit()
    finally:
        db.close()

    assert streaming_storage.cleanup_expired_diagnostics(now=now) == 1
    database_engine.dispose()
