from datetime import datetime, timezone

from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.database import Base
from app.models import MachineRecord
from app.telemetry_ingestion import (
    RawTelemetryIngestionService,
    router as ingestion_router,
)
from app import telemetry_ingestion


def test_raw_telemetry_preserves_arbitrary_channels_and_configured_aliases(tmp_path, monkeypatch):
    engine = create_engine(
        f"sqlite:///{tmp_path / 'raw.sqlite3'}",
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine)
    monkeypatch.setattr(telemetry_ingestion, "SessionLocal", session_factory)
    db = session_factory()
    try:
        db.add(
            MachineRecord(
                machine_id="GATEWAY_001",
                data_source="mqtt",
                operating_status="registered",
            )
        )
        db.commit()
    finally:
        db.close()

    service = RawTelemetryIngestionService(
        lambda machine_id: machine_id == "GATEWAY_001",
        field_map={
            "machine_id": "asset",
            "timestamp": "captured",
            "sequence_number": "seq",
            "data_source": "transport",
            "readings": "channels",
        },
    )
    result = service.ingest(
        {
            "asset": "GATEWAY_001",
            "captured": datetime.now(timezone.utc).isoformat(),
            "seq": 1,
            "transport": "mqtt",
            "channels": {
                "bearing_temperature_c": 57.2,
                "oil_level_percent": 81,
                "custom_flag": "normal",
            },
        },
        transport="mqtt",
        expected_machine_id="GATEWAY_001",
    )
    duplicate = service.ingest(
        {
            "asset": "GATEWAY_001",
            "captured": datetime.now(timezone.utc).isoformat(),
            "seq": 1,
            "transport": "mqtt",
            "channels": {"bearing_temperature_c": 57.2},
        },
        transport="mqtt",
    )

    assert result["accepted"] is True
    assert duplicate["disposition"] == "duplicate"

    app = FastAPI()
    app.state.raw_telemetry_ingestion = service
    app.include_router(ingestion_router)
    with TestClient(app) as client:
        status = client.get("/api/telemetry/raw/status")
    assert status.status_code == 200
    assert status.json()["accepted"] == 1
    engine.dispose()
