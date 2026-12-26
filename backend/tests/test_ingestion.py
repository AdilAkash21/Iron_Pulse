import asyncio

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.simulator import MachineSimulator, SimulatorManager, TelemetryMessage
from app.prediction_scheduler import (
    LivePredictionEventHub,
    router as streaming_router,
)
from app.telemetry_ingestion import (
    IngestionRejected,
    TelemetryIngestionService,
    router as ingestion_router,
)


def test_telemetry_validation_enforces_units_features_and_finite_values() -> None:
    reading = MachineSimulator("MACHINE_001", "L", seed=5).next_reading()
    validated = TelemetryMessage.model_validate(reading)
    assert validated.model_features["Type"] == "L"

    invalid = dict(reading)
    invalid["units"] = {**reading["units"], "temperature_c": "K"}
    with pytest.raises(ValidationError):
        TelemetryMessage.model_validate(invalid)

    invalid = dict(reading)
    invalid["sensor_values"] = {**reading["sensor_values"], "vibration_mm_s": float("nan")}
    with pytest.raises(ValidationError):
        TelemetryMessage.model_validate(invalid)

    invalid = dict(reading)
    invalid["timestamp"] = "2026-12-22T18:00:00"
    with pytest.raises(ValidationError):
        TelemetryMessage.model_validate(invalid)


def test_ingestion_deduplicates_and_reports_sequence_gaps_per_machine() -> None:
    async def exercise() -> None:
        simulator = SimulatorManager(seed=5)
        ingestion = TelemetryIngestionService(simulator.has_machine)
        machine = MachineSimulator("MACHINE_001", "L", seed=7)
        first = machine.next_reading()

        accepted = await ingestion.ingest(
            first,
            transport="mqtt",
            expected_machine_id="MACHINE_001",
        )
        assert accepted["accepted"] is True
        assert accepted["sequence_gap"] == 0

        duplicate = await ingestion.ingest(
            first,
            transport="mqtt",
            expected_machine_id="MACHINE_001",
        )
        assert duplicate["accepted"] is False
        assert duplicate["disposition"] == "duplicate"

        next_reading = machine.next_reading()
        next_reading["sequence_number"] = 4
        gap = await ingestion.ingest(
            next_reading,
            transport="mqtt",
            expected_machine_id="MACHINE_001",
        )
        assert gap["accepted"] is True
        assert gap["sequence_gap"] == 2

        duplicate_old = await ingestion.ingest(
            first,
            transport="mqtt",
            expected_machine_id="MACHINE_001",
        )
        assert duplicate_old["disposition"] == "duplicate"

        out_of_order = machine.next_reading()
        out_of_order["sequence_number"] = 3
        rejected = await ingestion.ingest(
            out_of_order,
            transport="mqtt",
            expected_machine_id="MACHINE_001",
        )
        assert rejected["accepted"] is False
        assert rejected["disposition"] == "out_of_order"
        assert ingestion.status()["accepted"] == 2
        assert ingestion.status()["duplicates"] == 2
        assert ingestion.status()["rejected"] == 1

    asyncio.run(exercise())


def test_machine_status_observer_runs_only_for_accepted_telemetry() -> None:
    async def exercise() -> None:
        simulator = SimulatorManager(seed=5)
        observed = []
        ingestion = TelemetryIngestionService(
            simulator.has_machine,
            machine_status_observer=lambda machine_id, status, timestamp, source: observed.append(
                (machine_id, status, timestamp, source)
            ),
        )
        reading = MachineSimulator("MACHINE_001", "L", seed=7).next_reading()

        accepted = await ingestion.ingest(reading, transport="mqtt")
        duplicate = await ingestion.ingest(reading, transport="mqtt")

        assert accepted["accepted"] is True
        assert duplicate["disposition"] == "duplicate"
        assert observed == [(
            "MACHINE_001",
            "running",
            TelemetryMessage.model_validate(reading).timestamp,
            "simulated",
        )]

    asyncio.run(exercise())


def test_ingestion_rejects_unregistered_and_cross_machine_messages() -> None:
    async def exercise() -> None:
        simulator = SimulatorManager()
        ingestion = TelemetryIngestionService(simulator.has_machine)
        reading = MachineSimulator("MACHINE_001", "L", seed=9).next_reading()
        with pytest.raises(IngestionRejected, match="topic machine"):
            await ingestion.ingest(
                reading,
                transport="mqtt",
                expected_machine_id="MACHINE_002",
            )
        reading["machine_id"] = "MACHINE_999"
        with pytest.raises(IngestionRejected, match="not registered"):
            await ingestion.ingest(reading, transport="rest")

    asyncio.run(exercise())


def test_rest_ingestion_route_uses_the_same_validated_pipeline() -> None:
    api = FastAPI()
    api.include_router(ingestion_router)
    manager = SimulatorManager()
    api.state.telemetry_ingestion = TelemetryIngestionService(manager.has_machine)

    reading = MachineSimulator("MACHINE_001", "L", seed=12).next_reading()
    with TestClient(api) as client:
        accepted = client.post("/api/telemetry", json=reading)
        duplicate = client.post("/api/telemetry", json=reading)
        status = client.get("/api/ingestion/status")

    assert accepted.status_code == 202
    assert accepted.json()["accepted"] is True
    assert duplicate.status_code == 200
    assert duplicate.json()["disposition"] == "duplicate"
    assert status.json()["accepted"] == 1


def test_accepted_telemetry_is_published_to_the_streaming_websocket() -> None:
    api = FastAPI()
    manager = SimulatorManager()
    event_hub = LivePredictionEventHub()
    api.state.streaming_event_hub = event_hub
    api.state.telemetry_ingestion = TelemetryIngestionService(
        manager.has_machine,
        telemetry_publisher=event_hub.publish_telemetry,
    )
    api.include_router(ingestion_router)
    api.include_router(streaming_router)
    reading = MachineSimulator("MACHINE_001", "L", seed=89).next_reading()

    with TestClient(api) as client:
        with client.websocket_connect("/api/streaming/ws") as websocket:
            response = client.post("/api/telemetry", json=reading)
            event = websocket.receive_json()

    assert response.status_code == 202
    assert response.json()["dashboard_update"] == "published"
    assert event["type"] == "telemetry"
    assert event["data"]["machine_id"] == "MACHINE_001"
    assert event["data"]["sequence_number"] == 1


def test_simulator_direct_ingestion_publishes_live_telemetry_without_mqtt() -> None:
    async def exercise() -> None:
        manager = SimulatorManager(interval_seconds=0.1, seed=101)
        event_hub = LivePredictionEventHub()
        ingestion = TelemetryIngestionService(
            manager.has_machine,
            telemetry_publisher=event_hub.publish_telemetry,
        )
        manager.set_publisher(ingestion.ingest_simulated)
        subscriber = event_hub.subscribe()

        await manager.start("MACHINE_001")
        event = await asyncio.wait_for(subscriber.get(), timeout=1)
        await manager.stop("MACHINE_001")

        assert event["type"] == "telemetry"
        assert event["data"]["data_source"] == "simulated"
        assert event["data"]["machine_id"] == "MACHINE_001"
        assert ingestion.status()["accepted"] >= 1

    asyncio.run(exercise())


def test_simulator_ingestion_rejects_non_simulated_telemetry() -> None:
    async def exercise() -> None:
        manager = SimulatorManager()
        ingestion = TelemetryIngestionService(manager.has_machine)
        reading = MachineSimulator("MACHINE_001", "L", seed=102).next_reading()
        reading["data_source"] = "rest"

        with pytest.raises(IngestionRejected, match="only accepts simulated telemetry"):
            await ingestion.ingest_simulated(reading)

        assert ingestion.status()["accepted"] == 0

    asyncio.run(exercise())
