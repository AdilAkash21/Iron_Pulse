import asyncio
from datetime import datetime, timedelta, timezone
from statistics import mean, pstdev

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.sensor_processing import (
    OutOfOrderReading,
    SensorBufferFull,
    SensorProcessor,
    router as sensor_router,
)
from app.simulator import MachineSimulator
from app.telemetry_ingestion import TelemetryIngestionService


def _readings(start: datetime, count: int, step_seconds: int = 5) -> list[dict]:
    simulator = MachineSimulator("MACHINE_001", "L", seed=21)
    result = []
    for index in range(count):
        reading = simulator.next_reading()
        reading["timestamp"] = (start + timedelta(seconds=index * step_seconds)).isoformat()
        result.append(reading)
    return result


def test_sensor_history_is_machine_scoped_and_exposes_rolling_statistics() -> None:
    now = datetime.now(timezone.utc)
    readings = _readings(now - timedelta(seconds=15), 4)
    processor = SensorProcessor(
        machine_ids=("MACHINE_001", "MACHINE_002"),
        retention_seconds=10,
        stale_after_seconds=8,
    )
    for reading in readings:
        processor.process(reading)
    other_machine = MachineSimulator("MACHINE_002", "M", seed=22).next_reading()
    processor.process(other_machine)

    history = processor.history("MACHINE_001")
    assert [reading["sequence_number"] for reading in history] == [2, 3, 4]
    assert len(processor.history("MACHINE_002")) == 1

    values = [
        reading["sensor_values"]["temperature_c"]
        for reading in history
    ]
    summary = processor.summary("MACHINE_001", now=now)
    temperature = summary["sensors"]["temperature_c"]
    assert summary["sample_count"] == 3
    assert temperature["minimum"] == min(values)
    assert temperature["maximum"] == max(values)
    assert temperature["average"] == pytest.approx(mean(values))
    assert temperature["standard_deviation"] == pytest.approx(pstdev(values))
    assert temperature["trend_per_second"] == pytest.approx((values[-1] - values[0]) / 10)

    lags = processor.lag_features("MACHINE_001", ("temperature_c",), lag_count=1)
    assert lags["temperature_c_lag_1"] == values[-2]
    assert processor.status(now=now + timedelta(seconds=9))["machines"][0]["freshness"] == "stale"


def test_rolling_statistics_use_only_the_configured_recent_readings() -> None:
    now = datetime.now(timezone.utc)
    readings = _readings(now, 7)
    for index, reading in enumerate(readings):
        reading["sensor_values"]["temperature_c"] = float(index)
        reading["model_features"]["Process temperature"] = float(index) + 273.15
    processor = SensorProcessor(
        machine_ids=("MACHINE_001",),
        rolling_window_readings=5,
    )

    for reading in readings:
        processor.process(reading)

    summary = processor.summary("MACHINE_001", now=now + timedelta(seconds=30))
    temperature = summary["sensors"]["temperature_c"]

    assert summary["sample_count"] == 7
    assert summary["window_sample_count"] == 5
    assert summary["rolling_window_readings"] == 5
    assert temperature["minimum"] == 2.0
    assert temperature["maximum"] == 6.0
    assert temperature["average"] == 4.0
    assert temperature["trend_per_second"] == pytest.approx(0.2)


def test_sensor_processor_rejects_out_of_order_and_explicitly_reports_capacity() -> None:
    now = datetime.now(timezone.utc)
    processor = SensorProcessor(
        machine_ids=("MACHINE_001",),
        retention_seconds=900,
        max_readings_per_machine=2,
    )
    readings = _readings(now, 3)
    processor.process(readings[0])
    processor.process(readings[1])

    out_of_order = dict(readings[2])
    out_of_order["timestamp"] = (now - timedelta(seconds=1)).isoformat()
    with pytest.raises(OutOfOrderReading):
        processor.process(out_of_order)

    with pytest.raises(SensorBufferFull):
        processor.process(readings[2])
    assert len(processor.history("MACHINE_001")) == 2
    assert processor.status(now=now)["machines"][0]["buffer_full"] is True


def test_sensor_status_and_history_api() -> None:
    api = FastAPI()
    api.include_router(sensor_router)
    processor = SensorProcessor(machine_ids=("MACHINE_001",))
    api.state.sensor_processor = processor
    processor.process(_readings(datetime.now(timezone.utc), 1)[0])

    with TestClient(api) as client:
        status = client.get("/api/sensors/status")
        history = client.get("/api/sensors/history/MACHINE_001")
        missing = client.get("/api/sensors/history/MACHINE_999")

    assert status.status_code == 200
    assert status.json()["machines"][0]["sample_count"] == 1
    assert history.status_code == 200
    assert len(history.json()["readings"]) == 1
    assert missing.status_code == 404


def test_ingestion_processes_readings_and_exposes_backpressure() -> None:
    async def exercise() -> None:
        processor = SensorProcessor(
            machine_ids=("MACHINE_001",),
            retention_seconds=900,
            max_readings_per_machine=1,
        )
        ingestion = TelemetryIngestionService(
            lambda machine_id: machine_id == "MACHINE_001",
            processor=processor.process,
        )
        simulator = MachineSimulator("MACHINE_001", "L", seed=33)
        first = simulator.next_reading()
        accepted = await ingestion.ingest(first, transport="mqtt")
        assert accepted["accepted"] is True
        assert len(processor.history("MACHINE_001")) == 1

        second = simulator.next_reading()
        rejected = await ingestion.ingest(second, transport="mqtt")
        assert rejected["accepted"] is False
        assert rejected["disposition"] == "backpressure"
        assert ingestion.status()["accepted"] == 1
        assert ingestion.status()["rejected"] == 1

    asyncio.run(exercise())
