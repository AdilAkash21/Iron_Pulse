import asyncio
from datetime import datetime, timedelta, timezone

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.health_index import HealthIndexConfig, HealthIndexTracker
from app.prediction_scheduler import (
    LivePredictionEventHub,
    PredictionScheduler,
    router as scheduler_router,
)
from app.sensor_processing import SensorProcessor
from app.simulator import MachineSimulator, TelemetryMessage


class FakePredictionEngine:
    def __init__(self, *, failing_machines=()) -> None:
        self.calls = []
        self.failing_machines = set(failing_machines)

    async def predict(self, reading: TelemetryMessage) -> dict:
        self.calls.append((reading.machine_id, reading.sequence_number))
        if reading.machine_id in self.failing_machines:
            raise RuntimeError("model inference failed")
        return {
            "machine_id": reading.machine_id,
            "prediction_status": "completed",
            "failure_prediction": {
                "status": "completed",
                "probability": 0.3,
                "predicted_class": 0,
                "risk_category": "low",
                "experiment_id": 1,
            },
        }


def _processor(machine_ids=("MACHINE_001", "MACHINE_002", "MACHINE_003")):
    processor = SensorProcessor(machine_ids)
    for index, machine_id in enumerate(machine_ids):
        reading = MachineSimulator(
            machine_id,
            ("L", "M", "H")[index % 3],
            seed=71 + index,
        ).next_reading()
        processor.process(TelemetryMessage.model_validate(reading))
    return processor


def test_scheduler_processes_machines_independently_and_publishes() -> None:
    async def exercise() -> None:
        processor = _processor()
        engine = FakePredictionEngine(failing_machines={"MACHINE_002"})
        hub = LivePredictionEventHub()
        saved = []
        scheduler = PredictionScheduler(
            processor,
            engine,
            publish=hub.publish,
            persist=lambda result: saved.append(result["machine_id"]),
        )

        status = await scheduler.run_once()

        assert {machine for machine, _ in engine.calls} == set(processor.machine_ids)
        assert status["MACHINE_001"]["status"] == "completed"
        assert status["MACHINE_002"]["status"] == "error"
        assert status["MACHINE_003"]["status"] == "completed"
        assert saved == ["MACHINE_001", "MACHINE_003"]
        assert {event["data"]["machine_id"] for event in hub.latest()} == {
            "MACHINE_001",
            "MACHINE_002",
            "MACHINE_003",
        }

    asyncio.run(exercise())


def test_scheduler_does_not_repeat_a_prediction_for_the_same_reading() -> None:
    async def exercise() -> None:
        processor = _processor(("MACHINE_001",))
        engine = FakePredictionEngine()
        scheduler = PredictionScheduler(processor, engine)

        await scheduler.run_once()
        status = await scheduler.run_once()

        assert engine.calls == [("MACHINE_001", 1)]
        assert status["MACHINE_001"]["status"] == "completed"
        assert status["MACHINE_001"]["scheduler_state"] == "waiting_for_new_reading"

    asyncio.run(exercise())


def test_scheduler_attaches_machine_specific_sensor_forecasts() -> None:
    async def exercise() -> None:
        processor = SensorProcessor(("MACHINE_001",))
        simulator = MachineSimulator(
            "MACHINE_001",
            "L",
            seed=84,
            equipment_type="Motor",
        )
        start = datetime.now(timezone.utc) - timedelta(seconds=23 * 5)
        for index in range(24):
            reading = simulator.next_reading()
            reading["timestamp"] = (start + timedelta(seconds=index * 5)).isoformat()
            temperature = 50 + index * 0.5 + (index % 2) * 0.02
            reading["sensor_values"]["temperature_c"] = temperature
            reading["model_features"]["Process temperature"] = temperature + 273.15
            processor.process(reading)

        scheduler = PredictionScheduler(processor, FakePredictionEngine())
        status = await scheduler.run_once()
        forecast = status["MACHINE_001"]["last_prediction"]["forecasting"]

        assert forecast["status"] == "completed"
        assert forecast["sensor_forecasts"]["temperature_c"]["status"] == "completed"
        assert len(forecast["sensor_forecasts"]["temperature_c"]["forecast"]) == 5

    asyncio.run(exercise())


def test_scheduler_attaches_and_tracks_machine_health() -> None:
    async def exercise() -> None:
        processor = SensorProcessor(("MACHINE_001",))
        simulator = MachineSimulator(
            "MACHINE_001",
            "L",
            seed=85,
            equipment_type="Motor",
        )
        tracker = HealthIndexTracker(
            config=HealthIndexConfig(
                baseline_readings=3,
                rolling_window_readings=5,
            )
        )
        scheduler = PredictionScheduler(
            processor,
            FakePredictionEngine(),
            health_tracker=tracker,
        )
        start = datetime.now(timezone.utc)

        for index in range(3):
            reading = simulator.next_reading()
            reading["timestamp"] = (
                start + timedelta(seconds=index * 5)
            ).isoformat()
            processor.process(reading)
            status = await scheduler.run_once()
            health = status["MACHINE_001"]["last_prediction"]["health"]
            assert health["status"] == "calibrating"
            assert health["health_index"] is None

        reading = simulator.next_reading()
        reading["timestamp"] = (start + timedelta(seconds=15)).isoformat()
        processor.process(reading)
        status = await scheduler.run_once()
        health = status["MACHINE_001"]["last_prediction"]["health"]

        assert health["status"] == "completed"
        assert health["health_index"] is not None
        assert health["baseline_status"] == "relative_reference"
        assert health["degradation_trend"] == "insufficient_history"

    asyncio.run(exercise())


def test_scheduler_retries_persistence_without_recomputing_prediction() -> None:
    async def exercise() -> None:
        processor = _processor(("MACHINE_001",))
        engine = FakePredictionEngine()
        persist_calls = []
        publish_calls = []

        def persist(result: dict) -> int:
            persist_calls.append(result["machine_id"])
            if len(persist_calls) == 1:
                raise OSError("database unavailable")
            return 12

        async def publish(result: dict) -> None:
            publish_calls.append(result["machine_id"])

        scheduler = PredictionScheduler(
            processor,
            engine,
            persist=persist,
            publish=publish,
        )

        first = await scheduler.run_once()
        second = await scheduler.run_once()

        assert first["MACHINE_001"]["status"] == "persistence_error"
        assert second["MACHINE_001"]["status"] == "completed"
        assert engine.calls == [("MACHINE_001", 1)]
        assert persist_calls == ["MACHINE_001", "MACHINE_001"]
        assert publish_calls == ["MACHINE_001"]

    asyncio.run(exercise())


def test_scheduler_skips_overlapping_machine_jobs() -> None:
    async def exercise() -> None:
        processor = _processor(("MACHINE_001",))
        entered = asyncio.Event()
        release = asyncio.Event()

        class SlowPredictionEngine(FakePredictionEngine):
            async def predict(self, reading: TelemetryMessage) -> dict:
                self.calls.append((reading.machine_id, reading.sequence_number))
                entered.set()
                await release.wait()
                return {
                    "machine_id": reading.machine_id,
                    "prediction_status": "unsupported",
                }

        engine = SlowPredictionEngine()
        scheduler = PredictionScheduler(processor, engine)
        first_cycle = asyncio.create_task(scheduler.run_once())
        await entered.wait()
        second_status = await scheduler.run_once()
        release.set()
        await first_cycle

        assert engine.calls == [("MACHINE_001", 1)]
        assert second_status["MACHINE_001"]["status"] == "skipped"

    asyncio.run(exercise())


def test_scheduler_interval_must_be_in_supported_range() -> None:
    with pytest.raises(ValueError, match="interval_seconds"):
        PredictionScheduler(_processor(), FakePredictionEngine(), interval_seconds=0)


def test_scheduler_interval_update_wakes_the_existing_loop() -> None:
    async def exercise() -> None:
        processor = _processor(("MACHINE_001",))
        scheduler = PredictionScheduler(
            processor,
            FakePredictionEngine(),
            interval_seconds=2.0,
        )
        calls = []
        first_cycle = asyncio.Event()
        second_cycle = asyncio.Event()

        async def record_cycle() -> dict:
            calls.append(asyncio.get_running_loop().time())
            if len(calls) >= 1:
                first_cycle.set()
            if len(calls) >= 2:
                second_cycle.set()
            return {}

        scheduler.run_once = record_cycle
        await scheduler.start()
        try:
            await asyncio.wait_for(first_cycle.wait(), timeout=1.0)
            await asyncio.sleep(0.02)
            scheduler.set_interval(0.1)
            await asyncio.wait_for(second_cycle.wait(), timeout=0.5)
            assert len(calls) >= 2
        finally:
            await scheduler.stop()

    asyncio.run(exercise())


def test_event_hub_drops_old_live_events_for_slow_subscribers() -> None:
    async def exercise() -> None:
        hub = LivePredictionEventHub(queue_size=1)
        subscriber = hub.subscribe()
        await hub.publish({"machine_id": "MACHINE_001", "sequence": 1})
        await hub.publish({"machine_id": "MACHINE_001", "sequence": 2})

        event = await subscriber.get()

        assert event["data"]["sequence"] == 2
        hub.unsubscribe(subscriber)

    asyncio.run(exercise())


def test_prediction_interval_api_validates_and_updates_scheduler() -> None:
    api = FastAPI()
    scheduler = PredictionScheduler(_processor(), FakePredictionEngine())
    api.state.prediction_scheduler = scheduler
    api.state.streaming_event_hub = LivePredictionEventHub()
    api.include_router(scheduler_router)

    with TestClient(api) as client:
        updated = client.put(
            "/api/streaming/prediction-interval",
            json={"interval_seconds": 2.5},
        )
        invalid = client.put(
            "/api/streaming/prediction-interval",
            json={"interval_seconds": 0.01},
        )

    assert updated.status_code == 200
    assert updated.json()["interval_seconds"] == 2.5
    assert invalid.status_code == 422
