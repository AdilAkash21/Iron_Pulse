from datetime import datetime, timedelta, timezone

import pytest

from app.health_index import HealthIndexTracker
from app.simulator import MachineSimulator, TelemetryMessage


def _reading(
    simulator: MachineSimulator,
    timestamp: datetime,
    *,
    include_cumulative_tool_wear: bool = False,
) -> TelemetryMessage:
    reading = simulator.next_reading()
    reading["timestamp"] = timestamp.isoformat()
    if not include_cumulative_tool_wear:
        reading["sensor_values"]["tool_wear_min"] = 0.0
        reading["model_features"]["Tool wear"] = 0.0
    return TelemetryMessage.model_validate(reading)


def test_health_index_calibrates_then_tracks_gradual_degradation() -> None:
    start = datetime.now(timezone.utc)
    simulator = MachineSimulator(
        "MACHINE_001",
        "L",
        seed=121,
        equipment_type="Motor",
    )
    tracker = HealthIndexTracker()
    readings = []

    for index in range(10):
        reading = _reading(simulator, start + timedelta(seconds=index * 5))
        readings.append(reading)
        observation = tracker.update(reading, readings[-5:])

    assert observation["status"] == "calibrating"
    assert observation["health_index"] is None
    assert observation["baseline_status"] == "calibrating"
    assert observation["data_quality"]["baseline_readings"] == 10

    simulator.set_scenario("gradual_deterioration")
    for index in range(10, 40):
        reading = _reading(simulator, start + timedelta(seconds=index * 5))
        readings.append(reading)
        observation = tracker.update(reading, readings[-5:])

    assert observation["status"] == "completed"
    assert observation["health_index"] is not None
    assert observation["health_index"] < 100.0
    assert observation["degradation_rate"] is not None
    assert observation["degradation_rate"] > 0
    assert observation["degradation_trend"] in {
        "gradual",
        "accelerating",
        "sudden_deterioration",
    }
    assert observation["reliability"] == "relative_estimate"
    assert observation["reason"] is None


def test_health_index_is_stable_during_seeded_normal_operation() -> None:
    start = datetime.now(timezone.utc) - timedelta(seconds=5 * 179)
    simulator = MachineSimulator(
        "MACHINE_001",
        "L",
        seed=2025,
        equipment_type="Motor",
    )
    tracker = HealthIndexTracker()
    readings = []
    health_indices = []

    for index in range(180):
        reading = _reading(simulator, start + timedelta(seconds=index * 5))
        readings.append(reading)
        observation = tracker.update(reading, readings[-5:])
        if observation["health_index"] is not None:
            health_indices.append(observation["health_index"])

    assert len(health_indices) > 100
    assert max(health_indices) - min(health_indices) < 35.0


def test_temporary_abnormal_spike_does_not_permanently_reduce_filtered_health() -> None:
    start = datetime.now(timezone.utc)
    simulator = MachineSimulator(
        "MACHINE_001",
        "L",
        seed=122,
        equipment_type="Motor",
    )
    tracker = HealthIndexTracker()
    readings = []
    for index in range(10):
        reading = _reading(simulator, start + timedelta(seconds=index * 5))
        readings.append(reading)
        tracker.update(reading, readings[-5:])

    baseline_ready = _reading(simulator, start + timedelta(seconds=50))
    readings.append(baseline_ready)
    normal_observation = tracker.update(baseline_ready, readings[-5:])

    simulator.trigger_abnormal()
    spike = _reading(simulator, start + timedelta(seconds=55))
    readings.append(spike)
    spike_observation = tracker.update(spike, readings[-5:])

    simulator.restore_normal()
    recovered = _reading(simulator, start + timedelta(seconds=60))
    readings.append(recovered)
    recovered_observation = tracker.update(recovered, readings[-5:])

    assert spike_observation["event_flags"]["abnormal_behavior"] is True
    assert spike_observation["health_index"] is not None
    assert normal_observation["health_index"] is not None
    assert spike_observation["health_index"] <= normal_observation["health_index"]
    assert recovered_observation["health_index"] is not None
    assert (
        normal_observation["health_index"] - recovered_observation["health_index"]
        <= 5.0
    )


def test_health_index_reports_insufficient_data_without_fabricating_a_value() -> None:
    tracker = HealthIndexTracker()
    reading = TelemetryMessage(
        machine_id="MACHINE_001",
        timestamp=datetime.now(timezone.utc),
        sequence_number=1,
        data_source="rest",
        model_schema="generic_industrial",
        sensor_values={},
        model_features={"sensor": 1.0},
    )

    observation = tracker.update(reading, [reading])

    assert observation["status"] == "insufficient_data"
    assert observation["health_index"] is None
    assert observation["degradation_rate"] is None
    assert observation["reason"] is not None


def test_health_index_restores_persisted_machine_state() -> None:
    start = datetime.now(timezone.utc)
    simulator = MachineSimulator(
        "MACHINE_001",
        "L",
        seed=123,
        equipment_type="Motor",
    )
    tracker = HealthIndexTracker()
    readings = []
    saved_state = None
    for index in range(11):
        reading = _reading(simulator, start + timedelta(seconds=index * 5))
        readings.append(reading)
        saved_state = tracker.update(reading, readings[-5:])

    restored = HealthIndexTracker(
        state_loader=lambda machine_id: saved_state["state"],
    )
    reading = _reading(simulator, start + timedelta(seconds=55))
    readings.append(reading)
    observation = restored.update(reading, readings[-5:])

    assert observation["status"] == "completed"
    assert observation["previous_health_index"] is not None
    assert observation["baseline_readings"] == 10
    assert observation["elapsed_seconds"] == pytest.approx(5.0)


def test_cumulative_tool_wear_does_not_drive_normal_machine_to_end_of_life() -> None:
    start = datetime.now(timezone.utc) - timedelta(seconds=5 * 270)
    simulator = MachineSimulator(
        "MACHINE_001",
        "L",
        seed=124,
        equipment_type="Motor",
    )
    tracker = HealthIndexTracker()
    readings = []

    for index in range(270):
        reading = _reading(
            simulator,
            start + timedelta(seconds=index * 5),
            include_cumulative_tool_wear=True,
        )
        readings.append(reading)
        observation = tracker.update(reading, readings[-5:])

    assert readings[-1].sensor_values.tool_wear_min > 100
    assert observation["health_index"] > tracker.config.end_of_life_health_threshold
    assert "tool_wear_min" not in observation["feature_scores"]
    assert observation["data_quality"]["excluded_health_index_fields"] == [
        "tool_wear_min"
    ]
    assert observation["rul"]["status"] != "threshold_reached"


def test_legacy_health_state_recalibrates_after_health_model_version_change() -> None:
    start = datetime.now(timezone.utc)
    simulator = MachineSimulator(
        "MACHINE_001",
        "L",
        seed=125,
        equipment_type="Motor",
    )
    tracker = HealthIndexTracker()
    readings = []
    saved_state = None
    for index in range(11):
        reading = _reading(simulator, start + timedelta(seconds=index * 5))
        readings.append(reading)
        saved_state = tracker.update(reading, readings[-5:])

    assert saved_state is not None
    legacy_state = {
        key: value
        for key, value in saved_state["state"].items()
        if key != "model_version"
    }
    restored = HealthIndexTracker(state_loader=lambda machine_id: legacy_state)
    reading = _reading(simulator, start + timedelta(seconds=55))
    observation = restored.update(reading, [reading])

    assert observation["status"] == "calibrating"
    assert observation["baseline_readings"] == 1
    assert observation["previous_health_index"] is None
