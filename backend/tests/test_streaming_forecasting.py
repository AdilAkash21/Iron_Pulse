from datetime import datetime, timedelta, timezone

import pytest

from app.simulator import MachineSimulator, TelemetryMessage
from app.streaming_forecasting import forecast_sensor_readings


def _trending_readings(count: int = 24) -> list[TelemetryMessage]:
    start = datetime.now(timezone.utc) - timedelta(seconds=(count - 1) * 5)
    simulator = MachineSimulator("MACHINE_001", "L", seed=101, equipment_type="Motor")
    readings = []
    for index in range(count):
        reading = simulator.next_reading()
        reading["timestamp"] = (start + timedelta(seconds=index * 5)).isoformat()
        temperature = 50 + index * 0.5 + (index % 2) * 0.02
        reading["sensor_values"]["temperature_c"] = temperature
        reading["model_features"]["Process temperature"] = temperature + 273.15
        readings.append(TelemetryMessage.model_validate(reading))
    return readings


def test_sensor_forecast_uses_a_chronological_holdout_and_future_timestamps() -> None:
    readings = _trending_readings()
    result = forecast_sensor_readings(readings)
    temperature = result["sensor_forecasts"]["temperature_c"]

    assert result["available"] is True
    assert result["status"] == "completed"
    assert result["method"] == "chronological linear trend"
    assert temperature["status"] == "completed"
    assert temperature["validation"]["points"] >= 3
    assert temperature["validation"]["mae"] < temperature["validation"]["persistence_mae"]
    assert len(temperature["forecast"]) == 5
    assert temperature["forecast"][0]["timestamp"] == (
        readings[-1].timestamp + timedelta(seconds=5)
    ).isoformat()
    assert temperature["forecast"][0]["value"] == pytest.approx(62.0, abs=0.1)


def test_sensor_forecast_waits_for_history_and_rejects_unvalidated_trends() -> None:
    readings = _trending_readings(9)
    warming = forecast_sensor_readings(readings)
    assert warming["status"] == "warming_up"
    assert warming["available"] is False

    stable_readings = _trending_readings()
    for reading in stable_readings:
        reading.sensor_values.temperature_c = 55.0
        reading.model_features["Process temperature"] = 328.15
    unvalidated = forecast_sensor_readings(stable_readings)
    assert unvalidated["sensor_forecasts"]["temperature_c"]["status"] == "unsupported"
    assert "persistence baseline" in unvalidated["sensor_forecasts"]["temperature_c"]["reason"]
