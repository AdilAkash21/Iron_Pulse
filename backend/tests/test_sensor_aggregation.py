from datetime import datetime, timedelta, timezone

import pytest

from app.sensor_processing import SensorProcessor
from app.simulator import MachineSimulator


def test_minute_summaries_aggregate_valid_readings_and_survive_until_acknowledged() -> None:
    start = datetime(2026, 12, 22, 18, 0, tzinfo=timezone.utc)
    simulator = MachineSimulator("MACHINE_001", "L", seed=79)
    readings = []
    for offset in (0, 30, 60):
        reading = simulator.next_reading()
        reading["timestamp"] = (start + timedelta(seconds=offset)).isoformat()
        readings.append(reading)

    processor = SensorProcessor(("MACHINE_001",))
    for reading in readings:
        processor.process(reading)

    completed = processor.pending_minute_summaries()
    assert len(completed) == 1
    summary = completed[0]
    samples = [
        reading["sensor_values"]["temperature_c"]
        for reading in readings[:2]
    ]
    assert summary["machine_id"] == "MACHINE_001"
    assert summary["valid_measurements"] == 2
    assert summary["interval_start"] == start.isoformat()
    assert summary["sensors"]["temperature_c"]["minimum"] == min(samples)
    assert summary["sensors"]["temperature_c"]["maximum"] == max(samples)
    assert summary["sensors"]["temperature_c"]["average"] == pytest.approx(
        sum(samples) / len(samples)
    )
    assert len(processor.pending_minute_summaries()) == 1

    processor.acknowledge_minute_summary(
        "MACHINE_001",
        datetime.fromisoformat(summary["interval_start"]),
    )
    assert processor.pending_minute_summaries() == []
    processor.flush_minute_summaries()
    assert processor.pending_minute_summaries()[0]["valid_measurements"] == 1


def test_machine_specific_optional_sensors_are_aggregated_when_present() -> None:
    reading = MachineSimulator(
        "MACHINE_001",
        "L",
        seed=80,
        equipment_type="Pump",
    ).next_reading()
    processor = SensorProcessor(("MACHINE_001",))
    processor.process(reading)
    processor.flush_minute_summaries()

    summary = processor.pending_minute_summaries()[0]
    assert summary["sensors"]["flow_rate_m3_h"]["average"] == reading["sensor_values"]["flow_rate_m3_h"]
    assert summary["sensors"]["pump_head_m"]["average"] == reading["sensor_values"]["pump_head_m"]
    assert "voltage_v" not in summary["sensors"]
