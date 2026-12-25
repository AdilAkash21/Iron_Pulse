import math
from collections import deque
from datetime import datetime, timezone

from app.simulator import SensorValues, TelemetryMessage

SENSOR_FIELDS = tuple(SensorValues.model_fields)


class MinuteSensorAggregator:
    def __init__(self) -> None:
        self._active: dict[str, dict] = {}
        self._completed: deque[dict] = deque()

    def add(self, reading: TelemetryMessage) -> None:
        timestamp = reading.timestamp.astimezone(timezone.utc)
        interval_start = timestamp.replace(second=0, microsecond=0)
        active = self._active.get(reading.machine_id)
        if active is not None and interval_start > active["interval_start"]:
            self._completed.append(self._finalize(reading.machine_id, active))
            active = None
        if active is None:
            active = self._new_bucket(interval_start, timestamp, reading)
            self._active[reading.machine_id] = active
        else:
            self._accumulate(active, timestamp, reading)

    def flush(self) -> None:
        for machine_id, active in self._active.items():
            self._completed.append(self._finalize(machine_id, active))
        self._active.clear()

    def pending(self) -> list[dict]:
        return list(self._completed)

    def acknowledge(self, machine_id: str, interval_start: datetime) -> None:
        self._completed = deque(
            summary
            for summary in self._completed
            if not (
                summary["machine_id"] == machine_id
                and summary["interval_start"] == interval_start.isoformat()
            )
        )

    def reset_machine(self, machine_id: str) -> None:
        self._active.pop(machine_id, None)
        self._completed = deque(
            summary
            for summary in self._completed
            if summary["machine_id"] != machine_id
        )

    @staticmethod
    def _new_bucket(
        interval_start: datetime,
        timestamp: datetime,
        reading: TelemetryMessage,
    ) -> dict:
        values = {}
        for field_name in SENSOR_FIELDS:
            value = getattr(reading.sensor_values, field_name)
            if value is not None:
                values[field_name] = float(value)
        return {
            "interval_start": interval_start,
            "interval_end": timestamp,
            "count": 1,
            "first_values": values,
            "last_values": values.copy(),
            "minimum": values.copy(),
            "maximum": values.copy(),
            "totals": values.copy(),
            "sensor_counts": {name: 1 for name in values},
            "squared_totals": {
                name: value * value for name, value in values.items()
            },
        }

    @staticmethod
    def _accumulate(
        bucket: dict,
        timestamp: datetime,
        reading: TelemetryMessage,
    ) -> None:
        bucket["interval_end"] = timestamp
        bucket["count"] += 1
        for field_name in SENSOR_FIELDS:
            raw_value = getattr(reading.sensor_values, field_name)
            if raw_value is None:
                continue
            value = float(raw_value)
            if field_name not in bucket["totals"]:
                bucket["first_values"][field_name] = value
                bucket["sensor_counts"][field_name] = 0
                bucket["minimum"][field_name] = value
                bucket["maximum"][field_name] = value
                bucket["totals"][field_name] = 0.0
                bucket["squared_totals"][field_name] = 0.0
            bucket["last_values"][field_name] = value
            bucket["minimum"][field_name] = min(bucket["minimum"][field_name], value)
            bucket["maximum"][field_name] = max(bucket["maximum"][field_name], value)
            bucket["totals"][field_name] += value
            bucket["squared_totals"][field_name] += value * value
            bucket["sensor_counts"][field_name] += 1

    @staticmethod
    def _finalize(machine_id: str, bucket: dict) -> dict:
        count = bucket["count"]
        elapsed = (bucket["interval_end"] - bucket["interval_start"]).total_seconds()
        sensors = {}
        for field_name, total in bucket["totals"].items():
            sensor_count = bucket["sensor_counts"][field_name]
            average = total / sensor_count
            variance = max(
                bucket["squared_totals"][field_name] / sensor_count - average * average,
                0.0,
            )
            rate = (
                (bucket["last_values"][field_name] - bucket["first_values"][field_name])
                / elapsed
                if elapsed > 0
                else None
            )
            sensors[field_name] = {
                "minimum": bucket["minimum"][field_name],
                "maximum": bucket["maximum"][field_name],
                "average": average,
                "standard_deviation": math.sqrt(variance),
                "trend_per_second": rate,
                "first_value": bucket["first_values"][field_name],
                "last_value": bucket["last_values"][field_name],
            }
        return {
            "machine_id": machine_id,
            "interval_start": bucket["interval_start"].isoformat(),
            "interval_end": bucket["interval_end"].isoformat(),
            "valid_measurements": count,
            "sensors": sensors,
        }
