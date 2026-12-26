import json
import logging
import math
import statistics
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Iterable

from fastapi import APIRouter, HTTPException, Request

from app.sensor_aggregation import MinuteSensorAggregator
from app.simulator import SensorValues, TelemetryMessage

logger = logging.getLogger(__name__)
SENSOR_FIELDS = tuple(SensorValues.model_fields)


class SensorProcessingError(ValueError):
    pass


class OutOfOrderReading(SensorProcessingError):
    pass


class SensorBufferFull(SensorProcessingError):
    pass


class InsufficientSensorHistory(SensorProcessingError):
    pass


@dataclass
class _MachineHistory:
    readings: deque[TelemetryMessage] = field(default_factory=deque)
    buffer_full: bool = False


class SensorProcessor:
    def __init__(
        self,
        machine_ids: Iterable[str],
        *,
        retention_seconds: float = 900,
        rolling_window_readings: int = 5,
        required_history_seconds: float = 0,
        stale_after_seconds: float = 30,
        max_readings_per_machine: int = 10000,
    ) -> None:
        if retention_seconds <= 0 or required_history_seconds < 0:
            raise ValueError("sensor history windows must be positive")
        if rolling_window_readings < 1:
            raise ValueError("rolling_window_readings must be positive")
        if stale_after_seconds <= 0:
            raise ValueError("stale_after_seconds must be positive")
        if max_readings_per_machine < 1:
            raise ValueError("max_readings_per_machine must be positive")
        self.retention_seconds = retention_seconds
        self.rolling_window_readings = rolling_window_readings
        self.required_history_seconds = required_history_seconds
        self.stale_after_seconds = stale_after_seconds
        self.max_readings_per_machine = max_readings_per_machine
        self._machines = {machine_id: _MachineHistory() for machine_id in machine_ids}
        self.minute_aggregator = MinuteSensorAggregator()

    @property
    def machine_ids(self) -> tuple[str, ...]:
        return tuple(self._machines)

    def register_machine(self, machine_id: str) -> None:
        self._machines.setdefault(machine_id, _MachineHistory())

    def reset_machines(self, machine_ids: Iterable[str]) -> None:
        for machine_id in machine_ids:
            self._machines[machine_id] = _MachineHistory()
            self.minute_aggregator.reset_machine(machine_id)

    def has_machine(self, machine_id: str) -> bool:
        return machine_id in self._machines

    def set_required_history_seconds(self, seconds: float) -> None:
        if seconds < 0:
            raise ValueError("required history duration cannot be negative")
        self.required_history_seconds = seconds

    @property
    def effective_retention_seconds(self) -> float:
        return max(self.retention_seconds, self.required_history_seconds)

    def process(self, payload: TelemetryMessage | dict) -> dict:
        message = (
            payload
            if isinstance(payload, TelemetryMessage)
            else TelemetryMessage.model_validate(payload)
        )
        history = self._machine_history(message.machine_id)
        readings = history.readings
        timestamp = message.timestamp.astimezone(timezone.utc)
        if readings and timestamp < readings[-1].timestamp:
            raise OutOfOrderReading(
                f"Reading timestamp for {message.machine_id} is older than its latest accepted reading."
            )

        cutoff = timestamp - timedelta(seconds=self.effective_retention_seconds)
        while readings and readings[0].timestamp < cutoff:
            readings.popleft()

        if len(readings) >= self.max_readings_per_machine:
            history.buffer_full = True
            logger.error(
                "Sensor buffer reached its configured capacity",
                extra={
                    "machine_id": message.machine_id,
                    "capacity": self.max_readings_per_machine,
                },
            )
            raise SensorBufferFull(
                f"Sensor buffer for {message.machine_id} is full; ingestion is backpressured."
            )

        readings.append(message.model_copy(deep=True))
        self.minute_aggregator.add(message)
        history.buffer_full = False
        return self.summary(message.machine_id)

    def history(self, machine_id: str) -> list[dict]:
        readings = self._machine_history(machine_id).readings
        return [reading.model_dump(mode="json") for reading in readings]

    def latest_reading(self, machine_id: str) -> TelemetryMessage | None:
        readings = self._machine_history(machine_id).readings
        return readings[-1].model_copy(deep=True) if readings else None

    def recent_readings(
        self,
        machine_id: str,
        *,
        limit: int,
    ) -> list[TelemetryMessage]:
        if limit < 1:
            raise ValueError("reading limit must be positive")
        readings = self._machine_history(machine_id).readings
        return [
            reading.model_copy(deep=True)
            for reading in list(readings)[-limit:]
        ]

    def pending_minute_summaries(self) -> list[dict]:
        return self.minute_aggregator.pending()

    def flush_minute_summaries(self) -> None:
        self.minute_aggregator.flush()

    def acknowledge_minute_summary(
        self,
        machine_id: str,
        interval_start: datetime,
    ) -> None:
        self.minute_aggregator.acknowledge(machine_id, interval_start)

    def lag_features(
        self,
        machine_id: str,
        sensor_fields: Iterable[str],
        *,
        lag_count: int,
    ) -> dict[str, float]:
        if lag_count < 1:
            raise ValueError("lag_count must be positive")
        unknown_fields = set(sensor_fields) - set(SENSOR_FIELDS)
        if unknown_fields:
            raise ValueError(f"Unknown sensor fields: {sorted(unknown_fields)}")
        readings = list(self._machine_history(machine_id).readings)
        if len(readings) <= lag_count:
            raise InsufficientSensorHistory(
                f"{machine_id} needs {lag_count + 1} readings to produce lag features."
            )
        result = {}
        for field_name in sensor_fields:
            for lag in range(1, lag_count + 1):
                reading = readings[-1 - lag]
                value = getattr(reading.sensor_values, field_name)
                if value is None:
                    raise InsufficientSensorHistory(
                        f"{machine_id} has no readings for sensor field {field_name}."
                    )
                result[f"{field_name}_lag_{lag}"] = float(value)
        return result

    def summary(
        self,
        machine_id: str,
        *,
        now: datetime | None = None,
    ) -> dict:
        history = self._machine_history(machine_id)
        readings = list(history.readings)
        if not readings:
            return {
                "machine_id": machine_id,
                "sample_count": 0,
                "window_sample_count": 0,
                "rolling_window_readings": self.rolling_window_readings,
                "last_reading_at": None,
                "freshness": "never_received",
                "age_seconds": None,
                "buffer_full": history.buffer_full,
                "retention_seconds": self.effective_retention_seconds,
                "missing_sensor_fields": list(SENSOR_FIELDS),
                "sensors": {},
                "approximate_buffer_bytes": 0,
            }

        current_time = now or datetime.now(timezone.utc)
        if current_time.tzinfo is None or current_time.utcoffset() is None:
            raise ValueError("status time must include a timezone")
        current_time = current_time.astimezone(timezone.utc)
        window_readings = readings[-self.rolling_window_readings :]
        latest = readings[-1]
        age_seconds = max((current_time - latest.timestamp).total_seconds(), 0.0)
        sensor_statistics = {}
        missing_sensor_fields = []
        for field_name in SENSOR_FIELDS:
            measurements = [
                (reading.timestamp, float(value))
                for reading in window_readings
                if (value := getattr(reading.sensor_values, field_name)) is not None
            ]
            if not measurements:
                missing_sensor_fields.append(field_name)
                continue
            values = [value for _, value in measurements]
            elapsed = (measurements[-1][0] - measurements[0][0]).total_seconds()
            trend_per_second = (
                (values[-1] - values[0]) / elapsed
                if len(values) > 1 and elapsed > 0
                else None
            )
            sensor_statistics[field_name] = {
                "minimum": min(values),
                "maximum": max(values),
                "average": statistics.fmean(values),
                "standard_deviation": statistics.pstdev(values) if len(values) > 1 else None,
                "trend_per_second": trend_per_second,
                "trend": (
                    "increasing"
                    if trend_per_second is not None and trend_per_second > 0
                    else "decreasing"
                    if trend_per_second is not None and trend_per_second < 0
                    else "stable"
                    if trend_per_second is not None
                    else "insufficient_history"
                ),
            }

        return {
            "machine_id": machine_id,
            "sample_count": len(readings),
            "window_sample_count": len(window_readings),
            "rolling_window_readings": self.rolling_window_readings,
            "last_reading_at": latest.timestamp.isoformat(),
            "freshness": "stale" if age_seconds > self.stale_after_seconds else "current",
            "age_seconds": round(age_seconds, 3),
            "buffer_full": history.buffer_full,
            "retention_seconds": self.effective_retention_seconds,
            "missing_sensor_fields": missing_sensor_fields,
            "data_source": latest.data_source,
            "operating_status": latest.operating_status,
            "sensors": sensor_statistics,
            "approximate_buffer_bytes": sum(
                len(
                    json.dumps(
                        reading.model_dump(mode="json"),
                        separators=(",", ":"),
                        allow_nan=False,
                    ).encode("utf-8")
                )
                for reading in readings
            ),
        }

    def status(self, *, now: datetime | None = None) -> dict:
        return {
            "machine_count": len(self._machines),
            "retention_seconds": self.effective_retention_seconds,
            "stale_after_seconds": self.stale_after_seconds,
            "machines": [
                self.summary(machine_id, now=now)
                for machine_id in self._machines
            ],
        }

    def _machine_history(self, machine_id: str) -> _MachineHistory:
        history = self._machines.get(machine_id)
        if history is None:
            raise KeyError(f"Machine {machine_id} is not registered.")
        return history


router = APIRouter(tags=["sensors"])


def _processor(request: Request) -> SensorProcessor:
    return request.app.state.sensor_processor


@router.get("/api/sensors/status")
def sensor_status(request: Request) -> dict:
    return _processor(request).status()


@router.get("/api/sensors/history/{machine_id}")
def sensor_history(machine_id: str, request: Request) -> dict:
    processor = _processor(request)
    if not processor.has_machine(machine_id):
        raise HTTPException(status_code=404, detail=f"Machine {machine_id} is not registered.")
    return {
        "machine_id": machine_id,
        "readings": processor.history(machine_id),
        "summary": processor.summary(machine_id),
    }
