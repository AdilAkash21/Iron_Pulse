from __future__ import annotations

import math
import statistics
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Callable

from app.simulator import SensorValues, TelemetryMessage

HEALTH_METHOD = "relative_sensor_distance"
HEALTH_MODEL_VERSION = "health-v3"
SENSOR_FIELDS = tuple(SensorValues.model_fields)
HEALTH_INDEX_EXCLUDED_FIELDS = frozenset({"tool_wear_min"})


@dataclass(frozen=True)
class HealthIndexConfig:
    baseline_readings: int = 10
    rolling_window_readings: int = 5
    relative_scale_tolerance: float = 0.1
    end_of_life_health_threshold: float = 20.0
    forecast_points: int = 6
    forecast_step_seconds: float = 5.0
    stable_rate_threshold: float = 0.001
    sudden_drop_threshold: float = 15.0
    temporary_fluctuation_threshold: float = 10.0


@dataclass
class _MachineState:
    baseline_samples: list[dict[str, float]] = field(default_factory=list)
    baseline: dict[str, dict[str, float]] = field(default_factory=dict)
    health_samples: deque[float] = field(default_factory=deque)
    health_timestamps: deque[datetime] = field(default_factory=deque)
    previous_health_index: float | None = None
    previous_timestamp: datetime | None = None
    previous_rate: float | None = None


class HealthIndexTracker:
    def __init__(
        self,
        *,
        config: HealthIndexConfig | None = None,
        state_loader: Callable[[str], dict[str, Any] | None] | None = None,
    ) -> None:
        self.config = config or HealthIndexConfig()
        if self.config.baseline_readings < 2:
            raise ValueError("baseline_readings must be at least 2")
        if self.config.rolling_window_readings < 1:
            raise ValueError("rolling_window_readings must be positive")
        if not 0 < self.config.relative_scale_tolerance <= 1:
            raise ValueError("relative_scale_tolerance must be between 0 and 1")
        if not 0 <= self.config.end_of_life_health_threshold <= 100:
            raise ValueError("end_of_life_health_threshold must be between 0 and 100")
        if self.config.forecast_points < 1:
            raise ValueError("forecast_points must be positive")
        if self.config.forecast_step_seconds <= 0:
            raise ValueError("forecast_step_seconds must be positive")
        self._state_loader = state_loader
        self._states: dict[str, _MachineState] = {}
        self._loaded_machines: set[str] = set()

    def update(
        self,
        reading: TelemetryMessage | dict[str, Any],
        recent_readings: list[TelemetryMessage | dict[str, Any]],
    ) -> dict[str, Any]:
        message = (
            reading
            if isinstance(reading, TelemetryMessage)
            else TelemetryMessage.model_validate(reading)
        )
        state = self._machine_state(message.machine_id)
        current_values = self._filtered_sensor_values(
            recent_readings[-self.config.rolling_window_readings :]
        )
        available_fields = {
            field_name: value
            for field_name, value in current_values.items()
            if math.isfinite(value)
        }
        health_fields = {
            field_name: value
            for field_name, value in available_fields.items()
            if field_name not in HEALTH_INDEX_EXCLUDED_FIELDS
        }
        baseline_fields = {
            field_name: value
            for field_name, value in self._filtered_sensor_values([message]).items()
            if field_name not in HEALTH_INDEX_EXCLUDED_FIELDS
        }
        data_quality = {
            "available_sensor_count": len(available_fields),
            "sensor_count": len(SENSOR_FIELDS),
            "missing_sensor_count": len(SENSOR_FIELDS) - len(available_fields),
            "health_index_sensor_count": len(health_fields),
            "excluded_health_index_fields": sorted(
                HEALTH_INDEX_EXCLUDED_FIELDS.intersection(available_fields)
            ),
            "baseline_readings": len(state.baseline_samples),
            "rolling_readings": min(
                len(recent_readings),
                self.config.rolling_window_readings,
            ),
        }

        if not health_fields:
            return self._observation(
                message,
                state,
                status="insufficient_data",
                health_index=None,
                raw_health_index=None,
                baseline_status="unavailable",
                data_quality={
                    **data_quality,
                    "status": "insufficient_data",
                    "reason": "No eligible finite sensor values were available.",
                },
                reliability="insufficient_data",
                reason="No eligible finite sensor values were available for a Health Index.",
            )

        if len(state.baseline_samples) < self.config.baseline_readings:
            if baseline_fields:
                state.baseline_samples.append(baseline_fields)
            if len(state.baseline_samples) >= self.config.baseline_readings:
                state.baseline = self._build_baseline(state.baseline_samples)
            data_quality["baseline_readings"] = len(state.baseline_samples)
            return self._observation(
                message,
                state,
                status="calibrating",
                health_index=None,
                raw_health_index=None,
                baseline_status="calibrating",
                data_quality={
                    **data_quality,
                    "status": "calibrating",
                    "reason": (
                        f"{self.config.baseline_readings - len(state.baseline_samples)} "
                        "additional readings are required to establish the initial reference."
                    ),
                },
                reliability="insufficient_data",
                reason=(
                    "The initial relative reference baseline is still calibrating; "
                    "Health Index is unavailable."
                ),
            )

        if not state.baseline:
            state.baseline = self._build_baseline(state.baseline_samples)
        raw_health, feature_scores = self._relative_health(
            health_fields,
            state.baseline,
        )
        if state.health_samples.maxlen != self.config.rolling_window_readings:
            state.health_samples = deque(
                state.health_samples,
                maxlen=self.config.rolling_window_readings,
            )
        state.health_samples.append(raw_health)
        health_index = float(statistics.median(state.health_samples))
        if state.health_timestamps.maxlen != self.config.rolling_window_readings:
            state.health_timestamps = deque(
                state.health_timestamps,
                maxlen=self.config.rolling_window_readings,
            )
        state.health_timestamps.append(message.timestamp)

        previous_health = state.previous_health_index
        previous_timestamp = state.previous_timestamp
        previous_rate = state.previous_rate
        elapsed_seconds = (
            (message.timestamp - previous_timestamp).total_seconds()
            if previous_timestamp is not None
            else None
        )
        degradation_rate = None
        degradation_rate_change = None
        degradation_acceleration = None
        if (
            previous_health is not None
            and elapsed_seconds is not None
            and elapsed_seconds > 0
        ):
            degradation_rate = (previous_health - health_index) / elapsed_seconds
            if previous_rate is not None:
                degradation_rate_change = degradation_rate - previous_rate
                degradation_acceleration = (
                    degradation_rate_change / elapsed_seconds
                )

        trend = self._degradation_trend(
            health_index=health_index,
            raw_health=raw_health,
            previous_health=previous_health,
            degradation_rate=degradation_rate,
            degradation_rate_change=degradation_rate_change,
            previous_raw_health_samples=list(state.health_samples)[:-1],
        )
        event_flags = {
            "abnormal_behavior": bool(message.abnormal_behavior),
            "scenario": message.scenario,
            "simulated_failure_event": bool(message.simulated_failure_event),
            "raw_health_drop": (
                raw_health < health_index - self.config.sudden_drop_threshold
            ),
            "temporary_fluctuation": trend == "temporary_fluctuation",
            "sudden_deterioration": trend == "sudden_deterioration",
        }
        degradation_forecast = self._degradation_forecast(
            state,
            health_index,
            message.timestamp,
        )
        observation = self._observation(
            message,
            state,
            status="completed",
            health_index=health_index,
            raw_health_index=raw_health,
            baseline_status="relative_reference",
            data_quality={
                **data_quality,
                "status": "sufficient",
                "reason": None,
            },
            reliability="relative_estimate",
            reason=None,
            previous_health_index=previous_health,
            elapsed_seconds=elapsed_seconds,
            degradation_rate=degradation_rate,
            degradation_rate_change=degradation_rate_change,
            degradation_acceleration=degradation_acceleration,
            degradation_trend=trend,
            feature_scores=feature_scores,
            event_flags=event_flags,
        )
        observation["degradation_forecast"] = degradation_forecast["forecast"]
        observation["rul"] = degradation_forecast["rul"]
        state.previous_health_index = health_index
        state.previous_timestamp = message.timestamp
        state.previous_rate = degradation_rate
        observation["state"] = self._export_state(state)
        return observation

    def _machine_state(self, machine_id: str) -> _MachineState:
        if machine_id not in self._loaded_machines:
            self._loaded_machines.add(machine_id)
            if self._state_loader is not None:
                saved = self._state_loader(machine_id)
                if saved is not None:
                    self._states[machine_id] = self._restore_state(saved)
        return self._states.setdefault(machine_id, _MachineState())

    def reset_machine(self, machine_id: str) -> None:
        self._states.pop(machine_id, None)
        self._loaded_machines.discard(machine_id)

    @staticmethod
    def _filtered_sensor_values(
        readings: list[TelemetryMessage | dict[str, Any]],
    ) -> dict[str, float]:
        values: dict[str, list[float]] = {field: [] for field in SENSOR_FIELDS}
        for reading in readings:
            message = (
                reading
                if isinstance(reading, TelemetryMessage)
                else TelemetryMessage.model_validate(reading)
            )
            for field_name in SENSOR_FIELDS:
                value = getattr(message.sensor_values, field_name)
                if value is not None and math.isfinite(float(value)):
                    values[field_name].append(float(value))
        return {
            field_name: float(statistics.median(field_values))
            for field_name, field_values in values.items()
            if field_values
        }

    def _build_baseline(
        self,
        samples: list[dict[str, float]],
    ) -> dict[str, dict[str, float]]:
        fields = set().union(*(sample.keys() for sample in samples))
        baseline: dict[str, dict[str, float]] = {}
        for field_name in fields:
            values = [
                sample[field_name]
                for sample in samples
                if field_name in sample
            ]
            if not values:
                continue
            median = float(statistics.median(values))
            mad = float(statistics.median(abs(value - median) for value in values))
            standard_deviation = (
                float(statistics.pstdev(values))
                if len(values) > 1
                else 0.0
            )
            scale = max(
                1.4826 * mad,
                standard_deviation,
                abs(median) * self.config.relative_scale_tolerance,
                1e-6,
            )
            baseline[field_name] = {
                "median": median,
                "mad": mad,
                "standard_deviation": standard_deviation,
                "scale": scale,
                "sample_count": float(len(values)),
            }
        return baseline

    @staticmethod
    def _relative_health(
        values: dict[str, float],
        baseline: dict[str, dict[str, float]],
    ) -> tuple[float, dict[str, dict[str, float]]]:
        feature_scores: dict[str, dict[str, float]] = {}
        distances = []
        for field_name, value in values.items():
            reference = baseline.get(field_name)
            if reference is None:
                continue
            z_score = abs(value - reference["median"]) / reference["scale"]
            squared_distance = z_score * z_score
            distances.append(squared_distance)
            feature_scores[field_name] = {
                "current_value": value,
                "baseline_median": reference["median"],
                "baseline_scale": reference["scale"],
                "z_score": z_score,
                "squared_distance": squared_distance,
            }
        if not distances:
            raise ValueError("No sensor fields matched the established baseline.")
        mean_distance = float(statistics.fmean(distances))
        health = 100.0 / (1.0 + mean_distance)
        return max(0.0, min(100.0, health)), feature_scores

    def _degradation_trend(
        self,
        *,
        health_index: float,
        raw_health: float,
        previous_health: float | None,
        degradation_rate: float | None,
        degradation_rate_change: float | None,
        previous_raw_health_samples: list[float],
    ) -> str:
        if previous_health is None or degradation_rate is None:
            return "insufficient_history"
        raw_deviation = raw_health - health_index
        persistent_shift = any(
            abs(sample - health_index)
            > self.config.temporary_fluctuation_threshold / 2
            and (sample - health_index) * raw_deviation > 0
            for sample in previous_raw_health_samples
        )
        if (
            abs(raw_health - health_index)
            > self.config.temporary_fluctuation_threshold
            and abs(health_index - previous_health) < 2.0
            and not persistent_shift
        ):
            return "temporary_fluctuation"
        if previous_health - health_index > self.config.sudden_drop_threshold:
            return "sudden_deterioration"
        if health_index - previous_health > 1.0:
            return "recovery"
        if (
            degradation_rate > self.config.stable_rate_threshold
            and degradation_rate_change is not None
            and degradation_rate_change > self.config.stable_rate_threshold
        ):
            return "accelerating"
        if degradation_rate > self.config.stable_rate_threshold:
            return "gradual"
        if abs(degradation_rate) <= self.config.stable_rate_threshold:
            return "stable"
        return "recovery"

    def _degradation_forecast(
        self,
        state: _MachineState,
        current_health: float,
        current_timestamp: datetime,
    ) -> dict[str, Any]:
        threshold = self.config.end_of_life_health_threshold
        insufficient = {
            "available": False,
            "status": "insufficient_data",
            "method": "linear_health_degradation",
            "reason": (
                f"At least {self.config.rolling_window_readings} chronological "
                "Health Index observations are required."
            ),
            "points": [],
        }
        if (
            len(state.health_samples) < self.config.rolling_window_readings
            or len(state.health_timestamps) < self.config.rolling_window_readings
        ):
            return {
                "forecast": insufficient,
                "rul": {
                    "available": False,
                    "status": "insufficient_data",
                    "estimate": None,
                    "unit": "hours",
                    "lower_estimate": None,
                    "upper_estimate": None,
                    "method": "linear_health_degradation",
                    "threshold": threshold,
                    "reason": insufficient["reason"],
                },
            }

        timestamps = list(state.health_timestamps)
        values = list(state.health_samples)
        origin = timestamps[0]
        x_values = [
            (timestamp - origin).total_seconds()
            for timestamp in timestamps
        ]
        mean_x = statistics.fmean(x_values)
        mean_y = statistics.fmean(values)
        variance_x = sum((value - mean_x) ** 2 for value in x_values)
        if variance_x <= 1e-12:
            return {
                "forecast": insufficient,
                "rul": {
                    "available": False,
                    "status": "insufficient_data",
                    "estimate": None,
                    "unit": "hours",
                    "lower_estimate": None,
                    "upper_estimate": None,
                    "method": "linear_health_degradation",
                    "threshold": threshold,
                    "reason": "The Health Index timeline has no usable elapsed-time variance.",
                },
            }
        slope = sum(
            (x_value - mean_x) * (y_value - mean_y)
            for x_value, y_value in zip(x_values, values)
        ) / variance_x
        intercept = mean_y - slope * mean_x
        residuals = [
            y_value - (intercept + slope * x_value)
            for x_value, y_value in zip(x_values, values)
        ]
        residual_std = (
            statistics.pstdev(residuals)
            if len(residuals) > 1
            else 0.0
        )
        elapsed_to_current = (
            current_timestamp - origin
        ).total_seconds()

        forecast_points = []
        for offset in range(1, self.config.forecast_points + 1):
            future_seconds = (
                elapsed_to_current
                + self.config.forecast_step_seconds * offset
            )
            predicted = max(
                0.0,
                min(100.0, intercept + slope * future_seconds),
            )
            forecast_points.append({
                "timestamp": (
                    current_timestamp
                    + timedelta(seconds=self.config.forecast_step_seconds * offset)
                ).isoformat(),
                "health_index": predicted,
                "lower_health_index": max(
                    0.0,
                    min(100.0, predicted - 1.96 * residual_std),
                ),
                "upper_health_index": max(
                    0.0,
                    min(100.0, predicted + 1.96 * residual_std),
                ),
            })

        if current_health <= threshold:
            rul_result = {
                "available": True,
                "status": "threshold_reached",
                "estimate": 0.0,
                "unit": "hours",
                "lower_estimate": 0.0,
                "upper_estimate": 0.0,
                "method": "linear_health_degradation",
                "threshold": threshold,
                "reason": "The current Health Index has reached the configured end-of-life threshold.",
            }
        elif slope >= -1e-8:
            rul_result = {
                "available": False,
                "status": "insufficient_data",
                "estimate": None,
                "unit": "hours",
                "lower_estimate": None,
                "upper_estimate": None,
                "method": "linear_health_degradation",
                "threshold": threshold,
                "reason": "The observed Health Index trend is not sufficiently decreasing.",
            }
        else:
            remaining_seconds = (
                current_health - threshold
            ) / (-slope)
            remaining_hours = remaining_seconds / 3600.0
            uncertainty_seconds = (
                (1.96 * residual_std) / (-slope)
                if -slope > 1e-12
                else 0.0
            )
            uncertainty_hours = uncertainty_seconds / 3600.0
            lower_hours = max(0.0, remaining_hours - uncertainty_hours)
            upper_hours = remaining_hours + uncertainty_hours
            rul_result = {
                "available": True,
                "status": "estimated",
                "estimate": remaining_hours,
                "unit": "hours",
                "lower_estimate": lower_hours,
                "upper_estimate": upper_hours,
                "method": "linear_health_degradation",
                "threshold": threshold,
                "health_slope_per_second": slope,
                "residual_std": residual_std,
                "reason": None,
            }

        return {
            "forecast": {
                "available": True,
                "status": "estimated",
                "method": "linear_health_degradation",
                "points": forecast_points,
            },
            "rul": rul_result,
        }

    def _observation(
        self,
        message: TelemetryMessage,
        state: _MachineState,
        *,
        status: str,
        health_index: float | None,
        raw_health_index: float | None,
        baseline_status: str,
        data_quality: dict[str, Any],
        reliability: str,
        reason: str | None,
        previous_health_index: float | None = None,
        elapsed_seconds: float | None = None,
        degradation_rate: float | None = None,
        degradation_rate_change: float | None = None,
        degradation_acceleration: float | None = None,
        degradation_trend: str = "insufficient_history",
        feature_scores: dict[str, dict[str, float]] | None = None,
        event_flags: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        observation = {
            "machine_id": message.machine_id,
            "sequence_number": message.sequence_number,
            "observation_timestamp": message.timestamp.isoformat(),
            "data_source": message.data_source,
            "status": status,
            "health_index": health_index,
            "raw_health_index": raw_health_index,
            "previous_health_index": previous_health_index,
            "elapsed_seconds": elapsed_seconds,
            "degradation_rate": degradation_rate,
            "degradation_rate_change": degradation_rate_change,
            "degradation_acceleration": degradation_acceleration,
            "degradation_trend": degradation_trend,
            "baseline_status": baseline_status,
            "baseline_readings": len(state.baseline_samples),
            "method": HEALTH_METHOD,
            "model_version": HEALTH_MODEL_VERSION,
            "reliability": reliability,
            "data_quality": data_quality,
            "feature_scores": feature_scores or {},
            "event_flags": event_flags or {},
            "reason": reason,
        }
        observation["state"] = self._export_state(state)
        return observation

    @staticmethod
    def _export_state(state: _MachineState) -> dict[str, Any]:
        return {
            "model_version": HEALTH_MODEL_VERSION,
            "baseline_samples": state.baseline_samples,
            "baseline": state.baseline,
            "health_samples": list(state.health_samples),
            "health_timestamps": [
                timestamp.isoformat()
                for timestamp in state.health_timestamps
            ],
            "previous_health_index": state.previous_health_index,
            "previous_timestamp": (
                state.previous_timestamp.isoformat()
                if state.previous_timestamp is not None
                else None
            ),
            "previous_rate": state.previous_rate,
        }

    @staticmethod
    def _restore_state(saved: dict[str, Any]) -> _MachineState:
        if saved.get("model_version") != HEALTH_MODEL_VERSION:
            return _MachineState()
        previous_timestamp = saved.get("previous_timestamp")
        return _MachineState(
            baseline_samples=[
                {
                    str(key): float(value)
                    for key, value in sample.items()
                }
                for sample in saved.get("baseline_samples", [])
            ],
            baseline={
                str(field_name): {
                    str(key): float(value)
                    for key, value in reference.items()
                }
                for field_name, reference in saved.get("baseline", {}).items()
            },
            health_samples=deque(
                [float(value) for value in saved.get("health_samples", [])],
            ),
            health_timestamps=deque(
                [
                    datetime.fromisoformat(timestamp)
                    for timestamp in saved.get("health_timestamps", [])
                ],
            ),
            previous_health_index=(
                float(saved["previous_health_index"])
                if saved.get("previous_health_index") is not None
                else None
            ),
            previous_timestamp=(
                datetime.fromisoformat(previous_timestamp)
                if previous_timestamp is not None
                else None
            ),
            previous_rate=(
                float(saved["previous_rate"])
                if saved.get("previous_rate") is not None
                else None
            ),
        )
