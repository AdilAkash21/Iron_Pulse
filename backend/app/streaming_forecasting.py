from __future__ import annotations

import math
from datetime import datetime, timedelta
from typing import Sequence

import numpy as np

from app.simulator import SensorValues, TelemetryMessage

SENSOR_FIELDS = tuple(SensorValues.model_fields)
MIN_HISTORY_POINTS = 10
MAX_HISTORY_POINTS = 30
MIN_TRAINING_POINTS = 5
MIN_VALIDATION_POINTS = 3
DEFAULT_FORECAST_STEPS = 6


def _fit_line(times: np.ndarray, values: np.ndarray) -> tuple[float, float]:
    origin = float(times[0])
    design = np.column_stack((np.ones(len(times)), times - origin))
    intercept, slope = np.linalg.lstsq(design, values, rcond=None)[0]
    return float(intercept), float(slope)


def forecast_sensor_readings(
    readings: Sequence[TelemetryMessage],
    *,
    forecast_steps: int = DEFAULT_FORECAST_STEPS,
) -> dict:
    if forecast_steps < 1:
        raise ValueError("forecast_steps must be positive")

    recent = list(readings[-MAX_HISTORY_POINTS:])
    base_result = {
        "available": False,
        "status": "warming_up",
        "method": "chronological linear trend",
        "forecast_steps": forecast_steps,
        "sensor_forecasts": {},
    }
    if len(recent) < MIN_HISTORY_POINTS:
        return {
            **base_result,
            "reason": (
                f"At least {MIN_HISTORY_POINTS} recent readings are required "
                "before sensor forecasts can be evaluated."
            ),
        }

    forecasts: dict[str, dict] = {}
    step_intervals = [
        (right.timestamp - left.timestamp).total_seconds()
        for left, right in zip(recent, recent[1:])
        if (right.timestamp - left.timestamp).total_seconds() > 0
    ]
    if not step_intervals:
        return {
            **base_result,
            "status": "unsupported",
            "reason": "Recent readings do not contain a valid time interval.",
        }
    sample_interval = float(np.median(step_intervals))

    for field_name in SENSOR_FIELDS:
        samples = [
            (reading.timestamp, float(value))
            for reading in recent
            if (value := getattr(reading.sensor_values, field_name)) is not None
            and math.isfinite(float(value))
        ]
        deduplicated: dict[float, tuple[datetime, float]] = {
            timestamp.timestamp(): (timestamp, value)
            for timestamp, value in samples
        }
        ordered = [deduplicated[key] for key in sorted(deduplicated)]
        if len(ordered) < MIN_HISTORY_POINTS:
            continue

        times = np.asarray(
            [(timestamp - ordered[0][0]).total_seconds() for timestamp, _ in ordered],
            dtype=float,
        )
        values = np.asarray([value for _, value in ordered], dtype=float)
        if not np.isfinite(times).all() or not np.isfinite(values).all():
            continue

        validation_count = max(
            MIN_VALIDATION_POINTS,
            int(math.ceil(len(ordered) * 0.2)),
        )
        train_end = len(ordered) - validation_count
        if train_end < MIN_TRAINING_POINTS:
            continue

        validation_intercept, validation_slope = _fit_line(
            times[:train_end],
            values[:train_end],
        )
        validation_predictions = (
            validation_intercept
            + validation_slope * (times[train_end:] - times[0])
        )
        validation_mae = float(
            np.mean(np.abs(values[train_end:] - validation_predictions))
        )
        persistence_mae = float(
            np.mean(np.abs(values[train_end:] - values[train_end - 1]))
        )
        validation = {
            "points": validation_count,
            "mae": validation_mae,
            "persistence_mae": persistence_mae,
        }
        if (
            not math.isfinite(validation_mae)
            or not math.isfinite(persistence_mae)
            or persistence_mae <= 1e-12
            or validation_mae >= persistence_mae
        ):
            forecasts[field_name] = {
                "status": "unsupported",
                "unit": recent[-1].units.get(field_name),
                "history_points": len(ordered),
                "validation": validation,
                "forecast": [],
                "reason": (
                    "The chronological trend did not outperform a persistence "
                    "baseline on held-out readings."
                ),
            }
            continue

        intercept, slope = _fit_line(times, values)
        latest_time, _ = ordered[-1]
        future_times = times[-1] + sample_interval * np.arange(
            1,
            forecast_steps + 1,
            dtype=float,
        )
        future_values = intercept + slope * (future_times - times[0])
        if not np.isfinite(future_values).all():
            continue

        forecasts[field_name] = {
            "status": "completed",
            "unit": recent[-1].units.get(field_name),
            "history_points": len(ordered),
            "validation": validation,
            "forecast": [
                {
                    "timestamp": (
                        latest_time + timedelta(seconds=sample_interval * offset)
                    ).isoformat(),
                    "value": float(value),
                }
                for offset, value in enumerate(future_values, start=1)
            ],
        }

    available = any(
        item["status"] == "completed"
        for item in forecasts.values()
    )
    return {
        **base_result,
        "available": available,
        "status": "completed" if available else "unsupported",
        "sample_interval_seconds": sample_interval,
        "sensor_forecasts": forecasts,
        "reason": None if available else (
            "No sensor trend passed chronological comparison with the persistence baseline."
        ),
    }
