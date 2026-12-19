from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import HTTPException
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

from app.database import SessionLocal
from app.models import DatasetRecord


def forecast_sensor(
    dataset_id: int,
    sensor_column: str,
    horizon: int = 10,
    lag_count: int = 3,
    machine_id: str | None = None,
) -> dict[str, Any]:
    if horizon < 1 or horizon > 1000:
        raise HTTPException(status_code=422, detail="horizon must be between 1 and 1000.")
    if lag_count < 1 or lag_count > 100:
        raise HTTPException(status_code=422, detail="lag_count must be between 1 and 100.")

    db = SessionLocal()
    try:
        dataset = db.query(DatasetRecord).filter(DatasetRecord.id == dataset_id).first()
        if dataset is None:
            raise HTTPException(status_code=404, detail=f"Dataset {dataset_id} was not found.")
        frame = pd.read_csv(
            Path(dataset.file_path),
            encoding="utf-8-sig",
            sep=None,
            engine="python",
        )
    finally:
        db.close()

    if sensor_column not in frame.columns:
        raise HTTPException(status_code=422, detail=f"Sensor column '{sensor_column}' was not found.")
    time_column = next(
        (
            str(column)
            for column in frame.columns
            if str(column).strip().lower().replace("-", "_").replace(" ", "_")
            in {"timestamp", "timestamp_utc", "datetime", "date", "time", "cycle", "cycle_id", "cycle_index", "operating_cycle"}
        ),
        None,
    )
    if time_column is None:
        raise HTTPException(status_code=422, detail="A valid timestamp or cycle column is required.")

    asset_column = next(
        (
            str(column)
            for column in frame.columns
            if str(column).strip().lower().replace("-", "_").replace(" ", "_")
            in {"asset", "asset_id", "machine", "machine_id", "unit_id", "engine_id", "unit_number"}
        ),
        None,
    )
    if asset_column and machine_id is not None:
        frame = frame.loc[frame[asset_column].astype(str) == str(machine_id)].copy()
    if len(frame) < max(20, lag_count + 5):
        raise HTTPException(status_code=422, detail="The selected history is too short for chronological forecasting.")

    numeric_time = pd.to_numeric(frame[time_column], errors="coerce")
    if numeric_time.notna().all():
        frame["_time_sort"] = numeric_time.astype(float)
        time_kind = "numeric"
    else:
        parsed = pd.to_datetime(frame[time_column], errors="coerce", utc=True)
        if parsed.isna().any():
            raise HTTPException(status_code=422, detail="The time/cycle column contains invalid values.")
        frame["_time_sort"] = parsed
        time_kind = "datetime"
    frame["_sensor"] = pd.to_numeric(frame[sensor_column], errors="coerce")
    frame = frame.sort_values("_time_sort").drop_duplicates("_time_sort")
    frame = frame.dropna(subset=["_sensor"])
    if len(frame) < max(20, lag_count + 5):
        raise HTTPException(status_code=422, detail="The selected sensor history has insufficient valid observations.")

    lagged = pd.DataFrame({"y": frame["_sensor"].astype(float).to_numpy()})
    for lag in range(1, lag_count + 1):
        lagged[f"lag_{lag}"] = lagged["y"].shift(lag)
    lagged = lagged.dropna()
    if len(lagged) < 10:
        raise HTTPException(status_code=422, detail="After lag creation, fewer than 10 observations remain.")

    split_at = max(lag_count + 1, int(len(lagged) * 0.8))
    split_at = min(split_at, len(lagged) - 2)
    x_train = lagged.iloc[:split_at].drop(columns=["y"])
    y_train = lagged.iloc[:split_at]["y"]
    x_test = lagged.iloc[split_at:].drop(columns=["y"])
    y_test = lagged.iloc[split_at:]["y"]
    if x_test.empty:
        raise HTTPException(status_code=422, detail="The chronological holdout is too short.")

    model = RandomForestRegressor(n_estimators=150, min_samples_leaf=2, random_state=42, n_jobs=-1)
    model.fit(x_train, y_train)
    test_predictions = model.predict(x_test)
    mae = float(mean_absolute_error(y_test, test_predictions))
    rmse = float(np.sqrt(mean_squared_error(y_test, test_predictions)))
    baseline_predictions = np.full(len(y_test), y_train.iloc[-1], dtype=float)
    baseline_mae = float(mean_absolute_error(y_test, baseline_predictions))

    history = lagged["y"].tolist()
    future: list[float] = []
    recent = history[-lag_count:].copy()
    for _ in range(horizon):
        row = pd.DataFrame([{"lag_1": recent[-1]}] if lag_count == 1 else [
            {f"lag_{lag}": recent[-lag] for lag in range(1, lag_count + 1)}
        ])
        value = max(0.0, float(model.predict(row)[0]))
        future.append(value)
        recent.append(value)

    future_times: list[str] = []
    last_time = frame["_time_sort"].iloc[-1]
    if time_kind == "numeric":
        numeric_values = pd.to_numeric(frame["_time_sort"], errors="coerce")
        diffs = numeric_values.diff().dropna()
        step = float(diffs.median()) if not diffs.empty else 1.0
        future_times = [str(last_time + step * (index + 1)) for index in range(horizon)]
    else:
        diffs = pd.Series(frame["_time_sort"]).diff().dropna()
        step = diffs.median() if not diffs.empty else pd.Timedelta(days=1)
        future_times = [(last_time + step * (index + 1)).isoformat() for index in range(horizon)]

    return {
        "dataset_id": dataset.id,
        "machine_id": machine_id,
        "sensor_column": sensor_column,
        "model": "Lag-feature Random Forest",
        "horizon": horizon,
        "lag_count": lag_count,
        "metrics": {
            "mae": mae,
            "rmse": rmse,
            "baseline_mae": baseline_mae,
            "mape": None,
        },
        "historical": [
            {"time": str(time), "value": float(value)}
            for time, value in zip(frame["_time_sort"].tolist(), frame["_sensor"].tolist())
        ][-500:],
        "forecast": [
            {"time": time, "value": value}
            for time, value in zip(future_times, future)
        ],
        "limitations": [
            "Forecasting does not imply failure prediction.",
            "Evaluation used a chronological holdout, not random splitting.",
        ],
    }
