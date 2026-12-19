from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import HTTPException
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.database import SessionLocal
from app.models import DatasetRecord


def detect_anomalies(dataset_id: int, contamination: float = 0.05) -> dict[str, Any]:
    if not 0.01 <= contamination <= 0.5:
        raise HTTPException(status_code=422, detail="contamination must be between 0.01 and 0.5.")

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

    numeric = frame.select_dtypes(include=["number"])
    numeric = numeric.loc[:, numeric.nunique(dropna=True) > 1]
    if len(frame) < 20 or numeric.empty:
        raise HTTPException(
            status_code=422,
            detail="Anomaly detection requires at least 20 rows and one varying numeric feature.",
        )

    pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("detector", IsolationForest(contamination=contamination, random_state=42, n_jobs=-1)),
        ]
    )
    predictions = pipeline.fit_predict(numeric)
    scores = pipeline.named_steps["detector"].decision_function(
        pipeline.named_steps["scaler"].transform(
            pipeline.named_steps["imputer"].transform(numeric)
        )
    )
    anomaly_flags = predictions == -1

    normalized_asset = next(
        (
            str(column)
            for column in frame.columns
            if str(column).strip().lower().replace("-", "_").replace(" ", "_")
            in {"asset", "asset_id", "machine", "machine_id", "unit_id", "engine_id", "unit_number"}
        ),
        None,
    )
    normalized_time = next(
        (
            str(column)
            for column in frame.columns
            if str(column).strip().lower().replace("-", "_").replace(" ", "_")
            in {"timestamp", "timestamp_utc", "datetime", "date", "time", "cycle", "cycle_index", "operating_cycle"}
        ),
        None,
    )

    anomalies: list[dict[str, Any]] = []
    imputed = pd.DataFrame(
        pipeline.named_steps["imputer"].transform(numeric),
        columns=numeric.columns,
    )
    feature_means = numeric.mean()
    feature_stds = numeric.std(ddof=0).replace(0, np.nan)
    for index in np.flatnonzero(anomaly_flags):
        deviations = ((imputed.iloc[index] - feature_means) / feature_stds).abs()
        affected = deviations.nlargest(3)
        affected_sensors = [
            str(sensor)
            for sensor, deviation in affected.items()
            if pd.notna(deviation) and deviation >= 2
        ]
        record: dict[str, Any] = {
            "row_index": int(index),
            "score": float(scores[index]),
            "affected_sensors": affected_sensors,
        }
        if normalized_asset:
            record["machine_id"] = None if pd.isna(frame.iloc[index][normalized_asset]) else str(frame.iloc[index][normalized_asset])
        if normalized_time:
            record["timestamp"] = str(frame.iloc[index][normalized_time])
        anomalies.append(record)

    machine_summary: list[dict[str, Any]] = []
    if normalized_asset:
        temp = pd.DataFrame({"machine": frame[normalized_asset].astype(str), "anomaly": anomaly_flags})
        for machine, group in temp.groupby("machine", sort=False):
            count = int(group["anomaly"].sum())
            machine_summary.append({
                "machine_id": str(machine),
                "observations": int(len(group)),
                "anomalies": count,
                "anomaly_percentage": round(count * 100 / len(group), 3),
            })

    count = int(anomaly_flags.sum())
    return {
        "dataset_id": dataset.id,
        "model": "Isolation Forest",
        "contamination": contamination,
        "observations_analyzed": int(len(frame)),
        "anomaly_count": count,
        "anomaly_percentage": round(count * 100 / len(frame), 3),
        "feature_columns": numeric.columns.tolist(),
        "machine_summary": machine_summary,
        "anomalies": anomalies[:500],
        "limitations": [
            "An anomaly is unusual behavior, not a confirmed machine failure.",
            "Contamination is a starting assumption and should be calibrated for the operating context.",
        ],
    }
