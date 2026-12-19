from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import HTTPException

from app.database import SessionLocal
from app.models import DatasetRecord


def _normalize(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")


def _find_column(frame: pd.DataFrame, candidates: set[str]) -> str | None:
    for column in frame.columns:
        if _normalize(str(column)) in candidates:
            return str(column)
    return None


def analyze_dataset(dataset_id: int) -> dict[str, Any]:
    db = SessionLocal()
    try:
        dataset = db.query(DatasetRecord).filter(DatasetRecord.id == dataset_id).first()
        if dataset is None:
            raise HTTPException(status_code=404, detail=f"Dataset {dataset_id} was not found.")
        path = Path(dataset.file_path)
        if not path.is_file():
            raise HTTPException(status_code=404, detail="The dataset file is no longer available.")

        frame = pd.read_csv(
            path,
            encoding="utf-8-sig",
            sep=None,
            engine="python",
        )
        target_column = _find_column(
            frame,
            {
                "machine_failure",
                "failure_status",
                "failure_label",
                "failure",
                "failed",
                "fault",
                "fault_detected",
                "target",
                "label",
                "class",
                "outcome",
            },
        )
        rul_column = _find_column(
            frame,
            {
                "rul",
                "rul_hours",
                "rul_cycles",
                "remaining_useful_life",
                "remaining_life_hours",
                "remaining_life_cycles",
                "remaining_useful_life_cycles",
            },
        )
        asset_column = _find_column(
            frame,
            {"asset", "asset_id", "machine", "machine_id", "unit_id", "engine_id", "unit_number"},
        )
        time_column = _find_column(
            frame,
            {"timestamp", "timestamp_utc", "datetime", "date", "time", "cycle", "cycle_id", "cycle_index", "operating_cycle"},
        )
        failure_time_column = _find_column(
            frame,
            {"failure_timestamp", "failure_timestamp_utc", "failure_date", "failure_time"},
        )

        numeric_columns = frame.select_dtypes(include=["number"]).columns.tolist()
        categorical_columns = [str(column) for column in frame.columns if column not in numeric_columns]
        missing_count = int(frame.isna().sum().sum())
        duplicate_count = int(frame.duplicated().sum())

        failure_assessment: dict[str, Any]
        if target_column:
            values = pd.to_numeric(frame[target_column], errors="coerce")
            counts = values.value_counts(dropna=True)
            complete_binary = values.notna().all() and set(counts.index.tolist()).issubset({0, 1})
            eligible = complete_binary and len(counts) == 2 and int(counts.min()) >= 4
            failure_assessment = {
                "status": "Eligible" if eligible else "Requires additional information",
                "evidence": [f"Detected target column '{target_column}'", f"Class counts: {counts.to_dict()}"],
                "missing_requirements": [] if eligible else ["A complete binary 0/1 target with at least four examples of each class."],
                "recommended_algorithm": "Logistic Regression or ensemble classifier",
                "problems": [] if eligible else ["The target is incomplete or has insufficient class coverage."],
            }
        else:
            failure_assessment = {
                "status": "Not eligible",
                "evidence": ["No recognized verified binary failure target was detected."],
                "missing_requirements": ["A complete binary failure label independent of sensor values."],
                "recommended_algorithm": None,
                "problems": ["Failure prediction requires a verified target."],
            }

        rul_assessment: dict[str, Any]
        if rul_column or failure_time_column:
            target_source = "existing RUL label" if rul_column else "derivable from a verified failure timestamp"
            problems: list[str] = []
            if asset_column is None:
                problems.append("No machine or asset identifier was detected.")
            if time_column is None:
                problems.append("No timestamp or cycle field was detected.")
            if rul_column:
                rul_values = pd.to_numeric(frame[rul_column], errors="coerce")
                if rul_values.isna().any() or not np.isfinite(rul_values.to_numpy(dtype=float)).all() or (rul_values < 0).any():
                    problems.append("Existing RUL values contain missing, infinite, or negative values.")
                if rul_values.nunique(dropna=True) < 2:
                    problems.append("Existing RUL values do not vary.")
            status = "Eligible with limitations" if asset_column and time_column and not problems else "Requires additional information"
            rul_assessment = {
                "status": status,
                "evidence": [
                    f"Target source: {target_source}",
                    f"Asset column: {asset_column or 'not detected'}",
                    f"Time/cycle column: {time_column or 'not detected'}",
                ],
                "missing_requirements": problems,
                "recommended_preprocessing": ["Machine-level sorting", "median/mode imputation", "lag or trend features where justified"],
                "recommended_algorithm": "Random Forest or Gradient Boosting regressor",
                "problems": problems,
                "label_provenance": "verified only if the failure timestamp is established and independently verifiable",
            }
        else:
            rul_assessment = {
                "status": "Not eligible",
                "evidence": ["No existing RUL target or failure endpoint was detected."],
                "missing_requirements": ["Verified run-to-failure histories or established RUL labels."],
                "recommended_preprocessing": [],
                "recommended_algorithm": None,
                "problems": ["Unlabeled sensor histories must not be converted into artificial RUL targets."],
                "label_provenance": "unverified",
            }

        anomaly_assessment = {
            "status": "Eligible" if len(numeric_columns) >= 1 and len(frame) >= 20 else "Requires additional information",
            "evidence": [f"{len(numeric_columns)} numeric column(s)", f"{len(frame)} observations"],
            "missing_requirements": [] if len(numeric_columns) >= 1 and len(frame) >= 20 else ["At least 20 rows and one varying numeric feature."],
            "recommended_preprocessing": ["Median imputation", "standard scaling", "varying feature selection"],
            "recommended_algorithm": "Isolation Forest",
            "problems": [],
        }

        chronological = False
        duplicate_timestamps = 0
        if time_column:
            raw_time = frame[time_column]
            numeric_time = pd.to_numeric(raw_time, errors="coerce")
            parsed_time = pd.to_datetime(raw_time, errors="coerce", utc=True)
            use_numeric = numeric_time.notna().sum() == len(frame)
            time_values = numeric_time if use_numeric else parsed_time
            chronological = bool(time_values.notna().all() and time_values.is_monotonic_increasing)
            duplicate_timestamps = int(time_values.duplicated().sum())
        forecast_problems: list[str] = []
        if time_column is None:
            forecast_problems.append("No timestamp or cycle field was detected.")
        if not chronological:
            forecast_problems.append("The time field is missing, invalid, or not monotonic.")
        if len(frame) < 20:
            forecast_problems.append("At least 20 chronological observations are recommended.")
        if duplicate_timestamps:
            forecast_problems.append(f"{duplicate_timestamps} duplicate time values were detected.")
        forecast_assessment = {
            "status": "Eligible" if not forecast_problems and numeric_columns else "Requires additional information",
            "evidence": [
                f"Time/cycle column: {time_column or 'not detected'}",
                f"Chronological structure: {'detected' if chronological else 'not detected'}",
                f"{len(frame)} observations",
            ],
            "missing_requirements": forecast_problems,
            "recommended_preprocessing": ["Chronological train/test split", "lag features", "median imputation"],
            "recommended_algorithm": "Lag-feature Random Forest",
            "problems": forecast_problems,
        }

        return {
            "dataset": {
                "id": dataset.id,
                "name": dataset.name,
                "row_count": len(frame),
                "column_count": len(frame.columns),
                "detected_asset_column": asset_column,
                "detected_time_column": time_column,
            },
            "detected": {
                "numeric_columns": numeric_columns,
                "categorical_columns": categorical_columns,
                "timestamp_column": time_column,
                "machine_identifier": asset_column,
                "failure_target": target_column,
                "rul_target": rul_column,
                "failure_endpoint": failure_time_column,
                "missing_values": missing_count,
                "duplicate_records": duplicate_count,
            },
            "capabilities": {
                "failure_prediction": failure_assessment,
                "rul_prediction": rul_assessment,
                "anomaly_detection": anomaly_assessment,
                "time_series_forecasting": forecast_assessment,
            },
            "recommendations": [
                item
                for assessment in (
                    failure_assessment,
                    rul_assessment,
                    anomaly_assessment,
                    forecast_assessment,
                )
                for item in assessment.get("missing_requirements", [])[:1]
            ],
        }
    finally:
        db.close()
