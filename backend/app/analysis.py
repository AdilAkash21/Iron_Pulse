from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import HTTPException

from app.database import SessionLocal
from app.dataset_understanding import build_dataset_profile
from app.models import DatasetRecord
from app.services import _read_dataset


def analyze_dataset(dataset_id: int) -> dict[str, Any]:
    db = SessionLocal()
    try:
        dataset = db.query(DatasetRecord).filter(DatasetRecord.id == dataset_id).first()
        if dataset is None:
            raise HTTPException(status_code=404, detail=f"Dataset {dataset_id} was not found.")
        path = Path(dataset.file_path)
        if not path.is_file():
            raise HTTPException(status_code=404, detail="The dataset file is no longer available.")
        try:
            configuration = json.loads(dataset.configuration_json or "{}")
        except json.JSONDecodeError as error:
            raise HTTPException(
                status_code=409,
                detail="Saved dataset configuration is invalid; review and save the mappings again.",
            ) from error
        source_format = configuration.get("source_format") or path.suffix.lstrip(".").lower()
        frame = _read_dataset(path, allow_unlabeled=True)
        profile = build_dataset_profile(frame, configuration, source_format)
        profile["dataset"].update(
            {
                "id": dataset.id,
                "name": dataset.name,
                "task_type": dataset.task_type,
                "validation_status": dataset.validation_status,
                "target_column": dataset.target_column,
                "feature_count": dataset.feature_count,
                "file_size_bytes": dataset.file_size_bytes,
                "capabilities": json.loads(dataset.capabilities_json or "[]"),
                "rul_schema": json.loads(dataset.rul_schema_json or "{}"),
            }
        )
        profile["rul_unit"] = configuration.get("rul_unit")
        profile["detected"]["registered_target"] = dataset.target_column
        profile["detected"]["missing_values"] = profile["dataset"]["missing_value_count"]
        profile["detected"]["duplicate_records"] = profile["dataset"]["duplicate_record_count"]
        profile["recommendations"] = profile["missing_information"]
        profile["relationships"] = configuration.get("relationships", [])
        return profile
    finally:
        db.close()
