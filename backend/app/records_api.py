from __future__ import annotations

import asyncio
import json
import math
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from fastapi import APIRouter, Header, HTTPException, Query, Request
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import String, cast, or_

from app.database import SessionLocal
from app.failure_forecasting import (
    train_future_failure_forecasts,
    train_future_failure_from_rul,
)
from app.models import DatasetRecord, TrainingRecord
from app.schemas import FailureForecastTrainRequest, RULTrainRequest
from app.services import get_dataset_by_id, train_model, train_rul_model
from app.simulator_training import train_simulator_future_failure_forecast
from app.training_records import (
    ensure_legacy_training_records,
    resolve_training_job_id,
    run_recorded_training,
)

router = APIRouter(prefix="/api/records", tags=["records"])


class SaveRecordRequest(BaseModel):
    is_saved: bool


class BulkRecordRequest(BaseModel):
    record_ids: list[int] = Field(min_length=1, max_length=1000)

    @field_validator("record_ids")
    @classmethod
    def require_unique_ids(cls, record_ids: list[int]) -> list[int]:
        if len(set(record_ids)) != len(record_ids):
            raise ValueError("record_ids must not contain duplicates.")
        return record_ids


class BulkSaveRequest(BulkRecordRequest):
    is_saved: bool


class CompareRecordsRequest(BaseModel):
    record_ids: list[int] = Field(min_length=2, max_length=10)

    @field_validator("record_ids")
    @classmethod
    def require_unique_ids(cls, record_ids: list[int]) -> list[int]:
        if len(set(record_ids)) != len(record_ids):
            raise ValueError("record_ids must not contain duplicates.")
        return record_ids


class RerunRecordRequest(BaseModel):
    dataset_id: int | None = Field(default=None, gt=0)


def _read_json(value: str | None, fallback: Any) -> Any:
    try:
        return json.loads(value or "")
    except (TypeError, json.JSONDecodeError):
        return fallback


def _record_id(value: int) -> str:
    return f"REC-{value:06d}"


def _iso(value: datetime | None) -> str | None:
    return value.isoformat() if value is not None else None


def _summary(record: TrainingRecord) -> dict[str, Any]:
    return {
        "id": record.id,
        "record_id": _record_id(record.id),
        "training_job_id": record.training_job_id,
        "experiment_name": record.experiment_name,
        "model_name": record.model_name,
        "model_type": record.model_type,
        "experiment_category": record.experiment_category,
        "dataset_id": record.dataset_id,
        "dataset_name": record.dataset_name,
        "dataset_fingerprint": record.dataset_fingerprint,
        "dataset_row_count": record.dataset_row_count,
        "dataset_feature_count": record.dataset_feature_count,
        "target_column": record.target_column,
        "selected_features": _read_json(record.selected_features_json, []),
        "status": record.status,
        "is_saved": record.is_saved,
        "parent_record_id": record.parent_record_id,
        "model_version": record.model_version,
        "created_at": _iso(record.created_at),
        "started_at": _iso(record.started_at),
        "completed_at": _iso(record.completed_at),
        "duration_seconds": record.duration_seconds,
        "evaluation_metrics": _read_json(record.evaluation_metrics_json, {}),
        "error_details": record.error_details,
    }


def _detail(record: TrainingRecord, db=None) -> dict[str, Any]:
    dataset = (
        db.query(DatasetRecord).filter(DatasetRecord.id == record.dataset_id).first()
        if db is not None and record.dataset_id is not None
        else None
    )
    return {
        **_summary(record),
        "dataset_available": bool(
            dataset
            and dataset.source != "archived"
            and Path(dataset.file_path).is_file()
        ),
        "feature_mapping": _read_json(record.feature_mapping_json, {}),
        "preprocessing_config": _read_json(record.preprocessing_config_json, {}),
        "model_parameters": _read_json(record.model_parameters_json, {}),
        "training_config": _read_json(record.training_config_json, {}),
        "prediction_results": _read_json(record.prediction_results_json, {}),
        "experiment_ids": _read_json(record.experiment_ids_json, []),
        "logs": _read_json(record.logs_json, []),
    }


def _query_record(db, record_id: int) -> TrainingRecord:
    record = db.query(TrainingRecord).filter(TrainingRecord.id == record_id).first()
    if record is None:
        raise HTTPException(status_code=404, detail=f"Training record {record_id} was not found.")
    return record


@router.get("")
def list_records(
    search: str | None = None,
    status: Literal["completed", "failed", "in_progress"] | None = None,
    model_type: str | None = None,
    category: str | None = None,
    saved: bool | None = None,
    date_from: date | None = None,
    date_to: date | None = None,
    sort: Literal["newest", "oldest", "experiment_name", "duration", "status"] = "newest",
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
) -> dict[str, Any]:
    ensure_legacy_training_records()
    db = SessionLocal()
    try:
        query = db.query(TrainingRecord)
        if search and search.strip():
            term = f"%{search.strip()}%"
            query = query.filter(
                or_(
                    TrainingRecord.experiment_name.ilike(term),
                    TrainingRecord.model_name.ilike(term),
                    TrainingRecord.dataset_name.ilike(term),
                    TrainingRecord.training_job_id.ilike(term),
                    cast(TrainingRecord.id, String).ilike(term),
                )
            )
        if status:
            query = query.filter(TrainingRecord.status == status)
        if model_type:
            query = query.filter(TrainingRecord.model_type == model_type)
        if category:
            query = query.filter(TrainingRecord.experiment_category == category)
        if saved is not None:
            query = query.filter(TrainingRecord.is_saved.is_(saved))
        if date_from:
            query = query.filter(
                TrainingRecord.created_at
                >= datetime.combine(date_from, time.min, tzinfo=timezone.utc)
            )
        if date_to:
            query = query.filter(
                TrainingRecord.created_at
                < datetime.combine(date_to + timedelta(days=1), time.min, tzinfo=timezone.utc)
            )

        total = query.count()
        if sort == "oldest":
            query = query.order_by(TrainingRecord.created_at.asc(), TrainingRecord.id.asc())
        elif sort == "experiment_name":
            query = query.order_by(
                TrainingRecord.experiment_name.collate("NOCASE").asc(),
                TrainingRecord.id.desc(),
            )
        elif sort == "duration":
            query = query.order_by(
                TrainingRecord.duration_seconds.desc().nullslast(),
                TrainingRecord.id.desc(),
            )
        elif sort == "status":
            query = query.order_by(TrainingRecord.status.asc(), TrainingRecord.id.desc())
        else:
            query = query.order_by(TrainingRecord.created_at.desc(), TrainingRecord.id.desc())

        records = query.offset((page - 1) * page_size).limit(page_size).all()
        return {
            "items": [_summary(record) for record in records],
            "total": total,
            "page": page,
            "page_size": page_size,
            "counts": {
                "total": db.query(TrainingRecord).count(),
                "completed": db.query(TrainingRecord).filter(TrainingRecord.status == "completed").count(),
                "failed": db.query(TrainingRecord).filter(TrainingRecord.status == "failed").count(),
                "in_progress": db.query(TrainingRecord).filter(TrainingRecord.status == "in_progress").count(),
                "saved": db.query(TrainingRecord).filter(TrainingRecord.is_saved.is_(True)).count(),
            },
        }
    finally:
        db.close()


@router.get("/{record_id}")
def get_record(record_id: int) -> dict[str, Any]:
    db = SessionLocal()
    try:
        return _detail(_query_record(db, record_id), db)
    finally:
        db.close()


@router.patch("/{record_id}/save")
def save_record(record_id: int, payload: SaveRecordRequest) -> dict[str, Any]:
    db = SessionLocal()
    try:
        record = _query_record(db, record_id)
        record.is_saved = payload.is_saved
        db.commit()
        db.refresh(record)
        return {"record_id": record.id, "is_saved": record.is_saved}
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


@router.post("/bulk-save")
def bulk_save_records(payload: BulkSaveRequest) -> dict[str, Any]:
    db = SessionLocal()
    try:
        records = (
            db.query(TrainingRecord)
            .filter(TrainingRecord.id.in_(payload.record_ids))
            .all()
        )
        if len(records) != len(payload.record_ids):
            raise HTTPException(status_code=404, detail="One or more selected records were not found.")
        for record in records:
            record.is_saved = payload.is_saved
        db.commit()
        return {
            "updated_count": len(records),
            "is_saved": payload.is_saved,
            "record_ids": payload.record_ids,
        }
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


@router.delete("/{record_id}")
def delete_record(record_id: int) -> dict[str, Any]:
    db = SessionLocal()
    try:
        record = _query_record(db, record_id)
        deleted_record_id = record.id
        db.delete(record)
        db.commit()
        return {"deleted": True, "record_id": deleted_record_id}
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


@router.post("/bulk-delete")
def bulk_delete_records(payload: BulkRecordRequest) -> dict[str, Any]:
    db = SessionLocal()
    try:
        records = (
            db.query(TrainingRecord)
            .filter(TrainingRecord.id.in_(payload.record_ids))
            .all()
        )
        if len(records) != len(payload.record_ids):
            raise HTTPException(status_code=404, detail="One or more selected records were not found.")
        for record in records:
            db.delete(record)
        db.commit()
        return {"deleted_count": len(records), "record_ids": payload.record_ids}
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def _configuration_signature(record: TrainingRecord) -> tuple[Any, ...]:
    training = _read_json(record.training_config_json, {})
    request_config = training.get("request", {})
    mapping = _read_json(record.feature_mapping_json, {})
    target_mapping = mapping.get("target_mapping", {})
    models_value = _read_json(record.model_parameters_json, [])
    models = (
        models_value
        if isinstance(models_value, list)
        else [models_value] if isinstance(models_value, dict) else []
    )
    first_model = models[0] if models else {}
    parameters = first_model.get("parameters", {}) if isinstance(first_model, dict) else {}
    preprocessing_value = _read_json(record.preprocessing_config_json, [])
    preprocessing = (
        preprocessing_value
        if isinstance(preprocessing_value, list)
        else [preprocessing_value] if isinstance(preprocessing_value, dict) else []
    )
    first_preprocessing = preprocessing[0] if preprocessing else {}

    common = (
        record.model_type,
        record.dataset_fingerprint or f"dataset:{record.dataset_id}",
        record.target_column,
        target_mapping.get("positive") if isinstance(target_mapping, dict) else None,
        target_mapping.get("negative") if isinstance(target_mapping, dict) else None,
    )
    if record.model_type == "classification":
        return common + (
            parameters.get("split_strategy"),
            parameters.get("test_size"),
            parameters.get("validation_size"),
            parameters.get("random_state"),
        )
    if record.model_type == "rul_regression":
        schema = first_preprocessing.get("rul_schema", {})
        return common + (
            schema.get("target_unit"),
            schema.get("target_strategy"),
            parameters.get("split_strategy"),
            parameters.get("test_size"),
            parameters.get("random_state"),
        )
    if record.model_type == "future_failure_forecast":
        result = _read_json(record.prediction_results_json, {})
        horizons = result.get("horizons", [])
        horizon_parameters = {
            model.get("parameters", {}).get("horizon"): model.get("parameters", {}).get("target_definition")
            for model in models
            if isinstance(model, dict)
        }
        horizon_definitions = tuple(
            sorted(
                (
                    item.get("horizon"),
                    item.get("horizon_unit"),
                    horizon_parameters.get(item.get("horizon")),
                )
                for item in horizons
                if isinstance(item, dict)
            )
        )
        return common + (
            horizon_definitions,
            parameters.get("split_strategy"),
            parameters.get("test_size"),
            parameters.get("random_state"),
        )
    if record.model_type == "model_evaluation":
        return common + (
            request_config.get("experiment_id"),
            _read_json(record.prediction_results_json, {}).get("evaluation_split"),
        )
    return common


def _flatten_metrics(value: Any, prefix: str = "") -> dict[str, float]:
    flattened: dict[str, float] = {}
    if isinstance(value, dict):
        for key, child in value.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            flattened.update(_flatten_metrics(child, path))
    elif isinstance(value, list):
        for child in value:
            if not isinstance(child, dict):
                continue
            if "horizon" in child and "unit" in child:
                path = f"{prefix}.{child['horizon']:g}_{child['unit']}" if prefix else f"{child['horizon']:g}_{child['unit']}"
                flattened.update(_flatten_metrics(child.get("metrics"), path))
            else:
                flattened.update(_flatten_metrics(child, prefix))
    elif isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        flattened[prefix] = float(value)
    return flattened


@router.post("/compare")
def compare_records(payload: CompareRecordsRequest) -> dict[str, Any]:
    db = SessionLocal()
    try:
        records = (
            db.query(TrainingRecord)
            .filter(TrainingRecord.id.in_(payload.record_ids))
            .all()
        )
        if len(records) != len(payload.record_ids):
            raise HTTPException(status_code=404, detail="One or more selected records were not found.")
        records_by_id = {record.id: record for record in records}
        records = [records_by_id[record_id] for record_id in payload.record_ids]
        if any(record.status != "completed" for record in records):
            raise HTTPException(
                status_code=409,
                detail="Only completed records can be compared.",
            )

        compatible = len({_configuration_signature(record) for record in records}) == 1
        flattened = [
            _flatten_metrics(_read_json(record.evaluation_metrics_json, {}))
            for record in records
        ]
        common_metrics = set.intersection(*(set(metrics) for metrics in flattened))
        metrics = []
        if compatible:
            for name in sorted(common_metrics):
                metrics.append(
                    {
                        "name": name,
                        "values": [
                            {"record_id": record.id, "value": values[name]}
                            for record, values in zip(records, flattened, strict=True)
                        ],
                    }
                )

        return {
            "compatible": compatible,
            "message": (
                "Metric definitions and evaluation conditions match."
                if compatible
                else "Metrics are omitted because the task, dataset, target, or evaluation conditions differ."
            ),
            "records": [
                {
                    "id": record.id,
                    "record_id": _record_id(record.id),
                    "experiment_name": record.experiment_name,
                    "model_name": record.model_name,
                    "model_type": record.model_type,
                    "dataset_name": record.dataset_name,
                    "target_column": record.target_column,
                    "selected_features": _read_json(record.selected_features_json, []),
                    "training_config": _read_json(record.training_config_json, {}),
                }
                for record in records
            ],
            "metrics": metrics,
        }
    finally:
        db.close()


def _load_rerun_record(record_id: int) -> TrainingRecord:
    db = SessionLocal()
    try:
        return _query_record(db, record_id)
    finally:
        db.close()


@router.post("/{record_id}/rerun")
async def rerun_record(
    record_id: int,
    request: Request,
    payload: RerunRecordRequest | None = None,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
) -> dict[str, Any]:
    original = _load_rerun_record(record_id)
    if original.status == "in_progress":
        raise HTTPException(status_code=409, detail="An in-progress training record cannot be rerun.")

    training_config = _read_json(original.training_config_json, {})
    source_mode = training_config.get("source_mode")
    original_request = dict(training_config.get("request", {}))
    feature_mapping = _read_json(original.feature_mapping_json, {})
    requested_dataset_id = payload.dataset_id if payload else None
    dataset_id = requested_dataset_id or original.dataset_id

    if source_mode == "legacy":
        parameters = _read_json(original.model_parameters_json, {})
        preprocessing = _read_json(original.preprocessing_config_json, {})
        if original.model_type == "classification":
            source_mode = "classification"
            original_request = {
                "dataset_id": dataset_id,
                "algorithm": original.model_name,
                "test_size": parameters.get("test_size", 0.2),
                "random_state": parameters.get("random_state", 42),
                "feature_set": parameters.get("feature_set", "baseline"),
            }
        elif original.model_type == "rul_regression":
            schema = preprocessing.get("rul_schema", {})
            source_mode = "rul"
            original_request = {
                "dataset_id": dataset_id,
                "asset_column": schema.get("asset_column"),
                "time_column": schema.get("time_column"),
                "target_column": schema.get("target_column"),
                "failure_time_column": schema.get("failure_time_column"),
                "derive_from_run_to_failure": (
                    schema.get("target_strategy") == "run_to_failure_endpoints"
                ),
                "target_unit": schema.get("target_unit", "hours"),
                "algorithm": original.model_name,
                "test_size": parameters.get("test_size", 0.25),
                "random_state": parameters.get("random_state", 42),
            }
        elif original.model_type == "future_failure_forecast":
            source_mode = (
                "from_rul"
                if parameters.get("rul_target_column")
                or "RUL target" in str(parameters.get("target_definition", ""))
                else "direct"
            )
            if parameters.get("horizon") is None or parameters.get("horizon_unit") is None:
                raise HTTPException(
                    status_code=409,
                    detail="This historical forecast record is missing its original horizon configuration and cannot be rerun.",
                )
            original_request = {
                "dataset_id": dataset_id,
                "algorithm": original.model_name,
                "horizons": [parameters.get("horizon")],
                "horizon_unit": parameters.get("horizon_unit"),
                "test_size": parameters.get("test_size", 0.2),
                "random_state": parameters.get("random_state", 42),
                **(
                    {"risk_thresholds": parameters["risk_thresholds"]}
                    if parameters.get("risk_thresholds") is not None
                    else {}
                ),
            }

    if source_mode == "simulator":
        if requested_dataset_id is not None:
            raise HTTPException(
                status_code=422,
                detail="Simulator records do not accept a replacement dataset.",
            )
        execute = train_simulator_future_failure_forecast
        algorithm = original.model_name
        rerun_dataset_id = None
    else:
        if dataset_id is None:
            raise HTTPException(
                status_code=409,
                detail="This record has no dataset reference and cannot be rerun.",
            )
        try:
            dataset = get_dataset_by_id(dataset_id)
        except HTTPException as error:
            if requested_dataset_id is None and error.status_code == 404:
                raise HTTPException(
                    status_code=409,
                    detail="The original dataset is unavailable. Upload it again, select the matching dataset, and retry.",
                ) from error
            raise
        if (
            original.dataset_fingerprint
            and dataset.fingerprint
            and original.dataset_fingerprint != dataset.fingerprint
        ):
            raise HTTPException(
                status_code=409,
                detail="The referenced dataset has changed. Restore the original dataset version before rerunning.",
            )
        if (
            requested_dataset_id is not None
            and requested_dataset_id != original.dataset_id
            and (
                not original.dataset_fingerprint
                or dataset.fingerprint != original.dataset_fingerprint
            )
        ):
            raise HTTPException(
                status_code=409,
                detail="The selected replacement dataset does not match the original dataset version.",
            )
        if not Path(dataset.file_path).is_file():
            raise HTTPException(
                status_code=404,
                detail="The original dataset file is unavailable. Upload or select the original dataset before rerunning.",
            )
        rerun_dataset_id = dataset_id
        original_request["dataset_id"] = dataset_id

        if original.model_type == "classification":
            algorithm = str(original_request.get("algorithm", original.model_name))
            test_size = float(original_request.get("test_size", 0.2))
            random_state = int(original_request.get("random_state", 42))
            feature_set = str(original_request.get("feature_set", "baseline"))
            execute = lambda: train_model(
                dataset_id,
                algorithm,
                test_size,
                random_state,
                feature_set,
                configuration_override=feature_mapping,
            )
        elif original.model_type == "rul_regression":
            try:
                rerun_payload = RULTrainRequest.model_validate(original_request)
            except Exception as error:
                raise HTTPException(
                    status_code=409,
                    detail="The original RUL training configuration is incomplete and cannot be rerun.",
                ) from error
            algorithm = rerun_payload.algorithm
            execute = lambda: train_rul_model(
                rerun_payload,
                configuration_override=feature_mapping,
            )
        elif original.model_type == "future_failure_forecast":
            try:
                rerun_payload = FailureForecastTrainRequest.model_validate(original_request)
            except Exception as error:
                raise HTTPException(
                    status_code=409,
                    detail="The original future-failure training configuration is incomplete and cannot be rerun.",
                ) from error
            algorithm = rerun_payload.algorithm
            if source_mode == "from_rul":
                execute = lambda: train_future_failure_from_rul(
                    rerun_payload,
                    configuration_override=feature_mapping,
                )
            else:
                execute = lambda: train_future_failure_forecasts(
                    rerun_payload,
                    configuration_override=feature_mapping,
                )
        else:
            raise HTTPException(
                status_code=409,
                detail="This record's experiment type does not support rerunning.",
            )

    rerun_config = {
        **training_config,
        "source_mode": source_mode,
        "request": original_request,
        "parent_record_id": original.id,
    }
    rerun_job_id = resolve_training_job_id(idempotency_key or uuid4().hex)
    result = await asyncio.to_thread(
        run_recorded_training,
        training_job_id=rerun_job_id,
        model_type=original.model_type,
        algorithm=algorithm,
        dataset_id=rerun_dataset_id,
        training_config=rerun_config,
        execute=execute,
        parent_record_id=original.id,
    )
    if original.model_type == "future_failure_forecast":
        prediction_engine = getattr(request.app.state, "prediction_engine", None)
        if prediction_engine is not None:
            await prediction_engine.refresh()
    new_record_id = _find_training_record_id(rerun_job_id)
    return {"training": result, "record": _get_detail_payload(new_record_id)}


def _find_training_record_id(job_id: str) -> int:
    db = SessionLocal()
    try:
        record = (
            db.query(TrainingRecord)
            .filter(TrainingRecord.training_job_id == job_id)
            .first()
        )
        if record is None:
            raise RuntimeError("The rerun completed without a persisted training record.")
        return record.id
    finally:
        db.close()


def _get_detail_payload(record_id: int) -> dict[str, Any]:
    db = SessionLocal()
    try:
        return _detail(_query_record(db, record_id), db)
    finally:
        db.close()
