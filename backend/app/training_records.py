from __future__ import annotations

import json
import logging
import threading
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from fastapi import HTTPException
from sqlalchemy.exc import IntegrityError

from app.database import SessionLocal, init_db
from app.models import (
    DatasetRecord,
    ExperimentRecord,
    TrainingRecord,
    TrainingRecordMigration,
)

logger = logging.getLogger(__name__)
_BACKFILL_LOCK = threading.Lock()
_LEGACY_BACKFILL_KEY = "legacy_experiments_v1"


def _read_json(value: str | None, fallback: Any) -> Any:
    try:
        return json.loads(value or "")
    except (TypeError, json.JSONDecodeError):
        return fallback


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(value: datetime | None) -> str | None:
    return value.isoformat() if value is not None else None


def _display_status(status: str | None) -> str:
    return "completed" if status == "completed" else "failed"


def ensure_legacy_training_records() -> None:
    init_db()
    with _BACKFILL_LOCK:
        db = SessionLocal()
        try:
            if db.get(TrainingRecordMigration, _LEGACY_BACKFILL_KEY) is not None:
                return

            experiments = (
                db.query(ExperimentRecord)
                .order_by(ExperimentRecord.id.asc())
                .all()
            )
            for experiment in experiments:
                job_id = f"legacy-experiment-{experiment.id}"
                if (
                    db.query(TrainingRecord.id)
                    .filter(TrainingRecord.training_job_id == job_id)
                    .first()
                ):
                    continue
                dataset = (
                    db.query(DatasetRecord)
                    .filter(DatasetRecord.id == experiment.dataset_id)
                    .first()
                )
                mapping = _read_json(
                    dataset.configuration_json if dataset else None,
                    {},
                )
                parameters = _read_json(experiment.parameters_json, {})
                preprocessing = _read_json(experiment.preprocessing_json, {})
                metrics = _read_json(experiment.metrics_json, {})
                features = _read_json(experiment.feature_columns_json, [])
                status = _display_status(experiment.status)
                created_at = experiment.created_at or _now()
                db.add(
                    TrainingRecord(
                        training_job_id=job_id,
                        experiment_name=f"{experiment.task_type} · {experiment.algorithm}",
                        model_name=experiment.algorithm,
                        model_type=experiment.task_type,
                        experiment_category=experiment.task_type,
                        dataset_id=experiment.dataset_id,
                        dataset_name=dataset.name if dataset else None,
                        dataset_fingerprint=(
                            dataset.fingerprint if dataset else experiment.source_fingerprint
                        ),
                        dataset_row_count=dataset.row_count if dataset else None,
                        dataset_feature_count=dataset.feature_count if dataset else None,
                        target_column=dataset.target_column if dataset else None,
                        feature_mapping_json=json.dumps(mapping, allow_nan=False),
                        selected_features_json=json.dumps(features, allow_nan=False),
                        preprocessing_config_json=json.dumps(preprocessing, allow_nan=False),
                        model_parameters_json=json.dumps(parameters, allow_nan=False),
                        training_config_json=json.dumps(
                            {
                                "source_mode": "legacy",
                                "request": parameters,
                            },
                            allow_nan=False,
                        ),
                        evaluation_metrics_json=json.dumps(metrics, allow_nan=False),
                        prediction_results_json=json.dumps(
                            {"metrics": metrics},
                            allow_nan=False,
                        ),
                        experiment_ids_json=json.dumps([experiment.id]),
                        status=status,
                        error_details=(
                            experiment.status
                            if status == "failed"
                            else None
                        ),
                        logs_json=json.dumps(
                            [
                                {
                                    "at": _iso(created_at),
                                    "level": "info",
                                    "message": "Imported from the existing experiment history.",
                                }
                            ],
                            allow_nan=False,
                        ),
                        is_saved=False,
                        model_version=experiment.model_version,
                        created_at=created_at,
                    )
                )

            db.add(
                TrainingRecordMigration(
                    key=_LEGACY_BACKFILL_KEY,
                    completed_at=_now(),
                )
            )
            db.commit()
        except Exception:
            db.rollback()
            logger.exception("Could not import existing experiments into Records.")
            raise
        finally:
            db.close()


def _serialize(value: Any) -> str:
    return json.dumps(value, ensure_ascii=True, allow_nan=False)


def _extract_experiment_ids(result: dict[str, Any]) -> list[int]:
    ids: list[int] = []
    direct_id = result.get("experiment_id")
    if isinstance(direct_id, int):
        ids.append(direct_id)
    for item in result.get("horizons", []):
        if isinstance(item, dict) and isinstance(item.get("experiment_id"), int):
            ids.append(item["experiment_id"])
    return list(dict.fromkeys(ids))


def _result_status(result: dict[str, Any]) -> str:
    status = result.get("status")
    if status in {"failed", "rejected", "quality_gate_failed", "unsupported"}:
        return "failed"
    horizons = result.get("horizons")
    if isinstance(horizons, list):
        return (
            "completed"
            if any(
                isinstance(item, dict) and item.get("status") == "completed"
                for item in horizons
            )
            else "failed"
        )
    return "completed"


def _result_error(result: dict[str, Any], status: str) -> str | None:
    if status != "failed":
        return None
    reason = result.get("reason")
    if isinstance(reason, str) and reason:
        return reason
    if result.get("status") == "quality_gate_failed":
        return "The model did not pass the training quality gate."
    horizons = result.get("horizons")
    if isinstance(horizons, list):
        reasons = [
            item.get("reason")
            for item in horizons
            if isinstance(item, dict) and isinstance(item.get("reason"), str)
        ]
        if reasons:
            return "; ".join(dict.fromkeys(reasons))
    return "Training did not produce a supported model."


def _format_error(error: Exception) -> tuple[str, int | None]:
    if isinstance(error, HTTPException):
        detail = error.detail
        message = detail if isinstance(detail, str) else json.dumps(detail, ensure_ascii=True)
        return message, error.status_code
    return str(error) or error.__class__.__name__, None


def _snapshot_dataset(db, dataset_id: int | None) -> tuple[DatasetRecord | None, dict[str, Any]]:
    if dataset_id is None:
        return None, {}
    dataset = db.query(DatasetRecord).filter(DatasetRecord.id == dataset_id).first()
    if dataset is None:
        return None, {}
    return dataset, _read_json(dataset.configuration_json, {})


def _start_log() -> str:
    return _serialize(
        [
            {
                "at": _iso(_now()),
                "level": "info",
                "message": "Training started.",
            }
        ]
    )


def resolve_training_job_id(value: str | None) -> str:
    if value is None or not value.strip():
        return uuid4().hex
    normalized = value.strip()
    if len(normalized) > 128:
        raise HTTPException(
            status_code=422,
            detail="Idempotency-Key must be 128 characters or fewer.",
        )
    return normalized


def _replay_or_raise(existing: TrainingRecord, config_json: str) -> dict[str, Any]:
    if existing.training_config_json != config_json:
        raise HTTPException(
            status_code=409,
            detail="Idempotency-Key was already used with a different training configuration.",
        )
    if existing.status == "in_progress":
        raise HTTPException(
            status_code=409,
            detail="A training job with this Idempotency-Key is already in progress.",
        )
    if existing.response_json:
        return json.loads(existing.response_json)
    raise HTTPException(
        status_code=existing.error_status_code or 500,
        detail=existing.error_details or "The original training attempt failed.",
    )


def _start_record(
    *,
    job_id: str,
    model_type: str,
    algorithm: str,
    dataset_id: int | None,
    training_config: dict[str, Any],
    parent_record_id: int | None,
) -> TrainingRecord | dict[str, Any]:
    config_json = _serialize(training_config)
    db = SessionLocal()
    try:
        existing = (
            db.query(TrainingRecord)
            .filter(TrainingRecord.training_job_id == job_id)
            .first()
        )
        if existing is not None:
            return _replay_or_raise(existing, config_json)

        dataset, mapping = _snapshot_dataset(db, dataset_id)
        started = _now()
        record = TrainingRecord(
            training_job_id=job_id,
            experiment_name=f"{model_type} · {algorithm}",
            model_name=algorithm,
            model_type=model_type,
            experiment_category=model_type,
            dataset_id=dataset_id,
            dataset_name=dataset.name if dataset else None,
            dataset_fingerprint=dataset.fingerprint if dataset else None,
            dataset_row_count=dataset.row_count if dataset else None,
            dataset_feature_count=dataset.feature_count if dataset else None,
            target_column=dataset.target_column if dataset else None,
            feature_mapping_json=_serialize(mapping),
            training_config_json=config_json,
            status="in_progress",
            logs_json=_start_log(),
            is_saved=False,
            parent_record_id=parent_record_id,
            created_at=started,
            started_at=started,
        )
        db.add(record)
        db.commit()
        db.refresh(record)
        return record
    except IntegrityError:
        db.rollback()
        existing = (
            db.query(TrainingRecord)
            .filter(TrainingRecord.training_job_id == job_id)
            .first()
        )
        if existing is None:
            raise
        return _replay_or_raise(existing, config_json)
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def _elapsed_seconds(started_at: datetime | None, completed_at: datetime) -> float | None:
    if started_at is None:
        return None
    if started_at.tzinfo is None:
        started_at = started_at.replace(tzinfo=timezone.utc)
    return max(0.0, (completed_at - started_at).total_seconds())


def _append_log(record: TrainingRecord, message: str, level: str) -> None:
    logs = _read_json(record.logs_json, [])
    if not isinstance(logs, list):
        logs = []
    logs.append({"at": _iso(_now()), "level": level, "message": message})
    record.logs_json = _serialize(logs)


def _complete_record(record_id: int, result: dict[str, Any]) -> None:
    experiment_ids = _extract_experiment_ids(result)
    completed_at = _now()
    db = SessionLocal()
    try:
        record = db.query(TrainingRecord).filter(TrainingRecord.id == record_id).first()
        if record is None:
            raise RuntimeError(f"Training record {record_id} disappeared before completion.")
        experiments = (
            db.query(ExperimentRecord)
            .filter(ExperimentRecord.id.in_(experiment_ids))
            .all()
            if experiment_ids
            else []
        )
        if not record.dataset_id and experiments:
            record.dataset_id = experiments[0].dataset_id
        models = [
            {
                "experiment_id": experiment.id,
                "algorithm": experiment.algorithm,
                "model_type": experiment.task_type,
                "parameters": _read_json(experiment.parameters_json, {}),
                "preprocessing": _read_json(experiment.preprocessing_json, {}),
                "features": _read_json(experiment.feature_columns_json, []),
                "metrics": _read_json(experiment.metrics_json, {}),
                "model_version": experiment.model_version,
            }
            for experiment in experiments
        ]
        if record.model_type == "model_evaluation" and models:
            record.model_name = models[0]["algorithm"]
            record.experiment_name = f"Model evaluation · {models[0]['algorithm']}"
        if not record.dataset_id and isinstance(result.get("dataset_id"), int):
            record.dataset_id = result["dataset_id"]
        if record.dataset_id:
            dataset, mapping = _snapshot_dataset(db, record.dataset_id)
            if dataset is not None:
                record.dataset_name = dataset.name
                record.dataset_fingerprint = dataset.fingerprint
                record.dataset_row_count = dataset.row_count
                record.dataset_feature_count = dataset.feature_count
                if not record.target_column:
                    record.target_column = dataset.target_column
                if record.training_config_json and _read_json(
                    record.training_config_json,
                    {},
                ).get("source_mode") == "from_rul":
                    record.feature_mapping_json = _serialize(mapping)

        if isinstance(result.get("target_column"), str):
            record.target_column = result["target_column"]
        status = _result_status(result)
        record.experiment_ids_json = _serialize(experiment_ids)
        record.selected_features_json = _serialize(
            list(
                dict.fromkeys(
                    feature
                    for model in models
                    for feature in model["features"]
                    if isinstance(feature, str)
                )
            )
        )
        record.preprocessing_config_json = _serialize(
            [model["preprocessing"] for model in models]
        )
        record.model_parameters_json = _serialize(
            [model["parameters"] for model in models]
        )
        record.evaluation_metrics_json = _serialize(
            result.get(
                "metrics",
                {
                    "horizons": [
                        {
                            "horizon": item.get("horizon"),
                            "unit": item.get("horizon_unit"),
                            "status": item.get("status"),
                            "metrics": item.get("metrics"),
                        }
                        for item in result.get("horizons", [])
                        if isinstance(item, dict)
                    ]
                },
            )
        )
        record.prediction_results_json = _serialize(result)
        record.response_json = _serialize(result)
        record.model_version = models[0]["model_version"] if models else None
        record.status = status
        record.error_details = _result_error(result, status)
        record.completed_at = completed_at
        record.duration_seconds = _elapsed_seconds(record.started_at, completed_at)
        _append_log(
            record,
            "Training completed." if status == "completed" else record.error_details or "Training failed validation.",
            "info" if status == "completed" else "warning",
        )
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def _fail_record(record_id: int, error: Exception) -> None:
    message, status_code = _format_error(error)
    completed_at = _now()
    db = SessionLocal()
    try:
        record = db.query(TrainingRecord).filter(TrainingRecord.id == record_id).first()
        if record is None:
            raise RuntimeError(f"Training record {record_id} disappeared before failure was stored.")
        record.status = "failed"
        record.error_details = message
        record.error_status_code = status_code
        record.completed_at = completed_at
        record.duration_seconds = _elapsed_seconds(record.started_at, completed_at)
        _append_log(record, message, "error")
        db.commit()
    except Exception:
        db.rollback()
        logger.exception("Could not persist failure state for training record %s.", record_id)
        raise
    finally:
        db.close()


def run_recorded_training(
    *,
    training_job_id: str | None,
    model_type: str,
    algorithm: str,
    dataset_id: int | None,
    training_config: dict[str, Any],
    execute: Callable[[], dict[str, Any]],
    parent_record_id: int | None = None,
) -> dict[str, Any]:
    job_id = resolve_training_job_id(training_job_id)
    started = _start_record(
        job_id=job_id,
        model_type=model_type,
        algorithm=algorithm,
        dataset_id=dataset_id,
        training_config=training_config,
        parent_record_id=parent_record_id,
    )
    if isinstance(started, dict):
        return started

    try:
        result = execute()
        if not isinstance(result, dict):
            raise TypeError("Training workflow returned an invalid result.")
        _complete_record(started.id, result)
        return result
    except Exception as error:
        try:
            _fail_record(started.id, error)
        except Exception as persistence_error:
            raise HTTPException(
                status_code=500,
                detail="Training failed and its status could not be saved to Records.",
            ) from persistence_error
        raise
