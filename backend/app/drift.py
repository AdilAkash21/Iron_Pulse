from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.core.config import DRIFT_FEED_DIR, DRIFT_POLL_INTERVAL_SECONDS
from app.database import SessionLocal, init_db
from app.models import DatasetRecord, DriftBatchRecord, DriftMonitorRecord

DEFAULT_DRIFT_THRESHOLD = 0.2
MISSING_RATE_THRESHOLD = 0.1
MAX_CATEGORICAL_VALUES = 50
logger = logging.getLogger(__name__)

_ASSET_COLUMNS = {"asset", "asset_id", "machine", "machine_id", "unit_id", "engine_id", "unit_number"}
_TIME_COLUMNS = {
    "timestamp", "timestamp_utc", "datetime", "date", "time",
    "cycle", "cycle_id", "cycle_index", "operating_cycle", "time_in_cycles",
}
_FAILURE_TIME_COLUMNS = {
    "failure_timestamp", "failure_timestamp_utc", "failure_date", "failure_time", "end_of_life",
}
_EXCLUDED_COLUMNS = {
    "id", "index", "asset", "asset_id", "machine", "machine_id", "unit_id", "engine_id", "unit_number",
    "timestamp", "timestamp_utc", "datetime", "date", "time", "cycle", "cycle_id",
    "cycle_index", "operating_cycle", "time_in_cycles", "failure_timestamp", "failure_timestamp_utc",
    "failure_date", "failure_time", "end_of_life", "failure_mode", "failure_type",
    "twf", "hdf", "pwf", "osf", "rnf",
}


def _normalize_column(value: str) -> str:
    import re

    return re.sub(r"[^a-z0-9]+", "_", value.strip().lower()).strip("_")


def _fingerprint(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _profile_features(frame: pd.DataFrame) -> dict[str, dict[str, Any]]:
    profiles: dict[str, dict[str, Any]] = {}
    for column in frame.columns:
        series = frame[column]
        if pd.api.types.is_numeric_dtype(series):
            values = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)
            valid = values.dropna().to_numpy(dtype=float)
            if not len(valid):
                continue
            cut_points = (
                [float(valid[0])]
                if np.unique(valid).size == 1
                else np.unique(np.quantile(valid, np.linspace(0.1, 0.9, 9))).tolist()
            )
            bin_indexes = np.searchsorted(np.asarray(cut_points), valid, side="left")
            counts = np.bincount(bin_indexes, minlength=len(cut_points) + 1)
            profiles[str(column)] = {
                "kind": "numeric",
                "cut_points": [float(value) for value in cut_points],
                "distribution": (counts / counts.sum()).tolist(),
                "missing_rate": float(values.isna().mean()),
            }
            continue

        values = series.dropna().astype(str)
        categories = sorted(values.unique().tolist())
        if not categories or len(categories) > MAX_CATEGORICAL_VALUES:
            continue
        counts = values.value_counts()
        observed_counts = [int(counts.get(category, 0)) for category in categories]
        observed_counts.append(0)
        total = sum(observed_counts)
        profiles[str(column)] = {
            "kind": "categorical",
            "categories": categories,
            "distribution": [count / total for count in observed_counts],
            "missing_rate": float(series.isna().mean()),
        }

    if not profiles:
        raise ValueError("No usable numeric or low-cardinality sensor features were found for a drift baseline.")
    return profiles


def _build_reference_profile(dataset: DatasetRecord) -> tuple[str, dict[str, Any]]:
    path = Path(dataset.file_path)
    if not path.is_file():
        raise ValueError(f"Dataset file does not exist: {path.name}.")
    try:
        if re.fullmatch(r"train_FD00[1-4](?: \(\d+\))?\.txt", dataset.name, re.IGNORECASE):
            columns = [
                "unit_number",
                "time_in_cycles",
                "operational_setting_1",
                "operational_setting_2",
                "operational_setting_3",
                *[f"sensor_{index}" for index in range(1, 22)],
            ]
            frame = pd.read_csv(path, sep=r"\s+", header=None, names=columns)
        else:
            frame = pd.read_csv(path)
    except (OSError, UnicodeDecodeError, pd.errors.ParserError) as error:
        raise ValueError(f"Could not read dataset {dataset.name}: {error}") from error
    if frame.empty:
        raise ValueError(f"Dataset {dataset.name} is empty.")

    try:
        schema = json.loads(dataset.rul_schema_json or "{}")
    except json.JSONDecodeError as error:
        raise ValueError(f"Dataset {dataset.name} has an invalid saved RUL schema.") from error
    normalized_columns = {_normalize_column(str(column)): str(column) for column in frame.columns}

    def find_column(saved_name: Any, candidates: set[str]) -> str | None:
        if isinstance(saved_name, str) and saved_name in frame.columns:
            return saved_name
        return next(
            (column for normalized, column in normalized_columns.items() if normalized in candidates),
            None,
        )

    excluded = set(_EXCLUDED_COLUMNS)
    for key, candidates in (
        ("asset_column", _ASSET_COLUMNS),
        ("time_column", _TIME_COLUMNS),
        ("failure_time_column", _FAILURE_TIME_COLUMNS),
    ):
        column = find_column(schema.get(key), candidates)
        if column:
            excluded.add(_normalize_column(column))
    target_column = find_column(schema.get("target_column") or dataset.target_column, set())
    if target_column:
        excluded.add(_normalize_column(target_column))

    feature_columns = [
        column for column in frame.columns
        if _normalize_column(str(column)) not in excluded
    ]
    features = frame[feature_columns]
    profile = {
        "dataset_id": dataset.id,
        "dataset_name": dataset.name,
        "row_count": int(len(frame)),
        "feature_profiles": _profile_features(features),
    }
    fingerprint = dataset.fingerprint or _fingerprint(path)
    return fingerprint, profile


def _psi(expected: list[float], observed: list[float]) -> float:
    if len(expected) != len(observed) or not expected:
        raise ValueError("Baseline and incoming feature distributions are incompatible.")
    epsilon = 1e-6
    expected_array = np.asarray(expected, dtype=float)
    observed_array = np.asarray(observed, dtype=float)
    expected_array = (expected_array + epsilon) / (expected_array.sum() + epsilon * len(expected_array))
    observed_array = (observed_array + epsilon) / (observed_array.sum() + epsilon * len(observed_array))
    return float(np.sum((observed_array - expected_array) * np.log(observed_array / expected_array)))


def _compare_batch(
    frame: pd.DataFrame,
    baseline_profile: dict[str, Any],
    threshold: float,
) -> dict[str, Any]:
    if frame.empty:
        raise ValueError("Incoming CSV batch is empty.")
    feature_profiles = baseline_profile.get("feature_profiles", {})
    missing_columns = [column for column in feature_profiles if column not in frame.columns]
    if missing_columns:
        raise ValueError(f"Incoming CSV batch is missing monitored features: {missing_columns}.")

    results: list[dict[str, Any]] = []
    for column, profile in feature_profiles.items():
        series = frame[column]
        baseline_missing_rate = float(profile.get("missing_rate", 0))
        current_missing_rate = float(series.isna().mean())
        missing_rate_shift = abs(current_missing_rate - baseline_missing_rate)
        if profile["kind"] == "numeric":
            values = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)
            valid = values.dropna().to_numpy(dtype=float)
            if not len(valid):
                raise ValueError(f"Incoming feature '{column}' has no finite numeric values.")
            cut_points = np.asarray(profile["cut_points"], dtype=float)
            indexes = np.searchsorted(cut_points, valid, side="left")
            counts = np.bincount(indexes, minlength=len(profile["distribution"]))
        else:
            categories = profile["categories"]
            category_indexes = {value: index for index, value in enumerate(categories)}
            counts = np.zeros(len(profile["distribution"]), dtype=int)
            other_index = len(categories)
            for value in series.dropna().astype(str):
                counts[category_indexes.get(value, other_index)] += 1
            if series.notna().sum() == 0:
                raise ValueError(f"Incoming feature '{column}' contains only missing values.")

        score = _psi(profile["distribution"], (counts / counts.sum()).tolist())
        results.append(
            {
                "feature": column,
                "kind": profile["kind"],
                "psi": score,
                "baseline_missing_rate": baseline_missing_rate,
                "current_missing_rate": current_missing_rate,
                "missing_rate_shift": missing_rate_shift,
                "drifted": score >= threshold or missing_rate_shift >= MISSING_RATE_THRESHOLD,
            }
        )

    drifted_features = [item["feature"] for item in results if item["drifted"]]
    return {
        "status": "drift_detected" if drifted_features else "no_drift_detected",
        "drifted": bool(drifted_features),
        "threshold": threshold,
        "row_count": int(len(frame)),
        "feature_count": len(results),
        "drifted_features": drifted_features,
        "features": sorted(results, key=lambda item: item["psi"], reverse=True),
    }


def configure_rul_drift_monitors() -> dict[str, Any]:
    init_db()
    db = SessionLocal()
    configured: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    try:
        datasets = (
            db.query(DatasetRecord)
            .filter(DatasetRecord.task_type == "rul_candidate")
            .order_by(DatasetRecord.id)
            .all()
        )
        datasets = [dataset for dataset in datasets if Path(dataset.file_path).is_file()]
        for dataset in datasets:
            path = Path(dataset.file_path)
            monitor = db.query(DriftMonitorRecord).filter(
                DriftMonitorRecord.dataset_id == dataset.id
            ).first()
            try:
                feed_directory = DRIFT_FEED_DIR / str(dataset.id)
                feed_directory.mkdir(parents=True, exist_ok=True)
                fingerprint = dataset.fingerprint or _fingerprint(path)
                if (
                    monitor is not None
                    and monitor.enabled
                    and monitor.baseline_fingerprint == fingerprint
                    and monitor.baseline_profile_json
                ):
                    monitor.feed_directory = str(feed_directory)
                    monitor.poll_interval_seconds = DRIFT_POLL_INTERVAL_SECONDS
                    monitor.last_error = None
                    db.commit()
                    profile = json.loads(monitor.baseline_profile_json)
                    configured.append(
                        {
                            "dataset_id": dataset.id,
                            "dataset_name": dataset.name,
                            "feed_directory": f"data/drift_feed/{dataset.id}",
                            "feature_count": len(profile.get("feature_profiles", {})),
                        }
                    )
                    continue
                fingerprint, profile = _build_reference_profile(dataset)
            except (OSError, ValueError) as error:
                failures.append({"dataset_id": dataset.id, "dataset_name": dataset.name, "error": str(error)})
                continue

            if monitor is None:
                monitor = DriftMonitorRecord(dataset_id=dataset.id)
                db.add(monitor)
            monitor.baseline_fingerprint = fingerprint
            monitor.baseline_profile_json = json.dumps(profile, allow_nan=False)
            monitor.feed_directory = str(feed_directory)
            monitor.threshold = DEFAULT_DRIFT_THRESHOLD
            monitor.poll_interval_seconds = DRIFT_POLL_INTERVAL_SECONDS
            monitor.enabled = True
            monitor.configured_at = datetime.now(timezone.utc)
            monitor.last_error = None
            db.commit()
            configured.append(
                {
                    "dataset_id": dataset.id,
                    "dataset_name": dataset.name,
                    "feed_directory": f"data/drift_feed/{dataset.id}",
                    "feature_count": len(profile["feature_profiles"]),
                }
            )

        status = get_drift_status()
        return {
            "status": "configured" if configured and not failures else "partial" if configured else "failed",
            "configured_count": len(configured),
            "failed_count": len(failures),
            "poll_interval_seconds": DRIFT_POLL_INTERVAL_SECONDS,
            "psi_threshold": DEFAULT_DRIFT_THRESHOLD,
            "missing_rate_threshold": MISSING_RATE_THRESHOLD,
            "feed_root": "data/drift_feed",
            "datasets": configured,
            "failures": failures,
            "monitoring_status": status,
        }
    finally:
        db.close()


def _process_batch(
    db: Any,
    dataset_id: int,
    monitor: DriftMonitorRecord,
    path: Path,
    fingerprint: str,
) -> dict[str, Any]:
    existing = db.query(DriftBatchRecord).filter(
        DriftBatchRecord.dataset_id == dataset_id,
        DriftBatchRecord.batch_fingerprint == fingerprint,
    ).first()
    if existing is not None:
        return {"dataset_id": dataset_id, "file_name": path.name, "status": "already_processed"}

    try:
        frame = pd.read_csv(path)
        profile = json.loads(monitor.baseline_profile_json)
        result = _compare_batch(frame, profile, float(monitor.threshold or DEFAULT_DRIFT_THRESHOLD))
        batch = DriftBatchRecord(
            dataset_id=dataset_id,
            batch_fingerprint=fingerprint,
            file_name=path.name,
            status=result["status"],
            result_json=json.dumps(result, allow_nan=False),
        )
        db.add(batch)
        db.commit()
        return {"dataset_id": dataset_id, "file_name": path.name, **result}
    except (OSError, UnicodeDecodeError, pd.errors.ParserError, json.JSONDecodeError, ValueError) as error:
        db.rollback()
        batch = DriftBatchRecord(
            dataset_id=dataset_id,
            batch_fingerprint=fingerprint,
            file_name=path.name,
            status="error",
            error=str(error),
            result_json="{}",
        )
        db.add(batch)
        db.commit()
        return {"dataset_id": dataset_id, "file_name": path.name, "status": "error", "error": str(error)}


def scan_drift_feeds() -> dict[str, Any]:
    init_db()
    db = SessionLocal()
    processed: list[dict[str, Any]] = []
    try:
        monitors = (
            db.query(DriftMonitorRecord)
            .filter(DriftMonitorRecord.enabled.is_(True))
            .order_by(DriftMonitorRecord.dataset_id)
            .all()
        )
        for monitor in monitors:
            feed_directory = Path(monitor.feed_directory)
            try:
                csv_files = sorted(path for path in feed_directory.glob("*.csv") if path.is_file())
            except OSError as error:
                monitor.last_error = str(error)
                logger.exception("Could not list drift feed directory for dataset %s", monitor.dataset_id)
                continue
            for path in csv_files:
                try:
                    fingerprint = _fingerprint(path)
                except OSError as error:
                    processed.append(
                        {"dataset_id": monitor.dataset_id, "file_name": path.name, "status": "error", "error": str(error)}
                    )
                    continue
                processed.append(_process_batch(db, monitor.dataset_id, monitor, path, fingerprint))
            monitor.last_checked_at = datetime.now(timezone.utc)
            monitor.last_error = None
        db.commit()
    finally:
        db.close()
    status = get_drift_status()
    return {
        "status": status["status"],
        "configured_count": status["configured_count"],
        "processed_batches": processed,
        "processed_count": sum(item["status"] not in {"already_processed", "error"} for item in processed),
        "error_count": sum(item["status"] == "error" for item in processed),
    }


def get_drift_status(dataset_id: int | None = None) -> dict[str, Any]:
    init_db()
    db = SessionLocal()
    try:
        candidate_query = db.query(DatasetRecord).filter(DatasetRecord.task_type == "rul_candidate")
        monitor_query = db.query(DriftMonitorRecord)
        if dataset_id is not None:
            candidate_query = candidate_query.filter(DatasetRecord.id == dataset_id)
            monitor_query = monitor_query.filter(DriftMonitorRecord.dataset_id == dataset_id)

        candidates = candidate_query.order_by(DatasetRecord.id).all()
        candidates = [dataset for dataset in candidates if Path(dataset.file_path).is_file()]
        candidate_ids = {dataset.id for dataset in candidates}
        monitors = monitor_query.filter(DriftMonitorRecord.enabled.is_(True)).all()
        monitors = [monitor for monitor in monitors if monitor.dataset_id in candidate_ids]
        monitor_by_dataset = {monitor.dataset_id: monitor for monitor in monitors}
        datasets: list[dict[str, Any]] = []
        latest_processed: datetime | None = None
        for dataset in candidates:
            monitor = monitor_by_dataset.get(dataset.id)
            latest_batch = (
                db.query(DriftBatchRecord)
                .filter(DriftBatchRecord.dataset_id == dataset.id)
                .order_by(DriftBatchRecord.processed_at.desc())
                .first()
            )
            if latest_batch and (latest_processed is None or latest_batch.processed_at > latest_processed):
                latest_processed = latest_batch.processed_at
            datasets.append(
                {
                    "dataset_id": dataset.id,
                    "dataset_name": dataset.name,
                    "configured": monitor is not None,
                    "feed_directory": f"data/drift_feed/{dataset.id}",
                    "last_checked_at": monitor.last_checked_at.isoformat() if monitor and monitor.last_checked_at else None,
                    "last_error": monitor.last_error if monitor else None,
                    "latest_batch": (
                        {
                            "file_name": latest_batch.file_name,
                            "status": latest_batch.status,
                            "error": latest_batch.error,
                            "result": json.loads(latest_batch.result_json or "{}"),
                            "processed_at": latest_batch.processed_at.isoformat(),
                        }
                        if latest_batch
                        else None
                    ),
                }
            )

        configured_count = len(monitors)
        candidate_count = len(candidates)
        available = candidate_count > 0 and configured_count == candidate_count
        if available:
            message = (
                f"Monitoring {configured_count} RUL dataset(s); CSV batches are checked every "
                f"{DRIFT_POLL_INTERVAL_SECONDS} seconds."
            )
            status = "monitoring"
        elif candidate_count == 0:
            message = "No RUL datasets are registered for drift monitoring."
            status = "not_configured"
        else:
            message = f"Drift monitoring is configured for {configured_count} of {candidate_count} RUL dataset(s)."
            status = "partial"

        return {
            "status": status,
            "available": available,
            "dataset_id": dataset_id,
            "candidate_count": candidate_count,
            "configured_count": configured_count,
            "poll_interval_seconds": DRIFT_POLL_INTERVAL_SECONDS,
            "psi_threshold": DEFAULT_DRIFT_THRESHOLD,
            "missing_rate_threshold": MISSING_RATE_THRESHOLD,
            "feed_root": "data/drift_feed",
            "last_processed_at": latest_processed.isoformat() if latest_processed else None,
            "datasets": datasets,
            "message": message,
            "advisory": True,
        }
    finally:
        db.close()


async def run_drift_monitor() -> None:
    while True:
        try:
            result = await asyncio.to_thread(scan_drift_feeds)
            for batch in result["processed_batches"]:
                if batch["status"] == "error":
                    logger.error(
                        "Drift batch failed for dataset %s (%s): %s",
                        batch["dataset_id"],
                        batch["file_name"],
                        batch["error"],
                    )
        except Exception:
            logger.exception("Scheduled drift-feed scan failed.")
        await asyncio.sleep(DRIFT_POLL_INTERVAL_SECONDS)
