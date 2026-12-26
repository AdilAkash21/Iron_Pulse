from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
import os
import re
import shutil
import zipfile
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
from fastapi import HTTPException, UploadFile
from sklearn.compose import ColumnTransformer
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    average_precision_score,
    confusion_matrix,
    fbeta_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GroupShuffleSplit
from ucimlrepo import fetch_ucirepo

from app.ai4i_features import (
    AI4I_ENGINEERED_FEATURE_SET,
    AI4I_FEATURE_NAMES,
    BASELINE_FEATURE_SET,
    add_ai4i_engineered_features,
)
from app.dataset_understanding import (
    COLUMN_ROLES,
    build_dataset_profile,
    normalize_class_value,
    recommend_dataset_mapping,
)
from app.core.config import (
    ARTIFACTS_DIR,
    DEFAULT_DATASET_NAME,
    DEFAULT_DATASET_PATH,
    MODEL_DIR,
    RAW_DATA_DIR,
    REPORTS_DIR,
    TRAINING_DATA_DIR,
    UPLOADED_DATA_DIR,
)
from app.database import SessionLocal, init_db
from app.models import DatasetRecord, ExperimentRecord, PredictionRecord
from app.rul import build_rul_target, train_rul_regressor
from app.workflow_scope import (
    add_dataset_workflow_scope,
    get_dataset_workflow_scope,
    WORKFLOW_SCOPES,
)
from app.schemas import (
    DatasetConfigurationRequest,
    FeatureEngineeringMode,
    RULDatasetPredictionRequest,
    RULPredictionRequest,
    RULTrainRequest,
)

REQUIRED_COLUMNS = [
    "Type",
    "Air temperature",
    "Process temperature",
    "Rotational speed",
    "Torque",
    "Tool wear",
    "Machine failure",
]
TARGET_COLUMN = "Machine failure"
LEAKAGE_COLUMNS = {"TWF", "HDF", "PWF", "OSF", "RNF"}
TARGET_CANDIDATES = (
    "machine_failure",
    "anomaly_flag",
    "machine_status",
    "failure_status",
    "failure_label",
    "failure",
    "failed",
    "failure_within_next_24h",
    "fault",
    "fault_detected",
    "target",
    "label",
    "class",
    "outcome",
    "status",
)
RUL_TARGET_CANDIDATES = (
    "rul",
    "rul_hours",
    "rul_cycles",
    "remaining_useful_life",
    "remaining_life_hours",
    "remaining_life_cycles",
    "remaining_useful_life_cycles",
)
IDENTIFIER_COLUMNS = {
    "id",
    "index",
    "asset_id",
    "machine_id",
    "unit_id",
    "engine_id",
    "unit_number",
    "udi",
    "product_id",
}
TIME_COLUMNS = {"timestamp", "timestamp_utc", "datetime", "date", "time", "cycle", "cycle_id", "cycle_index", "operating_cycle", "time_in_cycles"}
FAILURE_TIME_COLUMNS = {"failure_timestamp", "failure_timestamp_utc", "failure_date", "failure_time"}
MODEL_VERSION = "2.0"
PREDICTION_RISK_THRESHOLD = 0.25
logger = logging.getLogger(__name__)


def _normalized_column(column: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(column).strip().lower()).strip("_")


def _is_finite_numeric_token(token: str) -> bool:
    try:
        value = float(token)
        return np.isfinite(value)
    except ValueError:
        return False


def detect_target_column(df: pd.DataFrame) -> str | None:
    columns = {_normalized_column(column): str(column) for column in df.columns}
    for candidate in TARGET_CANDIDATES:
        column = columns.get(candidate)
        if column:
            values = pd.to_numeric(df[column], errors="coerce")
            if values.isna().any() or set(values.unique()) != {0, 1}:
                continue
            return column
    return None


def ensure_data_dirs() -> None:
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    UPLOADED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def _hash_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _read_dataset(path: Path, allow_unlabeled: bool = False) -> pd.DataFrame:
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            sample = handle.read(65536)
            handle.seek(0)
            first_line = sample.splitlines()[0].strip() if sample.splitlines() else ""
            whitespace_tokens = first_line.split()
            headerless_numeric = (
                len(whitespace_tokens) >= 2
                and all(_is_finite_numeric_token(token) for token in whitespace_tokens)
            )
            if headerless_numeric:
                df = pd.read_csv(
                    path,
                    encoding="utf-8-sig",
                    sep=r"\s+",
                    header=None,
                    engine="python",
                )
                if len(df.columns) == 26:
                    df.columns = [
                        "unit_number",
                        "time_in_cycles",
                        "operational_setting_1",
                        "operational_setting_2",
                        "operational_setting_3",
                        *[f"sensor_{index}" for index in range(1, 22)],
                    ]
                else:
                    df.columns = [f"column_{index + 1}" for index in range(len(df.columns))]
            else:
                df = None
            try:
                dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
            except csv.Error:
                dialect = csv.excel
            raw_headers = next(csv.reader(handle, dialect), []) if df is None else list(df.columns)
        if not raw_headers:
            raise HTTPException(status_code=422, detail="CSV must include a header row.")
        normalized_headers = [_normalized_column(header) for header in raw_headers]
        if any(not header for header in normalized_headers):
            raise HTTPException(status_code=422, detail="CSV column names cannot be blank.")
        if len(set(normalized_headers)) != len(normalized_headers):
            raise HTTPException(status_code=422, detail="CSV column names must be unique.")
        if df is None:
            df = pd.read_csv(
                path,
                encoding="utf-8-sig",
                sep=None,
                engine="python",
            )
    except HTTPException:
        raise
    except (OSError, csv.Error, pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as error:
        raise HTTPException(status_code=422, detail=f"Could not read dataset CSV: {error}") from error
    if df.empty:
        raise HTTPException(status_code=422, detail="Dataset must contain at least one data row.")
    df.columns = [str(column).strip() for column in df.columns]
    normalized_columns = [_normalized_column(column) for column in df.columns]
    if len(df.columns) < 2 or any(not column for column in normalized_columns):
        raise HTTPException(status_code=422, detail="Dataset must contain at least one named feature and one data column.")
    if len(set(normalized_columns)) != len(normalized_columns):
        raise HTTPException(status_code=422, detail="CSV column names must be unique.")

    target_column = detect_target_column(df)
    if target_column is None and not allow_unlabeled:
        raise HTTPException(
            status_code=422,
            detail="Could not identify a complete binary target. Include a recognized failure label with 0/1 values.",
        )
    if target_column is not None:
        target_values = pd.to_numeric(df[target_column], errors="coerce")
        if target_values.isna().any() or set(target_values.unique()) != {0, 1}:
            raise HTTPException(status_code=422, detail=f"{target_column} must contain complete binary 0/1 labels.")
        if target_values.value_counts().min() < 4:
            raise HTTPException(status_code=422, detail="A binary target must contain at least four examples of each class.")
        df[target_column] = target_values.astype(int)
    for column in df.columns:
        if column == target_column:
            continue
        converted = pd.to_numeric(df[column], errors="coerce")
        if converted.notna().sum() == df[column].notna().sum():
            df[column] = converted
    return df


def detect_rul_target_column(df: pd.DataFrame) -> str | None:
    columns = {_normalized_column(column): str(column) for column in df.columns}
    for candidate in RUL_TARGET_CANDIDATES:
        column = columns.get(candidate)
        if column:
            values = pd.to_numeric(df[column], errors="coerce")
            if values.notna().all() and np.isfinite(values.to_numpy(dtype=float)).all() and (values >= 0).all():
                return column
    return None


def _rul_target_unit(column: str | None) -> str:
    normalized = _normalized_column(column or "")
    for unit in ("seconds", "minutes", "hours", "days", "cycles"):
        if normalized.endswith(f"_{unit}") or normalized == f"rul_{unit}":
            return unit
    return "hours"


def _column_by_names(df: pd.DataFrame, names: set[str]) -> str | None:
    return next((str(column) for column in df.columns if _normalized_column(column) in names), None)


def _is_chronological(df: pd.DataFrame, time_column: str | None, asset_column: str | None) -> bool:
    if not time_column:
        return False
    raw_values = df[time_column]
    if pd.api.types.is_numeric_dtype(raw_values):
        order_values = pd.to_numeric(raw_values, errors="coerce")
    else:
        order_values = pd.to_datetime(raw_values, errors="coerce", utc=True)
    if order_values.isna().any():
        return False
    ordering = pd.DataFrame({"order": order_values, "asset": df[asset_column]}) if asset_column else pd.DataFrame({"order": order_values})
    groups = ordering.groupby("asset", sort=False)["order"] if asset_column else [("", ordering["order"])]
    return all(values.is_monotonic_increasing for _, values in groups)


def scan_dataset_file(path: Path | str, dataset_name: str | None = None) -> dict[str, Any]:
    dataset_path = Path(path)
    df = _read_dataset(dataset_path, allow_unlabeled=True)
    target_column = detect_target_column(df)
    rul_target_column = detect_rul_target_column(df) if target_column is None else None
    time_column = _column_by_names(df, TIME_COLUMNS | {"cycle", "cycle_index", "operating_cycle"})
    asset_column = _column_by_names(
        df,
        {"asset", "asset_id", "machine", "machine_id", "unit_id", "engine_id", "unit_number"},
    )
    cmapss_train_file = bool(
        re.fullmatch(r"train_FD00[1-4](?: \(\d+\))?\.txt", dataset_name or dataset_path.name, re.IGNORECASE)
        and asset_column == "unit_number"
        and time_column == "time_in_cycles"
        and len(df.columns) == 26
        and all(pd.api.types.is_numeric_dtype(df[column]) for column in df.columns)
    )
    excluded_names = IDENTIFIER_COLUMNS | TIME_COLUMNS | FAILURE_TIME_COLUMNS | {
        _normalized_column(column) for column in LEAKAGE_COLUMNS
    } | {_normalized_column(column) for column in TARGET_CANDIDATES} | {
        "failure_mode",
        "failure_type",
    }
    excluded = {column for column in df.columns if _normalized_column(column) in excluded_names}
    if target_column:
        excluded.add(target_column)
    if rul_target_column:
        excluded.add(rul_target_column)
    feature_columns = [column for column in df.columns if column not in excluded]
    numeric_features = [
        column for column in feature_columns if pd.api.types.is_numeric_dtype(df[column])
    ]
    usable_numeric_features = [column for column in numeric_features if df[column].nunique(dropna=True) > 1]
    chronological = _is_chronological(df, time_column, asset_column)
    missing_count = int(df.isna().sum().sum())
    duplicate_count = int(df.duplicated().sum())
    capabilities: list[str] = []
    notes: list[str] = []

    if target_column:
        task_type = "classification"
        if not any(df[column].nunique(dropna=True) > 1 for column in feature_columns):
            raise HTTPException(
                status_code=422,
                detail="A labeled dataset must include at least one varying feature beyond its target and identifiers.",
            )
        capabilities.append("failure_prediction")
        class_counts = df[target_column].value_counts().to_dict()
        if chronological and numeric_features:
            capabilities.append("time_series_structure_detected")
        notes.append(f"Binary target '{target_column}' is complete and has at least three examples per class.")
    elif cmapss_train_file:
        task_type = "rul_candidate"
        capabilities.append("rul_data_candidate")
        notes.append(
            "Recognized NASA C-MAPSS run-to-failure training data; cycle-based RUL can be derived from each engine's final training cycle."
        )
        class_counts = {}
    elif rul_target_column and time_column and asset_column:
        task_type = "rul_candidate"
        capabilities.append("rul_data_candidate")
        notes.append("RUL-like labels and per-asset time fields were detected; no validated RUL model is configured.")
        class_counts = {}
    else:
        if not usable_numeric_features:
            raise HTTPException(
                status_code=422,
                detail="Dataset has no recognized binary target or varying numeric sensor features.",
            )
        if len(df) < 20:
            raise HTTPException(
                status_code=422,
                detail="Unlabeled sensor datasets need at least 20 rows for a useful analysis profile.",
            )
        if chronological:
            task_type = "time_series"
            capabilities.extend(["anomaly_detection_data", "forecasting_data"])
            notes.append("A monotonic time field and numeric sensor data were detected; forecasting execution is not configured.")
        else:
            task_type = "anomaly_detection"
            capabilities.append("anomaly_detection_data")
            if time_column:
                notes.append("A time-like column is present but is not consistently chronological.")
        notes.append("The dataset has usable numeric sensor data but no verified binary failure target.")
        class_counts = {}

    if task_type == "rul_candidate" and not usable_numeric_features:
        raise HTTPException(status_code=422, detail="RUL candidate data must include varying numeric sensor features.")

    rul_schema = {}
    if task_type == "rul_candidate":
        rul_schema = {
            "asset_column": asset_column,
            "time_column": time_column,
            "target_column": rul_target_column,
            "failure_time_column": None,
            "target_unit": "cycles" if cmapss_train_file else _rul_target_unit(rul_target_column),
            "target_strategy": "run_to_failure_endpoints" if cmapss_train_file else "provided_label",
        }

    return {
        "row_count": int(len(df)),
        "feature_count": len(feature_columns),
        "feature_columns": [str(column) for column in feature_columns],
        "target_column": target_column or rul_target_column,
        "task_type": task_type,
        "capabilities": capabilities,
        "validation_status": "validated",
        "file_size_bytes": dataset_path.stat().st_size,
        "missing_value_count": missing_count,
        "duplicate_count": duplicate_count,
        "columns": [str(column) for column in df.columns],
        "numeric_feature_count": len(numeric_features),
        "chronological": chronological,
        "categorical_feature_count": len(feature_columns) - len(numeric_features),
        "target_distribution": {str(key): int(value) for key, value in class_counts.items()},
        "time_column": time_column,
        "asset_column": asset_column,
        "rul_schema": rul_schema,
        "notes": notes,
    }


def ensure_default_dataset() -> DatasetRecord:
    init_db()
    ensure_data_dirs()
    if DEFAULT_DATASET_PATH.exists():
        return register_dataset_file(DEFAULT_DATASET_PATH, DEFAULT_DATASET_NAME, source="official")

    dataset = fetch_ucirepo(id=601)
    df = dataset.data.features.join(dataset.data.targets)
    df = df.rename(
        columns={
            "Air temperature [K]": "Air temperature",
            "Process temperature [K]": "Process temperature",
            "Rotational speed [rpm]": "Rotational speed",
            "Torque [Nm]": "Torque",
            "Tool wear [min]": "Tool wear",
        }
    )
    DEFAULT_DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(DEFAULT_DATASET_PATH, index=False)
    return register_dataset_file(DEFAULT_DATASET_PATH, DEFAULT_DATASET_NAME, source="official")


def ensure_training_datasets() -> None:
    for path in sorted(TRAINING_DATA_DIR.glob("*.csv")):
        source = "synthetic" if (
            path.stem.startswith(("ai4i_synthetic_", "complex_synthetic_"))
            or "historical time-series" in path.stem.lower()
        ) else "sample"
        try:
            register_dataset_file(path, path.stem, source=source)
        except HTTPException as error:
            if error.status_code != 422:
                raise
            logger.warning("Skipping incompatible training dataset %s: %s", path, error.detail)


def register_dataset_file(
    path: Path | str,
    name: str,
    source: str = "uploaded",
    scan_result: dict[str, Any] | None = None,
    configuration: dict[str, Any] | None = None,
) -> DatasetRecord:
    init_db()
    dataset_path = Path(path)
    if not dataset_path.exists():
        raise HTTPException(status_code=404, detail=f"Dataset not found: {dataset_path}")

    metadata = scan_result or scan_dataset_file(dataset_path, dataset_name=name)
    if source == "official" and metadata["task_type"] != "classification":
        raise HTTPException(status_code=422, detail="The official benchmark dataset must contain a verified binary target.")
    fingerprint = _hash_file(dataset_path)
    scoped_configuration = add_dataset_workflow_scope(configuration, source)

    db = SessionLocal()
    try:
        existing = None if source == "uploaded" else (
            db.query(DatasetRecord).filter(DatasetRecord.fingerprint == fingerprint).first()
        )
        if existing:
            if configuration is None:
                try:
                    prior_configuration = json.loads(existing.configuration_json or "{}")
                except json.JSONDecodeError:
                    prior_configuration = {}
                scoped_configuration = add_dataset_workflow_scope(
                    prior_configuration,
                    source,
                )
            if source == "official" or (
                source in {"sample", "synthetic"} and existing.source != "official"
            ):
                existing.name = name
                existing.source = source
            existing.row_count = metadata["row_count"]
            existing.feature_count = metadata["feature_count"]
            existing.target_column = metadata["target_column"]
            existing.file_path = str(dataset_path)
            existing.task_type = metadata["task_type"]
            existing.scanner_version = 3
            existing.capabilities_json = json.dumps(metadata["capabilities"])
            existing.rul_schema_json = json.dumps(metadata.get("rul_schema") or {})
            existing.validation_status = metadata["validation_status"]
            existing.file_size_bytes = metadata["file_size_bytes"]
            existing.split_role = _split_role(name)
            existing.generation_metadata_json = _generation_metadata(name, source)
            existing.missing_value_count = metadata["missing_value_count"]
            existing.duplicate_count = metadata["duplicate_count"]
            existing.columns_json = json.dumps(metadata["columns"])
            existing.configuration_json = json.dumps(
                scoped_configuration,
                allow_nan=False,
            )
            db.commit()
            db.refresh(existing)
            return existing

        record = DatasetRecord(
            name=name,
            file_path=str(dataset_path),
            source=source,
            row_count=metadata["row_count"],
            feature_count=metadata["feature_count"],
            target_column=metadata["target_column"],
            task_type=metadata["task_type"],
            scanner_version=3,
            capabilities_json=json.dumps(metadata["capabilities"]),
            rul_schema_json=json.dumps(metadata.get("rul_schema") or {}),
            validation_status=metadata["validation_status"],
            file_size_bytes=metadata["file_size_bytes"],
            split_role=_split_role(name),
            generation_metadata_json=_generation_metadata(name, source),
            missing_value_count=metadata["missing_value_count"],
            duplicate_count=metadata["duplicate_count"],
            columns_json=json.dumps(metadata["columns"]),
            configuration_json=json.dumps(scoped_configuration, allow_nan=False),
            fingerprint=fingerprint,
        )
        db.add(record)
        db.commit()
        db.refresh(record)
        return record
    finally:
        db.close()


def refresh_legacy_upload_metadata() -> None:
    init_db()
    db = SessionLocal()
    try:
        records = (
            db.query(DatasetRecord)
            .filter(DatasetRecord.source == "uploaded", DatasetRecord.scanner_version < 3)
            .all()
        )
        for record in records:
            path = Path(record.file_path)
            refresh_size_limit = int(os.environ.get("ML_MAX_UPLOAD_BYTES", str(100 * 1024 * 1024)))
            if not path.is_file() or path.stat().st_size > refresh_size_limit:
                continue
            try:
                metadata = scan_dataset_file(path)
            except HTTPException as error:
                logger.warning("Could not refresh legacy upload %s: %s", record.name, error.detail)
                continue
            record.row_count = metadata["row_count"]
            record.feature_count = metadata["feature_count"]
            record.target_column = metadata["target_column"]
            record.task_type = metadata["task_type"]
            record.scanner_version = 3
            record.capabilities_json = json.dumps(metadata["capabilities"])
            record.rul_schema_json = json.dumps(metadata.get("rul_schema") or {})
            record.validation_status = metadata["validation_status"]
            record.file_size_bytes = metadata["file_size_bytes"]
            record.missing_value_count = metadata["missing_value_count"]
            record.duplicate_count = metadata["duplicate_count"]
            record.columns_json = json.dumps(metadata["columns"])
            record.fingerprint = _hash_file(path)
        db.commit()
    finally:
        db.close()


def _split_role(name: str) -> str:
    normalized_name = name.lower()
    if normalized_name.endswith("_train") or normalized_name.endswith("-train"):
        return "train"
    if normalized_name.endswith("_validation") or normalized_name.endswith("-validation"):
        return "validation"
    if normalized_name.endswith("_test") or normalized_name.endswith("-test"):
        return "test"
    return "custom"


def _generation_metadata(name: str, source: str) -> str:
    if source != "synthetic":
        return "{}"
    return json.dumps(
        {
            "kind": "synthetic",
            "name": name,
            "is_real_industrial_observation": False,
            "performance_claims_allowed": False,
        }
    )


def list_datasets(workflow_scope: str | None = None) -> list[dict[str, Any]]:
    if workflow_scope is not None and workflow_scope not in WORKFLOW_SCOPES:
        raise ValueError(f"Unknown dataset workflow scope: {workflow_scope}")
    init_db()
    db = SessionLocal()
    try:
        records = (
            db.query(DatasetRecord)
            .filter(DatasetRecord.source != "archived")
            .order_by(DatasetRecord.created_at.desc())
            .all()
        )
        if workflow_scope is not None:
            records = [
                record
                for record in records
                if _record_workflow_scope(record) == workflow_scope
            ]
        source_priority = {"official": 0, "uploaded": 1, "sample": 2, "synthetic": 3}
        records = [record for record in records if Path(record.file_path).is_file()]
        records.sort(key=lambda record: source_priority.get(record.source, 2))
        return [
            {
                "id": record.id,
                "name": record.name,
                "fingerprint": record.fingerprint,
                "source": record.source,
                "workflow_scope": _record_workflow_scope(record),
                "row_count": record.row_count,
                "feature_count": record.feature_count,
                "target_column": record.target_column,
                "columns": json.loads(record.columns_json or "[]"),
                "rul_schema": json.loads(record.rul_schema_json or "{}"),
                "task_type": record.task_type or "classification",
                "capabilities": json.loads(record.capabilities_json or "[]"),
                "validation_status": record.validation_status or "validated",
                "file_size_bytes": record.file_size_bytes or 0,
                "split_role": record.split_role or "custom",
                "generation_metadata": json.loads(record.generation_metadata_json or "{}"),
                "missing_value_count": record.missing_value_count,
                "duplicate_count": record.duplicate_count,
            }
            for record in records
        ]
    finally:
        db.close()


def _record_workflow_scope(record: DatasetRecord) -> str:
    try:
        configuration = json.loads(record.configuration_json or "{}")
    except json.JSONDecodeError:
        configuration = {}
    return get_dataset_workflow_scope(configuration, record.source)


def require_dataset_workflow_scope(dataset_id: int, expected_scope: str) -> DatasetRecord:
    dataset = get_dataset_by_id(dataset_id)
    actual_scope = _record_workflow_scope(dataset)
    if actual_scope != expected_scope:
        raise HTTPException(
            status_code=409,
            detail=(
                f"Dataset {dataset_id} belongs to the {actual_scope} workflow; "
                f"this endpoint only accepts {expected_scope} datasets."
            ),
        )
    return dataset


def archive_uploaded_dataset(dataset_id: int) -> dict[str, Any]:
    init_db()
    db = SessionLocal()
    try:
        record = db.query(DatasetRecord).filter(DatasetRecord.id == dataset_id).first()
        if record is None:
            raise HTTPException(status_code=404, detail=f"Dataset {dataset_id} was not found.")
        if record.source == "archived":
            return {
                "dataset_id": record.id,
                "name": record.name,
                "archived": True,
                "history_preserved": True,
            }
        if record.source != "uploaded":
            raise HTTPException(
                status_code=409,
                detail="Only uploaded datasets can be permanently removed.",
            )

        upload_root = UPLOADED_DATA_DIR.resolve()
        uploaded_path = Path(record.file_path).resolve()
        if uploaded_path == upload_root or not uploaded_path.is_relative_to(upload_root):
            raise HTTPException(
                status_code=409,
                detail="The dataset file is outside the configured uploads directory and cannot be removed.",
            )
        if uploaded_path.exists() and not uploaded_path.is_file():
            raise HTTPException(
                status_code=409,
                detail="The dataset path is not a regular file and cannot be removed.",
            )

        uploaded_path.unlink(missing_ok=True)
        record.source = "archived"
        db.commit()
        return {
            "dataset_id": record.id,
            "name": record.name,
            "archived": True,
            "history_preserved": True,
        }
    except OSError as error:
        raise HTTPException(
            status_code=500,
            detail="Could not remove the uploaded dataset file.",
        ) from error
    finally:
        db.close()


def get_dataset_by_id(dataset_id: int) -> DatasetRecord:
    init_db()
    db = SessionLocal()
    try:
        record = db.query(DatasetRecord).filter(DatasetRecord.id == dataset_id).first()
        if not record:
            raise HTTPException(status_code=404, detail=f"Dataset {dataset_id} was not found.")
        if record.source == "archived":
            raise HTTPException(
                status_code=404,
                detail=f"Dataset {dataset_id} has been removed; its training history is archived.",
            )
        if not Path(record.file_path).is_file():
            raise HTTPException(status_code=404, detail=f"Dataset file for {record.name} is no longer available.")
        return record
    finally:
        db.close()


def save_dataset_configuration(
    dataset_id: int,
    request: DatasetConfigurationRequest,
) -> None:
    dataset = get_dataset_by_id(dataset_id)
    frame = _read_dataset(Path(dataset.file_path), allow_unlabeled=True)
    column_names = {str(column) for column in frame.columns}
    unknown_columns = set(request.column_roles) - column_names
    if unknown_columns:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown column mapping(s): {sorted(unknown_columns)}",
        )
    invalid_roles = {
        column: role
        for column, role in request.column_roles.items()
        if role not in COLUMN_ROLES
    }
    if invalid_roles:
        raise HTTPException(status_code=422, detail=f"Unsupported column roles: {invalid_roles}")

    roles = {
        column: request.column_roles.get(column, "metadata")
        for column in column_names
    }
    single_roles = {
        "failure_label",
        "rul_target",
        "machine_identifier",
        "timestamp",
        "machine_type",
    }
    for role in single_roles:
        assigned = [column for column, item_role in roles.items() if item_role == role]
        if len(assigned) > 1:
            raise HTTPException(
                status_code=422,
                detail=f"Only one column can be mapped as {role.replace('_', ' ')}.",
            )

    target_column = next(
        (column for column, role in roles.items() if role == "failure_label"),
        None,
    )
    positive_class = request.positive_class
    negative_class = request.negative_class
    target_mapping: dict[str, str] | None = None
    classification_ready = False
    if target_column and positive_class is not None and negative_class is not None:
        if positive_class == negative_class:
            raise HTTPException(status_code=422, detail="Positive and negative target classes must differ.")
        target_values = frame[target_column].map(normalize_class_value)
        observed = set(target_values.tolist())
        target_counts = target_values.value_counts()
        expected_classes = {positive_class, negative_class}
        feature_columns = [
            column for column, role in roles.items()
            if role in {"sensor", "operating_condition"}
        ]
        varying_features = [
            column for column in feature_columns
            if frame[column].nunique(dropna=True) > 1
        ]
        classification_ready = (
            target_values.notna().all()
            and observed == expected_classes
            and int(target_counts.min()) >= 4
            and bool(varying_features)
        )
        target_mapping = {
            "positive": positive_class,
            "negative": negative_class,
        }

    rul_column = next(
        (column for column, role in roles.items() if role == "rul_target"),
        None,
    )
    asset_column = next(
        (column for column, role in roles.items() if role == "machine_identifier"),
        None,
    )
    time_column = next(
        (column for column, role in roles.items() if role == "timestamp"),
        None,
    )
    rul_schema: dict[str, Any] = {}
    rul_usable = False
    if rul_column:
        rul_values = pd.to_numeric(frame[rul_column], errors="coerce")
        rul_usable = (
            rul_values.notna().all()
            and np.isfinite(rul_values.to_numpy(dtype=float)).all()
            and (rul_values >= 0).all()
            and rul_values.nunique() > 1
        )
        rul_schema = {
            "asset_column": asset_column,
            "time_column": time_column,
            "target_column": rul_column,
            "failure_time_column": None,
            "target_unit": request.rul_unit,
            "target_strategy": "provided_label",
        }

    configuration = {
        "column_roles": roles,
        "target_mapping": target_mapping,
        "rul_unit": request.rul_unit,
        "mapping_confirmed": True,
    }
    db = SessionLocal()
    try:
        record = db.query(DatasetRecord).filter(DatasetRecord.id == dataset_id).first()
        if record is None:
            raise HTTPException(status_code=404, detail=f"Dataset {dataset_id} was not found.")
        try:
            existing_configuration = json.loads(record.configuration_json or "{}")
        except json.JSONDecodeError:
            existing_configuration = {}
        simulator_training = existing_configuration.get("simulator_training")
        if isinstance(simulator_training, dict):
            configuration["simulator_training"] = simulator_training
        configuration = add_dataset_workflow_scope(configuration, record.source)
        record.configuration_json = json.dumps(configuration, allow_nan=False)
        if rul_column and rul_usable:
            record.target_column = rul_column
            record.task_type = "rul_candidate"
            capabilities = set(json.loads(record.capabilities_json or "[]"))
            capabilities.add("rul_data_candidate")
            if target_column:
                capabilities.add("failure_prediction")
            record.capabilities_json = json.dumps(sorted(capabilities))
            record.rul_schema_json = json.dumps(rul_schema)
            record.validation_status = "validated"
        elif classification_ready:
            record.target_column = target_column
            record.task_type = "classification"
            capabilities = set(json.loads(record.capabilities_json or "[]"))
            capabilities.add("failure_prediction")
            record.capabilities_json = json.dumps(sorted(capabilities))
            record.validation_status = "validated"
        elif target_column:
            record.target_column = target_column
            record.task_type = "needs_configuration"
            capabilities = set(json.loads(record.capabilities_json or "[]"))
            capabilities.discard("failure_prediction")
            record.capabilities_json = json.dumps(sorted(capabilities))
            record.validation_status = "requires_review"
        elif rul_column and rul_usable:
            record.target_column = rul_column
            record.task_type = "rul_candidate"
            capabilities = set(json.loads(record.capabilities_json or "[]"))
            capabilities.add("rul_data_candidate")
            record.capabilities_json = json.dumps(sorted(capabilities))
            record.rul_schema_json = json.dumps(rul_schema)
            record.validation_status = "validated"
        else:
            base_metadata = scan_dataset_file(Path(record.file_path), dataset_name=record.name)
            record.target_column = base_metadata["target_column"]
            record.task_type = base_metadata["task_type"]
            record.capabilities_json = json.dumps(base_metadata["capabilities"])
            record.rul_schema_json = json.dumps(base_metadata.get("rul_schema") or {})
            record.validation_status = base_metadata["validation_status"]
        if rul_column and rul_usable:
            capabilities = set(json.loads(record.capabilities_json or "[]"))
            capabilities.add("rul_data_candidate")
            record.capabilities_json = json.dumps(sorted(capabilities))
            record.rul_schema_json = json.dumps(rul_schema)
        db.commit()
    finally:
        db.close()


def recommend_dataset_configuration(
    dataset_id: int,
    task: str,
) -> dict[str, Any]:
    dataset = get_dataset_by_id(dataset_id)
    frame = _read_dataset(Path(dataset.file_path), allow_unlabeled=True)
    return recommend_dataset_mapping(frame, task)


def _is_leakage_prone(record: ExperimentRecord) -> bool:
    features = {_normalized_column(column) for column in json.loads(record.feature_columns_json or "[]")}
    leakage_columns = {_normalized_column(column) for column in LEAKAGE_COLUMNS} | {"failure_mode", "failure_type"}
    return bool(features.intersection(leakage_columns))


def get_latest_experiment(dataset_id: int | None = None) -> dict[str, Any] | None:
    init_db()
    db = SessionLocal()
    try:
        query = db.query(ExperimentRecord).filter(ExperimentRecord.task_type == "classification")
        if dataset_id is not None:
            query = query.filter(ExperimentRecord.dataset_id == dataset_id)
        record = next(
            (item for item in query.order_by(ExperimentRecord.created_at.desc()).all() if not _is_leakage_prone(item)),
            None,
        )
        if not record:
            return None
        return {
            "id": record.id,
            "dataset_id": record.dataset_id,
            "algorithm": record.algorithm,
            "task_type": record.task_type,
            "status": record.status,
            "model_version": record.model_version or MODEL_VERSION,
            "decision_threshold": record.decision_threshold or 0.5,
            "parameters": json.loads(record.parameters_json or "{}"),
            "feature_columns": json.loads(record.feature_columns_json or "[]"),
            "metrics": json.loads(record.metrics_json or "{}"),
            "created_at": record.created_at.isoformat(),
        }
    finally:
        db.close()


def get_experiments() -> list[dict[str, Any]]:
    init_db()
    db = SessionLocal()
    try:
        records = db.query(ExperimentRecord).order_by(ExperimentRecord.created_at.desc()).all()
        return [
            {
                "id": record.id,
                "dataset_id": record.dataset_id,
                "algorithm": record.algorithm,
                "task_type": record.task_type,
                "status": "invalidated_target_leakage" if _is_leakage_prone(record) else record.status,
                "model_version": record.model_version or MODEL_VERSION,
                "decision_threshold": record.decision_threshold or 0.5,
                "parameters": json.loads(record.parameters_json or "{}"),
                "feature_columns": json.loads(record.feature_columns_json or "[]"),
                "metrics": {} if _is_leakage_prone(record) else json.loads(record.metrics_json or "{}"),
                "created_at": record.created_at.isoformat(),
            }
            for record in records
        ]
    finally:
        db.close()


def get_predictions(limit: int = 50) -> list[dict[str, Any]]:
    init_db()
    db = SessionLocal()
    try:
        records = (
            db.query(PredictionRecord)
            .join(ExperimentRecord)
            .order_by(PredictionRecord.created_at.desc())
            .limit(max(20, min(limit * 5, 1000)))
            .all()
        )
        return [
            {
                "id": record.id,
                "experiment_id": record.experiment_id,
                "predicted_class": record.predicted_class,
                "failure_probability": record.failure_probability,
                "risk_category": record.risk_category,
                "dataset_id": record.experiment.dataset_id,
                "algorithm": record.experiment.algorithm,
                "input": json.loads(record.input_json),
                "created_at": record.created_at.isoformat(),
            }
            for record in records
            if not _is_leakage_prone(record.experiment)
        ][: max(1, min(limit, 200))]
    finally:
        db.close()


def get_overview(dataset_id: int | None = None) -> dict[str, Any]:
    init_db()
    datasets = list_datasets()
    if not datasets:
        ensure_default_dataset()
        datasets = list_datasets()

    dataset_summary = next((item for item in datasets if item["id"] == dataset_id), None) if dataset_id else datasets[0]
    if dataset_summary is None:
        raise HTTPException(status_code=404, detail=f"Dataset {dataset_id} was not found.")
    dataset_record = get_dataset_by_id(dataset_summary["id"])
    df = _read_dataset(Path(dataset_record.file_path), allow_unlabeled=True)
    target_column = dataset_record.target_column or detect_target_column(df)
    configuration = json.loads(dataset_record.configuration_json or "{}")
    latest_experiment = get_latest_experiment(dataset_summary["id"])
    db = SessionLocal()
    try:
        recent_predictions = (
            db.query(PredictionRecord)
            .join(ExperimentRecord)
            .filter(ExperimentRecord.dataset_id == dataset_record.id)
            .order_by(PredictionRecord.created_at.desc())
            .limit(25)
            .all()
        )
        prediction_summaries = [
            {
                "id": item.id,
                "predicted_class": item.predicted_class,
                "failure_probability": item.failure_probability,
                "risk_category": item.risk_category,
                "created_at": item.created_at.isoformat(),
            }
            for item in recent_predictions
            if not _is_leakage_prone(item.experiment)
        ][:5]
    finally:
        db.close()

    return {
        "active_dataset": dataset_summary,
        "total_records": int(len(df)),
        "feature_count": int(len(_dataset_feature_frame(df, dataset_record).columns)),
        "missing_value_count": int(df.isna().sum().sum()),
        "duplicate_record_count": int(df.duplicated().sum()),
        "target_distribution": (
            _binary_target_values(df, target_column, configuration).value_counts().to_dict()
            if dataset_record.task_type == "classification"
            and target_column
            and target_column in df.columns
            else {}
        ),
        "task_type": dataset_record.task_type or "classification",
        "capabilities": json.loads(dataset_record.capabilities_json or "[]"),
        "file_size_bytes": dataset_record.file_size_bytes or Path(dataset_record.file_path).stat().st_size,
        "validation_status": dataset_record.validation_status or "validated",
        "latest_model": latest_experiment,
        "latest_experiment": latest_experiment,
        "model_performance": latest_experiment["metrics"] if latest_experiment else {},
        "recent_predictions": prediction_summaries,
        "recent_activity": [
            {"title": "Dataset imported", "detail": dataset_summary["name"], "time": "available"},
            *([
                {"title": "Model trained", "detail": latest_experiment["algorithm"], "time": "latest"}
            ] if latest_experiment else []),
        ],
    }


def _feature_frame(
    df: pd.DataFrame,
    target_column: str | None = None,
    configuration: dict[str, Any] | None = None,
) -> pd.DataFrame:
    target = target_column or detect_target_column(df) or detect_rul_target_column(df)
    excluded = {_normalized_column(column) for column in LEAKAGE_COLUMNS}
    excluded.update(IDENTIFIER_COLUMNS)
    excluded.update(TIME_COLUMNS)
    excluded.update(FAILURE_TIME_COLUMNS)
    excluded.update({"cycle_id", "failure_mode", "failure_type"})
    column_roles = (configuration or {}).get("column_roles", {})
    if isinstance(column_roles, dict):
        excluded.update(
            _normalized_column(column)
            for column, role in column_roles.items()
            if role not in {"sensor", "operating_condition"}
        )
    if target:
        excluded.add(_normalized_column(target))
    return df.drop(
        columns=[column for column in df.columns if _normalized_column(column) in excluded],
        errors="ignore",
    )


def _feature_set_frame(
    frame: pd.DataFrame,
    target_column: str,
    feature_set: FeatureEngineeringMode,
) -> pd.DataFrame:
    if feature_set == BASELINE_FEATURE_SET:
        return frame
    if feature_set != AI4I_ENGINEERED_FEATURE_SET:
        raise HTTPException(status_code=422, detail=f"Unsupported feature set: {feature_set}")
    if target_column != TARGET_COLUMN or set(frame.columns) != set(AI4I_FEATURE_NAMES):
        raise HTTPException(
            status_code=422,
            detail=(
                "AI4I engineered features require the validated Machine failure target "
                "and exactly the six AI4I input features."
            ),
        )
    return frame.loc[:, list(AI4I_FEATURE_NAMES)].copy()


def _dataset_feature_frame(df: pd.DataFrame, dataset: DatasetRecord) -> pd.DataFrame:
    configuration = json.loads(dataset.configuration_json or "{}")
    if dataset.task_type == "rul_candidate":
        schema = json.loads(dataset.rul_schema_json or "{}")
        if schema.get("asset_column") and schema.get("time_column"):
            return _rul_feature_frame(
                df,
                schema["asset_column"],
                schema["time_column"],
                schema.get("target_column"),
                schema.get("failure_time_column"),
            )
    return _feature_frame(
        df,
        dataset.target_column or detect_target_column(df),
        configuration,
    )


def _binary_target_values(
    frame: pd.DataFrame,
    target_column: str,
    configuration: dict[str, Any] | None = None,
) -> pd.Series:
    mapping = (configuration or {}).get("target_mapping")
    if isinstance(mapping, dict) and mapping.get("positive") is not None and mapping.get("negative") is not None:
        class_map = {
            normalize_class_value(mapping["negative"]): 0,
            normalize_class_value(mapping["positive"]): 1,
        }
        encoded = frame[target_column].map(normalize_class_value).map(class_map)
        if encoded.isna().any():
            raise HTTPException(
                status_code=422,
                detail="The target contains values outside the confirmed positive/negative class mapping.",
            )
        return encoded.astype(int)

    numeric = pd.to_numeric(frame[target_column], errors="coerce")
    if numeric.isna().any() or set(numeric.unique()) != {0, 1}:
        raise HTTPException(
            status_code=422,
            detail="A verified complete binary target mapping is required before training or evaluation.",
        )
    return numeric.astype(int)


def _resolve_model_path(model_path: str | None) -> Path:
    if not model_path:
        raise HTTPException(status_code=404, detail="No model artifact is associated with this experiment.")
    path = Path(model_path)
    if path.is_file():
        return path
    artifact_name = Path(model_path.replace("\\", "/")).name
    relocated_path = MODEL_DIR / artifact_name
    if relocated_path.is_file():
        return relocated_path
    raise HTTPException(status_code=404, detail=f"Model artifact was not found: {path.name}")


def _classification_split_indices(
    y: pd.Series,
    random_state: int,
    test_size: float = 0.2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    indices = np.arange(len(y))
    try:
        train_validation_indices, test_indices = train_test_split(
            indices,
            test_size=test_size,
            random_state=random_state,
            stratify=y,
        )
        validation_fraction = 0.2 / (1.0 - test_size)
        train_indices, validation_indices = train_test_split(
            train_validation_indices,
            test_size=validation_fraction,
            random_state=random_state,
            stratify=y.iloc[train_validation_indices],
        )
    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail="Training requires enough examples of both classes for separate train, validation, and test splits.",
        ) from error
    return train_indices, validation_indices, test_indices


def _classification_metrics(
    y_true: pd.Series,
    probabilities: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    predictions = (probabilities >= threshold).astype(int)
    matrix = confusion_matrix(y_true, predictions, labels=[0, 1])
    true_negative, false_positive, false_negative, true_positive = (
        int(matrix[0, 0]),
        int(matrix[0, 1]),
        int(matrix[1, 0]),
        int(matrix[1, 1]),
    )
    specificity = true_negative / (true_negative + false_positive) if true_negative + false_positive else 0.0
    false_negative_rate = false_negative / (false_negative + true_positive) if false_negative + true_positive else 0.0
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1_score": float(f1_score(y_true, predictions, zero_division=0)),
        "f2_score": float(fbeta_score(y_true, predictions, beta=2, zero_division=0)),
        "specificity": float(specificity),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predictions)),
        "false_positive_count": false_positive,
        "false_negative_count": false_negative,
        "false_negative_rate": float(false_negative_rate),
        "confusion_matrix": matrix.tolist(),
        "decision_threshold": float(threshold),
        "brier_score": float(brier_score_loss(y_true, probabilities)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)) if y_true.nunique() > 1 else None,
        "average_precision": float(average_precision_score(y_true, probabilities)) if y_true.nunique() > 1 else None,
    }


def _select_decision_threshold(y_true: pd.Series, probabilities: np.ndarray) -> float:
    candidates = np.linspace(0.1, 0.9, 33)
    return float(
        max(
            candidates,
            key=lambda threshold: (
                fbeta_score(y_true, probabilities >= threshold, beta=2, zero_division=0),
                -abs(float(threshold) - 0.5),
            ),
        )
    )


def get_preprocessing_summary(dataset_id: int | None = None) -> dict[str, Any]:
    init_db()
    dataset = get_dataset_by_id(dataset_id) if dataset_id is not None else ensure_default_dataset()
    df = _read_dataset(Path(dataset.file_path), allow_unlabeled=True)
    target_column = dataset.target_column

    feature_columns = _dataset_feature_frame(df, dataset).columns.tolist()
    numeric_columns = [column for column in feature_columns if pd.api.types.is_numeric_dtype(df[column])]
    numeric_summary = {}
    for column in numeric_columns:
        values = pd.to_numeric(df[column], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
        numeric_summary[column] = {
            "min": float(values.min()) if not values.empty else None,
            "max": float(values.max()) if not values.empty else None,
            "mean": float(values.mean()) if not values.empty else None,
            "std": float(values.std(ddof=0)) if not values.empty else None,
        }

    missing_values = {str(column): int(value) for column, value in df.isna().sum().items() if int(value) > 0}
    recommendations = []
    if df.isna().sum().sum() > 0:
        recommendations.append("Impute missing values before model training.")
    if df.duplicated().sum() > 0:
        recommendations.append("Remove duplicate records to avoid leakage.")
    if len(feature_columns) > 10:
        recommendations.append("Review feature importance and drop weak predictors for a leaner model.")
    if target_column is None:
        recommendations.append("No verified failure label is available; classification training is disabled.")
    if not recommendations:
        recommendations.append("Dataset quality is healthy; continue with training using the current feature set.")

    return {
        "dataset_id": dataset.id,
        "dataset_name": dataset.name,
        "feature_columns": feature_columns,
        "numeric_summary": numeric_summary,
        "categorical_options": {
            str(column): sorted(df[column].dropna().astype(str).unique().tolist())[:100]
            for column in feature_columns
            if column not in numeric_columns
        },
        "missing_values": missing_values,
        "duplicate_rows": int(df.duplicated().sum()),
        "target_distribution": (
            _binary_target_values(
                df,
                target_column,
                json.loads(dataset.configuration_json or "{}"),
            ).value_counts().to_dict()
            if dataset.task_type == "classification" and target_column
            else {}
        ),
        "recommended_actions": recommendations,
    }


def compare_models(
    dataset_id: int | None = None,
    algorithms: list[str] | None = None,
    feature_set: FeatureEngineeringMode = BASELINE_FEATURE_SET,
) -> dict[str, Any]:
    init_db()
    dataset = get_dataset_by_id(dataset_id) if dataset_id is not None else ensure_default_dataset()
    if dataset.task_type != "classification" or not dataset.target_column:
        return {
            "dataset_id": dataset.id,
            "winner": None,
            "results": [],
            "available": False,
            "reason": "Model comparison requires a labeled binary classification dataset.",
            "feature_set": feature_set,
        }
    df = _read_dataset(Path(dataset.file_path))

    candidate_algorithms = algorithms or [
        "logistic_regression",
        "decision_tree",
        "random_forest",
        "extra_trees",
        "gradient_boosting",
        "knn",
        "svm",
        "naive_bayes",
    ]

    configuration = json.loads(dataset.configuration_json or "{}")
    X = _feature_set_frame(
        _feature_frame(df, dataset.target_column, configuration),
        dataset.target_column,
        feature_set,
    )
    y = _binary_target_values(df, dataset.target_column, configuration)
    train_indices, validation_indices, _ = _classification_split_indices(y, 42)
    X_train, y_train = X.iloc[train_indices], y.iloc[train_indices]
    X_validation, y_validation = X.iloc[validation_indices], y.iloc[validation_indices]

    results: list[dict[str, Any]] = []
    for algorithm in candidate_algorithms:
        model = _train_pipeline(algorithm, X_train, y_train, 42, feature_set)
        probabilities = _positive_class_probability(model, X_validation)
        threshold = _select_decision_threshold(y_validation, probabilities)
        metrics = _classification_metrics(y_validation, probabilities, threshold)
        results.append({"algorithm": algorithm, "metrics": metrics})

    winner = max(
        results,
        key=lambda item: (
            item["metrics"].get("f2_score", 0),
            item["metrics"].get("recall", 0),
            item["metrics"].get("specificity", 0),
        ),
        default={},
    )
    return {
        "dataset_id": dataset.id,
        "winner": winner.get("algorithm"),
        "feature_set": feature_set,
        "results": results,
        "selection_metric": "f2_score",
        "validation_rows": int(len(validation_indices)),
        "test_split_used": False,
    }


def get_explainability(dataset_id: int | None = None, algorithm: str | None = None) -> dict[str, Any]:
    init_db()
    dataset = get_dataset_by_id(dataset_id) if dataset_id is not None else ensure_default_dataset()
    if algorithm is None:
        latest_experiment = get_latest_experiment(dataset.id)
        algorithm = latest_experiment["algorithm"] if latest_experiment else None

    if algorithm is None:
        return {
            "dataset_id": dataset.id,
            "algorithm": None,
            "top_features": [],
            "feature_importance": [],
        }

    db = SessionLocal()
    record = None
    try:
        record = next(
            (
                item
                for item in db.query(ExperimentRecord)
                .filter(ExperimentRecord.dataset_id == dataset.id, ExperimentRecord.algorithm == algorithm)
                .order_by(ExperimentRecord.created_at.desc())
                .all()
                if not _is_leakage_prone(item)
            ),
            None,
        )
    finally:
        db.close()

    if record is None:
        return {
            "dataset_id": dataset.id,
            "algorithm": algorithm,
            "top_features": [],
            "feature_importance": [],
        }

    model = joblib.load(_resolve_model_path(record.model_path))
    feature_columns = json.loads(record.feature_columns_json or "[]")
    if isinstance(model, CalibratedClassifierCV):
        calibrated_pipeline = model.calibrated_classifiers_[0].estimator
        estimator = calibrated_pipeline.named_steps["model"]
        transformed_columns = calibrated_pipeline.named_steps["preprocessor"].get_feature_names_out().tolist()
    elif hasattr(model, "named_steps"):
        estimator = model.named_steps["model"]
        transformed_columns = model.named_steps["preprocessor"].get_feature_names_out().tolist()
    else:
        estimator = model
        transformed_columns = feature_columns

    if hasattr(estimator, "coef_"):
        coefficients = np.asarray(estimator.coef_, dtype=float)
        importance_values = np.abs(coefficients).mean(axis=0).tolist()
    elif hasattr(estimator, "feature_importances_"):
        importance_values = np.asarray(estimator.feature_importances_, dtype=float).tolist()
    else:
        df = pd.read_csv(
            dataset.file_path,
            encoding="utf-8-sig",
            sep=None,
            engine="python",
        )
        target_column = dataset.target_column or detect_target_column(df)
        if target_column is None:
            raise HTTPException(status_code=422, detail="Feature importance requires a binary target column.")
        configuration = json.loads(dataset.configuration_json or "{}")
        raw_features = _feature_frame(df, target_column, configuration).sample(n=min(1000, len(df)), random_state=42)
        y = _binary_target_values(df.loc[raw_features.index], target_column, configuration)
        X = _prepare_model_input(model, raw_features, feature_columns)
        permutation = permutation_importance(
            model, X, y, scoring="f1", n_repeats=3, random_state=42, n_jobs=-1
        )
        transformed_columns = feature_columns
        importance_values = permutation.importances_mean.tolist()

    ranked_features = sorted(
        [
            {"feature": name.removeprefix("num__").removeprefix("cat__"), "importance": float(value)}
            for name, value in zip(transformed_columns, importance_values)
        ],
        key=lambda item: item["importance"],
        reverse=True,
    )

    return {
        "dataset_id": dataset.id,
        "algorithm": algorithm,
        "top_features": ranked_features[:10],
        "feature_importance": ranked_features,
    }


def build_report(dataset_id: int | None = None) -> dict[str, Any]:
    init_db()
    dataset = get_dataset_by_id(dataset_id) if dataset_id is not None else ensure_default_dataset()
    overview = get_overview(dataset.id)
    preprocessing = get_preprocessing_summary(dataset.id)
    comparison = compare_models(dataset.id)
    explainability = get_explainability(dataset.id)
    target_distribution = overview["target_distribution"]
    failure_count = int(target_distribution.get(1, target_distribution.get("1", 0)))
    failure_prevalence_percent = (
        100.0 * failure_count / overview["total_records"] if overview["total_records"] else 0.0
    )

    report = {
        "dataset": {"id": dataset.id, "name": dataset.name, "source": dataset.source},
        "overview": overview,
        "preprocessing": preprocessing,
        "comparison": comparison,
        "explainability": explainability,
        "summary": {
            "best_model": comparison.get("winner"),
            "top_feature": explainability["top_features"][0]["feature"] if explainability["top_features"] else "N/A",
            "observed_failure_prevalence_percent": failure_prevalence_percent,
            "limitations": comparison.get("reason"),
        },
    }

    report_path = REPORTS_DIR / f"maintenance_report_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')}.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return {
        "report_path": f"/reports/{report_path.name}",
        "summary": report["summary"],
        "best_model": comparison.get("winner"),
    }


def build_experiment_report(experiment_id: int) -> dict[str, Any]:
    init_db()
    db = SessionLocal()
    try:
        experiment = db.query(ExperimentRecord).filter(ExperimentRecord.id == experiment_id).first()
        if experiment is None:
            raise HTTPException(status_code=404, detail=f"Experiment {experiment_id} was not found.")
        dataset = db.query(DatasetRecord).filter(DatasetRecord.id == experiment.dataset_id).first()
        if dataset is None:
            raise HTTPException(status_code=404, detail=f"Dataset {experiment.dataset_id} was not found.")

        metrics = json.loads(experiment.metrics_json or "{}")
        parameters = json.loads(experiment.parameters_json or "{}")
        preprocessing = json.loads(experiment.preprocessing_json or "{}")
        feature_columns = json.loads(experiment.feature_columns_json or "[]")
        artifact_path = Path(experiment.model_path or "")
        artifact_available = artifact_path.is_file() or (
            bool(artifact_path.name) and (MODEL_DIR / artifact_path.name).is_file()
        )
        report = {
            "report_type": "model_training",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "dataset": {
                "id": dataset.id,
                "name": dataset.name,
                "source": dataset.source,
                "rows": dataset.row_count,
                "features": dataset.feature_count,
                "target_column": dataset.target_column,
                "validation_status": dataset.validation_status,
                "fingerprint": dataset.fingerprint,
            },
            "model": {
                "experiment_id": experiment.id,
                "algorithm": experiment.algorithm,
                "task_type": experiment.task_type,
                "status": experiment.status,
                "created_at": experiment.created_at.isoformat() if experiment.created_at else None,
                "version": experiment.model_version,
                "artifact": artifact_path.name or None,
                "artifact_available": artifact_available,
                "decision_threshold": experiment.decision_threshold,
            },
            "validation": {
                "metrics": metrics,
                "parameters": parameters,
                "feature_count": len(feature_columns),
                "feature_columns": feature_columns,
                "preprocessing": preprocessing,
            },
        }

        summary = {
            "dataset_name": dataset.name,
            "algorithm": experiment.algorithm,
            "task_type": experiment.task_type,
            "status": experiment.status,
            "feature_count": len(feature_columns),
        }
    finally:
        db.close()

    report_path = REPORTS_DIR / f"model_report_{experiment_id}.json"
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    try:
        report_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    except (OSError, TypeError, ValueError) as error:
        raise HTTPException(status_code=500, detail=f"Could not save model report: {error}") from error

    return {
        "experiment_id": experiment_id,
        "report_path": f"/reports/{report_path.name}",
        "summary": summary,
    }


def _train_pipeline(
    model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int,
    feature_set: FeatureEngineeringMode = BASELINE_FEATURE_SET,
) -> Any:
    calibration_folds = min(3, int(y_train.value_counts().min()))
    if calibration_folds < 2:
        raise HTTPException(status_code=422, detail="Calibrated training requires at least two training examples of each class.")
    models = {
        "logistic_regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=random_state),
        "decision_tree": DecisionTreeClassifier(class_weight="balanced", random_state=random_state),
        "random_forest": RandomForestClassifier(n_estimators=100, class_weight="balanced_subsample", random_state=random_state),
        "extra_trees": ExtraTreesClassifier(n_estimators=100, class_weight="balanced", random_state=random_state),
        "gradient_boosting": GradientBoostingClassifier(n_estimators=100, learning_rate=0.05, random_state=random_state),
        "knn": KNeighborsClassifier(n_neighbors=5),
        "svm": LinearSVC(class_weight="balanced", random_state=random_state, max_iter=5000),
        "naive_bayes": GaussianNB(),
    }
    if model_name not in models:
        raise HTTPException(status_code=422, detail=f"Unsupported model: {model_name}")

    preprocessing_frame = (
        add_ai4i_engineered_features(X_train)
        if feature_set == AI4I_ENGINEERED_FEATURE_SET
        else X_train
    )
    numeric_features = preprocessing_frame.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = preprocessing_frame.select_dtypes(exclude=["number"]).columns.tolist()
    transformers = []
    if numeric_features:
        transformers.append(
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_features,
            )
        )
    if categorical_features:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical_features,
            )
        )

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    pipeline_steps = []
    if feature_set == AI4I_ENGINEERED_FEATURE_SET:
        pipeline_steps.append(
            (
                "ai4i_feature_engineering",
                FunctionTransformer(add_ai4i_engineered_features, validate=False),
            )
        )
    elif feature_set != BASELINE_FEATURE_SET:
        raise HTTPException(status_code=422, detail=f"Unsupported feature set: {feature_set}")
    pipeline_steps.extend(
        [
            ("preprocessor", preprocessor),
            ("model", models[model_name]),
        ]
    )
    base_pipeline = Pipeline(pipeline_steps)
    model = CalibratedClassifierCV(
        base_pipeline,
        method="sigmoid",
        cv=calibration_folds,
        ensemble=False,
    )
    model.fit(X_train, y_train)
    return model


def _positive_class_probability(model: Any, X: pd.DataFrame) -> np.ndarray:
    probabilities = model.predict_proba(X)
    classes = list(model.classes_)
    if 1 not in classes:
        return np.zeros(len(X), dtype=float)
    return probabilities[:, classes.index(1)]


def _prepare_model_input(model: Any, frame: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    if hasattr(model, "named_steps") or (
        isinstance(model, CalibratedClassifierCV)
        and hasattr(getattr(model, "estimator", None), "named_steps")
    ):
        missing = set(feature_columns) - set(frame.columns)
        if missing:
            raise HTTPException(
                status_code=422,
                detail=f"Prediction payload is missing model features: {sorted(missing)}",
            )
        return frame[feature_columns]

    encoded = pd.get_dummies(frame, columns=["Type"], dtype=int) if "Type" in frame.columns else frame.copy()
    for column in feature_columns:
        if column not in encoded.columns:
            encoded[column] = 0
    return encoded[feature_columns]


def _rul_feature_frame(
    df: pd.DataFrame,
    asset_column: str,
    time_column: str,
    target_column: str | None,
    failure_time_column: str | None,
    column_roles: dict[str, str] | None = None,
) -> pd.DataFrame:
    excluded = IDENTIFIER_COLUMNS | TIME_COLUMNS | FAILURE_TIME_COLUMNS | {
        _normalized_column(column) for column in LEAKAGE_COLUMNS
    } | {"failure_mode", "failure_type"}
    excluded.update(
        _normalized_column(column)
        for column in (asset_column, time_column, target_column, failure_time_column)
        if column
    )
    if column_roles:
        excluded.update(
            _normalized_column(column)
            for column, role in column_roles.items()
            if role not in {"sensor", "operating_condition"}
        )
    return df.drop(
        columns=[column for column in df.columns if _normalized_column(column) in excluded],
        errors="ignore",
    )


def train_rul_model(
    request: RULTrainRequest,
    *,
    configuration_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    init_db()
    dataset = get_dataset_by_id(request.dataset_id)
    df = _read_dataset(Path(dataset.file_path), allow_unlabeled=True)
    if configuration_override is not None:
        configuration = dict(configuration_override)
    else:
        try:
            configuration = json.loads(dataset.configuration_json or "{}")
        except json.JSONDecodeError:
            configuration = {}
    column_roles = configuration.get("column_roles")
    if not isinstance(column_roles, dict):
        column_roles = None
    try:
        saved_rul_schema = json.loads(dataset.rul_schema_json or "{}")
    except json.JSONDecodeError as error:
        raise HTTPException(status_code=409, detail="Dataset RUL metadata is invalid; re-upload the dataset.") from error
    if request.derive_from_run_to_failure and (
        saved_rul_schema.get("target_strategy") != "run_to_failure_endpoints"
        or not re.fullmatch(r"train_FD00[1-4](?: \(\d+\))?\.txt", dataset.name, re.IGNORECASE)
        or len(df.columns) != 26
        or "unit_number" not in df.columns
        or "time_in_cycles" not in df.columns
    ):
        raise HTTPException(
            status_code=422,
            detail="Endpoint-derived RUL is enabled only for recognized NASA C-MAPSS train_FD001–train_FD004 files.",
        )
    try:
        target = build_rul_target(
            df,
            request.asset_column,
            request.time_column,
            request.target_column,
            request.failure_time_column,
            request.target_unit,
            request.derive_from_run_to_failure,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    features = _rul_feature_frame(
        df,
        request.asset_column,
        request.time_column,
        request.target_column,
        request.failure_time_column,
        column_roles,
    )
    if not any(features[column].nunique(dropna=True) > 1 for column in features.columns):
        raise HTTPException(status_code=422, detail="RUL training requires at least one varying sensor feature.")

    try:
        model, metrics, split_indices = train_rul_regressor(
            features,
            target,
            df[request.asset_column],
            request.algorithm,
            request.test_size,
            request.random_state,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    model_path = MODEL_DIR / f"{request.algorithm}_{timestamp}_{uuid4().hex[:8]}.joblib"
    joblib.dump(model, model_path)

    schema = {
        "asset_column": request.asset_column,
        "time_column": request.time_column,
        "target_column": request.target_column,
        "failure_time_column": request.failure_time_column,
        "target_unit": request.target_unit,
        "target_strategy": (
            "run_to_failure_endpoints"
            if request.derive_from_run_to_failure
            else "provided_label" if request.target_column else "failure_time"
        ),
    }
    feature_types = {
        "numeric": features.select_dtypes(include=["number"]).columns.tolist(),
        "categorical": features.select_dtypes(exclude=["number"]).columns.tolist(),
    }
    preprocessing = {
        "pipeline": "median/mode imputation and one-hot encoding",
        "feature_types": feature_types,
        "rul_schema": schema,
    }
    groups = df[request.asset_column]
    experiment_status = "completed" if metrics["quality_gate_passed"] else "quality_gate_failed"
    db = SessionLocal()
    try:
        dataset_record = db.query(DatasetRecord).filter(DatasetRecord.id == dataset.id).first()
        if dataset_record is None:
            raise HTTPException(status_code=404, detail=f"Dataset {dataset.id} was not found.")
        if configuration_override is None:
            dataset_record.task_type = "rul_candidate"
            dataset_record.target_column = request.target_column
            dataset_record.capabilities_json = json.dumps(["rul_data_candidate"])
            dataset_record.rul_schema_json = json.dumps(schema)
        experiment = ExperimentRecord(
            dataset_id=dataset.id,
            algorithm=request.algorithm,
            task_type="rul_regression",
            parameters_json=json.dumps(
                {
                    "test_size": request.test_size,
                    "random_state": request.random_state,
                    "split_strategy": "grouped asset train/validation/test holdout",
                    "train_asset_count": int(groups.iloc[split_indices["train"]].nunique()),
                    "validation_asset_count": int(groups.iloc[split_indices["validation"]].nunique()),
                    "test_asset_count": metrics["test_asset_count"],
                }
            ),
            preprocessing_json=json.dumps(preprocessing),
            metrics_json=json.dumps(metrics, allow_nan=False),
            feature_columns_json=json.dumps(features.columns.tolist()),
            model_path=str(model_path),
            model_version=MODEL_VERSION,
            source_fingerprint=dataset.fingerprint,
            status=experiment_status,
        )
        db.add(experiment)
        db.commit()
        db.refresh(experiment)
    finally:
        db.close()

    return {
        "dataset_id": dataset.id,
        "experiment_id": experiment.id,
        "algorithm": request.algorithm,
        "task_type": "rul_regression",
        "status": experiment_status,
        "target_column": request.target_column,
        "target_unit": request.target_unit,
        "feature_columns": features.columns.tolist(),
        **feature_types,
        "metrics": metrics,
        "validation": {
            "split_strategy": "grouped asset train/validation/test holdout",
            "train_asset_count": int(groups.iloc[split_indices["train"]].nunique()),
            "validation_asset_count": int(groups.iloc[split_indices["validation"]].nunique()),
            "test_asset_count": metrics["test_asset_count"],
            "quality_gate_passed": metrics["quality_gate_passed"],
        },
    }


def predict_rul(request: RULPredictionRequest) -> dict[str, Any]:
    init_db()
    db = SessionLocal()
    try:
        experiment = db.query(ExperimentRecord).filter(ExperimentRecord.id == request.experiment_id).first()
        if experiment is None:
            raise HTTPException(status_code=404, detail=f"RUL experiment {request.experiment_id} was not found.")
        if experiment.dataset_id != request.dataset_id:
            raise HTTPException(status_code=409, detail="The selected RUL model was not trained on the active dataset.")
        if experiment.task_type != "rul_regression":
            raise HTTPException(status_code=422, detail="The selected experiment is not an RUL regression model.")
        dataset = db.query(DatasetRecord).filter(DatasetRecord.id == request.dataset_id).first()
        if dataset is None or not Path(dataset.file_path).is_file():
            raise HTTPException(status_code=404, detail="The selected dataset file is no longer available.")
        if experiment.source_fingerprint and dataset.fingerprint and experiment.source_fingerprint != dataset.fingerprint:
            raise HTTPException(status_code=409, detail="The dataset has changed since this RUL model was trained.")
        metrics = json.loads(experiment.metrics_json or "{}")
        if experiment.status != "completed" or not metrics.get("quality_gate_passed"):
            raise HTTPException(status_code=409, detail="This RUL model did not pass held-out asset validation.")
        feature_columns = json.loads(experiment.feature_columns_json or "[]")
        preprocessing = json.loads(experiment.preprocessing_json or "{}")
        feature_types = preprocessing.get("feature_types", {})
        missing = [column for column in feature_columns if column not in request.feature_values]
        if missing:
            raise HTTPException(status_code=422, detail=f"Prediction input is missing model features: {missing}")

        row = {column: request.feature_values[column] for column in feature_columns}
        for column in feature_types.get("numeric", []):
            try:
                row[column] = float(row[column])
            except (TypeError, ValueError) as error:
                raise HTTPException(status_code=422, detail=f"Prediction feature {column} must be numeric.") from error
            if not np.isfinite(row[column]):
                raise HTTPException(status_code=422, detail=f"Prediction feature {column} must be a finite number.")
        if any(value is None for value in row.values()):
            raise HTTPException(status_code=422, detail="Prediction features cannot be null.")

        model = joblib.load(_resolve_model_path(experiment.model_path))
        estimate = max(0.0, float(model.predict(pd.DataFrame([row], columns=feature_columns))[0]))
        schema = preprocessing.get("rul_schema", {})
        return {
            "dataset_id": dataset.id,
            "experiment_id": experiment.id,
            "estimate": estimate,
            "unit": schema.get("target_unit", "hours"),
            "advisory": True,
            "model": experiment.algorithm,
            "input_summary": row,
        }
    finally:
        db.close()


def predict_rul_dataset(request: RULDatasetPredictionRequest) -> dict[str, Any]:
    init_db()
    db = SessionLocal()
    try:
        experiment = db.query(ExperimentRecord).filter(ExperimentRecord.id == request.experiment_id).first()
        if experiment is None:
            raise HTTPException(status_code=404, detail=f"RUL experiment {request.experiment_id} was not found.")
        if experiment.task_type != "rul_regression":
            raise HTTPException(status_code=422, detail="The selected experiment is not an RUL regression model.")
        if experiment.dataset_id == request.dataset_id:
            raise HTTPException(
                status_code=409,
                detail="Select a separate partial-history dataset; the training dataset contains completed run histories.",
            )
        training_dataset = db.query(DatasetRecord).filter(DatasetRecord.id == experiment.dataset_id).first()
        prediction_dataset = db.query(DatasetRecord).filter(DatasetRecord.id == request.dataset_id).first()
        if training_dataset is None:
            raise HTTPException(status_code=404, detail="The RUL model's training dataset was not found.")
        if prediction_dataset is None or not Path(prediction_dataset.file_path).is_file():
            raise HTTPException(status_code=404, detail="The selected prediction dataset file is no longer available.")
        if experiment.source_fingerprint and training_dataset.fingerprint:
            if experiment.source_fingerprint != training_dataset.fingerprint:
                raise HTTPException(status_code=409, detail="The training dataset changed after this RUL model was trained.")

        metrics = json.loads(experiment.metrics_json or "{}")
        if experiment.status != "completed" or not metrics.get("quality_gate_passed"):
            raise HTTPException(status_code=409, detail="This RUL model did not pass held-out asset validation.")

        preprocessing = json.loads(experiment.preprocessing_json or "{}")
        rul_schema = preprocessing.get("rul_schema", {})
        asset_column = rul_schema.get("asset_column")
        time_column = rul_schema.get("time_column")
        feature_columns = json.loads(experiment.feature_columns_json or "[]")
        if not asset_column or not time_column or not feature_columns:
            raise HTTPException(status_code=409, detail="The RUL model is missing its asset, time, or feature schema.")

        frame = _read_dataset(Path(prediction_dataset.file_path), allow_unlabeled=True)
        required_columns = [asset_column, time_column, *feature_columns]
        missing_columns = [column for column in required_columns if column not in frame.columns]
        if missing_columns:
            raise HTTPException(
                status_code=422,
                detail=f"Prediction dataset is missing required model columns: {missing_columns}",
            )
        if frame.empty or frame[asset_column].isna().any():
            raise HTTPException(status_code=422, detail="Prediction dataset must contain complete asset histories.")

        numeric_times = pd.to_numeric(frame[time_column], errors="coerce")
        if numeric_times.notna().all():
            order_values = numeric_times
        else:
            parsed_times = pd.to_datetime(frame[time_column], errors="coerce", utc=True)
            if parsed_times.isna().any():
                raise HTTPException(
                    status_code=422,
                    detail="Prediction dataset time values must be ordered numbers or valid timestamps.",
                )
            order_values = parsed_times

        ordered = frame.assign(_prediction_order=order_values)
        latest_rows = (
            ordered.sort_values("_prediction_order", kind="stable")
            .groupby(asset_column, sort=False)
            .tail(1)
        )
        features = latest_rows.loc[:, feature_columns]
        model = joblib.load(_resolve_model_path(experiment.model_path))
        raw_estimates = np.asarray(model.predict(features), dtype=float)
        if len(raw_estimates) != len(latest_rows):
            raise HTTPException(status_code=500, detail="The RUL model returned an unexpected number of estimates.")
        if not np.isfinite(raw_estimates).all():
            raise HTTPException(status_code=500, detail="The RUL model returned a non-finite estimate.")

        predictions = []
        for (_, row), estimate in zip(latest_rows.iterrows(), raw_estimates):
            current_time = row[time_column]
            if isinstance(current_time, np.generic):
                current_time = current_time.item()
            if isinstance(current_time, pd.Timestamp):
                current_time = current_time.isoformat()
            predictions.append({
                "asset_id": str(row[asset_column]),
                "current_time": current_time,
                "estimate": max(0.0, float(estimate)),
            })
        predictions.sort(key=lambda item: (item["estimate"], item["asset_id"]))
        return {
            "experiment_id": experiment.id,
            "training_dataset_id": training_dataset.id,
            "dataset_id": prediction_dataset.id,
            "dataset_name": prediction_dataset.name,
            "algorithm": experiment.algorithm,
            "unit": rul_schema.get("target_unit", "hours"),
            "prediction_count": len(predictions),
            "predictions": predictions,
            "advisory": True,
        }
    finally:
        db.close()


def predict_rul_dataset_tail(request: RULDatasetPredictionRequest) -> dict[str, Any]:
    init_db()
    db = SessionLocal()
    try:
        experiment = db.query(ExperimentRecord).filter(ExperimentRecord.id == request.experiment_id).first()
        if experiment is None:
            raise HTTPException(status_code=404, detail=f"RUL experiment {request.experiment_id} was not found.")
        if experiment.task_type != "rul_regression":
            raise HTTPException(status_code=422, detail="The selected experiment is not an RUL regression model.")
        if experiment.dataset_id != request.dataset_id:
            raise HTTPException(
                status_code=409,
                detail="Historical tail estimates require the selected model's training dataset.",
            )

        dataset = db.query(DatasetRecord).filter(DatasetRecord.id == request.dataset_id).first()
        if dataset is None or not Path(dataset.file_path).is_file():
            raise HTTPException(status_code=404, detail="The RUL model's training dataset file is no longer available.")
        if experiment.source_fingerprint and dataset.fingerprint and experiment.source_fingerprint != dataset.fingerprint:
            raise HTTPException(status_code=409, detail="The training dataset changed after this RUL model was trained.")

        metrics = json.loads(experiment.metrics_json or "{}")
        if experiment.status != "completed" or not metrics.get("quality_gate_passed"):
            raise HTTPException(status_code=409, detail="This RUL model did not pass held-out asset validation.")

        preprocessing = json.loads(experiment.preprocessing_json or "{}")
        rul_schema = preprocessing.get("rul_schema", {})
        try:
            configuration = json.loads(dataset.configuration_json or "{}")
        except json.JSONDecodeError as error:
            raise HTTPException(status_code=409, detail="Dataset column mapping metadata is invalid.") from error
        if not isinstance(configuration, dict):
            raise HTTPException(status_code=409, detail="Dataset column mapping metadata is invalid.")
        asset_column = rul_schema.get("asset_column")
        time_column = rul_schema.get("time_column")
        target_column = rul_schema.get("target_column")
        failure_time_column = rul_schema.get("failure_time_column")
        target_unit = rul_schema.get("target_unit", "hours")
        feature_columns = json.loads(experiment.feature_columns_json or "[]")
        if not asset_column or not time_column or not feature_columns:
            raise HTTPException(status_code=409, detail="The RUL model is missing its asset, time, or feature schema.")

        frame = _read_dataset(Path(dataset.file_path), allow_unlabeled=True)
        required_columns = [asset_column, time_column, *feature_columns]
        if target_column:
            required_columns.append(target_column)
        if failure_time_column:
            required_columns.append(failure_time_column)
        missing_columns = [column for column in required_columns if column not in frame.columns]
        if missing_columns:
            raise HTTPException(
                status_code=422,
                detail=f"The training dataset is missing required RUL columns: {missing_columns}",
            )
        if frame.empty or frame[asset_column].isna().any():
            raise HTTPException(status_code=422, detail="The training dataset must contain complete asset histories.")

        try:
            target = build_rul_target(
                frame,
                asset_column,
                time_column,
                target_column,
                failure_time_column,
                target_unit,
                derive_from_run_to_failure=rul_schema.get("target_strategy") == "run_to_failure_endpoints",
            )
        except ValueError as error:
            raise HTTPException(status_code=422, detail=f"Could not identify valid historical RUL observations: {error}") from error

        features = _rul_feature_frame(
            frame,
            asset_column,
            time_column,
            target_column,
            failure_time_column,
            configuration.get("column_roles"),
        )
        if not all(column in features.columns for column in feature_columns):
            raise HTTPException(status_code=409, detail="The training dataset no longer matches the model's feature schema.")

        parameters = json.loads(experiment.parameters_json or "{}")
        try:
            split = GroupShuffleSplit(
                n_splits=1,
                test_size=float(parameters.get("test_size", 0.25)),
                random_state=int(parameters.get("random_state", 42)),
            )
            _, test_indices = next(split.split(features, target, frame[asset_column]))
        except (ValueError, StopIteration) as error:
            raise HTTPException(status_code=409, detail="Could not reproduce the model's held-out asset split.") from error
        held_out_assets = set(frame[asset_column].iloc[test_indices].astype(str))

        eligible = target.gt(0) & frame[asset_column].astype(str).isin(held_out_assets)
        column_roles = configuration.get("column_roles", {})
        if not isinstance(column_roles, dict):
            raise HTTPException(status_code=409, detail="Dataset column-role mappings are invalid.")
        target_mapping = configuration.get("target_mapping", {})
        failure_column = next(
            (column for column, role in column_roles.items() if role == "failure_label"),
            None,
        )
        negative_class = target_mapping.get("negative") if isinstance(target_mapping, dict) else None
        if failure_column and negative_class is not None:
            if failure_column not in frame.columns:
                raise HTTPException(
                    status_code=422,
                    detail=f"The configured failure-label column '{failure_column}' is missing.",
                )
            eligible &= frame[failure_column].map(normalize_class_value).eq(
                normalize_class_value(negative_class)
            )

        numeric_times = pd.to_numeric(frame[time_column], errors="coerce")
        if numeric_times.notna().all():
            order_values = numeric_times
        else:
            parsed_times = pd.to_datetime(frame[time_column], errors="coerce", utc=True)
            if parsed_times.isna().any():
                raise HTTPException(
                    status_code=422,
                    detail="Training dataset time values must be ordered numbers or valid timestamps.",
                )
            order_values = parsed_times

        latest_rows = (
            frame.loc[eligible]
            .assign(_prediction_order=order_values.loc[eligible])
            .sort_values("_prediction_order", kind="stable")
            .groupby(asset_column, sort=False)
            .tail(1)
        )
        if latest_rows.empty:
            raise HTTPException(
                status_code=409,
                detail="No held-out assets have a non-failure observation with positive remaining life.",
            )

        model_path = _resolve_model_path(experiment.model_path)
        if not model_path.is_file():
            raise HTTPException(status_code=409, detail="The trained RUL model artifact is missing. Train the model again.")
        model = joblib.load(model_path)
        raw_estimates = np.asarray(model.predict(latest_rows.loc[:, feature_columns]), dtype=float)
        if len(raw_estimates) != len(latest_rows) or not np.isfinite(raw_estimates).all():
            raise HTTPException(status_code=500, detail="The RUL model returned invalid historical estimates.")

        predictions = []
        for (_, row), estimate in zip(latest_rows.iterrows(), raw_estimates):
            current_time = row[time_column]
            if isinstance(current_time, np.generic):
                current_time = current_time.item()
            if isinstance(current_time, pd.Timestamp):
                current_time = current_time.isoformat()
            predictions.append({
                "asset_id": str(row[asset_column]),
                "current_time": current_time,
                "estimate": max(0.0, float(estimate)),
            })
        predictions.sort(key=lambda item: (item["estimate"], item["asset_id"]))
        estimates = [item["estimate"] for item in predictions]
        return {
            "experiment_id": experiment.id,
            "training_dataset_id": dataset.id,
            "dataset_id": dataset.id,
            "dataset_name": dataset.name,
            "algorithm": experiment.algorithm,
            "unit": target_unit,
            "prediction_count": len(predictions),
            "median_estimate": float(np.median(estimates)),
            "predictions": predictions,
            "estimate_source": "historical_dataset_tail",
            "evaluation_scope": "held_out_test_assets",
            "current_machine_estimate": False,
            "advisory": True,
        }
    finally:
        db.close()


def train_model(
    dataset_id: int | None,
    algorithm: str,
    test_size: float,
    random_state: int,
    feature_set: FeatureEngineeringMode = BASELINE_FEATURE_SET,
    *,
    configuration_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    init_db()
    dataset = get_dataset_by_id(dataset_id) if dataset_id is not None else ensure_default_dataset()
    if dataset.task_type != "classification" or not dataset.target_column:
        raise HTTPException(status_code=422, detail="Training requires a labeled binary classification dataset.")
    df = _read_dataset(Path(dataset.file_path))

    target = dataset.target_column
    configuration = (
        dict(configuration_override)
        if configuration_override is not None
        else json.loads(dataset.configuration_json or "{}")
    )
    X = _feature_set_frame(
        _feature_frame(df, target, configuration),
        target,
        feature_set,
    )
    y = _binary_target_values(df, target, configuration)

    if not 0.1 <= float(test_size) <= 0.5:
        raise HTTPException(status_code=422, detail="test_size must be between 0.1 and 0.5.")
    if y.nunique() != 2 or y.value_counts().min() < 4:
        raise HTTPException(status_code=422, detail="Training requires at least four examples of each target class for separate data splits.")
    split_size = float(test_size)
    train_indices, validation_indices, test_indices = _classification_split_indices(y, random_state, split_size)
    X_train, y_train = X.iloc[train_indices], y.iloc[train_indices]
    X_validation, y_validation = X.iloc[validation_indices], y.iloc[validation_indices]

    model = _train_pipeline(algorithm, X_train, y_train, random_state, feature_set)
    validation_probabilities = _positive_class_probability(model, X_validation)
    decision_threshold = _select_decision_threshold(y_validation, validation_probabilities)
    metrics = _classification_metrics(y_validation, validation_probabilities, decision_threshold)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    model_path = MODEL_DIR / f"{algorithm}_{timestamp}_{uuid4().hex[:8]}.joblib"
    joblib.dump(model, model_path)

    db = SessionLocal()
    try:
        experiment = ExperimentRecord(
            dataset_id=dataset.id,
            algorithm=algorithm,
            task_type="classification",
            parameters_json=json.dumps(
                {
                    "test_size": split_size,
                    "validation_size": 0.2,
                    "random_state": random_state,
                    "split_strategy": "stratified train/validation/test",
                    "untouched_test_rows": int(len(test_indices)),
                    "feature_set": feature_set,
                }
            ),
            preprocessing_json=json.dumps(
                {
                    "pipeline": (
                        "AI4I derived features, median/mode imputation, numeric standardization, one-hot encoding"
                        if feature_set == AI4I_ENGINEERED_FEATURE_SET
                        else "median/mode imputation, numeric standardization, one-hot encoding"
                    ),
                    "excluded_leakage_columns": sorted(LEAKAGE_COLUMNS),
                    "feature_set": feature_set,
                }
            ),
            metrics_json=json.dumps(metrics, allow_nan=False),
            feature_columns_json=json.dumps(X.columns.tolist()),
            model_path=str(model_path),
            model_version=MODEL_VERSION,
            source_fingerprint=dataset.fingerprint,
            decision_threshold=decision_threshold,
            status="completed",
        )
        db.add(experiment)
        db.commit()
        db.refresh(experiment)
    finally:
        db.close()

    return {
        "dataset_id": dataset.id,
        "algorithm": algorithm,
        "feature_set": feature_set,
        "status": "completed",
        "metrics": metrics,
        "experiment_id": experiment.id,
        "feature_columns": X.columns.tolist(),
        "decision_threshold": decision_threshold,
        "validation_rows": int(len(validation_indices)),
        "untouched_test_rows": int(len(test_indices)),
    }


def evaluate_model(experiment_id: int, dataset_id: int) -> dict[str, Any]:
    dataset = get_dataset_by_id(dataset_id)
    db = SessionLocal()
    try:
        experiment = db.query(ExperimentRecord).filter(ExperimentRecord.id == experiment_id).first()
        if experiment is None:
            raise HTTPException(status_code=404, detail=f"Experiment {experiment_id} was not found.")
        if _is_leakage_prone(experiment):
            raise HTTPException(status_code=409, detail="This legacy experiment used target-leaking features. Train a new model before evaluation.")
        if experiment.task_type != "classification":
            raise HTTPException(status_code=422, detail="Only classification experiments can be evaluated by this endpoint.")
        expected_columns = json.loads(experiment.feature_columns_json or "[]")
        model_path = experiment.model_path
        algorithm = experiment.algorithm
        training_dataset_id = experiment.dataset_id
        threshold = experiment.decision_threshold or 0.5
        training_parameters = json.loads(experiment.parameters_json or "{}")
    finally:
        db.close()

    if dataset.task_type != "classification" or not dataset.target_column:
        raise HTTPException(status_code=422, detail="Evaluation requires a labeled binary classification dataset.")
    df = _read_dataset(Path(dataset.file_path))
    model = joblib.load(_resolve_model_path(model_path))
    target_column = dataset.target_column
    configuration = json.loads(dataset.configuration_json or "{}")
    X = _prepare_model_input(
        model,
        _feature_frame(df, target_column, configuration),
        expected_columns,
    )
    y = _binary_target_values(df, target_column, configuration)
    evaluation_indices = np.arange(len(df))
    evaluation_split = "external_dataset"
    if dataset.id == training_dataset_id:
        _, _, evaluation_indices = _classification_split_indices(
            y,
            training_parameters.get("random_state", 42),
            training_parameters.get("test_size", 0.2),
        )
        evaluation_split = "held_out_test"
    X_evaluation = X.iloc[evaluation_indices]
    y_evaluation = y.iloc[evaluation_indices]
    probabilities = _positive_class_probability(model, X_evaluation)
    metrics = _classification_metrics(y_evaluation, probabilities, threshold)
    return {
        "experiment_id": experiment_id,
        "dataset_id": dataset.id,
        "algorithm": algorithm,
        "row_count": len(evaluation_indices),
        "evaluation_split": evaluation_split,
        "metrics": metrics,
    }


def predict_with_latest_model(payload: Any) -> dict[str, Any]:
    init_db()
    db = SessionLocal()
    try:
        experiment_id = int(payload.experiment_id)
        dataset_id = int(payload.dataset_id)
        record = db.query(ExperimentRecord).filter(ExperimentRecord.id == experiment_id).first()
        if not record:
            raise HTTPException(status_code=404, detail=f"Experiment {experiment_id} was not found.")
        if record.dataset_id != dataset_id:
            raise HTTPException(status_code=409, detail="The selected model was not trained on the active dataset.")
        if _is_leakage_prone(record):
            raise HTTPException(status_code=409, detail="This model used target-leaking features. Train a new model before prediction.")
        if record.task_type != "classification":
            raise HTTPException(status_code=422, detail="Only classification models can make failure predictions.")
        dataset = db.query(DatasetRecord).filter(DatasetRecord.id == dataset_id).first()
        if dataset is None or not Path(dataset.file_path).is_file():
            raise HTTPException(status_code=404, detail="The selected dataset file is no longer available.")
        if dataset.task_type != "classification" or not dataset.target_column:
            raise HTTPException(status_code=422, detail="Predictions require a labeled classification dataset.")
        if record.source_fingerprint and dataset.fingerprint and record.source_fingerprint != dataset.fingerprint:
            raise HTTPException(status_code=409, detail="The dataset has changed since this model was trained.")

        model = joblib.load(_resolve_model_path(record.model_path))
        feature_columns = json.loads(record.feature_columns_json or "[]")
        values = payload.model_dump(exclude={"dataset_id", "experiment_id"})
        missing = [column for column in feature_columns if column not in values]
        if missing:
            raise HTTPException(status_code=422, detail=f"Prediction payload is missing model features: {missing}")
        row = {column: values[column] for column in feature_columns}
        try:
            sample = pd.read_csv(
                dataset.file_path,
                encoding="utf-8-sig",
                nrows=1,
                sep=None,
                engine="python",
            )
        except (OSError, pd.errors.ParserError, UnicodeDecodeError) as error:
            raise HTTPException(status_code=422, detail="The active dataset could not be read to validate prediction inputs.") from error
        configuration = json.loads(dataset.configuration_json or "{}")
        numeric_features = set(
            _feature_frame(sample, dataset.target_column, configuration)
            .select_dtypes(include=["number"])
            .columns
        )
        for column in numeric_features.intersection(row):
            try:
                row[column] = float(row[column])
            except (TypeError, ValueError) as error:
                raise HTTPException(status_code=422, detail=f"Prediction feature {column} must be numeric.") from error
            if not np.isfinite(row[column]):
                raise HTTPException(status_code=422, detail=f"Prediction feature {column} must be a finite number.")
        frame = _prepare_model_input(model, pd.DataFrame([row]), feature_columns)
        probability = float(_positive_class_probability(model, frame)[0])
        threshold = float(record.decision_threshold or 0.5)
        prediction = int(probability >= threshold)
        risk_category = (
            "critical" if probability >= 0.75
            else "high" if probability >= 0.5
            else "elevated" if probability >= PREDICTION_RISK_THRESHOLD
            else "low"
        )

        prediction_record = PredictionRecord(
            experiment_id=record.id,
            predicted_class=prediction,
            failure_probability=probability,
            risk_category=risk_category,
            input_json=json.dumps(row, allow_nan=False),
        )
        db.add(prediction_record)
        db.commit()
        db.refresh(prediction_record)

        return {
            "id": prediction_record.id,
            "predicted_class": prediction,
            "failure_probability": probability,
            "risk_category": risk_category,
            "decision_threshold": threshold,
            "model_used": record.algorithm,
            "experiment_id": record.id,
            "dataset_id": dataset.id,
            "model_version": record.model_version or MODEL_VERSION,
            "advisory": True,
            "recommendation": (
                "Prioritize inspection and follow approved site procedures."
                if risk_category in {"high", "critical"}
                else "Continue routine monitoring; this model output is advisory."
            ),
            "prediction_timestamp": datetime.now(timezone.utc).isoformat(),
            "input_summary": row,
        }
    finally:
        db.close()


def _uploaded_dataset_payload(
    dataset: DatasetRecord,
    scan_result: dict[str, Any],
) -> dict[str, Any]:
    return {
        "id": dataset.id,
        "name": dataset.name,
        "source": dataset.source,
        "row_count": dataset.row_count,
        "feature_count": dataset.feature_count,
        "target_column": dataset.target_column,
        "file_size_bytes": dataset.file_size_bytes,
        "task_type": dataset.task_type,
        "capabilities": json.loads(dataset.capabilities_json or "[]"),
        "validation_status": dataset.validation_status,
        "missing_value_count": dataset.missing_value_count,
        "duplicate_count": dataset.duplicate_count,
        "split_role": dataset.split_role,
        "fingerprint": dataset.fingerprint,
        "validation_notes": scan_result["notes"],
        "target_distribution": scan_result["target_distribution"],
    }


def _unique_uploaded_path(directory: Path, base_name: str, suffix: str) -> Path:
    stem = Path(base_name).stem
    counter = 0
    while True:
        name = f"{stem}{suffix}" if counter == 0 else f"{stem} ({counter}){suffix}"
        candidate = directory / name
        try:
            with candidate.open("xb"):
                pass
            return candidate
        except FileExistsError:
            counter += 1


def _upload_zip_datasets(file: UploadFile, max_upload_bytes: int) -> dict[str, Any]:
    try:
        file.file.seek(0)
        with zipfile.ZipFile(file.file) as archive:
            entries = archive.infolist()
            if len(entries) > 500:
                raise HTTPException(
                    status_code=413,
                    detail="ZIP archives may contain no more than 500 entries.",
                )
            supported_entries = [
                entry
                for entry in entries
                if not entry.is_dir()
                and Path(entry.filename.replace("\\", "/")).suffix.lower() in {".csv", ".txt"}
            ]
            if not supported_entries:
                raise HTTPException(
                    status_code=422,
                    detail="ZIP archives must contain at least one CSV or TXT dataset.",
                )

            declared_size = sum(entry.file_size for entry in supported_entries)
            if declared_size > max_upload_bytes:
                raise HTTPException(
                    status_code=413,
                    detail="The uncompressed ZIP contents exceed the configured upload limit.",
                )

            datasets: list[dict[str, Any]] = []
            rejected_files: list[dict[str, str]] = []
            actual_size = 0
            for entry in supported_entries:
                filename = Path(entry.filename.replace("\\", "/")).name
                try:
                    chunks: list[bytes] = []
                    member_size = 0
                    with archive.open(entry) as member:
                        while True:
                            remaining = max_upload_bytes - actual_size - member_size
                            chunk = member.read(min(1024 * 1024, max(1, remaining + 1)))
                            if not chunk:
                                break
                            member_size += len(chunk)
                            if actual_size + member_size > max_upload_bytes:
                                raise HTTPException(
                                    status_code=413,
                                    detail="The uncompressed ZIP contents exceed the configured upload limit.",
                                )
                            chunks.append(chunk)
                    content = b"".join(chunks)
                except HTTPException:
                    raise
                except (EOFError, NotImplementedError, OSError, RuntimeError, zipfile.BadZipFile, zlib.error):
                    rejected_files.append({
                        "filename": filename,
                        "detail": "The ZIP entry is corrupted, encrypted, or uses an unsupported compression method.",
                    })
                    continue

                actual_size += len(content)
                if actual_size > max_upload_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail="The uncompressed ZIP contents exceed the configured upload limit.",
                    )

                member_file = UploadFile(
                    file=io.BytesIO(content),
                    size=len(content),
                    filename=filename,
                )
                try:
                    datasets.append(upload_dataset(member_file))
                except HTTPException as error:
                    rejected_files.append({
                        "filename": filename,
                        "detail": str(error.detail),
                    })
                finally:
                    member_file.file.close()

            return {"datasets": datasets, "rejected_files": rejected_files}
    except HTTPException:
        raise
    except zipfile.BadZipFile as error:
        raise HTTPException(
            status_code=400,
            detail="The uploaded ZIP archive is invalid or corrupted.",
        ) from error
    except OSError as error:
        raise HTTPException(
            status_code=400,
            detail="Could not read the uploaded ZIP archive.",
        ) from error


def upload_dataset(file: UploadFile) -> dict[str, Any]:
    init_db()
    supported_suffixes = (".csv", ".txt")
    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="Supported uploads are CSV, TXT, and ZIP.",
        )

    ensure_data_dirs()
    max_upload_bytes = int(os.environ.get("ML_MAX_UPLOAD_BYTES", str(100 * 1024 * 1024)))
    if file.size is not None and file.size > max_upload_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"Uploaded file exceeds the configured limit of {max_upload_bytes} bytes.",
        )
    if file.filename.lower().endswith(".zip"):
        if file.size is None:
            file.file.seek(0, os.SEEK_END)
            archive_size = file.file.tell()
            file.file.seek(0)
            if archive_size > max_upload_bytes:
                raise HTTPException(
                    status_code=413,
                    detail=f"Uploaded file exceeds the configured limit of {max_upload_bytes} bytes.",
                )
        return _upload_zip_datasets(file, max_upload_bytes)
    if not file.filename.lower().endswith(supported_suffixes):
        raise HTTPException(
            status_code=400,
            detail="Supported uploads are CSV, TXT, and ZIP.",
        )
    if not file.file.read(1):
        raise HTTPException(status_code=422, detail="The uploaded file is empty.")
    file.file.seek(0)
    temp_path = RAW_DATA_DIR / f"upload_{uuid4().hex}.tmp"
    original_name = Path(file.filename.replace("\\", "/")).name
    dest: Path | None = None
    try:
        with temp_path.open("wb") as output:
            shutil.copyfileobj(file.file, output, length=1024 * 1024)
        if temp_path.stat().st_size > max_upload_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Uploaded file exceeds the configured limit of {max_upload_bytes} bytes.",
            )
        scan_result = scan_dataset_file(temp_path, dataset_name=original_name)

        suffix = Path(original_name).suffix or ".csv"
        dest = _unique_uploaded_path(UPLOADED_DATA_DIR, original_name, suffix)

        shutil.copyfile(temp_path, dest)
        dataset = register_dataset_file(dest, original_name, source="uploaded", scan_result=scan_result)
    except Exception:
        if dest is not None:
            dest.unlink(missing_ok=True)
        raise
    finally:
        temp_path.unlink(missing_ok=True)
    return _uploaded_dataset_payload(dataset, scan_result)
