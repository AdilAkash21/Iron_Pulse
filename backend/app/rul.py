from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from app.core.config import MODEL_DIR
from app.database import SessionLocal, init_db
from app.models import DatasetRecord, ExperimentRecord

RUL_UNAVAILABLE_MESSAGE = "RUL unavailable: no validated model is available for this dataset."
MIN_RUL_ASSETS = 5
RUL_UNITS = {"seconds", "minutes", "hours", "days", "cycles"}


class RULProvider(Protocol):
    def estimate(self, asset_history: Any) -> dict[str, Any]:
        """Return a validated remaining-useful-life estimate with units and an interval."""


def build_rul_target(
    frame: pd.DataFrame,
    asset_column: str,
    time_column: str,
    target_column: str | None,
    failure_time_column: str | None,
    target_unit: str,
    derive_from_run_to_failure: bool = False,
) -> pd.Series:
    if asset_column not in frame or time_column not in frame:
        raise ValueError("Selected asset and time columns must exist in the dataset.")
    if asset_column == time_column:
        raise ValueError("Asset and time columns must be different.")
    if target_unit not in RUL_UNITS:
        raise ValueError(f"Unsupported RUL unit: {target_unit}.")

    assets = frame[asset_column]
    if assets.isna().any() or assets.nunique() < MIN_RUL_ASSETS:
        raise ValueError(f"RUL training requires at least {MIN_RUL_ASSETS} complete asset histories.")

    time_values = pd.to_numeric(frame[time_column], errors="coerce")
    if time_values.notna().all():
        ordered_values = time_values.astype(float)
        time_kind = "numeric"
    else:
        parsed_times = pd.to_datetime(frame[time_column], errors="coerce", utc=True)
        if parsed_times.isna().any():
            raise ValueError("The selected time column must contain ordered numeric values or valid timestamps.")
        ordered_values = parsed_times
        time_kind = "datetime"

    for _, indices in frame.groupby(asset_column, sort=False).groups.items():
        values = ordered_values.loc[indices]
        if not values.is_monotonic_increasing or values.duplicated().any():
            raise ValueError("Each asset's time values must be strictly increasing in file order.")

    if derive_from_run_to_failure:
        if target_column or failure_time_column:
            raise ValueError("Run-to-failure derivation cannot be combined with another RUL target source.")
        if time_kind != "numeric" or target_unit != "cycles":
            raise ValueError("Run-to-failure endpoint derivation requires numeric cycle values and target_unit 'cycles'.")
        if (ordered_values < 0).any():
            raise ValueError("Cycle values must be non-negative.")
        endpoint_by_asset = ordered_values.groupby(assets, sort=False).transform("max")
        target = endpoint_by_asset - ordered_values
    elif target_column:
        if target_column not in frame or target_column in {asset_column, time_column}:
            raise ValueError("The selected RUL target column is invalid.")
        target = pd.to_numeric(frame[target_column], errors="coerce")
    else:
        if not failure_time_column or failure_time_column not in frame:
            raise ValueError("A failure-time column is required when no direct RUL target is selected.")
        if failure_time_column in {asset_column, time_column}:
            raise ValueError("The failure-time column must be different from asset and time columns.")
        failure_values = pd.to_numeric(frame[failure_time_column], errors="coerce")
        if time_kind == "numeric" and failure_values.notna().any():
            if target_unit != "cycles":
                raise ValueError("Numeric event times can derive RUL only when target_unit is 'cycles'.")
            failure_by_asset = failure_values.groupby(assets, sort=False).max()
            target = failure_by_asset.reindex(assets).reset_index(drop=True) - time_values.reset_index(drop=True)
        else:
            if target_unit == "cycles":
                raise ValueError("Cycle-based RUL derivation requires numeric time and failure-time columns.")
            time_stamps = pd.to_datetime(frame[time_column], errors="coerce", utc=True)
            failure_stamps = pd.to_datetime(frame[failure_time_column], errors="coerce", utc=True)
            if time_stamps.isna().any():
                raise ValueError("The selected time column must contain valid timestamps.")
            failure_by_asset = failure_stamps.groupby(assets, sort=False).max()
            failure_by_row = failure_by_asset.reindex(assets).reset_index(drop=True)
            seconds_per_unit = {
                "seconds": 1,
                "minutes": 60,
                "hours": 3600,
                "days": 86400,
            }[target_unit]
            target = (failure_by_row - time_stamps.reset_index(drop=True)).dt.total_seconds() / seconds_per_unit

    target = pd.Series(target, index=frame.index, dtype=float)
    if target.isna().any() or not np.isfinite(target.to_numpy()).all() or (target < 0).any():
        raise ValueError("RUL target values must be complete, finite, and non-negative.")
    if target.nunique() < 2:
        raise ValueError("RUL target must vary across the dataset.")
    return target


def train_rul_regressor(
    features: pd.DataFrame,
    target: pd.Series,
    groups: pd.Series,
    algorithm: str,
    test_size: float,
    random_state: int,
) -> tuple[Pipeline, dict[str, Any], dict[str, list[int]]]:
    if groups.nunique() < MIN_RUL_ASSETS:
        raise ValueError(f"RUL training requires at least {MIN_RUL_ASSETS} complete asset histories.")
    if features.empty or len(features.columns) == 0:
        raise ValueError("RUL training requires at least one sensor feature.")

    split = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_validation_indices, test_indices = next(split.split(features, target, groups))
    validation_split = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=random_state + 1)
    train_relative, validation_relative = next(
        validation_split.split(
            features.iloc[train_validation_indices],
            target.iloc[train_validation_indices],
            groups.iloc[train_validation_indices],
        )
    )
    train_indices = train_validation_indices[train_relative]
    validation_indices = train_validation_indices[validation_relative]

    numeric_features = features.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = features.select_dtypes(exclude=["number"]).columns.tolist()
    transformers: list[tuple[str, Pipeline, list[str]]] = []
    if numeric_features:
        transformers.append(
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median"))]), numeric_features)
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

    models = {
        "random_forest_regressor": RandomForestRegressor(
            n_estimators=200, min_samples_leaf=2, random_state=random_state, n_jobs=-1
        ),
        "extra_trees_regressor": ExtraTreesRegressor(
            n_estimators=200, min_samples_leaf=2, random_state=random_state, n_jobs=-1
        ),
        "gradient_boosting_regressor": GradientBoostingRegressor(
            n_estimators=150, learning_rate=0.05, random_state=random_state
        ),
    }
    if algorithm not in models:
        raise ValueError(f"Unsupported RUL algorithm: {algorithm}.")

    model = Pipeline(
        [
            ("preprocessor", ColumnTransformer(transformers=transformers, remainder="drop")),
            ("model", models[algorithm]),
        ]
    )
    model.fit(features.iloc[train_indices], target.iloc[train_indices])

    validation_predictions = np.maximum(0, model.predict(features.iloc[validation_indices]))
    test_predictions = np.maximum(0, model.predict(features.iloc[test_indices]))
    y_validation = target.iloc[validation_indices].to_numpy(dtype=float)
    y_test = target.iloc[test_indices].to_numpy(dtype=float)
    baseline_value = float(target.iloc[train_indices].median())
    baseline_test_predictions = np.full(len(test_indices), baseline_value, dtype=float)
    test_mae = float(mean_absolute_error(y_test, test_predictions))
    baseline_test_mae = float(mean_absolute_error(y_test, baseline_test_predictions))
    validation_mae = float(mean_absolute_error(y_validation, validation_predictions))
    test_asset_count = int(groups.iloc[test_indices].nunique())
    metrics = {
        "validation_mae": validation_mae,
        "test_mae": test_mae,
        "test_rmse": float(np.sqrt(mean_squared_error(y_test, test_predictions))),
        "test_r2": float(r2_score(y_test, test_predictions)) if len(y_test) > 1 else None,
        "baseline_test_mae": baseline_test_mae,
        "test_rows": int(len(test_indices)),
        "test_asset_count": test_asset_count,
        "quality_gate_passed": bool(test_asset_count >= 2 and test_mae < baseline_test_mae),
    }
    indices = {
        "train": train_indices.tolist(),
        "validation": validation_indices.tolist(),
        "test": test_indices.tolist(),
    }
    return model, metrics, indices


def get_rul_status(dataset_id: int | None = None) -> dict[str, Any]:
    init_db()
    if dataset_id is None:
        return {
            "status": "not_available",
            "available": False,
            "dataset_id": None,
            "estimate": None,
            "message": RUL_UNAVAILABLE_MESSAGE,
            "reason": "Select an RUL dataset, configure its asset/time/target columns, then train and evaluate a model.",
            "advisory": True,
        }

    db = SessionLocal()
    try:
        dataset = db.query(DatasetRecord).filter(DatasetRecord.id == dataset_id).first()
        if dataset is None or dataset.source == "archived":
            reason = (
                "The dataset was removed; its training history is archived."
                if dataset is not None
                else "The selected dataset was not found."
            )
            return {
                "status": "not_available",
                "available": False,
                "dataset_id": dataset_id,
                "estimate": None,
                "message": RUL_UNAVAILABLE_MESSAGE,
                "reason": reason,
                "advisory": True,
            }
        experiments = (
            db.query(ExperimentRecord)
            .filter(
                ExperimentRecord.dataset_id == dataset_id,
                ExperimentRecord.task_type == "rul_regression",
            )
            .order_by(ExperimentRecord.created_at.desc())
            .all()
        )
        experiment = experiments[0] if experiments else None
        if experiment is None:
            return {
                "status": "not_available",
                "available": False,
                "dataset_id": dataset_id,
                "estimate": None,
                "message": RUL_UNAVAILABLE_MESSAGE,
                "reason": "Configure the asset, time, and target columns, then train and evaluate a regression model.",
                "advisory": True,
            }

        metrics = json.loads(experiment.metrics_json or "{}")
        preprocessing = json.loads(experiment.preprocessing_json or "{}")
        rul_schema = preprocessing.get("rul_schema", {})
        feature_columns = json.loads(experiment.feature_columns_json or "[]")
        artifact_path = Path(experiment.model_path or "")
        if not artifact_path.is_file():
            artifact_path = MODEL_DIR / artifact_path.name
        same_data = not experiment.source_fingerprint or experiment.source_fingerprint == dataset.fingerprint
        available = (
            experiment.status == "completed"
            and bool(metrics.get("quality_gate_passed"))
            and same_data
            and artifact_path.is_file()
        )
        if available:
            reason = (
                "The model passed held-out asset validation, but validation labels are not a current-machine "
                "estimate. A current estimate requires live degradation history or partial-history sensor data."
            )
        elif not same_data:
            reason = "The dataset changed after this model was trained. Train and validate it again."
        elif not artifact_path.is_file():
            reason = "The trained model artifact is missing. Train the model again."
        else:
            reason = "Held-out asset validation did not pass the baseline quality gate; no estimate is enabled."

        return {
            "status": "available" if available else "not_available",
            "available": available,
            "dataset_id": dataset_id,
            "experiment_id": experiment.id,
            "estimate": None,
            "message": "RUL model validated on held-out assets." if available else RUL_UNAVAILABLE_MESSAGE,
            "reason": reason,
            "metrics": metrics,
            "algorithm": experiment.algorithm,
            "asset_column": rul_schema.get("asset_column"),
            "time_column": rul_schema.get("time_column"),
            "target_unit": rul_schema.get("target_unit", "hours"),
            "feature_columns": feature_columns,
            "advisory": True,
        }
    finally:
        db.close()
