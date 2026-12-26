from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
from fastapi import HTTPException
from sklearn.metrics import brier_score_loss, log_loss

from app.database import SessionLocal, init_db
from app.dataset_understanding import _unit_for
from app.models import DatasetRecord, ExperimentRecord
from app.schemas import FailureForecastTrainRequest
from app.services import (
    MODEL_DIR,
    MODEL_VERSION,
    _binary_target_values,
    _feature_frame,
    _positive_class_probability,
    _prepare_model_input,
    _read_dataset,
    _resolve_model_path,
    _train_pipeline,
    get_dataset_by_id,
)
from app.workflow_scope import LIVE_MONITORING_SCOPE, get_dataset_workflow_scope


class ForecastSuitabilityError(ValueError):
    def __init__(self, requirements: list[str]) -> None:
        self.requirements = requirements
        super().__init__(" ".join(requirements))


def _parse_order_values(
    values: pd.Series,
    horizon_unit: str | None,
) -> tuple[pd.Series, str]:
    text_values = values.astype("string").str.strip()
    compact_dates = text_values.str.fullmatch(r"\d{8}", na=False)
    if compact_dates.all():
        parsed_compact_dates = pd.to_datetime(
            text_values,
            format="%Y%m%d",
            errors="coerce",
            utc=True,
        )
        if parsed_compact_dates.notna().all():
            return parsed_compact_dates, "datetime"

    numeric = pd.to_numeric(values, errors="coerce")
    if numeric.notna().all():
        return numeric.astype(float), "numeric"

    parsed = pd.to_datetime(values, errors="coerce", utc=True)
    if parsed.notna().all():
        return parsed, "datetime"
    raise ForecastSuitabilityError(
        ["The configured time column must contain ordered timestamps or numeric values."]
    )


def _horizon_end(
    times: pd.Series,
    horizon: float,
    horizon_unit: str,
    time_kind: str,
) -> pd.Series:
    if time_kind == "datetime":
        unit_map = {
            "seconds": "s",
            "minutes": "m",
            "hours": "h",
            "days": "d",
        }
        if horizon_unit not in unit_map:
            raise ForecastSuitabilityError(
                ["Cycle horizons require a numeric cycle column."]
            )
        return times + pd.to_timedelta(horizon, unit=unit_map[horizon_unit])
    return times + horizon


def _configuration_fingerprint(
    roles: dict[str, str],
    target_column: str,
    target_mapping: dict[str, Any],
    asset_column: str,
    time_column: str,
) -> str:
    payload = json.dumps(
        {
            "column_roles": roles,
            "target_column": target_column,
            "target_mapping": target_mapping,
            "asset_column": asset_column,
            "time_column": time_column,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _dataset_context(
    dataset_id: int,
    horizon_unit: str | None,
    configuration_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    dataset = get_dataset_by_id(dataset_id)
    if dataset.task_type != "classification" or not dataset.target_column:
        raise ForecastSuitabilityError(
            ["Choose a validated dataset with a confirmed failure-label target."]
        )
    if dataset.validation_status != "validated":
        raise ForecastSuitabilityError(
            ["The dataset must pass dataset validation before future forecasting."]
        )

    configuration = (
        dict(configuration_override)
        if configuration_override is not None
        else json.loads(dataset.configuration_json or "{}")
    )
    roles = configuration.get("column_roles", {})
    target_mapping = configuration.get("target_mapping", {})
    if not configuration.get("mapping_confirmed"):
        raise ForecastSuitabilityError(
            ["Confirm the dataset's automatic column and target mappings first."]
        )
    if not isinstance(roles, dict):
        raise ForecastSuitabilityError(
            ["A confirmed mapping of dataset columns to roles is required."]
        )
    if roles.get(dataset.target_column) != "failure_label":
        raise ForecastSuitabilityError(
            ["The configured target must be explicitly mapped as a failure label."]
        )
    if not (
        isinstance(target_mapping, dict)
        and target_mapping.get("positive") is not None
        and target_mapping.get("negative") is not None
    ):
        raise ForecastSuitabilityError(
            ["Confirm which failure-label value means failure and which means non-failure."]
        )

    asset_columns = [column for column, role in roles.items() if role == "machine_identifier"]
    time_columns = [column for column, role in roles.items() if role == "timestamp"]
    if len(asset_columns) != 1:
        raise ForecastSuitabilityError(
            ["Map exactly one machine identifier to establish independent machine histories."]
        )
    if len(time_columns) != 1:
        raise ForecastSuitabilityError(
            ["Map exactly one timestamp or operating-cycle column for chronological targets."]
        )
    asset_column = asset_columns[0]
    time_column = time_columns[0]
    feature_columns = [
        column
        for column, role in roles.items()
        if role in {"sensor", "operating_condition"}
    ]
    if not feature_columns:
        raise ForecastSuitabilityError(
            ["Map at least one sensor measurement or operating condition as a model input."]
        )

    frame = _read_dataset(Path(dataset.file_path), allow_unlabeled=True)
    required = [dataset.target_column, asset_column, time_column, *feature_columns]
    missing_columns = [column for column in dict.fromkeys(required) if column not in frame.columns]
    if missing_columns:
        raise ForecastSuitabilityError(
            [f"The dataset is missing configured columns: {', '.join(missing_columns)}."]
        )
    if frame.empty:
        raise ForecastSuitabilityError(["The dataset contains no training rows."])
    if frame[asset_column].isna().any():
        raise ForecastSuitabilityError(
            ["Machine identifiers must be present on every row used for training."]
        )
    if frame[dataset.target_column].isna().any():
        raise ForecastSuitabilityError(
            ["Failure labels must be complete; unknown labels cannot be treated as non-failures."]
        )
    try:
        targets = _binary_target_values(frame, dataset.target_column, configuration)
    except HTTPException as error:
        raise ForecastSuitabilityError(
            ["The confirmed failure label must map every row to failure or non-failure."]
        ) from error

    order_values, time_kind = _parse_order_values(frame[time_column], horizon_unit)
    if time_kind == "datetime" and horizon_unit == "cycles":
        raise ForecastSuitabilityError(
            ["Cycle horizons require a numeric operating-cycle column."]
        )
    assets = frame[asset_column].astype("string")
    order = pd.DataFrame(
        {"asset": assets, "time": order_values, "row": np.arange(len(frame))}
    ).sort_values(["asset", "time", "row"], kind="stable")
    if order.duplicated(["asset", "time"]).any():
        raise ForecastSuitabilityError(
            ["Each machine history must have unique timestamps or cycle values."]
        )

    row_indices = order["row"].to_numpy()
    frame = frame.iloc[row_indices].reset_index(drop=True)
    targets = targets.iloc[row_indices].reset_index(drop=True)
    order_values = order_values.iloc[row_indices].reset_index(drop=True)
    assets = assets.iloc[row_indices].reset_index(drop=True)
    features = _feature_frame(frame, dataset.target_column, configuration)
    features = features.loc[:, [column for column in feature_columns if column in features.columns]]
    if not features.columns.tolist():
        raise ForecastSuitabilityError(
            ["No configured sensor or operating-condition columns can be used as model inputs."]
        )

    return {
        "dataset": dataset,
        "frame": frame,
        "features": features,
        "feature_units": {
            column: unit
            for column in features.columns
            if (unit := _unit_for(column)) not in {None, "pressure unit", "power unit"}
        },
        "targets": targets,
        "times": order_values,
        "assets": assets,
        "time_kind": time_kind,
        "asset_column": asset_column,
        "time_column": time_column,
        "target_column": dataset.target_column,
        "target_mapping": target_mapping,
        "roles": roles,
        "configuration_fingerprint": _configuration_fingerprint(
            roles,
            dataset.target_column,
            target_mapping,
            asset_column,
            time_column,
        ),
    }


def _future_targets(
    context: dict[str, Any],
    horizon: float,
    horizon_unit: str,
) -> tuple[pd.Series, pd.Series]:
    times = context["times"]
    assets = context["assets"]
    observed_failure = context["targets"]
    time_kind = context["time_kind"]
    ends = _horizon_end(times, horizon, horizon_unit, time_kind)
    labels = pd.Series(index=times.index, dtype="Int64")
    observed = pd.Series(False, index=times.index)

    for _, group_indices in assets.groupby(assets, sort=False).groups.items():
        indices = list(group_indices)
        group_times = times.iloc[indices]
        group_targets = observed_failure.iloc[indices]
        event_mask = group_targets.eq(1) & ~group_targets.shift(1, fill_value=0).eq(1)
        failure_events = group_times.loc[event_mask]
        final_time = group_times.iloc[-1]

        for index in indices:
            if observed_failure.iloc[index] == 1:
                continue
            end_time = ends.iloc[index]
            next_event = failure_events.searchsorted(times.iloc[index], side="right")
            has_failure = (
                next_event < len(failure_events)
                and failure_events.iloc[next_event] <= end_time
            )
            if has_failure:
                labels.iloc[index] = 1
                observed.iloc[index] = True
            elif final_time >= end_time:
                labels.iloc[index] = 0
                observed.iloc[index] = True

    return labels, observed


def _chronological_splits(
    times: pd.Series,
    target_end: pd.Series,
    observed: pd.Series,
    test_size: float,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    unique_times = pd.Index(times.unique()).sort_values()
    if len(unique_times) < 5:
        raise ForecastSuitabilityError(
            ["At least five distinct time points are required for chronological train, validation and test splits."]
        )
    train_fraction = (1 - test_size) * 0.75
    train_boundary = unique_times[max(0, int(len(unique_times) * train_fraction) - 1)]
    validation_boundary = unique_times[max(0, int(len(unique_times) * (1 - test_size)) - 1)]
    train = observed & (target_end <= train_boundary)
    validation = observed & (times > train_boundary) & (target_end <= validation_boundary)
    test = observed & (times > validation_boundary)
    return train, validation, test


def _split_has_both_classes(targets: pd.Series, mask: pd.Series, minimum: int) -> bool:
    counts = targets.loc[mask].astype(int).value_counts()
    return all(int(counts.get(label, 0)) >= minimum for label in (0, 1))


def _evaluate_probabilities(targets: pd.Series, probabilities: np.ndarray) -> dict[str, float]:
    binary_targets = targets.astype(int)
    return {
        "brier_score": float(brier_score_loss(binary_targets, probabilities)),
        "log_loss": float(log_loss(binary_targets, probabilities, labels=[0, 1])),
    }


def get_future_failure_forecast_readiness(dataset_id: int) -> dict[str, Any]:
    try:
        context = _dataset_context(dataset_id, None)
    except ForecastSuitabilityError as error:
        return {
            "dataset_id": dataset_id,
            "ready": False,
            "supported_horizons": [],
            "missing_information": error.requirements,
        }

    targets = context["targets"]
    transition_count = 0
    for _, group_indices in context["assets"].groupby(context["assets"], sort=False).groups.items():
        labels = targets.iloc[list(group_indices)]
        transition_count += int((labels.eq(1) & ~labels.shift(1, fill_value=0).eq(1)).sum())
    return {
        "dataset_id": dataset_id,
        "ready": True,
        "row_count": int(len(context["frame"])),
        "feature_columns": context["features"].columns.tolist(),
        "target_column": context["target_column"],
        "positive_label": context["target_mapping"]["positive"],
        "negative_label": context["target_mapping"]["negative"],
        "asset_column": context["asset_column"],
        "time_column": context["time_column"],
        "time_kind": context["time_kind"],
        "machine_count": int(context["assets"].nunique()),
        "observed_failure_rows": int(targets.eq(1).sum()),
        "failure_event_count": transition_count,
        "supported_horizons": [],
        "missing_information": [
            "Select a horizon and unit, then train and validate a separate model for it."
        ],
    }


def _horizon_result(
    context: dict[str, Any],
    request: FailureForecastTrainRequest,
    horizon: float,
) -> dict[str, Any]:
    dataset = context["dataset"]
    targets, observed = _future_targets(context, horizon, request.horizon_unit)
    ends = _horizon_end(context["times"], horizon, request.horizon_unit, context["time_kind"])
    train_mask, validation_mask, test_mask = _chronological_splits(
        context["times"],
        ends,
        observed,
        request.test_size,
    )

    if not _split_has_both_classes(targets, train_mask, 4):
        raise ForecastSuitabilityError(
            ["This horizon does not have at least four positive and four negative training examples."]
        )
    if not _split_has_both_classes(targets, validation_mask, 2):
        raise ForecastSuitabilityError(
            ["This horizon lacks two positive and two negative chronological validation examples."]
        )
    if not _split_has_both_classes(targets, test_mask, 2):
        raise ForecastSuitabilityError(
            ["This horizon lacks two positive and two negative chronological test examples."]
        )

    X = context["features"]
    X_train, y_train = X.loc[train_mask], targets.loc[train_mask].astype(int)
    X_validation, y_validation = X.loc[validation_mask], targets.loc[validation_mask].astype(int)
    X_test, y_test = X.loc[test_mask], targets.loc[test_mask].astype(int)
    model = _train_pipeline(
        request.algorithm,
        X_train,
        y_train,
        request.random_state,
    )
    validation_probabilities = _positive_class_probability(model, X_validation)
    test_probabilities = _positive_class_probability(model, X_test)
    validation_quality = _evaluate_probabilities(y_validation, validation_probabilities)
    test_quality = _evaluate_probabilities(y_test, test_probabilities)
    prevalence = float(y_train.mean())
    baseline_validation = _evaluate_probabilities(
        y_validation,
        np.full(len(y_validation), prevalence),
    )
    quality_passed = (
        validation_quality["brier_score"] < baseline_validation["brier_score"]
        and validation_quality["log_loss"] < baseline_validation["log_loss"]
    )
    metrics = {
        "validation": validation_quality,
        "test": test_quality,
        "training_prevalence_baseline_validation": baseline_validation,
        "probability_quality_passed": quality_passed,
        "split_rows": {
            "train": int(train_mask.sum()),
            "validation": int(validation_mask.sum()),
            "test": int(test_mask.sum()),
            "censored_or_event_rows_excluded": int((~observed).sum()),
        },
    }

    status = "rejected"
    reason = None
    model_path: Path | None = None
    if quality_passed:
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        model_path = MODEL_DIR / (
            f"future_failure_{request.algorithm}_{timestamp}_{uuid4().hex[:8]}.joblib"
        )
        joblib.dump(model, model_path)
        status = "completed"
    else:
        reason = (
            "Validation Brier score and log loss did not both outperform the training-prevalence "
            "baseline; this horizon is not enabled for live probability forecasts."
        )

    parameters = {
        "horizon": horizon,
        "horizon_unit": request.horizon_unit,
        "target_definition": "verified failure event strictly after the reading and within the horizon",
        "algorithm": request.algorithm,
        "split_strategy": "chronological per machine; target windows must remain within each split",
        "numeric_time_value_unit": (
            request.horizon_unit if context["time_kind"] == "numeric" else None
        ),
        "test_size": request.test_size,
        "random_state": request.random_state,
        "configuration_fingerprint": context["configuration_fingerprint"],
        "asset_column": context["asset_column"],
        "time_column": context["time_column"],
        "target_column": context["target_column"],
        "target_mapping": context["target_mapping"],
        "feature_units": context["feature_units"],
        "risk_thresholds": request.risk_thresholds.model_dump(),
    }
    db = SessionLocal()
    try:
        experiment = ExperimentRecord(
            dataset_id=dataset.id,
            algorithm=request.algorithm,
            task_type="future_failure_forecast",
            parameters_json=json.dumps(parameters, allow_nan=False),
            preprocessing_json=json.dumps(
                {
                    "pipeline": "median/mode imputation, numeric standardization, one-hot encoding, sigmoid calibration",
                    "features": X.columns.tolist(),
                    "features_exclude_target_time_and_machine_identifier": True,
                }
            ),
            metrics_json=json.dumps(metrics, allow_nan=False),
            feature_columns_json=json.dumps(X.columns.tolist()),
            model_path=str(model_path) if model_path is not None else None,
            model_version=MODEL_VERSION,
            source_fingerprint=dataset.fingerprint,
            decision_threshold=0.5,
            status=status,
        )
        db.add(experiment)
        db.commit()
        db.refresh(experiment)
        experiment_id = experiment.id
    finally:
        db.close()

    return {
        "horizon": horizon,
        "horizon_unit": request.horizon_unit,
        "status": status,
        "reason": reason,
        "experiment_id": experiment_id,
        "algorithm": request.algorithm,
        "metrics": metrics,
        "feature_columns": X.columns.tolist(),
        "validated_prediction_horizon": f"{horizon:g} {request.horizon_unit}",
    }


def train_future_failure_forecasts(
    request: FailureForecastTrainRequest,
    *,
    configuration_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    init_db()
    context = _dataset_context(
        request.dataset_id,
        request.horizon_unit,
        configuration_override,
    )
    results = []
    for horizon in request.horizons:
        try:
            results.append(_horizon_result(context, request, horizon))
        except ForecastSuitabilityError as error:
            results.append(
                {
                    "horizon": horizon,
                    "horizon_unit": request.horizon_unit,
                    "status": "unsupported",
                    "reason": str(error),
                    "experiment_id": None,
                    "algorithm": request.algorithm,
                    "metrics": None,
                    "feature_columns": context["features"].columns.tolist(),
                }
            )
    return {
        "dataset_id": request.dataset_id,
        "dataset_name": context["dataset"].name,
        "target_column": context["target_column"],
        "asset_column": context["asset_column"],
        "time_column": context["time_column"],
        "algorithm": request.algorithm,
        "risk_thresholds": request.risk_thresholds.model_dump(),
        "horizons": results,
        "supported_horizons": [
            {
                "horizon": item["horizon"],
                "unit": item["horizon_unit"],
                "experiment_id": item["experiment_id"],
            }
            for item in results
            if item["status"] == "completed"
        ],
    }


def train_future_failure_from_rul(
    request: FailureForecastTrainRequest,
    *,
    configuration_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    init_db()
    dataset = get_dataset_by_id(request.dataset_id)
    frame = _read_dataset(Path(dataset.file_path), allow_unlabeled=True)
    configuration = (
        dict(configuration_override)
        if configuration_override is not None
        else json.loads(dataset.configuration_json or "{}")
    )
    roles = configuration.get("column_roles", {})
    if not isinstance(roles, dict):
        roles = {}

    for column in frame.columns:
        if str(column) not in roles:
            normalized = re.sub(r"[^a-z0-9]+", "_", str(column).lower()).strip("_")
            if normalized in {"failure_event", "failure", "failed", "fault", "target"}:
                roles[str(column)] = "failure_label"

    failure_column = next(
        (
            column
            for column, role in roles.items()
            if role == "failure_label"
        ),
        None,
    )
    if failure_column is None:
        for column in frame.columns:
            normalized = re.sub(r"[^a-z0-9]+", "_", str(column).lower()).strip("_")
            if normalized in {
                "failure_event",
                "failure",
                "failed",
                "fault",
                "failure_label",
            }:
                values = pd.to_numeric(frame[column], errors="coerce")
                if set(values.dropna().unique()).issubset({0, 1}):
                    failure_column = str(column)
                    roles[failure_column] = "failure_label"
                    break
    if failure_column is None:
        raise ForecastSuitabilityError(
            ["A complete 0/1 failure-event column is required."]
        )

    rul_column = next(
        (
            column
            for column, role in roles.items()
            if role == "rul_target"
        ),
        None,
    )
    if rul_column is None:
        raise ForecastSuitabilityError(
            ["A verified RUL target is required to derive future failure labels."]
        )
    if request.horizon_unit not in {"cycles", "hours"}:
        raise ForecastSuitabilityError(
            ["RUL-derived future failure training supports cycles or hours."]
        )
    rul_unit = configuration.get("rul_unit")
    if rul_unit != request.horizon_unit:
        raise ForecastSuitabilityError(
            [f"The RUL target unit is {rul_unit}; select the same horizon unit."]
        )

    rul_values = pd.to_numeric(frame[rul_column], errors="coerce")
    failure_values = pd.to_numeric(frame[failure_column], errors="coerce")
    if (
        rul_values.isna().any()
        or failure_values.isna().any()
        or not np.isfinite(rul_values.to_numpy(dtype=float)).all()
    ):
        raise ForecastSuitabilityError(
            ["RUL and failure-event values must be complete and finite."]
        )
    if not set(failure_values.unique()).issubset({0, 1}):
        raise ForecastSuitabilityError(
            ["The failure event must contain only verified 0/1 values."]
        )

    asset_column = next(
        (
            column
            for column, role in roles.items()
            if role == "machine_identifier"
        ),
        None,
    )
    time_column = next(
        (
            column
            for column, role in roles.items()
            if role == "timestamp"
        ),
        None,
    )
    if asset_column is None:
        raise ForecastSuitabilityError(
            ["A machine identifier is required to derive grouped future failure labels."]
        )
    if time_column is None:
        for column in frame.columns:
            normalized = re.sub(r"[^a-z0-9]+", "_", str(column).lower()).strip("_")
            if normalized in {"cycle", "cycle_id", "cycle_index", "operating_cycle", "time_in_cycles"}:
                time_column = str(column)
                roles[time_column] = "timestamp"
                break
    if time_column is None:
        raise ForecastSuitabilityError(
            ["A timestamp or cycle column is required to derive future failure labels."]
        )

    numeric_time = pd.to_numeric(frame[time_column], errors="coerce")
    if numeric_time.notna().all():
        order_values = numeric_time.astype(float)
        time_kind = "numeric"
    else:
        parsed = pd.to_datetime(frame[time_column], errors="coerce", utc=True)
        if parsed.isna().any():
            raise ForecastSuitabilityError(
                ["The time/cycle column must contain ordered numeric or timestamp values."]
            )
        order_values = parsed
        time_kind = "datetime"

    assets = frame[asset_column].astype("string")
    ordered = frame.assign(_asset=assets, _time=order_values)
    ordered = ordered.sort_values(
        ["_asset", "_time"],
        kind="stable",
    ).reset_index(drop=True)
    frame = ordered.drop(columns=["_asset", "_time"])
    assets = frame[asset_column].astype("string")
    rul_values = pd.to_numeric(frame[rul_column], errors="coerce")
    failure_values = pd.to_numeric(frame[failure_column], errors="coerce")
    time_values = (
        pd.to_numeric(frame[time_column], errors="coerce")
        if time_kind == "numeric"
        else pd.to_datetime(frame[time_column], errors="coerce", utc=True)
    )

    target_mapping = {
        "positive": "1",
        "negative": "0",
    }
    configuration["column_roles"] = roles
    configuration["target_mapping"] = target_mapping
    configuration["rul_unit"] = rul_unit
    configuration["mapping_confirmed"] = True
    db = SessionLocal()
    try:
        dataset_record = db.query(DatasetRecord).filter(DatasetRecord.id == request.dataset_id).first()
        if dataset_record is not None and configuration_override is None:
            dataset_record.configuration_json = json.dumps(configuration, allow_nan=False)
            dataset_record.target_column = failure_column
            dataset_record.task_type = "rul_candidate"
            db.commit()
    finally:
        db.close()

    for _, indices in assets.groupby(assets, sort=False).groups.items():
        asset_indices = list(indices)
        failure_at_end = (
            failure_values.iloc[asset_indices].max() == 1
            and rul_values.iloc[asset_indices].iloc[-1] == 0
        )
        if not failure_at_end:
            raise ForecastSuitabilityError(
                ["Each asset must have a verified failure event where RUL reaches zero."]
            )

    feature_frame = _feature_frame(frame, failure_column, configuration)
    if feature_frame.empty:
        raise ForecastSuitabilityError(
            ["No sensor or operating-condition features remain after mapping."]
        )

    context = {
        "dataset": dataset,
        "frame": frame,
        "features": feature_frame,
        "feature_units": {
            column: unit
            for column in feature_frame.columns
            if (unit := _unit_for(column)) is not None
        },
        "times": time_values,
        "assets": assets,
        "time_kind": time_kind,
        "asset_column": asset_column,
        "time_column": time_column,
        "target_column": failure_column,
        "target_mapping": target_mapping,
        "configuration_fingerprint": _configuration_fingerprint(
            roles,
            failure_column,
            target_mapping,
            asset_column,
            time_column,
        ),
    }

    asset_ids = assets.unique().tolist()
    if len(asset_ids) < 10:
        raise ForecastSuitabilityError(
            ["At least 10 complete asset histories are required."]
        )
    randomizer = np.random.RandomState(request.random_state)
    shuffled = asset_ids.copy()
    randomizer.shuffle(shuffled)
    train_end = int(len(shuffled) * 0.7)
    validation_end = int(len(shuffled) * 0.85)
    train_assets = set(shuffled[:train_end])
    validation_assets = set(shuffled[train_end:validation_end])
    test_assets = set(shuffled[validation_end:])
    masks = {
        "train": assets.isin(train_assets),
        "validation": assets.isin(validation_assets),
        "test": assets.isin(test_assets),
    }

    results = []
    for horizon in request.horizons:
        targets = (rul_values <= float(horizon)).astype(int)
        split_metrics = {}
        for split_name, mask in masks.items():
            counts = targets.loc[mask].value_counts()
            if all(int(counts.get(label, 0)) >= 2 for label in (0, 1)):
                split_metrics[split_name] = {
                    "rows": int(mask.sum()),
                    "positive": int(counts.get(1, 0)),
                    "negative": int(counts.get(0, 0)),
                }
            else:
                split_metrics[split_name] = {
                    "rows": int(mask.sum()),
                    "positive": int(counts.get(1, 0)),
                    "negative": int(counts.get(0, 0)),
                }
        if any(
            item["positive"] < 2 or item["negative"] < 2
            for item in split_metrics.values()
        ):
            results.append({
                "horizon": horizon,
                "horizon_unit": request.horizon_unit,
                "status": "unsupported",
                "reason": "The grouped asset split lacks both classes in every holdout.",
                "experiment_id": None,
                "algorithm": request.algorithm,
                "metrics": None,
                "feature_columns": feature_frame.columns.tolist(),
            })
            continue

        X_train = feature_frame.loc[masks["train"]]
        y_train = targets.loc[masks["train"]]
        X_validation = feature_frame.loc[masks["validation"]]
        y_validation = targets.loc[masks["validation"]]
        X_test = feature_frame.loc[masks["test"]]
        y_test = targets.loc[masks["test"]]
        model = _train_pipeline(
            request.algorithm,
            X_train,
            y_train,
            request.random_state,
        )
        validation_probabilities = _positive_class_probability(model, X_validation)
        test_probabilities = _positive_class_probability(model, X_test)
        validation_quality = _evaluate_probabilities(
            y_validation,
            validation_probabilities,
        )
        test_quality = _evaluate_probabilities(y_test, test_probabilities)
        prevalence = float(y_train.mean())
        baseline_validation = _evaluate_probabilities(
            y_validation,
            np.full(len(y_validation), prevalence),
        )
        quality_passed = (
            validation_quality["brier_score"] < baseline_validation["brier_score"]
            and validation_quality["log_loss"] < baseline_validation["log_loss"]
        )

        model_path = None
        status = "rejected"
        reason = None
        if quality_passed:
            MODEL_DIR.mkdir(parents=True, exist_ok=True)
            timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
            model_path = MODEL_DIR / (
                f"future_failure_{request.algorithm}_{timestamp}_{uuid4().hex[:8]}.joblib"
            )
            joblib.dump(model, model_path)
            status = "completed"
        else:
            reason = (
                "Validation Brier score and log loss did not both outperform "
                "the training-prevalence baseline."
            )

        metrics = {
            "validation": validation_quality,
            "test": test_quality,
            "training_prevalence_baseline_validation": baseline_validation,
            "probability_quality_passed": quality_passed,
            "split_assets": {
                "train": int(len(train_assets)),
                "validation": int(len(validation_assets)),
                "test": int(len(test_assets)),
            },
            "split_rows": split_metrics,
        }
        parameters = {
            "horizon": horizon,
            "horizon_unit": request.horizon_unit,
            "target_definition": (
                "RUL target <= horizon, verified by failure event at RUL zero"
            ),
            "rul_target_column": rul_column,
            "target_column": failure_column,
            "algorithm": request.algorithm,
            "split_strategy": "grouped asset holdout; chronological within each asset",
            "asset_column": context["asset_column"],
            "time_column": context["time_column"],
            "target_mapping": context["target_mapping"],
            "feature_units": context["feature_units"],
            "risk_thresholds": request.risk_thresholds.model_dump(),
            "configuration_fingerprint": context["configuration_fingerprint"],
        }
        db = SessionLocal()
        try:
            experiment = ExperimentRecord(
                dataset_id=context["dataset"].id,
                algorithm=request.algorithm,
                task_type="future_failure_forecast",
                parameters_json=json.dumps(parameters, allow_nan=False),
                preprocessing_json=json.dumps({
                    "pipeline": "median/mode imputation, numeric standardization, one-hot encoding, sigmoid calibration",
                    "features": feature_frame.columns.tolist(),
                    "target_source": "rul_target",
                }),
                metrics_json=json.dumps(metrics, allow_nan=False),
                feature_columns_json=json.dumps(feature_frame.columns.tolist()),
                model_path=str(model_path) if model_path is not None else None,
                model_version=MODEL_VERSION,
                source_fingerprint=context["dataset"].fingerprint,
                decision_threshold=0.5,
                status=status,
            )
            db.add(experiment)
            db.commit()
            db.refresh(experiment)
            experiment_id = experiment.id
        finally:
            db.close()

        results.append({
            "horizon": horizon,
            "horizon_unit": request.horizon_unit,
            "status": status,
            "reason": reason,
            "experiment_id": experiment_id,
            "algorithm": request.algorithm,
            "metrics": metrics,
            "feature_columns": feature_frame.columns.tolist(),
        })

    return {
        "dataset_id": context["dataset"].id,
        "dataset_name": context["dataset"].name,
        "target_column": failure_column,
        "asset_column": context["asset_column"],
        "time_column": context["time_column"],
        "algorithm": request.algorithm,
        "risk_thresholds": request.risk_thresholds.model_dump(),
        "horizons": results,
        "supported_horizons": [
            {
                "horizon": item["horizon"],
                "unit": item["horizon_unit"],
                "experiment_id": item["experiment_id"],
            }
            for item in results
            if item["status"] == "completed"
        ],
    }


def load_live_forecast_candidate(experiment_id: int) -> tuple[dict[str, Any] | None, str]:
    db = SessionLocal()
    try:
        experiment = (
            db.query(ExperimentRecord)
            .filter(ExperimentRecord.id == experiment_id)
            .first()
        )
        if experiment is None or experiment.task_type != "future_failure_forecast":
            return None, "The selected experiment is not a future failure forecast model."
        if experiment.status != "completed":
            return None, "The future forecast model did not pass validation."
        dataset = db.query(DatasetRecord).filter(DatasetRecord.id == experiment.dataset_id).first()
        if dataset is None or dataset.source == "archived" or not Path(dataset.file_path).is_file():
            return None, "The validated training dataset is unavailable."
        if experiment.source_fingerprint and dataset.fingerprint != experiment.source_fingerprint:
            return None, "The dataset changed after the horizon model was trained."
        parameters = json.loads(experiment.parameters_json or "{}")
        configuration = json.loads(dataset.configuration_json or "{}")
        roles = configuration.get("column_roles", {})
        target_mapping = configuration.get("target_mapping", {})
        asset_column = parameters.get("asset_column")
        time_column = parameters.get("time_column")
        target_column = parameters.get("target_column")
        if (
            not configuration.get("mapping_confirmed")
            or not isinstance(roles, dict)
            or roles.get(target_column) != "failure_label"
            or not asset_column
            or not time_column
        ):
            return None, "The training dataset no longer has its verified machine/time mappings."
        current_fingerprint = _configuration_fingerprint(
            roles,
            target_column,
            target_mapping,
            asset_column,
            time_column,
        )
        if current_fingerprint != parameters.get("configuration_fingerprint"):
            return None, "Dataset mappings changed after the horizon model was trained."
        try:
            model_path = _resolve_model_path(experiment.model_path)
        except HTTPException:
            return None, "The validated future forecast model artifact is unavailable."
        try:
            feature_columns = json.loads(experiment.feature_columns_json or "[]")
            feature_units = parameters.get("feature_units", {})
            thresholds = parameters["risk_thresholds"]
            horizon = float(parameters["horizon"])
            horizon_unit = parameters["horizon_unit"]
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            return None, "The future forecast model metadata is invalid."
        if (
            not feature_columns
            or not isinstance(feature_units, dict)
            or any(roles.get(column) not in {"sensor", "operating_condition"} for column in feature_columns)
            or not np.isfinite(horizon)
            or horizon <= 0
            or horizon_unit not in {"seconds", "minutes", "hours", "days", "cycles"}
        ):
            return None, "The future forecast horizon metadata is invalid."
        try:
            ordered_thresholds = [
                float(thresholds[key])
                for key in ("low_max", "moderate_max", "elevated_max", "high_max")
            ]
        except (KeyError, TypeError, ValueError):
            return None, "The future forecast risk thresholds are invalid."
        if (
            any(not np.isfinite(value) or value < 0 or value > 1 for value in ordered_thresholds)
            or any(left >= right for left, right in zip(ordered_thresholds, ordered_thresholds[1:]))
        ):
            return None, "The future forecast risk thresholds are invalid."
        return (
            {
                "experiment_id": experiment.id,
                "dataset_id": dataset.id,
                "algorithm": experiment.algorithm,
                "model_version": experiment.model_version or MODEL_VERSION,
                "feature_columns": feature_columns,
                "feature_units": feature_units,
                "model_path": model_path,
                "horizon": horizon,
                "horizon_unit": horizon_unit,
                "risk_thresholds": thresholds,
                "time_column": time_column,
                "asset_column": asset_column,
                "target_column": parameters.get("target_column"),
                "configuration_fingerprint": current_fingerprint,
                "demo_only": (
                    configuration.get("simulator_training", {}).get(
                        "demo_only",
                        dataset.source == "synthetic",
                    )
                    if isinstance(configuration.get("simulator_training"), dict)
                    else dataset.source == "synthetic"
                ),
            },
            "",
        )
    finally:
        db.close()


def load_live_forecast_candidates() -> tuple[list[dict[str, Any]], str]:
    db = SessionLocal()
    try:
        experiments = (
            db.query(ExperimentRecord)
            .join(DatasetRecord, ExperimentRecord.dataset_id == DatasetRecord.id)
            .filter(
                DatasetRecord.source != "archived",
                ExperimentRecord.task_type == "future_failure_forecast",
                ExperimentRecord.status == "completed",
            )
            .order_by(ExperimentRecord.created_at.desc(), ExperimentRecord.id.desc())
            .all()
        )
        live_experiments = []
        for experiment in experiments:
            dataset = experiment.dataset
            if dataset is None:
                continue
            try:
                configuration = json.loads(dataset.configuration_json or "{}")
            except json.JSONDecodeError:
                continue
            if get_dataset_workflow_scope(configuration, dataset.source) == LIVE_MONITORING_SCOPE:
                live_experiments.append(experiment)

        selected_dataset_id = live_experiments[0].dataset_id if live_experiments else None
        experiment_ids: list[int] = []
        seen_horizons: set[tuple[float, str]] = set()
        for experiment in live_experiments:
            if experiment.dataset_id != selected_dataset_id:
                continue
            try:
                parameters = json.loads(experiment.parameters_json or "{}")
                key = (
                    float(parameters["horizon"]),
                    str(parameters["horizon_unit"]),
                )
            except (KeyError, TypeError, ValueError, json.JSONDecodeError):
                continue
            if key not in seen_horizons:
                seen_horizons.add(key)
                experiment_ids.append(experiment.id)
    finally:
        db.close()

    candidates = []
    reasons = []
    for experiment_id in experiment_ids:
        candidate, reason = load_live_forecast_candidate(experiment_id)
        if candidate is not None:
            candidates.append(candidate)
        elif reason:
            reasons.append(reason)
    reason = "" if candidates else (
        reasons[0] if reasons else "No validated future forecast models are available."
    )
    return candidates, reason


def predict_latest_future_failure(
    dataset_id: int,
    *,
    horizon: float = 1.0,
    horizon_unit: str = "cycles",
) -> dict[str, Any]:
    db = SessionLocal()
    try:
        experiment = (
            db.query(ExperimentRecord)
            .filter(
                ExperimentRecord.dataset_id == dataset_id,
                ExperimentRecord.task_type == "future_failure_forecast",
                ExperimentRecord.status == "completed",
            )
            .order_by(ExperimentRecord.created_at.desc(), ExperimentRecord.id.desc())
            .first()
        )
        if experiment is None:
            raise HTTPException(
                status_code=404,
                detail="No completed future failure forecast model is available for this dataset.",
            )
        experiment_id = experiment.id
    finally:
        db.close()

    candidate, reason = load_live_forecast_candidate(experiment_id)
    if candidate is None:
        raise HTTPException(status_code=409, detail=reason)
    if (
        float(candidate["horizon"]) != float(horizon)
        or candidate["horizon_unit"] != horizon_unit
    ):
        raise HTTPException(
            status_code=409,
            detail="The completed model does not match the requested horizon.",
        )

    dataset = get_dataset_by_id(dataset_id)
    frame = _read_dataset(Path(dataset.file_path), allow_unlabeled=True)
    configuration = json.loads(dataset.configuration_json or "{}")
    roles = configuration.get("column_roles", {})
    asset_column = candidate["asset_column"]
    time_column = candidate["time_column"]
    target_column = candidate["target_column"]
    if not all(column in frame.columns for column in (asset_column, time_column, target_column)):
        raise HTTPException(
            status_code=409,
            detail="The dataset no longer contains the trained asset, time, and target columns.",
        )

    target_values = pd.to_numeric(frame[target_column], errors="coerce")
    if target_values.isna().any():
        raise HTTPException(
            status_code=409,
            detail="The failure-event target contains missing values.",
        )
    latest_non_failure = frame.loc[target_values.eq(0)].copy()
    if latest_non_failure.empty:
        raise HTTPException(
            status_code=409,
            detail="No non-failure observation is available for a future-risk prediction.",
        )
    numeric_time = pd.to_numeric(latest_non_failure[time_column], errors="coerce")
    if numeric_time.notna().all():
        order_values = numeric_time
    else:
        parsed = pd.to_datetime(latest_non_failure[time_column], errors="coerce", utc=True)
        if parsed.isna().any():
            raise HTTPException(
                status_code=409,
                detail="The time/cycle column cannot be used for latest-row selection.",
            )
        order_values = parsed
    latest = (
        latest_non_failure.assign(_prediction_order=order_values)
        .sort_values("_prediction_order", kind="stable")
        .groupby(asset_column, sort=False)
        .tail(1)
    )
    feature_columns = candidate["feature_columns"]
    missing = [column for column in feature_columns if column not in latest.columns]
    if missing:
        raise HTTPException(
            status_code=409,
            detail=f"The dataset is missing trained feature columns: {missing}",
        )

    model = joblib.load(_resolve_model_path(candidate["model_path"]))
    features = latest.loc[:, feature_columns]
    prepared = _prepare_model_input(model, features, feature_columns)
    probabilities = _positive_class_probability(model, prepared)
    if len(probabilities) != len(latest) or not np.isfinite(probabilities).all():
        raise HTTPException(
            status_code=500,
            detail="The future failure model returned invalid probabilities.",
        )

    predictions = []
    for (_, row), probability in zip(latest.iterrows(), probabilities):
        predictions.append({
            "asset_id": str(row[asset_column]),
            "current_time": (
                row[time_column].item()
                if isinstance(row[time_column], np.generic)
                else row[time_column].isoformat()
                if isinstance(row[time_column], pd.Timestamp)
                else row[time_column]
            ),
            "probability": float(probability),
        })
    predictions.sort(key=lambda item: item["probability"], reverse=True)
    probability_values = np.asarray(
        [item["probability"] for item in predictions],
        dtype=float,
    )
    return {
        "dataset_id": dataset.id,
        "experiment_id": experiment_id,
        "algorithm": candidate["algorithm"],
        "horizon": float(candidate["horizon"]),
        "horizon_unit": candidate["horizon_unit"],
        "median_probability": float(np.median(probability_values)),
        "average_probability": float(np.mean(probability_values)),
        "minimum_probability": float(np.min(probability_values)),
        "maximum_probability": float(np.max(probability_values)),
        "prediction_count": len(predictions),
        "predictions": predictions,
        "formula": "P(Failure) = 1 / (1 + e^(-z))",
        "advisory": True,
    }
