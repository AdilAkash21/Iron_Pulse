import asyncio
import json
import logging
import math
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Request

from app.database import SessionLocal
from app.failure_forecasting import load_live_forecast_candidates
from app.models import DatasetRecord, ExperimentRecord
from app.services import (
    MODEL_VERSION,
    PREDICTION_RISK_THRESHOLD,
    _is_leakage_prone,
    _positive_class_probability,
    _prepare_model_input,
    _resolve_model_path,
)
from app.simulator import AI4I_FEATURE_NAMES, TelemetryMessage
from app.workflow_scope import LIVE_MONITORING_SCOPE, get_dataset_workflow_scope

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelCandidate:
    experiment_id: int
    dataset_id: int
    algorithm: str
    model_version: str
    feature_columns: tuple[str, ...]
    model_path: Path
    decision_threshold: float


@dataclass(frozen=True)
class FutureForecastCandidate:
    experiment_id: int
    dataset_id: int
    algorithm: str
    model_version: str
    feature_columns: tuple[str, ...]
    model_path: Path
    horizon: float
    horizon_unit: str
    risk_thresholds: dict[str, float]
    feature_units: dict[str, str] = field(default_factory=dict)
    demo_only: bool = False


@dataclass(frozen=True)
class RULModelCandidate:
    experiment_id: int
    dataset_id: int
    model_version: str
    feature_columns: tuple[str, ...]
    model_path: Path
    target_unit: str
    feature_units: dict[str, str] = field(default_factory=dict)


class DatabaseModelCatalog:
    def find_compatible(self) -> tuple[ModelCandidate | None, str]:
        db = SessionLocal()
        reasons: list[str] = []
        try:
            experiments = (
                db.query(ExperimentRecord)
                .join(DatasetRecord, ExperimentRecord.dataset_id == DatasetRecord.id)
                .filter(
                    DatasetRecord.source != "archived",
                    ExperimentRecord.task_type == "classification",
                )
                .order_by(ExperimentRecord.created_at.desc(), ExperimentRecord.id.desc())
                .all()
            )
            for experiment in experiments:
                if experiment.status != "completed":
                    continue
                if _is_leakage_prone(experiment):
                    reasons.append("a matching experiment uses target-leaking features")
                    continue
                try:
                    feature_columns = tuple(
                        json.loads(experiment.feature_columns_json or "[]")
                    )
                    dataset_configuration = json.loads(
                        experiment.dataset.configuration_json or "{}"
                    )
                except (TypeError, json.JSONDecodeError):
                    reasons.append("an experiment has an invalid feature schema")
                    continue
                if feature_columns != AI4I_FEATURE_NAMES:
                    continue

                dataset = experiment.dataset
                if (
                    dataset is None
                    or get_dataset_workflow_scope(
                        dataset_configuration,
                        dataset.source,
                    ) != LIVE_MONITORING_SCOPE
                ):
                    continue
                simulator_training = (
                    dataset_configuration.get("simulator_training")
                    if isinstance(dataset_configuration, dict)
                    else None
                )
                simulator_target = (
                    dataset is not None
                    and dataset.source == "synthetic"
                    and dataset.target_column == "Failure_Label"
                    and isinstance(simulator_training, dict)
                    and simulator_training.get("failure_label_source")
                    == "built-in simulator failure scenario"
                )
                if dataset is None or (
                    dataset.target_column != "Machine failure" and not simulator_target
                ):
                    reasons.append("the AI4I feature model does not use the expected target")
                    continue
                if dataset.task_type != "classification" or dataset.validation_status != "validated":
                    reasons.append("the matching dataset has not passed classification validation")
                    continue
                dataset_path = Path(dataset.file_path)
                if not dataset_path.is_file():
                    reasons.append("the dataset required to verify the model is unavailable")
                    continue
                if (
                    experiment.source_fingerprint
                    and dataset.fingerprint
                    and experiment.source_fingerprint != dataset.fingerprint
                ):
                    reasons.append("the training dataset fingerprint has changed")
                    continue
                try:
                    model_path = _resolve_model_path(experiment.model_path)
                except HTTPException as error:
                    reasons.append(f"the model artifact is unavailable ({type(error).__name__})")
                    continue

                return (
                    ModelCandidate(
                        experiment_id=experiment.id,
                        dataset_id=dataset.id,
                        algorithm=experiment.algorithm,
                        model_version=experiment.model_version or MODEL_VERSION,
                        feature_columns=feature_columns,
                        model_path=model_path,
                        decision_threshold=float(experiment.decision_threshold or 0.5),
                    ),
                    "",
                )
            if not experiments:
                return None, "No completed classification experiments are registered."
            if not reasons:
                return None, (
                    "No completed model uses the exact AI4I 2020 feature names and order."
                )
            return None, "No compatible AI4I model is available: " + "; ".join(reasons[:3]) + "."
        finally:
            db.close()

    def find_live_rul_compatible(self) -> tuple[RULModelCandidate | None, str]:
        db = SessionLocal()
        reasons: list[str] = []
        try:
            experiments = (
                db.query(ExperimentRecord)
                .join(DatasetRecord, ExperimentRecord.dataset_id == DatasetRecord.id)
                .filter(
                    DatasetRecord.source != "archived",
                    ExperimentRecord.task_type == "rul_regression",
                )
                .order_by(ExperimentRecord.created_at.desc(), ExperimentRecord.id.desc())
                .all()
            )
            for experiment in experiments:
                if experiment.status != "completed":
                    continue
                try:
                    metrics = json.loads(experiment.metrics_json or "{}")
                    preprocessing = json.loads(experiment.preprocessing_json or "{}")
                    feature_columns = tuple(
                        json.loads(experiment.feature_columns_json or "[]")
                    )
                    configuration = json.loads(
                        experiment.dataset.configuration_json or "{}"
                    )
                except (TypeError, json.JSONDecodeError):
                    reasons.append("a completed RUL experiment has invalid metadata")
                    continue
                dataset = experiment.dataset
                simulator_training = configuration.get("simulator_training")
                if not (
                    dataset is not None
                    and get_dataset_workflow_scope(
                        configuration,
                        dataset.source,
                    ) == LIVE_MONITORING_SCOPE
                    and isinstance(simulator_training, dict)
                    and simulator_training.get("rul_training_data") is True
                ):
                    continue
                if not metrics.get("quality_gate_passed"):
                    reasons.append("the simulator RUL model did not pass held-out asset validation")
                    continue
                if (
                    dataset is None
                    or dataset.task_type != "rul_candidate"
                    or dataset.validation_status != "validated"
                ):
                    reasons.append("the simulator RUL dataset is no longer validated")
                    continue
                dataset_path = Path(dataset.file_path)
                if not dataset_path.is_file():
                    reasons.append("the simulator RUL training data is unavailable")
                    continue
                if (
                    experiment.source_fingerprint
                    and dataset.fingerprint
                    and experiment.source_fingerprint != dataset.fingerprint
                ):
                    reasons.append("the simulator RUL dataset changed after training")
                    continue
                rul_schema = preprocessing.get("rul_schema", {})
                if (
                    not isinstance(rul_schema, dict)
                    or rul_schema.get("target_unit") != "cycles"
                    or rul_schema.get("target_strategy") != "provided_label"
                ):
                    reasons.append("the simulator RUL model does not use cycle-based targets")
                    continue
                if feature_columns != AI4I_FEATURE_NAMES:
                    reasons.append(
                        "the simulator RUL model inputs do not match the live telemetry schema"
                    )
                    continue
                try:
                    model_path = _resolve_model_path(experiment.model_path)
                except HTTPException:
                    reasons.append("the validated simulator RUL model artifact is unavailable")
                    continue
                return (
                    RULModelCandidate(
                        experiment_id=experiment.id,
                        dataset_id=dataset.id,
                        model_version=experiment.model_version or MODEL_VERSION,
                        feature_columns=feature_columns,
                        model_path=model_path,
                        target_unit="cycles",
                        feature_units={
                            "Air temperature": "K",
                            "Process temperature": "K",
                            "Rotational speed": "rpm",
                            "Torque": "Nm",
                            "Tool wear": "min",
                        },
                    ),
                    "",
                )
            if not experiments:
                return None, (
                    "Generate the simulator run-to-failure RUL dataset and train a model "
                    "that passes held-out asset validation."
                )
            if not reasons:
                return None, (
                    "No validated simulator RUL model matches the live telemetry feature schema."
                )
            return None, "; ".join(dict.fromkeys(reasons)) + "."
        finally:
            db.close()


class StreamingPredictionEngine:
    def __init__(
        self,
        candidate_loader: Callable[[], tuple[ModelCandidate | None, str]] | None = None,
        forecast_candidate_loader: Callable[[], tuple[list[dict[str, Any]], str]] | None = None,
        rul_candidate_loader: Callable[
            [], tuple[RULModelCandidate | None, str]
        ] | None = None,
    ) -> None:
        catalog = DatabaseModelCatalog()
        self._candidate_loader = candidate_loader or catalog.find_compatible
        self._forecast_candidate_loader = forecast_candidate_loader or load_live_forecast_candidates
        self._rul_candidate_loader = rul_candidate_loader or catalog.find_live_rul_compatible
        self._lock = threading.RLock()
        self._candidate: ModelCandidate | None = None
        self._model: Any | None = None
        self._forecast_models: list[tuple[FutureForecastCandidate, Any]] = []
        self._rul_candidate: RULModelCandidate | None = None
        self._rul_model: Any | None = None
        self._rul_status = "unsupported"
        self._rul_reason = (
            "Generate the simulator run-to-failure RUL dataset and train a model "
            "that passes held-out asset validation."
        )
        self._failure_status = "unsupported"
        self._failure_reason = "Prediction model has not been checked."
        self._forecast_status = "unsupported"
        self._forecast_reason = "No validated future failure forecast model is available."
        self._latest_predictions: dict[str, dict] = {}

    async def refresh(self) -> None:
        try:
            await asyncio.to_thread(self._refresh_sync)
        except Exception as error:
            logger.exception("Could not load a compatible streaming prediction model")
            with self._lock:
                self._candidate = None
                self._model = None
                self._failure_status = "unavailable"
                self._failure_reason = (
                    f"Model catalog check failed: {type(error).__name__}."
                )
        try:
            await asyncio.to_thread(self._refresh_future_sync)
        except Exception as error:
            logger.exception("Could not load future failure forecast models")
            with self._lock:
                self._forecast_models = []
                self._forecast_status = "unavailable"
                self._forecast_reason = (
                    f"Future forecast model catalog check failed: {type(error).__name__}."
                )
        try:
            await asyncio.to_thread(self._refresh_rul_sync)
        except Exception as error:
            logger.exception("Could not load a compatible streaming RUL model")
            with self._lock:
                self._rul_candidate = None
                self._rul_model = None
                self._rul_status = "unavailable"
                self._rul_reason = f"RUL model catalog check failed: {type(error).__name__}."

    def status(self) -> dict:
        with self._lock:
            candidate = self._candidate
            return {
                "failure_prediction": {
                    "available": candidate is not None,
                    "status": "available" if candidate is not None else self._failure_status,
                    "reason": None if candidate is not None else self._failure_reason,
                    "experiment_id": candidate.experiment_id if candidate else None,
                    "model_version": candidate.model_version if candidate else None,
                    "feature_columns": list(candidate.feature_columns) if candidate else [],
                },
                "future_failure_forecast": {
                    "available": bool(self._forecast_models),
                    "status": self._forecast_status,
                    "reason": None if self._forecast_models else self._forecast_reason,
                    "supported_horizons": [
                        {
                            "horizon": item.horizon,
                            "unit": item.horizon_unit,
                            "experiment_id": item.experiment_id,
                            "dataset_id": item.dataset_id,
                            "algorithm": item.algorithm,
                            "demo_only": item.demo_only,
                        }
                        for item, _ in self._forecast_models
                    ],
                },
                "anomaly_detection": {
                    "available": False,
                    "status": "unsupported",
                    "reason": (
                        "No compatible persisted live anomaly model is available; "
                        "batch CSV anomaly detection is not reused as a streaming model."
                    ),
                },
                "forecasting": {
                    "available": True,
                    "status": "available",
                    "reason": (
                        "Per-sensor linear-trend forecasts require at least 10 recent "
                        "readings and must outperform a chronological persistence baseline."
                    ),
                },
                "rul": {
                    "available": self._rul_candidate is not None,
                    "status": self._rul_status,
                    "reason": None if self._rul_candidate is not None else self._rul_reason,
                    "experiment_id": (
                        self._rul_candidate.experiment_id
                        if self._rul_candidate
                        else None
                    ),
                    "dataset_id": (
                        self._rul_candidate.dataset_id
                        if self._rul_candidate
                        else None
                    ),
                    "unit": (
                        self._rul_candidate.target_unit
                        if self._rul_candidate
                        else None
                    ),
                },
            }

    async def predict(self, message: TelemetryMessage) -> dict:
        with self._lock:
            candidate = self._candidate
            model = self._model
            failure_status = self._failure_status
            failure_reason = self._failure_reason
            forecast_models = list(self._forecast_models)
            rul_candidate = self._rul_candidate
            rul_model = self._rul_model
        if candidate is None or model is None:
            result = self._unsupported_result(message, failure_status, failure_reason)
        else:
            result = await asyncio.to_thread(
                self._predict_sync,
                message,
                candidate,
                model,
            )
        future_forecasts = await asyncio.to_thread(
            self._predict_future_sync,
            message,
            forecast_models,
        )
        result["future_failure_forecasts"] = future_forecasts
        if rul_candidate is not None and rul_model is not None:
            result["rul"] = await asyncio.to_thread(
                self._predict_rul_sync,
                message,
                rul_candidate,
                rul_model,
            )
        if any(item["status"] == "completed" for item in future_forecasts):
            result["prediction_status"] = "completed"
        with self._lock:
            self._latest_predictions[message.machine_id] = result
        return result

    def latest_predictions(self) -> list[dict]:
        with self._lock:
            return [
                self._latest_predictions[machine_id]
                for machine_id in sorted(self._latest_predictions)
            ]

    def _refresh_sync(self) -> None:
        candidate, reason = self._candidate_loader()
        if candidate is None:
            with self._lock:
                self._candidate = None
                self._model = None
                self._failure_status = "unsupported"
                self._failure_reason = reason
            logger.warning("Streaming failure prediction unsupported: %s", reason)
            return
        if candidate.feature_columns != AI4I_FEATURE_NAMES:
            reason = "The model feature order does not match the AI4I 2020 schema."
            with self._lock:
                self._candidate = None
                self._model = None
                self._failure_status = "unsupported"
                self._failure_reason = reason
            logger.warning("Streaming failure prediction unsupported: %s", reason)
            return
        if (
            not math.isfinite(candidate.decision_threshold)
            or not 0 <= candidate.decision_threshold <= 1
        ):
            reason = "The model decision threshold is invalid."
            with self._lock:
                self._candidate = None
                self._model = None
                self._failure_status = "unsupported"
                self._failure_reason = reason
            logger.error("Streaming failure prediction unsupported: %s", reason)
            return
        if not candidate.model_path.is_file():
            reason = "The validated model artifact is missing."
            with self._lock:
                self._candidate = None
                self._model = None
                self._failure_status = "unsupported"
                self._failure_reason = reason
            logger.warning("Streaming failure prediction unsupported: %s", reason)
            return

        model = joblib.load(candidate.model_path)
        if not callable(getattr(model, "predict_proba", None)):
            reason = "The model artifact does not support calibrated class probabilities."
            with self._lock:
                self._candidate = None
                self._model = None
                self._failure_status = "unsupported"
                self._failure_reason = reason
            logger.warning("Streaming failure prediction unsupported: %s", reason)
            return
        classes = getattr(model, "classes_", ())
        if 1 not in classes:
            reason = "The model artifact has no positive failure class."
            with self._lock:
                self._candidate = None
                self._model = None
                self._failure_status = "unsupported"
                self._failure_reason = reason
            logger.warning("Streaming failure prediction unsupported: %s", reason)
            return

        with self._lock:
            self._candidate = candidate
            self._model = model
            self._failure_status = "available"
            self._failure_reason = ""

    def _refresh_rul_sync(self) -> None:
        candidate, reason = self._rul_candidate_loader()
        if candidate is None:
            with self._lock:
                self._rul_candidate = None
                self._rul_model = None
                self._rul_status = "unsupported"
                self._rul_reason = reason
            return
        if candidate.feature_columns != AI4I_FEATURE_NAMES:
            reason = "The RUL model feature order does not match the live telemetry schema."
            with self._lock:
                self._rul_candidate = None
                self._rul_model = None
                self._rul_status = "unsupported"
                self._rul_reason = reason
            return
        if candidate.target_unit != "cycles":
            reason = "The live RUL model target must be expressed in cycles."
            with self._lock:
                self._rul_candidate = None
                self._rul_model = None
                self._rul_status = "unsupported"
                self._rul_reason = reason
            return
        if not candidate.model_path.is_file():
            reason = "The validated RUL model artifact is missing."
            with self._lock:
                self._rul_candidate = None
                self._rul_model = None
                self._rul_status = "unsupported"
                self._rul_reason = reason
            return
        model = joblib.load(candidate.model_path)
        if not callable(getattr(model, "predict", None)):
            reason = "The RUL model artifact does not support regression predictions."
            with self._lock:
                self._rul_candidate = None
                self._rul_model = None
                self._rul_status = "unsupported"
                self._rul_reason = reason
            return
        with self._lock:
            self._rul_candidate = candidate
            self._rul_model = model
            self._rul_status = "available"
            self._rul_reason = ""

    @staticmethod
    def _predict_rul_sync(
        message: TelemetryMessage,
        candidate: RULModelCandidate,
        model: Any,
    ) -> dict[str, Any]:
        missing = [
            name for name in candidate.feature_columns
            if name not in message.model_features
        ]
        if missing:
            return {
                "status": "unsupported",
                "estimate": None,
                "unit": candidate.target_unit,
                "reason": f"Live telemetry is missing RUL model inputs: {missing}.",
                "advisory": True,
            }
        mismatched_units = {
            feature: expected_unit
            for feature, expected_unit in candidate.feature_units.items()
            if message.units.get(feature) != expected_unit
        }
        if mismatched_units:
            return {
                "status": "unsupported",
                "estimate": None,
                "unit": candidate.target_unit,
                "reason": (
                    "Telemetry units do not match the trained RUL model: "
                    f"{mismatched_units}. No unit conversion is inferred."
                ),
                "advisory": True,
            }
        feature_row = pd.DataFrame(
            [{
                name: message.model_features[name]
                for name in candidate.feature_columns
            }],
            columns=candidate.feature_columns,
        )
        prediction = np.asarray(model.predict(feature_row), dtype=float).reshape(-1)
        if prediction.size != 1 or not math.isfinite(float(prediction[0])):
            raise ValueError("The RUL model returned an invalid estimate.")
        return {
            "status": "completed",
            "estimate": max(0.0, float(prediction[0])),
            "unit": candidate.target_unit,
            "method": "validated_simulated_run_to_failure_model",
            "experiment_id": candidate.experiment_id,
            "dataset_id": candidate.dataset_id,
            "model_version": candidate.model_version,
            "reason": (
                "Estimate from a validated simulator run-to-failure model; "
                "advisory and not a certified maintenance interval."
            ),
            "advisory": True,
        }

    def _refresh_future_sync(self) -> None:
        candidates, reason = self._forecast_candidate_loader()
        loaded: list[tuple[FutureForecastCandidate, Any]] = []
        invalid_reasons = []
        for raw_candidate in candidates:
            try:
                candidate = FutureForecastCandidate(
                    experiment_id=int(raw_candidate["experiment_id"]),
                    dataset_id=int(raw_candidate["dataset_id"]),
                    algorithm=str(raw_candidate["algorithm"]),
                    model_version=str(raw_candidate["model_version"]),
                    feature_columns=tuple(raw_candidate["feature_columns"]),
                    model_path=Path(raw_candidate["model_path"]),
                    horizon=float(raw_candidate["horizon"]),
                    horizon_unit=str(raw_candidate["horizon_unit"]),
                    risk_thresholds={
                        key: float(raw_candidate["risk_thresholds"][key])
                        for key in ("low_max", "moderate_max", "elevated_max", "high_max")
                    },
                    feature_units={
                        str(key): str(value)
                        for key, value in raw_candidate.get("feature_units", {}).items()
                        if value is not None
                    },
                    demo_only=bool(raw_candidate.get("demo_only", False)),
                )
            except (KeyError, TypeError, ValueError):
                invalid_reasons.append("a future forecast model has invalid metadata")
                continue
            boundaries = tuple(candidate.risk_thresholds.values())
            if (
                not candidate.feature_columns
                or not math.isfinite(candidate.horizon)
                or candidate.horizon <= 0
                or any(not math.isfinite(value) or not 0 <= value <= 1 for value in boundaries)
                or any(left >= right for left, right in zip(boundaries, boundaries[1:]))
            ):
                invalid_reasons.append("a future forecast model has invalid configuration")
                continue
            if candidate.feature_columns != AI4I_FEATURE_NAMES:
                invalid_reasons.append(
                    "a future forecast model does not match the live telemetry feature schema"
                )
                continue
            if not candidate.model_path.is_file():
                invalid_reasons.append("a validated future forecast model artifact is missing")
                continue
            try:
                model = joblib.load(candidate.model_path)
            except (OSError, ValueError, EOFError) as error:
                invalid_reasons.append(
                    f"a future forecast model artifact could not be loaded ({type(error).__name__})"
                )
                continue
            if not callable(getattr(model, "predict_proba", None)) or 1 not in getattr(model, "classes_", ()):
                invalid_reasons.append("a future forecast model lacks calibrated failure probabilities")
                continue
            loaded.append((candidate, model))

        with self._lock:
            self._forecast_models = loaded
            self._forecast_status = "available" if loaded else "unsupported"
            self._forecast_reason = "" if loaded else (
                "; ".join(invalid_reasons[:3]) if invalid_reasons else reason
            )

    @staticmethod
    def _predict_future_sync(
        message: TelemetryMessage,
        forecast_models: list[tuple[FutureForecastCandidate, Any]],
    ) -> list[dict]:
        forecasts = []
        for candidate, model in forecast_models:
            metadata = {
                "experiment_id": candidate.experiment_id,
                "dataset_id": candidate.dataset_id,
                "algorithm": candidate.algorithm,
                "model_version": candidate.model_version,
                "horizon": candidate.horizon,
                "horizon_unit": candidate.horizon_unit,
                "demo_only": candidate.demo_only,
            }
            missing = [
                feature
                for feature in candidate.feature_columns
                if feature not in message.model_features
            ]
            if missing:
                forecasts.append({
                    **metadata,
                    "status": "unsupported",
                    "probability": None,
                    "risk_category": None,
                    "reason": f"Telemetry is missing required model features: {missing}.",
                })
                continue
            mismatched_units = {
                feature: expected_unit
                for feature, expected_unit in candidate.feature_units.items()
                if message.units.get(feature) != expected_unit
            }
            if mismatched_units:
                forecasts.append({
                    **metadata,
                    "status": "unsupported",
                    "probability": None,
                    "risk_category": None,
                    "reason": (
                        "Telemetry units do not match the trained feature units: "
                        f"{mismatched_units}. No conversion is inferred."
                    ),
                })
                continue
            frame = pd.DataFrame(
                [
                    {
                        feature: message.model_features[feature]
                        for feature in candidate.feature_columns
                    }
                ],
                columns=list(candidate.feature_columns),
            )
            try:
                prepared = _prepare_model_input(model, frame, list(candidate.feature_columns))
                probabilities = _positive_class_probability(model, prepared)
            except (TypeError, ValueError) as error:
                forecasts.append({
                    **metadata,
                    "status": "error",
                    "probability": None,
                    "risk_category": None,
                    "reason": f"Forecast model input validation failed: {type(error).__name__}.",
                })
                continue
            if len(probabilities) != 1 or not np.isfinite(probabilities).all():
                forecasts.append({
                    **metadata,
                    "status": "error",
                    "probability": None,
                    "risk_category": None,
                    "reason": "The trained model returned a missing or non-finite probability.",
                })
                continue
            probability = float(probabilities[0])
            if not 0 <= probability <= 1:
                forecasts.append({
                    **metadata,
                    "status": "error",
                    "probability": None,
                    "risk_category": None,
                    "reason": "The trained model returned a probability outside [0, 1].",
                })
                continue
            thresholds = candidate.risk_thresholds
            risk_category = (
                "low"
                if probability <= thresholds["low_max"]
                else "moderate"
                if probability <= thresholds["moderate_max"]
                else "elevated"
                if probability <= thresholds["elevated_max"]
                else "high"
                if probability <= thresholds["high_max"]
                else "critical"
            )
            forecasts.append({
                **metadata,
                "status": "completed",
                "probability": probability,
                "risk_category": risk_category,
                "prediction_timestamp": pd.Timestamp.now(tz="UTC").isoformat(),
                "advisory": True,
            })
        return forecasts

    @staticmethod
    def _predict_sync(
        message: TelemetryMessage,
        candidate: ModelCandidate,
        model: Any,
    ) -> dict:
        frame = pd.DataFrame(
            [
                {
                    feature: message.model_features[feature]
                    for feature in candidate.feature_columns
                }
            ],
            columns=list(candidate.feature_columns),
        )
        prepared = _prepare_model_input(model, frame, list(candidate.feature_columns))
        probabilities = _positive_class_probability(model, prepared)
        if len(probabilities) != 1 or not np.isfinite(probabilities).all():
            raise ValueError("The classifier returned a missing or non-finite probability.")
        probability = float(probabilities[0])
        if not 0 <= probability <= 1:
            raise ValueError("The classifier returned a probability outside [0, 1].")
        risk_category = (
            "critical"
            if probability >= 0.75
            else "high"
            if probability >= 0.5
            else "elevated"
            if probability >= PREDICTION_RISK_THRESHOLD
            else "low"
        )
        return {
            "machine_id": message.machine_id,
            "sequence_number": message.sequence_number,
            "prediction_timestamp": pd.Timestamp.now(tz="UTC").isoformat(),
            "data_source": message.data_source,
            "input_features": {
                feature: message.model_features[feature]
                for feature in candidate.feature_columns
            },
            "prediction_status": "completed",
            "failure_prediction": {
                "status": "completed",
                "probability": probability,
                "predicted_class": int(probability >= candidate.decision_threshold),
                "risk_category": risk_category,
                "decision_threshold": candidate.decision_threshold,
                "experiment_id": candidate.experiment_id,
                "dataset_id": candidate.dataset_id,
                "model_version": candidate.model_version,
                "advisory": True,
            },
            "anomaly_detection": {
                "status": "unsupported",
                "score": None,
                "classification": None,
                "reason": "No compatible persisted live anomaly model is available.",
            },
            "forecasting": {
                "available": True,
                "status": "warming_up",
                "forecast": None,
                "sensor_forecasts": {},
                "reason": (
                    "Recent sensor history is required before streaming forecasts "
                    "can be evaluated."
                ),
            },
            "rul": {
                "status": "unsupported",
                "estimate": None,
                "unit": None,
                "reason": (
                    "RUL requires compatible run-to-failure model data and asset history."
                ),
            },
            "future_failure_forecasts": [],
        }

    def _unsupported_result(
        self,
        message: TelemetryMessage,
        status: str,
        reason: str,
    ) -> dict:
        capability_status = self.status()
        return {
            "machine_id": message.machine_id,
            "sequence_number": message.sequence_number,
            "prediction_timestamp": pd.Timestamp.now(tz="UTC").isoformat(),
            "data_source": message.data_source,
            "prediction_status": status,
            "failure_prediction": {
                "status": status,
                "probability": None,
                "risk_category": None,
                "experiment_id": None,
                "model_version": None,
                "advisory": True,
                "reason": reason,
            },
            "anomaly_detection": {
                **capability_status["anomaly_detection"],
                "score": None,
                "classification": None,
            },
            "forecasting": {
                **capability_status["forecasting"],
                "status": "warming_up",
                "forecast": None,
                "sensor_forecasts": {},
                "reason": (
                    "Recent sensor history is required before streaming forecasts "
                    "can be evaluated."
                ),
            },
            "rul": {
                **capability_status["rul"],
                "estimate": None,
                "unit": None,
            },
            "future_failure_forecasts": [],
        }


router = APIRouter(tags=["streaming-predictions"])


def _engine(request: Request) -> StreamingPredictionEngine:
    return request.app.state.prediction_engine


@router.get("/api/streaming/prediction-capabilities")
def prediction_capabilities(request: Request) -> dict:
    return _engine(request).status()


@router.get("/api/streaming/predictions/latest")
def latest_predictions(request: Request) -> list[dict]:
    return _engine(request).latest_predictions()
