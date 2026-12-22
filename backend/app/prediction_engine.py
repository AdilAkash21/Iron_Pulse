import asyncio
import json
import logging
import math
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Request

from app.database import SessionLocal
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


class DatabaseModelCatalog:
    def find_compatible(self) -> tuple[ModelCandidate | None, str]:
        db = SessionLocal()
        reasons: list[str] = []
        try:
            experiments = (
                db.query(ExperimentRecord)
                .join(DatasetRecord, ExperimentRecord.dataset_id == DatasetRecord.id)
                .filter(ExperimentRecord.task_type == "classification")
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
                except (TypeError, json.JSONDecodeError):
                    reasons.append("an experiment has an invalid feature schema")
                    continue
                if feature_columns != AI4I_FEATURE_NAMES:
                    continue

                dataset = experiment.dataset
                if dataset is None or dataset.target_column != "Machine failure":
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


class StreamingPredictionEngine:
    def __init__(
        self,
        candidate_loader: Callable[[], tuple[ModelCandidate | None, str]] | None = None,
    ) -> None:
        catalog = DatabaseModelCatalog()
        self._candidate_loader = candidate_loader or catalog.find_compatible
        self._lock = threading.RLock()
        self._candidate: ModelCandidate | None = None
        self._model: Any | None = None
        self._failure_status = "unsupported"
        self._failure_reason = "Prediction model has not been checked."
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
                "anomaly_detection": {
                    "available": False,
                    "status": "unsupported",
                    "reason": (
                        "No compatible persisted live anomaly model is available; "
                        "batch CSV anomaly detection is not reused as a streaming model."
                    ),
                },
                "forecasting": {
                    "available": False,
                    "status": "unsupported",
                    "reason": "No validated streaming forecasting model is available.",
                },
                "rul": {
                    "available": False,
                    "status": "unsupported",
                    "reason": (
                        "RUL requires a compatible validated run-to-failure model and "
                        "asset history, which this stream does not provide."
                    ),
                },
            }

    async def predict(self, message: TelemetryMessage) -> dict:
        with self._lock:
            candidate = self._candidate
            model = self._model
            failure_status = self._failure_status
            failure_reason = self._failure_reason
        if candidate is None or model is None:
            result = self._unsupported_result(message, failure_status, failure_reason)
        else:
            result = await asyncio.to_thread(
                self._predict_sync,
                message,
                candidate,
                model,
            )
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
                "status": "unsupported",
                "forecast": None,
                "reason": "No validated streaming forecasting model is available.",
            },
            "rul": {
                "status": "unsupported",
                "estimate": None,
                "unit": None,
                "reason": (
                    "RUL requires compatible run-to-failure model data and asset history."
                ),
            },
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
                "forecast": None,
            },
            "rul": {
                **capability_status["rul"],
                "estimate": None,
                "unit": None,
            },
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
