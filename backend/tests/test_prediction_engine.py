import asyncio
import json

import pandas as pd
import joblib
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app import prediction_engine
from app.database import Base
from app.models import DatasetRecord, ExperimentRecord
from app.prediction_engine import (
    DatabaseModelCatalog,
    ModelCandidate,
    RULModelCandidate,
    StreamingPredictionEngine,
    router as prediction_router,
)
from app.simulator import AI4I_FEATURE_NAMES, MachineSimulator, TelemetryMessage


def test_simulator_failure_experiment_is_compatible_only_with_generated_labels(
    tmp_path, monkeypatch
) -> None:
    database_engine = create_engine(f"sqlite:///{tmp_path / 'catalog.sqlite3'}")
    Base.metadata.create_all(database_engine)
    session_factory = sessionmaker(bind=database_engine)
    monkeypatch.setattr(prediction_engine, "SessionLocal", session_factory)

    dataset_path = tmp_path / "simulator.csv"
    dataset_path.write_text("simulated training data", encoding="utf-8")
    model_path = tmp_path / "simulator-model.joblib"
    model_path.write_bytes(b"test artifact")
    fingerprint = "simulator-training-fingerprint"
    db = session_factory()
    try:
        dataset = DatasetRecord(
            id=31,
            name="Simulator failure training",
            file_path=str(dataset_path),
            source="synthetic",
            target_column="Failure_Label",
            task_type="classification",
            validation_status="validated",
            configuration_json=json.dumps({
                "simulator_training": {
                    "failure_label_source": "built-in simulator failure scenario",
                },
            }),
            fingerprint=fingerprint,
        )
        db.add(dataset)
        db.add(
            ExperimentRecord(
                id=41,
                dataset_id=31,
                algorithm="logistic_regression",
                task_type="classification",
                feature_columns_json=json.dumps(AI4I_FEATURE_NAMES),
                model_path=str(model_path),
                source_fingerprint=fingerprint,
                status="completed",
            )
        )
        db.commit()
    finally:
        db.close()

    candidate, reason = DatabaseModelCatalog().find_compatible()
    assert candidate is not None, reason
    assert candidate.dataset_id == 31

    db = session_factory()
    try:
        dataset = db.query(DatasetRecord).filter(DatasetRecord.id == 31).one()
        dataset.configuration_json = "{}"
        db.commit()
    finally:
        db.close()

    candidate, _ = DatabaseModelCatalog().find_compatible()
    assert candidate is None

    database_engine.dispose()


def test_uploaded_ai4i_model_is_not_selected_for_live_monitoring(
    tmp_path, monkeypatch
) -> None:
    database_engine = create_engine(f"sqlite:///{tmp_path / 'catalog.sqlite3'}")
    Base.metadata.create_all(database_engine)
    session_factory = sessionmaker(bind=database_engine)
    monkeypatch.setattr(prediction_engine, "SessionLocal", session_factory)

    dataset_path = tmp_path / "uploaded-ai4i.csv"
    dataset_path.write_text("uploaded training data", encoding="utf-8")
    model_path = tmp_path / "uploaded-ai4i-model.joblib"
    model_path.write_bytes(b"test artifact")
    db = session_factory()
    try:
        dataset = DatasetRecord(
            id=32,
            name="Uploaded AI4I-shaped data",
            file_path=str(dataset_path),
            source="uploaded",
            target_column="Machine failure",
            task_type="classification",
            validation_status="validated",
            configuration_json=json.dumps({"workflow_scope": "live_monitoring"}),
            fingerprint="uploaded-ai4i-fingerprint",
        )
        db.add(dataset)
        db.add(
            ExperimentRecord(
                id=42,
                dataset_id=32,
                algorithm="logistic_regression",
                task_type="classification",
                feature_columns_json=json.dumps(AI4I_FEATURE_NAMES),
                model_path=str(model_path),
                source_fingerprint="uploaded-ai4i-fingerprint",
                status="completed",
            )
        )
        db.commit()
    finally:
        db.close()

    candidate, _ = DatabaseModelCatalog().find_compatible()
    assert candidate is None
    database_engine.dispose()


def _candidate(path, feature_columns=AI4I_FEATURE_NAMES) -> ModelCandidate:
    return ModelCandidate(
        experiment_id=7,
        dataset_id=3,
        algorithm="logistic_regression",
        model_version="test-model-v1",
        feature_columns=tuple(feature_columns),
        model_path=path,
        decision_threshold=0.5,
    )


def _fit_test_model(path) -> None:
    columns = list(AI4I_FEATURE_NAMES)
    rows = []
    labels = []
    for index in range(20):
        rows.append(
            {
                "Type": ("L", "M", "H")[index % 3],
                "Air temperature": 295.0 + index * 0.1,
                "Process temperature": 305.0 + index * 0.1,
                "Rotational speed": 1500.0 + index * 20,
                "Torque": 25.0 + index * 0.5,
                "Tool wear": float(index * 10),
            }
        )
        labels.append(index % 2)

    frame = pd.DataFrame(rows, columns=columns)
    categorical = ["Type"]
    numeric = [column for column in columns if column not in categorical]
    model = Pipeline(
        [
            (
                "preprocessor",
                ColumnTransformer(
                    [
                        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
                        ("numeric", "passthrough", numeric),
                    ]
                ),
            ),
            ("model", LogisticRegression(max_iter=1000)),
        ]
    )
    model.fit(frame, labels)
    joblib.dump(model, path)


class _ConstantRULModel:
    def predict(self, frame):
        return [18.5] * len(frame)


def test_missing_compatible_model_is_reported_without_fabricated_values() -> None:
    async def exercise() -> None:
        engine = StreamingPredictionEngine(
            candidate_loader=lambda: (
                None,
                "No completed model uses the exact AI4I 2020 feature schema.",
            ),
            forecast_candidate_loader=lambda: (
                [],
                "No validated future forecast model is available.",
            ),
            rul_candidate_loader=lambda: (
                None,
                "No validated simulator RUL model is available.",
            ),
        )
        await engine.refresh()
        reading = TelemetryMessage.model_validate(
            MachineSimulator("MACHINE_001", "L", seed=41).next_reading()
        )

        result = await engine.predict(reading)
        assert result["prediction_status"] == "unsupported"
        assert result["failure_prediction"]["probability"] is None
        assert result["failure_prediction"]["status"] == "unsupported"
        assert result["anomaly_detection"]["score"] is None
        assert result["forecasting"]["forecast"] is None
        assert result["forecasting"]["status"] == "warming_up"
        assert result["rul"]["estimate"] is None
        assert engine.status()["failure_prediction"]["available"] is False
        assert engine.status()["forecasting"]["available"] is True

    asyncio.run(exercise())


def test_compatible_validated_rul_model_estimates_live_telemetry(tmp_path) -> None:
    async def exercise() -> None:
        model_path = tmp_path / "simulated-rul-model.joblib"
        joblib.dump(_ConstantRULModel(), model_path)
        candidate = RULModelCandidate(
            experiment_id=19,
            dataset_id=11,
            model_version="simulated-rul-v1",
            feature_columns=AI4I_FEATURE_NAMES,
            model_path=model_path,
            target_unit="cycles",
            feature_units={
                "Air temperature": "K",
                "Process temperature": "K",
                "Rotational speed": "rpm",
                "Torque": "Nm",
                "Tool wear": "min",
            },
        )
        engine = StreamingPredictionEngine(
            candidate_loader=lambda: (None, "No failure classifier."),
            forecast_candidate_loader=lambda: ([], "No future forecast."),
            rul_candidate_loader=lambda: (candidate, ""),
        )
        await engine.refresh()
        reading = TelemetryMessage.model_validate(
            MachineSimulator("MACHINE_001", "L", seed=45).next_reading()
        )

        result = await engine.predict(reading)

        assert engine.status()["rul"]["available"] is True
        assert result["rul"]["status"] == "completed"
        assert result["rul"]["estimate"] == 18.5
        assert result["rul"]["unit"] == "cycles"
        assert result["rul"]["experiment_id"] == 19
        assert result["rul"]["advisory"] is True

        generic_payload = reading.model_dump(mode="python")
        generic_payload["model_schema"] = "generic_industrial"
        generic_payload["units"] = {}
        generic_reading = TelemetryMessage.model_validate(generic_payload)
        generic_result = await engine.predict(generic_reading)
        assert generic_result["rul"]["status"] == "unsupported"
        assert generic_result["rul"]["estimate"] is None
        assert "units" in generic_result["rul"]["reason"]

    asyncio.run(exercise())


def test_future_forecast_model_must_match_live_telemetry_schema(tmp_path) -> None:
    async def exercise() -> None:
        engine = StreamingPredictionEngine(
            candidate_loader=lambda: (None, "No live classifier."),
            forecast_candidate_loader=lambda: (
                [{
                    "experiment_id": 25,
                    "dataset_id": 5,
                    "algorithm": "logistic_regression",
                    "model_version": "test-v1",
                    "feature_columns": ["operating_hours", "load_pct"],
                    "model_path": str(tmp_path / "not-loaded.joblib"),
                    "horizon": 30,
                    "horizon_unit": "minutes",
                    "risk_thresholds": {
                        "low_max": 0.2,
                        "moderate_max": 0.4,
                        "elevated_max": 0.6,
                        "high_max": 0.8,
                    },
                }],
                "",
            ),
            rul_candidate_loader=lambda: (None, "No live RUL model."),
        )

        await engine.refresh()

        capability = engine.status()["future_failure_forecast"]
        assert capability["available"] is False
        assert "live telemetry feature schema" in capability["reason"]

    asyncio.run(exercise())


def test_compatible_existing_model_uses_ai4i_features_and_emits_advisory_probability(tmp_path) -> None:
    async def exercise() -> None:
        model_path = tmp_path / "ai4i-test-model.joblib"
        _fit_test_model(model_path)
        engine = StreamingPredictionEngine(
            candidate_loader=lambda: (_candidate(model_path), ""),
            rul_candidate_loader=lambda: (
                None,
                "No validated simulator RUL model is available.",
            ),
        )
        await engine.refresh()
        reading = TelemetryMessage.model_validate(
            MachineSimulator("MACHINE_002", "M", seed=43).next_reading()
        )

        result = await engine.predict(reading)
        failure = result["failure_prediction"]
        assert result["prediction_status"] == "completed"
        assert failure["status"] == "completed"
        assert 0.0 <= failure["probability"] <= 1.0
        assert failure["model_version"] == "test-model-v1"
        assert failure["advisory"] is True
        assert result["anomaly_detection"]["status"] == "unsupported"
        assert result["forecasting"]["status"] == "warming_up"
        assert result["rul"]["status"] == "unsupported"

    asyncio.run(exercise())


def test_ai4i_engineered_model_accepts_raw_live_telemetry(tmp_path) -> None:
    from app.ai4i_features import AI4I_ENGINEERED_FEATURE_SET
    from app.services import _train_pipeline

    async def exercise() -> None:
        rows = []
        labels = []
        for index in range(36):
            rows.append(
                {
                    "Type": ("L", "M", "H")[index % 3],
                    "Air temperature": 295.0 + index * 0.1,
                    "Process temperature": 305.0 + index * 0.1,
                    "Rotational speed": 1500.0 + index * 20,
                    "Torque": 25.0 + index * 0.5,
                    "Tool wear": float(index * 10),
                }
            )
            labels.append(int(index >= 18))
        frame = pd.DataFrame(rows, columns=AI4I_FEATURE_NAMES)
        model = _train_pipeline(
            "random_forest",
            frame,
            pd.Series(labels),
            42,
            AI4I_ENGINEERED_FEATURE_SET,
        )
        model_path = tmp_path / "ai4i-engineered-stream.joblib"
        joblib.dump(model, model_path)
        engine = StreamingPredictionEngine(
            candidate_loader=lambda: (_candidate(model_path), "")
        )
        await engine.refresh()
        reading = TelemetryMessage.model_validate(
            MachineSimulator("MACHINE_002", "M", seed=61).next_reading()
        )

        result = await engine.predict(reading)

        assert result["prediction_status"] == "completed"
        assert 0.0 <= result["failure_prediction"]["probability"] <= 1.0

    asyncio.run(exercise())


def test_incompatible_feature_order_is_rejected_without_loading_model(tmp_path) -> None:
    async def exercise() -> None:
        model_path = tmp_path / "not-loaded.joblib"
        engine = StreamingPredictionEngine(
            candidate_loader=lambda: (
                _candidate(model_path, tuple(reversed(AI4I_FEATURE_NAMES))),
                "",
            ),
            forecast_candidate_loader=lambda: (
                [],
                "No validated future forecast model is available.",
            ),
        )
        await engine.refresh()
        reading = TelemetryMessage.model_validate(
            MachineSimulator("MACHINE_003", "H", seed=47).next_reading()
        )

        result = await engine.predict(reading)
        assert result["prediction_status"] == "unsupported"
        assert "feature order" in result["failure_prediction"]["reason"].lower()
        assert result["failure_prediction"]["probability"] is None

    asyncio.run(exercise())


def test_prediction_capability_endpoint_reports_unsupported_models() -> None:
    api = FastAPI()
    api.include_router(prediction_router)
    api.state.prediction_engine = StreamingPredictionEngine(
        candidate_loader=lambda: (None, "No compatible model is available."),
        forecast_candidate_loader=lambda: (
            [],
            "No validated future forecast model is available.",
        ),
    )
    asyncio.run(api.state.prediction_engine.refresh())
    reading = TelemetryMessage.model_validate(
        MachineSimulator("MACHINE_001", "L", seed=53).next_reading()
    )
    asyncio.run(api.state.prediction_engine.predict(reading))

    with TestClient(api) as client:
        response = client.get("/api/streaming/prediction-capabilities")
        latest = client.get("/api/streaming/predictions/latest")

    body = response.json()
    assert response.status_code == 200
    assert body["failure_prediction"]["available"] is False
    assert body["failure_prediction"]["status"] == "unsupported"
    assert body["anomaly_detection"]["available"] is False
    assert latest.status_code == 200
    assert latest.json()[0]["prediction_status"] == "unsupported"
