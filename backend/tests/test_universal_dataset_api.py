import io
import json
import sys
import zipfile
from pathlib import Path
from uuid import uuid4

import pandas as pd
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.database import SessionLocal
from app.main import app
from app.models import DatasetRecord, ExperimentRecord
from app.services import _binary_target_values, _feature_frame


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def _cleanup_dataset(dataset_id: int) -> None:
    db = SessionLocal()
    paths: list[Path] = []
    try:
        dataset = db.query(DatasetRecord).filter(DatasetRecord.id == dataset_id).first()
        if dataset is None:
            return
        paths.append(Path(dataset.file_path))
        experiments = db.query(ExperimentRecord).filter(ExperimentRecord.dataset_id == dataset_id).all()
        paths.extend(Path(experiment.model_path) for experiment in experiments if experiment.model_path)
        for experiment in experiments:
            db.delete(experiment)
        configuration = json.loads(dataset.configuration_json or "{}")
        original_path = configuration.get("original_file_path")
        if original_path:
            paths.append(Path(original_path))
        db.delete(dataset)
        db.commit()
    finally:
        db.close()
    for path in paths:
        path.unlink(missing_ok=True)


def _sensor_frame(rows: int = 24) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Machine_ID": ["M-1"] * rows,
            "Observed_At": pd.date_range("2025-01-01", periods=rows, freq="h").astype(str),
            "Temp_C": [20.0 + index for index in range(rows)],
        }
    )


def test_configuration_api_confirms_target_and_excludes_non_features(client) -> None:
    frame = _sensor_frame()
    frame["Failure event"] = ["normal"] * 20 + ["fault"] * 4
    filename = f"universal-{uuid4().hex}.csv"
    uploaded = client.post(
        "/api/datasets/upload",
        files={"file": (filename, frame.to_csv(index=False).encode(), "text/csv")},
    )
    assert uploaded.status_code == 200, uploaded.text
    dataset_id = uploaded.json()["id"]

    try:
        analysis = client.get(f"/api/datasets/{dataset_id}/analysis")
        assert analysis.status_code == 200, analysis.text
        assert analysis.json()["capabilities"]["failure_prediction"]["status"] == "Requires review"

        roles = {
            "Machine_ID": "machine_identifier",
            "Observed_At": "timestamp",
            "Temp_C": "sensor",
            "Failure event": "failure_label",
        }
        configured = client.put(
            f"/api/datasets/{dataset_id}/configuration",
            json={
                "column_roles": roles,
                "positive_class": "fault",
                "negative_class": "normal",
            },
        )
        assert configured.status_code == 200, configured.text
        body = configured.json()
        assert body["configuration_status"] == "configured"
        assert body["capabilities"]["failure_prediction"]["status"] == "Ready"

        labeled = frame["Failure event"]
        encoded = _binary_target_values(
            frame,
            "Failure event",
            {"target_mapping": {"positive": "fault", "negative": "normal"}},
        )
        features = _feature_frame(frame, "Failure event", {"column_roles": roles})
        assert encoded.tolist() == [0] * 20 + [1] * 4
        assert features.columns.tolist() == ["Temp_C"]
        assert len(labeled) == len(encoded)
    finally:
        _cleanup_dataset(dataset_id)


def test_zip_upload_imports_each_csv_or_txt_dataset(client) -> None:
    frame = _sensor_frame()
    archive_buffer = io.BytesIO()
    with zipfile.ZipFile(archive_buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("nested/telemetry-a.csv", frame.to_csv(index=False))
        archive.writestr("nested/telemetry-b.txt", frame.to_csv(index=False))
        archive.writestr("README.md", "Only CSV and TXT files are imported.")

    response = client.post(
        "/api/datasets/upload",
        files={"file": ("telemetry.zip", archive_buffer.getvalue(), "application/zip")},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert [dataset["name"] for dataset in body["datasets"]] == [
        "telemetry-a.csv",
        "telemetry-b.txt",
    ]
    assert body["rejected_files"] == []

    for dataset in body["datasets"]:
        _cleanup_dataset(dataset["id"])


def test_zip_upload_rejects_corrupted_archive(client) -> None:
    response = client.post(
        "/api/datasets/upload",
        files={"file": ("corrupted.zip", b"not a zip archive", "application/zip")},
    )
    assert response.status_code == 400
    assert "invalid or corrupted" in response.json()["detail"]


def test_removing_uploaded_dataset_archives_history_and_allows_reupload(client, tmp_path) -> None:
    filename = f"archive-{uuid4().hex}.csv"
    csv_content = _sensor_frame().to_csv(index=False).encode()
    uploaded = client.post(
        "/api/datasets/upload",
        files={"file": (filename, csv_content, "text/csv")},
    )
    assert uploaded.status_code == 200, uploaded.text
    dataset_id = uploaded.json()["id"]

    db = SessionLocal()
    try:
        dataset = db.query(DatasetRecord).filter(DatasetRecord.id == dataset_id).one()
        dataset_path = Path(dataset.file_path)
        model_path = tmp_path / "preserved-model.joblib"
        model_path.write_bytes(b"archived model artifact")
        experiment = ExperimentRecord(
            dataset_id=dataset_id,
            algorithm="test",
            metrics_json=json.dumps({"accuracy": 0.9}),
            model_path=str(model_path),
        )
        db.add(experiment)
        db.commit()
        experiment_id = experiment.id
    finally:
        db.close()

    reuploaded_dataset_id = None
    try:
        archived = client.delete(f"/api/datasets/{dataset_id}")
        assert archived.status_code == 200, archived.text
        assert archived.json()["history_preserved"] is True
        assert not dataset_path.exists()
        assert model_path.exists()
        assert all(item["id"] != dataset_id for item in client.get("/api/datasets").json())
        assert any(
            item["id"] == experiment_id
            for item in client.get("/api/experiments").json()
        )
        assert client.get(f"/api/datasets/{dataset_id}/analysis").status_code == 404

        reuploaded = client.post(
            "/api/datasets/upload",
            files={"file": (filename, csv_content, "text/csv")},
        )
        assert reuploaded.status_code == 200, reuploaded.text
        reuploaded_dataset_id = reuploaded.json()["id"]
        assert reuploaded_dataset_id != dataset_id
        assert any(item["id"] == reuploaded_dataset_id for item in client.get("/api/datasets").json())

        repeated_archive = client.delete(f"/api/datasets/{dataset_id}")
        assert repeated_archive.status_code == 200, repeated_archive.text
        assert dataset_path.is_file()
    finally:
        if reuploaded_dataset_id is not None:
            _cleanup_dataset(reuploaded_dataset_id)
        _cleanup_dataset(dataset_id)


def test_removing_non_uploaded_dataset_is_rejected(client, tmp_path) -> None:
    dataset_path = tmp_path / "built-in.csv"
    dataset_path.write_text("protected", encoding="utf-8")
    db = SessionLocal()
    try:
        dataset = DatasetRecord(
            name="Built-in.csv",
            file_path=str(dataset_path),
            source="official",
        )
        db.add(dataset)
        db.commit()
        dataset_id = dataset.id
    finally:
        db.close()

    try:
        response = client.delete(f"/api/datasets/{dataset_id}")
        assert response.status_code == 409
        assert dataset_path.is_file()
    finally:
        db = SessionLocal()
        try:
            db.query(DatasetRecord).filter(DatasetRecord.id == dataset_id).delete()
            db.commit()
        finally:
            db.close()


def test_mapping_recommendation_endpoint_returns_rul_configuration(client) -> None:
    rows = []
    for machine_index in range(10):
        machine_id = f"MOTOR_{machine_index + 1:03d}"
        for cycle in range(1, 21):
            rows.append({
                "machine_id": machine_id,
                "cycle": cycle,
                "temperature_C": 50.0 + cycle * 0.1,
                "RUL_cycles": 20 - cycle,
                "RUL_operating_hours": (20 - cycle) * 1.2,
            })
    frame = pd.DataFrame(rows)
    filename = f"rul-recommendation-{uuid4().hex}.csv"
    uploaded = client.post(
        "/api/datasets/upload",
        files={"file": (filename, frame.to_csv(index=False).encode(), "text/csv")},
    )
    assert uploaded.status_code == 200, uploaded.text
    dataset_id = uploaded.json()["id"]

    try:
        response = client.get(
            f"/api/datasets/{dataset_id}/mapping-recommendation",
            params={"task": "rul"},
        )
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["recommended"]["asset_column"] == "machine_id"
        assert body["recommended"]["time_column"] == "cycle"
        assert body["recommended"]["target_column"] == "RUL_cycles"
        assert body["recommended"]["rul_unit"] == "cycles"
        assert body["recommended"]["column_roles"]["RUL_operating_hours"] == "metadata"
        assert body["validation"]["requires_confirmation"] is True
    finally:
        _cleanup_dataset(dataset_id)


def test_future_failure_forecast_trains_only_on_confirmed_chronological_targets(client) -> None:
    rows = []
    for machine_id in ("M-A", "M-B", "M-C"):
        for cycle in range(180):
            phase = cycle % 30
            rows.append({
                "Machine_ID": machine_id,
                "Cycle": cycle,
                "Load": 1.0 if 15 <= phase < 20 else 0.0,
                "Failure_Label": "failure" if phase == 20 else "normal",
            })
    frame = pd.DataFrame(rows)
    filename = f"future-forecast-{uuid4().hex}.csv"
    uploaded = client.post(
        "/api/datasets/upload",
        files={"file": (filename, frame.to_csv(index=False).encode(), "text/csv")},
    )
    assert uploaded.status_code == 200, uploaded.text
    dataset_id = uploaded.json()["id"]

    try:
        configured = client.put(
            f"/api/datasets/{dataset_id}/configuration",
            json={
                "column_roles": {
                    "Machine_ID": "machine_identifier",
                    "Cycle": "timestamp",
                    "Load": "sensor",
                    "Failure_Label": "failure_label",
                },
                "positive_class": "failure",
                "negative_class": "normal",
            },
        )
        assert configured.status_code == 200, configured.text

        readiness = client.get(
            f"/api/datasets/{dataset_id}/future-failure-forecast/readiness"
        )
        assert readiness.status_code == 200, readiness.text
        assert readiness.json()["ready"] is True
        assert readiness.json()["failure_event_count"] == 18

        trained = client.post(
            "/api/failure-forecasts/train",
            json={
                "dataset_id": dataset_id,
                "algorithm": "logistic_regression",
                "horizons": [5],
                "horizon_unit": "cycles",
            },
        )
        assert trained.status_code == 200, trained.text
        result = trained.json()["horizons"][0]
        assert result["status"] == "completed", result
        assert result["metrics"]["probability_quality_passed"] is True
        assert result["experiment_id"] is not None
        assert trained.json()["supported_horizons"] == [{
            "horizon": 5.0,
            "unit": "cycles",
            "experiment_id": result["experiment_id"],
        }]
        capability = client.get("/api/streaming/prediction-capabilities")
        assert capability.status_code == 200, capability.text
        live_horizons = capability.json()["future_failure_forecast"]["supported_horizons"]
        assert all(item["dataset_id"] != dataset_id for item in live_horizons)
        assert all(item["experiment_id"] != result["experiment_id"] for item in live_horizons)

        operations_datasets = client.get("/api/datasets?workflow_scope=operations")
        live_datasets = client.get("/api/datasets?workflow_scope=live_monitoring")
        assert operations_datasets.status_code == 200, operations_datasets.text
        assert live_datasets.status_code == 200, live_datasets.text
        assert dataset_id in {item["id"] for item in operations_datasets.json()}
        assert dataset_id not in {item["id"] for item in live_datasets.json()}
    finally:
        _cleanup_dataset(dataset_id)


def test_simulator_training_endpoint_registers_a_validated_live_forecast(
    client,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("app.simulator_training.UPLOADED_DATA_DIR", tmp_path)
    response = client.post("/api/simulator/failure-forecast/train")
    assert response.status_code == 200, response.text
    result = response.json()
    horizon = result["horizons"][0]
    dataset_id = result["dataset_id"]

    try:
        assert result["training_data"]["demo_only"] is False
        assert result["training_data"]["source"] == "simulated live histories"
        assert horizon["horizon"] == 30.0
        assert horizon["horizon_unit"] == "minutes"
        assert horizon["status"] == "completed", horizon
        assert horizon["metrics"]["probability_quality_passed"] is True

        capabilities = client.get("/api/streaming/prediction-capabilities")
        assert capabilities.status_code == 200, capabilities.text
        supported = capabilities.json()["future_failure_forecast"]["supported_horizons"]
        assert supported == [
            {
                "horizon": 30.0,
                "unit": "minutes",
                "experiment_id": horizon["experiment_id"],
                "dataset_id": dataset_id,
                "algorithm": "logistic_regression",
                "demo_only": False,
            }
        ]

        operations_datasets = client.get("/api/datasets?workflow_scope=operations")
        assert operations_datasets.status_code == 200, operations_datasets.text
        assert dataset_id not in {item["id"] for item in operations_datasets.json()}

        rejected = client.post(
            "/api/failure-forecasts/train",
            json={
                "dataset_id": dataset_id,
                "algorithm": "logistic_regression",
                "horizons": [30],
                "horizon_unit": "minutes",
            },
        )
        assert rejected.status_code == 409, rejected.text
    finally:
        _cleanup_dataset(dataset_id)


def test_simulator_classifier_training_is_live_scoped_and_quality_gated(
    client,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("app.simulator_training.UPLOADED_DATA_DIR", tmp_path)
    response = client.post("/api/simulator/failure-classifier/train")
    dataset_id = None

    if response.status_code == 422:
        detail = response.json()["detail"]
        assert detail["quality_gate"]["passed"] is False
        db = SessionLocal()
        try:
            experiment = (
                db.query(ExperimentRecord)
                .filter(ExperimentRecord.id == detail["experiment_id"])
                .first()
            )
            assert experiment is not None
            assert experiment.status == "quality_gate_failed"
            dataset_id = experiment.dataset_id
        finally:
            db.close()
        capabilities = client.get("/api/streaming/prediction-capabilities")
        assert capabilities.status_code == 200, capabilities.text
        assert capabilities.json()["failure_prediction"]["experiment_id"] is None
    else:
        assert response.status_code == 200, response.text
        result = response.json()
        dataset_id = result["dataset"]["id"]
        training = result["training"]
        assert training["status"] == "completed"
        assert training["quality_gate"]["passed"] is True
        assert training["training_data"]["generator_version"] == 2

        capabilities = client.get("/api/streaming/prediction-capabilities")
        assert capabilities.status_code == 200, capabilities.text
        assert (
            capabilities.json()["failure_prediction"]["experiment_id"]
            == training["experiment_id"]
        )

    try:
        assert dataset_id is not None
        operations_datasets = client.get("/api/datasets?workflow_scope=operations")
        live_datasets = client.get("/api/datasets?workflow_scope=live_monitoring")
        assert operations_datasets.status_code == 200, operations_datasets.text
        assert live_datasets.status_code == 200, live_datasets.text
        assert dataset_id not in {item["id"] for item in operations_datasets.json()}
        assert dataset_id in {item["id"] for item in live_datasets.json()}
    finally:
        if dataset_id is not None:
            _cleanup_dataset(dataset_id)


def test_simulator_rul_training_is_live_scoped_and_rejected_by_operations_routes(
    client,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("app.simulator_training.UPLOADED_DATA_DIR", tmp_path)
    response = client.post("/api/simulator/rul/train")
    assert response.status_code == 200, response.text
    result = response.json()
    dataset_id = result["dataset"]["id"]
    training = result["training"]

    assert training["status"] == "completed", training
    assert training["metrics"]["quality_gate_passed"] is True

    operations_datasets = client.get("/api/datasets?workflow_scope=operations")
    live_datasets = client.get("/api/datasets?workflow_scope=live_monitoring")
    assert operations_datasets.status_code == 200, operations_datasets.text
    assert live_datasets.status_code == 200, live_datasets.text
    assert dataset_id not in {item["id"] for item in operations_datasets.json()}
    assert dataset_id in {item["id"] for item in live_datasets.json()}

    capabilities = client.get("/api/streaming/prediction-capabilities")
    assert capabilities.status_code == 200, capabilities.text
    rul_capability = capabilities.json()["rul"]
    assert rul_capability["available"] is True
    assert rul_capability["dataset_id"] == dataset_id
    assert rul_capability["experiment_id"] == training["experiment_id"]

    rejected = client.post(
        "/api/rul/train",
        json={
            "dataset_id": dataset_id,
            "asset_column": "Machine_ID",
            "time_column": "Cycle",
            "target_column": "RUL_cycles",
            "target_unit": "cycles",
            "algorithm": "random_forest_regressor",
            "test_size": 0.25,
            "random_state": 42,
        },
    )
    assert rejected.status_code == 409, rejected.text


def test_incomplete_failure_target_is_not_trainable(client) -> None:
    frame = _sensor_frame()
    frame["Machine_Failure"] = ["normal"] * len(frame)
    filename = f"unlabeled-failures-{uuid4().hex}.csv"
    uploaded = client.post(
        "/api/datasets/upload",
        files={"file": (filename, frame.to_csv(index=False).encode(), "text/csv")},
    )
    assert uploaded.status_code == 200, uploaded.text
    dataset_id = uploaded.json()["id"]

    try:
        configured = client.put(
            f"/api/datasets/{dataset_id}/configuration",
            json={
                "column_roles": {
                    "Machine_ID": "machine_identifier",
                    "Observed_At": "timestamp",
                    "Temp_C": "sensor",
                    "Machine_Failure": "failure_label",
                },
                "positive_class": "fault",
                "negative_class": "normal",
            },
        )
        assert configured.status_code == 200, configured.text
        assert configured.json()["capabilities"]["failure_prediction"]["status"] == "Requires review"

        training = client.post("/api/train", params={"dataset_id": dataset_id})
        assert training.status_code == 422
    finally:
        _cleanup_dataset(dataset_id)
