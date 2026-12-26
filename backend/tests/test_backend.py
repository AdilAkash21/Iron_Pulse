import io
import json
import os
import sys
from pathlib import Path
from uuid import uuid4

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient
import pandas as pd

from app.main import app, cleanup_generated_storage_before_startup
from app.database import SessionLocal
from app.models import DatasetRecord, DriftBatchRecord, DriftMonitorRecord, ExperimentRecord, PredictionRecord
from app.services import register_dataset_file
from app.rul import build_rul_target
from app.core.config import DRIFT_FEED_DIR, REPORTS_DIR, UPLOADED_DATA_DIR

@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def artifact_cleanup():
    experiment_ids = []
    report_names = []
    dataset_ids = []
    yield experiment_ids, report_names, dataset_ids
    db = SessionLocal()
    model_paths = []
    try:
        for experiment_id in experiment_ids:
            experiment = db.query(ExperimentRecord).filter(ExperimentRecord.id == experiment_id).first()
            if experiment is not None:
                if experiment.model_path:
                    model_paths.append(Path(experiment.model_path))
                db.query(PredictionRecord).filter(PredictionRecord.experiment_id == experiment_id).delete()
                db.delete(experiment)
        for dataset_id in dataset_ids:
            db.query(DriftBatchRecord).filter(DriftBatchRecord.dataset_id == dataset_id).delete()
            db.query(DriftMonitorRecord).filter(DriftMonitorRecord.dataset_id == dataset_id).delete()
            db.query(DatasetRecord).filter(DatasetRecord.id == dataset_id).delete()
        db.commit()
    finally:
        db.close()
    for model_path in model_paths:
        model_path.unlink(missing_ok=True)
    for report_name in report_names:
        (REPORTS_DIR / report_name).unlink(missing_ok=True)
    for dataset_id in dataset_ids:
        feed_directory = DRIFT_FEED_DIR / str(dataset_id)
        if feed_directory.is_dir():
            for batch_path in feed_directory.glob("*.csv"):
                batch_path.unlink(missing_ok=True)
            feed_directory.rmdir()


def test_health(client) -> None:
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_overview_has_key_stats(client) -> None:
    response = client.get("/api/overview")
    assert response.status_code == 200
    body = response.json()
    assert "active_dataset" in body
    assert "total_records" in body
    assert "feature_count" in body
    assert "target_distribution" in body


def test_existing_dataset_registration_refreshes_feature_count(client) -> None:
    official = next(dataset for dataset in client.get("/api/datasets").json() if dataset["source"] == "official")
    db = SessionLocal()
    try:
        record = db.query(DatasetRecord).filter(DatasetRecord.id == official["id"]).first()
        assert record is not None
        record.feature_count = 11
        db.commit()
        file_path = record.file_path
        dataset_name = record.name
        dataset_source = record.source
    finally:
        db.close()

    refreshed = register_dataset_file(file_path, dataset_name, dataset_source)

    assert refreshed.feature_count == 6
    assert refreshed.row_count == 10000


def test_training_endpoint_runs(client, artifact_cleanup) -> None:
    response = client.post(
        "/api/train",
        json={"algorithm": "logistic_regression"},
    )
    assert response.status_code == 200
    body = response.json()
    artifact_cleanup[0].append(body["experiment_id"])
    assert body["status"] == "completed"
    assert body["feature_set"] == "baseline"
    assert "metrics" in body
    assert "TWF" not in body["feature_columns"]
    assert "Machine failure" not in body["feature_columns"]

    datasets = client.get("/api/datasets").json()
    evaluation = client.post(
        "/api/evaluate",
        params={"experiment_id": body["experiment_id"], "dataset_id": datasets[0]["id"]},
    )
    assert evaluation.status_code == 200
    assert evaluation.json()["evaluation_split"] == "held_out_test"
    assert evaluation.json()["row_count"] < datasets[0]["row_count"]
    assert {"f2_score", "specificity", "false_negative_rate"} <= evaluation.json()["metrics"].keys()

    prediction = client.post(
        "/api/predict",
        json={
            "Type": "M",
            "Air temperature": 300,
            "Process temperature": 310,
            "Rotational speed": 1500,
            "Torque": 40,
            "Tool wear": 150,
            "dataset_id": datasets[0]["id"],
            "experiment_id": body["experiment_id"],
        },
    )
    assert prediction.status_code == 200
    assert "failure_probability" in prediction.json()
    assert prediction.json()["experiment_id"] == body["experiment_id"]
    assert prediction.json()["model_used"] == body["algorithm"]
    assert client.get("/api/predictions").json()

    mismatched_dataset = next(dataset for dataset in datasets if dataset["id"] != datasets[0]["id"])
    mismatch = client.post(
        "/api/predict",
        json={
            "dataset_id": mismatched_dataset["id"],
            "experiment_id": body["experiment_id"],
        },
    )
    assert mismatch.status_code == 409


def test_ai4i_engineered_training_persists_mode_and_supports_inference(client, artifact_cleanup) -> None:
    dataset = next(
        item for item in client.get("/api/datasets").json()
        if item["source"] == "official"
    )
    response = client.post(
        "/api/train",
        json={
            "dataset_id": dataset["id"],
            "algorithm": "decision_tree",
            "feature_set": "ai4i_engineered_v1",
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    artifact_cleanup[0].append(body["experiment_id"])
    assert body["feature_set"] == "ai4i_engineered_v1"
    assert body["feature_columns"] == [
        "Type",
        "Air temperature",
        "Process temperature",
        "Rotational speed",
        "Torque",
        "Tool wear",
    ]

    experiment = next(
        item for item in client.get("/api/experiments").json()
        if item["id"] == body["experiment_id"]
    )
    assert experiment["parameters"]["feature_set"] == "ai4i_engineered_v1"

    prediction = client.post(
        "/api/predict",
        json={
            "Type": "M",
            "Air temperature": 300,
            "Process temperature": 310,
            "Rotational speed": 1500,
            "Torque": 40,
            "Tool wear": 150,
            "dataset_id": dataset["id"],
            "experiment_id": body["experiment_id"],
        },
    )
    assert prediction.status_code == 200, prediction.text
    assert 0 <= prediction.json()["failure_probability"] <= 1

    evaluation = client.post(
        "/api/evaluate",
        params={"experiment_id": body["experiment_id"], "dataset_id": dataset["id"]},
    )
    assert evaluation.status_code == 200, evaluation.text
    assert evaluation.json()["evaluation_split"] == "held_out_test"


def test_rul_status_is_fail_closed(client) -> None:
    response = client.get("/api/rul/status")
    assert response.status_code == 200
    body = response.json()
    assert body["available"] is False
    assert body["estimate"] is None
    assert "RUL unavailable" in body["message"]


def test_preprocessing_endpoint(client) -> None:
    preprocessing = client.get("/api/preprocessing")
    assert preprocessing.status_code == 200
    assert "feature_columns" in preprocessing.json()

def test_upload_rejects_unrelated_csv_schema(client) -> None:
    response = client.post(
        "/api/datasets/upload",
        files={"file": ("unrelated.csv", b"name,value\nsample,1\n", "text/csv")},
    )
    assert response.status_code == 422


def test_generated_storage_cleanup_preserves_database_and_uploads(tmp_path, monkeypatch) -> None:
    import app.main as main_module

    database_path = tmp_path / "ml_platform.db"
    database_path.write_bytes(b"database")
    uploaded_dir = tmp_path / "Uploaded files"
    uploaded_dir.mkdir()
    (uploaded_dir / "dataset.csv").write_bytes(b"keep")

    backup_dir = tmp_path / "backups"
    drift_dir = tmp_path / "drift_feed"
    training_dir = tmp_path / "training_sets"
    artifact_dir = tmp_path / "artifacts"
    report_dir = tmp_path / "reports"
    for directory in (backup_dir, drift_dir, training_dir, artifact_dir, report_dir):
        directory.mkdir()

    (backup_dir / "old.sqlite3").write_bytes(b"backup")
    (drift_dir / "old.json").write_bytes(b"drift")
    (training_dir / "old.csv").write_bytes(b"training")
    (artifact_dir / "old.joblib").write_bytes(b"artifact")
    (report_dir / "old.json").write_bytes(b"report")
    old_timestamp = __import__("time").time() - 31 * 24 * 60 * 60
    os.utime(artifact_dir / "old.joblib", (old_timestamp, old_timestamp))
    os.utime(report_dir / "old.json", (old_timestamp, old_timestamp))

    monkeypatch.setattr(main_module, "DATABASE_PATH", database_path)
    monkeypatch.setattr(main_module, "DATABASE_BACKUP_DIR", backup_dir)
    monkeypatch.setattr(main_module, "DRIFT_FEED_DIR", drift_dir)
    monkeypatch.setattr(main_module, "ARTIFACTS_DIR", artifact_dir)
    monkeypatch.setattr(main_module, "REPORTS_DIR", report_dir)
    monkeypatch.setattr(main_module, "TRAINING_DATA_DIR", training_dir)
    monkeypatch.setattr(main_module, "RAILWAY_ENVIRONMENT", True)
    monkeypatch.setattr(main_module, "LOW_DISK_SPACE_WARNING_BYTES", 50 * 1024 * 1024)
    monkeypatch.setattr(
        main_module.shutil,
        "disk_usage",
        lambda _: type("DiskUsage", (), {"free": 49 * 1024 * 1024})(),
    )

    removed = main_module.cleanup_generated_storage_before_startup()

    assert removed > 0
    assert database_path.read_bytes() == b"database"
    assert (uploaded_dir / "dataset.csv").read_bytes() == b"keep"
    assert not (backup_dir / "old.sqlite3").exists()
    assert not (drift_dir / "old.json").exists()
    assert (training_dir / "old.csv").exists()
    assert not (artifact_dir / "old.joblib").exists()
    assert not (report_dir / "old.json").exists()


def test_generated_storage_cleanup_is_disabled_for_localhost(tmp_path, monkeypatch) -> None:
    import app.main as main_module

    backup_dir = tmp_path / "backups"
    drift_dir = tmp_path / "drift_feed"
    training_dir = tmp_path / "training_sets"
    artifact_dir = tmp_path / "artifacts"
    report_dir = tmp_path / "reports"
    for directory in (backup_dir, drift_dir, training_dir, artifact_dir, report_dir):
        directory.mkdir()

    (backup_dir / "local.sqlite3").write_bytes(b"backup")
    (drift_dir / "local.json").write_bytes(b"drift")
    (training_dir / "local.csv").write_bytes(b"training")
    (artifact_dir / "local.joblib").write_bytes(b"artifact")
    (report_dir / "local.json").write_bytes(b"report")

    monkeypatch.setattr(main_module, "RAILWAY_ENVIRONMENT", False)
    monkeypatch.setattr(main_module, "DATABASE_BACKUP_DIR", backup_dir)
    monkeypatch.setattr(main_module, "DRIFT_FEED_DIR", drift_dir)
    monkeypatch.setattr(main_module, "ARTIFACTS_DIR", artifact_dir)
    monkeypatch.setattr(main_module, "REPORTS_DIR", report_dir)
    monkeypatch.setattr(main_module, "TRAINING_DATA_DIR", training_dir)

    removed = main_module.cleanup_generated_storage_before_startup()

    assert removed == 0
    assert (backup_dir / "local.sqlite3").exists()
    assert (drift_dir / "local.json").exists()
    assert (training_dir / "local.csv").exists()
    assert (artifact_dir / "local.joblib").exists()
    assert (report_dir / "local.json").exists()


def test_generated_storage_cleanup_removes_recent_artifacts_when_still_full(tmp_path, monkeypatch) -> None:
    import app.main as main_module

    database_path = tmp_path / "ml_platform.db"
    database_path.write_bytes(b"database")
    backup_dir = tmp_path / "backups"
    drift_dir = tmp_path / "drift_feed"
    training_dir = tmp_path / "training_sets"
    artifact_dir = tmp_path / "artifacts"
    report_dir = tmp_path / "reports"
    for directory in (backup_dir, drift_dir, training_dir, artifact_dir, report_dir):
        directory.mkdir()

    (artifact_dir / "recent.joblib").write_bytes(b"artifact")
    (report_dir / "recent.json").write_bytes(b"report")

    monkeypatch.setattr(main_module, "DATABASE_PATH", database_path)
    monkeypatch.setattr(main_module, "DATABASE_BACKUP_DIR", backup_dir)
    monkeypatch.setattr(main_module, "DRIFT_FEED_DIR", drift_dir)
    monkeypatch.setattr(main_module, "ARTIFACTS_DIR", artifact_dir)
    monkeypatch.setattr(main_module, "REPORTS_DIR", report_dir)
    monkeypatch.setattr(main_module, "TRAINING_DATA_DIR", training_dir)
    monkeypatch.setattr(main_module, "RAILWAY_ENVIRONMENT", True)
    monkeypatch.setattr(main_module, "LOW_DISK_SPACE_WARNING_BYTES", 50 * 1024 * 1024)
    monkeypatch.setattr(
        main_module.shutil,
        "disk_usage",
        lambda _: type("DiskUsage", (), {"free": 49 * 1024 * 1024})(),
    )

    removed = main_module.cleanup_generated_storage_before_startup()

    assert removed > 0
    assert database_path.read_bytes() == b"database"
    assert not (artifact_dir / "recent.joblib").exists()
    assert not (report_dir / "recent.json").exists()


@pytest.mark.parametrize("delimiter", [",", "\t"])
def test_upload_accepts_txt_tabular_files(client, delimiter) -> None:
    filename = f"tabular-{uuid4().hex}.txt"
    uploaded_path = UPLOADED_DATA_DIR / filename
    dataset_id = None
    rows = [delimiter.join(("machine_id", "timestamp", "vibration"))]
    rows.extend(
        delimiter.join(("A", f"2025-01-{day:02d}", str(day * 0.1)))
        for day in range(1, 25)
    )
    try:
        response = client.post(
            "/api/datasets/upload",
            files={"file": (filename, "\n".join(rows).encode(), "text/plain")},
        )
        assert response.status_code == 200, response.text
        dataset_id = response.json()["id"]
        assert uploaded_path.exists()
        assert response.json()["name"].endswith(".txt")
    finally:
        if dataset_id is not None:
            db = SessionLocal()
            try:
                record = db.query(DatasetRecord).filter(DatasetRecord.id == dataset_id).first()
                if record is not None:
                    db.delete(record)
                    db.commit()
            finally:
                db.close()
        uploaded_path.unlink(missing_ok=True)


def test_headerless_cmapss_whitespace_text_is_scanned() -> None:
    from app.services import scan_dataset_file

    filename = UPLOADED_DATA_DIR / f"cmapss-{uuid4().hex}.txt"
    rows = ["1 1 " + " ".join(["100.0"] * 24)]
    rows.extend(
        f"{unit} {cycle} " + " ".join([f"{cycle * 0.01:.2f}" for _ in range(24)])
        for unit in range(1, 3)
        for cycle in range(1, 11)
    )
    filename.write_text("\n".join(rows), encoding="utf-8")
    try:
        result = scan_dataset_file(filename, dataset_name="train_FD001.txt")
        assert result["row_count"] == 21
        assert result["feature_count"] > 0
        assert result["asset_column"] == "unit_number"
        assert result["time_column"] == "time_in_cycles"
        assert result["task_type"] == "rul_candidate"
        assert result["rul_schema"]["target_strategy"] == "run_to_failure_endpoints"
    finally:
        filename.unlink(missing_ok=True)


def test_cmapss_run_to_failure_dataset_trains_rul_model(client, artifact_cleanup) -> None:
    filename = "train_FD001.txt"
    created_upload_path: Path | None = None
    dataset_id = None
    rows = []
    for unit in range(1, 11):
        for cycle in range(1, 31):
            sensors = [f"{cycle * sensor * 0.01 + unit * 0.001:.4f}" for sensor in range(1, 22)]
            rows.append(
                f"{unit} {cycle} 0.1 0.2 100.0 " + " ".join(sensors)
            )
    try:
        upload = client.post(
            "/api/datasets/upload",
            files={"file": (filename, "\n".join(rows).encode(), "text/plain")},
        )
        assert upload.status_code == 200, upload.text
        dataset = upload.json()
        dataset_id = dataset["id"]
        created_upload_path = UPLOADED_DATA_DIR / dataset["name"]
        artifact_cleanup[2].append(dataset_id)
        assert dataset["task_type"] == "rul_candidate"
        registered = next(
            item for item in client.get("/api/datasets").json()
            if item["id"] == dataset_id
        )
        assert registered["rul_schema"]["target_strategy"] == "run_to_failure_endpoints"

        training = client.post(
            "/api/rul/train",
            json={
                "dataset_id": dataset_id,
                "asset_column": "unit_number",
                "time_column": "time_in_cycles",
                "target_unit": "cycles",
                "derive_from_run_to_failure": True,
            },
        )
        assert training.status_code == 200, training.text
        result = training.json()
        artifact_cleanup[0].append(result["experiment_id"])
        assert result["task_type"] == "rul_regression"
        assert result["target_unit"] == "cycles"
        assert result["metrics"]["test_rows"] > 0
    finally:
        if created_upload_path is not None:
            created_upload_path.unlink(missing_ok=True)


def test_upload_rejects_endpoint_derivation_for_unverified_dataset(client, artifact_cleanup) -> None:
    filename = f"partial-history-{uuid4().hex}.txt"
    uploaded_path = UPLOADED_DATA_DIR / filename
    rows = ["machine_id cycle sensor"]
    rows.extend(f"unit-{unit} {cycle} {cycle * 0.1}" for unit in range(1, 7) for cycle in range(1, 8))
    dataset_id = None
    try:
        upload = client.post(
            "/api/datasets/upload",
            files={"file": (filename, "\n".join(rows).encode(), "text/plain")},
        )
        assert upload.status_code == 200, upload.text
        dataset_id = upload.json()["id"]
        response = client.post(
            "/api/rul/train",
            json={
                "dataset_id": dataset_id,
                "asset_column": "machine_id",
                "time_column": "cycle",
                "target_unit": "cycles",
                "derive_from_run_to_failure": True,
            },
        )
        assert response.status_code == 422
        assert "recognized NASA C-MAPSS" in response.json()["detail"]
    finally:
        if dataset_id is not None:
            db = SessionLocal()
            try:
                record = db.query(DatasetRecord).filter(DatasetRecord.id == dataset_id).first()
                if record is not None:
                    db.delete(record)
                    db.commit()
            finally:
                db.close()
        uploaded_path.unlink(missing_ok=True)


def test_upload_accepts_failure_label_dataset_and_preserves_filename(client) -> None:
    filename = f"failure-classification-{uuid4().hex}.csv"
    uploaded_path = UPLOADED_DATA_DIR / filename
    dataset_id = None
    try:
        response = client.post(
            "/api/datasets/upload",
            files={
                "file": (
                    filename,
                    (
                        b"machine_id,sensor_value,failure_label\n"
                        b"A,1,0\nB,2,1\nC,,0\nD,4,1\nE,5,0\nF,6,1\nG,7,0\nH,8,1\n"
                    ),
                    "text/csv",
                )
            },
        )
        assert response.status_code == 200
        body = response.json()
        dataset_id = body["id"]
        assert body["name"] == filename
        assert body["target_column"] == "failure_label"
        assert body["row_count"] == 8
        assert body["validation_status"] == "validated"
        assert "failure_prediction" in body["capabilities"]
        assert uploaded_path.exists()
    finally:
        db = SessionLocal()
        try:
            if dataset_id is not None:
                record = db.query(DatasetRecord).filter(DatasetRecord.id == dataset_id).first()
                if record is not None:
                    db.delete(record)
                    db.commit()
        finally:
            db.close()
        uploaded_path.unlink(missing_ok=True)


def test_upload_uses_binary_anomaly_flag_when_machine_status_is_categorical(client) -> None:
    filename = f"smart-manufacturing-{uuid4().hex}.csv"
    uploaded_path = UPLOADED_DATA_DIR / filename
    dataset_id = None
    rows = ["timestamp,machine_id,temperature,vibration,machine_status,anomaly_flag"]
    rows.extend(
        f"2025-01-{day:02d}T00:00:00Z,M-{day},{20 + day * 0.1},{0.5 + day * 0.01},"
        f"{'fault' if day % 6 == 0 else 'running'},{int(day % 2 == 0)}"
        for day in range(1, 25)
    )
    try:
        response = client.post(
            "/api/datasets/upload",
            files={"file": (filename, "\n".join(rows).encode(), "text/csv")},
        )
        assert response.status_code == 200, response.text
        body = response.json()
        dataset_id = body["id"]
        assert body["target_column"] == "anomaly_flag"
        assert body["task_type"] == "classification"
        assert body["feature_count"] == 2
        assert "failure_prediction" in body["capabilities"]
        assert uploaded_path.exists()
    finally:
        db = SessionLocal()
        try:
            if dataset_id is not None:
                record = db.query(DatasetRecord).filter(DatasetRecord.id == dataset_id).first()
                if record is not None:
                    db.delete(record)
                    db.commit()
        finally:
            db.close()
        uploaded_path.unlink(missing_ok=True)


def test_upload_accepts_chronological_unlabeled_sensor_data(client, artifact_cleanup) -> None:
    filename = f"sensor-series-{uuid4().hex}.csv"
    uploaded_path = UPLOADED_DATA_DIR / filename
    dataset_id = None
    rows = ["asset_id,timestamp,vibration"]
    rows.extend(f"asset-a,2025-01-{day:02d}T00:00:00Z,{day * 0.1}" for day in range(1, 25))
    try:
        response = client.post(
            "/api/datasets/upload",
            files={"file": (filename, "\n".join(rows).encode(), "text/csv")},
        )
        assert response.status_code == 200
        body = response.json()
        dataset_id = body["id"]
        assert body["task_type"] == "time_series"
        assert "forecasting_data" in body["capabilities"]
        assert uploaded_path.exists()
        overview = client.get(f"/api/overview?dataset_id={dataset_id}")
        assert overview.status_code == 200
        assert overview.json()["target_distribution"] == {}
        preprocessing = client.get(f"/api/preprocessing?dataset_id={dataset_id}")
        assert preprocessing.status_code == 200
        training = client.post("/api/train", json={"dataset_id": dataset_id})
        assert training.status_code == 422
    finally:
        db = SessionLocal()
        try:
            if dataset_id is not None:
                record = db.query(DatasetRecord).filter(DatasetRecord.id == dataset_id).first()
                if record is not None:
                    db.delete(record)
                    db.commit()
        finally:
            db.close()
        uploaded_path.unlink(missing_ok=True)


def test_rul_candidate_is_detected_but_remains_unavailable(client) -> None:
    filename = f"rul-candidate-{uuid4().hex}.csv"
    uploaded_path = UPLOADED_DATA_DIR / filename
    dataset_id = None
    rows = ["machine_id,timestamp_utc,rul_hours,failure_timestamp_utc,vibration"]
    rows.extend(
        f"machine-a,2025-01-{day:02d}T00:00:00Z,{25 - day},2025-01-26T00:00:00Z,{day * 0.1}"
        for day in range(1, 25)
    )
    try:
        response = client.post(
            "/api/datasets/upload",
            files={"file": (filename, "\n".join(rows).encode(), "text/csv")},
        )
        assert response.status_code == 200
        body = response.json()
        dataset_id = body["id"]
        assert body["task_type"] == "rul_candidate"
        assert "rul_data_candidate" in body["capabilities"]
        assert body["target_column"] == "rul_hours"
        status = client.get(f"/api/rul/status?dataset_id={dataset_id}")
        assert status.status_code == 200
        assert status.json()["available"] is False
        assert status.json()["estimate"] is None
    finally:
        db = SessionLocal()
        try:
            if dataset_id is not None:
                record = db.query(DatasetRecord).filter(DatasetRecord.id == dataset_id).first()
                if record is not None:
                    db.delete(record)
                    db.commit()
        finally:
            db.close()
        uploaded_path.unlink(missing_ok=True)


def test_rul_training_supports_configured_columns_and_predicts(client, artifact_cleanup) -> None:
    filename = f"custom-rul-{uuid4().hex}.csv"
    uploaded_path = UPLOADED_DATA_DIR / filename
    prediction_filename = f"custom-rul-partial-{uuid4().hex}.csv"
    prediction_path = UPLOADED_DATA_DIR / prediction_filename
    dataset_id = None
    prediction_dataset_id = None
    try:
        rows = ["unit_code,run_step,remaining_life_h,failure_event,sensor_temp,load_pct"]
        for asset_index in range(8):
            for step in range(32):
                rows.append(
                    f"unit-{asset_index},{step},{31 - step},{int(step == 30)},"
                    f"{20 + asset_index + step * 0.3:.2f},{60 + asset_index * 0.2 + step * 0.1:.2f}"
                )
        response = client.post(
            "/api/datasets/upload",
            files={"file": (filename, "\n".join(rows).encode(), "text/csv")},
        )
        assert response.status_code == 200
        dataset_id = response.json()["id"]
        artifact_cleanup[2].append(dataset_id)

        configuration = client.put(
            f"/api/datasets/{dataset_id}/configuration",
            json={
                "column_roles": {
                    "unit_code": "machine_identifier",
                    "run_step": "timestamp",
                    "remaining_life_h": "rul_target",
                    "failure_event": "failure_label",
                    "sensor_temp": "sensor",
                    "load_pct": "operating_condition",
                },
                "positive_class": "1",
                "negative_class": "0",
                "rul_unit": "hours",
            },
        )
        assert configuration.status_code == 200, configuration.text

        training = client.post(
            "/api/rul/train",
            json={
                "dataset_id": dataset_id,
                "asset_column": "unit_code",
                "time_column": "run_step",
                "target_column": "remaining_life_h",
                "target_unit": "hours",
                "algorithm": "random_forest_regressor",
            },
        )
        assert training.status_code == 200, training.text
        result = training.json()
        artifact_cleanup[0].append(result["experiment_id"])
        assert result["status"] == "completed"
        assert result["metrics"]["test_mae"] < result["metrics"]["baseline_test_mae"]
        assert result["target_unit"] == "hours"
        assert result["validation"]["test_asset_count"] >= 1

        prediction = client.post(
            "/api/rul/predict",
            json={
                "dataset_id": dataset_id,
                "experiment_id": result["experiment_id"],
                "feature_values": {"sensor_temp": 26.5, "load_pct": 62.5},
            },
        )
        assert prediction.status_code == 200, prediction.text
        assert prediction.json()["estimate"] >= 0
        assert prediction.json()["unit"] == "hours"
        assert prediction.json()["advisory"] is True

        partial_rows = ["unit_code,run_step,sensor_temp,load_pct"]
        for asset_index in range(4):
            for step in range(5):
                partial_rows.append(
                    f"future-{asset_index},{step},{22 + asset_index + step * 0.4:.2f},"
                    f"{61 + asset_index * 0.3 + step * 0.2:.2f}"
                )
        partial_upload = client.post(
            "/api/datasets/upload",
            files={"file": (prediction_filename, "\n".join(partial_rows).encode(), "text/csv")},
        )
        assert partial_upload.status_code == 200, partial_upload.text
        prediction_dataset_id = partial_upload.json()["id"]
        artifact_cleanup[2].append(prediction_dataset_id)

        future = client.post(
            "/api/rul/predict/dataset",
            json={
                "dataset_id": prediction_dataset_id,
                "experiment_id": result["experiment_id"],
            },
        )
        assert future.status_code == 200, future.text
        future_result = future.json()
        assert future_result["prediction_count"] == 4
        assert {item["asset_id"] for item in future_result["predictions"]} == {
            "future-0",
            "future-1",
            "future-2",
            "future-3",
        }
        assert {item["current_time"] for item in future_result["predictions"]} == {4}
        assert all(item["estimate"] >= 0 for item in future_result["predictions"])
        assert [item["estimate"] for item in future_result["predictions"]] == sorted(
            item["estimate"] for item in future_result["predictions"]
        )

        historical_tail = client.post(
            "/api/rul/predict/dataset-tail",
            json={"dataset_id": dataset_id, "experiment_id": result["experiment_id"]},
        )
        assert historical_tail.status_code == 200, historical_tail.text
        historical_result = historical_tail.json()
        assert historical_result["estimate_source"] == "historical_dataset_tail"
        assert historical_result["evaluation_scope"] == "held_out_test_assets"
        assert historical_result["current_machine_estimate"] is False
        assert historical_result["prediction_count"] == result["metrics"]["test_asset_count"]
        assert all(item["current_time"] == 29 for item in historical_result["predictions"])
        assert historical_result["unit"] == "hours"
        assert historical_result["median_estimate"] >= 0

        same_dataset = client.post(
            "/api/rul/predict/dataset",
            json={"dataset_id": dataset_id, "experiment_id": result["experiment_id"]},
        )
        assert same_dataset.status_code == 409

        status = client.get(f"/api/rul/status?dataset_id={dataset_id}")
        assert status.status_code == 200
        assert status.json()["available"] is True
        assert status.json()["asset_column"] == "unit_code"
        assert status.json()["time_column"] == "run_step"
        assert status.json()["feature_columns"] == ["sensor_temp", "load_pct"]
        assert status.json()["estimate"] is None
        assert "not a current-machine estimate" in status.json()["reason"]
    finally:
        uploaded_path.unlink(missing_ok=True)
        prediction_path.unlink(missing_ok=True)


def test_rul_target_can_be_derived_from_failure_timestamps() -> None:
    rows = []
    for asset_index in range(5):
        for hour in range(3):
            rows.append(
                {
                    "asset": f"asset-{asset_index}",
                    "timestamp": f"2025-01-01T{hour:02d}:00:00Z",
                    "failure_time": "2025-01-01T02:00:00Z",
                }
            )
    frame = pd.DataFrame(rows)

    target = build_rul_target(
        frame,
        asset_column="asset",
        time_column="timestamp",
        target_column=None,
        failure_time_column="failure_time",
        target_unit="hours",
    )

    assert target.tolist() == [2.0, 1.0, 0.0] * 5


def test_anomaly_and_forecasting_and_dataset_analysis_endpoints(client) -> None:
    filename = f"analytics-{uuid4().hex}.csv"
    uploaded_path = UPLOADED_DATA_DIR / filename
    dataset_id = None
    rows = ["asset_id,timestamp,vibration,temperature"]
    for day in range(1, 31):
        rows.append(
            f"A,2025-01-{day:02d}T00:00:00Z,{day * 0.2:.1f},{20 + day * 0.1:.1f}"
        )
    try:
        upload = client.post(
            "/api/datasets/upload",
            files={"file": (filename, "\n".join(rows).encode(), "text/csv")},
        )
        assert upload.status_code == 200, upload.text
        dataset_id = upload.json()["id"]

        analysis = client.get(f"/api/datasets/{dataset_id}/analysis")
        assert analysis.status_code == 200
        analysis_body = analysis.json()
        assert "failure_prediction" in analysis_body["capabilities"]
        assert "anomaly_detection" in analysis_body["capabilities"]
        assert "time_series_forecasting" in analysis_body["capabilities"]

    finally:
        db = SessionLocal()
        try:
            if dataset_id is not None:
                record = db.query(DatasetRecord).filter(DatasetRecord.id == dataset_id).first()
                if record is not None:
                    db.delete(record)
                    db.commit()
        finally:
            db.close()
        uploaded_path.unlink(missing_ok=True)
