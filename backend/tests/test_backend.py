import io
import json
import sys
import zipfile
from pathlib import Path
from uuid import uuid4

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient
import pandas as pd

from app.main import app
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
    model_report = body["model_report"]
    artifact_cleanup[1].append(Path(model_report["report_path"]).name)
    assert body["status"] == "completed"
    assert "metrics" in body
    report_file = REPORTS_DIR / Path(model_report["report_path"]).name
    assert report_file.is_file()
    report_content = json.loads(report_file.read_text(encoding="utf-8"))
    assert report_content["model"]["experiment_id"] == body["experiment_id"]
    assert report_content["model"]["task_type"] == "classification"
    regenerated_report = client.post(f"/api/experiments/{body['experiment_id']}/report")
    assert regenerated_report.status_code == 200
    assert regenerated_report.json()["report_path"] == model_report["report_path"]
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


def test_rul_status_is_fail_closed(client) -> None:
    response = client.get("/api/rul/status")
    assert response.status_code == 200
    body = response.json()
    assert body["available"] is False
    assert body["estimate"] is None
    assert "RUL unavailable" in body["message"]


def test_preprocessing_and_compare_endpoints(client) -> None:
    preprocessing = client.get("/api/preprocessing")
    assert preprocessing.status_code == 200
    assert "feature_columns" in preprocessing.json()

    comparison = client.post("/api/compare")
    assert comparison.status_code == 200
    compare_body = comparison.json()
    assert "winner" in compare_body
    assert compare_body["results"]


def test_explainability_and_report_endpoints(client, artifact_cleanup) -> None:
    explanation = client.get("/api/explainability")
    assert explanation.status_code == 200
    assert "top_features" in explanation.json()

    report = client.post("/api/report")
    assert report.status_code == 200
    body = report.json()
    artifact_cleanup[1].append(Path(body["report_path"]).name)
    assert "report_path" in body
    assert "summary" in body
    assert 0 <= body["summary"]["observed_failure_prevalence_percent"] <= 100


def test_upload_rejects_unrelated_csv_schema(client) -> None:
    response = client.post(
        "/api/datasets/upload",
        files={"file": ("unrelated.csv", b"name,value\nsample,1\n", "text/csv")},
    )
    assert response.status_code == 422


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


def test_cmapss_drift_profile_reads_whitespace_sensors() -> None:
    from types import SimpleNamespace

    from app.drift import _build_reference_profile

    filename = UPLOADED_DATA_DIR / f"train_FD001-{uuid4().hex}.txt"
    columns = [
        "unit_number",
        "time_in_cycles",
        "operational_setting_1",
        "operational_setting_2",
        "operational_setting_3",
        *[f"sensor_{index}" for index in range(1, 22)],
    ]
    rows = [
        f"{unit} {cycle} 0.1 0.2 100.0 "
        + " ".join(f"{unit * cycle * sensor / 100:.3f}" for sensor in range(1, 22))
        for unit in range(1, 4)
        for cycle in range(1, 11)
    ]
    filename.write_text("\n".join(rows), encoding="utf-8")
    try:
        dataset = SimpleNamespace(
            id=999,
            name="train_FD001.txt",
            file_path=str(filename),
            rul_schema_json='{"asset_column":"unit_number","time_column":"time_in_cycles","target_strategy":"run_to_failure_endpoints"}',
            target_column=None,
            fingerprint=None,
        )
        _, profile = _build_reference_profile(dataset)
        features = profile["feature_profiles"]
        assert len(features) == 24
        assert "unit_number" not in features
        assert "time_in_cycles" not in features
        assert "sensor_1" in features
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
        artifact_cleanup[1].append(Path(result["model_report"]["report_path"]).name)
        assert result["task_type"] == "rul_regression"
        assert result["target_unit"] == "cycles"
        assert result["metrics"]["test_rows"] > 0
        report_file = REPORTS_DIR / Path(result["model_report"]["report_path"]).name
        report_content = json.loads(report_file.read_text(encoding="utf-8"))
        assert report_content["model"]["task_type"] == "rul_regression"
        assert report_content["validation"]["metrics"]["test_rows"] > 0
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


def test_upload_accepts_zip_containing_multiple_datasets(client) -> None:
    archive_name = f"datasets-{uuid4().hex}.zip"
    uploaded_names: list[str] = []
    dataset_ids: list[int] = []
    archive_bytes = io.BytesIO()
    with zipfile.ZipFile(archive_bytes, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(
            "batch-one.csv",
            "machine_id,timestamp,vibration\n"
            + "\n".join(
                f"A,2025-01-{day:02d},{day * 0.1}"
                for day in range(1, 25)
            ),
        )
        archive.writestr(
            "nested/batch-two.txt",
            "machine_id\ttimestamp\tvibration\n"
            + "\n".join(
                f"B\t2025-02-{day:02d}\t{day * 0.2}"
                for day in range(1, 25)
            ),
        )
        archive.writestr("ignored.pdf", b"%PDF-1.4 ignored")

    try:
        response = client.post(
            "/api/datasets/upload",
            files={"file": (archive_name, archive_bytes.getvalue(), "application/zip")},
        )
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["archive"] is True
        assert body["accepted_count"] == 2
        assert len(body["datasets"]) == 2
        for dataset in body["datasets"]:
            dataset_ids.append(dataset["id"])
            uploaded_names.append(dataset["name"])
            assert (UPLOADED_DATA_DIR / dataset["name"]).exists()
    finally:
        db = SessionLocal()
        try:
            for dataset_id in dataset_ids:
                record = db.query(DatasetRecord).filter(DatasetRecord.id == dataset_id).first()
                if record is not None:
                    db.delete(record)
            db.commit()
        finally:
            db.close()
        for name in uploaded_names:
            (UPLOADED_DATA_DIR / name).unlink(missing_ok=True)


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
        comparison = client.post(f"/api/compare?dataset_id={dataset_id}")
        assert comparison.status_code == 200
        assert comparison.json()["available"] is False
        training = client.post("/api/train", json={"dataset_id": dataset_id})
        assert training.status_code == 422
        report = client.post(f"/api/report?dataset_id={dataset_id}")
        assert report.status_code == 200
        artifact_cleanup[1].append(Path(report.json()["report_path"]).name)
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
        rows = ["unit_code,run_step,remaining_life_h,sensor_temp,load_pct"]
        for asset_index in range(8):
            for step in range(32):
                rows.append(
                    f"unit-{asset_index},{step},{31 - step},"
                    f"{20 + asset_index + step * 0.3:.2f},{60 + asset_index * 0.2 + step * 0.1:.2f}"
                )
        response = client.post(
            "/api/datasets/upload",
            files={"file": (filename, "\n".join(rows).encode(), "text/csv")},
        )
        assert response.status_code == 200
        dataset_id = response.json()["id"]
        artifact_cleanup[2].append(dataset_id)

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

        anomaly = client.post(
            "/api/anomaly/detect",
            params={"dataset_id": dataset_id, "contamination": 0.1},
        )
        assert anomaly.status_code == 200, anomaly.text
        anomaly_body = anomaly.json()
        assert anomaly_body["observations_analyzed"] == 30
        assert anomaly_body["model"] == "Isolation Forest"

        forecast = client.post(
            "/api/forecast/run",
            params={
                "dataset_id": dataset_id,
                "sensor_column": "vibration",
                "horizon": 5,
                "lag_count": 3,
                "machine_id": "A",
            },
        )
        assert forecast.status_code == 200, forecast.text
        forecast_body = forecast.json()
        assert forecast_body["model"] == "Lag-feature Random Forest"
        assert len(forecast_body["forecast"]) == 5
        assert "chronological holdout" in forecast_body["limitations"][1]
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


def test_drift_monitor_configures_all_rul_datasets_and_processes_each_batch_once(
    client, artifact_cleanup
) -> None:
    filename = f"drift-rul-{uuid4().hex}.csv"
    uploaded_path = UPLOADED_DATA_DIR / filename
    dataset_id = None
    rows = ["machine_id,cycle,rul_hours,vibration,load_pct"]
    for asset_index in range(8):
        for cycle in range(30):
            rows.append(
                f"unit-{asset_index},{cycle},{29 - cycle},"
                f"{1 + asset_index * 0.2 + cycle * 0.03:.3f},"
                f"{40 + asset_index + cycle * 0.1:.2f}"
            )

    try:
        upload = client.post(
            "/api/datasets/upload",
            files={"file": (filename, "\n".join(rows).encode(), "text/csv")},
        )
        assert upload.status_code == 200, upload.text
        dataset_id = upload.json()["id"]
        artifact_cleanup[2].append(dataset_id)

        configured = client.post("/api/drift/configure")
        assert configured.status_code == 200, configured.text
        result = configured.json()
        configured_ids = {dataset["dataset_id"] for dataset in result["datasets"]}
        assert dataset_id in configured_ids
        assert result["configured_count"] >= 1
        assert result["poll_interval_seconds"] == 60

        feed_directory = DRIFT_FEED_DIR / str(dataset_id)
        assert feed_directory.is_dir()
        batch_path = feed_directory / "batch-001.csv"
        batch_rows = ["vibration,load_pct"]
        batch_rows.extend("10000,1000" for _ in range(20))
        batch_path.write_text("\n".join(batch_rows), encoding="utf-8")

        checked = client.post("/api/drift/check")
        assert checked.status_code == 200, checked.text
        processed = next(
            item for item in checked.json()["processed_batches"]
            if item["dataset_id"] == dataset_id
        )
        assert processed["status"] == "drift_detected"
        assert set(processed["drifted_features"]) == {"vibration", "load_pct"}

        status = client.get("/api/drift/status")
        assert status.status_code == 200
        assert status.json()["available"] is True
        assert status.json()["candidate_count"] == status.json()["configured_count"]

        second_check = client.post("/api/drift/check")
        assert second_check.status_code == 200, second_check.text
        assert second_check.json()["processed_count"] == 0
        assert any(
            item["status"] == "already_processed"
            for item in second_check.json()["processed_batches"]
        )
    finally:
        uploaded_path.unlink(missing_ok=True)
