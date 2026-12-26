from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from uuid import uuid4

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.database import SessionLocal
from app.main import app
from app.models import DatasetRecord, ExperimentRecord, PredictionRecord, TrainingRecord
from app.training_records import run_recorded_training


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def cleanup():
    state = {"records": [], "experiments": [], "predictions": [], "model_paths": []}
    yield state
    db = SessionLocal()
    try:
        for prediction_id in state["predictions"]:
            prediction = db.query(PredictionRecord).filter(PredictionRecord.id == prediction_id).first()
            if prediction is not None:
                db.delete(prediction)
        for record_id in state["records"]:
            record = db.query(TrainingRecord).filter(TrainingRecord.id == record_id).first()
            if record is not None:
                db.delete(record)
        for experiment_id in state["experiments"]:
            experiment = db.query(ExperimentRecord).filter(ExperimentRecord.id == experiment_id).first()
            if experiment is not None:
                db.delete(experiment)
        db.commit()
    finally:
        db.close()
    for model_path in state["model_paths"]:
        Path(model_path).unlink(missing_ok=True)


def _record_by_job_id(client: TestClient, job_id: str) -> dict:
    response = client.get(
        "/api/records",
        params={"search": job_id, "page_size": 100},
    )
    assert response.status_code == 200, response.text
    matches = [
        item for item in response.json()["items"]
        if item["training_job_id"] == job_id
    ]
    assert len(matches) == 1
    return matches[0]


def test_training_records_are_idempotent_and_permanently_deleted_without_touching_models(
    client: TestClient,
    cleanup: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class RefreshSpy:
        refresh_calls = 0

        async def refresh(self) -> None:
            self.refresh_calls += 1

    refresh_spy = RefreshSpy()
    monkeypatch.setattr(app.state, "prediction_engine", refresh_spy)
    dataset = next(
        item for item in client.get("/api/datasets").json()
        if item["source"] == "official"
    )
    job_id = f"records-test-{uuid4().hex}"
    request_body = {
        "dataset_id": dataset["id"],
        "algorithm": "logistic_regression",
        "test_size": 0.2,
        "random_state": 42,
        "feature_set": "baseline",
    }
    response = client.post(
        "/api/train",
        json=request_body,
        headers={"Idempotency-Key": job_id},
    )
    assert response.status_code == 200, response.text
    training_result = response.json()
    experiment_id = training_result["experiment_id"]
    assert refresh_spy.refresh_calls == 1
    cleanup["experiments"].append(experiment_id)

    duplicate = client.post(
        "/api/train",
        json=request_body,
        headers={"Idempotency-Key": job_id},
    )
    assert duplicate.status_code == 200, duplicate.text
    assert duplicate.json() == training_result

    summary = _record_by_job_id(client, job_id)
    record_id = summary["id"]
    cleanup["records"].append(record_id)
    assert summary["status"] == "completed"
    assert summary["dataset_id"] == dataset["id"]
    assert summary["evaluation_metrics"] == training_result["metrics"]

    detail = client.get(f"/api/records/{record_id}")
    assert detail.status_code == 200
    detail_body = detail.json()
    assert detail_body["experiment_ids"] == [experiment_id]
    assert detail_body["selected_features"] == training_result["feature_columns"]
    assert "file_path" not in detail_body
    assert "model_path" not in detail_body

    saved = client.patch(
        f"/api/records/{record_id}/save",
        json={"is_saved": True},
    )
    assert saved.status_code == 200
    assert client.get(f"/api/records/{record_id}").json()["is_saved"] is True

    db = SessionLocal()
    try:
        experiment = db.query(ExperimentRecord).filter(ExperimentRecord.id == experiment_id).first()
        assert experiment is not None
        model_path = experiment.model_path
        cleanup["model_paths"].append(model_path)
        prediction = PredictionRecord(
            experiment_id=experiment_id,
            predicted_class=1,
            failure_probability=0.8,
            input_json="{}",
        )
        db.add(prediction)
        db.commit()
        db.refresh(prediction)
        cleanup["predictions"].append(prediction.id)
    finally:
        db.close()

    deleted = client.delete(f"/api/records/{record_id}")
    assert deleted.status_code == 200
    assert deleted.json()["deleted"] is True
    assert client.get(f"/api/records/{record_id}").status_code == 404
    assert client.get(
        "/api/records",
        params={"search": job_id, "page_size": 100},
    ).json()["total"] == 0

    db = SessionLocal()
    try:
        assert db.query(ExperimentRecord).filter(ExperimentRecord.id == experiment_id).first() is not None
        assert db.query(PredictionRecord).filter(PredictionRecord.id == cleanup["predictions"][0]).first() is not None
        assert db.query(DatasetRecord).filter(DatasetRecord.id == dataset["id"]).first() is not None
    finally:
        db.close()
    assert Path(model_path).is_file()


def test_failed_training_attempt_is_kept_with_error_details(
    client: TestClient,
    cleanup: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app.main as main_module

    def fail_training(*args, **kwargs):
        raise HTTPException(status_code=422, detail="Controlled validation failure.")

    monkeypatch.setattr(main_module, "train_model", fail_training)
    operations_datasets = client.get("/api/datasets?workflow_scope=operations")
    assert operations_datasets.status_code == 200, operations_datasets.text
    dataset_id = operations_datasets.json()[0]["id"]
    job_id = f"records-failure-{uuid4().hex}"
    response = client.post(
        "/api/train",
        json={"dataset_id": dataset_id, "algorithm": "logistic_regression"},
        headers={"Idempotency-Key": job_id},
    )
    assert response.status_code == 422
    record = _record_by_job_id(client, job_id)
    cleanup["records"].append(record["id"])
    assert record["status"] == "failed"
    detail = client.get(f"/api/records/{record['id']}").json()
    assert detail["error_details"] == "Controlled validation failure."
    assert detail["logs"][-1]["level"] == "error"


def test_rul_forecast_and_evaluation_routes_create_records(
    client: TestClient,
    cleanup: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app.main as main_module

    def fake_rul_training(request):
        return {
            "dataset_id": request.dataset_id,
            "experiment_id": 741,
            "algorithm": request.algorithm,
            "status": "completed",
            "target_column": request.target_column,
            "target_unit": request.target_unit,
            "feature_columns": ["sensor_temperature"],
            "metrics": {"test_mae": 3.2, "test_rmse": 4.1},
        }

    def fake_future_training(request):
        return {
            "dataset_id": request.dataset_id,
            "dataset_name": "records-test.csv",
            "target_column": "failure_event",
            "algorithm": request.algorithm,
            "horizons": [{
                "horizon": request.horizons[0],
                "horizon_unit": request.horizon_unit,
                "status": "completed",
                "experiment_id": 742,
                "metrics": {"test": {"brier_score": 0.12}},
                "feature_columns": ["sensor_temperature"],
            }],
        }

    monkeypatch.setattr(main_module, "train_rul_model", fake_rul_training)
    operations_datasets = client.get("/api/datasets?workflow_scope=operations")
    assert operations_datasets.status_code == 200, operations_datasets.text
    dataset_id = operations_datasets.json()[0]["id"]
    rul_key = f"records-rul-{uuid4().hex}"
    rul_response = client.post(
        "/api/rul/train",
        json={
            "dataset_id": dataset_id,
            "asset_column": "machine_id",
            "time_column": "cycle",
            "target_column": "RUL_cycles",
            "target_unit": "cycles",
            "algorithm": "random_forest_regressor",
        },
        headers={"Idempotency-Key": rul_key},
    )
    assert rul_response.status_code == 200, rul_response.text
    rul_record = _record_by_job_id(client, rul_key)
    cleanup["records"].append(rul_record["id"])
    assert rul_record["model_type"] == "rul_regression"
    assert rul_record["evaluation_metrics"]["test_mae"] == 3.2

    monkeypatch.setattr(main_module, "train_future_failure_forecasts", fake_future_training)
    forecast_key = f"records-forecast-{uuid4().hex}"
    forecast_response = client.post(
        "/api/failure-forecasts/train",
        json={
            "dataset_id": dataset_id,
            "algorithm": "logistic_regression",
            "horizons": [30],
            "horizon_unit": "cycles",
        },
        headers={"Idempotency-Key": forecast_key},
    )
    assert forecast_response.status_code == 200, forecast_response.text
    forecast_record = _record_by_job_id(client, forecast_key)
    cleanup["records"].append(forecast_record["id"])
    assert forecast_record["model_type"] == "future_failure_forecast"
    assert forecast_record["evaluation_metrics"]["horizons"][0]["metrics"]["test"]["brier_score"] == 0.12

    monkeypatch.setattr(
        main_module,
        "evaluate_model",
        lambda experiment_id, dataset_id: {
            "experiment_id": experiment_id,
            "dataset_id": dataset_id,
            "algorithm": "random_forest",
            "evaluation_split": "held_out_test",
            "metrics": {"accuracy": 0.91},
        },
    )
    evaluation_key = f"records-evaluation-{uuid4().hex}"
    evaluation_response = client.post(
        "/api/evaluate",
        params={"experiment_id": 743, "dataset_id": dataset_id},
        headers={"Idempotency-Key": evaluation_key},
    )
    assert evaluation_response.status_code == 200, evaluation_response.text
    evaluation_record = _record_by_job_id(client, evaluation_key)
    cleanup["records"].append(evaluation_record["id"])
    assert evaluation_record["model_type"] == "model_evaluation"
    assert evaluation_record["evaluation_metrics"]["accuracy"] == 0.91


def test_rerun_restores_original_mapping_and_is_idempotent(
    client: TestClient,
    cleanup: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app.records_api as records_module

    dataset = next(
        item for item in client.get("/api/datasets").json()
        if item["source"] == "official"
    )
    original_config = {
        "source_mode": "classification",
        "request": {
            "algorithm": "random_forest",
            "test_size": 0.3,
            "random_state": 99,
            "feature_set": "baseline",
        },
    }
    original_mapping = {
        "column_roles": {
            "Machine failure": "failure_label",
            "Air temperature": "sensor",
        },
        "target_mapping": {"positive": "1", "negative": "0"},
        "mapping_confirmed": True,
    }
    original_job_id = f"records-rerun-source-{uuid4().hex}"
    original_result = run_recorded_training(
        training_job_id=original_job_id,
        model_type="classification",
        algorithm="random_forest",
        dataset_id=dataset["id"],
        training_config=original_config,
        execute=lambda: {
            "dataset_id": dataset["id"],
            "status": "completed",
            "metrics": {"accuracy": 0.9},
        },
    )
    assert original_result["status"] == "completed"
    original = _record_by_job_id(client, original_job_id)
    cleanup["records"].append(original["id"])

    db = SessionLocal()
    try:
        record = db.query(TrainingRecord).filter(TrainingRecord.id == original["id"]).first()
        assert record is not None
        record.feature_mapping_json = json.dumps(original_mapping)
        db.commit()
    finally:
        db.close()

    calls = []

    def fake_train_model(dataset_id, algorithm, test_size, random_state, feature_set, *, configuration_override):
        calls.append(configuration_override)
        return {
            "dataset_id": dataset_id,
            "algorithm": algorithm,
            "status": "completed",
            "metrics": {"accuracy": 0.92},
        }

    monkeypatch.setattr(records_module, "train_model", fake_train_model)
    rerun_key = f"records-rerun-{uuid4().hex}"
    rerun_response = client.post(
        f"/api/records/{original['id']}/rerun",
        headers={"Idempotency-Key": rerun_key},
    )
    assert rerun_response.status_code == 200, rerun_response.text
    rerun_record = rerun_response.json()["record"]
    cleanup["records"].append(rerun_record["id"])
    assert rerun_record["parent_record_id"] == original["id"]
    assert calls == [original_mapping]

    duplicate = client.post(
        f"/api/records/{original['id']}/rerun",
        headers={"Idempotency-Key": rerun_key},
    )
    assert duplicate.status_code == 200
    assert duplicate.json()["record"]["id"] == rerun_record["id"]
    assert len(calls) == 1


def test_in_progress_training_is_visible_and_duplicate_job_is_rejected(
    client: TestClient,
    cleanup: dict,
) -> None:
    job_id = f"records-running-{uuid4().hex}"
    entered = Event()
    release = Event()

    def blocked_training() -> dict:
        entered.set()
        if not release.wait(timeout=10):
            raise RuntimeError("Training test timed out.")
        return {"status": "completed", "metrics": {"accuracy": 0.9}}

    training_config = {"source_mode": "test", "request": {"seed": 42}}
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(
            run_recorded_training,
            training_job_id=job_id,
            model_type="classification",
            algorithm="test_model",
            dataset_id=None,
            training_config=training_config,
            execute=blocked_training,
        )
        assert entered.wait(timeout=10)
        record = _record_by_job_id(client, job_id)
        cleanup["records"].append(record["id"])
        assert record["status"] == "in_progress"
        with pytest.raises(HTTPException) as duplicate:
            run_recorded_training(
                training_job_id=job_id,
                model_type="classification",
                algorithm="test_model",
                dataset_id=None,
                training_config=training_config,
                execute=lambda: pytest.fail("Duplicate job must not execute training."),
            )
        assert duplicate.value.status_code == 409
        release.set()
        assert future.result(timeout=10)["status"] == "completed"
    assert client.get(f"/api/records/{record['id']}").json()["status"] == "completed"


def test_bulk_save_compare_and_delete_affect_only_selected_records(
    client: TestClient,
    cleanup: dict,
) -> None:
    suffix = uuid4().hex
    db = SessionLocal()
    try:
        records = [
            TrainingRecord(
                training_job_id=f"records-compare-{suffix}-{index}",
                experiment_name=f"Comparable model {index}",
                model_name=f"model_{index}",
                model_type="classification",
                experiment_category="classification",
                dataset_id=42,
                dataset_name="comparison.csv",
                dataset_fingerprint=f"fingerprint-{suffix}",
                target_column="failure_event",
                feature_mapping_json=json.dumps(
                    {"target_mapping": {"positive": "1", "negative": "0"}}
                ),
                model_parameters_json=json.dumps([{
                    "parameters": {
                        "split_strategy": "stratified train/validation/test",
                        "test_size": 0.2,
                        "validation_size": 0.2,
                        "random_state": 42,
                    }
                }]),
                preprocessing_config_json="[]",
                training_config_json=json.dumps({
                    "source_mode": "classification",
                    "request": {"algorithm": f"model_{index}"},
                }),
                evaluation_metrics_json=json.dumps({"accuracy": 0.9 + index / 100}),
                prediction_results_json=json.dumps({"metrics": {"accuracy": 0.9 + index / 100}}),
                status="completed",
                is_saved=False,
            )
            for index in range(3)
        ]
        db.add_all(records)
        db.commit()
        for record in records:
            db.refresh(record)
            cleanup["records"].append(record.id)
        record_ids = [record.id for record in records]
    finally:
        db.close()

    saved = client.post(
        "/api/records/bulk-save",
        json={"record_ids": record_ids[:2], "is_saved": True},
    )
    assert saved.status_code == 200
    assert saved.json()["updated_count"] == 2
    comparison = client.post(
        "/api/records/compare",
        json={"record_ids": record_ids[:2]},
    )
    assert comparison.status_code == 200
    assert comparison.json()["compatible"] is True
    assert comparison.json()["metrics"][0]["name"] == "accuracy"

    deleted = client.post(
        "/api/records/bulk-delete",
        json={"record_ids": record_ids[:2]},
    )
    assert deleted.status_code == 200
    assert deleted.json()["deleted_count"] == 2
    assert client.get(f"/api/records/{record_ids[0]}").status_code == 404
    assert client.get(f"/api/records/{record_ids[1]}").status_code == 404
    assert client.get(f"/api/records/{record_ids[2]}").status_code == 200
