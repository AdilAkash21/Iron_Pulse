from __future__ import annotations

import hashlib
import json
import math
import random
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
from fastapi import HTTPException

from app.core.config import UPLOADED_DATA_DIR
from app.database import SessionLocal, init_db
from app.failure_forecasting import train_future_failure_forecasts
from app.models import ExperimentRecord
from app.schemas import FailureForecastTrainRequest
from app.services import (
    ensure_data_dirs,
    register_dataset_file,
    scan_dataset_file,
    train_model,
)
from app.simulator import (
    MACHINE_EQUIPMENT_TYPES,
    SIMULATED_LIFESPAN_CYCLES,
    MachineSimulator,
)

SIMULATOR_TRAINING_GENERATOR_VERSION = 2
SIMULATOR_FORECAST_DATASET_NAME = "Simulator-generated live failure forecast v2"
SIMULATOR_FORECAST_FILENAME = "simulator_failure_forecast_training.csv"
SIMULATOR_FORECAST_HORIZON_MINUTES = 30
SIMULATOR_RUL_DATASET_NAME = "Simulator-generated continuous-life RUL training v4"
SIMULATOR_RUL_FILENAME = "simulator_rul_training_v4.csv"
SIMULATOR_FAILURE_CLASSIFIER_DATASET_NAME = (
    "Simulator-generated live failure classifier v2"
)
_TRAINING_LOCK = threading.Lock()

_FEATURE_COLUMNS = (
    "Type",
    "Air temperature",
    "Process temperature",
    "Rotational speed",
    "Torque",
    "Tool wear",
)
_COLUMN_ROLES = {
    "Machine_ID": "machine_identifier",
    "Timestamp": "timestamp",
    "Failure_Label": "failure_label",
    "Type": "operating_condition",
    "Air temperature": "sensor",
    "Process temperature": "sensor",
    "Rotational speed": "sensor",
    "Torque": "sensor",
    "Tool wear": "sensor",
}


def generate_simulator_failure_histories() -> pd.DataFrame:
    randomizer = random.Random(2025)
    base_time = datetime(2026, 1, 1, tzinfo=timezone.utc)
    rows: list[dict[str, object]] = []

    for machine_index in range(36):
        machine_id = f"SIM_TRAIN_{machine_index + 1:03d}"
        machine_type = ("L", "M", "H")[(machine_index // len(MACHINE_EQUIPMENT_TYPES)) % 3]
        equipment_type = MACHINE_EQUIPMENT_TYPES[machine_index % len(MACHINE_EQUIPMENT_TYPES)]
        simulator = MachineSimulator(
            machine_id=machine_id,
            machine_type=machine_type,
            equipment_type=equipment_type,
            seed=2025 + machine_index,
        )
        simulator.set_scenario("gradual_deterioration")
        second_failure_step = (
            randomizer.randint(1100, 1190)
            if machine_index < 12
            else randomizer.randint(1250, 1450)
        )
        third_failure_step = (
            randomizer.randint(1650, 1850)
            if machine_index < 12
            else randomizer.randint(1921, 2100)
        )
        failure_steps = (
            randomizer.randint(600, 750),
            second_failure_step,
            third_failure_step,
        )
        machine_start = base_time

        for step in range(2400):
            if step in failure_steps:
                simulator.set_scenario("failure")
            elif any(step == failure_step + 1 for failure_step in failure_steps):
                simulator.set_scenario("recovery")
            reading = simulator.next_reading()
            if step < failure_steps[-1] and simulator.scenario == "normal":
                simulator.set_scenario("gradual_deterioration")
            features = reading["model_features"]
            rows.append(
                {
                    "Machine_ID": machine_id,
                    "Timestamp": (
                        machine_start + timedelta(seconds=step * 5)
                    ).isoformat(),
                    "Failure_Label": int(reading["simulated_failure_event"]),
                    **{column: features[column] for column in _FEATURE_COLUMNS},
                }
            )

    return pd.DataFrame(
        rows,
        columns=("Machine_ID", "Timestamp", "Failure_Label", *_FEATURE_COLUMNS),
    )


def generate_simulator_rul_histories() -> pd.DataFrame:
    rows: list[dict[str, object]] = []

    for machine_index in range(12):
        machine_id = f"RUL_SIM_{machine_index + 1:03d}"
        machine_type = ("L", "M", "H")[machine_index % 3]
        equipment_type = MACHINE_EQUIPMENT_TYPES[machine_index % len(MACHINE_EQUIPMENT_TYPES)]
        simulator = MachineSimulator(
            machine_id=machine_id,
            machine_type=machine_type,
            equipment_type=equipment_type,
            seed=2031 + machine_index,
        )

        for cycle in range(1, SIMULATED_LIFESPAN_CYCLES + 1):
            if cycle == SIMULATED_LIFESPAN_CYCLES:
                simulator.set_scenario("failure")
            reading = simulator.next_reading()
            if not (
                cycle <= 100
                or cycle % 100 == 0
                or cycle >= SIMULATED_LIFESPAN_CYCLES - 30
            ):
                continue
            rows.append(
                {
                    "Machine_ID": machine_id,
                    "Cycle": cycle,
                    "RUL_cycles": (
                        reading["simulation_estimate"]["remaining_useful_life_cycles"]
                    ),
                    "Failure_Label": int(reading["simulated_failure_event"]),
                    **{
                        column: reading["model_features"][column]
                        for column in _FEATURE_COLUMNS
                    },
                }
            )

    return pd.DataFrame(
        rows,
        columns=("Machine_ID", "Cycle", "RUL_cycles", "Failure_Label", *_FEATURE_COLUMNS),
    )


def generate_simulator_rul_training_dataset() -> dict:
    with _TRAINING_LOCK:
        init_db()
        ensure_data_dirs()
        frame = generate_simulator_rul_histories()
        dataset_path = _write_versioned_dataset(frame, SIMULATOR_RUL_FILENAME)

        column_roles = {
            "Machine_ID": "machine_identifier",
            "Cycle": "timestamp",
            "RUL_cycles": "rul_target",
            "Failure_Label": "failure_label",
            "Type": "operating_condition",
            **{
                column: "sensor"
                for column in _FEATURE_COLUMNS
                if column != "Type"
            },
        }
        configuration = {
            "workflow_scope": "live_monitoring",
            "column_roles": column_roles,
            "rul_unit": "cycles",
            "mapping_confirmed": True,
            "source_format": "csv",
            "simulator_training": {
                "demo_only": False,
                "rul_training_data": True,
                "generator_version": SIMULATOR_TRAINING_GENERATOR_VERSION,
                "lifecycle_cycles": SIMULATED_LIFESPAN_CYCLES,
                "rul_target_source": "simulator remaining-life estimate",
                "failure_label_source": "simulated run-to-failure endpoint",
            },
        }
        scan_result = scan_dataset_file(
            dataset_path,
            dataset_name=SIMULATOR_RUL_DATASET_NAME,
        )
        scan_result.update(
            {
                "target_column": "RUL_cycles",
                "task_type": "rul_candidate",
                "capabilities": ["rul_data_candidate"],
                "feature_count": len(_FEATURE_COLUMNS),
                "numeric_feature_count": len(_FEATURE_COLUMNS) - 1,
                "categorical_feature_count": 1,
                "feature_columns": list(_FEATURE_COLUMNS),
                "target_distribution": {
                    str(value): int(count)
                    for value, count in frame["RUL_cycles"].value_counts().items()
                },
                "rul_schema": {
                    "asset_column": "Machine_ID",
                    "time_column": "Cycle",
                    "target_column": "RUL_cycles",
                    "failure_time_column": None,
                    "target_unit": "cycles",
                    "target_strategy": "provided_label",
                },
            }
        )
        dataset = register_dataset_file(
            dataset_path,
            SIMULATOR_RUL_DATASET_NAME,
            source="synthetic",
            scan_result=scan_result,
            configuration=configuration,
        )
        return {
            "id": dataset.id,
            "name": dataset.name,
            "source": dataset.source,
            "row_count": dataset.row_count,
            "feature_count": dataset.feature_count,
            "target_column": dataset.target_column,
            "task_type": dataset.task_type,
            "capabilities": json.loads(dataset.capabilities_json or "[]"),
            "validation_status": dataset.validation_status,
            "file_size_bytes": dataset.file_size_bytes,
            "split_role": dataset.split_role,
            "missing_value_count": dataset.missing_value_count,
            "duplicate_count": dataset.duplicate_count,
            "columns": json.loads(dataset.columns_json or "[]"),
            "rul_schema": json.loads(dataset.rul_schema_json or "{}"),
        }


def _ensure_simulator_training_dataset() -> dict[str, int | float]:
    init_db()
    ensure_data_dirs()
    frame = generate_simulator_failure_histories()
    dataset_path = _write_versioned_dataset(frame, SIMULATOR_FORECAST_FILENAME)

    configuration = {
        "workflow_scope": "live_monitoring",
        "column_roles": _COLUMN_ROLES,
        "target_mapping": {"positive": "1", "negative": "0"},
        "mapping_confirmed": True,
        "source_format": "csv",
        "simulator_training": {
            "demo_only": False,
            "failure_label_source": "built-in simulator failure scenario",
            "generator_version": SIMULATOR_TRAINING_GENERATOR_VERSION,
            "failure_prevalence": float(frame["Failure_Label"].mean()),
        },
    }
    dataset = register_dataset_file(
        dataset_path,
        SIMULATOR_FORECAST_DATASET_NAME,
        source="synthetic",
        scan_result=scan_dataset_file(
            dataset_path,
            dataset_name=SIMULATOR_FORECAST_DATASET_NAME,
        ),
        configuration=configuration,
    )
    return {
        "id": dataset.id,
        "failure_prevalence": float(frame["Failure_Label"].mean()),
    }


def _write_versioned_dataset(frame: pd.DataFrame, filename: str) -> Path:
    content = frame.to_csv(index=False).encode("utf-8")
    fingerprint = hashlib.sha256(content).hexdigest()
    filename_path = Path(filename)
    dataset_path = UPLOADED_DATA_DIR / (
        f"{filename_path.stem}_{fingerprint}{filename_path.suffix}"
    )
    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    if dataset_path.exists():
        if dataset_path.read_bytes() != content:
            raise OSError("A content-addressed simulator dataset does not match its fingerprint.")
    else:
        dataset_path.write_bytes(content)
    return dataset_path


def ensure_simulator_failure_training_dataset() -> dict[str, int | float]:
    with _TRAINING_LOCK:
        return _ensure_simulator_training_dataset()


def train_simulator_failure_classifier(
    dataset_id: int,
    failure_prevalence: float,
) -> dict:
    with _TRAINING_LOCK:
        result = train_model(
            dataset_id,
            "logistic_regression",
            0.2,
            42,
        )
    metrics = result.get("metrics", {})
    brier_score = metrics.get("brier_score")
    roc_auc = metrics.get("roc_auc")
    baseline_brier_score = failure_prevalence * (1.0 - failure_prevalence)
    quality_gate = {
        "passed": (
            isinstance(brier_score, (int, float))
            and math.isfinite(float(brier_score))
            and float(brier_score) < baseline_brier_score
            and isinstance(roc_auc, (int, float))
            and math.isfinite(float(roc_auc))
            and float(roc_auc) > 0.5
        ),
        "brier_score": brier_score,
        "baseline_brier_score": baseline_brier_score,
        "roc_auc": roc_auc,
        "checks": {
            "brier_below_prevalence_baseline": (
                isinstance(brier_score, (int, float))
                and math.isfinite(float(brier_score))
                and float(brier_score) < baseline_brier_score
            ),
            "roc_auc_above_chance": (
                isinstance(roc_auc, (int, float))
                and math.isfinite(float(roc_auc))
                and float(roc_auc) > 0.5
            ),
        },
    }
    if not quality_gate["passed"]:
        db = SessionLocal()
        try:
            experiment = (
                db.query(ExperimentRecord)
                .filter(ExperimentRecord.id == result["experiment_id"])
                .first()
            )
            if experiment is None:
                raise RuntimeError(
                    "The simulator classifier experiment could not be found after training."
                )
            experiment.status = "quality_gate_failed"
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()
        raise HTTPException(
            status_code=422,
            detail={
                "message": "The Live simulator classifier did not pass its validation quality gate.",
                "quality_gate": quality_gate,
                "experiment_id": result["experiment_id"],
            },
        )
    return {
        **result,
        "quality_gate": quality_gate,
        "training_data": {
            "source": "simulated live histories",
            "dataset_name": SIMULATOR_FAILURE_CLASSIFIER_DATASET_NAME,
            "generator_version": SIMULATOR_TRAINING_GENERATOR_VERSION,
            "demo_only": False,
            "note": "Validation is limited to simulator-generated telemetry.",
        },
    }


def train_simulator_future_failure_forecast() -> dict:
    with _TRAINING_LOCK:
        dataset = _ensure_simulator_training_dataset()
        result = train_future_failure_forecasts(
            FailureForecastTrainRequest(
                dataset_id=dataset["id"],
                algorithm="logistic_regression",
                horizons=[SIMULATOR_FORECAST_HORIZON_MINUTES],
                horizon_unit="minutes",
                random_state=42,
            )
        )
    return {
        **result,
        "training_data": {
            "source": "simulated live histories",
            "dataset_name": SIMULATOR_FORECAST_DATASET_NAME,
            "generator_version": SIMULATOR_TRAINING_GENERATOR_VERSION,
            "demo_only": False,
            "failure_label_source": "built-in simulator failure scenario",
            "note": (
                "This model learns the simulator's generated live failure behavior."
            ),
        },
    }
