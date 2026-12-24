from __future__ import annotations

import json
import random
import threading
from datetime import datetime, timedelta, timezone

import pandas as pd

from app.core.config import UPLOADED_DATA_DIR
from app.database import init_db
from app.failure_forecasting import train_future_failure_forecasts
from app.schemas import FailureForecastTrainRequest
from app.services import ensure_data_dirs, register_dataset_file, scan_dataset_file
from app.simulator import MachineSimulator, MACHINE_EQUIPMENT_TYPES

SIMULATOR_FORECAST_DATASET_NAME = "Simulator-generated live failure forecast"
SIMULATOR_FORECAST_FILENAME = "simulator_failure_forecast_training.csv"
SIMULATOR_FORECAST_HORIZON_MINUTES = 30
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


def _ensure_simulator_training_dataset() -> int:
    init_db()
    ensure_data_dirs()
    dataset_path = UPLOADED_DATA_DIR / SIMULATOR_FORECAST_FILENAME
    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    frame = generate_simulator_failure_histories()
    frame.to_csv(dataset_path, index=False)

    configuration = {
        "column_roles": _COLUMN_ROLES,
        "target_mapping": {"positive": "1", "negative": "0"},
        "mapping_confirmed": True,
        "source_format": "csv",
        "simulator_training": {
            "demo_only": False,
            "failure_label_source": "built-in simulator failure scenario",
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
    return dataset.id


def train_simulator_future_failure_forecast() -> dict:
    with _TRAINING_LOCK:
        dataset_id = _ensure_simulator_training_dataset()
        result = train_future_failure_forecasts(
            FailureForecastTrainRequest(
                dataset_id=dataset_id,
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
            "demo_only": False,
            "failure_label_source": "built-in simulator failure scenario",
            "note": (
                "This model learns the simulator's generated live failure behavior."
            ),
        },
    }
