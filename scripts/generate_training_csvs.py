from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


ROOT_DIR = Path(__file__).resolve().parents[1]
SOURCE_CSV = ROOT_DIR / "backend" / "data" / "raw" / "ai4i2020.csv"
OUTPUT_DIR = ROOT_DIR / "data" / "training_sets"
TARGET_COLUMN = "Machine failure"
RANDOM_STATE = 42
SYNTHETIC_DATASET_COUNT = 10
SYNTHETIC_ROWS_PER_DATASET = 100_000
SENSOR_NOISE = {
    "Air temperature": (0.08, 2),
    "Process temperature": (0.08, 2),
    "Rotational speed": (8.0, 0),
    "Torque": (0.35, 2),
    "Tool wear": (2.0, 0),
}


def generate_synthetic_datasets(training_data: pd.DataFrame) -> None:
    missing_columns = set(SENSOR_NOISE) - set(training_data.columns)
    if missing_columns:
        raise ValueError(f"Training data is missing sensor columns: {sorted(missing_columns)}")

    failure_rate = float(training_data[TARGET_COLUMN].mean())
    failure_rows = round(SYNTHETIC_ROWS_PER_DATASET * failure_rate)
    class_row_counts = {
        0: SYNTHETIC_ROWS_PER_DATASET - failure_rows,
        1: failure_rows,
    }

    for dataset_number in range(1, SYNTHETIC_DATASET_COUNT + 1):
        seed = RANDOM_STATE + dataset_number
        samples = [
            training_data.loc[training_data[TARGET_COLUMN] == label].sample(
                n=row_count,
                replace=True,
                random_state=seed + label,
            )
            for label, row_count in class_row_counts.items()
        ]
        synthetic = (
            pd.concat(samples)
            .sample(frac=1, random_state=seed)
            .reset_index(drop=True)
        )
        rng = np.random.default_rng(seed)

        for column, (noise_std, decimals) in SENSOR_NOISE.items():
            values = synthetic[column].to_numpy(dtype=float)
            noisy_values = np.round(values + rng.normal(0, noise_std, len(values)), decimals)
            synthetic[column] = np.clip(
                noisy_values,
                training_data[column].min(),
                training_data[column].max(),
            )

        output_path = OUTPUT_DIR / f"ai4i_synthetic_{dataset_number:02}.csv"
        synthetic.to_csv(output_path, index=False)
        failure_count = int(synthetic[TARGET_COLUMN].sum())
        print(
            f"{output_path.relative_to(ROOT_DIR)}: {len(synthetic)} synthetic rows; "
            f"failures={failure_count}"
        )


def main() -> None:
    if not SOURCE_CSV.is_file():
        raise FileNotFoundError(f"Dataset not found: {SOURCE_CSV}")

    data = pd.read_csv(SOURCE_CSV)
    if TARGET_COLUMN not in data.columns:
        raise ValueError(f"Dataset must contain the '{TARGET_COLUMN}' target column.")
    if data[TARGET_COLUMN].nunique() != 2 or data[TARGET_COLUMN].value_counts().min() < 3:
        raise ValueError("A stratified split requires at least three examples of each class.")

    train, holdout = train_test_split(
        data,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=data[TARGET_COLUMN],
    )
    validation, test = train_test_split(
        holdout,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=holdout[TARGET_COLUMN],
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    splits = {
        "ai4i_train.csv": train,
        "ai4i_validation.csv": validation,
        "ai4i_test.csv": test,
    }
    for filename, frame in splits.items():
        output_path = OUTPUT_DIR / filename
        frame.to_csv(output_path, index=False)
        class_counts = frame[TARGET_COLUMN].value_counts().sort_index().to_dict()
        print(f"{output_path.relative_to(ROOT_DIR)}: {len(frame)} rows; target counts={class_counts}")

    generate_synthetic_datasets(train)


if __name__ == "__main__":
    main()
