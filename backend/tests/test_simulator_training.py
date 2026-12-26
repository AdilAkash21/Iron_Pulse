from __future__ import annotations

import pandas as pd

from app.simulator_training import (
    SIMULATOR_FORECAST_HORIZON_MINUTES,
    _write_versioned_dataset,
    generate_simulator_failure_histories,
)


def test_simulator_failure_histories_are_repeatable_and_have_three_labeled_events_per_asset() -> None:
    frame = generate_simulator_failure_histories()

    assert frame.equals(generate_simulator_failure_histories())
    assert frame["Machine_ID"].nunique() == 36
    assert frame.groupby("Machine_ID")["Failure_Label"].sum().eq(3).all()
    assert set(frame["Failure_Label"].unique()) == {0, 1}
    for _, history in frame.groupby("Machine_ID"):
        history = history.reset_index(drop=True)
        failure_positions = history.index[history["Failure_Label"] == 1]
        assert all(
            history.loc[position, "Process temperature"]
            > history.loc[position - 100, "Process temperature"]
            for position in failure_positions
        )
    assert {
        "Type",
        "Air temperature",
        "Process temperature",
        "Rotational speed",
        "Torque",
        "Tool wear",
    }.issubset(frame.columns)
    assert SIMULATOR_FORECAST_HORIZON_MINUTES == 30


def test_versioned_training_files_preserve_prior_simulator_datasets(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.setattr("app.simulator_training.UPLOADED_DATA_DIR", tmp_path)
    original = pd.DataFrame({"value": [1, 2]})
    changed = pd.DataFrame({"value": [1, 3]})

    original_path = _write_versioned_dataset(original, "simulator_history.csv")
    original_content = original_path.read_bytes()
    changed_path = _write_versioned_dataset(changed, "simulator_history.csv")

    assert changed_path != original_path
    assert original_path.read_bytes() == original_content
    assert pd.read_csv(changed_path).equals(changed)
