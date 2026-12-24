from __future__ import annotations

from app.simulator_training import (
    SIMULATOR_FORECAST_HORIZON_MINUTES,
    generate_simulator_failure_histories,
)


def test_simulator_failure_histories_are_repeatable_and_have_three_labeled_events_per_asset() -> None:
    frame = generate_simulator_failure_histories()

    assert frame.equals(generate_simulator_failure_histories())
    assert frame["Machine_ID"].nunique() == 36
    assert frame.groupby("Machine_ID")["Failure_Label"].sum().eq(3).all()
    assert set(frame["Failure_Label"].unique()) == {0, 1}
    assert {
        "Type",
        "Air temperature",
        "Process temperature",
        "Rotational speed",
        "Torque",
        "Tool wear",
    }.issubset(frame.columns)
    assert SIMULATOR_FORECAST_HORIZON_MINUTES == 30
