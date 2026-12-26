from app.rul import train_rul_regressor
from app.simulator import AI4I_FEATURE_NAMES, SIMULATED_LIFESPAN_CYCLES
from app.simulator_training import generate_simulator_rul_histories


def test_simulated_run_to_failure_histories_train_a_validated_rul_model() -> None:
    frame = generate_simulator_rul_histories()

    assert tuple(frame.columns[4:]) == AI4I_FEATURE_NAMES
    assert frame["Machine_ID"].nunique() == 12
    for _, history in frame.groupby("Machine_ID", sort=False):
        assert history["Cycle"].is_monotonic_increasing
        assert history["Cycle"].iloc[0] == 1
        assert history["Cycle"].iloc[-1] == SIMULATED_LIFESPAN_CYCLES
        assert (
            history["RUL_cycles"]
            == SIMULATED_LIFESPAN_CYCLES - history["Cycle"]
        ).all()
        assert 30 in set(history["RUL_cycles"])
        assert history["RUL_cycles"].iloc[-1] == 0
        assert history["RUL_cycles"].is_monotonic_decreasing
        assert history["Failure_Label"].sum() == 1
        assert history["Failure_Label"].iloc[-1] == 1

    model, metrics, _ = train_rul_regressor(
        frame.loc[:, AI4I_FEATURE_NAMES],
        frame["RUL_cycles"],
        frame["Machine_ID"],
        "random_forest_regressor",
        0.25,
        42,
    )

    early_reading = frame.loc[frame["Cycle"] == 100].iloc[[0]]
    predicted_rul = float(
        model.predict(early_reading.loc[:, AI4I_FEATURE_NAMES])[0]
    )
    assert abs(predicted_rul - early_reading["RUL_cycles"].iloc[0]) < 1000
    assert metrics["test_asset_count"] >= 2
    assert metrics["test_mae"] < metrics["baseline_test_mae"]
    assert metrics["quality_gate_passed"] is True
