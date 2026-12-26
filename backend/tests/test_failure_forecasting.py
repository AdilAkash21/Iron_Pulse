import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.failure_forecasting import _chronological_splits, _future_targets
from app.prediction_engine import FutureForecastCandidate, StreamingPredictionEngine
from app.simulator import TelemetryMessage


def test_future_targets_are_per_machine_censor_aware_and_exclude_failure_rows() -> None:
    context = {
        "times": pd.Series([0.0, 1.0, 2.0, 3.0, 4.0, 0.0, 1.0, 2.0]),
        "assets": pd.Series(["A", "A", "A", "A", "A", "B", "B", "B"]),
        "targets": pd.Series([0, 0, 1, 1, 1, 0, 0, 0]),
        "time_kind": "numeric",
    }

    labels, observed = _future_targets(context, 1, "cycles")

    assert labels.fillna(-1).tolist() == [0, 1, -1, -1, -1, 0, 0, -1]
    assert observed.tolist() == [True, True, False, False, False, True, True, False]


def test_chronological_splits_keep_horizon_windows_inside_each_split() -> None:
    times = pd.Series(range(10), dtype=float)
    target_ends = times + 1
    observed = pd.Series([True] * 10)

    train, validation, test = _chronological_splits(times, target_ends, observed, 0.2)

    assert times.loc[train].max() < times.loc[validation].min()
    assert times.loc[validation].max() < times.loc[test].min()
    assert target_ends.loc[train].max() <= 5
    assert target_ends.loc[validation].max() <= 7


def test_generic_live_telemetry_uses_trained_horizon_model_and_configured_risk_levels() -> None:
    training = pd.DataFrame({"Temp_C": [10.0, 12.0, 18.0, 20.0, 25.0, 30.0]})
    model = Pipeline([("model", LogisticRegression())]).fit(training, [0, 0, 0, 1, 1, 1])
    candidate = FutureForecastCandidate(
        experiment_id=19,
        dataset_id=8,
        algorithm="logistic_regression",
        model_version="test",
        feature_columns=("Temp_C",),
        model_path=Path("unused.joblib"),
        horizon=6,
        horizon_unit="hours",
        risk_thresholds={
            "low_max": 0.2,
            "moderate_max": 0.4,
            "elevated_max": 0.6,
            "high_max": 0.8,
        },
        feature_units={"Temp_C": "°C"},
    )
    message = TelemetryMessage.model_validate(
        {
            "machine_id": "GENERIC_01",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "sequence_number": 1,
            "data_source": "rest",
            "model_schema": "generic_industrial",
            "scenario": "normal",
            "operating_status": "running",
            "simulated_failure_event": False,
            "abnormal_behavior": False,
            "model_features": {"Temp_C": 25.0},
            "units": {"Temp_C": "°C"},
        }
    )

    forecasts = StreamingPredictionEngine._predict_future_sync(message, [(candidate, model)])

    assert len(forecasts) == 1
    assert forecasts[0]["status"] == "completed"
    assert forecasts[0]["experiment_id"] == 19
    assert forecasts[0]["horizon"] == 6
    assert 0 <= forecasts[0]["probability"] <= 1
    assert forecasts[0]["risk_category"] in {
        "low",
        "moderate",
        "elevated",
        "high",
        "critical",
    }


def test_generic_live_telemetry_does_not_guess_missing_model_features() -> None:
    training = pd.DataFrame({"Temp_C": [10.0, 12.0, 18.0, 20.0, 25.0, 30.0]})
    model = Pipeline([("model", LogisticRegression())]).fit(training, [0, 0, 0, 1, 1, 1])
    candidate = FutureForecastCandidate(
        experiment_id=20,
        dataset_id=9,
        algorithm="logistic_regression",
        model_version="test",
        feature_columns=("Temp_C",),
        model_path=Path("unused.joblib"),
        horizon=1,
        horizon_unit="days",
        risk_thresholds={
            "low_max": 0.2,
            "moderate_max": 0.4,
            "elevated_max": 0.6,
            "high_max": 0.8,
        },
    )
    message = TelemetryMessage.model_validate(
        {
            "machine_id": "GENERIC_02",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "sequence_number": 1,
            "data_source": "rest",
            "model_schema": "generic_industrial",
            "scenario": "normal",
            "operating_status": "running",
            "simulated_failure_event": False,
            "abnormal_behavior": False,
            "model_features": {"Vibration": 2.0},
        }
    )

    forecasts = StreamingPredictionEngine._predict_future_sync(message, [(candidate, model)])

    assert forecasts[0]["status"] == "unsupported"
    assert forecasts[0]["probability"] is None
    assert "Temp_C" in forecasts[0]["reason"]


def test_generic_live_telemetry_rejects_known_unit_mismatch() -> None:
    training = pd.DataFrame({"Temp_C": [10.0, 12.0, 18.0, 20.0, 25.0, 30.0]})
    model = Pipeline([("model", LogisticRegression())]).fit(training, [0, 0, 0, 1, 1, 1])
    candidate = FutureForecastCandidate(
        experiment_id=21,
        dataset_id=10,
        algorithm="logistic_regression",
        model_version="test",
        feature_columns=("Temp_C",),
        model_path=Path("unused.joblib"),
        horizon=1,
        horizon_unit="hours",
        risk_thresholds={
            "low_max": 0.2,
            "moderate_max": 0.4,
            "elevated_max": 0.6,
            "high_max": 0.8,
        },
        feature_units={"Temp_C": "°C"},
    )
    message = TelemetryMessage.model_validate(
        {
            "machine_id": "GENERIC_03",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "sequence_number": 1,
            "data_source": "rest",
            "model_schema": "generic_industrial",
            "model_features": {"Temp_C": 25.0},
            "units": {"Temp_C": "K"},
        }
    )

    forecasts = StreamingPredictionEngine._predict_future_sync(message, [(candidate, model)])

    assert forecasts[0]["status"] == "unsupported"
    assert forecasts[0]["probability"] is None
    assert "No conversion is inferred" in forecasts[0]["reason"]
