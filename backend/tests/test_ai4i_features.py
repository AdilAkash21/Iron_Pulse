import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi import HTTPException

from app.ai4i_features import (
    AI4I_ENGINEERED_FEATURE_SET,
    AI4I_FEATURE_NAMES,
    add_ai4i_engineered_features,
)
from app.services import (
    _feature_frame,
    _feature_set_frame,
    _positive_class_probability,
    _train_pipeline,
)


def test_ai4i_engineered_features_match_zip_formulas_and_guard_zero_division() -> None:
    frame = pd.DataFrame(
        [
            {
                "Type": "M",
                "Air temperature": 300.0,
                "Process temperature": 310.0,
                "Rotational speed": 1500.0,
                "Torque": 40.0,
                "Tool wear": 10.0,
            },
            {
                "Type": "L",
                "Air temperature": 0.0,
                "Process temperature": 303.0,
                "Rotational speed": 0.0,
                "Torque": 20.0,
                "Tool wear": 5.0,
            },
        ],
        columns=AI4I_FEATURE_NAMES,
    )

    engineered = add_ai4i_engineered_features(frame)

    assert engineered.loc[0, "temperature_difference"] == pytest.approx(10.0)
    assert engineered.loc[0, "mechanical_power"] == pytest.approx(40 * 1500 * 2 * np.pi / 60)
    assert engineered.loc[0, "tool_stress"] == pytest.approx(400.0)
    assert engineered.loc[0, "temperature_ratio"] == pytest.approx(310 / 300)
    assert engineered.loc[0, "torque_speed_ratio"] == pytest.approx(40 / 1500)
    assert pd.isna(engineered.loc[1, "temperature_ratio"])
    assert pd.isna(engineered.loc[1, "torque_speed_ratio"])
    assert list(engineered.columns[:len(AI4I_FEATURE_NAMES)]) == list(AI4I_FEATURE_NAMES)
    assert list(frame.columns) == list(AI4I_FEATURE_NAMES)


def test_ai4i_feature_set_drops_identifiers_and_requires_exact_schema() -> None:
    source = pd.DataFrame(
        [
            {
                "UDI": 1,
                "Product ID": "M14860",
                "Type": "M",
                "Air temperature": 300.0,
                "Process temperature": 310.0,
                "Rotational speed": 1500.0,
                "Torque": 40.0,
                "Tool wear": 10.0,
                "Machine failure": 0,
                "TWF": 0,
            }
        ]
    )

    raw_features = _feature_frame(source, "Machine failure")
    prepared = _feature_set_frame(
        raw_features,
        "Machine failure",
        AI4I_ENGINEERED_FEATURE_SET,
    )

    assert tuple(prepared.columns) == AI4I_FEATURE_NAMES
    with pytest.raises(HTTPException) as error:
        _feature_set_frame(
            prepared.assign(extra=1),
            "Machine failure",
            AI4I_ENGINEERED_FEATURE_SET,
        )
    assert error.value.status_code == 422


def test_engineered_training_pipeline_accepts_raw_inputs_after_serialization(tmp_path) -> None:
    rows = []
    labels = []
    for index in range(36):
        rows.append(
            {
                "Type": ("L", "M", "H")[index % 3],
                "Air temperature": 295.0 + index * 0.1,
                "Process temperature": 305.0 + index * 0.1,
                "Rotational speed": 1500.0 + index * 20,
                "Torque": 25.0 + index * 0.5,
                "Tool wear": float(index * 10),
            }
        )
        labels.append(int(index >= 18))
    frame = pd.DataFrame(rows, columns=AI4I_FEATURE_NAMES)
    target = pd.Series(labels)

    model = _train_pipeline(
        "random_forest",
        frame,
        target,
        42,
        AI4I_ENGINEERED_FEATURE_SET,
    )
    model_path = tmp_path / "ai4i_engineered.joblib"
    joblib.dump(model, model_path)
    restored_model = joblib.load(model_path)

    probabilities = _positive_class_probability(restored_model, frame.iloc[:5])
    transformed_names = (
        restored_model.calibrated_classifiers_[0]
        .estimator.named_steps["preprocessor"]
        .get_feature_names_out()
    )
    assert probabilities.shape == (5,)
    assert np.isfinite(probabilities).all()
    assert any("mechanical_power" in name for name in transformed_names)
