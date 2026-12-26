import pandas as pd

from app.dataset_understanding import (
    build_dataset_profile,
    detect_file_relationships,
    recommend_dataset_mapping,
)


def _sample_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Machine_ID": ["M1"] * 24,
            "Observed_At": pd.date_range("2025-01-01", periods=24, freq="h").astype(str),
            "Temp_C": [20.0 + index for index in range(24)],
            "Failure event": ["normal"] * 20 + ["fault"] * 4,
            "Rated_capacity_kW": [15.0] * 24,
        }
    )


def test_profile_suggests_roles_from_name_and_value_evidence_without_claiming_confirmation() -> None:
    profile = build_dataset_profile(_sample_frame(), source_format="csv")
    columns = {item["name"]: item for item in profile["columns"]}

    assert columns["Failure event"]["suggested_role"] == "failure_label"
    assert columns["Failure event"]["confidence"] >= 0.9
    assert columns["Observed_At"]["suggested_role"] == "timestamp"
    assert columns["Machine_ID"]["suggested_role"] == "machine_identifier"
    assert columns["Temp_C"]["suggested_role"] == "sensor"
    assert columns["Temp_C"]["unit"] == "°C"
    assert profile["capabilities"]["failure_prediction"]["status"] == "Requires review"
    assert profile["capacity"]["thresholds_applied"] is False


def test_confirmed_target_mapping_requires_two_classes_and_sensor_feature() -> None:
    frame = _sample_frame()
    roles = {
        "Machine_ID": "machine_identifier",
        "Observed_At": "timestamp",
        "Temp_C": "sensor",
        "Failure event": "failure_label",
        "Rated_capacity_kW": "capacity",
    }
    profile = build_dataset_profile(
        frame,
        {
            "column_roles": roles,
            "target_mapping": {"positive": "fault", "negative": "normal"},
        },
        source_format="xlsx",
    )

    assert profile["capabilities"]["failure_prediction"]["status"] == "Ready"
    assert profile["capabilities"]["failure_prediction"]["positive_class"] == "fault"
    assert "no forward prediction horizon" in profile["capabilities"]["failure_prediction"]["prediction_scope"]
    assert profile["detected"]["machine_identifier"] == "Machine_ID"
    assert profile["detected"]["timestamp"] == "Observed_At"


def test_relationships_require_shared_key_values_and_never_join_automatically() -> None:
    left = _sample_frame()
    right = left[["Machine_ID", "Observed_At", "Temp_C"]].copy()
    left_profile = build_dataset_profile(left)
    right_profile = build_dataset_profile(right)

    relationships = detect_file_relationships(
        [
            ("labels.csv", left, left_profile),
            ("sensors.csv", right, right_profile),
        ]
    )

    assert len(relationships) == 1
    assert relationships[0]["status"] == "suggested_not_joined"
    assert relationships[0]["overlap_ratio"] == 1.0
    assert relationships[0]["shared_columns"] == ["Machine_ID", "Observed_At"]
    assert relationships[0]["relationship"] == "shared_observation_keys"


def test_machine_identifier_overlap_alone_is_ambiguous() -> None:
    first = pd.DataFrame({"Machine_ID": ["A", "A", "B"], "Temp_C": [10.0, 11.0, 12.0]})
    second = pd.DataFrame({"Machine_ID": ["A", "B"], "Vibration": [1.0, 2.0]})

    relationships = detect_file_relationships(
        [
            ("first.csv", first, build_dataset_profile(first)),
            ("second.csv", second, build_dataset_profile(second)),
        ]
    )

    assert len(relationships) == 1
    assert relationships[0]["status"] == "ambiguous"
    assert relationships[0]["confidence"] == 0.5


def test_relationships_match_equivalent_keys_with_different_column_names() -> None:
    first = _sample_frame()
    second = first.rename(
        columns={
            "Machine_ID": "Equipment_ID",
            "Observed_At": "Timestamp",
            "Temp_C": "Pressure",
        }
    )

    relationships = detect_file_relationships(
        [
            ("first.csv", first, build_dataset_profile(first)),
            ("second.csv", second, build_dataset_profile(second)),
        ]
    )

    assert len(relationships) == 1
    assert relationships[0]["status"] == "suggested_not_joined"
    assert relationships[0]["shared_columns"] == [
        "Machine_ID <-> Equipment_ID",
        "Observed_At <-> Timestamp",
    ]


def test_unrelated_files_are_not_linked_by_column_names_alone() -> None:
    first = pd.DataFrame({"Machine_ID": ["A", "A"], "Temperature": [10.0, 11.0]})
    second = pd.DataFrame({"Machine_ID": ["B", "B"], "Temperature": [30.0, 31.0]})

    assert detect_file_relationships(
        [
            ("first.csv", first, build_dataset_profile(first)),
            ("second.csv", second, build_dataset_profile(second)),
        ]
    ) == []


def test_rul_recommendation_selects_one_target_and_cycle_time() -> None:
    rows = []
    for machine_index in range(10):
        machine_id = f"MOTOR_{machine_index + 1:03d}"
        for cycle in range(1, 21):
            rows.append({
                "machine_id": machine_id,
                "machine_type": "industrial_electric_motor",
                "cycle": cycle,
                "operating_hours": cycle * 1.2,
                "temperature_C": 50.0 + cycle * 0.1,
                "vibration_mm_s": 1.0 + cycle * 0.01,
                "failure_event": int(cycle == 20),
                "RUL_cycles": 20 - cycle,
                "RUL_operating_hours": (20 - cycle) * 1.2,
            })
    frame = pd.DataFrame(rows)

    recommendation = recommend_dataset_mapping(frame, "rul")

    assert recommendation["recommended"]["asset_column"] == "machine_id"
    assert recommendation["recommended"]["time_column"] == "cycle"
    assert recommendation["recommended"]["target_column"] == "RUL_cycles"
    assert recommendation["recommended"]["rul_unit"] == "cycles"
    assert recommendation["recommended"]["column_roles"]["RUL_operating_hours"] == "metadata"
    assert recommendation["recommended"]["column_roles"]["failure_event"] == "failure_label"
    assert recommendation["recommended"]["positive_class"] == "1"
    assert recommendation["recommended"]["negative_class"] == "0"
    assert recommendation["validation"]["requires_confirmation"] is True
    assert any("alternate RUL target" in warning for warning in recommendation["validation"]["warnings"])


def test_future_failure_recommendation_infers_horizon_and_classes() -> None:
    frame = pd.DataFrame({
        "machine_id": ["M1"] * 24,
        "timestamp_utc": pd.date_range("2025-01-01", periods=24, freq="h").astype(str),
        "temperature_C": [50.0 + index * 0.1 for index in range(24)],
        "failure_within_next_24h": [0] * 20 + [1] * 4,
    })

    recommendation = recommend_dataset_mapping(frame, "future_failure")

    assert recommendation["recommended"]["asset_column"] == "machine_id"
    assert recommendation["recommended"]["time_column"] == "timestamp_utc"
    assert recommendation["recommended"]["target_column"] == "failure_within_next_24h"
    assert recommendation["recommended"]["positive_class"] == "1"
    assert recommendation["recommended"]["negative_class"] == "0"
    assert recommendation["recommended"]["horizon"] == 24.0
    assert recommendation["recommended"]["horizon_unit"] == "hours"
    assert recommendation["validation"]["ready"] is True
