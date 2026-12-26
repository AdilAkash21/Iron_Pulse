from __future__ import annotations

import re
from collections import Counter
from typing import Any

import numpy as np
import pandas as pd


COLUMN_ROLES = {
    "failure_label",
    "rul_target",
    "machine_identifier",
    "timestamp",
    "sensor",
    "operating_condition",
    "machine_type",
    "capacity",
    "metadata",
    "exclude",
}

_FAILURE_TERMS = {"failure", "failed", "fault", "breakdown", "trip"}
_TARGET_TERMS = {"target", "label", "class", "outcome"}
_RUL_TERMS = {"rul", "remaining", "life", "lifetime"}
_IDENTIFIER_TERMS = {"id", "identifier", "serial", "asset", "machine", "equipment", "engine", "unit", "device"}
_TIME_TERMS = {"time", "timestamp", "datetime", "date", "cycle", "epoch"}
_NUMERIC_TIME_NAMES = {
    "cycle",
    "cycle_id",
    "cycle_index",
    "operating_cycle",
    "time_in_cycles",
}
_MACHINE_TYPE_TERMS = {"type", "model", "manufacturer", "machine", "equipment"}
_CONDITION_TERMS = {"mode", "state", "setting", "load", "speed", "shift", "condition"}
_CAPACITY_TERMS = {"capacity", "rated", "rating", "limit", "specification", "spec"}
_UNIT_PATTERNS = (
    (re.compile(r"(?:^|[_\s(])(?:degc|celsius|°c|c)(?:$|[_\s)])", re.IGNORECASE), "°C"),
    (re.compile(r"(?:^|[_\s(])(?:degf|fahrenheit|°f|f)(?:$|[_\s)])", re.IGNORECASE), "°F"),
    (re.compile(r"(?:^|[_\s(])(?:kelvin|k)(?:$|[_\s)])", re.IGNORECASE), "K"),
    (re.compile(r"(?:^|[_\s(])rpm(?:$|[_\s)])", re.IGNORECASE), "rpm"),
    (re.compile(r"(?:^|[_\s(])hz(?:$|[_\s)])", re.IGNORECASE), "Hz"),
    (re.compile(r"(?:^|[_\s(])(?:pa|kpa|mpa|bar)(?:$|[_\s)])", re.IGNORECASE), "pressure unit"),
    (re.compile(r"(?:^|[_\s(])(?:v|volt|volts)(?:$|[_\s)])", re.IGNORECASE), "V"),
    (re.compile(r"(?:^|[_\s(])(?:a|amp|amps|ampere)(?:$|[_\s)])", re.IGNORECASE), "A"),
    (re.compile(r"(?:^|[_\s(])(?:w|kw|watt|watts)(?:$|[_\s)])", re.IGNORECASE), "power unit"),
    (re.compile(r"(?:^|[_\s(])(?:nm|newton_metre|newton_meter)(?:$|[_\s)])", re.IGNORECASE), "Nm"),
    (re.compile(r"(?:^|[_\s(])(?:mm_s|mm_per_s)(?:$|[_\s)])", re.IGNORECASE), "mm/s"),
)


def _tokens(name: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", name.lower()))


def _name_evidence(name: str) -> tuple[str, set[str]]:
    normalized = re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")
    return normalized, _tokens(normalized)


def _unit_for(name: str) -> str | None:
    for pattern, unit in _UNIT_PATTERNS:
        if pattern.search(name):
            return unit
    return None


def normalize_class_value(value: Any) -> str:
    if isinstance(value, (np.integer, int)):
        return str(int(value))
    if isinstance(value, (np.floating, float)) and np.isfinite(value):
        return str(float(value)).removesuffix(".0")
    if isinstance(value, (np.bool_, bool)):
        return "true" if bool(value) else "false"
    return str(value)


def _number_series(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def _time_parse(series: pd.Series) -> tuple[pd.Series | None, float]:
    parsed = pd.to_datetime(series, errors="coerce", utc=True)
    coverage = float(parsed.notna().sum() / max(1, series.notna().sum()))
    return (parsed, coverage) if coverage >= 0.9 else (None, coverage)


def _candidate(role: str, confidence: float, reason: str) -> dict[str, Any]:
    return {"role": role, "confidence": round(confidence, 2), "evidence": reason}


def _profile_column(frame: pd.DataFrame, column: Any) -> dict[str, Any]:
    name = str(column)
    series = frame[column]
    normalized, tokens = _name_evidence(name)
    non_missing = series.dropna()
    distinct = int(non_missing.nunique(dropna=True))
    missing = int(series.isna().sum())
    numeric = _number_series(series)
    numeric_coverage = float(numeric.notna().sum() / max(1, non_missing.size))
    numeric_values = numeric.dropna()
    varying_numeric = numeric_values.nunique() > 1
    is_binary = non_missing.size > 0 and distinct == 2
    candidates: list[dict[str, Any]] = []

    failure_name = bool(tokens & _FAILURE_TERMS)
    target_name = bool(tokens & _TARGET_TERMS)
    if is_binary and failure_name:
        candidates.append(
            _candidate(
                "failure_label",
                0.97,
                "The column name indicates a failure/fault concept and the observed values have two classes; confirm their meaning and positive class.",
            )
        )
    elif is_binary and target_name:
        candidates.append(
            _candidate(
                "failure_label",
                0.62,
                "The column name suggests a label/target and has two observed classes, but its meaning is ambiguous.",
            )
        )

    rul_name = bool(tokens & _RUL_TERMS) and (
        "rul" in tokens or "remaining" in tokens or "life" in tokens or "lifetime" in tokens
    )
    if rul_name and numeric_coverage >= 0.9 and varying_numeric and (numeric_values >= 0).all():
        candidates.append(
            _candidate(
                "rul_target",
                0.9,
                "The name suggests remaining life and values are varying, numeric, and non-negative; confirm the target and unit.",
            )
        )

    identifier_name = bool(tokens & _IDENTIFIER_TERMS) and (
        "id" in tokens or "identifier" in tokens or "serial" in tokens or normalized in {"asset", "machine", "equipment", "engine", "unit", "device"}
    )
    unique_ratio = float(distinct / max(1, non_missing.size))
    if identifier_name and distinct > 0:
        identifier_confidence = 0.9 if distinct > 1 else 0.8
        identifier_evidence = (
            "The name suggests an asset or machine identifier and values repeat."
            if distinct > 1
            else "The name suggests an asset or machine identifier; only one identifier value is present."
        )
        candidates.append(
            _candidate("machine_identifier", identifier_confidence, identifier_evidence)
        )
    elif not pd.api.types.is_numeric_dtype(series.dtype) and distinct > 1 and unique_ratio <= 0.3:
        candidates.append(
            _candidate("machine_identifier", 0.35, "Repeated categorical values could identify assets, but the column name does not establish that.")
        )

    time_name = bool(tokens & _TIME_TERMS)
    date_like_values = (
        non_missing.astype(str).str.contains(r"[-/:]", regex=True).mean() >= 0.5
        if not non_missing.empty
        else False
    )
    parsed_time, parse_coverage = (
        _time_parse(series)
        if not pd.api.types.is_numeric_dtype(series.dtype) and (time_name or date_like_values)
        else (None, 0.0)
    )
    numeric_monotonic = (
        numeric_coverage == 1.0
        and numeric_values.size > 1
        and numeric_values.is_monotonic_increasing
        and numeric_values.nunique() > 1
    )
    numeric_time_name = (
        time_name
        and numeric_coverage == 1.0
        and varying_numeric
        and normalized in _NUMERIC_TIME_NAMES
    )
    if time_name and (
        parsed_time is not None
        or numeric_monotonic
        or numeric_time_name
    ):
        evidence = "The name suggests time/cycle and values parse as ordered timestamps." if parsed_time is not None else "The name suggests time/cycle and numeric values are strictly ordered."
        candidates.append(
            _candidate(
                "timestamp",
                0.94 if parsed_time is not None or numeric_monotonic else 0.86,
                evidence
                if parsed_time is not None or numeric_monotonic
                else "The name identifies a cycle field and values are varying numeric observations.",
            )
        )
    elif parsed_time is not None and parse_coverage == 1.0 and distinct > 1:
        candidates.append(
            _candidate("timestamp", 0.76, "Values parse as timestamps, but the name does not confirm a time role.")
        )

    if tokens & _CAPACITY_TERMS and numeric_coverage >= 0.9 and varying_numeric:
        candidates.append(
            _candidate("capacity", 0.86, "The name suggests a rated capacity, specification, or limit; verify its units and applicable machine.")
        )

    if tokens & _MACHINE_TYPE_TERMS and not is_binary and distinct > 1 and distinct <= max(20, int(len(frame) * 0.2)):
        candidates.append(
            _candidate("machine_type", 0.7, "The name suggests a machine type/model or manufacturer field.")
        )

    if tokens & _CONDITION_TERMS and distinct > 1:
        candidates.append(
            _candidate("operating_condition", 0.65, "The name suggests an operating mode, setting, load, or state.")
        )

    reserved = {"failure_label", "rul_target", "machine_identifier", "timestamp", "capacity", "machine_type"}
    if not any(item["role"] in reserved for item in candidates) and numeric_coverage >= 0.8 and varying_numeric:
        candidates.append(
            _candidate("sensor", 0.62, "Values are varying and predominantly numeric; physical meaning is not inferred.")
        )

    if not candidates:
        candidates.append(
            _candidate("metadata", 0.25, "No semantic role was established from the header and value pattern.")
        )
    candidates.sort(key=lambda item: item["confidence"], reverse=True)
    chosen = candidates[0]

    stats: dict[str, Any] | None = None
    if numeric_coverage >= 0.8 and not numeric_values.empty:
        stats = {
            "min": float(numeric_values.min()),
            "max": float(numeric_values.max()),
            "mean": float(numeric_values.mean()),
        }
    class_values = [normalize_class_value(value) for value in non_missing.unique()[:20]] if distinct <= 20 else []
    profile = {
        "name": name,
        "normalized_name": normalized,
        "data_type": "numeric" if numeric_coverage >= 0.8 else "datetime" if parsed_time is not None else "categorical",
        "row_count": int(len(frame)),
        "missing_count": missing,
        "missing_percent": round(missing * 100 / max(1, len(frame)), 2),
        "distinct_count": distinct,
        "numeric_coverage": round(numeric_coverage, 3),
        "unit": _unit_for(name),
        "statistics": stats,
        "observed_classes": class_values,
        "suggested_role": chosen["role"],
        "confidence": chosen["confidence"],
        "evidence": chosen["evidence"],
        "role_candidates": candidates,
    }
    if is_binary:
        counts = non_missing.map(normalize_class_value).value_counts().to_dict()
        profile["class_counts"] = {str(key): int(value) for key, value in counts.items()}
    return profile


def _column_for_role(
    roles: dict[str, str],
    profiles: dict[str, dict[str, Any]],
    role: str,
) -> str | None:
    confirmed = [column for column, item_role in roles.items() if item_role == role and column in profiles]
    return confirmed[0] if len(confirmed) == 1 else None


def _time_values(frame: pd.DataFrame, column: str) -> pd.Series | None:
    numeric = pd.to_numeric(frame[column], errors="coerce")
    if numeric.notna().all():
        return numeric
    parsed = pd.to_datetime(frame[column], errors="coerce", utc=True)
    return parsed if parsed.notna().all() else None


def _time_interval_summary(frame: pd.DataFrame, time_column: str, asset_column: str | None) -> dict[str, Any]:
    values = _time_values(frame, time_column)
    if values is None:
        return {"valid": False, "regular": False, "median_step": None}
    group_keys = frame[asset_column].astype(str) if asset_column else pd.Series("all", index=frame.index)
    steps: list[float] = []
    monotonic = True
    for _, indices in group_keys.groupby(group_keys, sort=False).groups.items():
        group_values = values.loc[indices]
        if not group_values.is_monotonic_increasing or group_values.duplicated().any():
            monotonic = False
        differences = group_values.diff().dropna()
        if pd.api.types.is_timedelta64_dtype(differences.dtype):
            steps.extend(float(item.total_seconds()) for item in differences if item.total_seconds() > 0)
        else:
            steps.extend(float(item) for item in differences if float(item) > 0)
    if not steps:
        return {"valid": monotonic, "regular": False, "median_step": None}
    median_step = float(np.median(steps))
    relative_deviation = float(np.median(np.abs(np.asarray(steps) - median_step)) / median_step) if median_step else None
    return {
        "valid": monotonic,
        "regular": bool(relative_deviation is not None and relative_deviation <= 0.2),
        "median_step": median_step,
        "median_absolute_relative_deviation": relative_deviation,
    }


def build_dataset_profile(
    frame: pd.DataFrame,
    configuration: dict[str, Any] | None = None,
    source_format: str | None = None,
) -> dict[str, Any]:
    configuration = configuration or {}
    saved_roles = configuration.get("column_roles", {})
    saved_roles = saved_roles if isinstance(saved_roles, dict) else {}
    profiles = {str(column): _profile_column(frame, column) for column in frame.columns}
    roles = {
        column: saved_roles.get(column, profile["suggested_role"])
        for column, profile in profiles.items()
    }
    roles = {
        column: role if role in COLUMN_ROLES else "metadata"
        for column, role in roles.items()
    }

    failure_column = _column_for_role(roles, profiles, "failure_label")
    target_mapping = configuration.get("target_mapping", {})
    positive_value = target_mapping.get("positive") if isinstance(target_mapping, dict) else None
    negative_value = target_mapping.get("negative") if isinstance(target_mapping, dict) else None
    failure_assessment: dict[str, Any]
    if failure_column:
        target_values = frame[failure_column].map(normalize_class_value)
        observed = set(target_values.dropna().tolist())
        counts = target_values.value_counts()
        target_ready = (
            positive_value is not None
            and negative_value is not None
            and normalize_class_value(positive_value) != normalize_class_value(negative_value)
            and observed == {normalize_class_value(positive_value), normalize_class_value(negative_value)}
            and int(counts.min()) >= 4
            and target_values.notna().all()
        )
        feature_columns = [
            column for column, role in roles.items()
            if role in {"sensor", "operating_condition"}
        ]
        target_ready = target_ready and bool(feature_columns)
        failure_assessment = {
            "status": "Ready" if target_ready else "Requires review",
            "target_column": failure_column,
            "positive_class": normalize_class_value(positive_value) if positive_value is not None else None,
            "negative_class": normalize_class_value(negative_value) if negative_value is not None else None,
            "class_counts": {str(key): int(value) for key, value in counts.to_dict().items()},
            "prediction_scope": "Row-aligned target; no forward prediction horizon has been declared.",
            "missing_requirements": [] if target_ready else [
                "Confirm exactly two target classes, the positive class, and at least four examples per class.",
                "Confirm at least one sensor or operating-condition feature.",
            ],
        }
    else:
        failure_candidates = [
            column for column, profile in profiles.items()
            if any(candidate["role"] == "failure_label" for candidate in profile["role_candidates"])
        ]
        failure_assessment = {
            "status": "Review required" if failure_candidates else "Not eligible",
            "target_candidates": failure_candidates,
            "missing_requirements": [
                "Confirm a verified failure label and identify which class means failure."
            ],
        }

    rul_column = _column_for_role(roles, profiles, "rul_target")
    asset_column = _column_for_role(roles, profiles, "machine_identifier")
    time_column = _column_for_role(roles, profiles, "timestamp")
    rul_unit = configuration.get("rul_unit")
    rul_missing = []
    if not rul_column:
        rul_missing.append("A verified remaining-useful-life target is required.")
    if not asset_column:
        rul_missing.append("A machine identifier is required.")
    if not time_column:
        rul_missing.append("A timestamp or operating-cycle column is required.")
    if rul_column and not rul_unit:
        rul_missing.append("The RUL unit must be confirmed; no unit is inferred from values alone.")
    rul_assessment = {
        "status": "Ready" if not rul_missing else "Requires additional information",
        "target_column": rul_column,
        "asset_column": asset_column,
        "time_column": time_column,
        "unit": rul_unit,
        "missing_requirements": rul_missing,
    }

    sensor_columns = [
        column for column, role in roles.items()
        if role == "sensor"
        and profiles[column]["numeric_coverage"] >= 0.8
        and profiles[column]["distinct_count"] > 1
    ]
    operating_columns = [column for column, role in roles.items() if role == "operating_condition"]
    interval = _time_interval_summary(frame, time_column, asset_column) if time_column else {
        "valid": False,
        "regular": False,
        "median_step": None,
    }
    forecast_missing = []
    if not time_column:
        forecast_missing.append("Confirm a chronological timestamp or cycle column.")
    if not sensor_columns:
        forecast_missing.append("Confirm at least one varying numeric sensor measurement.")
    if len(frame) < 20:
        forecast_missing.append("At least 20 ordered observations are required.")
    if not interval["valid"]:
        forecast_missing.append("Rows are not strictly chronological within each mapped machine.")
    forecasting = {
        "status": "Ready" if not forecast_missing else "Requires additional information",
        "time_column": time_column,
        "sensor_columns": sensor_columns,
        "interval": interval,
        "missing_requirements": forecast_missing,
    }
    anomaly_missing = []
    if len(frame) < 20:
        anomaly_missing.append("At least 20 observations are required.")
    if not sensor_columns:
        anomaly_missing.append("At least one varying numeric sensor measurement is required.")
    anomaly = {
        "status": "Ready" if not anomaly_missing else "Requires additional information",
        "sensor_columns": sensor_columns,
        "missing_requirements": anomaly_missing,
        "limitation": "An anomaly is unusual behavior, not a confirmed machine failure.",
    }

    machine_type_column = _column_for_role(roles, profiles, "machine_type")
    capacity_columns = [column for column, role in roles.items() if role == "capacity"]
    machine_type_values = []
    if machine_type_column:
        machine_type_values = [
            normalize_class_value(value) for value in frame[machine_type_column].dropna().unique()[:20]
        ]

    return {
        "source_format": source_format,
        "dataset": {
            "row_count": int(len(frame)),
            "column_count": int(len(frame.columns)),
            "missing_value_count": int(frame.isna().sum().sum()),
            "duplicate_record_count": int(frame.duplicated().sum()),
        },
        "columns": list(profiles.values()),
        "column_roles": roles,
        "detected": {
            "machine_type_column": machine_type_column,
            "machine_type_values": machine_type_values,
            "machine_identifier": asset_column,
            "timestamp": time_column,
            "failure_target": failure_column,
            "rul_target": rul_column,
            "sensor_columns": sensor_columns,
            "operating_condition_columns": operating_columns,
            "capacity_columns": capacity_columns,
            "units": {
                column: profile["unit"]
                for column, profile in profiles.items()
                if profile["unit"] is not None
            },
        },
        "capacity": {
            "status": "User-provided specifications need verification before use as operating limits."
            if capacity_columns else "No verified machine-capacity specifications detected.",
            "columns": capacity_columns,
            "thresholds_applied": False,
        },
        "capabilities": {
            "failure_prediction": failure_assessment,
            "rul_prediction": rul_assessment,
            "time_series_forecasting": forecasting,
            "anomaly_detection": anomaly,
        },
        "missing_information": list(dict.fromkeys(
            failure_assessment.get("missing_requirements", [])
            + rul_missing
            + forecast_missing
            + anomaly_missing
        )),
        "relationships": [],
        "configuration_status": (
            "configured"
            if configuration.get("mapping_confirmed")
            else "review_required"
            if any(
                profile["confidence"] < 0.8
                and profile["suggested_role"] != "metadata"
                for profile in profiles.values()
            )
            else "ready_for_review"
        ),
    }


def _rul_unit_for(name: str) -> str | None:
    normalized = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    for unit in ("seconds", "minutes", "hours", "days", "cycles"):
        if normalized.endswith(f"_{unit}") or normalized == unit:
            return unit
    if normalized.endswith("_h"):
        return "hours"
    if normalized.endswith("_m"):
        return "minutes"
    if normalized.endswith("_s"):
        return "seconds"
    if normalized.endswith("_d"):
        return "days"
    return None


def _positive_and_negative_classes(
    values: pd.Series,
) -> tuple[str | None, str | None, bool]:
    normalized = values.map(normalize_class_value)
    observed = [str(value) for value in normalized.dropna().unique()]
    if len(observed) != 2:
        return None, None, False
    counts = Counter(normalized.dropna().tolist())
    positive_tokens = {"1", "true", "yes", "failure", "failed", "fault", "faulty"}
    positive = next(
        (
            value
            for value in observed
            if value.lower() in positive_tokens
        ),
        None,
    )
    if positive is None:
        return None, None, False
    negative = next(value for value in observed if value != positive)
    return positive, negative, all(counts[value] >= 4 for value in observed)


def recommend_dataset_mapping(
    frame: pd.DataFrame,
    task: str,
) -> dict[str, Any]:
    if task not in {"rul", "classification", "future_failure"}:
        raise ValueError("task must be rul, classification, or future_failure")

    profile = build_dataset_profile(frame, {}, source_format="csv")
    profiles = {
        str(item["name"]): item
        for item in profile["columns"]
    }
    roles = dict(profile["column_roles"])
    warnings: list[str] = []
    missing: list[str] = []
    requires_confirmation = False

    asset_column = profile["detected"]["machine_identifier"]
    time_column = profile["detected"]["timestamp"]
    failure_column = profile["detected"]["failure_target"]
    target_column = profile["detected"]["rul_target"]
    rul_unit = None

    if task == "rul":
        rul_candidates = [
            column
            for column, item in profiles.items()
            if item["suggested_role"] == "rul_target"
            and item["numeric_coverage"] >= 0.9
            and item["distinct_count"] > 1
        ]
        if not rul_candidates:
            missing.append("A verified RUL target column is required.")
            requires_confirmation = True
        else:
            target_column = max(
                rul_candidates,
                key=lambda column: (
                    3 if _rul_unit_for(column) == "cycles" else
                    2 if _rul_unit_for(column) == "hours" else
                    1,
                    profiles[column]["confidence"],
                ),
            )
            rul_unit = _rul_unit_for(target_column)
            roles[target_column] = "rul_target"
            for column in rul_candidates:
                if column != target_column:
                    roles[column] = "metadata"
                    warnings.append(
                        f"{column} is an alternate RUL target; review it before training."
                    )
                    requires_confirmation = True
            if rul_unit is None:
                missing.append("Confirm the RUL target unit.")
                requires_confirmation = True

        if asset_column:
            roles[asset_column] = "machine_identifier"
        else:
            missing.append("A machine identifier is required.")
            requires_confirmation = True
        if time_column:
            roles[time_column] = "timestamp"
        else:
            missing.append("A timestamp or operating-cycle column is required.")
            requires_confirmation = True

        if failure_column:
            roles[failure_column] = "failure_label"
        if target_column:
            roles[target_column] = "rul_target"

    else:
        if failure_column:
            roles[failure_column] = "failure_label"
        else:
            missing.append("A verified failure label is required.")
            requires_confirmation = True

        if task == "future_failure":
            if asset_column:
                roles[asset_column] = "machine_identifier"
            else:
                missing.append("A machine identifier is required.")
                requires_confirmation = True
            if time_column:
                roles[time_column] = "timestamp"
            else:
                missing.append("A timestamp or operating-cycle column is required.")
                requires_confirmation = True

    positive_class = None
    negative_class = None
    if failure_column:
        positive_class, negative_class, class_counts_valid = _positive_and_negative_classes(
            frame[failure_column]
        )
        if not class_counts_valid:
            requires_confirmation = True
            warnings.append(
                "Failure classes need confirmation because one class has fewer than four examples."
            )
        if positive_class is None:
            requires_confirmation = True
            warnings.append(
                "The positive failure class is ambiguous; confirm it before training."
            )

    horizon = None
    horizon_unit = None
    if task == "future_failure" and failure_column:
        normalized = re.sub(r"[^a-z0-9]+", "_", failure_column.lower()).strip("_")
        match = re.search(
            r"(?:within|next|in)[^0-9]*(\d+)[^a-z0-9]*(seconds?|minutes?|hours?|days?|cycles?|s|m|h|d)",
            normalized,
        )
        if match:
            horizon = float(match.group(1))
            unit_token = match.group(2)
            horizon_unit = {
                "s": "seconds",
                "m": "minutes",
                "h": "hours",
                "d": "days",
            }.get(unit_token, unit_token)
            if horizon_unit.endswith("s"):
                horizon_unit = horizon_unit
            if horizon_unit not in {"seconds", "minutes", "hours", "days", "cycles"}:
                horizon_unit = None
            if horizon_unit is None:
                requires_confirmation = True
        else:
            requires_confirmation = True
            warnings.append(
                "The target name does not declare a reliable future horizon."
            )

    feature_columns = [
        column
        for column, role in roles.items()
        if role in {"sensor", "operating_condition"}
        and column not in {asset_column, time_column, target_column, failure_column}
    ]
    ready = not missing and not requires_confirmation
    return {
        "task": task,
        "recommended_algorithm": (
            "random_forest_regressor"
            if task == "rul"
            else "logistic_regression"
        ),
        "recommended": {
            "column_roles": roles,
            "asset_column": asset_column,
            "time_column": time_column,
            "target_column": target_column if task == "rul" else failure_column,
            "rul_unit": rul_unit,
            "positive_class": positive_class,
            "negative_class": negative_class,
            "horizon": horizon,
            "horizon_unit": horizon_unit,
            "feature_columns": feature_columns,
        },
        "validation": {
            "ready": ready,
            "requires_confirmation": requires_confirmation,
            "missing": missing,
            "warnings": warnings,
        },
    }


def detect_file_relationships(
    files: list[tuple[str, pd.DataFrame, dict[str, Any]]],
) -> list[dict[str, Any]]:
    relationships: list[dict[str, Any]] = []
    for left_index, (left_name, left_frame, left_profile) in enumerate(files):
        left_roles = left_profile.get("column_roles", {})
        for right_name, right_frame, right_profile in files[left_index + 1:]:
            right_roles = right_profile.get("column_roles", {})
            left_columns_by_role = {
                role: column for column, role in left_roles.items()
                if role in {"machine_identifier", "timestamp"} and column in left_frame.columns
            }
            right_columns_by_role = {
                role: column for column, role in right_roles.items()
                if role in {"machine_identifier", "timestamp"} and column in right_frame.columns
            }
            shared_key_roles = [
                role for role in ("machine_identifier", "timestamp")
                if role in left_columns_by_role and role in right_columns_by_role
            ]
            if not shared_key_roles:
                continue

            left_key_columns = [left_columns_by_role[role] for role in shared_key_roles]
            right_key_columns = [right_columns_by_role[role] for role in shared_key_roles]
            shared_columns = [
                left_column if left_column == right_column
                else f"{left_column} <-> {right_column}"
                for left_column, right_column in zip(left_key_columns, right_key_columns)
            ]
            left_keys = left_frame[left_key_columns].astype("string").dropna().drop_duplicates()
            right_keys = right_frame[right_key_columns].astype("string").dropna().drop_duplicates()
            if left_keys.empty or right_keys.empty:
                continue
            left_tuples = set(map(tuple, left_keys.itertuples(index=False, name=None)))
            right_tuples = set(map(tuple, right_keys.itertuples(index=False, name=None)))
            overlap = len(left_tuples & right_tuples)
            denominator = min(len(left_tuples), len(right_tuples))
            overlap_ratio = overlap / denominator if denominator else 0.0
            if overlap_ratio < 0.8:
                continue
            observation_keys = {"machine_identifier", "timestamp"}.issubset(shared_key_roles)
            relationships.append({
                "files": [left_name, right_name],
                "relationship": "shared_observation_keys" if observation_keys else "shared_machine_or_time_keys",
                "shared_columns": shared_columns,
                "overlap_count": overlap,
                "overlap_ratio": round(overlap_ratio, 3),
                "confidence": round(
                    min(0.9, 0.65 + overlap_ratio * 0.25) if observation_keys else 0.5,
                    2,
                ),
                "status": "suggested_not_joined" if observation_keys else "ambiguous",
                "reason": (
                    "Matching machine-and-time key values suggest a relationship; files were not joined automatically."
                    if observation_keys
                    else "Shared machine IDs or timestamps alone are insufficient to establish a dataset relationship; review before connecting them."
                ),
            })
    return relationships
