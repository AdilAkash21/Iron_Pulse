from __future__ import annotations

import numpy as np
import pandas as pd

AI4I_FEATURE_NAMES = (
    "Type",
    "Air temperature",
    "Process temperature",
    "Rotational speed",
    "Torque",
    "Tool wear",
)

AI4I_ENGINEERED_FEATURES = (
    "temperature_difference",
    "mechanical_power",
    "tool_stress",
    "temperature_ratio",
    "torque_speed_ratio",
)

BASELINE_FEATURE_SET = "baseline"
AI4I_ENGINEERED_FEATURE_SET = "ai4i_engineered_v1"


def add_ai4i_engineered_features(frame: pd.DataFrame) -> pd.DataFrame:
    missing = set(AI4I_FEATURE_NAMES) - set(frame.columns)
    if missing:
        raise ValueError(f"AI4I feature input is missing columns: {sorted(missing)}")

    engineered = frame.copy()
    air_temperature = pd.to_numeric(engineered["Air temperature"], errors="coerce")
    process_temperature = pd.to_numeric(engineered["Process temperature"], errors="coerce")
    rotational_speed = pd.to_numeric(engineered["Rotational speed"], errors="coerce")
    torque = pd.to_numeric(engineered["Torque"], errors="coerce")
    tool_wear = pd.to_numeric(engineered["Tool wear"], errors="coerce")

    engineered["temperature_difference"] = process_temperature - air_temperature
    engineered["mechanical_power"] = torque * rotational_speed * (2 * np.pi / 60)
    engineered["tool_stress"] = torque * tool_wear
    engineered["temperature_ratio"] = _safe_ratio(process_temperature, air_temperature)
    engineered["torque_speed_ratio"] = _safe_ratio(torque, rotational_speed)
    return engineered


def _safe_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    ratio = numerator.div(denominator.where(denominator.ne(0)))
    return ratio.replace([np.inf, -np.inf], np.nan)
