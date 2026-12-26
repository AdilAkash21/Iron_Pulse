from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

FeatureEngineeringMode = Literal["baseline", "ai4i_engineered_v1"]


class DatasetSummary(BaseModel):
    id: int
    name: str
    source: str
    row_count: int
    feature_count: int
    target_column: str | None = None
    missing_value_count: int
    duplicate_count: int
    file_path: str
    fingerprint: str | None = None


class ExperimentSummary(BaseModel):
    id: int
    dataset_id: int
    algorithm: str
    task_type: str
    status: str
    model_path: str | None = None
    metrics: dict[str, Any] = Field(default_factory=dict)


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    dataset_id: int = Field(gt=0)
    experiment_id: int = Field(gt=0)


class TrainRequest(BaseModel):
    dataset_id: int | None = None
    algorithm: str = "logistic_regression"
    test_size: float = 0.2
    random_state: int = 42
    feature_set: FeatureEngineeringMode = "baseline"


class FailureRiskThresholds(BaseModel):
    low_max: float = Field(default=0.2, ge=0, le=1)
    moderate_max: float = Field(default=0.4, ge=0, le=1)
    elevated_max: float = Field(default=0.6, ge=0, le=1)
    high_max: float = Field(default=0.8, ge=0, le=1)

    @model_validator(mode="after")
    def require_increasing_boundaries(self) -> "FailureRiskThresholds":
        boundaries = (self.low_max, self.moderate_max, self.elevated_max, self.high_max)
        if any(left >= right for left, right in zip(boundaries, boundaries[1:])):
            raise ValueError("risk thresholds must be strictly increasing.")
        return self


class FailureForecastTrainRequest(BaseModel):
    dataset_id: int = Field(gt=0)
    algorithm: Literal[
        "logistic_regression",
        "decision_tree",
        "random_forest",
        "extra_trees",
        "gradient_boosting",
        "knn",
        "svm",
        "naive_bayes",
    ] = "logistic_regression"
    horizons: list[float] = Field(min_length=1, max_length=8)
    horizon_unit: Literal["seconds", "minutes", "hours", "days", "cycles"]
    test_size: float = Field(default=0.2, ge=0.1, le=0.4)
    random_state: int = 42
    risk_thresholds: FailureRiskThresholds = Field(default_factory=FailureRiskThresholds)

    @field_validator("horizons")
    @classmethod
    def validate_horizons(cls, horizons: list[float]) -> list[float]:
        if any(not math.isfinite(horizon) or horizon <= 0 for horizon in horizons):
            raise ValueError("horizons must be finite, positive values.")
        if len(set(horizons)) != len(horizons):
            raise ValueError("horizons must not contain duplicates.")
        return horizons

    @model_validator(mode="after")
    def cycles_must_be_whole_values(self) -> "FailureForecastTrainRequest":
        if self.horizon_unit == "cycles" and any(not horizon.is_integer() for horizon in self.horizons):
            raise ValueError("cycle horizons must be whole numbers.")
        return self


class DatasetConfigurationRequest(BaseModel):
    column_roles: dict[str, str] = Field(default_factory=dict)
    positive_class: str | None = None
    negative_class: str | None = None
    rul_unit: Literal["seconds", "minutes", "hours", "days", "cycles"] | None = None


class RULTrainRequest(BaseModel):
    dataset_id: int = Field(gt=0)
    asset_column: str = Field(min_length=1)
    time_column: str = Field(min_length=1)
    target_column: str | None = None
    failure_time_column: str | None = None
    derive_from_run_to_failure: bool = False
    target_unit: Literal["seconds", "minutes", "hours", "days", "cycles"] = "hours"
    algorithm: Literal[
        "random_forest_regressor",
        "extra_trees_regressor",
        "gradient_boosting_regressor",
    ] = "random_forest_regressor"
    test_size: float = Field(default=0.25, ge=0.1, le=0.5)
    random_state: int = 42

    @model_validator(mode="after")
    def require_target_source(self) -> "RULTrainRequest":
        target_sources = sum((
            bool(self.target_column),
            bool(self.failure_time_column),
            self.derive_from_run_to_failure,
        ))
        if target_sources != 1:
            raise ValueError(
                "Provide exactly one of target_column, failure_time_column, or derive_from_run_to_failure."
            )
        return self


class RULPredictionRequest(BaseModel):
    dataset_id: int = Field(gt=0)
    experiment_id: int = Field(gt=0)
    feature_values: dict[str, Any]


class RULDatasetPredictionRequest(BaseModel):
    dataset_id: int = Field(gt=0)
    experiment_id: int = Field(gt=0)
