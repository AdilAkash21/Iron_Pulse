from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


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
