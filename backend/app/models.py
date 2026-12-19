import json
from datetime import datetime, timezone

from sqlalchemy import Boolean, Column, DateTime, Float, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import relationship

from app.database import Base


class DatasetRecord(Base):
    __tablename__ = "datasets"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String, nullable=False)
    file_path = Column(String, nullable=False)
    source = Column(String, default="uploaded")
    row_count = Column(Integer, default=0)
    feature_count = Column(Integer, default=0)
    target_column = Column(String, nullable=True)
    task_type = Column(String, default="classification")
    scanner_version = Column(Integer, default=3)
    capabilities_json = Column(Text, default="[]")
    rul_schema_json = Column(Text, default="{}")
    validation_status = Column(String, default="validated")
    file_size_bytes = Column(Integer, default=0)
    split_role = Column(String, default="custom")
    generation_metadata_json = Column(Text, default="{}")
    missing_value_count = Column(Integer, default=0)
    duplicate_count = Column(Integer, default=0)
    columns_json = Column(Text, default="[]")
    fingerprint = Column(String, nullable=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    experiments = relationship("ExperimentRecord", back_populates="dataset")


class ExperimentRecord(Base):
    __tablename__ = "experiments"

    id = Column(Integer, primary_key=True, index=True)
    dataset_id = Column(Integer, ForeignKey("datasets.id"), nullable=False)
    algorithm = Column(String, nullable=False)
    task_type = Column(String, default="classification")
    parameters_json = Column(Text, default="{}")
    preprocessing_json = Column(Text, default="{}")
    metrics_json = Column(Text, default="{}")
    feature_columns_json = Column(Text, default="[]")
    model_path = Column(String, nullable=True)
    model_version = Column(String, default="1")
    source_fingerprint = Column(String, nullable=True)
    decision_threshold = Column(Float, default=0.5)
    status = Column(String, default="completed")
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    dataset = relationship("DatasetRecord", back_populates="experiments")


class PredictionRecord(Base):
    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, index=True)
    experiment_id = Column(Integer, ForeignKey("experiments.id"), nullable=False)
    predicted_class = Column(Integer, nullable=False)
    failure_probability = Column(Float, nullable=True)
    risk_category = Column(String, nullable=True)
    input_json = Column(Text, nullable=False)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    experiment = relationship("ExperimentRecord")


class DriftMonitorRecord(Base):
    __tablename__ = "drift_monitors"

    dataset_id = Column(Integer, ForeignKey("datasets.id"), primary_key=True)
    baseline_fingerprint = Column(String, nullable=False)
    baseline_profile_json = Column(Text, nullable=False)
    feed_directory = Column(String, nullable=False)
    threshold = Column(Float, default=0.2)
    poll_interval_seconds = Column(Integer, default=60)
    enabled = Column(Boolean, default=True)
    configured_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    last_checked_at = Column(DateTime, nullable=True)
    last_error = Column(Text, nullable=True)


class DriftBatchRecord(Base):
    __tablename__ = "drift_batches"
    __table_args__ = (
        UniqueConstraint("dataset_id", "batch_fingerprint", name="uq_drift_batch_dataset_fingerprint"),
    )

    id = Column(Integer, primary_key=True, index=True)
    dataset_id = Column(Integer, ForeignKey("datasets.id"), nullable=False)
    batch_fingerprint = Column(String, nullable=False)
    file_name = Column(String, nullable=False)
    status = Column(String, nullable=False)
    result_json = Column(Text, default="{}")
    error = Column(Text, nullable=True)
    processed_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
