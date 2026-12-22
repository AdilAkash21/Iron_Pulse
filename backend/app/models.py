import json
from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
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


class MachineRecord(Base):
    __tablename__ = "machines"

    machine_id = Column(String, primary_key=True)
    name = Column(String, nullable=True)
    equipment_type = Column(String, nullable=True)
    location = Column(String, nullable=True)
    machine_type = Column(String, nullable=True)
    data_source = Column(String, nullable=False, default="simulated")
    operating_status = Column(String, nullable=False, default="stopped")
    registered_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))


class StreamingSessionRecord(Base):
    __tablename__ = "streaming_sessions"

    id = Column(String, primary_key=True)
    data_source = Column(String, nullable=False)
    status = Column(String, nullable=False, default="running")
    started_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    ended_at = Column(DateTime, nullable=True)
    configuration_json = Column(Text, default="{}")


class SensorSummaryRecord(Base):
    __tablename__ = "sensor_summaries"
    __table_args__ = (
        UniqueConstraint(
            "machine_id",
            "interval_start",
            name="uq_sensor_summary_machine_interval",
        ),
        Index("ix_sensor_summaries_machine_interval", "machine_id", "interval_start"),
    )

    id = Column(Integer, primary_key=True, index=True)
    machine_id = Column(String, ForeignKey("machines.machine_id"), nullable=False)
    session_id = Column(String, ForeignKey("streaming_sessions.id"), nullable=True)
    interval_start = Column(DateTime, nullable=False)
    interval_end = Column(DateTime, nullable=False)
    valid_measurements = Column(Integer, nullable=False)
    summary_json = Column(Text, nullable=False)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))


class StreamingPredictionRecord(Base):
    __tablename__ = "streaming_predictions"
    __table_args__ = (
        UniqueConstraint(
            "session_id",
            "machine_id",
            "sequence_number",
            name="uq_streaming_prediction_session_machine_sequence",
        ),
        Index(
            "ix_streaming_predictions_machine_timestamp",
            "machine_id",
            "prediction_timestamp",
        ),
    )

    id = Column(Integer, primary_key=True, index=True)
    session_id = Column(String, ForeignKey("streaming_sessions.id"), nullable=False)
    machine_id = Column(String, ForeignKey("machines.machine_id"), nullable=False)
    sequence_number = Column(Integer, nullable=False)
    prediction_timestamp = Column(DateTime, nullable=False)
    experiment_id = Column(Integer, ForeignKey("experiments.id"), nullable=True)
    dataset_id = Column(Integer, ForeignKey("datasets.id"), nullable=True)
    data_source = Column(String, nullable=False)
    prediction_status = Column(String, nullable=False)
    failure_probability = Column(Float, nullable=True)
    risk_category = Column(String, nullable=True)
    anomaly_score = Column(Float, nullable=True)
    forecast_json = Column(Text, nullable=True)
    rul_estimate = Column(Float, nullable=True)
    rul_status = Column(String, nullable=True)
    model_version = Column(String, nullable=True)
    result_json = Column(Text, nullable=False)


class RawSensorReadingRecord(Base):
    __tablename__ = "raw_sensor_readings"
    __table_args__ = (
        UniqueConstraint(
            "machine_id",
            "sequence_number",
            "data_source",
            name="uq_raw_sensor_machine_sequence_source",
        ),
        Index(
            "ix_raw_sensor_readings_machine_timestamp",
            "machine_id",
            "reading_timestamp",
        ),
    )

    id = Column(Integer, primary_key=True, index=True)
    machine_id = Column(String, ForeignKey("machines.machine_id"), nullable=False)
    sequence_number = Column(Integer, nullable=False)
    reading_timestamp = Column(DateTime, nullable=False)
    captured_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    data_source = Column(String, nullable=False)
    payload_json = Column(Text, nullable=False)
    readings_json = Column(Text, nullable=False)


class MachineAlertRecord(Base):
    __tablename__ = "machine_alerts"
    __table_args__ = (
        Index("ix_machine_alerts_machine_created", "machine_id", "created_at"),
    )

    id = Column(Integer, primary_key=True, index=True)
    machine_id = Column(String, ForeignKey("machines.machine_id"), nullable=False)
    active_event_key = Column(String, unique=True, nullable=True)
    category = Column(String, nullable=False)
    severity = Column(String, nullable=False)
    reason = Column(Text, nullable=False)
    details_json = Column(Text, nullable=False, default="{}")
    status = Column(String, nullable=False, default="open")
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    acknowledged_at = Column(DateTime, nullable=True)
    resolved_at = Column(DateTime, nullable=True)


class DiagnosticReadingRecord(Base):
    __tablename__ = "diagnostic_readings"
    __table_args__ = (
        UniqueConstraint(
            "alert_id",
            "reading_timestamp",
            name="uq_diagnostic_alert_reading_timestamp",
        ),
        Index(
            "ix_diagnostic_readings_machine_timestamp",
            "machine_id",
            "reading_timestamp",
        ),
        Index("ix_diagnostic_readings_expires", "expires_at"),
    )

    id = Column(Integer, primary_key=True, index=True)
    machine_id = Column(String, ForeignKey("machines.machine_id"), nullable=False)
    alert_id = Column(Integer, ForeignKey("machine_alerts.id"), nullable=True)
    reason = Column(Text, nullable=False)
    reading_timestamp = Column(DateTime, nullable=False)
    captured_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    expires_at = Column(DateTime, nullable=True)
    reading_json = Column(Text, nullable=False)
