import asyncio
import asyncio
import json
import logging
import math
import os
from collections.abc import Awaitable, Callable
from datetime import datetime, timedelta, timezone
from typing import Literal

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, ConfigDict, Field

from app.core.config import DIAGNOSTIC_RETENTION_DAYS
from app.database import SessionLocal
from app.models import DiagnosticReadingRecord, MachineAlertRecord
from app.sensor_processing import SensorProcessor
from app.simulator import TelemetryMessage

logger = logging.getLogger(__name__)
router = APIRouter(tags=["machine-alerts"])


class AlertConfiguration(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    failure_probability_threshold: float = Field(default=0.75, ge=0, le=1)
    low_rul_threshold: float | None = Field(default=None, gt=0)
    temperature_max_c: float | None = None
    vibration_max_mm_s: float | None = Field(default=None, ge=0)
    diagnostic_pre_event_seconds: float = Field(default=60, ge=0, le=3600)
    diagnostic_post_event_seconds: float = Field(default=30, ge=0, le=3600)
    diagnostic_retention_days: int = Field(default=DIAGNOSTIC_RETENTION_DAYS, ge=1, le=3650)


class AlertNotFound(LookupError):
    pass


class AlertConflict(ValueError):
    pass


def _environment_configuration() -> AlertConfiguration:
    def optional_float(name: str) -> float | None:
        value = os.environ.get(name)
        return float(value) if value else None

    return AlertConfiguration.model_validate(
        {
            "failure_probability_threshold": os.environ.get(
                "ML_ALERT_FAILURE_PROBABILITY_THRESHOLD",
                "0.75",
            ),
            "low_rul_threshold": optional_float("ML_ALERT_LOW_RUL_THRESHOLD"),
            "temperature_max_c": optional_float("ML_ALERT_TEMPERATURE_MAX_C"),
            "vibration_max_mm_s": optional_float("ML_ALERT_VIBRATION_MAX_MM_S"),
            "diagnostic_pre_event_seconds": os.environ.get(
                "ML_DIAGNOSTIC_PRE_EVENT_SECONDS",
                "60",
            ),
            "diagnostic_post_event_seconds": os.environ.get(
                "ML_DIAGNOSTIC_POST_EVENT_SECONDS",
                "30",
            ),
            "diagnostic_retention_days": DIAGNOSTIC_RETENTION_DAYS,
        }
    )


def _datetime(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _alert_document(record: MachineAlertRecord) -> dict:
    return {
        "id": record.id,
        "machine_id": record.machine_id,
        "category": record.category,
        "severity": record.severity,
        "reason": record.reason,
        "details": json.loads(record.details_json),
        "status": record.status,
        "created_at": _datetime(record.created_at).isoformat(),
        "acknowledged_at": (
            _datetime(record.acknowledged_at).isoformat()
            if record.acknowledged_at
            else None
        ),
        "resolved_at": (
            _datetime(record.resolved_at).isoformat()
            if record.resolved_at
            else None
        ),
    }


def _upsert_alert(
    *,
    machine_id: str,
    category: str,
    reason: str,
    details: dict,
) -> tuple[dict, bool]:
    active_key = f"{machine_id}:{category}"
    db = SessionLocal()
    try:
        record = (
            db.query(MachineAlertRecord)
            .filter(MachineAlertRecord.active_event_key == active_key)
            .first()
        )
        created = record is None
        if record is None:
            record = MachineAlertRecord(
                machine_id=machine_id,
                active_event_key=active_key,
                category=category,
                severity="warning",
                reason=reason,
                details_json=json.dumps(
                    details,
                    allow_nan=False,
                    separators=(",", ":"),
                ),
                status="open",
            )
            db.add(record)
            db.commit()
            db.refresh(record)
        return _alert_document(record), created
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def _resolve_active_alert(machine_id: str, category: str) -> dict | None:
    active_key = f"{machine_id}:{category}"
    db = SessionLocal()
    try:
        record = (
            db.query(MachineAlertRecord)
            .filter(MachineAlertRecord.active_event_key == active_key)
            .first()
        )
        if record is None:
            return None
        record.active_event_key = None
        record.status = "resolved"
        record.resolved_at = datetime.now(timezone.utc)
        db.commit()
        db.refresh(record)
        return _alert_document(record)
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def _persist_diagnostic_readings(
    *,
    alert_id: int,
    machine_id: str,
    reason: str,
    readings: list[dict],
    expires_at: datetime,
) -> int:
    db = SessionLocal()
    inserted = 0
    try:
        for reading in readings:
            timestamp = _datetime(datetime.fromisoformat(reading["timestamp"]))
            exists = (
                db.query(DiagnosticReadingRecord.id)
                .filter(
                    DiagnosticReadingRecord.alert_id == alert_id,
                    DiagnosticReadingRecord.reading_timestamp == timestamp,
                )
                .first()
            )
            if exists is not None:
                continue
            db.add(
                DiagnosticReadingRecord(
                    machine_id=machine_id,
                    alert_id=alert_id,
                    reason=reason,
                    reading_timestamp=timestamp,
                    expires_at=expires_at,
                    reading_json=json.dumps(
                        reading,
                        allow_nan=False,
                        separators=(",", ":"),
                    ),
                )
            )
            inserted += 1
        db.commit()
        return inserted
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def list_alerts(
    *,
    machine_id: str | None = None,
    status: str | None = None,
    limit: int = 100,
) -> list[dict]:
    db = SessionLocal()
    try:
        query = db.query(MachineAlertRecord)
        if machine_id is not None:
            query = query.filter(MachineAlertRecord.machine_id == machine_id)
        if status is not None:
            query = query.filter(MachineAlertRecord.status == status)
        records = (
            query.order_by(MachineAlertRecord.created_at.desc(), MachineAlertRecord.id.desc())
            .limit(limit)
            .all()
        )
        return [_alert_document(record) for record in records]
    finally:
        db.close()


def update_alert_status(alert_id: int, *, action: Literal["acknowledge", "resolve"]) -> dict:
    db = SessionLocal()
    try:
        record = db.get(MachineAlertRecord, alert_id)
        if record is None:
            raise AlertNotFound(f"Alert {alert_id} was not found.")
        if action == "acknowledge":
            if record.status == "resolved":
                raise AlertConflict("A resolved alert cannot be acknowledged.")
            if record.status == "open":
                record.status = "acknowledged"
                record.acknowledged_at = datetime.now(timezone.utc)
        elif record.status != "resolved":
            record.status = "resolved"
            record.active_event_key = None
            record.resolved_at = datetime.now(timezone.utc)
        db.commit()
        db.refresh(record)
        return _alert_document(record)
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


class AlertService:
    def __init__(
        self,
        processor: SensorProcessor,
        *,
        publish: Callable[[dict], Awaitable[None]] | None = None,
        configuration: AlertConfiguration | None = None,
    ) -> None:
        self.processor = processor
        self.configuration = configuration or _environment_configuration()
        self._publish = publish
        self._lock = asyncio.Lock()
        self._post_event_captures: dict[int, tuple[str, str, datetime]] = {}

    def config(self) -> dict:
        return self.configuration.model_dump()

    def configure(self, configuration: AlertConfiguration) -> dict:
        self.configuration = configuration.model_copy(deep=True)
        return self.config()

    async def reset_machines(self, machine_ids: list[str]) -> None:
        selected_ids = set(machine_ids)
        async with self._lock:
            self._post_event_captures = {
                alert_id: capture
                for alert_id, capture in self._post_event_captures.items()
                if capture[0] not in selected_ids
            }

    async def process_telemetry(self, message: TelemetryMessage) -> None:
        async with self._lock:
            event_time = _datetime(message.timestamp)
            await self._capture_during_post_window(message, event_time)

            active_categories: set[str] = set()
            if message.simulated_failure_event:
                active_categories.add("simulated_failure_event")
                await self._raise_alert(
                    message.machine_id,
                    "simulated_failure_event",
                    "The simulator emitted a failure event; this is not confirmation of a physical machine failure.",
                    {"data_source": message.data_source, "scenario": message.scenario},
                    event_time,
                )
            if message.abnormal_behavior:
                active_categories.add("abnormal_behavior")
                await self._raise_alert(
                    message.machine_id,
                    "abnormal_behavior",
                    "Telemetry marked abnormal behavior; this advisory signal is not a safety determination.",
                    {"data_source": message.data_source, "scenario": message.scenario},
                    event_time,
                )
            if (
                self.configuration.temperature_max_c is not None
                and message.sensor_values.temperature_c
                > self.configuration.temperature_max_c
            ):
                active_categories.add("temperature_limit_exceeded")
                await self._raise_alert(
                    message.machine_id,
                    "temperature_limit_exceeded",
                    "Temperature exceeded the configured advisory maximum.",
                    {
                        "value": message.sensor_values.temperature_c,
                        "maximum": self.configuration.temperature_max_c,
                        "unit": "°C",
                    },
                    event_time,
                )
            if (
                self.configuration.vibration_max_mm_s is not None
                and message.sensor_values.vibration_mm_s
                > self.configuration.vibration_max_mm_s
            ):
                active_categories.add("vibration_limit_exceeded")
                await self._raise_alert(
                    message.machine_id,
                    "vibration_limit_exceeded",
                    "Vibration exceeded the configured advisory maximum.",
                    {
                        "value": message.sensor_values.vibration_mm_s,
                        "maximum": self.configuration.vibration_max_mm_s,
                        "unit": "mm/s",
                    },
                    event_time,
                )
            if message.scenario == "gradual_deterioration":
                active_categories.add("gradual_deterioration_scenario")
                await self._raise_alert(
                    message.machine_id,
                    "gradual_deterioration_scenario",
                    "The simulator is running its gradual-deterioration scenario; this is a simulated condition, not a confirmed physical fault.",
                    {"data_source": message.data_source, "scenario": message.scenario},
                    event_time,
                )

            monitored_categories = {
                "simulated_failure_event",
                "abnormal_behavior",
                "temperature_limit_exceeded",
                "vibration_limit_exceeded",
                "gradual_deterioration_scenario",
            }
            for category in monitored_categories - active_categories:
                await self._resolve_condition(message.machine_id, category)

    async def process_prediction(self, result: dict) -> None:
        machine_id = result.get("machine_id")
        if not isinstance(machine_id, str):
            return
        async with self._lock:
            await self._resolve_condition(machine_id, "prediction_failure")
            failure = result.get("failure_prediction", {})
            if (
                failure.get("status") == "completed"
                and isinstance(failure.get("probability"), (int, float))
                and math.isfinite(float(failure["probability"]))
            ):
                probability = float(failure["probability"])
                category = "predicted_high_failure_risk"
                if probability >= self.configuration.failure_probability_threshold:
                    await self._raise_alert(
                        machine_id,
                        category,
                        "The compatible model reported an elevated advisory failure probability; this is not a safety determination.",
                        {
                            "probability": probability,
                            "threshold": self.configuration.failure_probability_threshold,
                            "advisory": True,
                            "sequence_number": result.get("sequence_number"),
                        },
                        _datetime(datetime.fromisoformat(result["prediction_timestamp"])),
                    )
                else:
                    await self._resolve_condition(machine_id, category)

            rul = result.get("rul", {})
            estimate = rul.get("estimate")
            if (
                rul.get("status") == "completed"
                and self.configuration.low_rul_threshold is not None
                and isinstance(estimate, (int, float))
                and math.isfinite(float(estimate))
            ):
                category = "low_predicted_rul"
                if float(estimate) <= self.configuration.low_rul_threshold:
                    await self._raise_alert(
                        machine_id,
                        category,
                        "The compatible model reported a low advisory remaining-useful-life estimate; this is not a safety determination.",
                        {
                            "estimate": float(estimate),
                            "threshold": self.configuration.low_rul_threshold,
                            "unit": rul.get("unit"),
                            "advisory": True,
                            "sequence_number": result.get("sequence_number"),
                        },
                        _datetime(datetime.fromisoformat(result["prediction_timestamp"])),
                    )
                else:
                    await self._resolve_condition(machine_id, category)

    async def process_prediction_error(
        self,
        machine_id: str,
        sequence_number: int,
        error_type: str,
    ) -> None:
        async with self._lock:
            await self._raise_alert(
                machine_id,
                "prediction_failure",
                "The streaming prediction task failed; no prediction was produced.",
                {
                    "sequence_number": sequence_number,
                    "error_type": error_type,
                },
                datetime.now(timezone.utc),
            )

    async def monitor_stale_sensors(self) -> None:
        async with self._lock:
            for summary in self.processor.status()["machines"]:
                machine_id = summary["machine_id"]
                if summary["sample_count"] and summary["freshness"] == "stale":
                    await self._raise_alert(
                        machine_id,
                        "stale_sensor_data",
                        "No fresh sensor reading has arrived within the configured stale-data window.",
                        {
                            "last_reading_at": summary["last_reading_at"],
                            "age_seconds": summary["age_seconds"],
                            "stale_after_seconds": self.processor.stale_after_seconds,
                        },
                        datetime.now(timezone.utc),
                    )
                else:
                    await self._resolve_condition(machine_id, "stale_sensor_data")

    async def _raise_alert(
        self,
        machine_id: str,
        category: str,
        reason: str,
        details: dict,
        event_time: datetime,
    ) -> None:
        alert, _ = await asyncio.to_thread(
            _upsert_alert,
            machine_id=machine_id,
            category=category,
            reason=reason,
            details=details,
        )
        alert_id = int(alert["id"])
        if alert_id not in self._post_event_captures:
            pre_event_seconds = self.configuration.diagnostic_pre_event_seconds
            pre_event_start = event_time - timedelta(seconds=pre_event_seconds)
            pre_event_readings = [
                reading
                for reading in self.processor.history(machine_id)
                if pre_event_start
                <= _datetime(datetime.fromisoformat(reading["timestamp"]))
                <= event_time
            ]
            retention_expiry = datetime.now(timezone.utc) + timedelta(
                days=self.configuration.diagnostic_retention_days
            )
            if pre_event_readings:
                await asyncio.to_thread(
                    _persist_diagnostic_readings,
                    alert_id=alert_id,
                    machine_id=machine_id,
                    reason=category,
                    readings=pre_event_readings,
                    expires_at=retention_expiry,
                )
            self._post_event_captures[alert_id] = (
                machine_id,
                category,
                event_time
                + timedelta(seconds=self.configuration.diagnostic_post_event_seconds),
            )
        await self._publish_alert(alert)

    async def _resolve_condition(self, machine_id: str, category: str) -> None:
        alert = await asyncio.to_thread(_resolve_active_alert, machine_id, category)
        if alert is not None:
            await self._publish_alert(alert)

    async def _capture_during_post_window(
        self,
        message: TelemetryMessage,
        event_time: datetime,
    ) -> None:
        for alert_id, (machine_id, reason, capture_until) in tuple(
            self._post_event_captures.items()
        ):
            if event_time > capture_until:
                self._post_event_captures.pop(alert_id, None)
                continue
            if machine_id != message.machine_id:
                continue
            retention_expiry = datetime.now(timezone.utc) + timedelta(
                days=self.configuration.diagnostic_retention_days
            )
            await asyncio.to_thread(
                _persist_diagnostic_readings,
                alert_id=alert_id,
                machine_id=machine_id,
                reason=reason,
                readings=[message.model_dump(mode="json")],
                expires_at=retention_expiry,
            )

    async def _publish_alert(self, alert: dict) -> None:
        if self._publish is None:
            return
        try:
            await self._publish(alert)
        except Exception:
            logger.exception(
                "Could not publish machine alert to the live dashboard",
                extra={"machine_id": alert["machine_id"], "alert_id": alert["id"]},
            )


async def run_alert_monitor(
    alert_service: AlertService,
    stop_event: asyncio.Event,
    *,
    interval_seconds: float = 5,
) -> None:
    if interval_seconds <= 0:
        raise ValueError("interval_seconds must be positive")
    while not stop_event.is_set():
        try:
            await alert_service.monitor_stale_sensors()
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Scheduled machine alert monitoring failed.")
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=interval_seconds)
        except TimeoutError:
            continue


def _service(request: Request) -> AlertService:
    return request.app.state.alert_service


@router.get("/api/alerts/config")
def alert_configuration(request: Request) -> dict:
    return _service(request).config()


@router.put("/api/alerts/config")
def update_alert_configuration(
    configuration: AlertConfiguration,
    request: Request,
) -> dict:
    return _service(request).configure(configuration)


@router.get("/api/alerts")
def alerts(
    request: Request,
    machine_id: str | None = None,
    status: Literal["open", "acknowledged", "resolved"] | None = None,
    limit: int = Query(default=100, ge=1, le=1000),
) -> list[dict]:
    return list_alerts(machine_id=machine_id, status=status, limit=limit)


@router.post("/api/alerts/{alert_id}/acknowledge")
async def acknowledge_alert(alert_id: int, request: Request) -> dict:
    return await _update_alert_endpoint(alert_id, request, "acknowledge")


@router.post("/api/alerts/{alert_id}/resolve")
async def resolve_alert(alert_id: int, request: Request) -> dict:
    return await _update_alert_endpoint(alert_id, request, "resolve")


async def _update_alert_endpoint(
    alert_id: int,
    request: Request,
    action: Literal["acknowledge", "resolve"],
) -> dict:
    try:
        alert = await asyncio.to_thread(update_alert_status, alert_id, action=action)
    except AlertNotFound as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except AlertConflict as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    await _service(request)._publish_alert(alert)
    return alert
