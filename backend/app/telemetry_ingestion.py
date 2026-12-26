import asyncio
import logging
import json
import math
from collections import deque
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from typing import Literal

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from app.core.config import SENSOR_FIELD_MAP
from app.database import SessionLocal
from app.models import RawSensorReadingRecord
from app.sensor_processing import OutOfOrderReading, SensorProcessingError
from app.simulator import TelemetryMessage

logger = logging.getLogger(__name__)
_MAX_TRACKED_SEQUENCE_IDS = 10000


class RawTelemetryIngestionService:
    def __init__(
        self,
        is_registered_machine: Callable[[str], bool],
        field_map: dict[str, str] | None = None,
    ) -> None:
        self._is_registered_machine = is_registered_machine
        self._field_map = field_map or SENSOR_FIELD_MAP
        self._accepted = 0
        self._duplicates = 0
        self._rejected = 0

    def ingest(
        self,
        payload: dict,
        *,
        transport: Literal["mqtt", "rest"],
        expected_machine_id: str | None = None,
    ) -> dict:
        if not isinstance(payload, dict):
            raise IngestionRejected("Raw telemetry payload must be a JSON object.")
        try:
            machine_id = str(payload[self._field_map["machine_id"]])
            timestamp_value = payload[self._field_map["timestamp"]]
            sequence_number = int(payload[self._field_map["sequence_number"]])
            data_source = str(payload[self._field_map["data_source"]])
            reading_alias = self._field_map["readings"]
            readings = payload.get(reading_alias)
            if readings is None:
                envelope_keys = set(self._field_map.values())
                readings = {
                    key: value
                    for key, value in payload.items()
                    if key not in envelope_keys
                }
            if not isinstance(readings, dict):
                raise ValueError("readings must be a JSON object")
            timestamp = datetime.fromisoformat(str(timestamp_value))
            if timestamp.tzinfo is None or timestamp.utcoffset() is None:
                raise ValueError("timestamp must include a timezone")
            if data_source not in {"mqtt", "rest"}:
                raise ValueError("data_source must be mqtt or rest")
            if sequence_number <= 0:
                raise ValueError("sequence_number must be positive")
        except (KeyError, TypeError, ValueError) as error:
            self._rejected += 1
            raise IngestionRejected(f"Raw telemetry does not match the configured field map: {error}") from error

        if expected_machine_id is not None and machine_id != expected_machine_id:
            self._rejected += 1
            raise IngestionRejected(
                "The topic machine ID does not match the raw payload machine_id.",
                status_code=409,
            )
        if not self._is_registered_machine(machine_id):
            self._rejected += 1
            raise IngestionRejected(
                f"Machine {machine_id} is not registered.",
                status_code=404,
            )

        db = SessionLocal()
        try:
            existing = (
                db.query(RawSensorReadingRecord)
                .filter(
                    RawSensorReadingRecord.machine_id == machine_id,
                    RawSensorReadingRecord.sequence_number == sequence_number,
                    RawSensorReadingRecord.data_source == data_source,
                )
                .first()
            )
            if existing is not None:
                self._duplicates += 1
                return {
                    "accepted": False,
                    "disposition": "duplicate",
                    "machine_id": machine_id,
                    "sequence_number": sequence_number,
                }
            db.add(
                RawSensorReadingRecord(
                    machine_id=machine_id,
                    sequence_number=sequence_number,
                    reading_timestamp=timestamp,
                    data_source=data_source,
                    payload_json=json.dumps(payload, allow_nan=False, separators=(",", ":")),
                    readings_json=json.dumps(readings, allow_nan=False, separators=(",", ":")),
                )
            )
            db.commit()
            self._accepted += 1
            return {
                "accepted": True,
                "disposition": "accepted",
                "machine_id": machine_id,
                "sequence_number": sequence_number,
                "timestamp": timestamp.isoformat(),
                "canonical_ml_ingestion": "not_attempted",
            }
        except Exception:
            db.rollback()
            self._rejected += 1
            raise
        finally:
            db.close()

    def status(self) -> dict:
        return {
            "accepted": self._accepted,
            "duplicates": self._duplicates,
            "rejected": self._rejected,
            "field_map": dict(self._field_map),
        }


class IngestionRejected(ValueError):
    def __init__(self, detail: str, *, status_code: int = 422) -> None:
        super().__init__(detail)
        self.status_code = status_code


class TelemetryIngestionService:
    def __init__(
        self,
        is_registered_machine: Callable[[str], bool],
        processor: Callable[[TelemetryMessage], object] | None = None,
        telemetry_publisher: Callable[[dict], Awaitable[None]] | None = None,
        telemetry_observer: Callable[[TelemetryMessage], Awaitable[None]] | None = None,
        machine_status_observer: Callable[[str, str, datetime, str], None] | None = None,
    ) -> None:
        self._is_registered_machine = is_registered_machine
        self._processor = processor
        self._telemetry_publisher = telemetry_publisher
        self._telemetry_observer = telemetry_observer
        self._machine_status_observer = machine_status_observer
        self._last_sequence: dict[str, int] = {}
        self._last_timestamp: dict[str, datetime] = {}
        self._seen_sequences: dict[str, set[int]] = {}
        self._sequence_order: dict[str, deque[int]] = {}
        self._last_seen: dict[str, str] = {}
        self._lock = asyncio.Lock()
        self._accepted = 0
        self._duplicates = 0
        self._rejected = 0
        self._sequence_gaps = 0
        self._last_rejection: str | None = None

    def set_processor(
        self,
        processor: Callable[[TelemetryMessage], object] | None,
    ) -> None:
        self._processor = processor

    async def ingest(
        self,
        payload: dict | TelemetryMessage,
        *,
        transport: Literal["mqtt", "rest", "simulator"],
        expected_machine_id: str | None = None,
    ) -> dict:
        try:
            message = (
                payload
                if isinstance(payload, TelemetryMessage)
                else TelemetryMessage.model_validate(payload)
            )
        except ValidationError as error:
            self.record_rejection("telemetry schema validation failed")
            raise IngestionRejected("Telemetry does not match the required schema.") from error

        if expected_machine_id is not None and message.machine_id != expected_machine_id:
            self.record_rejection("topic and payload machine IDs do not match")
            raise IngestionRejected(
                "The topic machine ID does not match the payload machine_id.",
                status_code=409,
            )
        if not self._is_registered_machine(message.machine_id):
            self.record_rejection("machine is not registered")
            raise IngestionRejected(
                f"Machine {message.machine_id} is not registered.",
                status_code=404,
            )
        if transport == "simulator" and message.data_source != "simulated":
            self.record_rejection("simulator transport requires simulated telemetry")
            raise IngestionRejected(
                "Simulator ingestion only accepts simulated telemetry."
            )

        async with self._lock:
            previous_sequence = self._last_sequence.get(message.machine_id)
            previous_timestamp = self._last_timestamp.get(message.machine_id)
            seen_sequences = self._seen_sequences.setdefault(message.machine_id, set())
            if message.sequence_number in seen_sequences:
                self._duplicates += 1
                logger.info(
                    "Discarded duplicate telemetry",
                    extra={
                        "machine_id": message.machine_id,
                        "sequence_number": message.sequence_number,
                        "transport": transport,
                    },
                )
                return self._result(message, accepted=False, disposition="duplicate")
            if previous_timestamp is not None and message.timestamp < previous_timestamp:
                self._rejected += 1
                self._last_rejection = "out-of-order timestamp"
                logger.warning(
                    "Rejected out-of-order telemetry timestamp",
                    extra={
                        "machine_id": message.machine_id,
                        "sequence_number": message.sequence_number,
                        "transport": transport,
                    },
                )
                return self._result(message, accepted=False, disposition="out_of_order")
            if previous_sequence is not None and message.sequence_number <= previous_sequence:
                self._rejected += 1
                self._last_rejection = "out-of-order sequence number"
                logger.warning(
                    "Rejected out-of-order telemetry",
                    extra={
                        "machine_id": message.machine_id,
                        "sequence_number": message.sequence_number,
                        "last_sequence_number": previous_sequence,
                        "transport": transport,
                    },
                )
                return self._result(message, accepted=False, disposition="out_of_order")

            sequence_gap = (
                max(message.sequence_number - previous_sequence - 1, 0)
                if previous_sequence is not None
                else 0
            )
            if sequence_gap:
                self._sequence_gaps += sequence_gap
                logger.warning(
                    "Telemetry sequence gap detected",
                    extra={
                        "machine_id": message.machine_id,
                        "missing_sequence_count": sequence_gap,
                        "transport": transport,
                    },
                )

            if self._processor is not None:
                try:
                    self._processor(message)
                except OutOfOrderReading as error:
                    self._rejected += 1
                    self._last_rejection = str(error)
                    return self._result(message, accepted=False, disposition="out_of_order")
                except SensorProcessingError as error:
                    self._rejected += 1
                    self._last_rejection = str(error)
                    logger.error("Telemetry processing rejected message: %s", error)
                    return self._result(message, accepted=False, disposition="backpressure")

            if self._machine_status_observer is not None and message.operating_status is not None:
                self._machine_status_observer(
                    message.machine_id,
                    message.operating_status,
                    message.timestamp,
                    message.data_source,
                )

            self._last_sequence[message.machine_id] = message.sequence_number
            self._last_timestamp[message.machine_id] = message.timestamp
            seen_sequences.add(message.sequence_number)
            sequence_order = self._sequence_order.setdefault(
                message.machine_id,
                deque(),
            )
            sequence_order.append(message.sequence_number)
            if len(sequence_order) > _MAX_TRACKED_SEQUENCE_IDS:
                seen_sequences.discard(sequence_order.popleft())
            self._last_seen[message.machine_id] = datetime.now(timezone.utc).isoformat()
            self._accepted += 1
            logger.debug(
                "Accepted telemetry",
                extra={
                    "machine_id": message.machine_id,
                    "sequence_number": message.sequence_number,
                    "transport": transport,
                    "data_source": message.data_source,
                },
            )
            result = self._result(
                message,
                accepted=True,
                disposition="accepted",
                sequence_gap=sequence_gap,
            )
        if self._telemetry_publisher is not None:
            try:
                await self._telemetry_publisher(message.model_dump(mode="json"))
                result["dashboard_update"] = "published"
            except Exception:
                logger.exception(
                    "Could not publish accepted telemetry to live dashboard",
                    extra={
                        "machine_id": message.machine_id,
                        "sequence_number": message.sequence_number,
                        "transport": transport,
                    },
                )
                result["dashboard_update"] = "failed"
        if self._telemetry_observer is not None:
            try:
                await self._telemetry_observer(message)
                result["alert_processing"] = "completed"
            except Exception:
                logger.exception(
                    "Could not process alerts for accepted telemetry",
                    extra={
                        "machine_id": message.machine_id,
                        "sequence_number": message.sequence_number,
                        "transport": transport,
                    },
                )
                result["alert_processing"] = "failed"
        return result

    async def ingest_simulated(self, payload: dict | TelemetryMessage) -> None:
        result = await self.ingest(payload, transport="simulator")
        if not result["accepted"]:
            raise IngestionRejected(
                f"Simulator telemetry was not accepted: {result['disposition']}."
            )

    def record_rejection(self, reason: str) -> None:
        self._rejected += 1
        self._last_rejection = reason
        logger.warning("Rejected telemetry: %s", reason)

    def status(self) -> dict:
        return {
            "accepted": self._accepted,
            "duplicates": self._duplicates,
            "rejected": self._rejected,
            "sequence_gaps": self._sequence_gaps,
            "last_rejection": self._last_rejection,
            "machines": {
                machine_id: {
                    "last_sequence_number": sequence,
                    "last_received_at": self._last_seen[machine_id],
                }
                for machine_id, sequence in self._last_sequence.items()
            },
        }

    @staticmethod
    def _result(
        message: TelemetryMessage,
        *,
        accepted: bool,
        disposition: str,
        sequence_gap: int = 0,
    ) -> dict:
        return {
            "accepted": accepted,
            "disposition": disposition,
            "machine_id": message.machine_id,
            "sequence_number": message.sequence_number,
            "sequence_gap": sequence_gap,
            "timestamp": message.timestamp.isoformat(),
        }


router = APIRouter(tags=["telemetry"])


def _service(request: Request) -> TelemetryIngestionService:
    return request.app.state.telemetry_ingestion


@router.post("/api/telemetry")
async def ingest_rest_telemetry(request: Request, payload: TelemetryMessage) -> JSONResponse:
    service = _service(request)
    try:
        result = await service.ingest(payload, transport="rest")
    except IngestionRejected as error:
        raise HTTPException(status_code=error.status_code, detail=str(error)) from error
    status_code = 202 if result["accepted"] else 200 if result["disposition"] == "duplicate" else 409
    return JSONResponse(status_code=status_code, content=result)


def _raw_service(request: Request) -> RawTelemetryIngestionService:
    return request.app.state.raw_telemetry_ingestion


@router.post("/api/telemetry/raw")
async def ingest_raw_rest_telemetry(request: Request, payload: dict) -> JSONResponse:
    try:
        result = _raw_service(request).ingest(payload, transport="rest")
    except IngestionRejected as error:
        raise HTTPException(status_code=error.status_code, detail=str(error)) from error
    status_code = 202 if result["accepted"] else 200
    return JSONResponse(status_code=status_code, content=result)


@router.get("/api/telemetry/raw/status")
def raw_ingestion_status(request: Request) -> dict:
    return _raw_service(request).status()


@router.get("/api/ingestion/status")
def ingestion_status(request: Request) -> dict:
    return _service(request).status()
