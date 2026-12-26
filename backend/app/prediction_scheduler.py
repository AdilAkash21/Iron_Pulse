import asyncio
import logging
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, Request, WebSocket, WebSocketDisconnect
import numpy as np
from pydantic import BaseModel, Field

from app.health_index import HEALTH_MODEL_VERSION, HealthIndexTracker
from app.prediction_engine import StreamingPredictionEngine
from app.sensor_processing import SensorProcessor
from app.streaming_forecasting import forecast_sensor_readings

logger = logging.getLogger(__name__)
router = APIRouter(tags=["streaming-predictions"])


class LivePredictionEventHub:
    def __init__(self, *, queue_size: int = 100) -> None:
        if queue_size < 1:
            raise ValueError("queue_size must be positive")
        self._queue_size = queue_size
        self._subscribers: set[asyncio.Queue[dict]] = set()
        self._latest: dict[tuple[str, str], dict] = {}

    async def publish(self, result: dict) -> None:
        await self._publish_event("prediction", result)

    async def publish_telemetry(self, reading: dict) -> None:
        await self._publish_event("telemetry", reading)

    async def publish_alert(self, alert: dict) -> None:
        await self._publish_event("alert", alert)

    async def _publish_event(self, event_type: str, data: dict) -> None:
        event = {"type": event_type, "data": data}
        key = (event_type, data["machine_id"])
        self._latest[key] = event
        for subscriber in tuple(self._subscribers):
            if subscriber.full():
                try:
                    subscriber.get_nowait()
                except asyncio.QueueEmpty:
                    pass
                logger.warning(
                    "Dropped an outdated live event for a slow subscriber",
                    extra={"machine_id": data["machine_id"], "event_type": event_type},
                )
            subscriber.put_nowait(event)

    def latest(self) -> list[dict]:
        return [
            self._latest[key]
            for key in sorted(self._latest)
        ]

    def reset_machines(self, machine_ids: list[str]) -> None:
        selected_ids = set(machine_ids)
        self._latest = {
            key: event
            for key, event in self._latest.items()
            if event["data"]["machine_id"] not in selected_ids
        }
        for subscriber in self._subscribers:
            queued = []
            while not subscriber.empty():
                event = subscriber.get_nowait()
                if event["data"]["machine_id"] not in selected_ids:
                    queued.append(event)
            for event in queued:
                subscriber.put_nowait(event)

    def subscribe(self) -> asyncio.Queue[dict]:
        subscriber: asyncio.Queue[dict] = asyncio.Queue(self._queue_size)
        self._subscribers.add(subscriber)
        return subscriber

    def unsubscribe(self, subscriber: asyncio.Queue[dict]) -> None:
        self._subscribers.discard(subscriber)


class PredictionIntervalUpdate(BaseModel):
    interval_seconds: float = Field(ge=0.1, le=3600)


class PredictionScheduler:
    def __init__(
        self,
        processor: SensorProcessor,
        prediction_engine: StreamingPredictionEngine,
        *,
        health_tracker: HealthIndexTracker | None = None,
        interval_seconds: float = 5,
        publish: Callable[[dict], Awaitable[None]] | None = None,
        persist: Callable[[dict], int | None] | None = None,
        on_prediction: Callable[[dict], Awaitable[None]] | None = None,
        on_prediction_error: Callable[[str, int, str], Awaitable[None]] | None = None,
    ) -> None:
        if not 0.1 <= interval_seconds <= 3600:
            raise ValueError("interval_seconds must be between 0.1 and 3600")
        self.processor = processor
        self.prediction_engine = prediction_engine
        self.health_tracker = health_tracker
        self.interval_seconds = interval_seconds
        self._publish = publish
        self._persist = persist
        self._on_prediction = on_prediction
        self._on_prediction_error = on_prediction_error
        self._machine_locks = {
            machine_id: asyncio.Lock()
            for machine_id in processor.machine_ids
        }
        self._last_processed_sequence: dict[str, int] = {}
        self._pending_results: dict[str, tuple[int, dict]] = {}
        self._machine_status: dict[str, dict] = {
            machine_id: {"status": "waiting_for_sensor_data"}
            for machine_id in processor.machine_ids
        }
        self._stop_event = asyncio.Event()
        self._wake_event = asyncio.Event()
        self._task: asyncio.Task[None] | None = None

    async def start(self) -> None:
        if self._task is not None and not self._task.done():
            return
        self._stop_event.clear()
        self._wake_event.clear()
        self._task = asyncio.create_task(
            self._run(),
            name="streaming-prediction-scheduler",
        )

    async def stop(self) -> None:
        task = self._task
        if task is None:
            return
        self._stop_event.set()
        self._wake_event.set()
        await task
        self._task = None

    def set_interval(self, interval_seconds: float) -> None:
        if not 0.1 <= interval_seconds <= 3600:
            raise ValueError("interval_seconds must be between 0.1 and 3600")
        self.interval_seconds = interval_seconds
        self._wake_event.set()

    async def reset_machines(self, machine_ids: list[str]) -> None:
        for machine_id in machine_ids:
            lock = self._machine_locks.setdefault(machine_id, asyncio.Lock())
            async with lock:
                self._pending_results.pop(machine_id, None)
                self._last_processed_sequence.pop(machine_id, None)
                self._machine_status[machine_id] = {
                    "status": "waiting_for_sensor_data",
                    "scheduler_state": "idle",
                    "last_prediction": None,
                }
                if self.health_tracker is not None:
                    self.health_tracker.reset_machine(machine_id)

    async def run_once(self) -> dict[str, dict]:
        await asyncio.gather(
            *(self._process_machine(machine_id) for machine_id in self.processor.machine_ids)
        )
        return self.status()["machines"]

    def status(self) -> dict:
        return {
            "running": self._task is not None and not self._task.done(),
            "interval_seconds": self.interval_seconds,
            "machines": {
                machine_id: dict(machine_status)
                for machine_id, machine_status in self._machine_status.items()
            },
        }

    async def _process_machine(self, machine_id: str) -> None:
        lock = self._machine_locks.setdefault(machine_id, asyncio.Lock())
        if lock.locked():
            self._machine_status[machine_id] = {
                "status": "skipped",
                "scheduler_state": "already_running",
                "reason": "A prediction for this machine is already running.",
            }
            return

        async with lock:
            pending = self._pending_results.get(machine_id)
            if pending is None:
                reading = self.processor.latest_reading(machine_id)
                if reading is None:
                    self._machine_status[machine_id] = {
                        "status": "waiting_for_sensor_data",
                        "scheduler_state": "idle",
                        "last_prediction": None,
                    }
                    return
                previous_sequence = self._last_processed_sequence.get(machine_id)
                if (
                    previous_sequence is not None
                    and reading.sequence_number <= previous_sequence
                ):
                    previous_result = self._machine_status[machine_id].get(
                        "last_prediction"
                    )
                    self._machine_status[machine_id] = {
                        "status": (
                            previous_result.get("prediction_status")
                            if previous_result is not None
                            else "waiting_for_new_reading"
                        ),
                        "scheduler_state": "waiting_for_new_reading",
                        "last_sequence_number": previous_sequence,
                        "last_prediction": previous_result,
                    }
                    return

                sequence_number = reading.sequence_number
                health = self._calculate_health(reading)
                try:
                    result: dict[str, Any] = await self.prediction_engine.predict(reading)
                except Exception as error:
                    logger.exception(
                        "Streaming prediction failed for machine %s",
                        machine_id,
                        extra={
                            "machine_id": machine_id,
                            "sequence_number": reading.sequence_number,
                        },
                    )
                    if self._on_prediction_error is not None:
                        try:
                            await self._on_prediction_error(
                                machine_id,
                                reading.sequence_number,
                                type(error).__name__,
                            )
                        except Exception:
                            logger.exception(
                                "Could not report streaming prediction failure for machine %s",
                                machine_id,
                                extra={
                                    "machine_id": machine_id,
                                    "sequence_number": reading.sequence_number,
                                },
                            )
                    result = {
                        "machine_id": reading.machine_id,
                        "sequence_number": reading.sequence_number,
                        "prediction_timestamp": datetime.now(timezone.utc).isoformat(),
                        "data_source": reading.data_source,
                        "prediction_status": "error",
                        "failure_prediction": {
                            "status": "error",
                            "probability": None,
                            "risk_category": None,
                            "reason": f"Prediction failed: {type(error).__name__}.",
                        },
                        "anomaly_detection": {
                            "status": "error",
                            "score": None,
                            "classification": None,
                            "reason": f"Prediction failed: {type(error).__name__}.",
                        },
                        "forecasting": {
                            "status": "error",
                            "forecast": None,
                            "reason": f"Prediction failed: {type(error).__name__}.",
                        },
                        "rul": {
                            "status": "error",
                            "estimate": None,
                            "unit": None,
                            "reason": f"Prediction failed: {type(error).__name__}.",
                        },
                        "future_failure_forecasts": [],
                    }
                result["health"] = health
                degradation_rul = health.get("rul") if isinstance(health, dict) else None
                if (
                    isinstance(degradation_rul, dict)
                    and degradation_rul.get("available")
                    and result.get("rul", {}).get("status") != "completed"
                ):
                    remaining_hours = degradation_rul.get("estimate")
                    result["rul"] = {
                        "status": "completed",
                        "estimate": remaining_hours,
                        "unit": "hours",
                        "method": degradation_rul.get("method"),
                        "threshold": degradation_rul.get("threshold"),
                        "lower_estimate": degradation_rul.get("lower_estimate"),
                        "upper_estimate": degradation_rul.get("upper_estimate"),
                        "reason": degradation_rul.get("reason"),
                        "advisory": True,
                    }
                try:
                    result["forecasting"] = forecast_sensor_readings(
                        self.processor.recent_readings(
                            machine_id,
                            limit=30,
                        )
                    )
                except (ValueError, FloatingPointError, OverflowError, np.linalg.LinAlgError) as error:
                    logger.exception(
                        "Streaming sensor forecast failed for machine %s",
                        machine_id,
                        extra={
                            "machine_id": machine_id,
                            "sequence_number": reading.sequence_number,
                        },
                    )
                    result["forecasting"] = {
                        "available": False,
                        "status": "error",
                        "method": "chronological linear trend",
                        "forecast_steps": 5,
                        "sensor_forecasts": {},
                        "reason": f"Sensor forecast failed: {type(error).__name__}.",
                    }
                self._pending_results[machine_id] = (
                    reading.sequence_number,
                    result,
                )
            else:
                sequence_number, result = pending

            health_status = result.get("health", {}).get("status")
            should_persist = (
                result.get("prediction_status") == "completed"
                or health_status in {
                    "calibrating",
                    "completed",
                    "insufficient_data",
                    "error",
                }
            )
            if should_persist and self._persist is not None:
                try:
                    await asyncio.to_thread(self._persist, result)
                except Exception as error:
                    logger.exception(
                        "Could not persist streaming prediction for machine %s",
                        machine_id,
                        extra={"machine_id": machine_id, "sequence_number": sequence_number},
                    )
                    self._machine_status[machine_id] = {
                        "status": "persistence_error",
                        "scheduler_state": "retry_pending",
                        "sequence_number": sequence_number,
                        "error": f"Prediction persistence failed: {type(error).__name__}.",
                    }
                    return

            self._pending_results.pop(machine_id, None)
            self._last_processed_sequence[machine_id] = sequence_number
            self._machine_status[machine_id] = {
                "status": result["prediction_status"],
                "scheduler_state": "processed",
                "sequence_number": sequence_number,
                "last_prediction": result,
            }
            if self._publish is not None:
                try:
                    await self._publish(result)
                except Exception:
                    logger.exception(
                        "Could not publish streaming prediction for machine %s",
                        machine_id,
                        extra={
                            "machine_id": machine_id,
                            "sequence_number": sequence_number,
                        },
                    )
            if self._on_prediction is not None:
                try:
                    await self._on_prediction(result)
                except Exception:
                    logger.exception(
                        "Could not process alerts for streaming prediction on machine %s",
                        machine_id,
                        extra={
                            "machine_id": machine_id,
                            "sequence_number": sequence_number,
                        },
                    )

    def _calculate_health(self, reading) -> dict:
        if self.health_tracker is None:
            return {
                "machine_id": reading.machine_id,
                "sequence_number": reading.sequence_number,
                "observation_timestamp": reading.timestamp.isoformat(),
                "data_source": reading.data_source,
                "status": "unavailable",
                "health_index": None,
                "raw_health_index": None,
                "previous_health_index": None,
                "degradation_rate": None,
                "degradation_rate_change": None,
                "degradation_trend": "insufficient_history",
                "baseline_status": "unavailable",
                "method": "relative_sensor_distance",
                "model_version": HEALTH_MODEL_VERSION,
                "reliability": "insufficient_data",
                "data_quality": {
                    "status": "unavailable",
                    "reason": "The Health Index tracker is not configured.",
                },
                "feature_scores": {},
                "event_flags": {},
                "reason": "The Health Index tracker is not configured.",
            }
        try:
            return self.health_tracker.update(
                reading,
                self.processor.recent_readings(reading.machine_id, limit=30),
            )
        except Exception as error:
            logger.exception(
                "Health Index update failed for machine %s",
                reading.machine_id,
                extra={
                    "machine_id": reading.machine_id,
                    "sequence_number": reading.sequence_number,
                },
            )
            return {
                "machine_id": reading.machine_id,
                "sequence_number": reading.sequence_number,
                "observation_timestamp": reading.timestamp.isoformat(),
                "data_source": reading.data_source,
                "status": "error",
                "health_index": None,
                "raw_health_index": None,
                "previous_health_index": None,
                "degradation_rate": None,
                "degradation_rate_change": None,
                "degradation_trend": "insufficient_history",
                "baseline_status": "unavailable",
                "method": "relative_sensor_distance",
                "model_version": HEALTH_MODEL_VERSION,
                "reliability": "insufficient_data",
                "data_quality": {
                    "status": "error",
                    "reason": f"Health Index update failed: {type(error).__name__}.",
                },
                "feature_scores": {},
                "event_flags": {},
                "reason": f"Health Index update failed: {type(error).__name__}.",
            }

    async def _run(self) -> None:
        loop = asyncio.get_running_loop()
        while not self._stop_event.is_set():
            cycle_started = loop.time()
            try:
                await self.run_once()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Streaming prediction scheduler cycle failed.")
            self._wake_event.clear()
            if self._stop_event.is_set():
                break
            delay = max(
                self.interval_seconds - (loop.time() - cycle_started),
                0,
            )
            if delay == 0:
                continue
            try:
                await asyncio.wait_for(self._wake_event.wait(), timeout=delay)
            except TimeoutError:
                continue


@router.get("/api/streaming/prediction-scheduler")
def prediction_scheduler_status(request: Request) -> dict:
    return request.app.state.prediction_scheduler.status()


@router.put("/api/streaming/prediction-interval")
def update_prediction_interval(
    payload: PredictionIntervalUpdate,
    request: Request,
) -> dict:
    scheduler: PredictionScheduler = request.app.state.prediction_scheduler
    scheduler.set_interval(payload.interval_seconds)
    return scheduler.status()


@router.get("/api/streaming/events/latest")
def latest_streaming_events(request: Request) -> list[dict]:
    return request.app.state.streaming_event_hub.latest()


@router.websocket("/api/streaming/ws")
async def streaming_websocket(websocket: WebSocket) -> None:
    event_hub: LivePredictionEventHub = websocket.app.state.streaming_event_hub
    await websocket.accept()
    subscriber = event_hub.subscribe()
    try:
        for event in event_hub.latest():
            await websocket.send_json(event)
        while True:
            await websocket.send_json(await subscriber.get())
    except WebSocketDisconnect:
        pass
    finally:
        event_hub.unsubscribe(subscriber)
