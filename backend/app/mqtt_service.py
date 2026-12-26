import asyncio
import json
import logging
import re
import ssl
import uuid
from asyncio import Queue, QueueFull
from typing import Any

import paho.mqtt.client as mqtt
from fastapi import APIRouter, Request

from app.core.config import (
    MQTT_PASSWORD,
    MQTT_TOPIC_PREFIX,
    MQTT_TLS_CA_CERT,
    MQTT_TLS_CLIENT_CERT,
    MQTT_TLS_CLIENT_KEY,
    MQTT_TLS_ENABLED,
    MQTT_TLS_INSECURE,
    MQTT_USERNAME,
)
from app.telemetry_ingestion import (
    IngestionRejected,
    RawTelemetryIngestionService,
    TelemetryIngestionService,
)

logger = logging.getLogger(__name__)

TOPIC_PREFIX = MQTT_TOPIC_PREFIX
SUBSCRIPTION_TOPIC = f"{TOPIC_PREFIX}/+/telemetry"


class MqttBridge:
    def __init__(
        self,
        ingestion: TelemetryIngestionService,
        *,
        host: str = "127.0.0.1",
        port: int = 1883,
        queue_size: int = 1800,
        client_id: str | None = None,
        shutdown_drain_seconds: float = 3.0,
        topic_prefix: str = TOPIC_PREFIX,
        username: str | None = MQTT_USERNAME,
        password: str | None = MQTT_PASSWORD,
        tls_enabled: bool = MQTT_TLS_ENABLED,
        tls_ca_cert: str | None = MQTT_TLS_CA_CERT,
        tls_client_cert: str | None = MQTT_TLS_CLIENT_CERT,
        tls_client_key: str | None = MQTT_TLS_CLIENT_KEY,
        tls_insecure: bool = MQTT_TLS_INSECURE,
        registered_machine_ids: tuple[str, ...] = (),
        raw_ingestion: RawTelemetryIngestionService | None = None,
    ) -> None:
        if not host.strip():
            raise ValueError("MQTT host cannot be empty")
        if not 1 <= port <= 65535:
            raise ValueError("MQTT port must be between 1 and 65535")
        if queue_size < 1:
            raise ValueError("MQTT queue_size must be positive")
        if re.fullmatch(r"[A-Za-z0-9_-]+(?:/[A-Za-z0-9_-]+)*", topic_prefix) is None:
            raise ValueError("MQTT topic prefix must contain literal topic segments only")
        if bool(username) != bool(password):
            raise ValueError("MQTT username and password must be configured together")
        if bool(tls_client_cert) != bool(tls_client_key):
            raise ValueError("MQTT TLS client certificate and key must be configured together")
        if (tls_ca_cert or tls_client_cert or tls_client_key or tls_insecure) and not tls_enabled:
            raise ValueError("MQTT TLS options require TLS to be enabled")

        self._ingestion = ingestion
        self._host = host
        self._port = port
        self._topic_prefix = topic_prefix
        self._registered_machine_ids = tuple(registered_machine_ids)
        self._raw_ingestion = raw_ingestion
        self._subscription_topic = f"{topic_prefix}/+/telemetry"
        self._telemetry_topic = re.compile(
            rf"^{re.escape(topic_prefix)}/([A-Za-z0-9][A-Za-z0-9_-]{{0,63}})/telemetry$"
        )
        self._tls_enabled = tls_enabled
        self._authenticated = username is not None
        self._shutdown_drain_seconds = shutdown_drain_seconds
        self._queue: Queue[dict[str, Any]] = Queue(maxsize=queue_size)
        self._client = mqtt.Client(
            callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
            client_id=client_id or f"ironpulse-{uuid.uuid4().hex[:12]}",
            protocol=mqtt.MQTTv311,
            manual_ack=True,
        )
        self._client.on_connect = self._on_connect
        self._client.on_disconnect = self._on_disconnect
        self._client.on_message = self._on_message
        self._client.on_connect_fail = self._on_connect_fail
        self._client.reconnect_delay_set(min_delay=1, max_delay=30)
        self._client.enable_logger(logger)
        if username is not None and password is not None:
            self._client.username_pw_set(username, password)
        if tls_enabled:
            self._client.tls_set(
                ca_certs=tls_ca_cert,
                certfile=tls_client_cert,
                keyfile=tls_client_key,
                tls_version=ssl.PROTOCOL_TLS_CLIENT,
            )
            if tls_insecure:
                self._client.tls_insecure_set(True)
        self._loop: asyncio.AbstractEventLoop | None = None
        self._connected: asyncio.Event | None = None
        self._closing: asyncio.Event | None = None
        self._publisher_task: asyncio.Task[None] | None = None
        self._started = False
        self._published = 0
        self._publish_errors = 0
        self._received = 0
        self._mqtt_rejections = 0
        self._inflight = False

    async def start(self) -> None:
        if self._started:
            return
        self._loop = asyncio.get_running_loop()
        self._connected = asyncio.Event()
        self._closing = asyncio.Event()
        self._publisher_task = asyncio.create_task(
            self._publish_loop(),
            name="ironpulse-mqtt-publisher",
        )
        self._started = True
        self._client.connect_async(self._host, self._port, keepalive=30)
        self._client.loop_start()
        logger.info("Started MQTT client for %s:%s", self._host, self._port)

    async def stop(self) -> None:
        if not self._started:
            return
        assert self._closing is not None
        assert self._connected is not None
        self._closing.set()
        self._connected.set()

        if self._publisher_task is not None:
            try:
                await asyncio.wait_for(
                    self._queue.join(),
                    timeout=self._shutdown_drain_seconds,
                )
            except asyncio.TimeoutError:
                logger.error(
                    "MQTT shutdown left %s queued telemetry messages undelivered",
                    self._queue.qsize() + int(self._inflight),
                )
            self._publisher_task.cancel()
            await asyncio.gather(self._publisher_task, return_exceptions=True)

        pending = self._queue.qsize() + int(self._inflight)
        if pending:
            logger.error("Discarding %s undelivered MQTT messages at shutdown", pending)
        self._client.disconnect()
        await asyncio.to_thread(self._client.loop_stop)
        self._started = False
        logger.info("Stopped MQTT client")

    async def publish_simulated(self, reading: dict[str, Any]) -> None:
        if not self._started or self._closing is None or self._closing.is_set():
            raise RuntimeError("MQTT publisher is not accepting telemetry")
        topic = f"{self._topic_prefix}/{reading['machine_id']}/telemetry"
        try:
            self._queue.put_nowait({"topic": topic, "reading": dict(reading)})
        except QueueFull as error:
            self._publish_errors += 1
            raise RuntimeError("MQTT publish queue is full; simulator backpressure applied") from error

    def status(self) -> dict:
        return {
            "enabled": self._started,
            "connected": self._client.is_connected(),
            "host": self._host,
            "port": self._port,
            "subscription_topic": self._subscription_topic,
            "tls_enabled": self._tls_enabled,
            "authenticated": self._authenticated,
            "registered_machine_ids": list(self._registered_machine_ids),
            "queued_messages": self._queue.qsize(),
            "published": self._published,
            "publish_errors": self._publish_errors,
            "received": self._received,
            "rejected": self._mqtt_rejections,
        }

    async def _publish_loop(self) -> None:
        while True:
            queued = await self._queue.get()
            self._inflight = True
            try:
                delivered = await self._publish_one(queued)
                if delivered:
                    self._published += 1
                else:
                    self._publish_errors += 1
                    logger.error(
                        "Could not publish telemetry for %s sequence %s",
                        queued["reading"].get("machine_id"),
                        queued["reading"].get("sequence_number"),
                    )
            except asyncio.CancelledError:
                raise
            except Exception:
                self._publish_errors += 1
                logger.exception("Unexpected error while publishing MQTT telemetry")
            finally:
                self._inflight = False
                self._queue.task_done()

    async def _publish_one(self, queued: dict[str, Any]) -> bool:
        assert self._connected is not None
        assert self._closing is not None
        payload = json.dumps(queued["reading"], separators=(",", ":"), allow_nan=False)

        while True:
            if self._closing.is_set() and not self._client.is_connected():
                return False
            if not self._client.is_connected():
                self._connected.clear()
                await self._wait_for_connection()
                continue

            info = self._client.publish(queued["topic"], payload, qos=1, retain=False)
            if info.rc != mqtt.MQTT_ERR_SUCCESS:
                self._publish_errors += 1
                logger.warning("MQTT publish was not accepted by the client: rc=%s", info.rc)
                await asyncio.sleep(0.25)
                continue

            await asyncio.to_thread(info.wait_for_publish, 5.0)
            if info.is_published():
                return True
            self._publish_errors += 1
            logger.warning("MQTT publish acknowledgement timed out; retrying message")
            await asyncio.sleep(0.25)

    async def _wait_for_connection(self) -> None:
        assert self._connected is not None
        assert self._closing is not None
        connected_task = asyncio.create_task(self._connected.wait())
        closing_task = asyncio.create_task(self._closing.wait())
        done, pending = await asyncio.wait(
            (connected_task, closing_task),
            return_when=asyncio.FIRST_COMPLETED,
        )
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        if closing_task in done and self._closing.is_set():
            self._connected.set()

    def _on_connect(self, client, userdata, flags, reason_code, properties) -> None:
        if reason_code.is_failure:
            logger.error("MQTT connection rejected: %s", reason_code)
            return
        result, _ = client.subscribe(self._subscription_topic, qos=1)
        if result != mqtt.MQTT_ERR_SUCCESS:
            logger.error("Failed to subscribe to %s: rc=%s", self._subscription_topic, result)
            return
        self._set_connected(True)
        logger.info("Connected to MQTT and subscribed to %s", self._subscription_topic)

    def _on_disconnect(self, client, userdata, disconnect_flags, reason_code, properties) -> None:
        self._set_connected(False)
        if not self._closing or not self._closing.is_set():
            logger.warning("MQTT disconnected: %s", reason_code)

    def _on_connect_fail(self, client, userdata) -> None:
        logger.warning("Could not connect to MQTT broker at %s:%s", self._host, self._port)

    def _on_message(self, client, userdata, message) -> None:
        self._received += 1
        if self._loop is None or self._loop.is_closed():
            logger.error("Cannot process MQTT message because the application loop is closed")
            return
        future = asyncio.run_coroutine_threadsafe(
            self._ingest_message(
                topic=message.topic,
                payload=message.payload,
                message_id=message.mid,
                qos=message.qos,
            ),
            self._loop,
        )
        future.add_done_callback(self._log_ingestion_task_error)

    async def _ingest_message(self, *, topic: str, payload: bytes, message_id: int, qos: int) -> None:
        match = self._telemetry_topic.fullmatch(topic)
        try:
            if match is None:
                self._mqtt_rejections += 1
                self._ingestion.record_rejection("invalid MQTT telemetry topic")
                logger.warning("Rejected MQTT message on invalid topic %s", topic)
            else:
                machine_id = match.group(1)
                try:
                    reading = json.loads(payload.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as error:
                    self._mqtt_rejections += 1
                    self._ingestion.record_rejection("invalid MQTT JSON payload")
                    logger.warning("Rejected invalid MQTT JSON payload: %s", error)
                else:
                    try:
                        result = await self._ingestion.ingest(
                            reading,
                            transport="mqtt",
                            expected_machine_id=machine_id,
                        )
                    except IngestionRejected as error:
                        if self._raw_ingestion is not None:
                            try:
                                raw_result = self._raw_ingestion.ingest(
                                    reading,
                                    transport="mqtt",
                                    expected_machine_id=machine_id,
                                )
                                logger.info(
                                    "Accepted raw MQTT telemetry from %s",
                                    machine_id,
                                    extra={"machine_id": machine_id, "result": raw_result["disposition"]},
                                )
                            except IngestionRejected as raw_error:
                                self._mqtt_rejections += 1
                                logger.warning(
                                    "Rejected MQTT telemetry from %s: %s",
                                    machine_id,
                                    raw_error,
                                )
                        else:
                            self._mqtt_rejections += 1
                            logger.warning("Rejected MQTT telemetry from %s: %s", machine_id, error)
                    else:
                        if result["disposition"] == "out_of_order":
                            self._mqtt_rejections += 1
        finally:
            if qos > 0:
                result_code = self._client.ack(message_id, qos)
                if result_code != mqtt.MQTT_ERR_SUCCESS:
                    logger.error("Failed to acknowledge MQTT message %s: rc=%s", message_id, result_code)

    def _set_connected(self, connected: bool) -> None:
        if self._loop is None or self._connected is None or self._loop.is_closed():
            return
        callback = self._connected.set if connected else self._connected.clear
        self._loop.call_soon_threadsafe(callback)

    @staticmethod
    def _log_ingestion_task_error(future) -> None:
        try:
            future.result()
        except Exception as error:
            logger.error(
                "MQTT ingestion task failed",
                exc_info=(type(error), error, error.__traceback__),
            )


router = APIRouter(tags=["mqtt"])


@router.get("/api/mqtt/status")
def mqtt_status(request: Request) -> dict:
    bridge: MqttBridge | None = getattr(request.app.state, "mqtt_bridge", None)
    if bridge is None:
        return {
            "enabled": False,
            "connected": False,
            "host": None,
            "port": None,
            "subscription_topic": SUBSCRIPTION_TOPIC,
            "tls_enabled": MQTT_TLS_ENABLED,
            "authenticated": MQTT_USERNAME is not None,
            "registered_machine_ids": [],
            "queued_messages": 0,
            "published": 0,
            "publish_errors": 0,
            "received": 0,
            "rejected": 0,
        }
    return bridge.status()


@router.get("/api/mqtt/readiness")
def mqtt_readiness(request: Request) -> dict:
    bridge: MqttBridge | None = getattr(request.app.state, "mqtt_bridge", None)
    if bridge is None:
        return {
            "ready": False,
            "enabled": False,
            "broker_connected": False,
            "registered_machines": [],
            "issues": ["MQTT bridge is disabled."],
        }

    status = bridge.status()
    registered_machines = status["registered_machine_ids"]
    issues = []
    if not status["connected"]:
        issues.append("Broker is not connected.")
    if not registered_machines:
        issues.append("No real MQTT machine IDs are registered.")
    if not status["authenticated"] and not status["tls_enabled"]:
        issues.append(
            "Broker is running without authentication and TLS; suitable only for isolated local testing."
        )
    return {
        "ready": status["connected"] and bool(registered_machines),
        "enabled": status["enabled"],
        "broker_connected": status["connected"],
        "registered_machines": registered_machines,
        "issues": issues,
    }
