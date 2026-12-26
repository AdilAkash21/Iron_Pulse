import asyncio
import json
import os
import uuid

import paho.mqtt.client as mqtt
import pytest

from app.mqtt_service import MqttBridge
from app.simulator import SimulatorManager
from app.telemetry_ingestion import TelemetryIngestionService


def _publish_test_message(host: str, port: int, topic: str, payload: str) -> None:
    client = mqtt.Client(
        callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
        client_id=f"ironpulse-test-{uuid.uuid4().hex[:8]}",
        protocol=mqtt.MQTTv311,
    )
    client.connect(host, port, keepalive=10)
    client.loop_start()
    try:
        info = client.publish(topic, payload, qos=1)
        info.wait_for_publish(timeout=5)
        if not info.is_published():
            raise TimeoutError("test MQTT publish was not acknowledged")
    finally:
        client.disconnect()
        client.loop_stop()


@pytest.mark.skipif(
    not os.environ.get("ML_MQTT_TEST_HOST"),
    reason="Set ML_MQTT_TEST_HOST to run against a local MQTT broker.",
)
def test_simulated_telemetry_round_trips_through_local_mqtt() -> None:
    async def exercise() -> None:
        simulator = SimulatorManager(interval_seconds=0.1, seed=29)
        ingestion = TelemetryIngestionService(simulator.has_machine)
        bridge = MqttBridge(
            ingestion,
            host=os.environ["ML_MQTT_TEST_HOST"],
            port=int(os.environ.get("ML_MQTT_TEST_PORT", "1883")),
            queue_size=50,
        )
        await bridge.start()
        simulator.set_publisher(bridge.publish_simulated)
        try:
            async with asyncio.timeout(10):
                while not bridge.status()["connected"]:
                    await asyncio.sleep(0.05)

            await simulator.start("MACHINE_001")
            async with asyncio.timeout(10):
                while ingestion.status()["accepted"] < 1:
                    await asyncio.sleep(0.05)

            await simulator.pause("MACHINE_001")
            reading = simulator.status("MACHINE_001")["machines"][0]["latest_reading"]
            host = os.environ["ML_MQTT_TEST_HOST"]
            port = int(os.environ.get("ML_MQTT_TEST_PORT", "1883"))
            valid_topic = "ironpulse/machines/MACHINE_001/telemetry"
            await asyncio.to_thread(
                _publish_test_message,
                host,
                port,
                valid_topic,
                json.dumps(reading),
            )
            await asyncio.to_thread(
                _publish_test_message,
                host,
                port,
                valid_topic,
                "{invalid json",
            )
            await asyncio.to_thread(
                _publish_test_message,
                host,
                port,
                "ironpulse/machines/MACHINE_002/telemetry",
                json.dumps(reading),
            )
            async with asyncio.timeout(10):
                while bridge.status()["rejected"] < 2 or ingestion.status()["duplicates"] < 1:
                    await asyncio.sleep(0.05)

            status = bridge.status()
            assert status["published"] >= 1
            assert status["received"] >= 4
            assert status["rejected"] == 2
            assert ingestion.status()["machines"]["MACHINE_001"]["last_sequence_number"] == 1
        finally:
            await simulator.shutdown()
            await bridge.stop()

    asyncio.run(exercise())
