import asyncio
import json

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app import mqtt_service, streaming_storage
from app.database import Base
from app.models import MachineRecord
from app.mqtt_service import MqttBridge
from app.simulator import MachineSimulator
from app.telemetry_ingestion import TelemetryIngestionService


class _FakeMqttClient:
    def __init__(self) -> None:
        self.credentials = None
        self.tls = None
        self.insecure = False

    def reconnect_delay_set(self, **kwargs) -> None:
        pass

    def enable_logger(self, logger) -> None:
        pass

    def username_pw_set(self, username, password) -> None:
        self.credentials = (username, password)

    def tls_set(self, **kwargs) -> None:
        self.tls = kwargs

    def tls_insecure_set(self, value) -> None:
        self.insecure = value

    def is_connected(self) -> bool:
        return False


def test_mqtt_bridge_configures_credentials_tls_and_topic_without_exposing_secrets(
    monkeypatch,
) -> None:
    fake_client = _FakeMqttClient()
    monkeypatch.setattr(mqtt_service.mqtt, "Client", lambda **kwargs: fake_client)
    bridge = MqttBridge(
        TelemetryIngestionService(lambda machine_id: True),
        topic_prefix="plant/ironpulse",
        username="gateway-user",
        password="not-returned",
        tls_enabled=True,
        tls_ca_cert="broker-ca.pem",
        registered_machine_ids=("GATEWAY_001",),
    )

    status = bridge.status()

    assert fake_client.credentials == ("gateway-user", "not-returned")
    assert fake_client.tls["ca_certs"] == "broker-ca.pem"
    assert bridge._subscription_topic == "plant/ironpulse/+/telemetry"
    assert status["tls_enabled"] is True
    assert status["authenticated"] is True
    assert status["registered_machine_ids"] == ["GATEWAY_001"]
    assert "not-returned" not in repr(status)


@pytest.mark.parametrize(
    "options",
    [
        {"username": "user"},
        {"password": "password"},
        {"tls_client_cert": "device.pem"},
        {"tls_ca_cert": "ca.pem"},
        {"tls_insecure": True},
        {"topic_prefix": "plant/+/machines"},
    ],
)
def test_mqtt_bridge_rejects_incomplete_or_unsafe_configuration(options) -> None:
    with pytest.raises(ValueError):
        MqttBridge(TelemetryIngestionService(lambda machine_id: True), **options)


def test_custom_mqtt_topic_prefix_routes_only_allowlisted_devices() -> None:
    async def exercise() -> None:
        machine_id = "GATEWAY_001"
        ingestion = TelemetryIngestionService(lambda candidate: candidate == machine_id)
        bridge = MqttBridge(
            ingestion,
            topic_prefix="plant/ironpulse",
            registered_machine_ids=(machine_id,),
        )
        reading = MachineSimulator(machine_id, "M", seed=51).next_reading()
        reading["data_source"] = "mqtt"
        await bridge._ingest_message(
            topic=f"plant/ironpulse/{machine_id}/telemetry",
            payload=json.dumps(reading).encode(),
            message_id=1,
            qos=0,
        )
        await bridge._ingest_message(
            topic=f"unknown/{machine_id}/telemetry",
            payload=json.dumps(reading).encode(),
            message_id=2,
            qos=0,
        )

        assert ingestion.status()["accepted"] == 1
        assert ingestion.status()["rejected"] == 1

    asyncio.run(exercise())


def test_mqtt_device_registration_is_persisted_without_overwriting_other_machines(
    tmp_path,
    monkeypatch,
) -> None:
    database_engine = create_engine(f"sqlite:///{tmp_path / 'machines.sqlite3'}")
    Base.metadata.create_all(database_engine)
    session_factory = sessionmaker(bind=database_engine)
    monkeypatch.setattr(streaming_storage, "SessionLocal", session_factory)
    db = session_factory()
    try:
        db.add(
            MachineRecord(
                machine_id="MACHINE_001",
                data_source="simulated",
                operating_status="running",
            )
        )
        db.commit()
    finally:
        db.close()

    streaming_storage.register_mqtt_machines(("GATEWAY_001",))
    db = session_factory()
    try:
        simulator = db.get(MachineRecord, "MACHINE_001")
        gateway = db.get(MachineRecord, "GATEWAY_001")
        assert simulator.data_source == "simulated"
        assert gateway.data_source == "mqtt"
        assert gateway.operating_status == "registered"
    finally:
        db.close()
        database_engine.dispose()
