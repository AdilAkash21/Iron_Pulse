import asyncio
import time

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.simulator import (
    AI4I_FEATURE_NAMES,
    MachineSimulator,
    SimulatorManager,
    router as simulator_router,
)


def test_sensor_messages_are_reproducible_and_match_ai4i_features() -> None:
    first = MachineSimulator("MACHINE_001", "L", seed=17)
    second = MachineSimulator("MACHINE_001", "L", seed=17)

    reading = first.next_reading()
    repeated = second.next_reading()

    assert reading["sequence_number"] == 1
    assert reading["data_source"] == "simulated"
    assert reading["machine_id"] == "MACHINE_001"
    assert reading["sensor_values"] == repeated["sensor_values"]
    assert reading["model_features"] == repeated["model_features"]
    assert tuple(reading["model_features"]) == AI4I_FEATURE_NAMES
    assert {
        "temperature_c",
        "vibration_mm_s",
        "pressure_bar",
        "rotational_speed_rpm",
        "torque_nm",
        "current_a",
    }.issubset(reading["sensor_values"])
    assert reading["units"]["rotational_speed_rpm"] == "rpm"
    assert reading["units"]["torque_nm"] == "Nm"
    assert reading["units"]["Air temperature"] == "K"
    assert reading["units"]["temperature_c"] == "°C"


def test_simulator_status_exposes_asset_registry_metadata() -> None:
    statuses = SimulatorManager(seed=17).status()["machines"]

    assert statuses[0]["name"] == "Pump 1"
    assert statuses[0]["equipment_type"] == "Pump"
    assert statuses[0]["location"] == "Zone 1"
    assert statuses[1]["name"] == "Compressor 2"
    assert statuses[2]["name"] == "Motor 3"


def test_deterioration_and_abnormal_scenarios_change_related_sensors() -> None:
    baseline = MachineSimulator("MACHINE_001", "L", seed=31).next_reading()
    deteriorating = MachineSimulator("MACHINE_001", "L", seed=31)
    deteriorating.set_scenario("gradual_deterioration")
    degraded = deteriorating.next_reading()

    assert degraded["sensor_values"]["temperature_c"] > baseline["sensor_values"]["temperature_c"]
    assert degraded["sensor_values"]["vibration_mm_s"] > baseline["sensor_values"]["vibration_mm_s"]

    deteriorating.trigger_abnormal()
    abnormal = deteriorating.next_reading()
    assert abnormal["abnormal_behavior"] is True
    assert abnormal["sensor_values"]["vibration_mm_s"] > degraded["sensor_values"]["vibration_mm_s"]

    deteriorating.restore_normal()
    restored = deteriorating.next_reading()
    assert restored["scenario"] == "normal"
    assert restored["abnormal_behavior"] is False
    assert restored["operating_status"] == "running"

    deteriorating.set_scenario("failure")
    failed = deteriorating.next_reading()
    assert failed["operating_status"] == "failed"
    assert failed["simulated_failure_event"] is True
    assert failed["model_features"]["Rotational speed"] == 0

    deteriorating.set_scenario("recovery")
    recovering = deteriorating.next_reading()
    assert recovering["operating_status"] == "recovering"
    for _ in range(19):
        recovering = deteriorating.next_reading()
    assert recovering["operating_status"] == "recovering"
    assert deteriorating.next_reading()["operating_status"] == "running"


def test_machine_controls_are_independent_and_pause_resume_works() -> None:
    async def exercise() -> None:
        simulator = SimulatorManager(interval_seconds=0.1, seed=7)
        await simulator.start()
        await asyncio.sleep(0.12)
        before = simulator.status()["machines"]
        before_by_id = {machine["machine_id"]: machine for machine in before}
        assert all(machine["sequence_number"] > 0 for machine in before)

        await simulator.pause("MACHINE_002")
        paused_sequence = simulator.status()["machines"][1]["sequence_number"]
        await asyncio.sleep(0.12)
        assert simulator.status()["machines"][1]["sequence_number"] == paused_sequence

        await simulator.resume("MACHINE_002")
        await asyncio.sleep(0.12)
        resumed = simulator.status()["machines"]
        assert resumed[1]["sequence_number"] > paused_sequence

        await simulator.stop("MACHINE_001")
        stopped_sequence = simulator.status()["machines"][0]["sequence_number"]
        await asyncio.sleep(0.12)
        after = simulator.status()["machines"]
        assert after[0]["state"] == "stopped"
        assert after[0]["sequence_number"] == stopped_sequence
        assert after[1]["sequence_number"] > resumed[1]["sequence_number"]
        assert after[2]["sequence_number"] > before_by_id["MACHINE_003"]["sequence_number"]
        await simulator.shutdown()

    asyncio.run(exercise())


def test_simulator_api_exposes_status_controls_and_ai4i_readings() -> None:
    api = FastAPI()
    api.include_router(simulator_router)
    api.state.simulator = SimulatorManager(interval_seconds=0.1, seed=13)

    with TestClient(api) as client:
        initial = client.get("/api/simulator/status")
        assert initial.status_code == 200
        assert initial.json()["machine_count"] == 3

        interval = client.put(
            "/api/simulator/interval",
            json={"interval_seconds": 2.5},
        )
        assert interval.status_code == 200
        assert interval.json()["interval_seconds"] == 2.5
        invalid_interval = client.put(
            "/api/simulator/interval",
            json={"interval_seconds": 0.05},
        )
        assert invalid_interval.status_code == 422

        started = client.post("/api/simulator/start", params={"machine_id": "MACHINE_001"})
        assert started.status_code == 200
        assert started.json()["machines"][0]["state"] == "running"

        scenario = client.put(
            "/api/simulator/scenario",
            json={"machine_id": "MACHINE_001", "scenario": "gradual_deterioration"},
        )
        assert scenario.status_code == 200

        time.sleep(0.15)
        active = client.get(
            "/api/simulator/status",
            params={"machine_id": "MACHINE_001"},
        ).json()
        reading = active["machines"][0]["latest_reading"]
        assert reading["data_source"] == "simulated"
        assert reading["model_schema"] == "ai4i_2020"
        assert set(reading["model_features"]) == set(AI4I_FEATURE_NAMES)

        missing = client.post(
            "/api/simulator/start",
            params={"machine_id": "MACHINE_999"},
        )
        assert missing.status_code == 404

        stopped = client.post("/api/simulator/stop", params={"machine_id": "MACHINE_001"})
        assert stopped.status_code == 200
        assert stopped.json()["machines"][0]["state"] == "stopped"
