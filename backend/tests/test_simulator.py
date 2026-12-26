import asyncio
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError
import pytest

from app import streaming_storage
from app.main import simulator_autostart_enabled
from app.database import Base
from app.models import MachineRecord
from app.prediction_scheduler import LivePredictionEventHub
from app.sensor_processing import SensorProcessor
from app.simulator import (
    AI4I_FEATURE_NAMES,
    MachineSimulator,
    SIMULATED_LIFESPAN_CYCLES,
    SimulatorManager,
    TelemetryMessage,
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

    assert statuses[0]["name"] == "Motor 1"
    assert statuses[0]["equipment_type"] == "Motor"
    assert statuses[0]["location"] == "Zone 1"
    assert statuses[1]["name"] == "Compressor 2"
    assert statuses[2]["name"] == "Pump 3"


def test_equipment_profiles_generate_normal_measurements_with_consistent_units() -> None:
    profiles = (
        (
            "Pump",
            "L",
            {
                "temperature_c": (30, 65),
                "vibration_mm_s": (0, 2.8),
                "flow_rate_m3_h": (90, 110),
                "pump_head_m": (35, 45),
                "rotational_speed_rpm": (1400, 1500),
                "current_a": (0, 40),
                "power_kw": (0, 22),
            },
        ),
        (
            "Compressor",
            "M",
            {
                "temperature_c": (60, 85),
                "vibration_mm_s": (0, 2.8),
                "pressure_bar": (7.5, 8.5),
                "rotational_speed_rpm": (1400, 1500),
                "current_a": (0, 100),
                "air_delivery_m3_min": (8, 11),
                "power_kw": (0, 55),
            },
        ),
        (
            "Motor",
            "H",
            {
                "temperature_c": (40, 70),
                "vibration_mm_s": (0, 2.8),
                "rotational_speed_rpm": (1400, 1500),
                "current_a": (0, 50),
                "voltage_v": (380, 420),
                "power_kw": (0, 30),
            },
        ),
    )

    for index, (equipment_type, machine_type, ranges) in enumerate(profiles):
        reading = MachineSimulator(
            f"MACHINE_{index + 1:03d}",
            machine_type,
            seed=90 + index,
            equipment_type=equipment_type,
        ).next_reading()
        validated = TelemetryMessage.model_validate(reading)

        for measurement, (minimum, maximum) in ranges.items():
            value = getattr(validated.sensor_values, measurement)
            assert minimum <= value <= maximum, (equipment_type, measurement, value)

        if equipment_type == "Pump":
            assert 4.8 <= validated.sensor_values.pressure_bar <= 5.2
            assert validated.sensor_values.air_delivery_m3_min is None
        elif equipment_type == "Compressor":
            assert validated.sensor_values.flow_rate_m3_h is None
            assert validated.sensor_values.pump_head_m is None
        else:
            assert validated.sensor_values.voltage_v is not None
            assert validated.units["voltage_v"] == "V"


def test_profile_simulation_varies_naturally_within_normal_reference_ranges() -> None:
    simulator = MachineSimulator("MACHINE_003", "H", seed=113, equipment_type="Motor")
    readings = [simulator.next_reading() for _ in range(30)]
    sensors = [reading["sensor_values"] for reading in readings]

    assert len({sensor["load_fraction"] for sensor in sensors}) > 5
    assert len({sensor["temperature_c"] for sensor in sensors}) > 5
    assert len({sensor["vibration_mm_s"] for sensor in sensors}) > 5
    assert len({sensor["pressure_bar"] for sensor in sensors}) > 5
    assert all(40 <= sensor["temperature_c"] <= 70 for sensor in sensors)
    assert all(0 <= sensor["vibration_mm_s"] <= 2.8 for sensor in sensors)
    assert all(380 <= sensor["voltage_v"] <= 420 for sensor in sensors)


def test_profile_process_temperature_has_thermal_inertia() -> None:
    simulator = MachineSimulator(
        "MACHINE_003",
        "H",
        seed=113,
        equipment_type="Motor",
    )
    temperatures = [
        simulator.next_reading()["sensor_values"]["temperature_c"]
        for _ in range(30)
    ]

    assert len(set(temperatures)) > 5
    assert max(
        abs(current - previous)
        for previous, current in zip(temperatures, temperatures[1:])
    ) < 1.0


def test_simulated_rul_is_separate_and_scenario_sensitive() -> None:
    simulator = MachineSimulator("MACHINE_001", "L", seed=114, equipment_type="Pump")
    normal = simulator.next_reading()["simulation_estimate"]
    assert normal["source"] == "simulator"
    assert normal["remaining_useful_life_cycles"] > 0
    assert "failure_probability" not in normal

    normal_follow_up = simulator.next_reading()["simulation_estimate"]
    assert (
        0
        < normal["remaining_useful_life_cycles"]
        - normal_follow_up["remaining_useful_life_cycles"]
        <= 2
    )

    simulator.set_scenario("gradual_deterioration")
    deteriorating = simulator.next_reading()["simulation_estimate"]
    assert deteriorating["remaining_useful_life_cycles"] < normal["remaining_useful_life_cycles"]

    simulator.set_scenario("failure")
    failure = simulator.next_reading()["simulation_estimate"]
    assert failure["remaining_useful_life_cycles"] == 0


def test_normal_simulator_life_estimate_matches_its_cycle_progression() -> None:
    simulator = MachineSimulator(
        "MACHINE_001",
        "L",
        seed=116,
        equipment_type="Motor",
    )

    for _ in range(100):
        reading = simulator.next_reading()

    assert reading["sequence_number"] == 100
    assert (
        reading["simulation_estimate"]["remaining_useful_life_cycles"]
        == SIMULATED_LIFESPAN_CYCLES - 100
    )


def test_simulation_estimates_cannot_be_attached_to_real_telemetry() -> None:
    reading = MachineSimulator(
        "MACHINE_001",
        "L",
        seed=115,
        equipment_type="Pump",
    ).next_reading()
    reading["data_source"] = "rest"

    with pytest.raises(ValidationError):
        TelemetryMessage.model_validate(reading)


def test_profile_simulation_scenarios_cross_the_reference_bands() -> None:
    pump = MachineSimulator("MACHINE_001", "L", seed=91, equipment_type="Pump")
    pump.set_scenario("gradual_deterioration")
    for _ in range(700):
        pump_reading = pump.next_reading()
    assert pump_reading["sensor_values"]["temperature_c"] > 80
    assert pump_reading["sensor_values"]["vibration_mm_s"] > 4.5
    assert pump_reading["sensor_values"]["flow_rate_m3_h"] < 70
    assert pump_reading["sensor_values"]["pump_head_m"] < 30

    compressor = MachineSimulator("MACHINE_002", "M", seed=92, equipment_type="Compressor")
    compressor.set_scenario("gradual_deterioration")
    for _ in range(700):
        compressor_reading = compressor.next_reading()
    assert compressor_reading["sensor_values"]["temperature_c"] > 95
    assert compressor_reading["sensor_values"]["pressure_bar"] > 9
    assert compressor_reading["sensor_values"]["air_delivery_m3_min"] < 6

    motor = MachineSimulator("MACHINE_003", "H", seed=93, equipment_type="Motor")
    motor.set_scenario("temperature_rise")
    for _ in range(25):
        motor_reading = motor.next_reading()
    assert motor_reading["sensor_values"]["temperature_c"] > 85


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


def test_simulator_idle_timeout_uses_client_activity_not_generated_readings() -> None:
    async def exercise() -> None:
        simulator = SimulatorManager(interval_seconds=0.1, seed=7)
        await simulator.start("MACHINE_001")
        state = simulator._machines["MACHINE_001"]
        started_activity = state.last_activity

        await asyncio.sleep(0.12)
        assert state.last_activity == started_activity

        state.last_activity -= 120
        simulator.touch_activity()
        await simulator.stop_if_idle(timeout_seconds=60)
        assert simulator.status("MACHINE_001")["machines"][0]["state"] == "running"

        state.last_activity -= 120
        await simulator.stop_if_idle(timeout_seconds=60)
        assert simulator.status("MACHINE_001")["machines"][0]["state"] == "stopped"
        await simulator.shutdown()

    asyncio.run(exercise())


def test_simulator_autostart_is_disabled_on_railway(monkeypatch) -> None:
    monkeypatch.setattr("app.main.RAILWAY_ENVIRONMENT", True)
    monkeypatch.setenv("ML_SIMULATOR_AUTOSTART", "true")
    assert simulator_autostart_enabled() is False

    monkeypatch.setattr("app.main.RAILWAY_ENVIRONMENT", False)
    assert simulator_autostart_enabled() is True


def test_simulator_activity_endpoint_refreshes_active_machine_lease() -> None:
    simulator = SimulatorManager(interval_seconds=0.1, seed=7)
    state = simulator._machines["MACHINE_001"]
    state.running = True
    state.last_activity -= 120
    previous_activity = state.last_activity
    api = FastAPI()
    api.include_router(simulator_router)
    api.state.simulator = simulator

    with TestClient(api) as client:
        response = client.post("/api/simulator/activity")

    assert response.status_code == 200
    assert state.last_activity > previous_activity


def test_simulator_interval_update_wakes_the_existing_machine_loop() -> None:
    async def exercise() -> None:
        simulator = SimulatorManager(interval_seconds=2.0, seed=29)
        await simulator.start("MACHINE_001")
        await asyncio.sleep(0.02)
        initial_sequence = simulator.status("MACHINE_001")["machines"][0][
            "sequence_number"
        ]
        assert initial_sequence > 0

        simulator.set_interval(0.1)
        await asyncio.sleep(0.3)
        updated_sequence = simulator.status("MACHINE_001")["machines"][0][
            "sequence_number"
        ]

        await simulator.shutdown()
        assert updated_sequence > initial_sequence

    asyncio.run(exercise())


def test_restart_replaces_the_existing_machine_loop_without_duplicates() -> None:
    async def exercise() -> None:
        simulator = SimulatorManager(interval_seconds=0.1, seed=19)
        await simulator.start("MACHINE_001")
        first_task = simulator._machines["MACHINE_001"].task
        await simulator.restart("MACHINE_001")
        restarted_task = simulator._machines["MACHINE_001"].task

        assert first_task is not restarted_task
        assert first_task is not None and first_task.done()
        assert simulator.status("MACHINE_001")["machines"][0]["state"] == "running"
        await simulator.shutdown()

    asyncio.run(exercise())


def test_reset_recreates_the_machine_from_its_initial_state() -> None:
    async def exercise() -> None:
        simulator = SimulatorManager(interval_seconds=0.1, seed=19)
        await simulator.start("MACHINE_001")
        await asyncio.sleep(0.12)
        assert simulator.status("MACHINE_001")["machines"][0]["sequence_number"] > 1
        simulator.set_scenario("MACHINE_001", "gradual_deterioration")

        await simulator.reset("MACHINE_001")
        await asyncio.sleep(0.01)
        machine = simulator.status("MACHINE_001")["machines"][0]

        assert machine["state"] == "running"
        assert machine["scenario"] == "normal"
        assert machine["sequence_number"] == 1
        expected = MachineSimulator(
            "MACHINE_001",
            "L",
            seed=19,
            equipment_type="Motor",
        ).next_reading()
        assert machine["latest_reading"]["sensor_values"] == expected["sensor_values"]
        await simulator.shutdown()

    asyncio.run(exercise())


def test_simulator_api_tracks_current_and_cumulative_runtime(
    tmp_path,
    monkeypatch,
) -> None:
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from app import streaming_storage
    from app.database import Base

    database_engine = create_engine(
        f"sqlite:///{tmp_path / 'runtime.sqlite3'}",
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(database_engine)
    monkeypatch.setattr(
        streaming_storage,
        "SessionLocal",
        sessionmaker(bind=database_engine),
    )

    api = FastAPI()
    api.include_router(simulator_router)
    api.state.simulator = SimulatorManager(interval_seconds=0.1, seed=17)

    with TestClient(api) as client:
        started = client.post(
            "/api/simulator/start",
            params={"machine_id": "MACHINE_001"},
        )
        assert started.status_code == 200
        assert started.json()["machines"][0]["current_run_started_at"] is not None

        time.sleep(0.1)
        paused = client.post(
            "/api/simulator/pause",
            params={"machine_id": "MACHINE_001"},
        )
        paused_machine = paused.json()["machines"][0]
        assert paused_machine["current_run_started_at"] is None
        paused_total = paused_machine["cumulative_runtime_seconds"]

        resumed = client.post(
            "/api/simulator/resume",
            params={"machine_id": "MACHINE_001"},
        )
        assert resumed.json()["machines"][0]["current_run_started_at"] is not None

        time.sleep(0.1)
        stopped = client.post(
            "/api/simulator/stop",
            params={"machine_id": "MACHINE_001"},
        )
        stopped_machine = stopped.json()["machines"][0]
        assert stopped_machine["current_run_started_at"] is None
        assert stopped_machine["cumulative_runtime_seconds"] >= paused_total

    database_engine.dispose()


def test_simulator_reset_api_resets_all_registered_machines(
    tmp_path,
    monkeypatch,
) -> None:
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    database_engine = create_engine(
        f"sqlite:///{tmp_path / 'reset.sqlite3'}",
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(database_engine)
    monkeypatch.setattr(
        streaming_storage,
        "SessionLocal",
        sessionmaker(bind=database_engine),
    )
    db = streaming_storage.SessionLocal()
    try:
        db.add_all(
            [
                MachineRecord(machine_id=machine_id, data_source="simulated")
                for machine_id in ("MACHINE_001", "MACHINE_002", "MACHINE_003")
            ]
        )
        db.commit()
    finally:
        db.close()

    simulator = SimulatorManager(interval_seconds=0.1, seed=23)
    api = FastAPI()
    api.include_router(simulator_router)
    api.state.simulator = simulator
    api.state.prediction_scheduler = SimpleNamespace(
        reset_machines=AsyncMock(),
    )
    api.state.alert_service = SimpleNamespace(
        reset_machines=AsyncMock(),
    )
    api.state.sensor_processor = SensorProcessor(simulator.machine_ids)
    api.state.streaming_event_hub = LivePredictionEventHub()
    api.state.sensor_storage_lock = asyncio.Lock()

    with TestClient(api) as client:
        missing_confirmation = client.post("/api/simulator/reset")
        assert missing_confirmation.status_code == 422

        response = client.post(
            "/api/simulator/reset",
            params={"clear_history": "true"},
        )
        assert response.status_code == 200
        assert all(
            machine["state"] == "running"
            and machine["scenario"] == "normal"
            and machine["sequence_number"] == 0
            for machine in response.json()["machines"]
        )
        api.state.prediction_scheduler.reset_machines.assert_awaited_once_with(
            list(simulator.machine_ids)
        )
        api.state.alert_service.reset_machines.assert_awaited_once_with(
            list(simulator.machine_ids)
        )
        client.post("/api/simulator/stop")

    database_engine.dispose()


def test_simulator_api_exposes_status_controls_and_ai4i_readings(
    tmp_path,
    monkeypatch,
) -> None:
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from app import streaming_storage
    from app.database import Base

    database_engine = create_engine(
        f"sqlite:///{tmp_path / 'simulator.sqlite3'}",
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(database_engine)
    monkeypatch.setattr(
        streaming_storage,
        "SessionLocal",
        sessionmaker(bind=database_engine),
    )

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
        assert 40 <= reading["sensor_values"]["temperature_c"] <= 70
        assert 380 <= reading["sensor_values"]["voltage_v"] <= 420
        assert reading["sensor_values"]["flow_rate_m3_h"] is None

        missing = client.post(
            "/api/simulator/start",
            params={"machine_id": "MACHINE_999"},
        )
        assert missing.status_code == 404

        stopped = client.post("/api/simulator/stop", params={"machine_id": "MACHINE_001"})
        assert stopped.status_code == 200
        assert stopped.json()["machines"][0]["state"] == "stopped"

        restarted = client.post(
            "/api/simulator/restart",
            params={"machine_id": "MACHINE_001"},
        )
        assert restarted.status_code == 200
        assert restarted.json()["machines"][0]["state"] == "running"

        stopped_again = client.post(
            "/api/simulator/stop",
            params={"machine_id": "MACHINE_001"},
        )
        assert stopped_again.status_code == 200
    database_engine.dispose()
