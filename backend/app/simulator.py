import asyncio
import logging
import math
import os
import random
import re
from collections.abc import Awaitable, Callable
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

logger = logging.getLogger(__name__)

ScenarioName = Literal[
    "normal",
    "gradual_deterioration",
    "temperature_rise",
    "vibration_rise",
    "sudden_change",
    "failure",
    "recovery",
]

AI4I_FEATURE_NAMES = (
    "Type",
    "Air temperature",
    "Process temperature",
    "Rotational speed",
    "Torque",
    "Tool wear",
)


class SensorValues(BaseModel):
    model_config = ConfigDict(extra="forbid")

    temperature_c: float
    air_temperature_c: float
    vibration_mm_s: float
    pressure_bar: float
    rotational_speed_rpm: float
    torque_nm: float
    current_a: float
    power_kw: float
    load_fraction: float
    tool_wear_min: float

    @field_validator("*")
    @classmethod
    def values_must_be_finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("sensor values must be finite numbers")
        return value


class TelemetryMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    machine_id: str
    timestamp: datetime
    sequence_number: int = Field(gt=0)
    data_source: Literal["simulated", "mqtt", "rest"]
    model_schema: Literal["ai4i_2020"] = "ai4i_2020"
    scenario: ScenarioName
    operating_status: Literal["running", "failed", "recovering"]
    simulated_failure_event: bool
    abnormal_behavior: bool
    sensor_values: SensorValues
    model_features: dict[str, str | float]
    units: dict[str, str]

    @field_validator("machine_id")
    @classmethod
    def machine_id_must_be_valid(cls, value: str) -> str:
        if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", value) is None:
            raise ValueError("machine_id contains unsupported characters")
        return value

    @field_validator("timestamp")
    @classmethod
    def timestamp_must_be_timezone_aware(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("timestamp must include a timezone")
        if value > datetime.now(timezone.utc) + timedelta(minutes=5):
            raise ValueError("timestamp cannot be more than five minutes in the future")
        return value

    @model_validator(mode="after")
    def validate_ai4i_mapping(self) -> "TelemetryMessage":
        if set(self.model_features) != set(AI4I_FEATURE_NAMES):
            raise ValueError("model_features must match the AI4I 2020 feature schema")
        if self.model_features["Type"] not in {"L", "M", "H"}:
            raise ValueError("AI4I Type must be L, M, or H")

        corresponding_values = {
            "Air temperature": self.sensor_values.air_temperature_c + 273.15,
            "Process temperature": self.sensor_values.temperature_c + 273.15,
            "Rotational speed": self.sensor_values.rotational_speed_rpm,
            "Torque": self.sensor_values.torque_nm,
            "Tool wear": self.sensor_values.tool_wear_min,
        }
        for feature, expected in corresponding_values.items():
            value = self.model_features[feature]
            if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(f"AI4I feature {feature} must be a finite number")
            if not math.isclose(float(value), expected, abs_tol=0.002):
                raise ValueError(f"AI4I feature {feature} does not match sensor values and units")

        required_units = {
            "temperature_c": "°C",
            "air_temperature_c": "°C",
            "vibration_mm_s": "mm/s",
            "pressure_bar": "bar",
            "rotational_speed_rpm": "rpm",
            "torque_nm": "Nm",
            "current_a": "A",
            "power_kw": "kW",
            "load_fraction": "fraction",
            "tool_wear_min": "min",
            "Air temperature": "K",
            "Process temperature": "K",
            "Rotational speed": "rpm",
            "Torque": "Nm",
            "Tool wear": "min",
        }
        if any(self.units.get(key) != unit for key, unit in required_units.items()):
            raise ValueError("telemetry units do not match the declared measurement schema")
        return self


class ScenarioRequest(BaseModel):
    machine_id: str
    scenario: ScenarioName


class MachineRequest(BaseModel):
    machine_id: str


class IntervalRequest(BaseModel):
    interval_seconds: float = Field(ge=0.1, le=3600)


class MachineSimulator:
    def __init__(self, machine_id: str, machine_type: str, seed: int) -> None:
        self.machine_id = machine_id
        self.machine_type = machine_type
        self._random = random.Random(seed)
        self.sequence_number = 0
        self.scenario: ScenarioName = "normal"
        self.abnormal_behavior = False
        self._deterioration = 0.0
        self._tool_wear = 0.0
        self._scenario_steps = 0

    def set_scenario(self, scenario: ScenarioName) -> None:
        self.scenario = scenario
        self._scenario_steps = 0
        if scenario == "recovery":
            self._deterioration = max(self._deterioration, 0.5)

    def trigger_abnormal(self) -> None:
        self.abnormal_behavior = True

    def restore_normal(self) -> None:
        self.scenario = "normal"
        self.abnormal_behavior = False
        self._deterioration = 0.0
        self._scenario_steps = 0

    def next_reading(self) -> dict:
        self.sequence_number += 1
        self._scenario_steps += 1
        scenario = self.scenario

        if scenario == "gradual_deterioration":
            self._deterioration = min(1.0, self._deterioration + 0.015)
        elif scenario == "recovery":
            self._deterioration = max(0.0, self._deterioration - 0.025)
            if self._deterioration < 1e-9:
                self._deterioration = 0.0

        type_index = {"L": 0, "M": 1, "H": 2}[self.machine_type]
        load_fraction = (0.42, 0.54, 0.66)[type_index]
        if scenario == "sudden_change" and self._scenario_steps >= 2:
            load_fraction = min(0.95, load_fraction + 0.22)
        if self.abnormal_behavior:
            load_fraction = min(0.98, load_fraction + 0.2)

        air_temperature_c = (
            22.0
            + type_index * 1.2
            + self._random.uniform(-0.3, 0.3)
        )
        temperature_rise = (
            min(15.0, self._scenario_steps * 0.25)
            if scenario == "temperature_rise"
            else 0.0
        )
        process_temperature_c = (
            air_temperature_c
            + 7.0
            + load_fraction * 5.0
            + 0.7
            + self._deterioration * 6.0
            + temperature_rise
        )
        if self.abnormal_behavior:
            process_temperature_c += 8.0

        vibration_mm_s = (
            0.7
            + load_fraction * 1.2
            + self._deterioration * 2.0
            + self._random.uniform(-0.05, 0.05)
        )
        if scenario == "vibration_rise":
            vibration_mm_s += min(8.0, self._scenario_steps * 0.12)
        if self.abnormal_behavior:
            vibration_mm_s += 4.0

        rotational_speed = 2600.0 - load_fraction * 700.0 - self._deterioration * 200.0
        torque = 12.0 + load_fraction * 60.0 + self._deterioration * 5.0
        tool_wear = self._tool_wear
        operating_status: Literal["running", "failed", "recovering"] = "running"
        if scenario == "failure":
            rotational_speed = 0.0
            torque = 0.0
            operating_status = "failed"
        elif scenario == "recovery":
            operating_status = "recovering"
        else:
            self._tool_wear = min(253.0, self._tool_wear + 0.4)

        rotational_speed += self._random.uniform(-8.0, 8.0) if rotational_speed else 0.0
        torque += self._random.uniform(-0.4, 0.4) if torque else 0.0
        power_kw = torque * rotational_speed * (2.0 * 3.141592653589793 / 60.0) / 1000.0
        current_a = 1.5 + power_kw * 0.55 + self._deterioration * 1.5
        if self.abnormal_behavior:
            current_a += 2.0

        sensor_values = {
            "temperature_c": round(process_temperature_c, 3),
            "air_temperature_c": round(air_temperature_c, 3),
            "vibration_mm_s": round(vibration_mm_s, 3),
            "pressure_bar": round(4.2 + load_fraction * 1.8, 3),
            "rotational_speed_rpm": round(rotational_speed, 3),
            "torque_nm": round(torque, 3),
            "current_a": round(current_a, 3),
            "power_kw": round(power_kw, 3),
            "load_fraction": round(load_fraction, 3),
            "tool_wear_min": round(tool_wear, 3),
        }
        model_features: dict[str, str | float] = {
            "Type": self.machine_type,
            "Air temperature": round(air_temperature_c + 273.15, 3),
            "Process temperature": round(process_temperature_c + 273.15, 3),
            "Rotational speed": round(rotational_speed, 3),
            "Torque": round(torque, 3),
            "Tool wear": round(tool_wear, 3),
        }

        message = TelemetryMessage(
            machine_id=self.machine_id,
            timestamp=datetime.now(timezone.utc),
            sequence_number=self.sequence_number,
            data_source="simulated",
            scenario=scenario,
            operating_status=operating_status,
            simulated_failure_event=scenario == "failure",
            abnormal_behavior=self.abnormal_behavior,
            sensor_values=sensor_values,
            model_features=model_features,
            units={
                "temperature_c": "°C",
                "air_temperature_c": "°C",
                "vibration_mm_s": "mm/s",
                "pressure_bar": "bar",
                "rotational_speed_rpm": "rpm",
                "torque_nm": "Nm",
                "current_a": "A",
                "power_kw": "kW",
                "load_fraction": "fraction",
                "tool_wear_min": "min",
                "Air temperature": "K",
                "Process temperature": "K",
                "Rotational speed": "rpm",
                "Torque": "Nm",
                "Tool wear": "min",
            },
        )
        if scenario == "recovery" and self._deterioration == 0:
            self.scenario = "normal"
        return message.model_dump(mode="json")


@dataclass
class _MachineState:
    simulator: MachineSimulator
    running: bool = False
    paused: bool = False
    last_error: str | None = None
    task: asyncio.Task[None] | None = None
    wake_event: asyncio.Event = field(default_factory=asyncio.Event)
    resume_event: asyncio.Event = field(default_factory=asyncio.Event)
    latest_reading: dict | None = None


class MachineNotFoundError(LookupError):
    pass


class SimulatorManager:
    def __init__(self, interval_seconds: float = 5.0, seed: int = 2025) -> None:
        if not 0.1 <= interval_seconds <= 3600:
            raise ValueError("interval_seconds must be between 0.1 and 3600")
        self.interval_seconds = interval_seconds
        self.seed = seed
        machine_types = ("L", "M", "H")
        self._machines = {
            f"MACHINE_{index + 1:03d}": _MachineState(
                simulator=MachineSimulator(
                    machine_id=f"MACHINE_{index + 1:03d}",
                    machine_type=machine_types[index],
                    seed=seed + index,
                )
            )
            for index in range(3)
        }
        self._publisher: Callable[[dict], Awaitable[None]] | None = None
        for state in self._machines.values():
            state.resume_event.set()

    @property
    def machine_ids(self) -> tuple[str, ...]:
        return tuple(self._machines)

    def set_publisher(self, publisher: Callable[[dict], Awaitable[None]] | None) -> None:
        self._publisher = publisher

    def has_machine(self, machine_id: str) -> bool:
        return machine_id in self._machines

    def _select_machines(self, machine_id: str | None) -> list[_MachineState]:
        if machine_id is None:
            return list(self._machines.values())
        state = self._machines.get(machine_id)
        if state is None:
            raise MachineNotFoundError(f"Unknown machine: {machine_id}")
        return [state]

    async def start(self, machine_id: str | None = None) -> dict:
        for state in self._select_machines(machine_id):
            if state.task is not None and not state.task.done():
                continue
            state.running = True
            state.paused = False
            state.last_error = None
            state.resume_event.set()
            state.task = asyncio.create_task(
                self._run_machine(state),
                name=f"simulator-{state.simulator.machine_id}",
            )
        return self.status()

    async def stop(self, machine_id: str | None = None) -> dict:
        states = self._select_machines(machine_id)
        tasks = []
        for state in states:
            state.running = False
            state.paused = False
            state.resume_event.set()
            state.wake_event.set()
            if state.task is not None:
                tasks.append(state.task)
        if tasks:
            await asyncio.gather(*tasks)
        return self.status()

    async def pause(self, machine_id: str | None = None) -> dict:
        for state in self._select_machines(machine_id):
            if state.running:
                state.paused = True
                state.resume_event.clear()
                state.wake_event.set()
        return self.status()

    async def resume(self, machine_id: str | None = None) -> dict:
        for state in self._select_machines(machine_id):
            if state.running and state.paused:
                state.paused = False
                state.resume_event.set()
                state.wake_event.set()
        return self.status()

    def set_scenario(self, machine_id: str, scenario: ScenarioName) -> dict:
        state = self._select_machines(machine_id)[0]
        state.simulator.set_scenario(scenario)
        return self.status()

    def trigger_abnormal(self, machine_id: str) -> dict:
        state = self._select_machines(machine_id)[0]
        state.simulator.trigger_abnormal()
        return self.status()

    def restore_normal(self, machine_id: str) -> dict:
        state = self._select_machines(machine_id)[0]
        state.simulator.restore_normal()
        return self.status()

    def set_interval(self, interval_seconds: float) -> dict:
        if not 0.1 <= interval_seconds <= 3600:
            raise ValueError("interval_seconds must be between 0.1 and 3600")
        self.interval_seconds = interval_seconds
        return self.status()

    def status(self, machine_id: str | None = None) -> dict:
        machines = self._select_machines(machine_id)
        machine_statuses = []
        equipment_types = ("Pump", "Compressor", "Motor")
        for index, state in enumerate(machines):
            machine_index = tuple(self._machines).index(state.simulator.machine_id)
            if state.last_error is not None:
                machine_state = "error"
            elif state.paused:
                machine_state = "paused"
            elif state.running:
                machine_state = "running"
            else:
                machine_state = "stopped"
            machine_statuses.append(
                {
                    "machine_id": state.simulator.machine_id,
                    "name": f"{equipment_types[machine_index]} {machine_index + 1}",
                    "equipment_type": equipment_types[machine_index],
                    "location": f"Zone {machine_index + 1}",
                    "machine_type": state.simulator.machine_type,
                    "state": machine_state,
                    "scenario": state.simulator.scenario,
                    "abnormal_behavior": state.simulator.abnormal_behavior,
                    "sequence_number": state.simulator.sequence_number,
                    "last_error": state.last_error,
                    "latest_reading": deepcopy(state.latest_reading),
                }
            )
        return {
            "data_source": "simulated",
            "interval_seconds": self.interval_seconds,
            "machine_count": len(self._machines),
            "machines": machine_statuses,
        }

    async def shutdown(self) -> None:
        await self.stop()

    async def _run_machine(self, state: _MachineState) -> None:
        while state.running:
            if state.paused:
                state.resume_event.clear()
                if state.paused and state.running:
                    await state.resume_event.wait()
                continue

            state.wake_event.clear()
            if not state.running or state.paused:
                continue
            try:
                reading = state.simulator.next_reading()
                state.latest_reading = reading
            except Exception as error:
                state.last_error = f"{type(error).__name__}: {error}"
                state.running = False
                logger.exception("Simulator stopped for %s", state.simulator.machine_id)
                return
            if self._publisher is not None:
                try:
                    await self._publisher(reading)
                except Exception as error:
                    state.last_error = f"{type(error).__name__}: {error}"
                    state.running = False
                    logger.exception(
                        "Simulator publishing failed for %s",
                        state.simulator.machine_id,
                    )
                    return

            try:
                await asyncio.wait_for(
                    state.wake_event.wait(),
                    timeout=self.interval_seconds,
                )
            except asyncio.TimeoutError:
                pass


router = APIRouter(tags=["simulator"])


def _manager(request: Request) -> SimulatorManager:
    return request.app.state.simulator


def _validate_machine(manager: SimulatorManager, machine_id: str) -> None:
    if not manager.has_machine(machine_id):
        raise HTTPException(status_code=404, detail=f"Unknown machine: {machine_id}")


@router.get("/api/simulator/status")
def simulator_status(request: Request, machine_id: str | None = None) -> dict:
    manager = _manager(request)
    if machine_id is not None:
        _validate_machine(manager, machine_id)
    return manager.status(machine_id)


@router.post("/api/simulator/start")
async def start_simulator(request: Request, machine_id: str | None = None) -> dict:
    manager = _manager(request)
    if machine_id is not None:
        _validate_machine(manager, machine_id)
    return await manager.start(machine_id)


@router.post("/api/simulator/stop")
async def stop_simulator(request: Request, machine_id: str | None = None) -> dict:
    manager = _manager(request)
    if machine_id is not None:
        _validate_machine(manager, machine_id)
    return await manager.stop(machine_id)


@router.post("/api/simulator/pause")
async def pause_simulator(request: Request, machine_id: str | None = None) -> dict:
    manager = _manager(request)
    if machine_id is not None:
        _validate_machine(manager, machine_id)
    return await manager.pause(machine_id)


@router.post("/api/simulator/resume")
async def resume_simulator(request: Request, machine_id: str | None = None) -> dict:
    manager = _manager(request)
    if machine_id is not None:
        _validate_machine(manager, machine_id)
    return await manager.resume(machine_id)


@router.put("/api/simulator/scenario")
def set_simulator_scenario(request: Request, payload: ScenarioRequest) -> dict:
    manager = _manager(request)
    _validate_machine(manager, payload.machine_id)
    return manager.set_scenario(payload.machine_id, payload.scenario)


@router.post("/api/simulator/abnormal")
def trigger_simulator_abnormal(request: Request, payload: MachineRequest) -> dict:
    manager = _manager(request)
    _validate_machine(manager, payload.machine_id)
    return manager.trigger_abnormal(payload.machine_id)


@router.post("/api/simulator/restore")
def restore_simulator_normal(request: Request, payload: MachineRequest) -> dict:
    manager = _manager(request)
    _validate_machine(manager, payload.machine_id)
    return manager.restore_normal(payload.machine_id)


@router.put("/api/simulator/interval")
def set_simulator_interval(request: Request, payload: IntervalRequest) -> dict:
    return _manager(request).set_interval(payload.interval_seconds)


def create_simulator_from_environment() -> SimulatorManager:
    interval_seconds = float(os.getenv("ML_SIMULATOR_INTERVAL_SECONDS", "5"))
    seed = int(os.getenv("ML_SIMULATOR_SEED", "2025"))
    return SimulatorManager(interval_seconds=interval_seconds, seed=seed)
