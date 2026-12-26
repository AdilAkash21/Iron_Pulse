import asyncio
import logging
import math
import os
import random
import re
import time
from collections.abc import Awaitable, Callable
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Literal

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.ai4i_features import AI4I_FEATURE_NAMES
from app.streaming_storage import (
    clear_machine_history,
    get_machine_runtime_status,
    update_machine_runtime_statuses,
)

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

MACHINE_EQUIPMENT_TYPES = ("Motor", "Compressor", "Pump")
SIMULATED_LIFESPAN_CYCLES = 20_000
_NORMAL_DETERIORATION_RATE = 1.0 / SIMULATED_LIFESPAN_CYCLES
_OPERATING_PROFILES = {
    "Pump": {
        "capacity_kw": 22.0,
        "temperature_c": 45.0,
        "pressure_bar": 5.0,
        "flow_rate_m3_h": 100.0,
        "pump_head_m": 40.0,
    },
    "Compressor": {
        "capacity_kw": 55.0,
        "temperature_c": 72.0,
        "pressure_bar": 8.0,
        "air_delivery_m3_min": 9.5,
    },
    "Motor": {
        "capacity_kw": 30.0,
        "temperature_c": 55.0,
        "pressure_bar": 5.0,
        "voltage_v": 400.0,
    },
}
_SCENARIO_DETERIORATION_RATE = 0.0015


class SensorValues(BaseModel):
    model_config = ConfigDict(extra="forbid")

    temperature_c: float | None = None
    air_temperature_c: float | None = None
    vibration_mm_s: float | None = None
    pressure_bar: float | None = None
    rotational_speed_rpm: float | None = None
    torque_nm: float | None = None
    current_a: float | None = None
    power_kw: float | None = None
    load_fraction: float | None = None
    tool_wear_min: float | None = None
    voltage_v: float | None = None
    air_delivery_m3_min: float | None = None
    flow_rate_m3_h: float | None = None
    pump_head_m: float | None = None

    @field_validator("*")
    @classmethod
    def values_must_be_finite(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError("sensor values must be finite numbers")
        return value


class SimulationEstimate(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    source: Literal["simulator"] = "simulator"
    remaining_useful_life_cycles: int = Field(ge=0)


class TelemetryMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    machine_id: str
    timestamp: datetime
    sequence_number: int = Field(gt=0)
    data_source: Literal["simulated", "mqtt", "rest"]
    model_schema: Literal["ai4i_2020", "generic_industrial"] = "ai4i_2020"
    scenario: ScenarioName | None = None
    operating_status: Literal["running", "failed", "recovering"] | None = None
    simulated_failure_event: bool | None = None
    abnormal_behavior: bool | None = None
    sensor_values: SensorValues = Field(default_factory=SensorValues)
    model_features: dict[str, str | float]
    units: dict[str, str] = Field(default_factory=dict)
    simulation_estimate: SimulationEstimate | None = None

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
        if self.simulation_estimate is not None and self.data_source != "simulated":
            raise ValueError("simulation estimates are only valid for simulated telemetry")
        if not self.model_features:
            raise ValueError("model_features must contain at least one named model input")
        if any(not name.strip() for name in self.model_features):
            raise ValueError("model feature names cannot be empty")
        for name, value in self.model_features.items():
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError(f"model feature {name} must be finite")
            if isinstance(value, str) and not value.strip():
                raise ValueError(f"model feature {name} cannot be blank")
        if self.model_schema == "generic_industrial":
            return self
        if set(self.model_features) != set(AI4I_FEATURE_NAMES):
            raise ValueError("AI4I model_features must match the AI4I 2020 feature schema")
        if self.model_features["Type"] not in {"L", "M", "H"}:
            raise ValueError("AI4I Type must be L, M, or H")

        if (
            self.sensor_values.air_temperature_c is None
            or self.sensor_values.temperature_c is None
            or self.sensor_values.rotational_speed_rpm is None
            or self.sensor_values.torque_nm is None
            or self.sensor_values.tool_wear_min is None
        ):
            raise ValueError("AI4I telemetry requires its corresponding sensor measurements")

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
        optional_units = {
            "voltage_v": "V",
            "air_delivery_m3_min": "m³/min",
            "flow_rate_m3_h": "m³/h",
            "pump_head_m": "m",
        }
        if any(
            getattr(self.sensor_values, field_name) is not None
            and self.units.get(field_name) != unit
            for field_name, unit in optional_units.items()
        ):
            raise ValueError("optional telemetry units do not match the declared measurements")
        return self


class ScenarioRequest(BaseModel):
    machine_id: str
    scenario: ScenarioName


class MachineRequest(BaseModel):
    machine_id: str


class IntervalRequest(BaseModel):
    interval_seconds: float = Field(ge=0.1, le=3600)


class MachineSimulator:
    def __init__(
        self,
        machine_id: str,
        machine_type: str,
        seed: int,
        equipment_type: str | None = None,
    ) -> None:
        if equipment_type is not None and equipment_type not in _OPERATING_PROFILES:
            raise ValueError(f"unsupported simulated equipment type: {equipment_type}")
        self.machine_id = machine_id
        self.machine_type = machine_type
        self.equipment_type = equipment_type
        self._random = random.Random(seed)
        self.sequence_number = 0
        self.scenario: ScenarioName = "normal"
        self.abnormal_behavior = False
        self._deterioration = 0.0
        self._load_variation = 0.0
        self._tool_wear = 0.0
        self._scenario_steps = 0
        self._ambient_offset = 0.0
        self._process_temperature_c = (
            float(_OPERATING_PROFILES[equipment_type]["temperature_c"])
            if equipment_type is not None
            else None
        )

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
            self._deterioration = min(
                1.0,
                self._deterioration + _SCENARIO_DETERIORATION_RATE,
            )
        elif scenario == "recovery":
            self._deterioration = max(0.0, self._deterioration - 0.025)
            if self._deterioration < 1e-9:
                self._deterioration = 0.0
        elif self.equipment_type is not None and scenario != "failure":
            self._deterioration = min(
                1.0,
                self._deterioration + _NORMAL_DETERIORATION_RATE,
            )

        if self.equipment_type is not None:
            return self._next_profile_reading(scenario)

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

    def _next_profile_reading(self, scenario: ScenarioName) -> dict:
        profile = _OPERATING_PROFILES[self.equipment_type]
        type_index = {"L": 0, "M": 1, "H": 2}[self.machine_type]
        base_load = (0.42, 0.54, 0.66)[type_index]
        self._load_variation = min(
            0.04,
            max(
                -0.04,
                self._load_variation * 0.72 + self._random.uniform(-0.025, 0.025),
            ),
        )
        scenario_load = (
            0.22
            if scenario == "sudden_change" and self._scenario_steps >= 2
            else 0.0
        )
        abnormal_load = 0.2 if self.abnormal_behavior else 0.0
        load_fraction = min(
            1.2,
            base_load
            + self._deterioration * 0.16
            + scenario_load
            + abnormal_load
            + self._load_variation,
        )
        load_increase = load_fraction - base_load

        ambient_temperature_c = 22.0 + type_index * 1.2
        self._ambient_offset = min(
            0.75,
            max(
                -0.75,
                self._ambient_offset * 0.98 + self._random.uniform(-0.05, 0.05),
            ),
        )
        air_temperature_c = (
            ambient_temperature_c
            + self._ambient_offset
            + self._random.uniform(-0.1, 0.1)
        )
        temperature_rise = (
            min(40.0, self._scenario_steps * 1.5)
            if scenario == "temperature_rise"
            else 0.0
        )
        target_temperature_c = (
            profile["temperature_c"]
            + self._deterioration * 40.0
            + load_increase * 12.0
            + temperature_rise
            + (8.0 if self.abnormal_behavior else 0.0)
            + (air_temperature_c - ambient_temperature_c) * 0.4
        )
        if self._process_temperature_c is None:
            self._process_temperature_c = target_temperature_c
        else:
            self._process_temperature_c += 0.3 * (
                target_temperature_c - self._process_temperature_c
            )
        temperature_c = self._process_temperature_c + self._random.uniform(-0.2, 0.2)
        vibration_mm_s = (
            1.5
            + self._deterioration * 3.5
            + (
                min(8.0, self._scenario_steps * 0.12)
                if scenario == "vibration_rise"
                else 0.0
            )
            + (4.0 if self.abnormal_behavior else 0.0)
            + load_increase * 0.8
            + self._random.uniform(-0.12, 0.12)
        )
        rotational_speed = (
            1450.0
            - self._deterioration * 250.0
            - load_increase * 180.0
        )
        operating_status: Literal["running", "failed", "recovering"] = "running"
        if scenario == "failure":
            rotational_speed = 0.0
            operating_status = "failed"
        elif scenario == "recovery":
            operating_status = "recovering"
        else:
            self._tool_wear = min(253.0, self._tool_wear + 0.4)

        if rotational_speed:
            rotational_speed += self._random.uniform(-10.0, 10.0)
        capacity_kw = profile["capacity_kw"]
        power_kw = capacity_kw * load_fraction if operating_status != "failed" else 0.0
        torque_nm = (
            power_kw * 1000.0 / (rotational_speed * (2.0 * math.pi / 60.0))
            if rotational_speed
            else 0.0
        )
        voltage_v = None
        if self.equipment_type == "Motor":
            voltage_v = (
                profile["voltage_v"]
                - self._deterioration * 45.0
                - load_increase * 100.0
                + self._random.uniform(-1.5, 1.5)
            )
            if operating_status == "failed":
                voltage_v = 0.0
        current_voltage = voltage_v if voltage_v and voltage_v > 0 else 400.0
        current_a = (
            power_kw * 1000.0 / (math.sqrt(3.0) * current_voltage * 0.8)
            if power_kw
            else 0.0
        )

        pressure_bar = (
            profile["pressure_bar"]
            + load_increase * 0.35
            + self._random.uniform(-0.08, 0.08)
        )
        if self.equipment_type == "Compressor":
            pressure_bar += (
                self._deterioration * 1.4
                + scenario_load * 1.5
                + self._load_variation * 1.5
                + self._random.uniform(-0.12, 0.12)
            )
            if operating_status == "failed":
                pressure_bar = 0.0

        flow_rate_m3_h = None
        pump_head_m = None
        if self.equipment_type == "Pump":
            flow_rate_m3_h = (
                profile["flow_rate_m3_h"]
                - self._deterioration * 42.0
                - load_increase * 24.0
                + self._random.uniform(-1.2, 1.2)
            )
            pump_head_m = (
                profile["pump_head_m"]
                - self._deterioration * 13.0
                - load_increase * 8.0
                + self._random.uniform(-0.6, 0.6)
            )
            if operating_status == "failed":
                flow_rate_m3_h = 0.0
                pump_head_m = 0.0

        air_delivery_m3_min = None
        if self.equipment_type == "Compressor":
            air_delivery_m3_min = (
                profile["air_delivery_m3_min"]
                - self._deterioration * 3.5
                - load_increase * 1.5
                + self._random.uniform(-0.15, 0.15)
            )
            if operating_status == "failed":
                air_delivery_m3_min = 0.0

        sensor_values = {
            "temperature_c": round(temperature_c, 3),
            "air_temperature_c": round(air_temperature_c, 3),
            "vibration_mm_s": round(vibration_mm_s, 3),
            "pressure_bar": round(pressure_bar, 3),
            "rotational_speed_rpm": round(rotational_speed, 3),
            "torque_nm": round(torque_nm, 3),
            "current_a": round(current_a, 3),
            "power_kw": round(power_kw, 3),
            "load_fraction": round(load_fraction, 3),
            "tool_wear_min": round(self._tool_wear, 3),
            "voltage_v": round(voltage_v, 3) if voltage_v is not None else None,
            "air_delivery_m3_min": (
                round(air_delivery_m3_min, 3)
                if air_delivery_m3_min is not None
                else None
            ),
            "flow_rate_m3_h": round(flow_rate_m3_h, 3) if flow_rate_m3_h is not None else None,
            "pump_head_m": round(pump_head_m, 3) if pump_head_m is not None else None,
        }
        model_features: dict[str, str | float] = {
            "Type": self.machine_type,
            "Air temperature": round(air_temperature_c + 273.15, 3),
            "Process temperature": round(temperature_c + 273.15, 3),
            "Rotational speed": round(rotational_speed, 3),
            "Torque": round(torque_nm, 3),
            "Tool wear": round(self._tool_wear, 3),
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
            simulation_estimate=self._simulation_estimate(
                scenario,
                min(1.0, temperature_rise / 40.0),
                min(1.0, self._scenario_steps * 0.12 / 8.0)
                if scenario == "vibration_rise"
                else 0.0,
            ),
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
                "voltage_v": "V",
                "air_delivery_m3_min": "m³/min",
                "flow_rate_m3_h": "m³/h",
                "pump_head_m": "m",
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

    def _simulation_estimate(
        self,
        scenario: ScenarioName,
        temperature_stress: float,
        vibration_stress: float,
    ) -> SimulationEstimate:
        if scenario == "failure":
            return SimulationEstimate(
                remaining_useful_life_cycles=0,
            )

        if scenario == "gradual_deterioration":
            scenario_stress = self._deterioration
        elif scenario == "sudden_change" and self._scenario_steps >= 2:
            scenario_stress = 0.4
        else:
            scenario_stress = 0.0
        abnormal_stress = 0.7 if self.abnormal_behavior else 0.0
        stress = min(
            1.0,
            max(
                self._deterioration,
                temperature_stress,
                vibration_stress,
                scenario_stress,
                abnormal_stress,
            ),
        )
        deterioration_rate = (
            _SCENARIO_DETERIORATION_RATE
            if scenario == "gradual_deterioration"
            else _NORMAL_DETERIORATION_RATE
        )
        projected_rate = (
            deterioration_rate
            + max(0.0, stress - self._deterioration) * 0.0015
        )
        projected_cycles = (1.0 - self._deterioration) / projected_rate
        nearest_cycle = round(projected_cycles)
        remaining_cycles = max(
            1,
            nearest_cycle
            if math.isclose(
                projected_cycles,
                nearest_cycle,
                rel_tol=0.0,
                abs_tol=1e-6,
            )
            else math.ceil(projected_cycles),
        )
        return SimulationEstimate(
            remaining_useful_life_cycles=remaining_cycles,
        )


@dataclass
class _MachineState:
    simulator: MachineSimulator
    running: bool = False
    paused: bool = False
    last_error: str | None = None
    task: asyncio.Task[None] | None = None
    last_activity: float = field(default_factory=time.monotonic)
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
                    equipment_type=MACHINE_EQUIPMENT_TYPES[index],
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
            state.last_activity = time.monotonic()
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

    async def stop_if_idle(self, timeout_seconds: int) -> dict:
        now = time.monotonic()
        stopped_ids: list[str] = []
        for state in self._machines.values():
            if state.running and now - state.last_activity >= timeout_seconds:
                stopped_ids.append(state.simulator.machine_id)
        for machine_id in stopped_ids:
            await self.stop(machine_id)
        return self.status()

    def touch_activity(self) -> dict:
        activity_time = time.monotonic()
        for state in self._machines.values():
            if state.running:
                state.last_activity = activity_time
        return self.status()

    async def restart(self, machine_id: str | None = None) -> dict:
        await self.stop(machine_id)
        return await self.start(machine_id)

    async def reset(self, machine_id: str | None = None) -> dict:
        await self.stop(machine_id)
        selected_ids = {
            state.simulator.machine_id
            for state in self._select_machines(machine_id)
        }
        machine_types = ("L", "M", "H")
        for index, selected_id in enumerate(self._machines):
            if selected_id not in selected_ids:
                continue
            self._machines[selected_id] = _MachineState(
                simulator=MachineSimulator(
                    machine_id=selected_id,
                    machine_type=machine_types[index],
                    seed=self.seed + index,
                    equipment_type=MACHINE_EQUIPMENT_TYPES[index],
                ),
                resume_event=asyncio.Event(),
            )
            self._machines[selected_id].resume_event.set()
        return await self.start(machine_id)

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
        for state in self._machines.values():
            state.wake_event.set()
        return self.status()

    def status(self, machine_id: str | None = None) -> dict:
        machines = self._select_machines(machine_id)
        machine_statuses = []
        for index, state in enumerate(machines):
            machine_index = tuple(self._machines).index(state.simulator.machine_id)
            equipment_type = MACHINE_EQUIPMENT_TYPES[machine_index]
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
                    "name": f"{equipment_type} {machine_index + 1}",
                    "equipment_type": equipment_type,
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


def _include_machine_runtime(status: dict) -> dict:
    machines = status["machines"]
    runtime_by_machine = get_machine_runtime_status(
        [machine["machine_id"] for machine in machines]
    )
    for machine in machines:
        machine.update(runtime_by_machine.get(
            machine["machine_id"],
            {
                "current_run_started_at": None,
                "cumulative_runtime_seconds": 0.0,
            },
        ))
    return status


async def _record_and_include_machine_runtime(status: dict) -> dict:
    await asyncio.to_thread(update_machine_runtime_statuses, status["machines"])
    return _include_machine_runtime(status)


@router.get("/api/simulator/status")
def simulator_status(request: Request, machine_id: str | None = None) -> dict:
    manager = _manager(request)
    if machine_id is not None:
        _validate_machine(manager, machine_id)
    return _include_machine_runtime(manager.status(machine_id))


@router.post("/api/simulator/start")
async def start_simulator(request: Request, machine_id: str | None = None) -> dict:
    manager = _manager(request)
    if machine_id is not None:
        _validate_machine(manager, machine_id)
    return await _record_and_include_machine_runtime(await manager.start(machine_id))


@router.post("/api/simulator/stop")
async def stop_simulator(request: Request, machine_id: str | None = None) -> dict:
    manager = _manager(request)
    if machine_id is not None:
        _validate_machine(manager, machine_id)
    return await _record_and_include_machine_runtime(await manager.stop(machine_id))


@router.post("/api/simulator/activity")
def simulator_activity(request: Request) -> dict:
    return _manager(request).touch_activity()


@router.post("/api/simulator/restart")
async def restart_simulator(request: Request, machine_id: str | None = None) -> dict:
    manager = _manager(request)
    if machine_id is not None:
        _validate_machine(manager, machine_id)
    return await _record_and_include_machine_runtime(await manager.restart(machine_id))


@router.post("/api/simulator/reset")
async def reset_simulator(
    request: Request,
    machine_id: str | None = None,
    clear_history: bool = Query(...),
) -> dict:
    manager = _manager(request)
    if machine_id is not None:
        _validate_machine(manager, machine_id)
    if not clear_history:
        raise HTTPException(
            status_code=400,
            detail="A full reset requires clear_history=true; use restart to retain history.",
        )

    machine_ids = (
        [machine_id]
        if machine_id is not None
        else list(manager.machine_ids)
    )
    await manager.stop(machine_id)
    await request.app.state.prediction_scheduler.reset_machines(machine_ids)
    await request.app.state.alert_service.reset_machines(machine_ids)

    async with request.app.state.sensor_storage_lock:
        request.app.state.sensor_processor.reset_machines(machine_ids)
        request.app.state.streaming_event_hub.reset_machines(machine_ids)
        await asyncio.to_thread(clear_machine_history, machine_ids)

    status = await manager.reset(machine_id)
    return await _record_and_include_machine_runtime(status)


@router.post("/api/simulator/pause")
async def pause_simulator(request: Request, machine_id: str | None = None) -> dict:
    manager = _manager(request)
    if machine_id is not None:
        _validate_machine(manager, machine_id)
    return await _record_and_include_machine_runtime(await manager.pause(machine_id))


@router.post("/api/simulator/resume")
async def resume_simulator(request: Request, machine_id: str | None = None) -> dict:
    manager = _manager(request)
    if machine_id is not None:
        _validate_machine(manager, machine_id)
    return await _record_and_include_machine_runtime(await manager.resume(machine_id))


@router.put("/api/simulator/scenario")
def set_simulator_scenario(request: Request, payload: ScenarioRequest) -> dict:
    manager = _manager(request)
    _validate_machine(manager, payload.machine_id)
    return _include_machine_runtime(
        manager.set_scenario(payload.machine_id, payload.scenario)
    )


@router.post("/api/simulator/abnormal")
def trigger_simulator_abnormal(request: Request, payload: MachineRequest) -> dict:
    manager = _manager(request)
    _validate_machine(manager, payload.machine_id)
    return _include_machine_runtime(manager.trigger_abnormal(payload.machine_id))


@router.post("/api/simulator/restore")
def restore_simulator_normal(request: Request, payload: MachineRequest) -> dict:
    manager = _manager(request)
    _validate_machine(manager, payload.machine_id)
    return _include_machine_runtime(manager.restore_normal(payload.machine_id))


@router.put("/api/simulator/interval")
def set_simulator_interval(request: Request, payload: IntervalRequest) -> dict:
    return _include_machine_runtime(
        _manager(request).set_interval(payload.interval_seconds)
    )


def create_simulator_from_environment() -> SimulatorManager:
    interval_seconds = float(os.getenv("ML_SIMULATOR_INTERVAL_SECONDS", "5"))
    seed = int(os.getenv("ML_SIMULATOR_SEED", "2025"))
    return SimulatorManager(interval_seconds=interval_seconds, seed=seed)
