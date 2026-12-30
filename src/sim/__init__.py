"""Simulator-independent state, actuator, and JSBSim adapter interfaces."""

from src.sim.actuators import ActuatorBank, ActuatorChannelConfig, ActuatorConfig
from src.sim.jsbsim_adapter import JSBSimAdapter
from src.sim.schema import (
    ACTION_DIM,
    ACTION_NAMES,
    OBS_CLIP,
    OBS_DIM,
    OBS_NAMES,
    SCHEMA_VERSION,
    TaskReference,
    build_observation,
)
from src.sim.sensors import SensorMeasurement, SensorSuite
from src.sim.propulsion import EstimatedPropulsionMap, PropulsionEstimate, StaticPropulsionMap, load_static_propulsion_map
from src.sim.types import ActuatorCommand, SimState, TrimResult, WindVector

__all__ = [
    "ACTION_DIM",
    "ACTION_NAMES",
    "ActuatorBank",
    "ActuatorChannelConfig",
    "ActuatorCommand",
    "ActuatorConfig",
    "PropulsionEstimate",
    "EstimatedPropulsionMap",
    "StaticPropulsionMap",
    "load_static_propulsion_map",
    "JSBSimAdapter",
    "OBS_CLIP",
    "OBS_DIM",
    "OBS_NAMES",
    "SCHEMA_VERSION",
    "SensorMeasurement",
    "SensorSuite",
    "SimState",
    "TaskReference",
    "TrimResult",
    "WindVector",
    "build_observation",
]
