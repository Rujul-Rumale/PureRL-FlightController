"""Unit tests for datasheet-backed SensorSuite and versioned schema v1.0.0."""

import math
from pathlib import Path
import numpy as np

from src.sim import (
    ACTION_DIM,
    OBS_DIM,
    SCHEMA_VERSION,
    ActuatorCommand,
    JSBSimAdapter,
    SensorSuite,
    TaskReference,
    build_observation,
)

SENSOR_CFG = Path("configs/sensors/cots_esp32s3_suite.json")
AIRCRAFT_CFG = Path("configs/aircraft/c172p.json")


def test_schema_dimensions_and_finite_bounds() -> None:
    assert SCHEMA_VERSION == "1.0.0"
    assert ACTION_DIM == 4
    assert OBS_DIM == 30

    adapter = JSBSimAdapter.from_config_file(AIRCRAFT_CFG)
    state, trim = adapter.reset_cruise_trim()
    suite = SensorSuite.from_config_file(SENSOR_CFG)
    rng = np.random.default_rng(123)
    meas = suite.reset(state, rng)
    assert abs(meas.p_rad_s - state.p_rad_s) < 0.05
    assert abs(meas.q_rad_s - state.q_rad_s) < 0.05
    assert abs(meas.r_rad_s - state.r_rad_s) < 0.05
    obs = build_observation(meas, TaskReference(att_active=True), trim.trim_action)

    assert obs.shape == (OBS_DIM,)
    assert obs.dtype == np.float32
    assert np.all(np.isfinite(obs))
    assert np.all(obs <= 5.0) and np.all(obs >= -5.0)
    # Active flag index 25 is att_active
    assert obs[25] == 1.0
    assert obs[26] == 0.0


def test_sensor_suite_deterministic_with_seed_and_gnss_zoh() -> None:
    adapter = JSBSimAdapter.from_config_file(AIRCRAFT_CFG)
    state0, trim = adapter.reset_cruise_trim()
    states = [state0]
    for _ in range(6):
        states.append(adapter.step(trim.trim_action))

    s1 = SensorSuite.from_config_file(SENSOR_CFG)
    s2 = SensorSuite.from_config_file(SENSOR_CFG)
    r1 = np.random.default_rng(999)
    r2 = np.random.default_rng(999)

    m1_list = [s1.reset(states[0], r1)] + [s1.measure(st, r1) for st in states[1:]]
    m2_list = [s2.reset(states[0], r2)] + [s2.measure(st, r2) for st in states[1:]]

    for a, b in zip(m1_list, m2_list):
        assert a == b

    # GNSS updates at 10 Hz (step 0, step 5): steps 1..4 must hold step 0 GNSS position
    for k in range(1, 5):
        assert m1_list[k].north_m == m1_list[0].north_m
        assert m1_list[k].east_m == m1_list[0].east_m
    assert m1_list[5].north_m != m1_list[0].north_m


def test_sensor_suite_can_run_ideal_mode() -> None:
    adapter = JSBSimAdapter.from_config_file(AIRCRAFT_CFG)
    state, _ = adapter.reset_cruise_trim()
    suite = SensorSuite.from_config_file(SENSOR_CFG)
    suite.enabled = False
    meas = suite.reset(state, np.random.default_rng(0))
    assert math.isclose(meas.roll_rad, state.roll_rad, abs_tol=1e-12)
    assert math.isclose(meas.ias_mps, state.ias_mps, abs_tol=1e-12)
    assert math.isclose(meas.altitude_sl_m, state.altitude_sl_m, abs_tol=1e-12)
