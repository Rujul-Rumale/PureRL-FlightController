"""Integration tests for JSBSimAdapter smoke, deterministic reset, trim, and signs."""

from pathlib import Path
import math

from src.sim import ActuatorCommand, JSBSimAdapter, WindVector

CONFIG_PATH = Path("configs/aircraft/c172p.json")


def test_smoke_trim_and_hold_5s_calm_air() -> None:
    adapter = JSBSimAdapter.from_config_file(CONFIG_PATH)
    state, trim = adapter.reset_cruise_trim()
    assert trim.converged is True
    assert state.is_finite is True
    assert adapter.check_airborne_envelope(state) == []

    # Hold consolidated trim command for 5 seconds (250 steps at 50 Hz)
    for _ in range(250):
        state = adapter.step(trim.trim_action)

    assert math.isclose(state.sim_time_s, 5.0, abs_tol=1e-6)
    assert adapter.check_airborne_envelope(state) == []
    assert abs(state.roll_rad - trim.phi_rad) < 0.05
    assert abs(state.pitch_rad - trim.theta_rad) < 0.05
    assert abs(state.ias_mps - trim.ias_mps) < 0.5


def test_deterministic_reset_repeatability() -> None:
    adapter = JSBSimAdapter.from_config_file(CONFIG_PATH)
    cmds = [ActuatorCommand(0.15, -0.05, 0.02, 0.3) for _ in range(50)]

    s1, trim1 = adapter.reset_cruise_trim(roll_offset_deg=5.0, pitch_offset_deg=-2.0)
    for c in cmds:
        s1 = adapter.step(c)

    s2, trim2 = adapter.reset_cruise_trim(roll_offset_deg=5.0, pitch_offset_deg=-2.0)
    for c in cmds:
        s2 = adapter.step(c)

    assert trim1 == trim2
    assert math.isclose(s1.roll_rad, s2.roll_rad, abs_tol=1e-12)
    assert math.isclose(s1.pitch_rad, s2.pitch_rad, abs_tol=1e-12)
    assert math.isclose(s1.yaw_rad, s2.yaw_rad, abs_tol=1e-12)
    assert math.isclose(s1.tas_mps, s2.tas_mps, abs_tol=1e-12)
    assert math.isclose(s1.north_m, s2.north_m, abs_tol=1e-12)


def test_control_surface_signs_through_adapter() -> None:
    adapter = JSBSimAdapter.from_config_file(CONFIG_PATH)

    # +Aileron -> +roll rate (p > 0)
    _, trim = adapter.reset_cruise_trim()
    s = adapter.step(ActuatorCommand(trim.trim_action.aileron + 0.3, trim.trim_action.elevator, trim.trim_action.rudder, trim.trim_action.throttle))
    for _ in range(10):
        s = adapter.step(ActuatorCommand(trim.trim_action.aileron + 0.3, trim.trim_action.elevator, trim.trim_action.rudder, trim.trim_action.throttle))
    assert s.p_rad_s > 0.02

    # +Elevator (TE down) -> -pitch rate (q < 0)
    _, trim = adapter.reset_cruise_trim()
    for _ in range(10):
        s = adapter.step(ActuatorCommand(trim.trim_action.aileron, trim.trim_action.elevator + 0.3, trim.trim_action.rudder, trim.trim_action.throttle))
    assert s.q_rad_s < -0.02

    # +Rudder (TE left) -> -yaw rate (r < 0)
    _, trim = adapter.reset_cruise_trim()
    for _ in range(10):
        s = adapter.step(ActuatorCommand(trim.trim_action.aileron, trim.trim_action.elevator, trim.trim_action.rudder + 0.3, trim.trim_action.throttle))
    assert s.r_rad_s < -0.005

    # +Throttle -> thrust increase
    _, trim = adapter.reset_cruise_trim()
    for _ in range(25):
        s = adapter.step(ActuatorCommand(trim.trim_action.aileron, trim.trim_action.elevator, trim.trim_action.rudder, min(1.0, trim.trim_action.throttle + 0.4)))
    assert s.thrust_n > trim.thrust_n


def test_steady_wind_distinguishes_heading_from_ground_track() -> None:
    adapter = JSBSimAdapter.from_config_file(CONFIG_PATH)
    # Fly north (psi=0) with 8 m/s crosswind from west (eastward wind = +8 m/s)
    state, trim = adapter.reset_cruise_trim(psi_deg=0.0, wind=WindVector(north_mps=0.0, east_mps=8.0))
    for _ in range(10):
        state = adapter.step(trim.trim_action)
    assert state.ground_track_rad > 0.10  # Drifting east relative to nose heading ~0
    assert abs(state.yaw_rad) < 0.05


def test_ground_reset_valid_for_future_takeoff() -> None:
    adapter = JSBSimAdapter.from_config_file(CONFIG_PATH)
    state = adapter.reset_ground()
    assert state.is_finite is True
    assert state.on_ground is True
    assert state.tas_mps < 1.0
