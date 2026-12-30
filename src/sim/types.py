"""Simulator-independent data structures in SI units."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ActuatorCommand:
    """Normalized policy actuator command in [-1.0, 1.0] for each channel."""

    aileron: float
    elevator: float
    rudder: float
    throttle: float
    differential: float = 0.0


@dataclass(frozen=True)
class WindVector:
    """Ambient wind velocity in NED frame (m/s)."""

    north_mps: float = 0.0
    east_mps: float = 0.0
    down_mps: float = 0.0


@dataclass(frozen=True)
class SimState:
    """Simulator-independent 6-DoF aircraft state snapshot in SI units."""

    sim_time_s: float
    # Local NED position relative to episode origin (meters)
    north_m: float
    east_m: float
    down_m: float
    altitude_sl_m: float
    altitude_agl_m: float
    # Attitude Euler angles (radians)
    roll_rad: float
    pitch_rad: float
    yaw_rad: float
    # Body angular rates (rad/s)
    p_rad_s: float
    q_rad_s: float
    r_rad_s: float
    # Airspeed and aerodynamic angles
    tas_mps: float
    ias_mps: float
    alpha_rad: float
    beta_rad: float
    # Inertial NED velocities (m/s)
    vn_mps: float
    ve_mps: float
    vd_mps: float
    # Derived ground track & ground speed (m/s, rad)
    ground_speed_mps: float
    ground_track_rad: float
    # Propulsion & specific force (IMU frame) & applied normalized actuator state
    thrust_n: float
    ay_mps2: float
    applied_cmd: ActuatorCommand
    # Validity flags
    is_finite: bool
    on_ground: bool


@dataclass(frozen=True)
class TrimResult:
    """Result of a JSBSim trim solution mapped to normalized control commands."""

    aircraft_id: str
    h_sl_m: float
    ias_mps: float
    gamma_rad: float
    alpha_rad: float
    theta_rad: float
    phi_rad: float
    trim_action: ActuatorCommand
    thrust_n: float
    converged: bool
