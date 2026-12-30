"""Versioned simulator-independent observation and action schema (v1.0.0)."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from src.sim.sensors import SensorMeasurement
from src.sim.types import ActuatorCommand

SCHEMA_VERSION = "1.0.0"
MISSION_SCHEMA_VERSION = "2.0.0"
MISSION_OBS_DIM = 39
MISSION_PREVIEW_NAMES = tuple(f"preview_{seconds}s_{field}" for seconds in (1, 2, 4)
                              for field in ("track_error", "curvature", "alt_error"))

ACTION_NAMES: tuple[str, ...] = ("aileron", "elevator", "rudder", "throttle")
ACTION_DIM = 4

OBS_NAMES: tuple[str, ...] = (
    "sin_roll",
    "cos_roll",
    "sin_pitch",
    "cos_pitch",
    "p_norm",
    "q_norm",
    "r_norm",
    "ay_g",
    "ias_err_norm",
    "ias_rel_norm",
    "alt_err_norm",
    "climb_rate_norm",
    "sin_hdg_err",
    "cos_hdg_err",
    "sin_trk_err",
    "cos_trk_err",
    "roll_err_norm",
    "pitch_err_norm",
    "cross_track_err_norm",
    "curvature_ref_norm",
    "wp_dist_norm",
    "prev_aileron",
    "prev_elevator",
    "prev_rudder",
    "prev_throttle",
    "att_active",
    "track_active",
    "alt_active",
    "turn_active",
    "wp_active",
)
OBS_DIM = len(OBS_NAMES)  # 30
OBS_CLIP = 5.0
NOMINAL_CRUISE_IAS_MPS = 43.7278  # c172p 85 kts


def _wrap_pi(angle_rad: float) -> float:
    return (angle_rad + math.pi) % (2.0 * math.pi) - math.pi


def _clip(value: float, limit: float = OBS_CLIP) -> float:
    return max(-limit, min(limit, value))


@dataclass(frozen=True)
class TaskReference:
    """Explicit task-conditioned reference targets and active mode flags."""

    roll_ref_rad: float = 0.0
    pitch_ref_rad: float = 0.0
    heading_ref_rad: float = 0.0
    track_ref_rad: float = 0.0
    alt_sl_ref_m: float = 609.6
    ias_ref_mps: float = NOMINAL_CRUISE_IAS_MPS
    cross_track_err_m: float = 0.0
    curvature_ref_inv_m: float = 0.0
    wp_dist_m: float = 0.0
    att_active: bool = False
    track_active: bool = False
    alt_active: bool = False
    turn_active: bool = False
    wp_active: bool = False
    climb_ref_mps: float = 0.0
    gradient_8s: float = 0.0


def build_observation(
    meas: SensorMeasurement,
    ref: TaskReference,
    prev_action: ActuatorCommand,
    scales: dict[str, float] | None = None,
) -> np.ndarray:
    """Construct deterministic float32 observation vector matching SCHEMA_VERSION."""
    s = scales or {}
    hdg_target = ref.heading_ref_rad if ref.turn_active else ref.track_ref_rad
    hdg_err = _wrap_pi(hdg_target - meas.yaw_rad) if (ref.track_active or ref.turn_active) else 0.0
    trk_err = _wrap_pi(ref.track_ref_rad - meas.ground_track_rad) if ref.track_active else 0.0

    roll_err = _wrap_pi(ref.roll_ref_rad - meas.roll_rad) if ref.att_active else 0.0
    pitch_err = _wrap_pi(ref.pitch_ref_rad - meas.pitch_rad) if ref.att_active else 0.0
    alt_err = (ref.alt_sl_ref_m - meas.altitude_sl_m) if ref.alt_active else 0.0
    ct_err = ref.cross_track_err_m if (ref.track_active or ref.wp_active) else 0.0
    curv = ref.curvature_ref_inv_m if (ref.turn_active or ref.track_active) else 0.0
    wp_dist = ref.wp_dist_m if ref.wp_active else 0.0

    vec = np.array(
        [
            math.sin(meas.roll_rad),
            math.cos(meas.roll_rad),
            math.sin(meas.pitch_rad),
            math.cos(meas.pitch_rad),
            _clip(meas.p_rad_s / math.pi),
            _clip(meas.q_rad_s / math.pi),
            _clip(meas.r_rad_s / math.pi),
            _clip(meas.ay_mps2 / 9.80665, 2.0),
            _clip((meas.ias_mps - ref.ias_ref_mps) / s.get('ias_error_mps', 15.0)),
            _clip((meas.ias_mps - s.get('nominal_ias_mps', NOMINAL_CRUISE_IAS_MPS)) / s.get('ias_relative_mps', 20.0)),
            _clip(alt_err / s.get('altitude_m', 50.0)),
            _clip(meas.climb_rate_mps / s.get('climb_rate_mps', 10.0)),
            math.sin(hdg_err),
            math.cos(hdg_err),
            math.sin(trk_err),
            math.cos(trk_err),
            _clip(roll_err / (math.pi / 2.0)),
            _clip(pitch_err / (math.pi / 4.0)),
            _clip(ct_err / s.get('cross_track_m', 50.0)),
            _clip(curv * 250.0),
            _clip(wp_dist / 500.0, 2.0),
            max(-1.0, min(1.0, prev_action.aileron)),
            max(-1.0, min(1.0, prev_action.elevator)),
            max(-1.0, min(1.0, prev_action.rudder)),
            max(-1.0, min(1.0, prev_action.throttle)),
            1.0 if ref.att_active else 0.0,
            1.0 if ref.track_active else 0.0,
            1.0 if ref.alt_active else 0.0,
            1.0 if ref.turn_active else 0.0,
            1.0 if ref.wp_active else 0.0,
        ],
        dtype=np.float32,
    )
    return vec
