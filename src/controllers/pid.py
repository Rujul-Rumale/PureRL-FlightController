"""Cascaded fixed-wing PID controller baseline operating through SensorMeasurement."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any
import numpy as np

from src.sim.schema import NOMINAL_CRUISE_IAS_MPS, TaskReference
from src.sim.sensors import SensorMeasurement
from src.sim.types import ActuatorCommand

_G_MPS2 = 9.80665


def _wrap_pi(angle_rad: float) -> float:
    return (angle_rad + math.pi) % (2.0 * math.pi) - math.pi


@dataclass(frozen=True)
class PIDGains:
    """Frozen PID baseline gains and saturation bounds."""

    # Roll inner loop
    kp_roll: float = 1.6
    ki_roll: float = 0.25
    kd_roll_rate: float = 0.25
    # Pitch inner loop (note negative sign for JSBSim +elev -> -q)
    kp_pitch: float = 2.2
    ki_pitch: float = 0.40
    kd_pitch_rate: float = 0.25
    # Yaw damper (turn coordination)
    kd_yaw_rate: float = 0.20
    kp_ay: float = 0.04
    # Airspeed -> throttle
    kp_ias: float = 0.18
    ki_ias: float = 0.04
    # Outer loops
    kp_alt_to_pitch: float = 0.012
    ki_alt_to_pitch: float = 0.0015
    kd_vspeed_to_pitch: float = 0.020
    kp_cross_track: float = 0.015
    kp_track_to_roll: float = 1.4
    max_bank_rad: float = 0.5235988  # 30 deg
    min_pitch_rad: float = -0.2094395  # -12 deg
    max_pitch_rad: float = 0.2617994  # +15 deg
    trim_aileron: float = 0.0420
    trim_elevator: float = 0.0934
    trim_rudder: float = -0.0079
    trim_throttle_norm: float = 0.2660
    trim_pitch_rad: float = 0.03267


class CascadedPIDController:
    """Conventional cascaded PID controller operating on SensorMeasurement and TaskReference."""

    def __init__(self, gains: PIDGains | None = None) -> None:
        self.gains = gains or PIDGains()
        self._int_roll = 0.0
        self._int_pitch = 0.0
        self._int_ias = 0.0
        self._int_alt = 0.0

    @classmethod
    def from_config_file(cls, path: str | Path) -> CascadedPIDController:
        data: dict[str, Any] = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(PIDGains(**data["gains"]))

    def reset(self) -> None:
        self._int_roll = 0.0
        self._int_pitch = 0.0
        self._int_ias = 0.0
        self._int_alt = 0.0

    def compute_action(
        self, meas: SensorMeasurement, ref: TaskReference, dt_s: float
    ) -> np.ndarray:
        """Compute normalized 4-channel action [-1, 1]^4 from noisy measurements."""
        g = self.gains

        # 1. Outer guidance: roll_ref & pitch_ref
        if ref.att_active:
            roll_ref = ref.roll_ref_rad
            pitch_ref = ref.pitch_ref_rad
        else:
            if ref.track_active or ref.wp_active:
                ct_corr = math.atan(g.kp_cross_track * ref.cross_track_err_m)
                chi_cmd = _wrap_pi(ref.track_ref_rad - ct_corr)
                chi_err = _wrap_pi(chi_cmd - meas.ground_track_rad)
                ff_bank = math.atan((meas.ground_speed_mps**2 * ref.curvature_ref_inv_m) / _G_MPS2)
                roll_ref = max(-g.max_bank_rad, min(g.max_bank_rad, g.kp_track_to_roll * chi_err + ff_bank))
            else:
                roll_ref = 0.0

            if ref.alt_active:
                alt_err = ref.alt_sl_ref_m - meas.altitude_sl_m
                self._int_alt = max(-25.0, min(25.0, self._int_alt + alt_err * dt_s))
                pitch_cmd = (
                    g.trim_pitch_rad
                    + g.kp_alt_to_pitch * alt_err
                    + g.ki_alt_to_pitch * self._int_alt
                    - g.kd_vspeed_to_pitch * meas.climb_rate_mps
                )
                pitch_ref = max(g.min_pitch_rad, min(g.max_pitch_rad, pitch_cmd))
            else:
                # In S2 (altitude unconstrained), regulate nominal trim pitch
                pitch_ref = g.trim_pitch_rad

        # 2. Inner roll loop (+aileron -> +p)
        roll_err = _wrap_pi(roll_ref - meas.roll_rad)
        self._int_roll = max(-0.5, min(0.5, self._int_roll + roll_err * dt_s))
        ail = g.trim_aileron + g.kp_roll * roll_err + g.ki_roll * self._int_roll - g.kd_roll_rate * meas.p_rad_s

        # 3. Inner pitch loop (+elevator -> -q, so negate pitch error!)
        pitch_err = _wrap_pi(pitch_ref - meas.pitch_rad)
        self._int_pitch = max(-0.4, min(0.4, self._int_pitch + pitch_err * dt_s))
        elev = (
            g.trim_elevator
            - g.kp_pitch * pitch_err
            - g.ki_pitch * self._int_pitch
            + g.kd_pitch_rate * meas.q_rad_s
        )

        # 4. Yaw damper (+rudder -> -r)
        rud = g.trim_rudder + g.kd_yaw_rate * meas.r_rad_s + g.kp_ay * meas.ay_mps2

        # 5. Airspeed -> throttle
        ias_target = ref.ias_ref_mps if ref.ias_ref_mps > 1.0 else NOMINAL_CRUISE_IAS_MPS
        ias_err = ias_target - meas.ias_mps
        self._int_ias = max(-10.0, min(10.0, self._int_ias + ias_err * dt_s))
        thr = g.trim_throttle_norm + g.kp_ias * ias_err + g.ki_ias * self._int_ias

        return np.clip(np.array([ail, elev, rud, thr], dtype=np.float32), -1.0, 1.0)
