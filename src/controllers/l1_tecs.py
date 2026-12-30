"""Genuine geometric Park L1 lateral + Lambregts TECS longitudinal baseline for REV8.

Operates strictly through the identical noisy observation (44-D) and SensorMeasurement
interface seen by the PPO actor (`compute_action_from_obs`), with zero privileged
access to simulation state, wind truth, or unmeasured actuator health.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any


def _clip(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else hi if val > hi else val


@dataclass(frozen=True)
class L1TECSConfig:
    """Tunable parameters for geometric Park L1 + Lambregts TECS controller."""

    l1_period_s: float = 16.0
    l1_damping: float = 0.75
    preview_curv_weight: float = 0.35
    max_bank_rad: float = 0.44  # ~25.2 deg matching safe bank margin
    roll_kp: float = 1.60
    roll_kd: float = 0.28
    # Lambregts TECS longitudinal gains
    tecs_throttle_kp: float = 2.60
    tecs_throttle_ki: float = 0.65
    tecs_pitch_kp: float = 1.35
    tecs_pitch_ki: float = 0.28
    tecs_speed_weight: float = 1.30  # >1 prioritizes airspeed recovery in turbulence
    alt_to_climb_kp: float = 0.22
    underspeed_mps: float = 9.75  # ~1.15 * V_stall (8.456 m/s) protection threshold
    pitch_kp: float = 2.10
    pitch_kd: float = 0.42
    # Lateral/directional damping
    yaw_rate_kd: float = 0.24
    ay_damper_kp: float = 0.04
    diff_ay_gain: float = 0.0  # Optional bounded differential thrust assist


class ClassicalL1TECS:
    """Geometric Park L1 path-following + Lambregts Total Energy Control System."""

    def __init__(self, cfg: L1TECSConfig | None = None) -> None:
        self.cfg = cfg or L1TECSConfig()
        self._int_energy = 0.0
        self._int_balance = 0.0
        self._trim_pitch_rad = 0.0
        self._trim_elevator = -0.6444049283187911
        self._trim_throttle = 0.6562375852251408

    def reset_calibrated(self) -> None:
        """Fixed REV8 cruise calibration, independent of episode truth."""
        from types import SimpleNamespace
        self.reset(dict(sim_state=SimpleNamespace(pitch_rad=0.045946707),
                        trim_action=SimpleNamespace(elevator=-0.65217604, throttle=0.65274269)))

    def reset(self, reset_info: dict[str, Any]) -> None:
        """Bind trim state exposed at FixedWingEnv.reset()."""
        self._int_energy = 0.0
        self._int_balance = 0.0
        st = reset_info["sim_state"]
        trim_act = reset_info["trim_action"]
        self._trim_pitch_rad = float(st.pitch_rad)
        self._trim_elevator = float(trim_act.elevator)
        self._trim_throttle = float(trim_act.throttle)

    def _compute_core(
        self,
        *,
        dt_s: float,
        roll_rad: float,
        pitch_rad: float,
        p_rad_s: float,
        q_rad_s: float,
        r_rad_s: float,
        ay_mps2: float,
        ias_mps: float,
        climb_rate_mps: float,
        ground_speed_mps: float,
        track_active: bool,
        alt_active: bool,
        course_err_rad: float,
        cross_track_err_m: float,
        curvature_inv_m: float,
        preview_curv_avg_inv_m: float,
        alt_err_m: float,
        climb_ref_mps: float,
        ias_err_mps: float,
        roll_ref_rad: float,
        pitch_ref_rad: float,
    ) -> list[float]:
        c = self.cfg
        g = 9.80665

        # 1. Park (2004) nonlinear geometric L1 guidance
        if track_active:
            vg = max(4.0, float(ground_speed_mps))
            # L1 = (1/pi) * zeta * period * V_g  (adaptive with ground speed)
            l1_dist = max(18.0, (c.l1_damping * c.l1_period_s / math.pi) * vg)
            k_eff = (1.0 - c.preview_curv_weight) * curvature_inv_m + c.preview_curv_weight * preview_curv_avg_inv_m
            # Lookahead lateral intercept ratio (-e_ct / L1 + L1 * k_eff / 2)
            intercept_ratio = _clip(-cross_track_err_m / l1_dist + 0.5 * l1_dist * k_eff, -0.95, 0.95)
            eta = _clip(course_err_rad + math.asin(intercept_ratio), -1.45, 1.45)
            # Track capture lateral acceleration law: a_lat = 2 * Vg^2 / L1 * sin(eta)
            a_lat = 2.0 * (vg * vg / l1_dist) * math.sin(eta)
            bank_cmd = _clip(math.atan(a_lat / g), -c.max_bank_rad, c.max_bank_rad)
        else:
            bank_cmd = _clip(roll_ref_rad, -c.max_bank_rad, c.max_bank_rad)

        # 2. Lambregts (1983) TECS longitudinal loop
        v_eff = max(6.0, ias_mps)
        if not alt_active:
            target_pitch = _clip(pitch_ref_rad, -0.25, 0.25)
            throttle_cmd = self._trim_throttle + 0.45 * ias_err_mps
        else:
            # Outer clamped climb rate combining preview slope + residual altitude trim
            v_z_cmd = _clip(climb_ref_mps + c.alt_to_climb_kp * alt_err_m, -1.25, 0.75)
            gamma_cmd = _clip(v_z_cmd / v_eff, -0.18, 0.14)
            gamma_meas = _clip(climb_rate_mps / v_eff, -0.35, 0.35)
            gamma_err = gamma_cmd - gamma_meas

            # Normalized airspeed energy term; boost speed weighting if near underspeed floor
            v_norm_err = ias_err_mps / max(8.0, v_eff + ias_err_mps)
            underspeed_frac = _clip((c.underspeed_mps - ias_mps) / 1.5, 0.0, 1.0)
            w_speed = c.tecs_speed_weight * (1.0 + 1.8 * underspeed_frac)

            energy_err = gamma_err + w_speed * v_norm_err
            balance_err = gamma_err - w_speed * v_norm_err

            self._int_energy = _clip(self._int_energy + energy_err * dt_s, -0.35, 0.35)
            self._int_balance = _clip(self._int_balance + balance_err * dt_s, -0.25, 0.25)

            # Throttle controls specific total energy (+ turn-bank induced drag compensation)
            throttle_cmd = (
                self._trim_throttle
                + c.tecs_throttle_kp * energy_err
                + c.tecs_throttle_ki * self._int_energy
                + 0.42 * (bank_cmd * bank_cmd)
                + 0.50 * underspeed_frac
            )
            # Pitch controls energy balance (+ nose-down priority during underspeed)
            target_pitch = self._trim_pitch_rad + _clip(
                c.tecs_pitch_kp * balance_err + c.tecs_pitch_ki * self._int_balance + 0.20 * (roll_rad * roll_rad),
                -0.22,
                0.20,
            )

        ail = c.roll_kp * (bank_cmd - roll_rad) - c.roll_kd * p_rad_s
        elev = self._trim_elevator + c.pitch_kp * (pitch_rad - target_pitch) + c.pitch_kd * q_rad_s
        rud = c.yaw_rate_kd * r_rad_s + c.ay_damper_kp * (ay_mps2 / g)
        diff = _clip(-c.diff_ay_gain * ay_mps2 + 0.5 * c.diff_ay_gain * r_rad_s, -1.0, 1.0) if c.diff_ay_gain > 0.0 else 0.0

        return [
            _clip(ail, -1.0, 1.0),
            _clip(elev, -1.0, 1.0),
            _clip(rud, -1.0, 1.0),
            _clip(throttle_cmd, -1.0, 1.0),
            _clip(diff, -1.0, 1.0),
        ]

    def compute_action_from_obs(self, obs: Any, meas: Any, dt_s: float = 0.02) -> list[float]:
        """Compute 5D command strictly from noisy 44-D obs and SensorMeasurement."""
        track_active = float(obs[26]) > 0.5 or float(obs[29]) > 0.5
        alt_active = float(obs[27]) > 0.5
        course_err = math.atan2(float(obs[14]), float(obs[15]))
        ct_err = float(obs[18]) * 10.0
        curvature = float(obs[19]) / 45.0
        # Future curvature previews at 1s, 2s, 4s live at obs[31], obs[34], obs[37]
        preview_curv = (float(obs[31]) + float(obs[34]) + float(obs[37])) / (3.0 * 45.0)
        alt_err = float(obs[10]) * 5.0
        ias_err = -float(obs[8]) * 1.0
        climb_ref = float(obs[40]) if len(obs) >= 44 else 0.0
        roll_ref = float(meas.roll_rad) + float(obs[16]) * (math.pi / 2.0)
        pitch_ref = float(meas.pitch_rad) + float(obs[17]) * (math.pi / 4.0)

        return self._compute_core(
            dt_s=dt_s,
            roll_rad=float(meas.roll_rad),
            pitch_rad=float(meas.pitch_rad),
            p_rad_s=float(meas.p_rad_s),
            q_rad_s=float(meas.q_rad_s),
            r_rad_s=float(meas.r_rad_s),
            ay_mps2=float(meas.ay_mps2),
            ias_mps=float(meas.ias_mps),
            climb_rate_mps=float(meas.climb_rate_mps),
            ground_speed_mps=float(meas.ground_speed_mps),
            track_active=track_active,
            alt_active=alt_active,
            course_err_rad=course_err,
            cross_track_err_m=ct_err,
            curvature_inv_m=curvature,
            preview_curv_avg_inv_m=preview_curv,
            alt_err_m=alt_err,
            climb_ref_mps=climb_ref,
            ias_err_mps=ias_err,
            roll_ref_rad=roll_ref,
            pitch_ref_rad=pitch_ref,
        )
