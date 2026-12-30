"""Tuned REV8 cascaded PID + L1 path/vertical controller for paper baselines.

Implements the REV8 vertical-feedback cascaded loop used across scripts/rev8_live.py
and scripts/rev8_review.py, operating cleanly either on measured sensor observations
(`compute_action_from_obs(obs, meas)`) or explicit `(state_or_meas, ref)` pairs, with
optional differential-thrust yaw assistance while strictly matching the 5-element REV8
action interface: [aileron, elevator, rudder, throttle_norm, differential].
"""

from __future__ import annotations

import math
from typing import Any

from src.envs.coordinates import wrap


class REV8CascadedPID:
    """Classical REV8 L1 + altitude-rate + airspeed cascaded PI/PD baseline."""

    def __init__(
        self,
        *,
        use_differential_assist: bool = False,
        diff_gain: float = 0.0,
        legacy_altitude_mode: bool = False,
    ) -> None:
        self.use_differential_assist = bool(use_differential_assist)
        self.diff_gain = float(diff_gain)
        self.legacy_altitude_mode = bool(legacy_altitude_mode)
        self._integrals = [0.0, 0.0]
        self._trim_pitch_rad = 0.0
        self._trim_elevator = -0.6444049283187911
        self._trim_throttle = 0.6562375852251408

    def reset_calibrated(self) -> None:
        """Fixed REV8 cruise calibration, independent of episode truth."""
        from types import SimpleNamespace
        self.reset(dict(sim_state=SimpleNamespace(pitch_rad=0.045946707),
                        trim_action=SimpleNamespace(elevator=-0.65217604, throttle=0.65274269)))

    def reset(self, reset_info: dict[str, Any]) -> None:
        """Bind episode trim state returned by FixedWingEnv.reset()."""
        self._integrals = [0.0, 0.0]
        st = reset_info["sim_state"]
        trim_act = reset_info["trim_action"]
        self._trim_pitch_rad = float(st.pitch_rad)
        self._trim_elevator = float(trim_act.elevator)
        self._trim_throttle = float(trim_act.throttle)

    def _compute_core(
        self,
        *,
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
        alt_err_m: float,
        climb_ref_mps: float,
        ias_err_mps: float,
        roll_ref_rad: float,
        pitch_ref_rad: float,
    ) -> list[float]:
        if track_active:
            curv_ff = math.atan((ground_speed_mps ** 2) * curvature_inv_m / 9.81)
            bank = curv_ff + 1.25 * course_err_rad - 0.017 * cross_track_err_m
            bank = max(-0.44, min(0.44, bank))
        else:
            bank = max(-0.44, min(0.44, roll_ref_rad))

        if not alt_active:
            target_pitch = max(-0.25, min(0.25, pitch_ref_rad))
            power = self._trim_throttle + 0.45 * ias_err_mps
        elif self.legacy_altitude_mode:
            target_pitch = self._trim_pitch_rad + max(
                -0.075,
                min(0.075, 0.014 * alt_err_m - 0.022 * climb_rate_mps),
            )
            power = self._trim_throttle + 0.26 * ias_err_mps + 0.25 * (bank ** 2)
        else:
            err = climb_ref_mps - climb_rate_mps
            self._integrals[0] = max(-0.16, min(0.16, self._integrals[0] + 0.00032 * err))
            self._integrals[1] = max(-0.30, min(0.30, self._integrals[1] + 0.001 * ias_err_mps))
            target_pitch = self._trim_pitch_rad + max(
                -0.2,
                min(
                    0.2,
                    0.065 * climb_ref_mps + 0.032 * err + self._integrals[0] + 0.23 * (roll_rad ** 2),
                ),
            )
            power = (
                self._trim_throttle
                + 0.35 * climb_ref_mps
                + 0.45 * ias_err_mps
                + 0.42 * (bank ** 2)
                + self._integrals[1]
            )

        ail = 1.5 * (bank - roll_rad) - 0.27 * p_rad_s
        elev = self._trim_elevator + 2.0 * (pitch_rad - target_pitch) + 0.4 * q_rad_s
        rud = 0.18 * r_rad_s
        diff = 0.0
        if self.use_differential_assist:
            diff = max(-1.0, min(1.0, -self.diff_gain * ay_mps2 + 0.5 * self.diff_gain * r_rad_s))

        return [
            max(-1.0, min(1.0, float(ail))),
            max(-1.0, min(1.0, float(elev))),
            max(-1.0, min(1.0, float(rud))),
            max(-1.0, min(1.0, float(power))),
            max(-1.0, min(1.0, float(diff))),
        ]

    def compute_action_from_obs(self, obs: Any, meas: Any) -> list[float]:
        """Compute 5D control strictly from noisy rev8-44x5-v2 observation and SensorMeasurement.

        Provides an apples-to-apples sensor boundary identical to the deployed PPO actor
        (zero peeking at ground-truth sim_state or truth TrackReference).
        """
        track_active = float(obs[26]) > 0.5 or float(obs[29]) > 0.5
        alt_active = float(obs[27]) > 0.5
        course_err = math.atan2(float(obs[14]), float(obs[15]))
        ct_err = float(obs[18]) * 10.0  # cross_track_m scale = 10.0 in rev8_22.json
        curvature = float(obs[19]) / 45.0  # twin curvature scaling = 45.0
        alt_err = float(obs[10]) * 5.0  # altitude_m scale = 5.0
        ias_err = -float(obs[8]) * 1.0  # obs[8] = (ias - ias_ref) / 1.0 -> ias_ref - ias = -obs[8]
        climb_ref = float(obs[40]) if len(obs) >= 44 else 0.0
        roll_ref = float(meas.roll_rad) + float(obs[16]) * (math.pi / 2.0)
        pitch_ref = float(meas.pitch_rad) + float(obs[17]) * (math.pi / 4.0)

        return self._compute_core(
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
            alt_err_m=alt_err,
            climb_ref_mps=climb_ref,
            ias_err_mps=ias_err,
            roll_ref_rad=roll_ref,
            pitch_ref_rad=pitch_ref,
        )

    def compute_action(self, state_or_meas: Any, ref: Any) -> list[float]:
        """Compute 5D REV8 command given explicit state/measurement and TaskReference."""
        st = state_or_meas
        climb_rate = float(getattr(st, "climb_rate_mps", -getattr(st, "vd_mps", 0.0)))
        return self._compute_core(
            roll_rad=float(st.roll_rad),
            pitch_rad=float(st.pitch_rad),
            p_rad_s=float(st.p_rad_s),
            q_rad_s=float(st.q_rad_s),
            r_rad_s=float(st.r_rad_s),
            ay_mps2=float(st.ay_mps2),
            ias_mps=float(st.ias_mps),
            climb_rate_mps=climb_rate,
            ground_speed_mps=float(st.ground_speed_mps),
            track_active=bool(ref.track_active or ref.wp_active),
            alt_active=bool(ref.alt_active),
            course_err_rad=wrap(ref.track_ref_rad - st.ground_track_rad),
            cross_track_err_m=float(ref.cross_track_err_m),
            curvature_inv_m=float(ref.curvature_ref_inv_m),
            alt_err_m=float(ref.alt_sl_ref_m - st.altitude_sl_m),
            climb_ref_mps=float(ref.climb_ref_mps),
            ias_err_mps=float(ref.ias_ref_mps - st.ias_mps),
            roll_ref_rad=float(ref.roll_ref_rad),
            pitch_ref_rad=float(ref.pitch_ref_rad),
        )
