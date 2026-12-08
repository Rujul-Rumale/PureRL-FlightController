"""Task-conditioned, explicit reward components for fixed-wing RL (v1.1.0)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from src.envs.tasks import TaskStepMetrics
from src.sim.types import ActuatorCommand, SimState


def _wrap_pi(angle_rad: float) -> float:
    return (angle_rad + math.pi) % (2.0 * math.pi) - math.pi


class RewardCalculator:
    """Computes decomposed reward terms conditioned on active task flags."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.scales = dict(config["scales"])
        self.weights = dict(config["weights"])

    @classmethod
    def from_config_file(cls, path: str | Path) -> RewardCalculator:
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def compute(
        self,
        state: SimState,
        metrics: TaskStepMetrics,
        action: ActuatorCommand,
        prev_action: ActuatorCommand,
        envelope_violations: list[str],
    ) -> tuple[float, dict[str, float]]:
        ref = metrics.ref
        s = self.scales
        w = self.weights
        comps: dict[str, float] = {}

        # Survival bonus prevents suicide termination exploit when tracking error is initially high
        comps["alive_bonus"] = 0.0 if envelope_violations else float(w.get("alive_bonus", 0.0))

        # Attitude tracking (S1)
        if ref.att_active:
            e_phi = _wrap_pi(ref.roll_ref_rad - state.roll_rad) / float(s["roll_scale_rad"])
            e_theta = _wrap_pi(ref.pitch_ref_rad - state.pitch_rad) / float(s["pitch_scale_rad"])
            comps["att_tracking"] = -float(w["att_tracking"]) * min(e_phi * e_phi + e_theta * e_theta, 4.0)
        else:
            comps["att_tracking"] = 0.0

        # Angular rate damping (all stages)
        rate_norm_sq = (
            state.p_rad_s**2 + state.q_rad_s**2 + state.r_rad_s**2
        ) / (float(s["rate_scale_rad_s"]) ** 2)
        comps["rate_damping"] = -float(w["rate_damping"]) * min(rate_norm_sq, 4.0)

        # Ground-track / cross-track keeping (S2, S3, S4, S5, S6, S7)
        # Pseudo-Huber keeps non-zero downhill gradient beyond initial 60m offsets
        if ref.track_active or ref.wp_active:
            ct_norm = metrics.cross_track_err_m / float(s["cross_track_scale_m"])
            ct_huber = min(math.sqrt(1.0 + ct_norm * ct_norm) - 1.0, 6.0)
            trk_norm = metrics.track_err_rad / float(s["track_angle_scale_rad"])
            cos_term = 1.0 - math.cos(metrics.track_err_rad)
            comps["cross_track"] = -float(w["cross_track"]) * ct_huber
            comps["track_direction"] = -float(w["track_direction"]) * (
                0.5 * min(trk_norm * trk_norm, 3.0) + 0.5 * cos_term
            )
            comps["along_track_progress"] = float(w["along_track_progress"]) * max(
                -1.0, min(1.0, metrics.along_track_delta_m)
            )
        else:
            comps["cross_track"] = 0.0
            comps["track_direction"] = 0.0
            comps["along_track_progress"] = 0.0

        # Altitude, vertical speed, and TECS total-energy regulation (S3, S4, S5, S6, S7)
        if ref.alt_active:
            dh = ref.alt_sl_ref_m - state.altitude_sl_m
            alt_norm = dh / float(s["alt_scale_m"])
            alt_huber = min(math.sqrt(1.0 + alt_norm * alt_norm) - 1.0, 3.0)
            vs_norm = (-state.vd_mps) / float(s["vspeed_scale_mps"])
            comps["alt_tracking"] = -float(w["alt_tracking"]) * alt_huber
            comps["vspeed_damping"] = -float(w["vspeed_damping"]) * min(vs_norm * vs_norm, 4.0)

            # Specific kinetic-equivalent height error encourages throttle+pitch coordination
            dv_h = (ref.ias_ref_mps * (ref.ias_ref_mps - state.ias_mps)) / 9.80665
            e_scale = float(s.get("tecs_energy_scale_m", 35.0))
            b_scale = float(s.get("tecs_balance_scale_m", 35.0))
            e_norm = (dh + dv_h) / e_scale
            b_norm = (dh - dv_h) / b_scale
            e_huber = min(math.sqrt(1.0 + e_norm * e_norm) - 1.0, 3.0)
            b_huber = min(math.sqrt(1.0 + b_norm * b_norm) - 1.0, 3.0)
            comps["tecs_energy"] = -float(w.get("tecs_energy", 0.0)) * e_huber
            comps["tecs_balance"] = -float(w.get("tecs_balance", 0.0)) * b_huber
        else:
            comps["alt_tracking"] = 0.0
            comps["vspeed_damping"] = 0.0
            comps["tecs_energy"] = 0.0
            comps["tecs_balance"] = 0.0

        # Airspeed tracking (all airborne stages)
        ias_norm = (state.ias_mps - ref.ias_ref_mps) / float(s["ias_scale_mps"])
        comps["ias_tracking"] = -float(w["ias_tracking"]) * min(ias_norm * ias_norm, 3.0)

        # Sideslip damping, lateral specific force coordination & excessive bank margin
        beta_norm = state.beta_rad / float(s["sideslip_scale_rad"])
        comps["sideslip_damping"] = -float(w["sideslip_damping"]) * min(beta_norm * beta_norm, 4.0)

        ay_norm = state.ay_mps2 / float(s.get("ay_scale_mps2", 1.5))
        comps["lat_accel_damping"] = -float(w.get("lat_accel_damping", 0.0)) * min(ay_norm * ay_norm, 4.0)

        safe_roll = float(s.get("safe_roll_limit_rad", 0.78539816))
        excess_roll = max(0.0, abs(state.roll_rad) - safe_roll) / float(s["roll_scale_rad"])
        comps["safe_bank_margin"] = -float(w.get("safe_bank_margin", 0.5)) * min(excess_roll * excess_roll, 4.0)

        # Control effort (centered around c172p cruise trim bias) & slew
        trim_ail = float(s.get("trim_aileron", 0.0))
        trim_elv = float(s.get("trim_elevator", 0.0))
        trim_rud = float(s.get("trim_rudder", 0.0))
        effort = (
            (action.aileron - trim_ail) ** 2
            + (action.elevator - trim_elv) ** 2
            + (action.rudder - trim_rud) ** 2
        )
        slew = (
            (action.aileron - prev_action.aileron) ** 2
            + (action.elevator - prev_action.elevator) ** 2
            + (action.rudder - prev_action.rudder) ** 2
            + (action.throttle - prev_action.throttle) ** 2
        )
        comps["ctrl_effort"] = -float(w["ctrl_effort"]) * effort
        comps["ctrl_slew"] = -float(w["ctrl_slew"]) * slew

        # Sparse waypoint bonuses
        bonus = 0.0
        if metrics.waypoint_accepted:
            bonus += float(w["waypoint_accept_bonus"])
        if metrics.route_completed and ref.wp_active:
            bonus += float(w["route_complete_bonus"])
        comps["waypoint_bonus"] = bonus

        # Flight-envelope termination penalty
        comps["envelope_penalty"] = (
            -float(w["envelope_violation_penalty"]) if envelope_violations else 0.0
        )

        total = float(sum(comps.values()))
        return total, comps
