"""JSBSim 6-DoF flight dynamics adapter implementing the simulator-independent contract."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

import jsbsim
import numpy as np

from src.sim.actuators import ActuatorBank, ActuatorChannelConfig, ActuatorConfig
from src.sim.types import ActuatorCommand, SimState, TrimResult, WindVector

_FT_TO_M = 0.3048
_M_TO_FT = 1.0 / _FT_TO_M
_KTS_TO_MPS = 0.5144444444444445
_MPS_TO_KTS = 1.0 / _KTS_TO_MPS
_LBF_TO_N = 4.4482216152605
_EARTH_RADIUS_M = 6378137.0


def _wrap_pi(angle_rad: float) -> float:
    return (angle_rad + math.pi) % (2.0 * math.pi) - math.pi


@dataclass(frozen=True)
class EnvelopeLimits:
    """Flight-envelope bounds used for validity/termination checks (SI units)."""

    min_agl_m: float = 15.0
    max_agl_m: float = 3000.0
    max_roll_rad: float = 1.3962634
    max_pitch_rad: float = 1.0471976
    min_tas_mps: float = 22.0
    max_tas_mps: float = 80.0
    max_rate_rad_s: float = 6.2831853


class JSBSimAdapter:
    """Encapsulates JSBSim FDM lifecycle, property mapping, wind, and actuator dynamics."""

    def __init__(
        self,
        aircraft_config: dict[str, Any],
        actuator_bank: ActuatorBank | None = None,
    ) -> None:
        self._cfg = aircraft_config
        self.aircraft_id: str = str(aircraft_config["aircraft_id"])
        self.sim_hz: int = int(aircraft_config["sim_hz"])
        self.control_hz: int = int(aircraft_config["control_hz"])
        if self.sim_hz <= 0 or self.control_hz <= 0 or self.sim_hz % self.control_hz != 0:
            raise ValueError(
                f"sim_hz ({self.sim_hz}) must be an exact positive multiple of control_hz ({self.control_hz})"
            )
        self._substeps: int = self.sim_hz // self.control_hz
        self.dt_sim_s: float = 1.0 / float(self.sim_hz)
        self.dt_ctrl_s: float = 1.0 / float(self.control_hz)

        self._props: dict[str, str] = dict(aircraft_config["jsbsim_properties"])
        self._actuators = actuator_bank or self._build_actuator_bank(aircraft_config["actuators"])
        self.envelope = EnvelopeLimits(**aircraft_config["envelope_limits"])

        self._fdm: jsbsim.FGFDMExec | None = None
        self._lat0_rad: float = 0.0
        self._lon0_rad: float = 0.0
        self._h0_m: float = 0.0

    @classmethod
    def from_config_file(cls, config_path: str | Path) -> JSBSimAdapter:
        data = json.loads(Path(config_path).read_text(encoding="utf-8"))
        if "aircraft_path" in data:
            data["aircraft_path"] = str((Path(config_path).resolve().parent / data["aircraft_path"]).resolve())
        return cls(data)

    @staticmethod
    def _build_actuator_bank(act_cfg: dict[str, dict[str, Any]]) -> ActuatorBank:
        def ch(name: str) -> ActuatorChannelConfig:
            c = act_cfg[name]
            return ActuatorChannelConfig(
                rate_limit_per_s=float(c["rate_limit_per_s"]),
                tau_s=float(c["tau_s"]),
                delay_steps=int(c["delay_steps"]),
            )

        return ActuatorBank(
            ActuatorConfig(
                aileron=ch("aileron"),
                elevator=ch("elevator"),
                rudder=ch("rudder"),
                throttle=ch("throttle"),
            )
        )

    def _new_fdm(self) -> jsbsim.FGFDMExec:
        fdm = jsbsim.FGFDMExec(None)
        fdm.set_debug_level(0)
        if "aircraft_path" in self._cfg:
            fdm.set_aircraft_path(str(Path(self._cfg["aircraft_path"]).resolve()))
        if not fdm.load_model(self.aircraft_id):
            raise RuntimeError(f"Failed to load JSBSim aircraft '{self.aircraft_id}'")
        fdm.set_dt(self.dt_sim_s)
        return fdm

    def _require_fdm(self) -> jsbsim.FGFDMExec:
        if self._fdm is None:
            raise RuntimeError("JSBSimAdapter has not been reset/initialized yet")
        return self._fdm

    @staticmethod
    def _norm_to_throttle(norm_val: float) -> float:
        return max(0.0, min(1.0, 0.5 * (norm_val + 1.0)))

    @staticmethod
    def _throttle_to_norm(throttle_01: float) -> float:
        return max(-1.0, min(1.0, 2.0 * throttle_01 - 1.0))

    def _apply_command_to_fdm(self, cmd: ActuatorCommand) -> None:
        fdm = self._require_fdm()
        fdm[self._props["aileron_cmd"]] = cmd.aileron
        fdm[self._props["elevator_cmd"]] = cmd.elevator
        fdm[self._props["rudder_cmd"]] = cmd.rudder
        u = self._norm_to_throttle(cmd.throttle)
        fdm[self._props["throttle_cmd"]] = u
        if self._cfg.get("twin"):
            delta = min(.25, u, 1-u) * cmd.differential
            fdm["fcs/left-input"] = u + delta
            fdm["fcs/right-input"] = u - delta

    def set_wind(self, wind: WindVector) -> None:
        """Apply ambient steady or time-varying wind in NED frame (m/s)."""
        fdm = self._require_fdm()
        fdm["atmosphere/wind-north-fps"] = wind.north_mps * _M_TO_FT
        fdm["atmosphere/wind-east-fps"] = wind.east_mps * _M_TO_FT
        fdm["atmosphere/wind-down-fps"] = wind.down_mps * _M_TO_FT

    def _trim_external_propulsion(self, fdm, gamma_deg: float) -> None:
        """Solve straight-flight force/moment balance for a table-driven external motor."""
        def residual(x):
            alpha, elevator, throttle = x
            fdm["ic/alpha-rad"] = alpha
            fdm["ic/theta-rad"] = alpha + math.radians(gamma_deg)
            fdm["ic/beta-rad"] = 0.
            fdm["ic/phi-rad"] = 0.
            fdm[self._props["elevator_cmd"]] = elevator
            fdm[self._props["throttle_cmd"]] = throttle
            if self._cfg.get("twin"):
                fdm["fcs/left-input"] = throttle
                fdm["fcs/right-input"] = throttle
            if not fdm.run_ic():
                raise RuntimeError("Initial-condition evaluation failed during UAV trim")
            return np.array([fdm["accelerations/udot-ft_sec2"]/32.174,
                             fdm["accelerations/wdot-ft_sec2"]/32.174,
                             fdm["accelerations/qdot-rad_sec2"]])

        x = np.array([.04, -.7, self._cfg.get("trim_initial_throttle", .8)])
        low, high = np.array([-.15, -1., 0.]), np.array([.20, 1., 1.])
        for _ in range(50):
            r = residual(x)
            if np.max(np.abs(r)) < 1e-4:
                return
            jacobian = np.column_stack([(residual(x + np.eye(3)[i]*1e-4)-r)/1e-4 for i in range(3)])
            step = np.linalg.lstsq(jacobian, -r, rcond=None)[0]
            accepted = False
            for scale in (1., .5, .25, .125, .0625):
                candidate = np.clip(x + scale*step, low, high)
                if np.linalg.norm(residual(candidate)) < np.linalg.norm(r):
                    x = candidate
                    accepted = True
                    break
            if not accepted:
                break
        final = residual(x)
        raise RuntimeError(f"UAV trim did not converge within assumed control limits: inputs={x.tolist()}, residual={final.tolist()}")

    def reset_cruise_trim(
        self,
        h_sl_ft: float | None = None,
        vc_kts: float | None = None,
        gamma_deg: float | None = None,
        psi_deg: float | None = None,
        roll_offset_deg: float = 0.0,
        pitch_offset_deg: float = 0.0,
        wind: WindVector | None = None,
    ) -> tuple[SimState, TrimResult]:
        """Reset to a fresh deterministic FDM, compute full trim, and apply optional safe offsets."""
        nom = self._cfg["nominal_trim"]
        h_ft = float(nom["h_sl_ft"] if h_sl_ft is None else h_sl_ft)
        vc = float(nom["vc_kts"] if vc_kts is None else vc_kts)
        gamma = float(nom["gamma_deg"] if gamma_deg is None else gamma_deg)
        psi = float(nom["psi_deg"] if psi_deg is None else psi_deg)

        fdm = self._new_fdm()
        fdm["ic/lat-geod-deg"] = float(nom["lat_deg"])
        fdm["ic/long-gc-deg"] = float(nom["lon_deg"])
        fdm["ic/h-sl-ft"] = h_ft
        fdm["ic/vc-kts"] = vc
        fdm["ic/gamma-deg"] = gamma
        fdm["ic/psi-true-deg"] = psi
        fdm["propulsion/set-running"] = -1
        if not fdm.run_ic():
            raise RuntimeError("JSBSim run_ic() failed")

        self._fdm = fdm
        if self._cfg.get("external_propulsion_trim"):
            self._trim_external_propulsion(fdm, gamma)
        else:
            fdm.do_trim(1)

        # Consolidate JSBSim trim-tab channels into primary normalized command channels
        # so the policy/controller retains full explicit authority without hidden trim offsets.
        ail_total = max(
            -1.0,
            min(1.0, float(fdm[self._props["aileron_cmd"]]) + float(fdm[self._props["roll_trim_cmd"]])),
        )
        elev_total = max(
            -1.0,
            min(1.0, float(fdm[self._props["elevator_cmd"]]) + float(fdm[self._props["pitch_trim_cmd"]])),
        )
        rud_total = max(
            -1.0,
            min(1.0, float(fdm[self._props["rudder_cmd"]]) + float(fdm[self._props["yaw_trim_cmd"]])),
        )
        thr_01 = float(fdm[self._props["throttle_cmd"]])

        fdm[self._props["roll_trim_cmd"]] = 0.0
        fdm[self._props["pitch_trim_cmd"]] = 0.0
        fdm[self._props["yaw_trim_cmd"]] = 0.0

        trim_action = ActuatorCommand(
            aileron=ail_total,
            elevator=elev_total,
            rudder=rud_total,
            throttle=self._throttle_to_norm(thr_01),
        )
        applied_init = self._actuators.reset(trim_action)
        self._apply_command_to_fdm(applied_init)

        trim_result = TrimResult(
            aircraft_id=self.aircraft_id,
            h_sl_m=float(fdm["position/h-sl-meters"]),
            ias_mps=float(fdm["velocities/vc-kts"]) * _KTS_TO_MPS,
            gamma_rad=math.radians(gamma),
            alpha_rad=float(fdm["aero/alpha-rad"]),
            theta_rad=float(fdm["attitude/theta-rad"]),
            phi_rad=float(fdm["attitude/phi-rad"]),
            trim_action=trim_action,
            thrust_n=float(fdm[self._props.get("thrust", "propulsion/engine/thrust-lbs")]) * _LBF_TO_N,
            converged=True,
        )

        # Apply optional steady wind (initializing aircraft in moving airmass equilibrium)
        # and/or safe post-trim attitude offsets.
        has_wind = wind is not None and (
            wind.north_mps != 0.0 or wind.east_mps != 0.0 or wind.down_mps != 0.0
        )
        if has_wind or roll_offset_deg != 0.0 or pitch_offset_deg != 0.0:
            if has_wind and wind is not None:
                vn0 = float(fdm["velocities/v-north-fps"])
                ve0 = float(fdm["velocities/v-east-fps"])
                vd0 = float(fdm["velocities/v-down-fps"])
                wn_fps = wind.north_mps * _M_TO_FT
                we_fps = wind.east_mps * _M_TO_FT
                wd_fps = wind.down_mps * _M_TO_FT
                horiz_fps = math.hypot(wn_fps, we_fps)
                fdm["ic/vw-mag-fps"] = horiz_fps
                fdm["ic/vw-dir-deg"] = (
                    math.degrees(math.atan2(we_fps, wn_fps)) % 360.0 if horiz_fps > 0.0 else 0.0
                )
                fdm["ic/vn-fps"] = vn0 + wn_fps
                fdm["ic/ve-fps"] = ve0 + we_fps
                fdm["ic/vd-fps"] = vd0 + wd_fps
            if roll_offset_deg != 0.0 or pitch_offset_deg != 0.0:
                fdm["ic/phi-deg"] = math.degrees(trim_result.phi_rad) + roll_offset_deg
                fdm["ic/theta-deg"] = math.degrees(trim_result.theta_rad) + pitch_offset_deg
            fdm.run_ic()
            if has_wind and wind is not None and wind.down_mps != 0.0:
                fdm["atmosphere/wind-down-fps"] = wind.down_mps * _M_TO_FT
            self._apply_command_to_fdm(applied_init)

        self._lat0_rad = math.radians(float(fdm["position/lat-geod-deg"]))
        self._lon0_rad = math.radians(float(fdm["position/long-gc-deg"]))
        self._h0_m = float(fdm["position/h-sl-meters"])

        return self.get_state(), trim_result

    def reset_ground(self) -> SimState:
        """Reset to configured runway initial condition and perform ground trim."""
        fdm = self._new_fdm()
        ic_file = str(self._cfg["ground_ic"]["ic_file"])
        if not fdm.load_ic(ic_file, True):
            raise RuntimeError(f"Failed to load ground IC '{ic_file}'")
        fdm["propulsion/set-running"] = -1
        if not fdm.run_ic():
            raise RuntimeError("JSBSim ground run_ic() failed")
        fdm.do_trim(2)  # tGround

        self._fdm = fdm
        init_cmd = self._actuators.reset(ActuatorCommand(0.0, 0.0, 0.0, -1.0))
        self._apply_command_to_fdm(init_cmd)
        self._lat0_rad = math.radians(float(fdm["position/lat-geod-deg"]))
        self._lon0_rad = math.radians(float(fdm["position/long-gc-deg"]))
        self._h0_m = float(fdm["position/h-sl-meters"])
        return self.get_state()

    def step(self, command: ActuatorCommand, wind: WindVector | None = None) -> SimState:
        """Advance one control interval (1 / control_hz seconds) through actuator limits."""
        self._require_fdm()
        if wind is not None:
            self.set_wind(wind)

        applied = self._actuators.step(command, self.dt_ctrl_s)
        self._apply_command_to_fdm(applied)

        fdm = self._require_fdm()
        for _ in range(self._substeps):
            if not fdm.run():
                raise RuntimeError("JSBSim step fdm.run() returned False")

        return self.get_state()

    def get_state(self) -> SimState:
        """Read current JSBSim state and convert to simulator-independent SI SimState."""
        fdm = self._require_fdm()
        lat_rad = math.radians(float(fdm["position/lat-geod-deg"]))
        lon_rad = math.radians(float(fdm["position/long-gc-deg"]))
        h_sl_m = float(fdm["position/h-sl-meters"])
        h_agl_m = float(fdm["position/h-agl-ft"]) * _FT_TO_M

        north_m = (lat_rad - self._lat0_rad) * _EARTH_RADIUS_M
        east_m = (lon_rad - self._lon0_rad) * _EARTH_RADIUS_M * math.cos(self._lat0_rad)
        if getattr(self, "navigation_frame", None) is not None:
            north_m, east_m = self.navigation_frame.project(lat_rad,lon_rad)
        elif getattr(self, "mission_coordinates", False):
            # Spherical azimuthal equidistant projection: preserves distance and
            # bearing from the origin, including longitude wrap at the dateline.
            dl = _wrap_pi(lon_rad - self._lon0_rad)
            y = math.sin(dl) * math.cos(lat_rad)
            x = (math.cos(self._lat0_rad) * math.sin(lat_rad) -
                 math.sin(self._lat0_rad) * math.cos(lat_rad) * math.cos(dl))
            dot = (math.sin(self._lat0_rad) * math.sin(lat_rad) +
                   math.cos(self._lat0_rad) * math.cos(lat_rad) * math.cos(dl))
            distance = _EARTH_RADIUS_M * math.atan2(math.hypot(x, y), dot)
            bearing = math.atan2(y, x)
            north_m, east_m = distance * math.cos(bearing), distance * math.sin(bearing)
        down_m = -(h_sl_m - self._h0_m)

        vn_mps = float(fdm["velocities/v-north-fps"]) * _FT_TO_M
        ve_mps = float(fdm["velocities/v-east-fps"]) * _FT_TO_M
        vd_mps = float(fdm["velocities/v-down-fps"]) * _FT_TO_M
        gs_mps = math.hypot(vn_mps, ve_mps)
        track_rad = _wrap_pi(math.atan2(ve_mps, vn_mps)) if gs_mps > 0.1 else _wrap_pi(float(fdm["attitude/psi-rad"]))

        roll_rad = _wrap_pi(float(fdm["attitude/phi-rad"]))
        pitch_rad = _wrap_pi(float(fdm["attitude/theta-rad"]))
        yaw_rad = _wrap_pi(float(fdm["attitude/psi-rad"]))

        p = float(fdm["velocities/p-rad_sec"])
        q = float(fdm["velocities/q-rad_sec"])
        r = float(fdm["velocities/r-rad_sec"])
        tas_mps = float(fdm["velocities/vt-fps"]) * _FT_TO_M
        ias_mps = float(fdm["velocities/vc-kts"]) * _KTS_TO_MPS
        alpha_rad = float(fdm["aero/alpha-rad"])
        beta_rad = float(fdm["aero/beta-rad"])
        thrust_n = float(fdm[self._props.get("thrust", "propulsion/engine/thrust-lbs")]) * _LBF_TO_N
        ay_mps2 = float(fdm["accelerations/n-pilot-y-norm"]) * 9.80665

        vals = (
            north_m, east_m, down_m, h_sl_m, h_agl_m,
            roll_rad, pitch_rad, yaw_rad, p, q, r,
            tas_mps, ias_mps, alpha_rad, beta_rad,
            vn_mps, ve_mps, vd_mps, gs_mps, track_rad, thrust_n, ay_mps2,
        )
        is_finite = all(math.isfinite(v) for v in vals)

        return SimState(
            sim_time_s=float(fdm.get_sim_time()),
            north_m=north_m,
            east_m=east_m,
            down_m=down_m,
            altitude_sl_m=h_sl_m,
            altitude_agl_m=h_agl_m,
            roll_rad=roll_rad,
            pitch_rad=pitch_rad,
            yaw_rad=yaw_rad,
            p_rad_s=p,
            q_rad_s=q,
            r_rad_s=r,
            tas_mps=tas_mps,
            ias_mps=ias_mps,
            alpha_rad=alpha_rad,
            beta_rad=beta_rad,
            vn_mps=vn_mps,
            ve_mps=ve_mps,
            vd_mps=vd_mps,
            ground_speed_mps=gs_mps,
            ground_track_rad=track_rad,
            thrust_n=thrust_n,
            ay_mps2=ay_mps2,
            applied_cmd=self._actuators.current,
            is_finite=is_finite,
            on_ground=h_agl_m <= 1.5,
        )

    def check_airborne_envelope(self, state: SimState) -> list[str]:
        """Return list of violated flight-envelope constraints (empty if valid)."""
        violations: list[str] = []
        if not state.is_finite:
            violations.append("non_finite_state")
            return violations
        if state.altitude_agl_m < self.envelope.min_agl_m:
            violations.append("min_agl")
        if state.altitude_agl_m > self.envelope.max_agl_m:
            violations.append("max_agl")
        if abs(state.roll_rad) > self.envelope.max_roll_rad:
            violations.append("max_roll")
        if abs(state.pitch_rad) > self.envelope.max_pitch_rad:
            violations.append("max_pitch")
        if state.tas_mps < self.envelope.min_tas_mps:
            violations.append("min_tas")
        if state.tas_mps > self.envelope.max_tas_mps:
            violations.append("max_tas")
        if max(abs(state.p_rad_s), abs(state.q_rad_s), abs(state.r_rad_s)) > self.envelope.max_rate_rad_s:
            violations.append("max_rate")
        return violations
