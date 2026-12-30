"""Configurable Gym wrapper for Phase 3 REV8 RL ablations (one change at a time).

Preserves underlying FixedWingEnv and fair sensor boundary, supporting independent
toggles for:
- domain_randomization: steady wind (0-5.5 m/s), 1-cos gusts, mass/thrust/CG jitter, flyable OEI
- memory_features: hardware-realizable integrals (CT, alt, IAS) + AHRS/GNSS wind estimate (5-D)
- asymmetric_critic: Dict obs {"obs": 44-D/49-D noisy actor obs, "critic_obs": obs + privileged wind/health}
- residual_alpha: u = clip(u_L1_TECS + alpha * policy_action, -1, 1)
- airspeed_floor: quadratic penalty + alt-reward relaxation below 1.15 * V_stall (9.724 m/s)
"""

from __future__ import annotations

import copy
from dataclasses import asdict
import math
from pathlib import Path
from typing import Any

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from src.controllers.l1_tecs import ClassicalL1TECS, L1TECSConfig
from src.envs import FixedWingEnv
from src.envs.wind import GustPulse, WindField
from src.sim.types import WindVector

V_STALL_1G_200M_MPS = 8.456
V_FLOOR_115_MPS = 1.15 * V_STALL_1G_200M_MPS  # 9.7244 m/s
PRIVILEGED_DIM = 6  # (wind_n/6, wind_e/6, wind_d/3, left_health, right_health, tas_margin/5)
MEMORY_EXTRA_DIM = 5  # (ct_int, alt_int, ias_int, w_long_body/6, w_lat_body/6)


class REV8GoalWrapper(gym.Env[Any, np.ndarray]):
    """Single-change ablation wrapper around FixedWingEnv for REV8 twin-tractor RL."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        *,
        aircraft_configs: tuple[str, ...] = ("configs/aircraft/rev8_22.json",),
        sensor_config_path: str = "configs/sensors/cots_esp32s3_suite.json",
        stages_config_path: str = "configs/environment/rev8_altitude.json",
        reward_config_path: str = "configs/reward/rev8_altitude.json",
        stage_id: str = "S7_waypoints",
        enable_dr: bool = False,
        enable_memory: bool = False,
        anti_windup: bool = False,
        enable_asym_critic: bool = False,
        residual_alpha: float = 0.0,
        residual_l1_tecs_cfg: dict[str, Any] | None = None,
        enable_airspeed_floor: bool = False,
        airspeed_penalty_weight: float = 3.0,
        stage_schedule: tuple[tuple[int, str, bool], ...] | None = None,
    ) -> None:
        super().__init__()
        self._aircraft_configs = tuple(aircraft_configs)
        self._sensor_config_path = sensor_config_path
        self._stages_config_path = stages_config_path
        self._reward_config_path = reward_config_path
        self._stage_id = stage_id

        self.enable_dr = bool(enable_dr)
        self.enable_memory = bool(enable_memory)
        self.anti_windup = bool(anti_windup)
        self.enable_asym_critic = bool(enable_asym_critic)
        self.residual_alpha = float(residual_alpha)
        self.enable_airspeed_floor = bool(enable_airspeed_floor)
        self.airspeed_penalty_weight = float(airspeed_penalty_weight)
        self._stage_schedule = tuple(stage_schedule) if stage_schedule else None
        self._total_env_steps = 0

        # Build one FixedWingEnv per aircraft mass variant (fast lazy switching on reset)
        self._envs: dict[str, FixedWingEnv] = {}
        self._active_env = self._get_or_create_env(self._aircraft_configs[0])
        self._dt = float(self._active_env._adapter.dt_ctrl_s)

        self._base_l1_tecs: ClassicalL1TECS | None = None
        if self.residual_alpha > 0.0:
            cfg = L1TECSConfig(**residual_l1_tecs_cfg) if residual_l1_tecs_cfg else L1TECSConfig()
            self._base_l1_tecs = ClassicalL1TECS(cfg)

        actor_dim = 44 + (MEMORY_EXTRA_DIM if self.enable_memory else 0)
        self._actor_dim = actor_dim
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(5,), dtype=np.float32)

        if self.enable_asym_critic:
            self.observation_space = spaces.Dict(
                {
                    "obs": spaces.Box(low=-5.0, high=5.0, shape=(actor_dim,), dtype=np.float32),
                    "critic_obs": spaces.Box(
                        low=-5.0, high=5.0, shape=(actor_dim + PRIVILEGED_DIM,), dtype=np.float32
                    ),
                }
            )
        else:
            self.observation_space = spaces.Box(low=-5.0, high=5.0, shape=(actor_dim,), dtype=np.float32)

        # Episode state
        self._last_base_obs = np.zeros(44, dtype=np.float32)
        self._last_meas: Any = None
        self._oei_spec: dict[str, Any] | None = None
        self._oei_injected = False
        self._oei_cleared = False
        self._left_health = 1.0
        self._right_health = 1.0
        self._last_wind = WindVector(0.0, 0.0, 0.0)
        self._ct_int = 0.0
        self._alt_int = 0.0
        self._ias_int = 0.0
        self._last_exec_u = np.zeros(5, dtype=np.float32)
        self._step_idx = 0
        self._min_tas_mps = 11.0
        self._rng = np.random.default_rng(0)

    def _get_or_create_env(self, ac_path: str) -> FixedWingEnv:
        if ac_path not in self._envs:
            env = FixedWingEnv(
                aircraft_config_path=ac_path,
                sensor_config_path=self._sensor_config_path,
                stages_config_path=self._stages_config_path,
                reward_config_path=self._reward_config_path,
                stage_id=self._stage_id,
            )
            self._envs[ac_path] = env
        return self._envs[ac_path]

    def _compute_memory_vec(self, obs44: np.ndarray, meas: Any) -> np.ndarray:
        ct_err = float(obs44[18]) * 10.0
        alt_err = float(obs44[10]) * 5.0
        ias_err = -float(obs44[8]) * 1.0
        if self.anti_windup:
            decay = math.exp(-self._dt / 12.0)
            self._ct_int *= decay
            self._alt_int *= decay
            self._ias_int *= decay
            u_prev = self._last_exec_u
            lat_sat = max(abs(float(u_prev[0])), abs(float(u_prev[2])), abs(float(u_prev[4]))) > 0.90
            lon_sat = abs(float(u_prev[1])) > 0.90 or abs(float(u_prev[3])) > 0.95
            # Actuator health is unavailable to the onboard observer.
            if not lat_sat:
                self._ct_int = float(np.clip(self._ct_int + 0.02 * ct_err * self._dt, -3.0, 3.0))
            else:
                self._ct_int = float(np.clip(self._ct_int, -1.5, 1.5))
            if not lon_sat:
                self._alt_int = float(np.clip(self._alt_int + 0.05 * alt_err * self._dt, -3.0, 3.0))
            if not lon_sat:
                self._ias_int = float(np.clip(self._ias_int + 0.10 * ias_err * self._dt, -3.0, 3.0))
        else:
            self._ct_int = float(np.clip(self._ct_int + 0.02 * ct_err * self._dt, -5.0, 5.0))
            self._alt_int = float(np.clip(self._alt_int + 0.05 * alt_err * self._dt, -5.0, 5.0))
            self._ias_int = float(np.clip(self._ias_int + 0.10 * ias_err * self._dt, -5.0, 5.0))

        # Body-horizontal AHRS+GNSS wind estimate (invariant headwind + antisymmetric crosswind)
        vg = float(meas.ground_speed_mps)
        chi = float(meas.ground_track_rad)
        psi = float(meas.yaw_rad)
        v_air = float(meas.ias_mps)
        wn_est = vg * math.cos(chi) - v_air * math.cos(psi)
        we_est = vg * math.sin(chi) - v_air * math.sin(psi)
        w_long = wn_est * math.cos(psi) + we_est * math.sin(psi)
        w_lat = -wn_est * math.sin(psi) + we_est * math.cos(psi)
        return np.clip(
            np.array([self._ct_int, self._alt_int, self._ias_int, w_long / 6.0, w_lat / 6.0], dtype=np.float32),
            -5.0,
            5.0,
        )

    def _format_obs(self, obs44: np.ndarray, meas: Any, st: Any) -> Any:
        if self.enable_memory:
            extra = self._compute_memory_vec(obs44, meas)
            actor_obs = np.concatenate([obs44, extra]).astype(np.float32)
        else:
            actor_obs = obs44.astype(np.float32)

        if not self.enable_asym_critic:
            return actor_obs

        priv = np.clip(
            np.array(
                [
                    self._last_wind.north_mps / 6.0,
                    self._last_wind.east_mps / 6.0,
                    self._last_wind.down_mps / 3.0,
                    self._left_health,
                    self._right_health,
                    (float(st.tas_mps) - V_STALL_1G_200M_MPS) / 5.0,
                ],
                dtype=np.float32,
            ),
            -5.0,
            5.0,
        )
        critic_obs = np.concatenate([actor_obs, priv]).astype(np.float32)
        return {"obs": actor_obs, "critic_obs": critic_obs}

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[Any, dict[str, Any]]:
        if seed is not None:
            self._rng = np.random.default_rng(int(seed))

        opts = dict(options or {})
        stage_override = self._stage_id
        dr_active = self.enable_dr
        if self._stage_schedule is not None and "stage_id" not in opts:
            for min_steps, st_id, dr_flag in self._stage_schedule:
                if self._total_env_steps >= min_steps:
                    stage_override = st_id
                    dr_active = bool(dr_flag)
        opts.setdefault("stage_id", stage_override)

        ac_choice = self._aircraft_configs[0]
        if dr_active and len(self._aircraft_configs) > 1 and "aircraft_config" not in opts:
            idx = int(self._rng.integers(0, len(self._aircraft_configs)))
            ac_choice = self._aircraft_configs[idx]

        env = self._get_or_create_env(ac_choice)
        self._active_env = env
        self._dt = float(env._adapter.dt_ctrl_s)

        # Sample flyable Domain Randomization if enabled and not explicitly overridden
        self._oei_spec = opts.pop("oei_fault", None)
        if dr_active and "wind_field" not in opts:
            # Stay strictly within flyable REV8 envelope: steady 0..5.5 m/s + 1-2 gusts up to 5.5 m/s
            steady_spd = float(self._rng.uniform(0.0, 5.5))
            steady_az = float(self._rng.uniform(0.0, math.tau))
            steady = WindVector(steady_spd * math.cos(steady_az), steady_spd * math.sin(steady_az), 0.0)
            pulses: list[GustPulse] = []
            n_pulses = int(self._rng.choice([0, 1, 1, 2]))
            for _ in range(n_pulses):
                dur = float(self._rng.uniform(2.5, 5.5))
                onset = float(self._rng.uniform(12.0, 140.0))
                amp_h = float(self._rng.uniform(2.0, 5.5))
                az_g = float(self._rng.uniform(0.0, math.tau))
                amp_v = float(self._rng.uniform(-2.2, 2.2))
                pulses.append(
                    GustPulse(
                        onset_s=onset,
                        duration_s=dur,
                        north_mps=amp_h * math.cos(az_g),
                        east_mps=amp_h * math.sin(az_g),
                        down_mps=amp_v,
                    )
                )
            opts["wind_field"] = WindField(steady=steady, gusts=tuple(pulses))

            # Flyable OEI injection on ~25% of training episodes (onset 20..80s, partial/full health)
            if self._oei_spec is None and float(self._rng.random()) < 0.25:
                side = str(self._rng.choice(["left", "right"]))
                onset = float(self._rng.uniform(20.0, 80.0))
                health = float(self._rng.choice([0.0, 0.25, 0.5]))
                transient = bool(self._rng.random() < 0.5)
                self._oei_spec = {
                    "side": side,
                    "onset_s": onset,
                    "clear_s": (onset + 15.0) if transient else None,
                    "health": health,
                }

        obs44, info = env.reset(seed=seed, options=opts)

        # Reset thrust/health properties in JSBSim (DR thrust factor 0.88..1.12 within flyable twin ceiling)
        fdm = env._adapter._require_fdm()
        if dr_active:
            t_scale = float(self._rng.uniform(0.88, 1.12))
            self._left_health = t_scale
            self._right_health = t_scale
        else:
            self._left_health = 1.0
            self._right_health = 1.0
        fdm["fcs/left-health"] = self._left_health
        fdm["fcs/right-health"] = self._right_health

        if self._base_l1_tecs is not None:
            self._base_l1_tecs.reset_calibrated()

        self._last_base_obs = obs44
        self._last_meas = env._last_meas
        self._oei_injected = False
        self._oei_cleared = False
        self._last_wind = env._wind_field.at_time(0.0)
        self._ct_int = 0.0
        self._alt_int = 0.0
        self._ias_int = 0.0
        self._last_exec_u = np.zeros(5, dtype=np.float32)
        self._step_idx = 0
        self._min_tas_mps = float(info["sim_state"].tas_mps)

        return self._format_obs(obs44, env._last_meas, info["sim_state"]), info

    def step(self, action: np.ndarray) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        env = self._active_env
        fdm = env._adapter._require_fdm()
        sim_t = self._step_idx * self._dt

        if self._oei_spec is not None:
            t_on = float(self._oei_spec["onset_s"])
            t_off = self._oei_spec.get("clear_s")
            side = self._oei_spec["side"]
            prop = "fcs/left-health" if side == "left" else "fcs/right-health"
            if (not self._oei_injected) and sim_t >= t_on:
                val = float(self._oei_spec.get("health", 0.0))
                fdm[prop] = val
                if side == "left":
                    self._left_health = val
                else:
                    self._right_health = val
                self._oei_injected = True
            if t_off is not None and self._oei_injected and (not self._oei_cleared) and sim_t >= float(t_off):
                fdm[prop] = 1.0
                if side == "left":
                    self._left_health = 1.0
                else:
                    self._right_health = 1.0
                self._oei_cleared = True

        pol_act = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        if self._base_l1_tecs is not None and self.residual_alpha > 0.0:
            base_u = np.asarray(self._base_l1_tecs.compute_action_from_obs(self._last_base_obs, self._last_meas), dtype=np.float32)
            exec_act = np.clip(base_u + self.residual_alpha * pol_act, -1.0, 1.0)
        else:
            exec_act = pol_act

        obs44, reward, terminated, truncated, info = env.step(exec_act)
        self._step_idx += 1
        self._total_env_steps += 1
        self._last_exec_u = exec_act.copy()
        st = info["sim_state"]
        self._min_tas_mps = min(self._min_tas_mps, float(st.tas_mps))
        w_tup = info.get("navigation", {}).get("wind_ne_down_mps", (0.0, 0.0, 0.0))
        self._last_wind = WindVector(float(w_tup[0]), float(w_tup[1]), float(w_tup[2]))
        self._last_base_obs = obs44
        self._last_meas = env._last_meas

        # Optional airspeed-floor shaping: penalize V_tas < 1.15 * V_stall and relax alt reward below floor
        if self.enable_airspeed_floor and float(st.tas_mps) < V_FLOOR_115_MPS:
            deficit = float(V_FLOOR_115_MPS - float(st.tas_mps))
            rc = info["reward_components"]
            alt_sum = float(rc.get("alt_tracking", 0.0) + rc.get("alt_recovery", 0.0))
            # Relax alt penalties linearly toward 10% at V_stall so agent pitches down for airspeed
            frac = float(np.clip((float(st.tas_mps) - V_STALL_1G_200M_MPS) / (V_FLOOR_115_MPS - V_STALL_1G_200M_MPS), 0.1, 1.0))
            alt_relax = (1.0 - frac) * (-alt_sum) if alt_sum < 0.0 else 0.0
            v_pen = -self.airspeed_penalty_weight * min(deficit * deficit, 4.0)
            reward = float(reward) + alt_relax + v_pen
            info["reward_components"]["airspeed_floor"] = v_pen
            info["reward_components"]["alt_floor_relax"] = alt_relax

        info["min_tas_mps"] = self._min_tas_mps
        info["min_airspeed_margin_mps"] = float(self._min_tas_mps - V_STALL_1G_200M_MPS)
        info["executed_action"] = exec_act
        return self._format_obs(obs44, env._last_meas, st), float(reward), bool(terminated), bool(truncated), info

    def close(self) -> None:
        for env in self._envs.values():
            env.close()
        self._envs.clear()
