"""Gymnasium fixed-wing flight control environment backed by JSBSimAdapter."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from src.envs.rewards import RewardCalculator
from src.envs.tasks import TaskManager
from src.envs.wind import WindField
from src.sim import (
    ACTION_DIM,
    OBS_CLIP,
    OBS_DIM,
    ActuatorCommand,
    JSBSimAdapter,
    SensorSuite,
    build_observation,
)


class FixedWingEnv(gym.Env[np.ndarray, np.ndarray]):
    """Single shared Gymnasium environment supporting stages S1-S7 and task mixing."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        aircraft_config_path: str | Path = "configs/aircraft/c172p.json",
        sensor_config_path: str | Path = "configs/sensors/cots_esp32s3_suite.json",
        stages_config_path: str | Path = "configs/environment/stages.json",
        reward_config_path: str | Path = "configs/reward/default_reward.json",
        stage_id: str = "S1_attitude",
        stage_mix: dict[str, float] | None = None,
    ) -> None:
        super().__init__()
        self.observation_space = spaces.Box(
            low=-OBS_CLIP, high=OBS_CLIP, shape=(OBS_DIM,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(ACTION_DIM,), dtype=np.float32
        )

        self._adapter = JSBSimAdapter.from_config_file(aircraft_config_path)
        self._sensors = SensorSuite.from_config_file(sensor_config_path)
        stages_data = json.loads(Path(stages_config_path).read_text(encoding="utf-8"))
        self._stages_cfg: dict[str, Any] = stages_data["stages"]
        self._gust_bounds: dict[str, float] = stages_data["gust_bounds"]
        self._tasks = TaskManager(self._stages_cfg)
        self._rewards = RewardCalculator.from_config_file(reward_config_path)

        self.stage_id = stage_id
        self.stage_mix = stage_mix

    def set_stage_mix(self, stage_id: str, stage_mix: dict[str, float] | None = None) -> None:
        """Update active stage and curriculum task-mixing weights in-place."""
        self.stage_id = stage_id
        self.stage_mix = stage_mix
        self._wind_field = WindField()
        self._prev_action = ActuatorCommand(0.0, 0.0, 0.0, 0.0)
        self._step_count = 0
        self._max_steps = 1500
        self._last_state = None
        self._last_meas = None
        self._last_metrics = None

    def _select_stage(self, options: dict[str, Any] | None) -> str:
        if options and "stage_id" in options:
            return str(options["stage_id"])
        if self.stage_mix:
            names = list(self.stage_mix.keys())
            probs = np.array([self.stage_mix[k] for k in names], dtype=np.float64)
            probs /= probs.sum()
            return str(self.np_random.choice(names, p=probs))
        return self.stage_id

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        active_stage = self._select_stage(options)
        stage_cfg = self._stages_cfg[active_stage]

        wp_pattern = str(options["wp_pattern"]) if options and "wp_pattern" in options else None
        ic_params = self._tasks.sample_episode(active_stage, self.np_random, wp_pattern=wp_pattern)
        self._wind_field = WindField.sample(
            rng=self.np_random,
            wind_mode=str(stage_cfg["wind_mode"]),
            max_steady_mps=float(stage_cfg["max_steady_wind_mps"]),
            allow_gusts=bool(stage_cfg["allow_gusts"]),
            episode_s=self._tasks.episode_s,
            gust_bounds=self._gust_bounds,
        )

        wind0 = self._wind_field.at_time(0.0)
        state, trim = self._adapter.reset_cruise_trim(
            h_sl_ft=ic_params["h_sl_ft"],
            vc_kts=ic_params["vc_kts"],
            psi_deg=ic_params["psi_deg"],
            roll_offset_deg=self._tasks.initial_roll_offset_deg,
            pitch_offset_deg=self._tasks.initial_pitch_offset_deg,
            wind=wind0,
        )

        self._step_count = 0
        self._max_steps = int(round(self._tasks.episode_s * self._adapter.control_hz))
        self._prev_action = trim.trim_action

        metrics = self._tasks.update(state, reset=True)
        meas = self._sensors.reset(state, self.np_random)
        obs = build_observation(meas, metrics.ref, self._prev_action)

        self._last_state = state
        self._last_meas = meas
        self._last_metrics = metrics

        info = {
            "stage_id": active_stage,
            "trim_action": trim.trim_action,
            "sim_state": state,
            "meas": meas,
            "ref": metrics.ref,
            "cross_track_err_m": metrics.cross_track_err_m,
            "track_err_rad": metrics.track_err_rad,
            "heading_err_rad": metrics.heading_err_rad,
            "crab_angle_rad": metrics.crab_angle_rad,
            "envelope_violations": [],
        }
        return obs, info

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act_arr = np.asarray(action, dtype=np.float32)
        cmd = ActuatorCommand(
            aileron=float(np.clip(act_arr[0], -1.0, 1.0)),
            elevator=float(np.clip(act_arr[1], -1.0, 1.0)),
            rudder=float(np.clip(act_arr[2], -1.0, 1.0)),
            throttle=float(np.clip(act_arr[3], -1.0, 1.0)),
        )

        t_next = (self._step_count + 1) * self._adapter.dt_ctrl_s
        wind = self._wind_field.at_time(t_next)
        state = self._adapter.step(cmd, wind=wind)
        self._step_count += 1

        metrics = self._tasks.update(state, reset=False)
        meas = self._sensors.measure(state, self.np_random)
        obs = build_observation(meas, metrics.ref, cmd)

        violations = self._adapter.check_airborne_envelope(state)
        if (metrics.ref.track_active or metrics.ref.wp_active) and abs(metrics.cross_track_err_m) > 300.0:
            violations.append("max_cross_track")
        if metrics.ref.alt_active and abs(state.altitude_sl_m - metrics.ref.alt_sl_ref_m) > 120.0:
            violations.append("max_alt_deviation")
        reward, reward_comps = self._rewards.compute(
            state=state,
            metrics=metrics,
            action=cmd,
            prev_action=self._prev_action,
            envelope_violations=violations,
        )

        self._prev_action = cmd
        self._last_state = state
        self._last_meas = meas
        self._last_metrics = metrics

        terminated = bool(violations) or (
            metrics.route_completed and metrics.ref.wp_active
        )
        truncated = (not terminated) and (self._step_count >= self._max_steps)

        info = {
            "stage_id": self._tasks.stage_id,
            "sim_state": state,
            "meas": meas,
            "ref": metrics.ref,
            "reward_components": reward_comps,
            "cross_track_err_m": metrics.cross_track_err_m,
            "track_err_rad": metrics.track_err_rad,
            "heading_err_rad": metrics.heading_err_rad,
            "crab_angle_rad": metrics.crab_angle_rad,
            "waypoint_accepted": metrics.waypoint_accepted,
            "route_completed": metrics.route_completed,
            "envelope_violations": violations,
        }
        return obs, reward, terminated, truncated, info
