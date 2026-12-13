"""Gymnasium fixed-wing flight control environment backed by JSBSimAdapter."""

from __future__ import annotations

import json
import math
import copy
from dataclasses import replace
from pathlib import Path
from typing import Any

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from src.envs.rewards import RewardCalculator
from src.envs.tasks import TaskManager, TaskStepMetrics
from src.envs.coordinates import Navigator, sample_route
from types import SimpleNamespace
from src.envs.wind import WindField
from src.envs.missions import generate_mission, MissionNavigator
from src.sim.schema import TaskReference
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
        self._mission_cfg = stages_data.get("missions")
        self._v3 = stages_data.get("mission_version") == 3
        self._home = dict(self._adapter._cfg["nominal_trim"])
        self._rejected = 0
        self._sensor_baseline = copy.deepcopy(self._sensors._cfg)
        self._actuator_baseline = copy.deepcopy(self._adapter._cfg["actuators"])
        self._adapter.mission_coordinates = bool(self._mission_cfg)
        self._mission = None
        self._transition_counts = {}
        if self._mission_cfg:
            self.observation_space = spaces.Box(low=-OBS_CLIP, high=OBS_CLIP, shape=(39,), dtype=np.float32)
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

    def transition_counts(self):
        return dict(self._transition_counts)

    def navigation_state(self):
        return dict(counts=self.transition_counts(), rejected=self._rejected,
                    mission=copy.deepcopy(self._mission_cfg))

    def restore_navigation(self, state):
        self._transition_counts = state["counts"].copy()
        self._rejected = state["rejected"]
        self._mission_cfg.update(state["mission"])

    def generator_state(self):
        return self.np_random.bit_generator.state

    def restore_generator_state(self, state):
        self.np_random.bit_generator.state = state

    def set_mission_difficulty(self, fraction):
        if self._mission_cfg:
            fraction = float(np.clip(fraction, 0, 1))
            self._mission_cfg["cross_track_offset_m"] = 30 + 120 * fraction
            self._mission_cfg["heading_offset_deg"] = 15 + 45 * fraction

    def set_mission_failure_weights(self, weights):
        if self._mission_cfg:
            self._mission_cfg["family_weights"] = {name: float(np.clip(weight, 1, 2))
                for name, weight in weights.items() if name in self._mission_cfg["families"]}

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if self._v3:
            # Separate episode draws from the number of noise samples before termination.
            self._noise = np.random.default_rng(int(self.np_random.integers(2**63)))
            self._adapter.navigation_frame = None
            self._adapter._cfg["nominal_trim"].update(self._home)
        active_stage = self._select_stage(options)
        stage_cfg = self._stages_cfg[active_stage]
        if self._mission_cfg and self._mission_cfg.get("randomize_hardware", False):
            sensor_cfg = copy.deepcopy(self._sensor_baseline)
            for group in sensor_cfg.values():
                if isinstance(group, dict):
                    for key, value in group.items():
                        if isinstance(value, (int, float)) and any(term in key for term in ("noise", "rms", "cep", "median")):
                            group[key] = value * self.np_random.uniform(.75, 1.25)
            self._sensors = SensorSuite(sensor_cfg)
            # GNSS sampling period in integer control ticks provides latency variation.
            self._sensors._gnss_period_steps = int(self.np_random.choice([4, 5, 6]))
            actuator_cfg = copy.deepcopy(self._actuator_baseline)
            for group in actuator_cfg.values():
                for key in ("tau_s", "rate_limit_per_s"):
                    group[key] *= self.np_random.uniform(.8, 1.2)
            self._adapter._actuators = self._adapter._build_actuator_bank(actuator_cfg)

        wp_pattern = str(options["wp_pattern"]) if options and "wp_pattern" in options else None
        coordinate = self._v3 and active_stage=="S7_waypoints"
        if not coordinate:
            ic_params = self._tasks.sample_episode(active_stage, self.np_random, wp_pattern=wp_pattern)
            if self._v3:
                self._sensor_tasks = copy.deepcopy(self._tasks)
        self._mission = None
        if coordinate:
            cfg = {**self._mission_cfg, **(options or {}).get("mission",{})}
            self._mission,rejected = sample_route(self.np_random,cfg)
            self._rejected += rejected
            self._tasks = TaskManager(self._stages_cfg)
            self._tasks.stage_id = active_stage
            self._tasks.episode_s = self._mission.duration_s
            self._truth_nav = Navigator(self._mission)
            self._measured_nav = Navigator(self._mission)
            self._adapter.navigation_frame = self._mission.frame
            lat,lon = self._mission.spec["origin"]
            self._adapter._cfg["nominal_trim"].update(lat_deg=lat,lon_deg=lon)
            start = self._mission.sample(0.)
            if cfg.get("min_heading_offset_deg"):
                heading_offset = self.np_random.choice([-1,1])*self.np_random.uniform(
                    cfg["min_heading_offset_deg"],cfg["heading_offset_deg"])
            else:
                heading_offset = self.np_random.uniform(-cfg["heading_offset_deg"],cfg["heading_offset_deg"])
            psi = math.degrees(start[4])+heading_offset
            ic_params = dict(h_sl_ft=(start[2]+self.np_random.uniform(-10,10))/.3048,
                             vc_kts=(43.7278+self.np_random.uniform(-2,2))/.5144444444,
                             psi_deg=psi%360)
            self._tasks.initial_roll_offset_deg = math.degrees(math.atan(43.7278**2*start[5]/9.80665))
            self._progress_cap = 43.7278*self._adapter.dt_ctrl_s if cfg.get("cap_progress") else 1.
        elif self._mission_cfg and active_stage == "S7_waypoints":
            mission_cfg = dict(self._mission_cfg)
            mission_cfg.update((options or {}).get("mission", {}))
            self._mission = generate_mission(self.np_random, mission_cfg, math.radians(ic_params["psi_deg"]))
            self._truth_nav = MissionNavigator(self._mission)
            self._measured_nav = MissionNavigator(self._mission)
            self._tasks.episode_s = self._mission.duration_s
            ic_params["h_sl_ft"] = self._mission.points[0, 2] / .3048
            ic_params["h_sl_ft"] += self.np_random.uniform(-10, 10) / .3048
            ic_params["vc_kts"] += self.np_random.uniform(-2, 2) / .5144444444
            self._tasks.initial_roll_offset_deg = math.degrees(math.atan(
                43.7278**2 * self._mission.points[0, 5] / 9.80665))
            offset = self.np_random.uniform(-mission_cfg.get("cross_track_offset_m", 0), mission_cfg.get("cross_track_offset_m", 0))
            heading = self._mission.points[0, 4]
            self._mission.points[:, 0] += offset * -math.sin(heading)
            self._mission.points[:, 1] += offset * math.cos(heading)
            ic_params["psi_deg"] += self.np_random.uniform(-mission_cfg.get("heading_offset_deg", 0), mission_cfg.get("heading_offset_deg", 0))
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

        metrics = self._score_reference(state,True)
        meas = self._sensors.reset(state, self._noise if self._v3 else self.np_random)
        metrics, policy_ref, previews = self._mission_guidance(state, meas, metrics, reset=True)
        obs = self._observation(meas, policy_ref, self._prev_action, previews)
        self._start_diagnostics = {
            "path_shape": self._tasks._shape_name,
            "initial_track_error_deg": math.degrees(metrics.track_err_rad),
            "initial_cross_track_m": metrics.cross_track_err_m,
            "s6_tangent_aligned": bool(stage_cfg.get("align_initial_tangent", False)),
        }

        self._last_state = state
        self._last_meas = meas
        self._last_metrics = metrics

        info = {
            "stage_id": active_stage,
            **self._start_diagnostics,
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
        bucket = self._tasks.stage_id
        if self._mission:
            bucket += ":" + self._mission.family + ":" + ("short" if self._mission.duration_s < 225 else
                "medium" if self._mission.duration_s < 750 else "long")
        self._transition_counts[bucket] = self._transition_counts.get(bucket, 0) + 1

        metrics = self._score_reference(state,False)
        meas = self._sensors.measure(state, self._noise if self._v3 else self.np_random)
        metrics, policy_ref, previews = self._mission_guidance(state, meas, metrics)
        obs = self._observation(meas, policy_ref, cmd, previews)

        violations = self._adapter.check_airborne_envelope(state)
        if (metrics.ref.track_active or metrics.ref.wp_active) and abs(metrics.cross_track_err_m) > 300.0:
            violations.append("max_cross_track")
        if metrics.ref.alt_active and abs(state.altitude_sl_m - metrics.ref.alt_sl_ref_m) > 120.0:
            violations.append("max_alt_deviation")
        scored_delta = min(self._progress_cap,metrics.along_track_delta_m) if self._v3 and self._mission else metrics.along_track_delta_m
        reward, reward_comps = self._rewards.compute(
            state=state,
            metrics=replace(metrics,along_track_delta_m=scored_delta) if scored_delta!=metrics.along_track_delta_m else metrics,
            action=cmd,
            prev_action=self._prev_action,
            envelope_violations=violations,
        )
        if self._mission is not None:
            old_alive = reward_comps["alive_bonus"]
            reward_comps["alive_bonus"] = (0.0 if violations else
                0.5 * max(0.0, min(1.0, scored_delta)) * math.exp(-abs(metrics.cross_track_err_m) / 50.0))
            reward += reward_comps["alive_bonus"] - old_alive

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
            **self._start_diagnostics,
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
            "mission_family": self._mission.family if self._mission else None,
            "route_progress": self._truth_nav.high_water / self._mission.length_m if self._mission else None,
            "route_length_m": self._mission.length_m if self._mission else None,
            "timed_out": truncated,
        }
        if self._v3:
            info["navigation"] = dict(ias_ref_mps=policy_ref.ias_ref_mps,ias_meas_mps=meas.ias_mps,
                ias_error_mps=meas.ias_mps-policy_ref.ias_ref_mps,throttle_request=cmd.throttle,
                throttle_applied=self._adapter._actuators.current.throttle,wind_ne_down_mps=(wind.north_mps,wind.east_mps,wind.down_mps),
                gnss_ne_m=(meas.north_m,meas.east_m),measured_ct_m=policy_ref.cross_track_err_m,
                delta_m=metrics.along_track_delta_m,credited_delta_m=scored_delta,
                remaining_m=policy_ref.wp_dist_m, rejected=self._rejected)
            if self._mission:
                leg = self._mission.legs[self._mission.index_at(self._measured_nav.s)]
                info["navigation"].update(command=leg.command,slope=leg.slope,curvature=leg.k)
                if self._step_count==1:
                    info["plan"]=self._mission.spec
        return obs, reward, bool(terminated), bool(truncated), info

    def _score_reference(self,state,reset):
        if self._v3 and self._mission:
            return TaskStepMetrics(TaskReference(),0.,0.,0.,0.,state.yaw_rad-state.ground_track_rad,False,False)
        return self._tasks.update(state,reset=reset)

    def _observation(self, meas, ref, action, previews):
        obs = build_observation(meas, ref, action)
        if self._mission_cfg:
            obs[20] = min(5.0, math.log1p(max(0.0, ref.wp_dist_m) / 100.0))
            obs = np.concatenate((obs, np.asarray(previews, dtype=np.float32))).astype(np.float32)
        return obs

    def _mission_guidance(self, state, meas, metrics, reset=False):
        if self._mission is None:
            if self._v3:
                estimate = SimpleNamespace(sim_time_s=self._step_count*self._adapter.dt_ctrl_s,
                    north_m=meas.north_m,east_m=meas.east_m,yaw_rad=meas.yaw_rad,
                    ground_track_rad=meas.ground_track_rad)
                return metrics,self._sensor_tasks.update(estimate,reset=reset).ref,[0.0]*9
            return metrics, metrics.ref, [0.0] * 9
        refs = []
        truth_result = None
        previews = []
        for nav, observation in ((self._truth_nav, state), (self._measured_nav, meas)):
            ct, delta, complete = nav.update(observation.north_m, observation.east_m,
                observation.altitude_sl_m, observation.ground_speed_mps, self._adapter.dt_ctrl_s, reset)
            speed = max(20.0, observation.ground_speed_mps)
            near = nav.sample(nav.s + speed)
            ref = TaskReference(track_ref_rad=float(near[4]), heading_ref_rad=float(near[4]),
                alt_sl_ref_m=float(near[2]), ias_ref_mps=43.7278,
                cross_track_err_m=ct, curvature_ref_inv_m=float(near[5]),
                wp_dist_m=self._mission.length_m-nav.s, track_active=True, alt_active=True, wp_active=True)
            refs.append(ref)
            if nav is self._truth_nav:
                truth_result = (ct, delta, complete)
            else:
                for seconds in (1, 2, 4):
                    point = nav.sample(nav.s + seconds * speed)
                    angle = (point[4] - observation.ground_track_rad + math.pi) % (2*math.pi) - math.pi
                    previews.extend([angle / math.pi, point[5]*250, (point[2]-observation.altitude_sl_m)/50])
        ct, delta, complete = truth_result
        track_err = (refs[0].track_ref_rad-state.ground_track_rad+math.pi)%(2*math.pi)-math.pi
        metrics = replace(metrics, ref=refs[0], cross_track_err_m=ct, along_track_delta_m=delta,
            track_err_rad=track_err, waypoint_accepted=False, route_completed=bool(complete))
        if self._v3:
            metrics=replace(metrics,heading_err_rad=(refs[0].track_ref_rad-state.yaw_rad+math.pi)%(2*math.pi)-math.pi,
                            crab_angle_rad=(state.yaw_rad-state.ground_track_rad+math.pi)%(2*math.pi)-math.pi)
        return metrics, refs[1], np.clip(previews, -5, 5)
