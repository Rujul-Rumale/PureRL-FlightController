"""Bounded-volume, append-only diagnostics for unattended PPO runs."""
import gzip
import json
import time
from pathlib import Path

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, default=_json_default), encoding="utf-8")
    for attempt in range(8):
        try:
            temporary.replace(path)
            break
        except PermissionError:
            if attempt == 7:
                raise
            # Windows can refuse replacement while the supervisor reads the file.
            time.sleep(.025 * (attempt + 1))


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


class FlightTelemetry(BaseCallback):
    def __init__(self, directory, deadline=None, stride=50):
        super().__init__()
        self.directory = Path(directory)
        self.deadline = deadline
        self.stride = stride
        self.last_heartbeat = 0.0
        self.started = time.time()

    def _on_training_start(self):
        self.samples = gzip.open(self.directory / "flight_samples.jsonl.gz", "at", encoding="utf-8")
        self.episodes = open(self.directory / "episodes.jsonl", "a", encoding="utf-8", buffering=1)

    def _on_step(self):
        now = time.time()
        infos = self.locals.get("infos", [])
        actions = self.locals.get("actions", [])
        for index, info in enumerate(infos):
            done = bool(self.locals["dones"][index])
            if done or self.n_calls % self.stride == 0 or "plan" in info:
                state = info.get("sim_state")
                row = {"utc_epoch": now, "steps": self.num_timesteps, "env": index,
                    "stage": info.get("stage_id"), "family": info.get("mission_family"),
                    "path_shape": info.get("path_shape"),
                    "initial_track_error_deg": info.get("initial_track_error_deg"),
                    "s6_tangent_aligned": info.get("s6_tangent_aligned"),
                    "done": done, "complete": info.get("route_completed"),
                    "timeout": info.get("timed_out", False), "violations": info.get("envelope_violations"),
                    "progress": info.get("route_progress"), "ct_m": info.get("cross_track_err_m"),
                    "reward_components": info.get("reward_components"),
                    "action": np.asarray(actions[index]).tolist()}
                if "navigation" in info:
                    row["navigation"] = info["navigation"]
                    if "plan" in info:
                        row["plan"] = info["plan"]
                if state is not None:
                    row["state"] = {name: getattr(state, name) for name in
                        ("sim_time_s", "north_m", "east_m", "altitude_sl_m", "roll_rad", "pitch_rad",
                         "yaw_rad", "ias_mps", "tas_mps", "ground_speed_mps", "p_rad_s", "q_rad_s", "r_rad_s")}
                self.samples.write(json.dumps(row, default=_json_default) + "\n")
                if done:
                    row["episode"] = info.get("episode")
                    self.episodes.write(json.dumps(row, default=_json_default) + "\n")
        if now - self.last_heartbeat > 15:
            write_json(self.directory / "heartbeat.json", {"epoch": now, "steps": self.num_timesteps,
                "stage": infos[0].get("stage_id") if infos else None,
                "phase": "training", "updates": self.model._n_updates})
            self.samples.flush()
            self.last_heartbeat = now
        return not (self.deadline and now >= self.deadline) and not (self.directory.parent / "STOP").exists()

    def _on_training_end(self):
        self.samples.close()
        self.episodes.close()
