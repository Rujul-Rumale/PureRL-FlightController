"""Shared frozen held-out evaluation suite for PID, float32 PPO, and quantized policies."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
from typing import Any, Callable

import numpy as np
from stable_baselines3 import PPO

from src.controllers import CascadedPIDController
from src.envs import FixedWingEnv
from src.rl.curriculum import evaluate_policy_on_stage
from src.rl.policies import extract_deterministic_actor


def _get_git_commit() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip()
    except Exception:
        return "unknown"


def load_pid_predictor(
    pid_config_path: str | Path, env: FixedWingEnv
) -> Callable[[np.ndarray], np.ndarray]:
    """Build a stateful episode-aware predictor wrapping CascadedPIDController."""
    pid = CascadedPIDController.from_config_file(pid_config_path)
    last_t = {"t": -1.0}

    def _predict(_obs: np.ndarray) -> np.ndarray:
        state = env._last_state
        meas = env._last_meas
        metrics = env._last_metrics
        assert state is not None and meas is not None and metrics is not None
        if state.sim_time_s <= 0.001 or state.sim_time_s < last_t["t"]:
            pid.reset()
        last_t["t"] = state.sim_time_s
        return pid.compute_action(meas, metrics.ref, dt_s=env._adapter.dt_ctrl_s)

    return _predict


def load_actor_predictor(model_zip_path: str | Path) -> Callable[[np.ndarray], np.ndarray]:
    """Load deterministic ClippedActorMLP predictor from an SB3 PPO zip."""
    model = PPO.load(str(model_zip_path), device="cpu")
    actor = extract_deterministic_actor(model)
    return actor.predict_action


def run_frozen_suite(
    suite_cfg: dict[str, Any],
    controllers: list[dict[str, Any]],
    out_path: str | Path | None = None,
    seeds_override: list[int] | None = None,
    stages_override: list[str] | None = None,
) -> dict[str, Any]:
    """Evaluate one or more controllers identically on the frozen test suite."""
    env = FixedWingEnv(
        aircraft_config_path=suite_cfg["aircraft_config"],
        sensor_config_path=suite_cfg["sensor_config"],
        stages_config_path=suite_cfg["stages_config"],
        reward_config_path=suite_cfg["reward_config"],
    )
    seeds = [int(s) for s in (seeds_override if seeds_override is not None else suite_cfg["test_seeds"])]
    stages = [str(st) for st in (stages_override if stages_override is not None else suite_cfg["stages"])]

    results: dict[str, Any] = {}
    for entry in controllers:
        name = str(entry["name"])
        kind = str(entry["kind"])
        if kind == "pid":
            predict_fn = load_pid_predictor(entry["path"], env)
        elif kind == "ppo_zip":
            predict_fn = load_actor_predictor(entry["path"])
        elif kind == "callable":
            predict_fn = entry["fn"]
        else:
            raise ValueError(f"Unsupported controller kind: {kind}")

        stage_map: dict[str, Any] = {}
        for st in stages:
            metrics, _ = evaluate_policy_on_stage(
                env=env,
                predict_fn=predict_fn,
                stage_id=st,
                seeds=seeds,
                record_trajectory=False,
            )
            stage_map[st] = metrics.to_dict()

        results[name] = {
            "kind": kind,
            "source": str(entry.get("path", "in_memory")),
            "stages": stage_map,
            "aggregate": {
                "mean_survival_rate": float(
                    np.mean([stage_map[st]["survival_rate"] for st in stages])
                ),
                "mean_return_across_stages": float(
                    np.mean([stage_map[st]["mean_return"] for st in stages])
                ),
                "mean_ct_rms_m_across_track_stages": float(
                    np.mean(
                        [
                            stage_map[st]["mean_ct_rms_m"]
                            for st in stages
                            if st != "S1_attitude"
                        ]
                    )
                ),
            },
        }

    payload = {
        "suite_version": suite_cfg["suite_version"],
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _get_git_commit(),
        "test_seeds": seeds,
        "stages": stages,
        "controllers": results,
    }
    if out_path is not None:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
