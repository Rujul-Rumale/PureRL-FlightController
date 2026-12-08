"""Integration & CI regression tests for the conventional PID baseline."""

from pathlib import Path

from src.controllers import CascadedPIDController
from src.envs import FixedWingEnv


def test_pid_one_episode_regression_s1_attitude() -> None:
    env = FixedWingEnv(stage_id="S1_attitude")
    pid = CascadedPIDController.from_config_file(Path("configs/evaluation/pid_c172p.json"))
    _, info = env.reset(seed=1001)
    pid.reset()
    terminated = False
    truncated = False
    steps = 0
    while not (terminated or truncated):
        action = pid.compute_action(info["meas"], info["ref"], 0.02)
        _, _, terminated, truncated, info = env.step(action)
        steps += 1
    env.close()
    assert terminated is False
    assert truncated is True
    assert steps == 1500
    assert info["envelope_violations"] == []


def test_pid_one_episode_regression_s2b_steady_wind() -> None:
    env = FixedWingEnv(stage_id="S2b_straight_wind")
    pid = CascadedPIDController.from_config_file(Path("configs/evaluation/pid_c172p.json"))
    _, info = env.reset(seed=1001)
    pid.reset()
    terminated = False
    truncated = False
    final_cts = []
    while not (terminated or truncated):
        action = pid.compute_action(info["meas"], info["ref"], 0.02)
        _, _, terminated, truncated, info = env.step(action)
        if info["sim_state"].sim_time_s >= 30.0:
            final_cts.append(abs(info["cross_track_err_m"]))
    env.close()
    assert terminated is False
    assert truncated is True
    assert info["envelope_violations"] == []
    assert sum(final_cts) / len(final_cts) < 20.0
