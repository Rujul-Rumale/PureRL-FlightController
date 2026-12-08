"""Integration tests for FixedWingEnv including Gymnasium check_env and determinism."""

from gymnasium.utils.env_checker import check_env
import numpy as np
import pytest

from src.envs import FixedWingEnv


@pytest.mark.parametrize(
    "stage_id",
    [
        "S1_attitude",
        "S2a_straight_calm",
        "S2b_straight_wind",
        "S3_level_flight",
        "S4_combined_refs",
        "S5_coordinated_turns",
        "S6_geometric_paths",
        "S7_waypoints",
    ],
)
def test_gymnasium_check_env_passes_all_stages(stage_id: str) -> None:
    env = FixedWingEnv(stage_id=stage_id)
    check_env(env, skip_render_check=True)
    env.close()


def test_fixed_wing_env_seeded_determinism() -> None:
    env1 = FixedWingEnv(stage_id="S2b_straight_wind")
    env2 = FixedWingEnv(stage_id="S2b_straight_wind")

    o1, info1 = env1.reset(seed=42)
    o2, info2 = env2.reset(seed=42)
    assert np.allclose(o1, o2, atol=1e-7)

    action = np.array([
        info1["trim_action"].aileron,
        info1["trim_action"].elevator,
        info1["trim_action"].rudder,
        info1["trim_action"].throttle,
    ], dtype=np.float32)

    for _ in range(25):
        obs1, r1, t1, tr1, _ = env1.step(action)
        obs2, r2, t2, tr2, _ = env2.step(action)
        assert np.allclose(obs1, obs2, atol=1e-7)
        assert r1 == pytest.approx(r2, abs=1e-7)
        assert t1 == t2 and tr1 == tr2


def test_envelope_violation_terminates_episode() -> None:
    env = FixedWingEnv(stage_id="S1_attitude")
    env.reset(seed=11)
    # Full aileron + elevator down should exceed roll/pitch envelope within a few seconds
    extreme_action = np.array([1.0, 1.0, 0.0, -1.0], dtype=np.float32)
    terminated = False
    for _ in range(250):
        _, _, terminated, truncated, info = env.step(extreme_action)
        if terminated:
            assert len(info["envelope_violations"]) > 0
            break
        assert not truncated
    assert terminated is True
