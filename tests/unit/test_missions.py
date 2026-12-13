import math
import numpy as np
import pytest
from src.envs.missions import generate_mission, MissionNavigator, FAMILIES
from src.envs import FixedWingEnv


@pytest.mark.parametrize("family", FAMILIES)
def test_full_length_geometry_and_completion(family):
    mission = generate_mission(np.random.default_rng(4), {"families": [family],
        "duration_buckets_s": [[1800, 1800]], "duration_weights": [1]})
    assert 78000 < mission.length_m < 79000
    assert mission.duration_s == 2250
    bank = np.degrees(np.arctan(58**2 * abs(mission.points[:, 5])/9.80665))
    assert max(bank) <= 35.0001
    nav = MissionNavigator(mission)
    completed = False
    for p in mission.points:
        ct, progress, completed = nav.update(p[0], p[1], p[2], 44, .25)
        assert abs(ct) < .01
    assert completed
    assert nav.high_water > mission.length_m - 1


def test_no_jump_or_repeat_reward():
    mission = generate_mission(np.random.default_rng(2), {})
    nav = MissionNavigator(mission)
    end = mission.points[-1]
    nav.update(end[0], end[1], end[2], 44, .02)
    assert nav.s <= 2.76
    nav.s = 100
    nav.high_water = 200
    p = nav.sample(100)
    assert nav.update(*p[:3], 44, .02)[1] <= 0


def test_invalid_generation_fails_explicitly():
    with pytest.raises(ValueError):
        generate_mission(np.random.default_rng(2), {"design_bank_deg": 70})


def test_mission_protocol_roundtrip():
    from embedded.common.protocol import ObservationPacket
    obs = np.linspace(-1, 1, 39, dtype=np.float32)
    assert np.array_equal(ObservationPacket.unpack(ObservationPacket(3, 20, obs).pack()).obs, obs)


def test_v2_actor_shape_and_training_smoke(tmp_path):
    import json
    from pathlib import Path
    from src.rl.trainer import run_training
    cfg = json.loads(Path("configs/training/ppo_missions_v2.json").read_text())
    cfg["n_envs"] = 1
    cfg["ppo_params"].update(n_steps=32, batch_size=32, n_epochs=1)
    cfg["eval_interval_steps"] = 32
    cfg["val_seeds"] = [1001]
    cfg["phases"] = cfg["phases"][:1]
    result = run_training(cfg, tmp_path, max_steps_per_phase_override=32,
                          record_snapshots=False, eval_final=False)
    model_path = Path(result["final_model_zip"])
    assert model_path.exists()
    assert model_path.with_suffix(".vecnormalize.pkl").exists()
    assert model_path.with_suffix(".training.json").exists()
    assert result["total_steps_trained"] == 32


def test_measured_guidance_and_mission_observation():
    from dataclasses import replace
    env = FixedWingEnv(stages_config_path="configs/environment/missions_v2.json", stage_id="S7_waypoints")
    try:
        obs, info = env.reset(seed=17)
        assert obs.shape == (39,) and env.observation_space.contains(obs)
        assert env._measured_nav is not env._truth_nav
        state, meas, metrics = env._last_state, env._last_meas, env._last_metrics
        truth_s = env._truth_nav.s
        _, original, _ = env._mission_guidance(state, meas, metrics, reset=True)
        altered = replace(meas, north_m=meas.north_m+30, east_m=meas.east_m+30)
        _, changed, _ = env._mission_guidance(state, altered, metrics, reset=True)
        assert original.cross_track_err_m != changed.cross_track_err_m
        assert env._truth_nav.s == truth_s
        result = env.step(np.array([.042,.093,-.008,.266], dtype=np.float32))
        assert result[0].shape == (39,)
        assert result[-1]["route_length_m"] > 0
    finally:
        env.close()
