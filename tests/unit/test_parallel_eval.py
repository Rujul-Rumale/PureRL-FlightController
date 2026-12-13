import json
from pathlib import Path
import numpy as np
import torch
from src.envs import FixedWingEnv
from src.envs.missions import generate_mission, MissionNavigator
from src.rl.trainer import build_vec_env, build_ppo_model
from src.rl.parallel_eval import make_eval_pool, evaluate_parallel
from src.rl.curriculum import evaluate_policy_on_stage


def test_fast_preview_matches_interpolation():
    mission = generate_mission(np.random.default_rng(7), {})
    nav = MissionNavigator(mission)
    p = mission.points
    for s in [-10, 0, *np.linspace(0, mission.length_m, 100), mission.length_m+10]:
        expected = [np.interp(s, p[:, 3], p[:, i]) for i in range(6)]
        assert np.allclose(nav.sample(s), expected, rtol=1e-12, atol=1e-10)


def test_parallel_evaluation_matches_serial(tmp_path):
    torch.set_num_threads(1)
    cfg = json.loads(Path("configs/training/ppo_missions_v2.json").read_text())
    vec = build_vec_env(cfg, "S1_attitude", None, 7, 1)
    model = build_ppo_model(cfg, vec, 7)
    checkpoint = tmp_path / "model.zip"
    model.save(checkpoint)
    env = FixedWingEnv(stages_config_path=cfg["stages_config"])
    try:
        serial, _ = evaluate_policy_on_stage(env, lambda x: model.predict(x, deterministic=True)[0], "S1_attitude", [71, 72])
        with make_eval_pool(2) as pool:
            parallel, _ = evaluate_parallel(pool, checkpoint, cfg, "S1_attitude", [71, 72], None, False)
        assert serial.episodes == parallel.episodes
        assert np.isclose(serial.mean_return, parallel.mean_return)
        assert serial.survival_rate == parallel.survival_rate
    finally:
        env.close()
        vec.close()
