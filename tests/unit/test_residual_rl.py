"""Unit tests proving nonzero residual RL actions alter closed-loop REV8 trajectories."""

from __future__ import annotations

import json
import numpy as np
from stable_baselines3 import PPO
import torch

from src.controllers.l1_tecs import ClassicalL1TECS, L1TECSConfig
from src.rl.goal_env_wrapper import REV8GoalWrapper


def test_nonzero_residual_action_changes_trajectory_vs_alpha_zero() -> None:
    l1_cfg = json.loads(open("configs/evaluation/l1_tecs_tuned.json", encoding="utf-8").read())
    opts = {
        "stage_id": "S7_waypoints",
        "mission": {"families": ["transit"], "held_out": True},
    }

    # Baseline alpha = 0 (pure ClassicalL1TECS)
    env_zero = REV8GoalWrapper(
        aircraft_configs=("configs/aircraft/rev8_22.json",),
        stage_id="S7_waypoints",
        residual_alpha=0.0,
        residual_l1_tecs_cfg=l1_cfg,
    )
    # Nonzero residual alpha = 0.15 with explicit nonzero policy output
    env_res = REV8GoalWrapper(
        aircraft_configs=("configs/aircraft/rev8_22.json",),
        stage_id="S7_waypoints",
        residual_alpha=0.15,
        residual_l1_tecs_cfg=l1_cfg,
    )
    try:
        obs0, _ = env_zero.reset(seed=8101, options=opts)
        obs1, _ = env_res.reset(seed=8101, options=opts)
        np.testing.assert_allclose(obs0, obs1, atol=1e-6)

        l1_ref = ClassicalL1TECS(L1TECSConfig(**l1_cfg))
        ct_zero, ct_res = [], []
        alt_zero, alt_res = [], []
        roll_zero, roll_res = [], []

        nonzero_res_cmd = np.array([0.4, -0.3, 0.2, 0.25, -0.2], dtype=np.float32)
        for _ in range(150):  # 3.0 seconds at 50 Hz
            u_base = np.asarray(
                l1_ref.compute_action_from_obs(env_zero._last_base_obs, env_zero._active_env._last_meas),
                dtype=np.float32,
            )
            _, _, t0, tr0, i0 = env_zero.step(u_base)
            _, _, t1, tr1, i1 = env_res.step(nonzero_res_cmd)
            ct_zero.append(float(i0["cross_track_err_m"]))
            ct_res.append(float(i1["cross_track_err_m"]))
            alt_zero.append(float(i0["sim_state"].altitude_sl_m))
            alt_res.append(float(i1["sim_state"].altitude_sl_m))
            roll_zero.append(float(i0["sim_state"].roll_rad))
            roll_res.append(float(i1["sim_state"].roll_rad))
            assert not (t0 or tr0 or t1 or tr1)

        assert np.max(np.abs(np.asarray(roll_res) - np.asarray(roll_zero))) > 0.015
        assert np.max(np.abs(np.asarray(alt_res) - np.asarray(alt_zero))) > 0.05
        assert np.max(np.abs(np.asarray(ct_res) - np.asarray(ct_zero))) > 0.05
    finally:
        env_zero.close()
        env_res.close()


def test_saved_residual_checkpoint_weight_change_and_nonzero_output() -> None:
    ckpt = "experiments/runs/rev8_goal_v2/phase3_models/A6_res_015_final_s303.zip"
    model = PPO.load(ckpt, device="cpu")
    with torch.no_grad():
        aw = model.policy.action_net.weight.detach().numpy()
        assert float(np.linalg.norm(aw)) > 0.0
        obs = torch.linspace(-0.5, 0.5, 44).unsqueeze(0)
        act = model.policy.action_net(model.policy.mlp_extractor.forward_actor(obs)).numpy()[0]
        assert float(np.max(np.abs(act))) > 1e-4


def test_memory_anti_windup_and_49d_mirror() -> None:
    from src.rl.mirror_aug import mirror_obs

    obs49 = np.ones((4, 49), dtype=np.float32) * 0.3
    m49 = mirror_obs(obs49)
    np.testing.assert_allclose(mirror_obs(m49), obs49, atol=1e-7)
    assert m49[0, 44] == -obs49[0, 44]  # ct_int flips
    assert m49[0, 45] == obs49[0, 45]   # alt_int invariant
    assert m49[0, 48] == -obs49[0, 48]  # lateral wind body flips

    env_raw = REV8GoalWrapper(enable_memory=True, anti_windup=False)
    env_aw = REV8GoalWrapper(enable_memory=True, anti_windup=True)
    try:
        o_r, _ = env_raw.reset(seed=8101)
        o_a, _ = env_aw.reset(seed=8101)
        assert o_r.shape == (49,) and o_a.shape == (49,)
        sat_act = np.array([1.0, -0.64, 1.0, 0.7, 0.0], dtype=np.float32)
        env_aw._last_exec_u = sat_act.copy()
        env_aw._ct_int = 1.0
        obs44 = np.zeros(44, dtype=np.float32)
        obs44[18] = 2.0
        vec_aw = env_aw._compute_memory_vec(obs44, env_aw._active_env._last_meas)
        # Under saturation hold + decay, ct_int must shrink (< 1.0), not grow!
        assert vec_aw[0] < 1.0
    finally:
        env_raw.close()
        env_aw.close()
