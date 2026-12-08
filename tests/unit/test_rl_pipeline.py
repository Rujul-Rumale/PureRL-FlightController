"""Unit and fast smoke tests for PPO pipeline, curriculum gates, actor extraction, and montage."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile

import numpy as np
import torch

from src.reporting.montage import render_training_montage
from src.rl.curriculum import CurriculumManager, StageEvalMetrics, build_stage_mix
from src.rl.policies import extract_deterministic_actor
from src.rl.trainer import build_ppo_model, build_vec_env, run_training


def _dummy_metrics(stage_id: str, survival: float = 1.0, ct: float = 15.0, trk: float = 8.0) -> StageEvalMetrics:
    return StageEvalMetrics(
        stage_id=stage_id,
        num_episodes=5,
        survival_rate=survival,
        mean_return=10.0,
        mean_roll_rmse_deg=4.0,
        mean_pitch_rmse_deg=2.0,
        mean_ct_rms_m=ct,
        mean_trk_rms_deg=trk,
        mean_hdg_rms_deg=trk + 2.0,
        mean_alt_rms_m=5.0,
        mean_ias_rms_mps=1.0,
        mean_beta_rms_deg=1.0,
        mean_ctrl_effort=0.05,
        route_completion_rate=0.0,
        episodes=[],
    )


def test_curriculum_gust_gate_enforced() -> None:
    phases = [
        {"stage_id": "S2a_straight_calm", "requires_gust_gate": False, "gate": {"min_survival_rate": 0.9, "max_ct_rms_m": 35.0}},
        {"stage_id": "S2b_straight_wind", "requires_gust_gate": False, "gate": {"min_survival_rate": 0.9, "max_ct_rms_m": 40.0}},
        {"stage_id": "S5_coordinated_turns", "requires_gust_gate": True, "gate": {"min_survival_rate": 0.9}},
    ]
    cm = CurriculumManager(phases, gust_gate_stages=["S2a_straight_calm", "S2b_straight_wind"])
    assert not cm.gusts_unlocked()
    assert not cm.can_enter_phase(phases[2])

    # Pass S2a only -> gusts still locked
    res_2a = cm.check_gate("S2a_straight_calm", phases[0]["gate"], _dummy_metrics("S2a_straight_calm"))
    assert res_2a.passed
    assert not cm.gusts_unlocked()

    # Fail S2b -> gusts remain locked
    res_2b_fail = cm.check_gate("S2b_straight_wind", phases[1]["gate"], _dummy_metrics("S2b_straight_wind", ct=65.0))
    assert not res_2b_fail.passed
    assert not cm.gusts_unlocked()

    # Pass S2b -> gusts unlocked
    res_2b_ok = cm.check_gate("S2b_straight_wind", phases[1]["gate"], _dummy_metrics("S2b_straight_wind", ct=20.0))
    assert res_2b_ok.passed
    assert cm.gusts_unlocked()
    assert cm.can_enter_phase(phases[2])


def test_build_stage_mix_preserves_prior_probability() -> None:
    mix0 = build_stage_mix("S1_attitude", [], 1.0)
    assert mix0 == {"S1_attitude": 1.0}
    mix2 = build_stage_mix("S2b_straight_wind", ["S1_attitude", "S2a_straight_calm"], 0.7)
    assert abs(sum(mix2.values()) - 1.0) < 1e-9
    assert abs(mix2["S2b_straight_wind"] - 0.7) < 1e-9
    assert abs(mix2["S1_attitude"] - 0.15) < 1e-9


def test_extracted_actor_matches_sb3_predict_deterministic() -> None:
    cfg = json.loads(Path("configs/training/ppo_curriculum.json").read_text(encoding="utf-8"))
    vec = build_vec_env(cfg, stage_id="S1_attitude", stage_mix=None, seed=7, n_envs=1)
    try:
        model = build_ppo_model(cfg, vec, seed=7)
        actor = extract_deterministic_actor(model)
        rng = np.random.default_rng(123)
        for _ in range(16):
            obs = rng.uniform(-3.0, 3.0, size=(30,)).astype(np.float32)
            sb3_act, _ = model.predict(obs, deterministic=True)
            ext_act = actor.predict_action(obs)
            assert np.allclose(sb3_act, ext_act, atol=1e-6), f"mismatch {sb3_act} vs {ext_act}"
            with torch.no_grad():
                t_out = actor(torch.from_numpy(obs).unsqueeze(0)).squeeze(0).numpy()
            assert np.allclose(ext_act, t_out, atol=1e-6)
    finally:
        vec.close()


def test_ppo_smoke_run_checkpoint_resume_and_montage() -> None:
    cfg = json.loads(Path("configs/training/ppo_curriculum.json").read_text(encoding="utf-8"))
    # Trim config down for fast unit smoke test: 2 phases, 512 steps
    cfg["n_envs"] = 1
    cfg["eval_interval_steps"] = 512
    cfg["ppo_params"]["n_steps"] = 256
    cfg["ppo_params"]["batch_size"] = 64
    cfg["ppo_params"]["n_epochs"] = 2
    cfg["val_seeds"] = [1001]
    cfg["phases"] = cfg["phases"][:2]

    with tempfile.TemporaryDirectory() as tmp:
        run1 = Path(tmp) / "run1"
        m1 = run_training(
            cfg=cfg,
            run_dir=run1,
            mode="curriculum",
            seed_override=11,
            n_envs_override=1,
            max_steps_per_phase_override=512,
            snapshot_stage="S1_attitude",
            eval_final=False,
        )
        assert Path(m1["final_model_zip"]).exists()
        assert Path(m1["final_actor_pt"]).exists()
        assert (run1 / "manifest.json").exists()
        assert len(m1["snapshots"]) >= 2

        # Render offline montage from saved snapshots
        gif_path = Path(tmp) / "montage.gif"
        sb_path = Path(tmp) / "storyboard.png"
        mres = render_training_montage(
            [s["file"] for s in m1["snapshots"]],
            out_gif_path=gif_path,
            out_storyboard_path=sb_path,
            max_snapshots=2,
            fps=8,
        )
        assert gif_path.exists() and gif_path.stat().st_size > 1000
        assert sb_path.exists() and sb_path.stat().st_size > 1000
        assert mres["num_snapshots"] >= 2

        # Resume test from final_model.zip
        run2 = Path(tmp) / "run2"
        m2 = run_training(
            cfg=cfg,
            run_dir=run2,
            mode="curriculum",
            seed_override=12,
            n_envs_override=1,
            max_steps_per_phase_override=512,
            snapshot_stage="S1_attitude",
            resume_checkpoint=m1["final_model_zip"],
            record_snapshots=False,
            eval_final=False,
        )
        assert Path(m2["final_model_zip"]).exists()
