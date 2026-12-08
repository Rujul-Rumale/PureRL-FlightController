"""SB3 PPO training loop with curriculum gating, task mixing, checkpoints, and snapshots."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import time
from typing import Any

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecEnv, VecNormalize
import torch.nn as nn

from src.envs import FixedWingEnv
from src.rl.curriculum import (
    CurriculumManager,
    build_stage_mix,
    evaluate_policy_on_stage,
)
from src.rl.policies import extract_deterministic_actor, initialize_ppo_actor_bias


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


def _make_env_fn(
    aircraft_cfg: str,
    sensor_cfg: str,
    stages_cfg: str,
    reward_cfg: str,
    stage_id: str,
    stage_mix: dict[str, float] | None,
    seed: int,
    rank: int,
):
    def _init() -> Monitor:
        env = FixedWingEnv(
            aircraft_config_path=aircraft_cfg,
            sensor_config_path=sensor_cfg,
            stages_config_path=stages_cfg,
            reward_config_path=reward_cfg,
            stage_id=stage_id,
            stage_mix=stage_mix,
        )
        env.reset(seed=seed + rank * 100)
        return Monitor(env)

    return _init


def build_vec_env(
    cfg: dict[str, Any],
    stage_id: str,
    stage_mix: dict[str, float] | None,
    seed: int,
    n_envs: int,
) -> VecEnv:
    fns = [
        _make_env_fn(
            cfg["aircraft_config"],
            cfg["sensor_config"],
            cfg["stages_config"],
            cfg["reward_config"],
            stage_id,
            stage_mix,
            seed,
            i,
        )
        for i in range(n_envs)
    ]
    if n_envs <= 1:
        return DummyVecEnv(fns)
    return SubprocVecEnv(fns, start_method="spawn")


def build_ppo_model(
    cfg: dict[str, Any],
    vec_env: VecEnv,
    seed: int,
    tb_log_dir: Path | None = None,
) -> PPO:
    arch = cfg["policy_arch"]
    act_name = str(arch["activation"]).lower()
    act_fn = nn.Tanh if act_name == "tanh" else nn.ReLU
    policy_kwargs = {
        "net_arch": arch["net_arch"],
        "activation_fn": act_fn,
        "ortho_init": bool(arch.get("ortho_init", True)),
        "log_std_init": float(arch.get("log_std_init", -1.0)),
    }
    params = dict(cfg["ppo_params"])
    model = PPO(
        policy="MlpPolicy",
        env=vec_env,
        seed=seed,
        device=str(cfg.get("device", "cpu")),
        policy_kwargs=policy_kwargs,
        tensorboard_log=str(tb_log_dir) if tb_log_dir else None,
        verbose=0,
        **params,
    )
    if "init_action_bias" in arch and arch["init_action_bias"] is not None:
        initialize_ppo_actor_bias(model, arch["init_action_bias"])
    return model


def _save_checkpoint(model: PPO, ckpt_dir: Path, tag: str) -> Path:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    path = ckpt_dir / f"{tag}.zip"
    model.save(str(path))
    return path


def run_training(
    cfg: dict[str, Any],
    run_dir: str | Path,
    mode: str = "curriculum",
    seed_override: int | None = None,
    n_envs_override: int | None = None,
    max_steps_per_phase_override: int | None = None,
    resume_checkpoint: str | Path | None = None,
    start_phase_idx: int = 0,
    snapshot_stage: str = "S6_geometric_paths",
    snapshot_seed: int = 1001,
    record_snapshots: bool = True,
    eval_final: bool = True,
) -> dict[str, Any]:
    """Run curriculum or direct-mix PPO training with reproducible manifests and snapshots."""
    t_start = time.perf_counter()
    out_dir = Path(run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    tb_dir = out_dir / "tb_logs"
    snap_dir = out_dir / "snapshots"
    snap_dir.mkdir(parents=True, exist_ok=True)

    seed = int(seed_override if seed_override is not None else cfg["seed"])
    n_envs = int(n_envs_override if n_envs_override is not None else cfg["n_envs"])
    val_seeds = [int(s) for s in cfg["val_seeds"]]
    eval_interval = int(cfg["eval_interval_steps"])

    eval_env = FixedWingEnv(
        aircraft_config_path=cfg["aircraft_config"],
        sensor_config_path=cfg["sensor_config"],
        stages_config_path=cfg["stages_config"],
        reward_config_path=cfg["reward_config"],
    )

    phases = list(cfg["phases"])
    curriculum = CurriculumManager(
        phases=phases,
        gust_gate_stages=list(cfg["gust_gate_stages"]),
    )

    history: list[dict[str, Any]] = []
    gate_log: list[dict[str, Any]] = []
    snapshots: list[dict[str, Any]] = []
    total_steps_trained = 0
    model: PPO | None = None

    def _record_snapshot(cur_model: PPO, label: str, active_stage: str) -> None:
        if not record_snapshots:
            return
        _, trajs = evaluate_policy_on_stage(
            eval_env,
            predict_fn=lambda o: cur_model.predict(o, deterministic=True)[0],
            stage_id=snapshot_stage,
            seeds=[snapshot_seed],
            record_trajectory=True,
        )
        snap_file = snap_dir / f"{label}.json"
        payload = {
            "label": label,
            "total_steps": total_steps_trained,
            "active_stage": active_stage,
            "snapshot_stage": snapshot_stage,
            "seed": snapshot_seed,
            "trajectory": trajs[0],
        }
        snap_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        snapshots.append(
            {
                "label": label,
                "total_steps": total_steps_trained,
                "active_stage": active_stage,
                "file": str(snap_file),
                "survived": bool(trajs[0]["survived"]),
                "num_points": len(trajs[0]["points"]),
            }
        )

    if mode == "curriculum":
        start_idx = max(0, min(len(phases) - 1, int(start_phase_idx)))
        prior_stages: list[str] = [str(phases[i]["stage_id"]) for i in range(start_idx)]
        if start_idx > 0:
            for gs in cfg["gust_gate_stages"]:
                curriculum.passed_stages.add(str(gs))
            for i in range(start_idx):
                curriculum.passed_stages.add(str(phases[i]["stage_id"]))
        base_vec = build_vec_env(
            cfg,
            stage_id=str(phases[start_idx]["stage_id"]),
            stage_mix=None,
            seed=seed,
            n_envs=n_envs,
        )
        vec_env: VecEnv = VecNormalize(
            base_vec,
            norm_obs=False,
            norm_reward=bool(cfg.get("norm_reward", True)),
            clip_reward=float(cfg.get("clip_reward", 10.0)),
            gamma=float(cfg["ppo_params"].get("gamma", 0.99)),
        )
        try:
            for idx, phase in enumerate(phases[start_idx:], start=start_idx):
                stage_id = str(phase["stage_id"])
                if not curriculum.can_enter_phase(phase):
                    gate_log.append(
                        {
                            "stage_id": stage_id,
                            "status": "blocked_by_gust_gate",
                            "total_steps": total_steps_trained,
                        }
                    )
                    break

                mix = build_stage_mix(
                    active_stage=stage_id,
                    prior_stages=prior_stages,
                    active_prob=float(phase["active_prob"]),
                )
                base_vec.env_method("set_stage_mix", stage_id, mix)

                if model is None:
                    if resume_checkpoint is not None:
                        model = PPO.load(str(resume_checkpoint), env=vec_env, device=str(cfg.get("device", "cpu")))
                    else:
                        model = build_ppo_model(cfg, vec_env, seed=seed, tb_log_dir=tb_dir)
                    _save_checkpoint(model, ckpt_dir, "step_000000_init")
                    _record_snapshot(model, "step_000000_init", stage_id)
                else:
                    vec_env.reset()
                    model._last_obs = None

                phase_max = int(
                    max_steps_per_phase_override
                    if max_steps_per_phase_override is not None
                    else phase["max_steps"]
                )
                phase_min = int(
                    min(phase_max, phase["min_steps"])
                    if max_steps_per_phase_override is not None
                    else phase["min_steps"]
                )
                phase_steps = 0
                passed_phase = False

                while phase_steps < phase_max:
                    chunk = min(eval_interval, phase_max - phase_steps)
                    model.learn(total_timesteps=chunk, reset_num_timesteps=False, progress_bar=False)
                    phase_steps += chunk
                    total_steps_trained += chunk

                    metrics, _ = evaluate_policy_on_stage(
                        eval_env,
                        predict_fn=lambda o: model.predict(o, deterministic=True)[0],
                        stage_id=stage_id,
                        seeds=val_seeds,
                    )
                    gate_res = curriculum.check_gate(stage_id, phase["gate"], metrics)

                    # Also check calm straight-track retention before advancing past S2b
                    retention_ok = True
                    if stage_id == "S2b_straight_wind":
                        s2a_phase = next(p for p in phases if p["stage_id"] == "S2a_straight_calm")
                        calm_ret_metrics, _ = evaluate_policy_on_stage(
                            eval_env,
                            predict_fn=lambda o: model.predict(o, deterministic=True)[0],
                            stage_id="S2a_straight_calm",
                            seeds=val_seeds,
                        )
                        calm_gate = curriculum.check_gate("S2a_straight_calm", s2a_phase["gate"], calm_ret_metrics)
                        retention_ok = calm_gate.passed

                    row = {
                        "total_steps": total_steps_trained,
                        "phase_idx": idx,
                        "stage_id": stage_id,
                        "phase_steps": phase_steps,
                        "survival_rate": metrics.survival_rate,
                        "mean_return": metrics.mean_return,
                        "mean_roll_rmse_deg": metrics.mean_roll_rmse_deg,
                        "mean_pitch_rmse_deg": metrics.mean_pitch_rmse_deg,
                        "mean_ct_rms_m": metrics.mean_ct_rms_m,
                        "mean_trk_rms_deg": metrics.mean_trk_rms_deg,
                        "mean_alt_rms_m": metrics.mean_alt_rms_m,
                        "mean_ias_rms_mps": metrics.mean_ias_rms_mps,
                        "route_completion_rate": metrics.route_completion_rate,
                        "gate_passed": bool(gate_res.passed and retention_ok),
                        "gate_reasons": gate_res.reasons,
                        "gusts_unlocked": curriculum.gusts_unlocked(),
                    }
                    history.append(row)
                    print(
                        f"[{mode} seed={seed}] step={total_steps_trained} stage={stage_id} "
                        f"surv={metrics.survival_rate:.2f} ret={metrics.mean_return:.1f} "
                        f"ct={metrics.mean_ct_rms_m:.1f}m alt={metrics.mean_alt_rms_m:.1f}m "
                        f"roll={metrics.mean_roll_rmse_deg:.1f}deg gate={row['gate_passed']}",
                        flush=True,
                    )
                    _save_checkpoint(model, ckpt_dir, f"step_{total_steps_trained:07d}_{stage_id}")
                    _record_snapshot(model, f"step_{total_steps_trained:07d}_{stage_id}", stage_id)

                    if phase_steps >= phase_min and gate_res.passed and retention_ok:
                        passed_phase = True
                        gate_log.append(
                            {
                                "stage_id": stage_id,
                                "status": "passed",
                                "total_steps": total_steps_trained,
                                "phase_steps": phase_steps,
                                "metrics": gate_res.metrics,
                            }
                        )
                        break

                if not passed_phase:
                    gate_log.append(
                        {
                            "stage_id": stage_id,
                            "status": "budget_reached_not_passed",
                            "total_steps": total_steps_trained,
                            "phase_steps": phase_steps,
                            "last_metrics": history[-1] if history else {},
                        }
                    )

                prior_stages.append(stage_id)
        finally:
            vec_env.close()

    elif mode == "direct_mix":
        all_stages = [str(p["stage_id"]) for p in phases]
        uniform_mix = {st: 1.0 / len(all_stages) for st in all_stages}
        total_budget = (
            max_steps_per_phase_override * len(phases)
            if max_steps_per_phase_override is not None
            else sum(int(p["max_steps"]) for p in phases)
        )
        base_vec = build_vec_env(
            cfg,
            stage_id=all_stages[0],
            stage_mix=uniform_mix,
            seed=seed,
            n_envs=n_envs,
        )
        vec_env = VecNormalize(
            base_vec,
            norm_obs=False,
            norm_reward=bool(cfg.get("norm_reward", True)),
            clip_reward=float(cfg.get("clip_reward", 10.0)),
            gamma=float(cfg["ppo_params"].get("gamma", 0.99)),
        )
        try:
            if resume_checkpoint is not None:
                model = PPO.load(str(resume_checkpoint), env=vec_env, device=str(cfg.get("device", "cpu")))
            else:
                model = build_ppo_model(cfg, vec_env, seed=seed, tb_log_dir=tb_dir)
            _save_checkpoint(model, ckpt_dir, "step_000000_init")
            _record_snapshot(model, "step_000000_init", "direct_mix")

            while total_steps_trained < total_budget:
                chunk = min(eval_interval, total_budget - total_steps_trained)
                model.learn(total_timesteps=chunk, reset_num_timesteps=False, progress_bar=False)
                total_steps_trained += chunk

                probe_metrics: dict[str, Any] = {}
                for probe in ("S2b_straight_wind", "S7_waypoints"):
                    m, _ = evaluate_policy_on_stage(
                        eval_env,
                        predict_fn=lambda o: model.predict(o, deterministic=True)[0],
                        stage_id=probe,
                        seeds=val_seeds,
                    )
                    probe_metrics[probe] = {
                        "survival_rate": m.survival_rate,
                        "mean_return": m.mean_return,
                        "mean_ct_rms_m": m.mean_ct_rms_m,
                        "mean_alt_rms_m": m.mean_alt_rms_m,
                    }
                history.append(
                    {
                        "total_steps": total_steps_trained,
                        "stage_id": "direct_mix",
                        "probes": probe_metrics,
                    }
                )
                print(
                    f"[direct_mix seed={seed}] step={total_steps_trained} "
                    f"S2b_surv={probe_metrics['S2b_straight_wind']['survival_rate']:.2f} "
                    f"S2b_ct={probe_metrics['S2b_straight_wind']['mean_ct_rms_m']:.1f}m "
                    f"S7_surv={probe_metrics['S7_waypoints']['survival_rate']:.2f}",
                    flush=True,
                )
                _save_checkpoint(model, ckpt_dir, f"step_{total_steps_trained:07d}_direct_mix")
                _record_snapshot(model, f"step_{total_steps_trained:07d}_direct_mix", "direct_mix")
        finally:
            vec_env.close()
    else:
        raise ValueError(f"Unsupported training mode: {mode}")

    assert model is not None
    final_zip = _save_checkpoint(model, out_dir, "final_model")
    actor = extract_deterministic_actor(model)
    import torch

    actor_pt = out_dir / "final_actor.pt"
    torch.save(actor.state_dict(), actor_pt)

    # Run validation sweep across all 8 stages for final skill-retention profile
    final_val: dict[str, Any] = {}
    if eval_final:
        for phase in phases:
            st = str(phase["stage_id"])
            m, _ = evaluate_policy_on_stage(
                eval_env,
                predict_fn=actor.predict_action,
                stage_id=st,
                seeds=val_seeds,
            )
            final_val[st] = {k: v for k, v in m.to_dict().items() if k != "episodes"}

    elapsed_s = time.perf_counter() - t_start
    manifest = {
        "schema_version": "1.0.0",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _get_git_commit(),
        "mode": mode,
        "seed": seed,
        "n_envs": n_envs,
        "total_steps_trained": total_steps_trained,
        "wall_time_s": float(elapsed_s),
        "gusts_unlocked": curriculum.gusts_unlocked(),
        "passed_stages": sorted(curriculum.passed_stages),
        "final_model_zip": str(final_zip),
        "final_actor_pt": str(actor_pt),
        "config": cfg,
        "gate_log": gate_log,
        "history": history,
        "snapshots": snapshots,
        "final_validation": final_val,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
