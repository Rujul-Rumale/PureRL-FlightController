"""SB3 PPO training loop with curriculum gating, task mixing, checkpoints, and snapshots."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import time
import random
import pickle
import torch
import numpy as np
import gzip
from typing import Any

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecEnv, VecNormalize
import torch.nn as nn

from src.envs import FixedWingEnv
from src.rl.curriculum import (
    CurriculumManager,
    build_stage_mix,
    evaluate_policy_on_stage,
)
from src.rl.policies import extract_deterministic_actor, initialize_ppo_actor_bias
from src.rl.telemetry import FlightTelemetry, write_json
from src.rl.parallel_eval import make_eval_pool, evaluate_parallel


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
    normalizer = model.get_vec_normalize_env()
    if normalizer is not None:
        normalizer.save(str(path.with_suffix(".vecnormalize.pkl")))
    with path.with_suffix(".rng.pkl").open("wb") as stream:
        pickle.dump({"python": random.getstate(), "numpy": np.random.get_state(),
                     "torch": torch.get_rng_state()}, stream)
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
    deadline = cfg.get("deadline_unix")
    telemetry = FlightTelemetry(out_dir, deadline=deadline) if cfg.get("detailed_logging") else None
    eval_workers = int(cfg.get("eval_workers", 1))
    evaluation_pool = (make_eval_pool(eval_workers)
                       if mode == "curriculum" and (eval_workers > 1 or cfg.get("eval_options"))
                       else None)
    campaign = cfg.get("campaign")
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
        resume_state = {}
        if resume_checkpoint is not None:
            state_path = Path(resume_checkpoint).with_suffix(".training.json")
            if state_path.exists():
                resume_state = json.loads(state_path.read_text())
                if start_phase_idx == 0:
                    start_phase_idx = resume_state["phase_idx"]
                curriculum.passed_stages.update(resume_state["passed_stages"])
        start_idx = max(0, min(len(phases) - 1, int(start_phase_idx)))
        prior_stages: list[str] = [str(phases[i]["stage_id"]) for i in range(start_idx)]
        if start_idx > 0:
            if resume_checkpoint is None:
                raise ValueError("Starting at a later phase requires a checkpoint and recorded gate state")
            state_path = Path(resume_checkpoint).with_suffix(".training.json")
            if not state_path.exists():
                raise ValueError(f"Missing recorded gate state: {state_path}")
            saved_state = json.loads(state_path.read_text())
            curriculum.passed_stages.update(saved_state["passed_stages"])
            if any(stage not in curriculum.passed_stages for stage in prior_stages):
                raise ValueError("Cannot skip curriculum stages without passed gates")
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
        if resume_checkpoint is not None:
            norm_path = Path(resume_checkpoint).with_suffix(".vecnormalize.pkl")
            if norm_path.exists():
                vec_env = VecNormalize.load(str(norm_path), base_vec)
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
                        overrides = {}
                        if "resume_learning_rate" in cfg:
                            overrides["learning_rate"] = float(cfg["resume_learning_rate"])
                        model = PPO.load(str(resume_checkpoint), env=vec_env,
                                         device=str(cfg.get("device", "cpu")), custom_objects=overrides)
                        total_steps_trained = model.num_timesteps
                        rng_path = Path(resume_checkpoint).with_suffix(".rng.pkl")
                        if rng_path.exists():
                            with rng_path.open("rb") as stream:
                                states = pickle.load(stream)
                            random.setstate(states["python"])
                            np.random.set_state(states["numpy"])
                            torch.set_rng_state(states["torch"])
                        if resume_state.get("environment_rng"):
                            base_vec._reset_seeds()
                            for rank, generator_state in enumerate(resume_state["environment_rng"][:n_envs]):
                                base_vec.env_method("restore_generator_state", generator_state, indices=rank)
                        if campaign:
                            for rank, nav in enumerate(resume_state.get("navigation_state", [])[:n_envs]):
                                base_vec.env_method("restore_navigation",nav,indices=rank)
                    else:
                        model = build_ppo_model(cfg, vec_env, seed=seed, tb_log_dir=tb_dir)
                        if cfg.get("initial_policy"):
                            source=PPO.load(cfg["initial_policy"],device="cpu")
                            model.policy.load_state_dict(source.policy.state_dict())
                    if cfg.get("detailed_logging"):
                        model.set_logger(configure(str(out_dir / "optimizer"), ["csv", "tensorboard"]))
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
                restoring = idx == start_idx and idx == resume_state.get("phase_idx",idx)
                phase_steps = int(resume_state.get("phase_steps", 0)) if restoring else 0
                if campaign:
                    if idx != len(phases)-1 or stage_id!="S7_waypoints":
                        raise ValueError("Mission campaigns resume only the waypoint phase")
                    if model.num_timesteps != resume_state["actual_steps"]:
                        raise ValueError("Checkpoint and training sidecar disagree")
                    phase_max = min(phase_max, phase_steps+campaign["target"]-model.num_timesteps)
                elif cfg.get("extend_phase_budget",False):
                    phase_max += phase_steps
                if cfg.get("consecutive_gates"):
                    block=n_envs*cfg["ppo_params"]["n_steps"]
                    phase_max=phase_max//block*block
                    if phase_max<block: raise ValueError("Budget below one PPO rollout")
                streak=resume_state.get("streak",0) if restoring else 0
                best_score=None
                passed_phase = False
                pending = bool(campaign and not campaign.get("restart_budget")
                               and resume_state.get("pending_validation",False))
                def progress_state(waiting=False):
                    data = dict(passed_stages=sorted(curriculum.passed_stages),phase_idx=idx,
                        phase_steps=phase_steps,config=cfg,actual_steps=model.num_timesteps,streak=streak,
                        environment_rng=base_vec.env_method("generator_state"))
                    if campaign:
                        data.update(navigation_state=base_vec.env_method("navigation_state"),
                                    pending_validation=waiting)
                    return data

                while phase_steps < phase_max or pending:
                    if stage_id == "S7_waypoints":
                        ramp = campaign["ramp_steps"] if campaign else max(1,phase_max*.7)
                        base_vec.env_method("set_mission_difficulty", min(1.0, phase_steps / ramp))
                    if not pending:
                        interval = cfg["checkpoint_interval_steps"] if campaign else eval_interval
                        chunk = min(interval, phase_max - phase_steps)
                        before_steps = model.num_timesteps
                        model.learn(total_timesteps=chunk, reset_num_timesteps=False, progress_bar=False, callback=telemetry)
                        actual_steps = model.num_timesteps - before_steps
                        phase_steps += actual_steps
                        total_steps_trained += actual_steps
                        pending = bool(campaign and (phase_steps>=phase_max or
                            (model.num_timesteps-campaign["start"])%eval_interval==0))
                    recovery = _save_checkpoint(model, ckpt_dir, f"rollout_{model.num_timesteps:010d}")
                    write_json(recovery.with_suffix(".training.json"),progress_state(pending))
                    if (deadline and time.time() >= deadline) or (out_dir.parent / "STOP").exists():
                        break
                    if campaign and not pending:
                        continue
                    if cfg.get("detailed_logging"):
                        write_json(out_dir / "heartbeat.json", {"epoch": time.time(), "steps": model.num_timesteps,
                            "stage": stage_id, "phase": "validation"})
                    try:
                        if evaluation_pool:
                            metrics, trajectories = evaluate_parallel(evaluation_pool, recovery, cfg,
                                stage_id, val_seeds, deadline, bool(cfg.get("detailed_logging")),
                                out_dir / "heartbeat.json")
                        else:
                            metrics, trajectories = evaluate_policy_on_stage(
                                eval_env, predict_fn=lambda o: model.predict(o, deterministic=True)[0],
                                stage_id=stage_id, seeds=val_seeds,
                                record_trajectory=bool(cfg.get("detailed_logging")),
                                trajectory_stride=50, deadline_unix=deadline)
                    except TimeoutError:
                        break
                    if cfg.get("detailed_logging"):
                        recording = out_dir / f"validation_{model.num_timesteps:010d}.json.gz"
                        temporary = recording.with_suffix(".gz.tmp")
                        with gzip.open(temporary, "wt", encoding="utf-8") as stream:
                            json.dump({"metrics": metrics.to_dict(), "trajectories": trajectories}, stream)
                        temporary.replace(recording)
                    gate_res = curriculum.check_gate(stage_id, phase["gate"], metrics)
                    if stage_id == "S7_waypoints" and (not campaign or campaign["adapt"]):
                        failures = {}
                        for episode in metrics.episodes:
                            family = episode.get("mission_family")
                            if family:
                                failures.setdefault(family, []).append(not episode["route_completed"])
                        base_vec.env_method("set_mission_failure_weights", {
                            family: 1 + sum(values) / len(values) for family, values in failures.items()})
                    if phase_steps < phase_min:
                        curriculum.passed_stages.discard(stage_id)

                    # Also check calm straight-track retention before advancing past S2b
                    retention_ok = True
                    if stage_id == "S2b_straight_wind":
                        s2a_phase = next(p for p in phases if p["stage_id"] == "S2a_straight_calm")
                        calm_ret_metrics, _ = evaluate_policy_on_stage(
                            eval_env,
                            predict_fn=lambda o: model.predict(o, deterministic=True)[0],
                            stage_id="S2a_straight_calm",
                            seeds=val_seeds,
                            deadline_unix=None,
                        )
                        calm_gate = curriculum.check_gate("S2a_straight_calm", s2a_phase["gate"], calm_ret_metrics)
                        retention_ok = calm_gate.passed
                    if cfg.get("consecutive_gates") and gate_res.passed and phase_steps>=phase_min and evaluation_pool:
                        probes=[s for s in prior_stages if s in ("S1_attitude","S3_level_flight","S4A_vertical","S6_geometric_paths")]
                        for probe in probes:
                            prior,_=evaluate_parallel(evaluation_pool,recovery,cfg,probe,val_seeds,deadline,False)
                            check=curriculum.check_gate(probe,next(p["gate"] for p in phases if p["stage_id"]==probe),prior)
                            if not check.passed:
                                retention_ok=False
                                gate_res.reasons.append("Retention "+probe+" "+str(check.reasons))
                                break
                    streak=streak+1 if gate_res.passed and retention_ok and phase_steps>=phase_min else 0
                    promoted=streak>=cfg.get("consecutive_gates",1)
                    if not promoted:
                        curriculum.passed_stages.discard(stage_id)
                    if cfg.get("consecutive_gates"):
                        score=(promoted,metrics.survival_rate,metrics.route_completion_rate,-len(gate_res.reasons),metrics.mean_return)
                        if best_score is None or score>best_score:
                            best_score=score
                            write_json(out_dir/f"best_{stage_id}.json",dict(checkpoint=str(recovery),score=score,steps=model.num_timesteps))

                    row = {
                        "epoch": time.time(),
                        "actual_steps": model.num_timesteps,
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
                        "gate_passed": promoted,"pass_streak":streak,
                        **{key:float(np.mean([ep[key] for ep in metrics.episodes if key in ep]))
                           for key in ("vs_rms_mps","saturation","destination_m","up_alt_rms_m","down_alt_rms_m")
                           if any(key in ep for ep in metrics.episodes)},
                        "gate_reasons": gate_res.reasons + (["minimum phase steps not reached"] if phase_steps < phase_min else []),
                        "gusts_unlocked": curriculum.gusts_unlocked(),
                    }
                    history.append(row)
                    if cfg.get("detailed_logging"):
                        with (out_dir / "validation_history.jsonl").open("a", encoding="utf-8") as stream:
                            stream.write(json.dumps(row) + "\n")
                        write_json(out_dir / "live_status.json", {**row, "epoch": time.time(),
                            "actual_steps": model.num_timesteps, "passed_stages": sorted(curriculum.passed_stages)})
                    print(
                        f"[{mode} seed={seed}] step={total_steps_trained} stage={stage_id} "
                        f"surv={metrics.survival_rate:.2f} ret={metrics.mean_return:.1f} "
                        f"ct={metrics.mean_ct_rms_m:.1f}m alt={metrics.mean_alt_rms_m:.1f}m "
                        f"roll={metrics.mean_roll_rmse_deg:.1f}deg gate={row['gate_passed']}",
                        flush=True,
                    )
                    checkpoint = _save_checkpoint(model, ckpt_dir, f"step_{total_steps_trained:07d}_{stage_id}")
                    pending = False
                    write_json(checkpoint.with_suffix(".training.json"), {
                        **progress_state(), "transition_counts":base_vec.env_method("transition_counts")})
                    _record_snapshot(model, f"step_{total_steps_trained:07d}_{stage_id}", stage_id)

                    if promoted:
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
                        if not campaign:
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
                    break

                prior_stages.append(stage_id)
            final_environment_rng = base_vec.env_method("generator_state")
            if campaign:
                final_campaign_state = progress_state(pending)
        finally:
            vec_env.close()
            if evaluation_pool:
                evaluation_pool.shutdown(wait=True, cancel_futures=True)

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
                before_steps = model.num_timesteps
                model.learn(total_timesteps=chunk, reset_num_timesteps=False, progress_bar=False)
                total_steps_trained += model.num_timesteps - before_steps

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
    if mode == "curriculum":
        write_json(final_zip.with_suffix(".training.json"), {
            "passed_stages": sorted(curriculum.passed_stages), "phase_idx": idx,
            "phase_steps": phase_steps, "config": cfg, "actual_steps": model.num_timesteps,
            "environment_rng": final_environment_rng,
            **(final_campaign_state if campaign else {}),
        })
    actor = extract_deterministic_actor(model)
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
        "resolved_configs": {key: json.loads(Path(cfg[key]).read_text()) for key in
            ("aircraft_config", "sensor_config", "stages_config", "reward_config")},
        "gate_log": gate_log,
        "history": history,
        "snapshots": snapshots,
        "final_validation": final_val,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    eval_env.close()
    return manifest
