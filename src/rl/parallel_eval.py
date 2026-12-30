"""Independent seeded evaluation jobs, retaining the serial evaluator semantics."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace, fields
import multiprocessing
import time
import torch
from stable_baselines3 import PPO
from src.envs import FixedWingEnv
from src.rl.curriculum import evaluate_policy_on_stage
from src.rl.telemetry import write_json
from src.rl.policies import extract_deterministic_actor


def evaluate_seed(checkpoint, cfg, stage, seed, deadline, record):
    if deadline and time.time() >= deadline:
        raise TimeoutError("Evaluation stopped at wall-clock deadline")
    torch.set_num_threads(1)
    env = FixedWingEnv(**{key+"_path": cfg[key] for key in
        ("aircraft_config", "sensor_config", "stages_config", "reward_config")})
    try:
        model = PPO.load(checkpoint, device="cpu")
        stage_options = cfg.get("eval_stage_options", {}).get(stage, {})
        if stage == "S7_waypoints" and not stage_options:
            stage_options = cfg.get("eval_options", {})
        options = stage_options.get(str(seed))
        actor = extract_deterministic_actor(model)
        return evaluate_policy_on_stage(env, actor.predict_action,
            stage, [seed], record_trajectory=record, trajectory_stride=cfg.get('trajectory_stride',50), deadline_unix=deadline,
            reset_options=options)
    finally:
        env.close()


def make_eval_pool(workers):
    return ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"))


def evaluate_parallel(pool, checkpoint, cfg, stage, seeds, deadline, record, heartbeat=None):
    jobs = {pool.submit(evaluate_seed, str(checkpoint), cfg, stage, seed, deadline, record): i
            for i, seed in enumerate(seeds)}
    results = {}
    for future in as_completed(jobs):
        results[jobs[future]] = future.result()
        if heartbeat:
            write_json(heartbeat, {"epoch": time.time(), "phase": "validation", "stage": stage,
                "completed_seeds": len(results), "total_seeds": len(seeds)})
    ordered = [results[i] for i in range(len(seeds))]
    metrics = [item[0] for item in ordered]
    scalar_fields = [f.name for f in fields(metrics[0]) if f.name not in ("stage_id", "num_episodes", "episodes")]
    merged = replace(metrics[0], num_episodes=len(seeds),
        episodes=[episode for m in metrics for episode in m.episodes],
        **{name: sum(getattr(m, name) for m in metrics)/len(metrics) for name in scalar_fields})
    return merged, [trajectory for _, trajectories in ordered for trajectory in trajectories]
