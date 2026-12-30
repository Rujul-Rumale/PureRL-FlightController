"""Evaluate and render all archived local waypoint maps with their original PPO model."""
import argparse
from concurrent.futures import as_completed
import gzip
import json
from pathlib import Path
from zipfile import ZipFile

from scripts.build_coordinate_3d_report import make_case, render_section
from src.envs.tasks import S7_WP_PATTERNS
from src.rl.parallel_eval import make_eval_pool


def fly(pattern, seed, cfg, checkpoint):
    import torch
    from stable_baselines3 import PPO
    from src.envs import FixedWingEnv
    from src.rl.curriculum import evaluate_policy_on_stage
    from src.rl.policies import extract_deterministic_actor

    torch.set_num_threads(1)
    env = FixedWingEnv(**{key + "_path": cfg[key] for key in
                         ("aircraft_config", "sensor_config", "stages_config", "reward_config")})
    try:
        model = extract_deterministic_actor(PPO.load(checkpoint, device="cpu"))
        metrics, tracks = evaluate_policy_on_stage(env, model.predict_action, "S7_waypoints", [seed],
            record_trajectory=True, reset_options={"wp_pattern": pattern}, trajectory_stride=25)
        track = tracks[0]
        track["reference_ne_alt"] = [[p.north_m, p.east_m, p.alt_m] for p in env._tasks._curve_pts]
        if len(track["reference_ne_alt"]) < 2:
            raise ValueError(f"Missing waypoint reference for {pattern}")
        return dict(episode=dict(metrics.episodes[0], mission_family=pattern), trajectory=track)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    out = args.out.resolve()
    source = out / "legacy_recordings"
    source.mkdir(parents=True, exist_ok=True)
    earlier = Path("experiments/ppo_curriculum_s44_v3")
    cfg = json.loads((earlier / "manifest.json").read_text())["config"]
    model = earlier / "final_model.zip"
    with ZipFile(model) as archive:
        steps = json.loads(archive.read("data"))["num_timesteps"]
    paths = []
    with make_eval_pool(args.workers) as pool:
        jobs = {}
        for pattern in S7_WP_PATTERNS:
            for seed in (2001, 2002):
                path = source / f"{pattern}_{seed}.json.gz"
                paths.append(path)
                if not path.exists():
                    jobs[pool.submit(fly, pattern, seed, cfg, str(model))] = path
        for job in as_completed(jobs):
            path = jobs[job]
            data = job.result()
            with gzip.open(path.with_suffix(".tmp"), "wt", encoding="utf-8") as stream:
                json.dump(data, stream)
            path.with_suffix(".tmp").replace(path)
            print(path.name, data["episode"]["violations"], flush=True)
    cases = []
    for path in paths:
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            data = json.load(stream)
        case = make_case(data["episode"], data["trajectory"], "S7", "Archived 30-input policy", steps, path)
        case["title"] = "Legacy S7  " + data["episode"]["mission_family"].replace("_", " ").title()
        cases.append(case)
    render_section(out, "legacy_waypoint_maps", cases, args.workers, 5)


if __name__ == "__main__":
    main()
