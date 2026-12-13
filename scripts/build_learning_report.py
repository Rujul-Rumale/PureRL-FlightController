"""Offline plots and MP4 milestone replays; never runs in the PPO control loop."""
import argparse
import csv
import gzip
import json
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.reporting.flight_video import render
from stable_baselines3 import PPO
from src.envs import FixedWingEnv
from src.rl.curriculum import evaluate_policy_on_stage


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--roots", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--milestones", type=int, default=12)
    parser.add_argument("--skip-replays", action="store_true")
    parser.add_argument("--selected",type=Path,help="Validation recording for the frozen model showcase")
    args = parser.parse_args()
    torch.set_num_threads(1)
    roots = [Path(root) for root in args.roots]
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    if args.selected:
        (out/"selected_validation.txt").write_text(str(args.selected.resolve()))
    else:
        (out/"selected_validation.txt").unlink(missing_ok=True)
    rows, recordings, optimizer, episodes = [], [], [], []
    checkpoints = {}
    for root in roots:
        for path in sorted(root.glob("segment_*/validation_history.jsonl")):
            rows.extend({**json.loads(line), "run": root.name} for line in path.read_text().splitlines() if line)
        for path in sorted(root.glob("segment_*/episodes.jsonl")):
            episodes.extend({**json.loads(line), "run": root.name} for line in path.read_text().splitlines() if line)
        recordings.extend(sorted(root.glob("segment_*/validation_*.json.gz")))
        for path in sorted(root.glob("segment_*/optimizer/progress.csv")):
            with path.open() as stream:
                optimizer.extend(dict(row, run=root.name) for row in csv.DictReader(stream))
        for path in [*root.glob("segment_*/checkpoints/*.training.json"), *root.glob("segment_*/final_model.training.json")]:
            info = json.loads(path.read_text())
            checkpoint = path.with_suffix("").with_suffix(".zip")
            if checkpoint.exists():
                checkpoints[int(info["actual_steps"])] = checkpoint
        for path in sorted(root.glob("segment_*/checkpoints/step_000000_init.zip")):
            # Resumed segments also call their first checkpoint "init".
            if not checkpoints.get(0) and path.parent.parent.name=="segment_000":
                from zipfile import ZipFile
                with ZipFile(path) as archive:
                    count=int(json.loads(archive.read("data"))["num_timesteps"])
                checkpoints.setdefault(count,path)
    if not rows:
        raise ValueError("No validation records found")
    rows.sort(key=lambda row: row.get("epoch", 0))
    optimizer.sort(key=lambda row: float(row.get("time/total_timesteps") or 0))
    (out / "validation_history.json").write_text(json.dumps(rows, indent=2))
    with (out / "training_episodes.jsonl").open("w") as stream:
        for episode in episodes:
            stream.write(json.dumps(episode) + "\n")
    evaluation_episodes = []
    for path in recordings:
        with gzip.open(path, "rt") as stream:
            data = json.load(stream)
        count = int(path.name.split('_')[1].split('.')[0])
        evaluation_episodes.extend({**episode, "actual_steps": count, "run": path.parent.parent.name,
                                   "stage": data["metrics"]["stage_id"]} for episode in data["metrics"]["episodes"])
    for filename, data in (("validation_history.csv", rows), ("optimizer_history.csv", optimizer), ("evaluation_episodes.csv", evaluation_episodes)):
        if data:
            keys = sorted({key for row in data for key in row})
            with (out / filename).open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=keys); writer.writeheader(); writer.writerows(data)
    fig, axes = plt.subplots(4, 2, figsize=(16, 17), constrained_layout=True)
    metrics = ["survival_rate", "route_completion_rate", "mean_return", "mean_ct_rms_m", "mean_alt_rms_m", "mean_ias_rms_mps", "mean_roll_rmse_deg", "mean_trk_rms_deg"]
    for ax, metric in zip(axes.flat, metrics):
        for run, stage in dict.fromkeys((row["run"], row["stage_id"]) for row in rows):
            selected = [r for r in rows if r["run"] == run and r["stage_id"] == stage and (metric != "route_completion_rate" or stage == "S7_waypoints")]
            if selected:
                ax.plot([r["actual_steps"] for r in selected], [r[metric] for r in selected], label=f"{stage} ({run})")
        ax.set(title=metric, xlabel="Cumulative simulator steps"); ax.grid(alpha=.25)
        if ax.lines: ax.legend(fontsize=6)
    fig.savefig(out / "complete_learning_curves.png", dpi=160); plt.close(fig)
    fields = ["train/policy_gradient_loss", "train/value_loss", "train/entropy_loss", "train/approx_kl", "train/clip_fraction", "time/fps"]
    fig, axes = plt.subplots(3, 2, figsize=(14, 12), constrained_layout=True)
    for ax, field in zip(axes.flat, fields):
        selected = [r for r in optimizer if r.get(field) and r.get("time/total_timesteps")]
        ax.plot([float(r["time/total_timesteps"]) for r in selected], [float(r[field]) for r in selected], linewidth=.6)
        ax.set(title=field, xlabel="Cumulative simulator steps"); ax.grid(alpha=.25)
    fig.savefig(out / "ppo_optimizer_curves.png", dpi=160); plt.close(fig)
    if episodes:
        from collections import Counter
        fig, axes = plt.subplots(2, 1, figsize=(14, 10), constrained_layout=True)
        for stage in dict.fromkeys(e["stage"] for e in episodes):
            selected = [e for e in episodes if e["stage"] == stage and "episode" in e]
            axes[0].scatter([e["steps"] for e in selected], [e["episode"]["r"] for e in selected], s=3, alpha=.35, label=stage)
        axes[0].set(title="Every completed training episode", xlabel="Cumulative simulator steps", ylabel="Episode return")
        axes[0].legend(fontsize=8)
        def outcome(e):
            if e["complete"]:
                return "completed"
            if e["timeout"]:
                return "timeout" if e["stage"]=="S7_waypoints" else "survived"
            return "other"
        outcomes = Counter(reason for e in episodes for reason in (e["violations"] or [outcome(e)]))
        axes[1].bar(list(outcomes), list(outcomes.values()))
        axes[1].set(title="Training outcomes across all stages (an episode may have multiple violations)", ylabel="Count")
        fig.savefig(out / "training_episodes_and_failures.png", dpi=160); plt.close(fig)
    print(f"Aggregated {len(rows)} evaluations, {len(optimizer)} optimizer rows, {len(episodes)} training episodes", flush=True)
    if not args.skip_replays:
        cfg = json.loads((roots[-1] / "config.json").read_text())
        env = FixedWingEnv(**{key+"_path": cfg[key] for key in ("aircraft_config", "sensor_config", "stages_config", "reward_config")})
        options = {"mission": {"families": ["slalom"], "duration_buckets_s": [[120, 120]], "duration_weights": [1], "sample_sections": False}}
        if env._v3:
            options={"mission":{"families":["slalom"],"distance_km":[[6,6]],"distance_weights":[1]}}
        env.reset(seed=31001, options={**options, "stage_id": "S7_waypoints"})
        route = env._mission.points[:, :3].tolist()
        comparisons = []
        steps = sorted(checkpoints)
        try:
            for index in np.unique(np.linspace(0, len(steps)-1, min(args.milestones, len(steps)), dtype=int)):
                count = steps[index]
                model = PPO.load(checkpoints[count], device="cpu")
                metrics, trajectories = evaluate_policy_on_stage(env, lambda obs: model.predict(obs, deterministic=True)[0],
                    "S7_waypoints", [31001], record_trajectory=True, reset_options=options, trajectory_stride=10)
                episode = metrics.episodes[0]
                comparisons.append({"trajectory": trajectories[0], "total_steps": count, "route": route,
                    "label": "Same slalom route | seed 31001", "metrics": metrics.to_dict(),
                    "outcome": "KILL: " + ",".join(episode["violations"]) if episode["violations"] else "Completed" if episode["route_completed"] else "Survived / timeout"})
            (out / "fixed_route_replays.json").write_text(json.dumps(comparisons))
        finally:
            env.close()
    render(roots, out, fixed=not args.skip_replays)
    (out / "README.txt").write_text(
        "PPO flight replays at 1080p / 30 fps. Each MP4 has a CSV chapter index.\n"
        "curriculum_progression covers early, middle and late learning in each stage.\n"
        "all_checkpoints shows seed 1001 at each evaluation. The tasks change with the curriculum.\n"
        "fixed_route_learning compares policies on identical seeded conditions when replays are enabled.\n"
        "final_missions shows the selected S7 evaluation at 5x speed when available.\n"
        "The cyan line traces sampled flight positions. Gold dashes mark available target paths.\n"
        "The bottom chart shows validation survival across seeds, or cross-track RMS for the fixed route.\n"
        "Recorded validation seeds are reused. These are not independent test flights.\n")


if __name__ == "__main__":
    main()
