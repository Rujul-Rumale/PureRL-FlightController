"""Validate a coordinate plan or replay it in JSBSim with a 39-input PPO model."""
import argparse
import gzip
import json
from pathlib import Path

from src.envs.coordinates import Route


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=Path("configs/missions/line_orbit.json"))
    parser.add_argument("--model", type=Path, help="Run the simulation after checking the geometry")
    parser.add_argument("--seed", type=int, default=31002)
    parser.add_argument("--stage", default="S7_waypoints", choices=(
        "S2a_straight_calm", "S2b_straight_wind", "S3_level_flight", "S4_combined_refs",
        "S5_coordinated_turns", "S6_geometric_paths", "S7_waypoints"))
    parser.add_argument("--out", type=Path, default=Path("experiments/coordinate_replay.json.gz"))
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text(encoding="utf-8-sig"))
    route = Route(plan)
    print(f"{len(route.legs)} legs   {route.length_m:,.1f} m   {route.duration_s:.1f} s budget")
    if not args.model:
        return

    from src.rl.parallel_eval import evaluate_seed
    cfg = json.loads(Path("configs/training/ppo_missions_v3.json").read_text(encoding="utf-8"))
    cfg["stages_config"] = "configs/environment/coordinate_curriculum.json"
    cfg["eval_stage_options"] = {
        args.stage: {str(args.seed): {"mission": {"plan": plan, "heading_offset_deg": 0}}}}
    metrics, trajectories = evaluate_seed(str(args.model), cfg, args.stage, args.seed, None, True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out, "wt", encoding="utf-8") as stream:
        json.dump({"metrics": metrics.to_dict(), "trajectories": trajectories,
                   "checkpoint": str(args.model.resolve())}, stream)
    print(json.dumps(metrics.episodes[0], indent=2))
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
