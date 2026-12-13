"""Evaluate disjoint mission buckets without changing the legacy frozen suite."""
import argparse
import json
from pathlib import Path
from src.envs import FixedWingEnv
from src.evaluation.suite import load_actor_predictor
from src.rl.curriculum import evaluate_policy_on_stage


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--episodes", type=int, default=32)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.episodes < 1 or args.episodes > 1000:
        parser.error("episodes must be in [1, 1000]")
    start = 11001 if args.split == "validation" else 21001
    seeds = list(range(start, start + args.episodes))
    buckets = {
        "ordinary": (["transit", "survey", "slalom", "hold"], [180, 600], 30, 15),
        "unseen_compositions": (["mixed", "spiral"], [180, 600], 30, 15),
        "long": (["mixed", "spiral"], [600, 1800], 30, 15),
        "acquisition": (["transit", "survey", "slalom"], [180, 600], 150, 60),
    }
    predictor = load_actor_predictor(args.model)
    env = FixedWingEnv(stages_config_path="configs/environment/missions_v2.json")
    results = {}
    try:
        for name, (families, duration, offset, heading) in buckets.items():
            metrics, _ = evaluate_policy_on_stage(env, predictor, "S7_waypoints", seeds,
                reset_options={"mission": {"families": families, "duration_buckets_s": [duration],
                    "duration_weights": [1], "cross_track_offset_m": offset, "heading_offset_deg": heading,
                    "sample_sections": False}})
            data = metrics.to_dict()
            hours = sum(ep["duration_s"] for ep in data["episodes"]) / 3600
            data["failures_per_flight_hour"] = sum(not ep["survived"] for ep in data["episodes"]) / max(hours, 1e-9)
            data["timeout_rate"] = sum(ep["timed_out"] for ep in data["episodes"]) / args.episodes
            data["accepted"] = metrics.survival_rate >= .95 and metrics.route_completion_rate >= .9
            results[name] = data
            print(name, data["survival_rate"], data["route_completion_rate"], flush=True)
            out = Path(args.out)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps({"schema": "2.0.0", "split": args.split,
                "model": args.model, "seeds": seeds, "buckets": results}, indent=2))
    finally:
        env.close()


if __name__ == "__main__":
    main()
