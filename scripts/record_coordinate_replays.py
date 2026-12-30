"""Record two deterministic seeds for each coordinate S6 shape."""
import argparse
from concurrent.futures import as_completed
import gzip
import json
from pathlib import Path

from src.rl.parallel_eval import evaluate_seed, make_eval_pool


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default="models/mission_v3/selected.zip")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(Path("models/mission_v3/resume_config.json").read_text())
    cfg["stages_config"] = "configs/environment/coordinate_curriculum.json"
    stage = "S6_geometric_paths"
    families = ("orbit", "racetrack", "figure8", "scurve")
    cases = {61001 + 2 * i + j: family for i, family in enumerate(families) for j in range(2)}
    cfg["eval_stage_options"] = {stage: {
        str(seed): {"mission": {"family": family}} for seed, family in cases.items()}}
    with make_eval_pool(args.workers) as pool:
        jobs = {}
        for seed, family in cases.items():
            file = args.out / f"s6_{family}_{seed}.json.gz"
            if not file.exists():
                future = pool.submit(evaluate_seed, args.model, cfg, stage, seed, None, True)
                jobs[future] = file
        for future in as_completed(jobs):
            metrics, tracks = future.result()
            file = jobs[future]
            tmp = file.with_suffix(".tmp")
            with gzip.open(tmp, "wt", encoding="utf-8") as stream:
                json.dump(dict(episode=metrics.episodes[0], trajectory=tracks[0],
                               checkpoint=args.model), stream)
            tmp.replace(file)
            print(file.name, metrics.episodes[0]["violations"], flush=True)


if __name__ == "__main__":
    main()
