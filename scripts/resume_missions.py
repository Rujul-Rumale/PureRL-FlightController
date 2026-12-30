"""Continue the coordinate mission curriculum from a portable PPO checkpoint."""
import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", type=Path, default=Path("models/mission_v3/selected.zip"))
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=393216, help="Additional PPO transitions")
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--eval-workers", type=int, default=3)
    parser.add_argument("--legacy-curriculum", action="store_true",
                        help="Use the curriculum from the published S7 checkpoint evaluation")
    args = parser.parse_args()
    for path in (args.resume, *(args.resume.with_suffix(suffix) for suffix in
                               (".training.json", ".vecnormalize.pkl", ".rng.pkl"))):
        if not path.is_file():
            parser.error(f"Missing checkpoint file {path}")
    if args.run_dir.exists():
        parser.error("Choose a new run directory")
    if not 1 <= args.n_envs <= 8 or args.eval_workers < 1:
        parser.error("Use 1 to 8 training environments and at least one evaluation worker")
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(variable, "1")
    import torch
    from src.rl.trainer import run_training

    torch.set_num_threads(1)
    cfg = json.loads(Path("models/mission_v3/resume_config.json").read_text(encoding="utf-8"))
    if not args.legacy_curriculum:
        cfg["stages_config"] = "configs/environment/coordinate_curriculum.json"
    state = json.loads(args.resume.with_suffix(".training.json").read_text(encoding="utf-8"))
    rollout = cfg["ppo_params"]["n_steps"] * args.n_envs
    if args.steps <= 0 or args.steps % rollout or cfg["checkpoint_interval_steps"] % rollout:
        parser.error(f"Steps and checkpoint interval must be multiples of {rollout}. Use 1, 2, 4 or 8 environments.")
    start = state["actual_steps"]
    cfg.update(n_envs=args.n_envs, eval_workers=args.eval_workers,
               campaign=dict(start=start, target=start + args.steps, ramp_steps=1600000,
                             adapt=True, branch="A", restart_budget=True))
    cfg["phases"][-1]["max_steps"] = state["phase_steps"] + args.steps
    run_training(cfg, args.run_dir, resume_checkpoint=args.resume,
                 record_snapshots=False, eval_final=False)


if __name__ == "__main__":
    main()
