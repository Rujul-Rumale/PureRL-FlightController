"""CLI for curriculum / direct-mix PPO training and offline montage rendering."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.reporting.montage import render_training_montage
from src.rl.trainer import run_training


def main() -> None:
    parser = argparse.ArgumentParser(description="Train fixed-wing PPO autopilot")
    parser.add_argument("--config")
    parser.add_argument("--run-dir", default="experiments/ppo_curriculum_s42")
    parser.add_argument("--mode", choices=["curriculum", "direct_mix"], default="curriculum")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--n-envs", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--coordinate-curriculum", action="store_true",
                        help="Use the WGS84 curriculum across all mission stages")
    parser.add_argument("--no-snapshots", action="store_true")
    parser.add_argument("--no-final-eval", action="store_true")
    parser.add_argument("--max-steps-per-phase", type=int, default=None)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--start-phase", type=int, default=0)
    parser.add_argument("--snapshot-stage", default="S6_geometric_paths")
    parser.add_argument("--render-montage", action="store_true")
    args = parser.parse_args()

    default_config = ("configs/training/ppo_missions_v3.json" if args.coordinate_curriculum
                      else "configs/training/ppo_curriculum.json")
    cfg = json.loads(Path(args.config or default_config).read_text(encoding="utf-8"))
    if args.coordinate_curriculum:
        cfg["stages_config"] = "configs/environment/coordinate_curriculum.json"
    if args.device:
        cfg["device"] = args.device
    manifest = run_training(
        cfg=cfg,
        run_dir=args.run_dir,
        mode=args.mode,
        seed_override=args.seed,
        n_envs_override=args.n_envs,
        max_steps_per_phase_override=args.max_steps_per_phase,
        resume_checkpoint=args.resume,
        start_phase_idx=args.start_phase,
        snapshot_stage=args.snapshot_stage,
        record_snapshots=not args.no_snapshots,
        eval_final=not args.no_final_eval,
    )
    print(
        f"Training done: mode={manifest['mode']} seed={manifest['seed']} "
        f"steps={manifest['total_steps_trained']} wall_s={manifest['wall_time_s']:.1f} "
        f"gusts_unlocked={manifest['gusts_unlocked']} passed={manifest['passed_stages']}"
    )

    if args.render_montage and manifest["snapshots"]:
        snap_files = [s["file"] for s in manifest["snapshots"]]
        out_gif = Path(args.run_dir) / "training_montage.gif"
        out_png = Path(args.run_dir) / "training_storyboard.png"
        mres = render_training_montage(
            snapshot_files=snap_files,
            out_gif_path=out_gif,
            out_storyboard_path=out_png,
        )
        print(f"Montage rendered: {mres['gif_path']} and {mres['storyboard_path']}")


if __name__ == "__main__":
    main()
