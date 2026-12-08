"""CLI to run the frozen held-out test suite across PID and trained PPO policies."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.evaluation.suite import run_frozen_suite


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate controllers on frozen test suite")
    parser.add_argument("--suite", default="configs/evaluation/frozen_test_suite.json")
    parser.add_argument("--pid-config", default="configs/evaluation/pid_c172p.json")
    parser.add_argument(
        "--ppo",
        action="append",
        default=[],
        help="Controller spec name=path/to/final_model.zip",
    )
    parser.add_argument("--out", default="experiments/frozen_eval_results.json")
    args = parser.parse_args()

    suite_cfg = json.loads(Path(args.suite).read_text(encoding="utf-8"))
    controllers: list[dict[str, str]] = [
        {"name": "pid_c172p_v1", "kind": "pid", "path": args.pid_config}
    ]
    for spec in args.ppo:
        if "=" not in spec:
            raise ValueError(f"Expected name=path, got {spec}")
        name, path = spec.split("=", 1)
        controllers.append({"name": name, "kind": "ppo_zip", "path": path})

    payload = run_frozen_suite(suite_cfg=suite_cfg, controllers=controllers, out_path=args.out)
    for cname, cdata in payload["controllers"].items():
        agg = cdata["aggregate"]
        print(
            f"{cname}: survival={agg['mean_survival_rate']:.3f} "
            f"mean_ret={agg['mean_return_across_stages']:.1f} "
            f"mean_ct={agg['mean_ct_rms_m_across_track_stages']:.1f}m"
        )


if __name__ == "__main__":
    main()
