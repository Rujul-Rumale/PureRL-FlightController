"""CLI to export trained PPO actor to INT8/INT16 .espdl and verify closed-loop parity."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import torch

from src.envs import FixedWingEnv
from src.evaluation.suite import _get_git_commit, load_actor_predictor, load_pid_predictor
from src.export.quantize import (
    collect_flight_calibration_obs,
    export_and_verify_actor,
    load_actor_from_zip,
    make_quantized_predictor,
)
from src.rl.curriculum import evaluate_policy_on_stage


def _eval_quant_stage_worker(args: tuple[str, str, int, list[int], dict]) -> tuple[str, dict]:
    """Run closed-loop TorchExecutor evaluation for a single stage in a worker process."""
    import tempfile
    from esp_ppq.api import espdl_quantize_torch
    from esp_ppq.executor import TorchExecutor

    model_zip, npz_path, bits, seeds, args_cfg = args
    actor = load_actor_from_zip(model_zip)
    calib_arr = np.load(npz_path)["calib_obs"]
    calib_tensors = [torch.from_numpy(r).unsqueeze(0) for r in calib_arr]
    with tempfile.TemporaryDirectory() as tmp:
        qgraph = espdl_quantize_torch(
            model=actor,
            espdl_export_file=str(Path(tmp) / f"worker_int{bits}.espdl"),
            calib_dataloader=calib_tensors,
            calib_steps=len(calib_tensors),
            input_shape=[1, actor.net[0].in_features],
            target="esp32s3",
            num_of_bits=bits,
            device="cpu",
            verbose=0,
        )
        ex = TorchExecutor(graph=qgraph, device="cpu")
        pred_fn = make_quantized_predictor(ex)
        env = FixedWingEnv(
            aircraft_config_path=args_cfg["aircraft_config"],
            sensor_config_path=args_cfg["sensor_config"],
            stages_config_path=args_cfg["stages_config"],
            reward_config_path=args_cfg["reward_config"],
        )
        stage_id = args_cfg["stage_id"]
        metrics, _ = evaluate_policy_on_stage(env, pred_fn, stage_id, seeds, record_trajectory=False)
        return stage_id, metrics.to_dict()


def main() -> None:
    parser = argparse.ArgumentParser(description="Export PPO actor to .espdl and verify parity")
    parser.add_argument("--model-zip", required=True)
    parser.add_argument("--out-dir", default="experiments/exported_policy")
    parser.add_argument("--suite", default="configs/evaluation/frozen_test_suite.json")
    parser.add_argument("--pid-config", default="configs/evaluation/pid_c172p.json")
    parser.add_argument("--n-workers", type=int, default=8)
    parser.add_argument("--skip-closed-loop", action="store_true")
    args = parser.parse_args()

    actor = load_actor_from_zip(args.model_zip)
    suite = json.loads(Path(args.suite).read_text())
    env_args = {key: suite[key] for key in ("aircraft_config", "sensor_config", "stages_config", "reward_config")}
    calib_obs = collect_flight_calibration_obs(actor.predict_action, samples_per_stage=48, seed=1001, **env_args)
    test_obs = collect_flight_calibration_obs(actor.predict_action, samples_per_stage=24, seed=10001, **env_args)

    report = export_and_verify_actor(
        actor=actor,
        calib_obs=calib_obs,
        test_obs=test_obs,
        out_dir=args.out_dir,
    )
    for k, v in report["variants"].items():
        print(
            f"Export {k}: bytes={v['espdl_bytes']} max_err={v['max_abs_err']:.5f} "
            f"mean_err={v['mean_abs_err']:.5f} rmse={v['rmse']:.5f}",
            flush=True,
        )

    fixture_dir = Path("tests/fixtures")
    fixture_dir.mkdir(parents=True, exist_ok=True)
    npz_data = np.load(report["test_vectors_file"])
    np.savez(
        fixture_dir / ("policy_test_vectors_v2.npz" if actor.net[0].in_features == 39 else "policy_test_vectors.npz"),
        test_obs=npz_data["test_obs"][:64],
        float32_outputs=npz_data["float32_outputs"][:64],
        int8_outputs=npz_data["int8_outputs"][:64],
        int16_outputs=npz_data["int16_outputs"][:64],
    )

    if args.skip_closed_loop:
        return

    suite_cfg = json.loads(Path(args.suite).read_text(encoding="utf-8"))
    seeds = [int(s) for s in suite_cfg["test_seeds"]]
    stages = [str(st) for st in suite_cfg["stages"]]

    env = FixedWingEnv(
        aircraft_config_path=suite_cfg["aircraft_config"],
        sensor_config_path=suite_cfg["sensor_config"],
        stages_config_path=suite_cfg["stages_config"],
        reward_config_path=suite_cfg["reward_config"],
    )

    controllers_out: dict[str, dict] = {}
    for cname, kind, source, pred_fn in [
        ("pid_c172p_v1", "pid", args.pid_config, load_pid_predictor(args.pid_config, env)),
        ("ppo_float32", "ppo_zip", args.model_zip, load_actor_predictor(args.model_zip)),
    ]:
        stage_map = {}
        for st in stages:
            m, _ = evaluate_policy_on_stage(env, pred_fn, st, seeds, record_trajectory=False)
            stage_map[st] = m.to_dict()
        controllers_out[cname] = {
            "kind": kind,
            "source": str(source),
            "stages": stage_map,
            "aggregate": {
                "mean_survival_rate": float(np.mean([stage_map[s]["survival_rate"] for s in stages])),
                "mean_return_across_stages": float(np.mean([stage_map[s]["mean_return"] for s in stages])),
                "mean_ct_rms_m_across_track_stages": float(
                    np.mean([stage_map[s]["mean_ct_rms_m"] for s in stages if s != "S1_attitude"])
                ),
            },
        }
        print(
            f"Closed-loop {cname}: surv={controllers_out[cname]['aggregate']['mean_survival_rate']:.3f}",
            flush=True,
        )

    for bits, cname in [(16, "ppo_int16_espdl"), (8, "ppo_int8_espdl")]:
        jobs = [
            (
                args.model_zip,
                report["test_vectors_file"],
                bits,
                seeds,
                {
                    "aircraft_config": suite_cfg["aircraft_config"],
                    "sensor_config": suite_cfg["sensor_config"],
                    "stages_config": suite_cfg["stages_config"],
                    "reward_config": suite_cfg["reward_config"],
                    "stage_id": st,
                },
            )
            for st in stages
        ]
        stage_map = {}
        with ProcessPoolExecutor(max_workers=min(args.n_workers, len(stages))) as pool:
            for st_id, st_dict in pool.map(_eval_quant_stage_worker, jobs):
                stage_map[st_id] = st_dict
                print(
                    f"  [{cname}] {st_id}: surv={st_dict['survival_rate']:.2f} ct={st_dict['mean_ct_rms_m']:.1f}m",
                    flush=True,
                )
        controllers_out[cname] = {
            "kind": f"espdl_int{bits}",
            "source": report["variants"][f"int{bits}"]["espdl_file"],
            "stages": stage_map,
            "aggregate": {
                "mean_survival_rate": float(np.mean([stage_map[s]["survival_rate"] for s in stages])),
                "mean_return_across_stages": float(np.mean([stage_map[s]["mean_return"] for s in stages])),
                "mean_ct_rms_m_across_track_stages": float(
                    np.mean([stage_map[s]["mean_ct_rms_m"] for s in stages if s != "S1_attitude"])
                ),
            },
        }
        agg = controllers_out[cname]["aggregate"]
        print(
            f"Closed-loop {cname}: surv={agg['mean_survival_rate']:.3f} "
            f"ret={agg['mean_return_across_stages']:.1f} "
            f"ct={agg['mean_ct_rms_m_across_track_stages']:.1f}m",
            flush=True,
        )

    out_json = Path(args.out_dir) / "quantized_closed_loop.json"
    out_json.write_text(
        json.dumps(
            {
                "suite_version": suite_cfg["suite_version"],
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "git_commit": _get_git_commit(),
                "test_seeds": seeds,
                "stages": stages,
                "controllers": controllers_out,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
