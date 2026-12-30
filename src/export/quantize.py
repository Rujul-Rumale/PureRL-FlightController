"""ESP-DL quantization (.espdl INT8/INT16), calibration sampling, and parity checks."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Callable

from esp_ppq.api import espdl_quantize_torch
from esp_ppq.executor import TorchExecutor
import numpy as np
from stable_baselines3 import PPO
import torch

from src.envs import FixedWingEnv
from src.rl.policies import ClippedActorMLP, extract_deterministic_actor
from src.sim import OBS_DIM


def collect_flight_calibration_obs(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    aircraft_config: str = "configs/aircraft/c172p.json",
    sensor_config: str = "configs/sensors/cots_esp32s3_suite.json",
    stages_config: str = "configs/environment/stages.json",
    reward_config: str = "configs/reward/default_reward.json",
    stages: list[str] | None = None,
    seed: int = 1001,
    samples_per_stage: int = 64,
    stride_steps: int = 20,
    num_seeds: int = 3,
) -> np.ndarray:
    """Roll out closed-loop JSBSim episodes across multiple seeds to collect calibration observations."""
    env = FixedWingEnv(
        aircraft_config_path=aircraft_config,
        sensor_config_path=sensor_config,
        stages_config_path=stages_config,
        reward_config_path=reward_config,
    )
    stage_list = stages or [
        "S1_attitude",
        "S2a_straight_calm",
        "S2b_straight_wind",
        "S3_level_flight",
        "S4_combined_refs",
        "S5_coordinated_turns",
        "S6_geometric_paths",
        "S7_waypoints",
    ]
    n_seeds = max(1, int(num_seeds))
    base_quota, rem = divmod(int(samples_per_stage), n_seeds)
    collected: list[np.ndarray] = []
    for s_idx in range(n_seeds):
        quota = base_quota + (1 if s_idx < rem else 0)
        if quota <= 0:
            continue
        for idx, st in enumerate(stage_list):
            obs, _ = env.reset(seed=seed + s_idx + idx, options={"stage_id": st})
            collected.append(obs.copy())
            got = 1
            step = 0
            done = False
            while not done and got < quota:
                action = predict_fn(obs)
                obs, _, terminated, truncated, _ = env.step(action)
                step += 1
                if step % stride_steps == 0:
                    collected.append(obs.copy())
                    got += 1
                done = bool(terminated or truncated)
    return np.stack(collected, axis=0).astype(np.float32)


def make_quantized_predictor(executor: TorchExecutor) -> Callable[[np.ndarray], np.ndarray]:
    """Wrap an ESP-PPQ TorchExecutor as a deterministic numpy policy predictor."""

    def _predict(obs: np.ndarray) -> np.ndarray:
        x = torch.as_tensor(obs, dtype=torch.float32).reshape(1, -1)
        out = executor(x)[0].detach().squeeze(0).cpu().numpy().astype(np.float32)
        return np.clip(out, -1.0, 1.0)

    return _predict


def export_and_verify_actor(
    actor: ClippedActorMLP,
    calib_obs: np.ndarray,
    test_obs: np.ndarray,
    out_dir: str | Path,
    model_stem: str = "autopilot_actor",
    bits_list: tuple[int, ...] = (8, 16),
    target: str = "esp32s3",
) -> dict[str, Any]:
    """Export ClippedActorMLP to .espdl across requested bit widths and measure tensor parity."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    actor.eval()
    actor.cpu()

    calib_tensors = [torch.from_numpy(row).unsqueeze(0) for row in calib_obs]
    test_tensor = torch.from_numpy(test_obs)

    with torch.no_grad():
        float_outputs = actor(test_tensor).cpu().numpy().astype(np.float32)

    param_count = sum(p.numel() for p in actor.parameters())
    variants: dict[str, Any] = {}
    executors: dict[int, TorchExecutor] = {}

    for bits in bits_list:
        espdl_file = out_path / f"{model_stem}_int{bits}.espdl"
        qgraph = espdl_quantize_torch(
            model=actor,
            espdl_export_file=str(espdl_file),
            calib_dataloader=calib_tensors,
            calib_steps=len(calib_tensors),
            input_shape=[1, int(calib_obs.shape[1])],
            target=target,
            num_of_bits=int(bits),
            device="cpu",
            verbose=0,
        )
        executor = TorchExecutor(graph=qgraph, device="cpu")
        executors[int(bits)] = executor

        q_outputs = []
        with torch.no_grad():
            for row in test_obs:
                y_q = executor(torch.from_numpy(row).unsqueeze(0))[0].detach().cpu().numpy()
                q_outputs.append(np.clip(y_q, -1.0, 1.0))
        q_arr = np.concatenate(q_outputs, axis=0).astype(np.float32)
        diff = np.abs(float_outputs - q_arr)

        variants[f"int{bits}"] = {
            "num_bits": int(bits),
            "target": target,
            "espdl_file": str(espdl_file),
            "espdl_bytes": os.path.getsize(espdl_file),
            "param_count": param_count,
            "num_test_vectors": int(test_obs.shape[0]),
            "max_abs_err": float(diff.max()),
            "mean_abs_err": float(diff.mean()),
            "rmse": float(np.sqrt(np.mean(diff**2))),
            "quant_outputs": q_arr,
        }

    # Save committed/reusable test-vector corpus + metadata
    vectors_npz = out_path / f"{model_stem}_test_vectors.npz"
    save_dict: dict[str, Any] = {
        "calib_obs": calib_obs.astype(np.float32),
        "test_obs": test_obs.astype(np.float32),
        "float32_outputs": float_outputs,
    }
    for k, v in variants.items():
        save_dict[f"{k}_outputs"] = v["quant_outputs"]
    np.savez(vectors_npz, **save_dict)

    summary = {
        "model_stem": model_stem,
        "obs_dim": int(calib_obs.shape[1]),
        "schema_version": "2.0.0" if calib_obs.shape[1] == 39 else "1.0.0",
        "param_count": param_count,
        "num_calib_vectors": int(calib_obs.shape[0]),
        "num_test_vectors": int(test_obs.shape[0]),
        "test_vectors_file": str(vectors_npz),
        "variants": {
            k: {kk: vv for kk, vv in val.items() if kk != "quant_outputs"}
            for k, val in variants.items()
        },
        "_executors": executors,
    }
    (out_path / f"{model_stem}_export_report.json").write_text(
        json.dumps(
            {k: v for k, v in summary.items() if k != "_executors"},
            indent=2,
        ),
        encoding="utf-8",
    )
    return summary


def load_actor_from_zip(model_zip_path: str | Path) -> ClippedActorMLP:
    model = PPO.load(str(model_zip_path), device="cpu")
    return extract_deterministic_actor(model)
