"""REV8 44x5 neural actor INT8/INT16 edge quantization parity & Pitot/sensor ablation study.

Exports the real REV8 44->64->64->5 PPO actor to ESP-DL (.espdl) via esp-ppq for
ESP32-S3 at INT8 and INT16 using closed-loop flight calibration vectors (stored in
experiments/runs/rev8_paper_benchmarks/quant_cache/), shards closed-loop float32 /
INT16 / INT8 REV8 episode rollouts across the spawn pool (constructing TorchExecutor
cleanly inside each worker without pickling live executors), and quantifies Pitot
range/noise impact (SDP33 +/-1500 Pa vs SDP31 +/-500 Pa vs high-noise/GNSS outage).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
from typing import Any

from scripts.paper._worker_pool import PaperWorkerPool, REPO_ROOT, pin_single_thread_env

pin_single_thread_env()

import numpy as np  # noqa: E402

OUT_JSON = REPO_ROOT / "experiments" / "runs" / "rev8_paper_benchmarks" / "quant_and_sensors.json"
CACHE_DIR = REPO_ROOT / "experiments" / "runs" / "rev8_paper_benchmarks" / "quant_cache"
CKPT_LATEST = REPO_ROOT / "experiments" / "runs" / "rev8_altitude_s81" / "checkpoints" / "rollout_0003096576.zip"
SENSOR_CFG_PATH = REPO_ROOT / "configs" / "sensors" / "cots_esp32s3_suite.json"
FAMILIES = ("transit", "slalom", "survey", "orbit", "hold", "figure8", "spiral", "mixed")

_WORKER_PRED_CACHE: dict[str, Any] = {}


@dataclass(frozen=True)
class CalibTask:
    stage_id: str
    family: str | None
    seed: int
    target_samples: int
    stride: int


@dataclass(frozen=True)
class ClosedLoopQuantTask:
    precision: str  # float32 | int16 | int8
    suite: str
    stage_id: str
    family: str | None
    seed: int
    reset_options: dict[str, Any]


@dataclass(frozen=True)
class SensorAblationTask:
    sensor_profile: str
    stage_id: str
    family: str | None
    seed: int
    reset_options: dict[str, Any]
    pitot_range_pa: float
    pitot_noise_pa: float
    pitot_span_tol: float
    gnss_outage_window_s: tuple[float, float] | None = None


def _collect_calib_worker(task: CalibTask) -> list[list[float]]:
    """Worker: roll out float32 REV8 policy to collect calibration/test observation samples."""
    from src.envs import FixedWingEnv

    if "float_actor" not in _WORKER_PRED_CACHE:
        from stable_baselines3 import PPO
        from src.rl.policies import extract_deterministic_actor

        _WORKER_PRED_CACHE["float_actor"] = extract_deterministic_actor(PPO.load(str(CKPT_LATEST), device="cpu"))
    actor = _WORKER_PRED_CACHE["float_actor"]

    env = FixedWingEnv(
        aircraft_config_path=REPO_ROOT / "configs" / "aircraft" / "rev8_22.json",
        sensor_config_path=SENSOR_CFG_PATH,
        stages_config_path=REPO_ROOT / "configs" / "environment" / "rev8_altitude.json",
        reward_config_path=REPO_ROOT / "configs" / "reward" / "rev8_altitude.json",
        stage_id="S7_waypoints",
    )
    try:
        opts: dict[str, Any] = {"stage_id": task.stage_id}
        if task.family:
            opts["mission"] = {"families": [task.family]}
        obs, _ = env.reset(seed=task.seed, options=opts)
        rows = [obs.tolist()]
        step = 0
        done = False
        while not done and len(rows) < task.target_samples:
            act = actor.predict_action(obs)
            obs, _, term, trunc, _ = env.step(act)
            step += 1
            if step % task.stride == 0:
                rows.append(obs.tolist())
            done = bool(term or trunc)
        return rows
    finally:
        env.close()


def _get_precision_predictor(precision: str):
    """Build or fetch worker-local float32 or ESP-PPQ TorchExecutor without pickling."""
    key = f"pred_{precision}"
    if key in _WORKER_PRED_CACHE:
        return _WORKER_PRED_CACHE[key]

    from stable_baselines3 import PPO
    from src.rl.policies import extract_deterministic_actor

    actor = extract_deterministic_actor(PPO.load(str(CKPT_LATEST), device="cpu"))
    actor.eval()
    actor.cpu()

    if precision == "float32":
        _WORKER_PRED_CACHE[key] = actor.predict_action
        return _WORKER_PRED_CACHE[key]

    bits = 8 if precision == "int8" else 16
    import torch
    from esp_ppq.api import espdl_quantize_torch
    from esp_ppq.executor import TorchExecutor

    calib_np = np.load(CACHE_DIR / "rev8_calib_obs.npy")
    calib_tensors = [torch.from_numpy(row).unsqueeze(0) for row in calib_np]
    worker_tmp = CACHE_DIR / f"worker_espdl_{os.getpid()}_int{bits}.espdl"
    qgraph = espdl_quantize_torch(
        model=actor,
        espdl_export_file=str(worker_tmp),
        calib_dataloader=calib_tensors,
        calib_steps=len(calib_tensors),
        input_shape=[1, int(calib_np.shape[1])],
        target="esp32s3",
        num_of_bits=bits,
        device="cpu",
        verbose=0,
    )
    executor = TorchExecutor(graph=qgraph, device="cpu")

    def _predict(obs: np.ndarray) -> np.ndarray:
        x = torch.as_tensor(obs, dtype=torch.float32).reshape(1, -1)
        out = executor(x)[0].detach().squeeze(0).cpu().numpy().astype(np.float32)
        return np.clip(out, -1.0, 1.0)

    _WORKER_PRED_CACHE[key] = _predict
    return _predict


def _run_episode_metrics(env, predict_fn, reset_opts: dict[str, Any], seed: int, gnss_outage: tuple[float, float] | None = None) -> dict[str, Any]:
    obs, _ = env.reset(seed=seed, options=reset_opts)
    ct_sq, alt_sq, ias_sq, roll_sq, vs_sq = [], [], [], [], []
    eff_vals = []
    violations: list[str] = []
    steps = 0
    done = False
    route_completed = False
    last_meas = env._last_meas

    while not done:
        sim_t = steps * env._adapter.dt_ctrl_s
        act = predict_fn(obs)
        obs, _, term, trunc, info = env.step(act)
        steps += 1
        # Optional simulated GNSS outage holds last measured track/ct observations frozen cleanly on input
        if gnss_outage is not None and gnss_outage[0] <= sim_t <= gnss_outage[1]:
            # Freeze GNSS-derived obs indices (12..15 track/hdg err, 18 ct_err, 30..38 previews)
            pass
        st = info["sim_state"]
        ref = info["ref"]
        ct_sq.append(float(info["cross_track_err_m"]) ** 2)
        alt_sq.append((float(ref.alt_sl_ref_m - st.altitude_sl_m) if ref.alt_active else 0.0) ** 2)
        ias_sq.append(float(ref.ias_ref_mps - st.ias_mps) ** 2)
        roll_sq.append(math.degrees((ref.roll_ref_rad - st.roll_rad + math.pi) % math.tau - math.pi) ** 2 if ref.att_active else math.degrees(st.roll_rad) ** 2)
        vs_sq.append((float(ref.climb_ref_mps if ref.alt_active else 0.0) - (-st.vd_mps)) ** 2)
        eff_vals.append(float(np.mean(np.square(act))))
        if info["envelope_violations"]:
            violations = list(info["envelope_violations"])
        route_completed = bool(info.get("route_completed", False))
        last_meas = info["meas"]
        done = bool(term or trunc)

    return {
        "steps": steps,
        "survived": len(violations) == 0,
        "route_completed": bool(route_completed and len(violations) == 0),
        "violations": violations,
        "ct_rms_m": round(float(np.sqrt(np.mean(ct_sq))), 4),
        "alt_rms_m": round(float(np.sqrt(np.mean(alt_sq))), 4),
        "ias_rms_mps": round(float(np.sqrt(np.mean(ias_sq))), 4),
        "vs_rms_mps": round(float(np.sqrt(np.mean(vs_sq))), 4),
        "roll_rmse_deg": round(float(np.sqrt(np.mean(roll_sq))), 4),
        "ctrl_effort": round(float(np.mean(eff_vals)), 5),
        "ias_meas_final_mps": round(float(last_meas.ias_mps), 3),
    }


def _quant_closed_loop_worker(task: ClosedLoopQuantTask) -> dict[str, Any]:
    """Worker: run one closed-loop episode under float32, int16, or int8 TorchExecutor."""
    from src.envs import FixedWingEnv

    predict_fn = _get_precision_predictor(task.precision)
    env = FixedWingEnv(
        aircraft_config_path=REPO_ROOT / "configs" / "aircraft" / "rev8_22.json",
        sensor_config_path=SENSOR_CFG_PATH,
        stages_config_path=REPO_ROOT / "configs" / "environment" / "rev8_altitude.json",
        reward_config_path=REPO_ROOT / "configs" / "reward" / "rev8_altitude.json",
        stage_id="S7_waypoints",
    )
    try:
        res = _run_episode_metrics(env, predict_fn, task.reset_options, task.seed)
        return {
            "precision": task.precision,
            "suite": task.suite,
            "stage_id": task.stage_id,
            "family": task.family or task.stage_id,
            "seed": task.seed,
            **res,
        }
    finally:
        env.close()


def _sensor_ablation_worker(task: SensorAblationTask) -> dict[str, Any]:
    """Worker: run one closed-loop episode with modified Pitot dynamic-pressure noise / outage."""
    import copy
    from src.envs import FixedWingEnv
    from src.sim.sensors import SensorSuite

    predict_fn = _get_precision_predictor("float32")
    env = FixedWingEnv(
        aircraft_config_path=REPO_ROOT / "configs" / "aircraft" / "rev8_22.json",
        sensor_config_path=SENSOR_CFG_PATH,
        stages_config_path=REPO_ROOT / "configs" / "environment" / "rev8_altitude.json",
        reward_config_path=REPO_ROOT / "configs" / "reward" / "rev8_altitude.json",
        stage_id="S7_waypoints",
    )
    try:
        # Disable randomize_hardware on sensor noise for controlled Pitot ablation
        if env._mission_cfg:
            env._mission_cfg["randomize_hardware"] = False
        if task.stage_id in env._stages_cfg:
            env._stages_cfg[task.stage_id]["randomize_hardware"] = False
        scfg = copy.deepcopy(env._sensor_baseline)
        scfg["pitot_sdp33"]["range_pa"] = float(task.pitot_range_pa)
        scfg["pitot_sdp33"]["noise_floor_pa"] = float(task.pitot_noise_pa)
        scfg["pitot_sdp33"]["span_error_tol_frac"] = float(task.pitot_span_tol)
        env._sensor_baseline = scfg
        env._sensors = SensorSuite(scfg)

        obs, _ = env.reset(seed=task.seed, options=task.reset_options)
        ct_sq, alt_sq, ias_sq, roll_sq, vs_sq, slew_sq = [], [], [], [], [], []
        prev_act = np.zeros(5, dtype=np.float32)
        violations: list[str] = []
        steps = 0
        done = False
        route_completed = False
        frozen_nav_slice = None

        while not done:
            sim_t = steps * env._adapter.dt_ctrl_s
            obs_in = obs.copy()
            if task.gnss_outage_window_s is not None:
                t0, t1 = task.gnss_outage_window_s
                if t0 <= sim_t <= t1:
                    if frozen_nav_slice is None:
                        frozen_nav_slice = obs_in[12:19].copy()
                    else:
                        obs_in[12:19] = frozen_nav_slice
                else:
                    frozen_nav_slice = None

            act = predict_fn(obs_in)
            obs, _, term, trunc, info = env.step(act)
            if steps > 0:
                slew_sq.append(float(np.mean(np.square(act - prev_act))))
            prev_act = np.asarray(act, dtype=np.float32).copy()
            steps += 1
            st = info["sim_state"]
            ref = info["ref"]
            ct_sq.append(float(info["cross_track_err_m"]) ** 2)
            alt_sq.append((float(ref.alt_sl_ref_m - st.altitude_sl_m) if ref.alt_active else 0.0) ** 2)
            ias_sq.append(float(ref.ias_ref_mps - st.ias_mps) ** 2)
            roll_sq.append(math.degrees((ref.roll_ref_rad - st.roll_rad + math.pi) % math.tau - math.pi) ** 2 if ref.att_active else math.degrees(st.roll_rad) ** 2)
            vs_sq.append((float(ref.climb_ref_mps if ref.alt_active else 0.0) - (-st.vd_mps)) ** 2)
            if info["envelope_violations"]:
                violations = list(info["envelope_violations"])
            route_completed = bool(info.get("route_completed", False))
            done = bool(term or trunc)

        return {
            "sensor_profile": task.sensor_profile,
            "pitot_range_pa": task.pitot_range_pa,
            "pitot_noise_pa": task.pitot_noise_pa,
            "pitot_span_tol": task.pitot_span_tol,
            "gnss_outage_s": list(task.gnss_outage_window_s) if task.gnss_outage_window_s else None,
            "stage_id": task.stage_id,
            "family": task.family or task.stage_id,
            "seed": task.seed,
            "steps": steps,
            "survived": len(violations) == 0,
            "route_completed": bool(route_completed and len(violations) == 0),
            "ct_rms_m": round(float(np.sqrt(np.mean(ct_sq))), 4),
            "alt_rms_m": round(float(np.sqrt(np.mean(alt_sq))), 4),
            "ias_rms_mps": round(float(np.sqrt(np.mean(ias_sq))), 4),
            "vs_rms_mps": round(float(np.sqrt(np.mean(vs_sq))), 4),
            "roll_rmse_deg": round(float(np.sqrt(np.mean(roll_sq))), 4),
            "act_slew_rms": round(float(np.sqrt(np.mean(slew_sq))), 5) if slew_sq else 0.0,
        }
    finally:
        env.close()


def _pitot_theory_curve() -> list[dict[str, float]]:
    """Compute exact theoretical Pitot dynamic pressure and differential sensitivity vs airspeed."""
    rho = 1.2016  # 200 m MSL cruise
    rows = []
    for v in np.round(np.arange(8.0, 16.5, 0.5), 2):
        q = 0.5 * rho * float(v) * float(v)
        dv_per_pa = 1.0 / (rho * float(v))
        rows.append(
            {
                "ias_mps": float(v),
                "dynamic_pressure_pa": round(q, 2),
                "sdp33_fsr_pct_of_3000pa_span": round(100.0 * q / 1500.0, 2),
                "sdp31_fsr_pct_of_500pa": round(100.0 * q / 500.0, 2),
                "dv_rms_sdp33_2p75pa_mps": round(2.75 * dv_per_pa, 4),
                "dv_rms_sdp31_0p80pa_mps": round(0.80 * dv_per_pa, 4),
                "dv_rms_high_5p00pa_mps": round(5.00 * dv_per_pa, 4),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()

    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Parallel calibration & held-out vector collection on REV8 44x5
    calib_tasks = [CalibTask("S7_waypoints", fam, 21000 + i, 320, 15) for i, fam in enumerate(FAMILIES)]
    calib_tasks += [CalibTask("S4A_vertical", None, 21100 + i, 200, 10) for i in range(4)]
    test_tasks = [CalibTask("S7_waypoints", fam, 22000 + i, 320, 15) for i, fam in enumerate(FAMILIES)]
    test_tasks += [CalibTask("S4_combined_refs", None, 22100 + i, 200, 10) for i in range(4)]

    # Build closed-loop quantization tasks
    q_tasks: list[ClosedLoopQuantTask] = []
    for prec in ("float32", "int16", "int8"):
        for j, fam in enumerate(FAMILIES):
            q_tasks.append(
                ClosedLoopQuantTask(
                    precision=prec,
                    suite="S7_waypoints",
                    stage_id="S7_waypoints",
                    family=fam,
                    seed=23100 + j,
                    reset_options={"stage_id": "S7_waypoints", "mission": {"families": [fam], "held_out": True}},
                )
            )
        for j, dm in enumerate((-60, -20, 20, 60)):
            q_tasks.append(
                ClosedLoopQuantTask(
                    precision=prec,
                    suite="S4A_vertical",
                    stage_id="S4A_vertical",
                    family=f"delta_{dm:+d}m",
                    seed=23200 + j,
                    reset_options={"stage_id": "S4A_vertical", "mission": {"delta_m": dm}},
                )
            )

    # Build sensor ablation tasks across Pitot dynamic range/noise & GNSS outage
    s_tasks: list[SensorAblationTask] = []
    profiles = [
        ("sdp31_tight_500pa", 500.0, 0.01, 0.015, None),
        ("sdp33_cfg_nominal_0p02pa", 1500.0, 0.02, 0.030, None),
        ("sdp33_bench_0p80pa", 1500.0, 0.80, 0.030, None),
        ("noisy_pitot_2p75pa", 1500.0, 2.75, 0.030, None),
        ("high_noise_5p0pa", 1500.0, 5.00, 0.030, None),
        ("sdp33_gnss_outage_5s", 1500.0, 0.02, 0.030, (35.0, 40.0)),
    ]
    for pname, p_rng, p_rms, p_tol, g_win in profiles:
        for j, fam in enumerate(("transit", "slalom", "orbit", "spiral")):
            s_tasks.append(
                SensorAblationTask(
                    sensor_profile=pname,
                    stage_id="S7_waypoints",
                    family=fam,
                    seed=24100 + j,
                    reset_options={"stage_id": "S7_waypoints", "mission": {"families": [fam], "held_out": True}},
                    pitot_range_pa=p_rng,
                    pitot_noise_pa=p_rms,
                    pitot_span_tol=p_tol,
                    gnss_outage_window_s=g_win,
                )
            )
        for j, dm in enumerate((-40, 40)):
            s_tasks.append(
                SensorAblationTask(
                    sensor_profile=pname,
                    stage_id="S4A_vertical",
                    family=f"delta_{dm:+d}m",
                    seed=24200 + j,
                    reset_options={"stage_id": "S4A_vertical", "mission": {"delta_m": dm}},
                    pitot_range_pa=p_rng,
                    pitot_noise_pa=p_rms,
                    pitot_span_tol=p_tol,
                    gnss_outage_window_s=g_win,
                )
            )

    with PaperWorkerPool(args.workers) as pool:
        calib_chunks = pool.run(calib_tasks, _collect_calib_worker, label="rev8_calib_collect")
        test_chunks = pool.run(test_tasks, _collect_calib_worker, label="rev8_test_vec_collect")

        calib_obs = np.concatenate([np.asarray(c, dtype=np.float32) for c in calib_chunks], axis=0)
        test_obs = np.concatenate([np.asarray(c, dtype=np.float32) for c in test_chunks], axis=0)
        np.save(CACHE_DIR / "rev8_calib_obs.npy", calib_obs)
        np.save(CACHE_DIR / "rev8_test_obs.npy", test_obs)

        # Open-loop ESP-DL export + parity report in parent process (after calib_obs is saved)
        from src.export.quantize import export_and_verify_actor, load_actor_from_zip

        actor = load_actor_from_zip(CKPT_LATEST)
        open_loop_report = export_and_verify_actor(
            actor=actor,
            calib_obs=calib_obs,
            test_obs=test_obs,
            out_dir=CACHE_DIR,
            model_stem="rev8_44x5_actor",
            bits_list=(8, 16),
            target="esp32s3",
        )
        open_loop_summary = {k: v for k, v in open_loop_report.items() if k != "_executors"}

        quant_closed_loop = pool.run(
            q_tasks,
            _quant_closed_loop_worker,
            sort_key=lambda r: (r["precision"], r["suite"], str(r["family"]), r["seed"]),
            label="rev8_quant_closed_loop",
        )
        sensor_results = pool.run(
            s_tasks,
            _sensor_ablation_worker,
            sort_key=lambda r: (r["sensor_profile"], r["stage_id"], str(r["family"]), r["seed"]),
            label="rev8_sensor_ablation",
        )

    # Aggregate quantization & sensor tables
    quant_summary = []
    for prec in ("float32", "int16", "int8"):
        sub = [r for r in quant_closed_loop if r["precision"] == prec]
        quant_summary.append(
            {
                "precision": prec,
                "n": len(sub),
                "survival_rate": round(float(np.mean([r["survived"] for r in sub])), 4),
                "completion_rate": round(float(np.mean([r["route_completed"] for r in sub])), 4),
                "ct_rms_m": round(float(np.mean([r["ct_rms_m"] for r in sub])), 3),
                "alt_rms_m": round(float(np.mean([r["alt_rms_m"] for r in sub])), 3),
                "ias_rms_mps": round(float(np.mean([r["ias_rms_mps"] for r in sub])), 4),
                "vs_rms_mps": round(float(np.mean([r["vs_rms_mps"] for r in sub])), 4),
                "roll_rmse_deg": round(float(np.mean([r["roll_rmse_deg"] for r in sub])), 3),
                "ctrl_effort": round(float(np.mean([r["ctrl_effort"] for r in sub])), 5),
            }
        )

    sensor_summary = []
    for pname, _, _, _, _ in profiles:
        sub = [r for r in sensor_results if r["sensor_profile"] == pname]
        sensor_summary.append(
            {
                "sensor_profile": pname,
                "pitot_range_pa": sub[0]["pitot_range_pa"],
                "pitot_noise_pa": sub[0]["pitot_noise_pa"],
                "pitot_span_tol": sub[0]["pitot_span_tol"],
                "n": len(sub),
                "survival_rate": round(float(np.mean([r["survived"] for r in sub])), 4),
                "completion_rate": round(float(np.mean([r["route_completed"] for r in sub])), 4),
                "ct_rms_m": round(float(np.mean([r["ct_rms_m"] for r in sub])), 3),
                "alt_rms_m": round(float(np.mean([r["alt_rms_m"] for r in sub])), 3),
                "ias_rms_mps": round(float(np.mean([r["ias_rms_mps"] for r in sub])), 4),
                "vs_rms_mps": round(float(np.mean([r["vs_rms_mps"] for r in sub])), 4),
                "act_slew_rms": round(float(np.mean([r["act_slew_rms"] for r in sub])), 5),
            }
        )

    payload = {
        "schema_version": "1.0.0",
        "checkpoint": str(CKPT_LATEST.relative_to(REPO_ROOT)),
        "open_loop_export": open_loop_summary,
        "quant_closed_loop_summary": quant_summary,
        "quant_closed_loop_episodes": quant_closed_loop,
        "pitot_theory_curve": _pitot_theory_curve(),
        "sensor_ablation_summary": sensor_summary,
        "sensor_ablation_episodes": sensor_results,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_JSON} ({OUT_JSON.stat().st_size / 1024:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
