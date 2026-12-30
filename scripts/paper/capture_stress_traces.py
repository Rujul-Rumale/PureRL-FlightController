"""Capture comprehensive multi-channel gust, crosswind, and symmetric OEI traces.

Runs strictly in isolation using PaperWorkerPool (spawn + 1-thread BLAS/PyTorch
pinning), writing deterministic outputs to:
experiments/runs/rev8_paper_benchmarks/stress_traces_full.json
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

from scripts.paper._worker_pool import PaperWorkerPool, REPO_ROOT, pin_single_thread_env

pin_single_thread_env()

import numpy as np  # noqa: E402

OUT_JSON = REPO_ROOT / "experiments" / "runs" / "rev8_paper_benchmarks" / "stress_traces_full.json"
S81_DIR = REPO_ROOT / "experiments" / "runs" / "rev8_altitude_s81"
AGILE_FACULTY_ZIP = REPO_ROOT / "experiments" / "runs" / "rev8_agile_faculty" / "final_model.zip"
CKPT_LATEST = S81_DIR / "checkpoints" / "rollout_0003096576.zip"
CKPT_BEST_S8 = S81_DIR / "checkpoints" / "rollout_0002899968.zip"

_WORKER_MODEL_CACHE: dict[str, Any] = {}


def _get_actor(ckpt_path: str):
    if ckpt_path not in _WORKER_MODEL_CACHE:
        from stable_baselines3 import PPO
        from src.rl.policies import extract_deterministic_actor

        model = PPO.load(ckpt_path, device="cpu")
        _WORKER_MODEL_CACHE[ckpt_path] = extract_deterministic_actor(model)
    return _WORKER_MODEL_CACHE[ckpt_path]


@dataclass(frozen=True)
class TraceTask:
    suite: str
    controller: str
    family: str
    case_tag: str
    seed: int
    expected_s: float
    wind_profile: dict[str, Any] | None = None
    oei_fault: dict[str, Any] | None = None
    record_trace: bool = False
    sample_stride: int = 5

    @property
    def sort_key(self) -> tuple[Any, ...]:
        return (self.suite, self.case_tag, self.family, self.controller, self.seed)


def _run_trace_worker(task: TraceTask) -> dict[str, Any]:
    from scripts.paper.pid_rev8 import REV8CascadedPID
    from src.envs import FixedWingEnv
    from src.envs.wind import GustPulse, WindField
    from src.sim.types import WindVector

    env = FixedWingEnv(
        aircraft_config_path=REPO_ROOT / "configs" / "aircraft" / "rev8_22.json",
        sensor_config_path=REPO_ROOT / "configs" / "sensors" / "cots_esp32s3_suite.json",
        stages_config_path=REPO_ROOT / "configs" / "environment" / "rev8_altitude.json",
        reward_config_path=REPO_ROOT / "configs" / "reward" / "rev8_altitude.json",
        stage_id="S7_waypoints",
    )
    try:
        opts = {"stage_id": "S7_waypoints", "mission": {"families": [task.family], "held_out": True}}
        obs, info = env.reset(seed=task.seed, options=opts)

        if task.wind_profile is not None:
            wp = task.wind_profile
            az_s = math.radians(float(wp.get("steady_az_deg", 90.0)))
            spd_s = float(wp.get("steady_mps", 0.0))
            steady = WindVector(spd_s * math.cos(az_s), spd_s * math.sin(az_s), 0.0)
            pulses = []
            for p in wp.get("pulses", []):
                az_g = math.radians(float(p.get("az_deg", 90.0)))
                amp_h = float(p["horiz_mps"])
                pulses.append(
                    GustPulse(
                        onset_s=float(p["onset_s"]),
                        duration_s=float(p["duration_s"]),
                        north_mps=amp_h * math.cos(az_g),
                        east_mps=amp_h * math.sin(az_g),
                        down_mps=float(p.get("down_mps", 0.0)),
                    )
                )
            env._wind_field = WindField(steady=steady, gusts=tuple(pulses))

        actor = None
        pid = None
        if task.controller == "PPO_s81_latest":
            actor = _get_actor(str(CKPT_LATEST))
        elif task.controller == "PPO_s81_best":
            actor = _get_actor(str(CKPT_BEST_S8))
        elif task.controller == "PPO_agile_faculty":
            actor = _get_actor(str(AGILE_FACULTY_ZIP))
        elif task.controller == "PID_L1":
            pid = REV8CascadedPID(use_differential_assist=False)
            pid.reset(info)
        elif task.controller == "PID_L1_diff":
            pid = REV8CascadedPID(use_differential_assist=True, diff_gain=0.25)
            pid.reset(info)
        else:
            raise ValueError(f"Unknown controller: {task.controller}")

        fdm = env._adapter._require_fdm()
        fault_injected = False
        fault_cleared = False
        lh = 1.0
        rh = 1.0

        roll_sq, ct_sq, alt_sq, ias_sq, vs_sq, beta_sq = [], [], [], [], [], []
        max_ct_m = 0.0
        max_alt_err_m = 0.0
        max_ias_err_mps = 0.0
        min_ias_mps = 999.0
        max_ias_mps = 0.0
        max_bank_deg = 0.0
        max_beta_deg = 0.0
        violations: list[str] = []
        route_completed = False
        trace_pts: list[dict[str, Any]] = []
        steps = 0
        done = False

        while not done:
            sim_t = steps * env._adapter.dt_ctrl_s
            if task.oei_fault is not None:
                t_on = float(task.oei_fault["onset_s"])
                t_off = task.oei_fault.get("clear_s")
                prop_name = "fcs/left-health" if task.oei_fault["side"] == "left" else "fcs/right-health"
                if (not fault_injected) and sim_t >= t_on:
                    fdm[prop_name] = float(task.oei_fault.get("health", 0.0))
                    fault_injected = True
                    if task.oei_fault["side"] == "left":
                        lh = float(task.oei_fault.get("health", 0.0))
                    else:
                        rh = float(task.oei_fault.get("health", 0.0))
                if t_off is not None and fault_injected and (not fault_cleared) and sim_t >= float(t_off):
                    fdm[prop_name] = 1.0
                    fault_cleared = True
                    lh = 1.0
                    rh = 1.0

            if actor is not None:
                action = actor.predict_action(obs)
            else:
                action = pid.compute_action_from_obs(obs, env._last_meas)

            obs, _reward, terminated, truncated, info = env.step(action)
            steps += 1
            st = info["sim_state"]
            ref = info["ref"]
            nav = info.get("navigation", {})

            ct = float(info["cross_track_err_m"])
            alt_e = float(ref.alt_sl_ref_m - st.altitude_sl_m) if ref.alt_active else 0.0
            ias_e = float(ref.ias_ref_mps - st.ias_mps)
            vs_e = float((ref.climb_ref_mps if ref.alt_active else 0.0) - (-st.vd_mps))
            r_err = math.degrees((ref.roll_ref_rad - st.roll_rad + math.pi) % math.tau - math.pi) if ref.att_active else math.degrees(st.roll_rad)
            beta_deg = math.degrees(st.beta_rad)
            roll_deg = math.degrees(st.roll_rad)

            roll_sq.append(r_err * r_err)
            ct_sq.append(ct * ct)
            alt_sq.append(alt_e * alt_e)
            ias_sq.append(ias_e * ias_e)
            vs_sq.append(vs_e * vs_e)
            beta_sq.append(beta_deg * beta_deg)

            max_ct_m = max(max_ct_m, abs(ct))
            max_alt_err_m = max(max_alt_err_m, abs(alt_e))
            max_ias_err_mps = max(max_ias_err_mps, abs(ias_e))
            min_ias_mps = min(min_ias_mps, float(st.ias_mps))
            max_ias_mps = max(max_ias_mps, float(st.ias_mps))
            max_bank_deg = max(max_bank_deg, abs(roll_deg))
            max_beta_deg = max(max_beta_deg, abs(beta_deg))

            if info["envelope_violations"]:
                violations = list(info["envelope_violations"])
            route_completed = bool(info.get("route_completed", False))

            if task.record_trace and (steps % task.sample_stride == 0 or steps == 1 or terminated or truncated):
                tail_deg = nav.get("tail_deg", [0.0, 0.0])
                motors = nav.get("motors", [0.0, 0.0])
                wv = env._wind_field.at_time(st.sim_time_s) if env._wind_field is not None else WindVector(0.0, 0.0, 0.0)
                trace_pts.append(
                    {
                        "t": round(st.sim_time_s, 2),
                        "n": round(st.north_m, 2),
                        "e": round(st.east_m, 2),
                        "alt_m": round(st.altitude_sl_m, 3),
                        "alt_ref_m": round(ref.alt_sl_ref_m, 3),
                        "alt_err_m": round(st.altitude_sl_m - ref.alt_sl_ref_m, 3),
                        "ct_m": round(ct, 3),
                        "trk_err_deg": round(math.degrees(float(info["track_err_rad"])), 3),
                        "roll_deg": round(roll_deg, 3),
                        "pitch_deg": round(math.degrees(st.pitch_rad), 3),
                        "yaw_deg": round(math.degrees(st.yaw_rad), 2),
                        "beta_deg": round(beta_deg, 3),
                        "r_deg_s": round(math.degrees(st.r_rad_s), 3),
                        "ias_mps": round(st.ias_mps, 3),
                        "ias_ref_mps": round(ref.ias_ref_mps, 3),
                        "climb_mps": round(-st.vd_mps, 3),
                        "climb_ref_mps": round(ref.climb_ref_mps, 3),
                        "tail_r_deg": round(float(tail_deg[0]), 2),
                        "tail_l_deg": round(float(tail_deg[1]), 2),
                        "aileron": round(float(action[0]), 3),
                        "throttle": round(float(0.5 * (action[3] + 1.0)), 3),
                        "differential": round(float(action[4]), 3),
                        "left_motor": round(float(motors[0]), 3),
                        "right_motor": round(float(motors[1]), 3),
                        "left_health": lh,
                        "right_health": rh,
                        "w_n": round(float(wv.north_mps), 3),
                        "w_e": round(float(wv.east_mps), 3),
                        "w_d": round(float(wv.down_mps), 3),
                    }
                )
            done = bool(terminated or truncated)

        return {
            "suite": task.suite,
            "case_tag": task.case_tag,
            "family": task.family,
            "controller": task.controller,
            "seed": task.seed,
            "steps": steps,
            "duration_s": round(steps * env._adapter.dt_ctrl_s, 2),
            "survived": len(violations) == 0,
            "route_completed": bool(route_completed and len(violations) == 0),
            "violations": violations,
            "ct_rms_m": round(float(np.sqrt(np.mean(ct_sq))), 4),
            "ct_max_m": round(max_ct_m, 3),
            "alt_rms_m": round(float(np.sqrt(np.mean(alt_sq))), 4),
            "alt_max_m": round(max_alt_err_m, 3),
            "ias_rms_mps": round(float(np.sqrt(np.mean(ias_sq))), 4),
            "ias_max_err_mps": round(max_ias_err_mps, 3),
            "min_ias_mps": round(min_ias_mps, 3),
            "max_ias_mps": round(max_ias_mps, 3),
            "vs_rms_mps": round(float(np.sqrt(np.mean(vs_sq))), 4),
            "roll_rmse_deg": round(float(np.sqrt(np.mean(roll_sq))), 4),
            "max_bank_deg": round(max_bank_deg, 2),
            "beta_rms_deg": round(float(np.sqrt(np.mean(beta_sq))), 4),
            "max_beta_deg": round(max_beta_deg, 2),
            "trace": trace_pts if task.record_trace else None,
        }
    finally:
        env.close()


def _agg(records: list[dict[str, Any]], keys: tuple[str, ...]) -> list[dict[str, Any]]:
    buckets: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for r in records:
        k = tuple(r[f] for f in keys)
        buckets.setdefault(k, []).append(r)
    out = []
    for k, items in sorted(buckets.items()):
        row = {f: v for f, v in zip(keys, k)}
        row.update(
            {
                "n": len(items),
                "survival_rate": round(float(np.mean([i["survived"] for i in items])), 4),
                "completion_rate": round(float(np.mean([i["route_completed"] for i in items])), 4),
                "ct_rms_m": round(float(np.mean([i["ct_rms_m"] for i in items])), 3),
                "alt_rms_m": round(float(np.mean([i["alt_rms_m"] for i in items])), 3),
                "ias_rms_mps": round(float(np.mean([i["ias_rms_mps"] for i in items])), 4),
                "min_ias_mps": round(float(np.min([i["min_ias_mps"] for i in items])), 3),
                "max_ias_mps": round(float(np.max([i["max_ias_mps"] for i in items])), 3),
                "beta_rms_deg": round(float(np.mean([i["beta_rms_deg"] for i in items])), 3),
            }
        )
        out.append(row)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()

    tasks: list[TraceTask] = []

    # 1. Steady Crosswind Sweep (0.0 -> 6.0 m/s East, no gusts)
    for spd in (0.0, 1.5, 3.0, 4.5, 6.0):
        wp = {"steady_mps": spd, "steady_az_deg": 90.0, "pulses": []}
        for fam, seed in (("transit", 18700), ("orbit", 18701)):
            for ctrl in ("PPO_s81_latest", "PPO_s81_best", "PID_L1", "PID_L1_diff"):
                tasks.append(
                    TraceTask(
                        suite="crosswind_sweep",
                        controller=ctrl,
                        family=fam,
                        case_tag=f"cw_{spd:.1f}mps",
                        seed=seed,
                        expected_s=400.0,
                        wind_profile=wp,
                        record_trace=(spd == 6.0 and fam == "orbit" and ctrl in ("PPO_s81_latest", "PID_L1")),
                        sample_stride=10,
                    )
                )

    # 2. Expanded sev_6p0 + 4-pulse multi_gust_6p0 across all controllers
    sev_6p0 = {
        "steady_mps": 3.0,
        "steady_az_deg": 90.0,
        "pulses": [
            {"onset_s": 25.0, "duration_s": 5.0, "horiz_mps": 6.0, "az_deg": 90.0, "down_mps": -2.5},
            {"onset_s": 75.0, "duration_s": 5.0, "horiz_mps": 6.0, "az_deg": 225.0, "down_mps": 2.5},
        ],
    }
    multi_gust = {
        "steady_mps": 3.5,
        "steady_az_deg": 90.0,
        "pulses": [
            {"onset_s": 20.0, "duration_s": 4.0, "horiz_mps": 5.0, "az_deg": 90.0, "down_mps": -2.0},
            {"onset_s": 45.0, "duration_s": 4.5, "horiz_mps": 6.0, "az_deg": 180.0, "down_mps": 2.5},
            {"onset_s": 70.0, "duration_s": 5.0, "horiz_mps": 6.0, "az_deg": 270.0, "down_mps": -2.5},
            {"onset_s": 95.0, "duration_s": 4.0, "horiz_mps": 5.5, "az_deg": 0.0, "down_mps": 2.0},
        ],
    }
    for j, fam in enumerate(("transit", "slalom", "orbit", "spiral")):
        seed = 18600 + j
        for ctrl in ("PPO_s81_latest", "PPO_s81_best", "PPO_agile_faculty", "PID_L1", "PID_L1_diff"):
            tasks.append(
                TraceTask(
                    suite="gust_sev6_all_ctrl",
                    controller=ctrl,
                    family=fam,
                    case_tag="sev_6p0",
                    seed=seed,
                    expected_s=450.0,
                    wind_profile=sev_6p0,
                    record_trace=(fam in ("orbit", "slalom") and ctrl in ("PPO_s81_latest", "PPO_s81_best", "PID_L1", "PID_L1_diff")),
                    sample_stride=5,
                )
            )
        for ctrl in ("PPO_s81_latest", "PPO_s81_best", "PID_L1", "PID_L1_diff"):
            tasks.append(
                TraceTask(
                    suite="gust_multi_4pulse",
                    controller=ctrl,
                    family=fam,
                    case_tag="multi_4p",
                    seed=seed,
                    expected_s=450.0,
                    wind_profile=multi_gust,
                    record_trace=(fam in ("orbit", "slalom") and ctrl in ("PPO_s81_latest", "PID_L1")),
                    sample_stride=5,
                )
            )

    # 3. Complete symmetric Left & Right OEI telemetry traces (transient 15s + persistent, transit + orbit)
    oei_cases = [
        ("left_transient_15s", {"side": "left", "onset_s": 40.0, "clear_s": 55.0, "health": 0.0}),
        ("right_transient_15s", {"side": "right", "onset_s": 40.0, "clear_s": 55.0, "health": 0.0}),
        ("left_persistent", {"side": "left", "onset_s": 40.0, "clear_s": None, "health": 0.0}),
        ("right_persistent", {"side": "right", "onset_s": 40.0, "clear_s": None, "health": 0.0}),
    ]
    for o_name, ofault in oei_cases:
        for fam, seed in (("transit", 18800), ("orbit", 18801)):
            for ctrl in ("PPO_s81_latest", "PID_L1", "PID_L1_diff"):
                tasks.append(
                    TraceTask(
                        suite="oei_symmetric",
                        controller=ctrl,
                        family=fam,
                        case_tag=o_name,
                        seed=seed,
                        expected_s=500.0,
                        oei_fault=ofault,
                        record_trace=True,
                        sample_stride=5,
                    )
                )

    tasks.sort(key=lambda t: (-t.expected_s, t.sort_key))

    with PaperWorkerPool(args.workers) as pool:
        records = pool.run(
            tasks,
            _run_trace_worker,
            sort_key=lambda r: (r["suite"], r["case_tag"], r["family"], r["controller"], r["seed"]),
            label="capture_stress_traces",
        )

    episodes = []
    traces = {}
    for rec in records:
        clean = {k: v for k, v in rec.items() if k != "trace"}
        episodes.append(clean)
        if rec["trace"] is not None:
            tkey = f"{rec['suite']}__{rec['case_tag']}__{rec['family']}__{rec['controller']}__s{rec['seed']}"
            traces[tkey] = {"meta": clean, "points": rec["trace"]}

    payload = {
        "schema_version": "1.0.0",
        "total_episodes": len(episodes),
        "summaries": {
            "crosswind_sweep": _agg([e for e in episodes if e["suite"] == "crosswind_sweep"], ("controller", "case_tag")),
            "gust_sev6_all_ctrl": _agg([e for e in episodes if e["suite"] == "gust_sev6_all_ctrl"], ("controller",)),
            "gust_multi_4pulse": _agg([e for e in episodes if e["suite"] == "gust_multi_4pulse"], ("controller",)),
            "oei_symmetric": _agg([e for e in episodes if e["suite"] == "oei_symmetric"], ("controller", "case_tag")),
        },
        "episodes": episodes,
        "traces": traces,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload), encoding="utf-8")
    print(f"Wrote {OUT_JSON} ({OUT_JSON.stat().st_size / 1024:.1f} KB, {len(episodes)} eps, {len(traces)} traces)", flush=True)


if __name__ == "__main__":
    main()
