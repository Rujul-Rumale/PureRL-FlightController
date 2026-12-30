"""Parallel REV8 stress-test benchmarks and full 3.10M validation decomposition.

Flattens every independent (suite, controller, airframe, scenario, seed) evaluation
task, orders tasks longest-horizon-first to eliminate tail stragglers across spawned
single-threaded CPU workers, and writes deterministically sorted outputs to:
experiments/runs/rev8_paper_benchmarks/benchmarks.json
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import gzip
import json
import math
from pathlib import Path
from typing import Any

from scripts.paper._worker_pool import PaperWorkerPool, REPO_ROOT, pin_single_thread_env

pin_single_thread_env()

import numpy as np  # noqa: E402

OUT_JSON = REPO_ROOT / "experiments" / "runs" / "rev8_paper_benchmarks" / "benchmarks.json"
S81_DIR = REPO_ROOT / "experiments" / "runs" / "rev8_altitude_s81"
AGILE_FACULTY_ZIP = REPO_ROOT / "experiments" / "runs" / "rev8_agile_faculty" / "final_model.zip"
CKPT_LATEST = S81_DIR / "checkpoints" / "rollout_0003096576.zip"
CKPT_BEST_S8 = S81_DIR / "checkpoints" / "rollout_0002899968.zip"

FAMILIES = ("transit", "slalom", "survey", "orbit", "hold", "figure8", "spiral", "mixed")

_WORKER_MODEL_CACHE: dict[str, Any] = {}


def _get_actor(ckpt_path: str):
    """Lazily load and cache deterministic ClippedActorMLP inside each worker."""
    if ckpt_path not in _WORKER_MODEL_CACHE:
        from stable_baselines3 import PPO
        from src.rl.policies import extract_deterministic_actor

        model = PPO.load(ckpt_path, device="cpu")
        _WORKER_MODEL_CACHE[ckpt_path] = extract_deterministic_actor(model)
    return _WORKER_MODEL_CACHE[ckpt_path]


@dataclass(frozen=True)
class EvalTask:
    suite: str
    controller: str
    airframe: str
    stage_id: str
    seed: int
    expected_s: float
    reset_options: dict[str, Any]
    gust_profile: dict[str, Any] | None = None
    oei_fault: dict[str, Any] | None = None
    step_target_alt: float | None = None
    record_trace: bool = False
    case_tag: str = ""

    @property
    def sort_key(self) -> tuple[Any, ...]:
        return (self.suite, self.controller, self.airframe, self.stage_id, self.case_tag, self.seed)


def _extract_validation_worker(gz_path_str: str) -> dict[str, Any]:
    """Worker: extract mean metrics and reward-component decomposition from validation_*.json.gz."""
    path = Path(gz_path_str)
    with gzip.open(path, "rt", encoding="utf-8") as f:
        data = json.load(f)
    m = data["metrics"]
    eps = m["episodes"]
    tracks = data.get("trajectories", [])
    samples = [p["reward_components"] for tr in tracks for p in tr.get("points", []) if "reward_components" in p]
    comp_keys = sorted(set().union(*(s.keys() for s in samples))) if samples else []
    reward_means = {k: round(float(sum(s.get(k, 0.0) for s in samples) / len(samples)), 6) for k in comp_keys} if samples else {}
    step_num = int(path.name.split("_")[1].split(".")[0])

    return {
        "actual_steps": step_num,
        "stage_id": m["stage_id"],
        "num_episodes": m["num_episodes"],
        "survival_rate": float(m["survival_rate"]),
        "route_completion_rate": float(m["route_completion_rate"]),
        "mean_return": float(m["mean_return"]),
        "mean_roll_rmse_deg": float(m["mean_roll_rmse_deg"]),
        "mean_pitch_rmse_deg": float(m["mean_pitch_rmse_deg"]),
        "mean_ct_rms_m": float(m["mean_ct_rms_m"]),
        "mean_trk_rms_deg": float(m["mean_trk_rms_deg"]),
        "mean_hdg_rms_deg": float(m["mean_hdg_rms_deg"]),
        "mean_alt_rms_m": float(m["mean_alt_rms_m"]),
        "mean_ias_rms_mps": float(m["mean_ias_rms_mps"]),
        "mean_beta_rms_deg": float(m["mean_beta_rms_deg"]),
        "mean_ctrl_effort": float(m["mean_ctrl_effort"]),
        "mean_vs_rms_mps": float(np.mean([e.get("vs_rms_mps", 0.0) for e in eps])),
        "mean_saturation": float(np.mean([e.get("saturation", 0.0) for e in eps])),
        "mean_destination_m": float(np.mean([e.get("destination_m", 0.0) for e in eps])),
        "max_destination_m": float(np.max([e.get("destination_m", 0.0) for e in eps])),
        "mean_up_alt_rms_m": float(np.mean([e["up_alt_rms_m"] for e in eps if e.get("up_alt_rms_m") is not None]))
        if any(e.get("up_alt_rms_m") is not None for e in eps)
        else None,
        "mean_down_alt_rms_m": float(np.mean([e["down_alt_rms_m"] for e in eps if e.get("down_alt_rms_m") is not None]))
        if any(e.get("down_alt_rms_m") is not None for e in eps)
        else None,
        "ct_p95_max_m": float(np.max([e.get("ct_p95_m", e["ct_rms_m"]) for e in eps])),
        "alt_p95_max_m": float(np.max([e.get("alt_p95_m", e["alt_rms_m"]) for e in eps])),
        "reward_means": reward_means,
    }


def _evaluate_task_worker(task: EvalTask) -> dict[str, Any]:
    """Worker: run one closed-loop REV8 JSBSim episode under specified controller/stress."""
    from scripts.paper.pid_rev8 import REV8CascadedPID
    from scripts.rev8_live import compile_plan
    from src.envs import FixedWingEnv
    from src.envs.wind import GustPulse, WindField
    from src.sim.types import WindVector

    env = FixedWingEnv(
        aircraft_config_path=REPO_ROOT / "configs" / "aircraft" / f"{task.airframe}.json",
        sensor_config_path=REPO_ROOT / "configs" / "sensors" / "cots_esp32s3_suite.json",
        stages_config_path=REPO_ROOT / "configs" / "environment" / "rev8_altitude.json",
        reward_config_path=REPO_ROOT / "configs" / "reward" / "rev8_altitude.json",
        stage_id="S7_waypoints",
    )
    try:
        opts = json.loads(json.dumps(task.reset_options))
        if task.step_target_alt is not None:
            # Match scripts/rev8_review.compare step-target track cleanly
            env._stages_cfg["S7_waypoints"].update(wind_mode="calm", max_steady_wind_mps=0.0, randomize_hardware=False)
            route = compile_plan(dict(origin=[10, 76], items=[dict(kind="LINE", n=n, e=0, alt=task.step_target_alt) for n in (440, 660)]))
            opts = {"stage_id": "S7_waypoints", "mission": {"plan": route.spec, "exact_start": True, "heading_offset_deg": 0.0}}

        obs, info = env.reset(seed=task.seed, options=opts)

        if task.gust_profile is not None:
            gp = task.gust_profile
            az_s = math.radians(gp.get("steady_az_deg", 90.0))
            spd_s = float(gp.get("steady_mps", 2.0))
            steady = WindVector(spd_s * math.cos(az_s), spd_s * math.sin(az_s), 0.0)
            pulses = []
            for p in gp.get("pulses", []):
                az_g = math.radians(p.get("az_deg", 90.0))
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

        # Select controller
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
        elif task.controller == "PID_L1_legacy":
            pid = REV8CascadedPID(legacy_altitude_mode=True)
            pid.reset(info)
        else:
            raise ValueError(f"Unknown controller: {task.controller}")

        roll_sq, pitch_sq, ct_sq, trk_sq, hdg_sq, alt_sq, ias_sq, vs_sq, beta_sq = (
            [], [], [], [], [], [], [], [], []
        )
        eff_vals = []
        sat_count = 0
        steps = 0
        total_ret = 0.0
        max_bank_deg = 0.0
        max_ct_m = 0.0
        max_alt_err_m = 0.0
        max_ias_err_mps = 0.0
        violations: list[str] = []
        route_completed = False
        trace_pts: list[dict[str, Any]] = []
        ref_pts = env._mission.points[:, :3].tolist() if (task.record_trace and env._mission is not None) else None
        fdm = env._adapter._require_fdm()
        fault_injected = False
        fault_cleared = False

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
                if t_off is not None and fault_injected and (not fault_cleared) and sim_t >= float(t_off):
                    fdm[prop_name] = 1.0
                    fault_cleared = True

            if actor is not None:
                action = actor.predict_action(obs)
            else:
                action = pid.compute_action_from_obs(obs, env._last_meas)

            obs, reward, terminated, truncated, info = env.step(action)
            total_ret += float(reward)
            steps += 1
            st = info["sim_state"]
            ref = info["ref"]
            nav = info.get("navigation", {})

            r_err = math.degrees((ref.roll_ref_rad - st.roll_rad + math.pi) % math.tau - math.pi) if ref.att_active else math.degrees(st.roll_rad)
            p_err = math.degrees((ref.pitch_ref_rad - st.pitch_rad + math.pi) % math.tau - math.pi) if ref.att_active else math.degrees(st.pitch_rad)
            ct = float(info["cross_track_err_m"])
            trk = math.degrees(float(info["track_err_rad"]))
            hdg = math.degrees(float(info["heading_err_rad"]))
            alt_e = float(ref.alt_sl_ref_m - st.altitude_sl_m) if ref.alt_active else 0.0
            ias_e = float(ref.ias_ref_mps - st.ias_mps)
            vs_e = float((ref.climb_ref_mps if ref.alt_active else 0.0) - (-st.vd_mps))

            roll_sq.append(r_err * r_err)
            pitch_sq.append(p_err * p_err)
            ct_sq.append(ct * ct)
            trk_sq.append(trk * trk)
            hdg_sq.append(hdg * hdg)
            alt_sq.append(alt_e * alt_e)
            ias_sq.append(ias_e * ias_e)
            vs_sq.append(vs_e * vs_e)
            beta_sq.append(math.degrees(st.beta_rad) ** 2)
            eff_vals.append(float(np.mean(np.square(action))))
            max_bank_deg = max(max_bank_deg, abs(math.degrees(st.roll_rad)))
            max_ct_m = max(max_ct_m, abs(ct))
            max_alt_err_m = max(max_alt_err_m, abs(alt_e))
            max_ias_err_mps = max(max_ias_err_mps, abs(ias_e))

            tail_deg = nav.get("tail_deg", [0.0, 0.0])
            if tail_deg and max(abs(float(x)) for x in tail_deg) >= 24.99:
                sat_count += 1
            if info["envelope_violations"]:
                violations = list(info["envelope_violations"])
            route_completed = bool(info.get("route_completed", False))

            if task.record_trace and (steps % 10 == 0 or terminated or truncated):
                motors = nav.get("motors", [0.0, 0.0])
                trace_pts.append(
                    {
                        "t": round(st.sim_time_s, 2),
                        "n": round(st.north_m, 2),
                        "e": round(st.east_m, 2),
                        "alt_m": round(st.altitude_sl_m, 3),
                        "alt_ref_m": round(ref.alt_sl_ref_m, 3),
                        "ct_m": round(ct, 3),
                        "roll_deg": round(math.degrees(st.roll_rad), 3),
                        "pitch_deg": round(math.degrees(st.pitch_rad), 3),
                        "r_deg_s": round(math.degrees(st.r_rad_s), 3),
                        "ias_mps": round(st.ias_mps, 3),
                        "climb_mps": round(-st.vd_mps, 3),
                        "climb_ref_mps": round(ref.climb_ref_mps, 3),
                        "tail_r_deg": round(float(tail_deg[0]), 2),
                        "tail_l_deg": round(float(tail_deg[1]), 2),
                        "aileron": round(float(action[0]), 3),
                        "differential": round(float(action[4]), 3),
                        "left_motor": round(float(motors[0]), 3),
                        "right_motor": round(float(motors[1]), 3),
                    }
                )
            done = bool(terminated or truncated)

        family = env._mission.family if env._mission is not None else task.stage_id
        route_len_m = env._mission.length_m if env._mission is not None else 0.0
        dest_err = abs(float(info["sim_state"].altitude_sl_m) - float(info["ref"].alt_sl_ref_m)) if info["ref"].alt_active else 0.0
        return {
            "suite": task.suite,
            "controller": task.controller,
            "airframe": task.airframe,
            "stage_id": task.stage_id,
            "case_tag": task.case_tag,
            "family": family,
            "seed": task.seed,
            "steps": steps,
            "duration_s": round(steps * env._adapter.dt_ctrl_s, 2),
            "route_length_m": round(route_len_m, 1),
            "survived": len(violations) == 0,
            "route_completed": bool(route_completed and len(violations) == 0),
            "violations": violations,
            "return": round(total_ret, 2),
            "roll_rmse_deg": round(float(np.sqrt(np.mean(roll_sq))), 4),
            "pitch_rmse_deg": round(float(np.sqrt(np.mean(pitch_sq))), 4),
            "ct_rms_m": round(float(np.sqrt(np.mean(ct_sq))), 4),
            "ct_max_m": round(max_ct_m, 3),
            "trk_rms_deg": round(float(np.sqrt(np.mean(trk_sq))), 4),
            "hdg_rms_deg": round(float(np.sqrt(np.mean(hdg_sq))), 4),
            "alt_rms_m": round(float(np.sqrt(np.mean(alt_sq))), 4),
            "alt_max_m": round(max_alt_err_m, 3),
            "vs_rms_mps": round(float(np.sqrt(np.mean(vs_sq))), 4),
            "ias_rms_mps": round(float(np.sqrt(np.mean(ias_sq))), 4),
            "ias_max_mps": round(max_ias_err_mps, 3),
            "beta_rms_deg": round(float(np.sqrt(np.mean(beta_sq))), 4),
            "ctrl_effort": round(float(np.mean(eff_vals)), 5),
            "saturation": round(sat_count / max(1, steps), 5),
            "max_bank_deg": round(max_bank_deg, 2),
            "destination_alt_err_m": round(dest_err, 3),
            "trace": trace_pts if task.record_trace else None,
            "reference_ne_alt": [[round(p[0], 2), round(p[1], 2), round(p[2], 2)] for p in ref_pts[::5]]
            if ref_pts
            else None,
        }
    finally:
        env.close()


def _aggregate_groups(records: list[dict[str, Any]], group_fields: tuple[str, ...]) -> list[dict[str, Any]]:
    buckets: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for rec in records:
        k = tuple(rec[f] for f in group_fields)
        buckets.setdefault(k, []).append(rec)
    rows = []
    for k, items in sorted(buckets.items()):
        row = {f: v for f, v in zip(group_fields, k)}
        row.update(
            {
                "n": len(items),
                "survival_rate": round(float(np.mean([i["survived"] for i in items])), 4),
                "completion_rate": round(float(np.mean([i["route_completed"] for i in items])), 4),
                "ct_rms_m": round(float(np.mean([i["ct_rms_m"] for i in items])), 3),
                "ct_max_m": round(float(np.max([i["ct_max_m"] for i in items])), 3),
                "alt_rms_m": round(float(np.mean([i["alt_rms_m"] for i in items])), 3),
                "ias_rms_mps": round(float(np.mean([i["ias_rms_mps"] for i in items])), 4),
                "vs_rms_mps": round(float(np.mean([i["vs_rms_mps"] for i in items])), 4),
                "trk_rms_deg": round(float(np.mean([i["trk_rms_deg"] for i in items])), 3),
                "roll_rmse_deg": round(float(np.mean([i["roll_rmse_deg"] for i in items])), 3),
                "beta_rms_deg": round(float(np.mean([i["beta_rms_deg"] for i in items])), 3),
                "saturation": round(float(np.mean([i["saturation"] for i in items])), 5),
            }
        )
        rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()

    # Build flat task battery
    tasks: list[EvalTask] = []

    # 1a. Held-out S8_long (10-45 km) across all 8 families for PPO latest, PPO best, and PID+L1
    for j, fam in enumerate(FAMILIES):
        seed = 19100 + j
        opts = {"stage_id": "S8_long", "mission": {"families": [fam], "held_out": True}}
        for ctrl in ("PPO_s81_latest", "PPO_s81_best", "PID_L1"):
            tasks.append(
                EvalTask(
                    suite="s8_long_families",
                    controller=ctrl,
                    airframe="rev8_22",
                    stage_id="S8_long",
                    seed=seed,
                    expected_s=2200.0,
                    reset_options=opts,
                    record_trace=(ctrl in ("PPO_s81_latest", "PID_L1") and fam in ("orbit", "spiral", "slalom", "mixed")),
                    case_tag=fam,
                )
            )

    # 1b. Held-out S7_waypoints across all 8 families (2 seeds/family = 16 routes) for PPO latest vs PID_L1 vs PID_L1_diff
    for j, fam in enumerate(FAMILIES):
        for k in range(2):
            seed = 17200 + j * 10 + k
            opts = {"stage_id": "S7_waypoints", "mission": {"families": [fam], "held_out": True}}
            for ctrl in ("PPO_s81_latest", "PID_L1", "PID_L1_diff"):
                tasks.append(
                    EvalTask(
                        suite="s7_waypoints_families",
                        controller=ctrl,
                        airframe="rev8_22",
                        stage_id="S7_waypoints",
                        seed=seed,
                        expected_s=650.0,
                        reset_options=opts,
                        record_trace=False,
                        case_tag=fam,
                    )
                )

    # 2. Mass & Inertia zero-shot generalization: rev8_20, rev8_22, rev8_24
    for j, fam in enumerate(FAMILIES):
        seed = 18200 + j
        opts = {"stage_id": "S7_waypoints", "mission": {"families": [fam], "held_out": True}}
        for af in ("rev8_20", "rev8_22", "rev8_24"):
            for ctrl in ("PPO_s81_latest", "PID_L1"):
                tasks.append(
                    EvalTask(
                        suite="mass_generalization",
                        controller=ctrl,
                        airframe=af,
                        stage_id="S7_waypoints",
                        seed=seed,
                        expected_s=500.0,
                        reset_options=opts,
                        record_trace=False,
                        case_tag=f"{af}_{fam}",
                    )
                )

    # 3. Aggressive initial capture offset (45-60 deg heading, 25-30 m cross-track)
    for j, fam in enumerate(FAMILIES):
        seed = 18400 + j
        opts = {
            "stage_id": "S7_waypoints",
            "mission": {
                "families": [fam],
                "held_out": True,
                "min_heading_offset_deg": 45.0,
                "heading_offset_deg": 60.0,
                "min_cross_track_offset_m": 25.0,
                "cross_track_offset_m": 30.0,
            },
        }
        for ctrl in ("PPO_s81_latest", "PPO_agile_faculty", "PID_L1"):
            tasks.append(
                EvalTask(
                    suite="capture_offset_45_60",
                    controller=ctrl,
                    airframe="rev8_22",
                    stage_id="S7_waypoints",
                    seed=seed,
                    expected_s=480.0,
                    reset_options=opts,
                    record_trace=(fam == "orbit" and ctrl in ("PPO_s81_latest", "PID_L1")),
                    case_tag=fam,
                )
            )

    # 4. Out-of-distribution 1-cosine discrete wind gusts (allow_gusts=False during training)
    gust_cases = [
        ("mild_2p5", {"steady_mps": 2.0, "steady_az_deg": 90.0, "pulses": [{"onset_s": 25.0, "duration_s": 3.0, "horiz_mps": 2.5, "az_deg": 180.0, "down_mps": -1.0}, {"onset_s": 75.0, "duration_s": 4.0, "horiz_mps": 2.5, "az_deg": 270.0, "down_mps": 1.0}]}),
        ("mod_4p5", {"steady_mps": 2.5, "steady_az_deg": 90.0, "pulses": [{"onset_s": 25.0, "duration_s": 4.0, "horiz_mps": 4.5, "az_deg": 180.0, "down_mps": -2.0}, {"onset_s": 75.0, "duration_s": 4.5, "horiz_mps": 4.5, "az_deg": 0.0, "down_mps": 2.0}]}),
        ("sev_6p0", {"steady_mps": 3.0, "steady_az_deg": 90.0, "pulses": [{"onset_s": 25.0, "duration_s": 5.0, "horiz_mps": 6.0, "az_deg": 90.0, "down_mps": -2.5}, {"onset_s": 75.0, "duration_s": 5.0, "horiz_mps": 6.0, "az_deg": 225.0, "down_mps": 2.5}]}),
    ]
    for g_name, gp in gust_cases:
        for j, fam in enumerate(("transit", "slalom", "orbit", "spiral")):
            seed = 18600 + j
            opts = {"stage_id": "S7_waypoints", "mission": {"families": [fam], "held_out": True}}
            for ctrl in ("PPO_s81_latest", "PID_L1"):
                tasks.append(
                    EvalTask(
                        suite="gust_stress",
                        controller=ctrl,
                        airframe="rev8_22",
                        stage_id="S7_waypoints",
                        seed=seed,
                        expected_s=450.0,
                        reset_options=opts,
                        gust_profile=gp,
                        record_trace=(g_name == "sev_6p0" and fam == "slalom"),
                        case_tag=f"{g_name}_{fam}",
                    )
                )

    # 5. Mid-flight One-Engine-Inoperative (OEI) fault tolerance (left/right out, transient 15s & persistent)
    oei_cases = [
        ("left_transient_15s", {"side": "left", "onset_s": 40.0, "clear_s": 55.0, "health": 0.0}),
        ("right_transient_15s", {"side": "right", "onset_s": 40.0, "clear_s": 55.0, "health": 0.0}),
        ("left_persistent", {"side": "left", "onset_s": 40.0, "clear_s": None, "health": 0.0}),
        ("right_persistent", {"side": "right", "onset_s": 40.0, "clear_s": None, "health": 0.0}),
    ]
    for o_name, ofault in oei_cases:
        for j, fam in enumerate(("transit", "orbit")):
            seed = 18800 + j
            opts = {"stage_id": "S7_waypoints", "mission": {"families": [fam], "held_out": True}}
            for ctrl in ("PPO_s81_latest", "PID_L1", "PID_L1_diff"):
                tasks.append(
                    EvalTask(
                        suite="oei_fault",
                        controller=ctrl,
                        airframe="rev8_22",
                        stage_id="S7_waypoints",
                        seed=seed,
                        expected_s=400.0,
                        reset_options=opts,
                        oei_fault=ofault,
                        record_trace=(o_name in ("left_transient_15s", "left_persistent") and fam == "transit"),
                        case_tag=f"{o_name}_{fam}",
                    )
                )

    # 6. Vertical climb/descent & step-target suite (180/200/220 m step targets + +/-60 m S4A ramps)
    for target_alt in (180.0, 200.0, 220.0):
        for ctrl in ("PPO_s81_latest", "PPO_s81_best", "PPO_agile_faculty", "PID_L1", "PID_L1_legacy"):
            tasks.append(
                EvalTask(
                    suite="vertical_step_targets",
                    controller=ctrl,
                    airframe="rev8_22",
                    stage_id="S7_waypoints",
                    seed=801,
                    expected_s=80.0,
                    reset_options={},
                    step_target_alt=target_alt,
                    record_trace=(ctrl in ("PPO_s81_latest", "PID_L1", "PID_L1_legacy")),
                    case_tag=f"step_{int(target_alt)}m",
                )
            )
    for delta_m in (-60, -40, -20, 20, 40, 60):
        opts = {"stage_id": "S4A_vertical", "mission": {"delta_m": delta_m}}
        for ctrl in ("PPO_s81_latest", "PPO_agile_faculty", "PID_L1"):
            tasks.append(
                EvalTask(
                    suite="vertical_ramps_s4a",
                    controller=ctrl,
                    airframe="rev8_22",
                    stage_id="S4A_vertical",
                    seed=8100 + abs(delta_m),
                    expected_s=150.0,
                    reset_options=opts,
                    record_trace=(abs(delta_m) == 60 and ctrl in ("PPO_s81_latest", "PID_L1")),
                    case_tag=f"delta_{delta_m:+d}m",
                )
            )

    # Sort longest horizon first so spawned pool minimizes stragglers
    tasks.sort(key=lambda t: (-t.expected_s, t.sort_key))

    gz_files = sorted(str(p) for p in S81_DIR.glob("validation_*.json.gz"))

    with PaperWorkerPool(args.workers) as pool:
        eval_records = pool.run(
            tasks,
            _evaluate_task_worker,
            sort_key=lambda r: (r["suite"], r["controller"], r["airframe"], r["stage_id"], r["case_tag"], r["seed"]),
            label="rev8_paper_benchmarks",
        )
        validation_history_full = pool.run(
            gz_files,
            _extract_validation_worker,
            sort_key=lambda r: r["actual_steps"],
            label="extract_s81_63_validations",
        )

    # Build crisp aggregated summaries + keep compact full episode table & named traces
    traces = {}
    compact_episodes = []
    for rec in eval_records:
        ep_clean = {k: v for k, v in rec.items() if k not in ("trace", "reference_ne_alt")}
        compact_episodes.append(ep_clean)
        if rec["trace"] is not None:
            tkey = f"{rec['suite']}__{rec['controller']}__{rec['case_tag']}__s{rec['seed']}"
            traces[tkey] = {
                "meta": ep_clean,
                "points": rec["trace"],
                "reference_ne_alt": rec["reference_ne_alt"],
            }

    summaries = {
        "s8_long_by_controller": _aggregate_groups(
            [r for r in compact_episodes if r["suite"] == "s8_long_families"], ("controller",)
        ),
        "s8_long_by_family": _aggregate_groups(
            [r for r in compact_episodes if r["suite"] == "s8_long_families"], ("controller", "family")
        ),
        "s7_waypoints_by_controller": _aggregate_groups(
            [r for r in compact_episodes if r["suite"] == "s7_waypoints_families"], ("controller",)
        ),
        "s7_waypoints_by_family": _aggregate_groups(
            [r for r in compact_episodes if r["suite"] == "s7_waypoints_families"], ("controller", "family")
        ),
        "mass_generalization": _aggregate_groups(
            [r for r in compact_episodes if r["suite"] == "mass_generalization"], ("controller", "airframe")
        ),
        "capture_offset_45_60": _aggregate_groups(
            [r for r in compact_episodes if r["suite"] == "capture_offset_45_60"], ("controller",)
        ),
        "gust_stress": _aggregate_groups(
            [dict(r, gust_level=r["case_tag"].rsplit("_", 1)[0]) for r in compact_episodes if r["suite"] == "gust_stress"],
            ("controller", "gust_level"),
        ),
        "oei_fault": _aggregate_groups(
            [dict(r, fault_mode=r["case_tag"].rsplit("_", 1)[0]) for r in compact_episodes if r["suite"] == "oei_fault"],
            ("controller", "fault_mode"),
        ),
        "vertical_step_targets": _aggregate_groups(
            [r for r in compact_episodes if r["suite"] == "vertical_step_targets"], ("controller",)
        ),
        "vertical_ramps_s4a": _aggregate_groups(
            [r for r in compact_episodes if r["suite"] == "vertical_ramps_s4a"], ("controller",)
        ),
    }

    payload = {
        "schema_version": "1.0.0",
        "checkpoints": {
            "PPO_s81_latest": str(CKPT_LATEST.relative_to(REPO_ROOT)),
            "PPO_s81_best": str(CKPT_BEST_S8.relative_to(REPO_ROOT)),
            "PPO_agile_faculty": str(AGILE_FACULTY_ZIP.relative_to(REPO_ROOT)),
        },
        "total_eval_episodes": len(compact_episodes),
        "validation_history_full": validation_history_full,
        "summaries": summaries,
        "episodes": compact_episodes,
        "traces": traces,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_JSON} ({OUT_JSON.stat().st_size / 1024:.1f} KB, {len(compact_episodes)} episodes)", flush=True)


if __name__ == "__main__":
    main()
