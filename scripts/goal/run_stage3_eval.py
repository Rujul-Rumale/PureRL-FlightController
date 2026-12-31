"""Stage 3 Frozen Unseen Evaluation + Paired CI / McNemar + Sensitivity Suite.

Evaluates frozen baselines (CurvFF_PID, L1_TECS), PPO_Base, and Stage 2 finalists
strictly on brand-new unseen frozen seeds (configs/evaluation/rev8_frozen_test_suite_v3.json,
seeds 60000..65199). Never inspects or tunes on test seeds.

Produces:
  - experiments/runs/rev8_goal_v2/stage3_corrected.json
  - experiments/runs/rev8_goal_v2/stage3_corrected_sensitivity.json
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.paper._worker_pool import PaperWorkerPool, pin_single_thread_env

pin_single_thread_env()

import numpy as np  # noqa: E402

SUITE_PATH = _ROOT / "configs" / "evaluation" / "rev8_frozen_test_suite_v3.json"
STAGE2_PATH = _ROOT / "experiments" / "runs" / "rev8_goal_v2" / "stage2_ablations.json"
L1_CFG_PATH = _ROOT / "configs" / "evaluation" / "l1_tecs_tuned.json"
CKPT_BASE = _ROOT / "experiments" / "runs" / "rev8_altitude_s81" / "checkpoints" / "rollout_0003096576.zip"
OUT_EVAL_JSON = _ROOT / "experiments" / "runs" / "rev8_goal_v2" / "stage3_corrected.json"
OUT_SENS_JSON = _ROOT / "experiments" / "runs" / "rev8_goal_v2" / "stage3_corrected_sensitivity.json"

_RHO_200M = 1.2016
_MASS_KG = 2.2
_AREA_M2 = 0.478258
_G = 9.80665

_MODEL_CACHE: dict[str, Any] = {}
_ENV_CACHE: dict[tuple[str, bool, str], Any] = {}
_L1_CFG_CACHE: dict[str, Any] | None = None


def _get_goal_actor(zip_path: str):
    if zip_path not in _MODEL_CACHE:
        from stable_baselines3 import PPO
        from src.rl.goal_trainer import extract_goal_actor

        m = PPO.load(zip_path, device="cpu")
        actor = extract_goal_actor(m)
        layers = [mod for mod in actor.net if hasattr(mod, "weight")]
        weights = [(l.weight.detach().numpy().copy(), l.bias.detach().numpy().copy()) for l in layers]

        def _fast_predict(obs: np.ndarray) -> np.ndarray:
            x = np.asarray(obs, dtype=np.float32)
            for idx, (w, b) in enumerate(weights):
                x = x @ w.T + b
                if idx < len(weights) - 1:
                    x = np.tanh(x)
            return np.clip(x, -1.0, 1.0).astype(np.float32)

        _MODEL_CACHE[zip_path] = _fast_predict
    return _MODEL_CACHE[zip_path]


def _get_env(airframe: str, use_mem: bool, res_alpha: float, aw: bool = False):
    global _L1_CFG_CACHE
    if _L1_CFG_CACHE is None:
        _L1_CFG_CACHE = json.loads(L1_CFG_PATH.read_text(encoding="utf-8")) if L1_CFG_PATH.exists() else {}
    key = (airframe, use_mem, f"{res_alpha:.3f}:{aw}")
    if key not in _ENV_CACHE:
        from src.rl.goal_env_wrapper import REV8GoalWrapper

        _ENV_CACHE[key] = REV8GoalWrapper(
            aircraft_configs=(f"configs/aircraft/{airframe}.json",),
            stage_id="S7_waypoints",
            enable_dr=False,
            enable_memory=use_mem, anti_windup=aw,
            enable_asym_critic=False,
            residual_alpha=res_alpha,
            residual_l1_tecs_cfg=_L1_CFG_CACHE,
            enable_airspeed_floor=False,
        )
    return _ENV_CACHE[key], _L1_CFG_CACHE


@dataclass(frozen=True)
class FrozenTask:
    ctrl_name: str
    ctrl_kind: str  # pid_l1 | l1_tecs | ppo | ppo_mem | ppo_res
    zip_path: str
    dist_class: str
    ep_seed: int
    airframe: str
    thrust_scale: float
    reset_options: dict[str, Any]
    oei_fault: dict[str, Any] | None
    residual_alpha: float = 0.0
    stall_speed_mps: float = 8.456
    tag: str = "main"


def _eval_worker(task: FrozenTask, actor_fn=None, observe=None) -> dict[str, Any]:
    from scripts.paper.pid_rev8 import REV8CascadedPID
    from src.controllers.l1_tecs import ClassicalL1TECS, L1TECSConfig

    use_mem = task.ctrl_kind in ("ppo_mem", "ppo_mem_aw")
    res_alpha = task.residual_alpha if task.ctrl_kind == "ppo_res" else 0.0
    env, l1_cfg = _get_env(task.airframe, use_mem, res_alpha, task.ctrl_kind == "ppo_mem_aw")
    opts = json.loads(json.dumps(task.reset_options))
    if task.oei_fault is not None:
        opts["oei_fault"] = task.oei_fault
    obs, info = env.reset(seed=task.ep_seed, options=opts)
    steady = env._active_env._wind_field.steady
    fdm = env._active_env._adapter._require_fdm()
    fdm["fcs/left-health"] = float(task.thrust_scale)
    fdm["fcs/right-health"] = float(task.thrust_scale)
    env._left_health = float(task.thrust_scale)
    env._right_health = float(task.thrust_scale)

    pid = None
    l1 = None
    actor = None
    if task.ctrl_kind == "pid_l1":
        pid = REV8CascadedPID(use_differential_assist=False)
        pid.reset_calibrated()
    elif task.ctrl_kind == "l1_tecs":
        l1 = ClassicalL1TECS(L1TECSConfig(**l1_cfg))
        l1.reset_calibrated()
    else:
        actor = actor_fn or _get_goal_actor(task.zip_path)

    ct_sq, alt_sq, ias_sq = [], [], []
    exec_slew_sq, raw_slew_sq, res_abs = [], [], []
    gs_vals = []
    prev_exec_u = None
    prev_raw_u = None
    min_tas = float(info["sim_state"].tas_mps)
    viols: list[str] = []
    comp = False
    timed_out = False
    done = False
    steps = 0
    route_progress = 0.0
    route_length_m = float(info.get("route_length_m") or 0.0)
    mission_family = str(info.get("mission_family") or opts.get("mission", {}).get("families", ["unknown"])[0])
    last_throttle = 0.0

    while not done:
        meas = env._active_env._last_meas
        base_obs = env._last_base_obs
        if pid is not None:
            raw_u = np.asarray(pid.compute_action_from_obs(base_obs, meas), dtype=np.float32)
        elif l1 is not None:
            raw_u = np.asarray(l1.compute_action_from_obs(base_obs, meas), dtype=np.float32)
        else:
            raw_u = np.asarray(actor(obs), dtype=np.float32)

        if observe is not None:
            observe(obs, raw_u, info, meas)
        obs, _, term, trunc, info = env.step(raw_u)
        exec_u = np.asarray(info["executed_action"], dtype=np.float32)
        if prev_exec_u is not None:
            exec_slew_sq.append(float(np.mean(np.square(exec_u - prev_exec_u))))
        if prev_raw_u is not None:
            raw_slew_sq.append(float(np.mean(np.square(raw_u - prev_raw_u))))
        prev_exec_u = exec_u.copy()
        prev_raw_u = raw_u.copy()
        if res_alpha > 0.0:
            res_abs.append(float(np.mean(np.abs(res_alpha * raw_u))))
        steps += 1
        st = info["sim_state"]
        ref = info["ref"]
        ct_sq.append(float(info["cross_track_err_m"]) ** 2)
        alt_sq.append((float(ref.alt_sl_ref_m - st.altitude_sl_m) if ref.alt_active else 0.0) ** 2)
        ias_sq.append(float(ref.ias_ref_mps - st.ias_mps) ** 2)
        gs_vals.append(float(math.hypot(st.vn_mps, st.ve_mps)))
        last_throttle = 0.5 * (float(exec_u[3]) + 1.0)
        min_tas = min(min_tas, float(st.tas_mps))
        if info["envelope_violations"]:
            viols = list(info["envelope_violations"])
        comp = bool(info.get("route_completed", False))
        timed_out = bool(info.get("timed_out", False))
        if info.get("route_progress") is not None:
            route_progress = float(info["route_progress"])
        if info.get("route_length_m") is not None:
            route_length_m = float(info["route_length_m"])
        done = bool(term or trunc)

    survived = len(viols) == 0
    stall_free = bool(survived and min_tas >= task.stall_speed_mps)
    completed = bool(comp and survived)
    if completed:
        noncomp_cause = "completed"
    elif viols:
        noncomp_cause = f"viol:{viols[0]}"
    elif timed_out:
        noncomp_cause = "timeout_incomplete"
    else:
        noncomp_cause = "other_incomplete"

    wf = opts.get("wind_field") or {}
    nav = env._active_env._truth_nav
    mission = nav.mission
    distance = abs(complex(st.north_m, st.east_m) - mission.end[0])
    terminal_alt = st.altitude_sl_m - mission.end[1]
    near = nav.s >= mission.length_m - mission.radius
    if timed_out and not viols and not completed:
        noncomp_cause = ("insufficient_time" if not near else
                         "terminal_altitude" if abs(terminal_alt) > nav.alt_tolerance else
                         "destination_acceptance")
    pulses = wf.get("pulses", [])
    event = (task.oei_fault or (pulses or [None])[0])
    recovery = None
    if event:
        end = event.get("clear_s") or (event["onset_s"] + event.get("duration_s", 0))
        start = math.ceil(end / 0.02)
        streak = 0
        for j in range(start, steps):
            streak = streak + 1 if ct_sq[j] <= 100 and alt_sq[j] <= 25 and ias_sq[j] <= 1 else 0
            if streak == 50:
                recovery = (j + 1 - start) * 0.02
                break
    return {
        "anti_windup": env.anti_windup,
        "destination_accepted": comp, "terminal_alt_error_m": terminal_alt,
        "destination_distance_m": distance, "recovery_s": recovery,
        "event_reached": bool(event and event["onset_s"] <= steps * .02),
        "tag": task.tag,
        "controller": task.ctrl_name,
        "dist_class": task.dist_class,
        "ep_seed": task.ep_seed,
        "airframe": task.airframe,
        "mission_family": mission_family,
        "steady_wind_mps": round(math.hypot(steady.north_mps, steady.east_mps), 3),
        "oei_side": task.oei_fault["side"] if task.oei_fault else None,
        "oei_persistent": (task.oei_fault["clear_s"] is None) if task.oei_fault else None,
        "survived": survived,
        "stall_free": stall_free,
        "completed": completed,
        "ct_rms_m": float(np.sqrt(np.mean(ct_sq))),
        "alt_rms_m": float(np.sqrt(np.mean(alt_sq))),
        "ias_rms_mps": float(np.sqrt(np.mean(ias_sq))),
        "min_tas_mps": float(min_tas),
        "min_airspeed_margin_mps": float(min_tas - task.stall_speed_mps),
        "act_slew_rms": float(np.sqrt(np.mean(exec_slew_sq))) if exec_slew_sq else 0.0,
        "raw_slew_rms": float(np.sqrt(np.mean(raw_slew_sq))) if raw_slew_sq else 0.0,
        "mean_scaled_res": float(np.mean(res_abs)) if res_abs else 0.0,
        "first_violation": viols[0] if viols else None,
        "noncomp_cause": noncomp_cause,
        "route_progress": round(route_progress, 4),
        "route_length_m": round(route_length_m, 1),
        "sim_time_s": round(steps * 0.02, 2),
        "mean_gs_mps": round(float(np.mean(gs_vals)), 3) if gs_vals else 0.0,
        "final_throttle": round(last_throttle, 4),
    }


def _ci95_mean(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    m = float(np.mean(arr))
    se = float(np.std(arr, ddof=1) / math.sqrt(max(1, len(arr))))
    return {"mean": round(m, 4), "ci95": round(1.96 * se, 4)}


def _wilson_ci95(flags: list[bool]) -> dict[str, float]:
    n = len(flags)
    p = float(np.mean(flags))
    z = 1.96
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return {"rate": round(p, 4), "ci95_lo": round(max(0.0, center - half), 4), "ci95_hi": round(min(1.0, center + half), 4)}


def _mcnemar_exact_p(n10: int, n01: int) -> float:
    k_tot = n10 + n01
    if k_tot == 0:
        return 1.0
    m = min(n10, n01)
    # Exact two-sided binomial sum 2 * sum_{k=0..m} C(k_tot, k) * 0.5^k_tot
    log2 = math.log(2.0)
    p_tail = 0.0
    for k in range(m + 1):
        log_pmf = math.lgamma(k_tot + 1) - math.lgamma(k + 1) - math.lgamma(k_tot - k + 1) - k_tot * log2
        p_tail += math.exp(log_pmf)
    return float(min(1.0, 2.0 * p_tail))


def _paired_binary_stats(a_flags: list[bool], b_flags: list[bool]) -> dict[str, Any]:
    n = len(a_flags)
    diffs = np.asarray([1.0 if a else 0.0 for a in a_flags]) - np.asarray([1.0 if b else 0.0 for b in b_flags])
    n10 = sum(1 for a, b in zip(a_flags, b_flags) if a and not b)
    n01 = sum(1 for a, b in zip(a_flags, b_flags) if (not a) and b)
    diff_mean = float(np.mean(diffs))
    # Tango / Wald paired asymptotic SE
    se = float(math.sqrt(max(0.0, (n10 + n01 - ((n10 - n01) ** 2) / n)) / max(1, n * n)))
    return {
        "n": n,
        "rate_a": round(float(np.mean(a_flags)), 4),
        "rate_b": round(float(np.mean(b_flags)), 4),
        "diff": round(diff_mean, 4),
        "ci95": round(1.96 * se, 4),
        "n10_a_only": n10,
        "n01_b_only": n01,
        "mcnemar_exact_p": round(_mcnemar_exact_p(n10, n01), 6),
    }


def _paired_cont_stats(a_vals: list[float], b_vals: list[float]) -> dict[str, float]:
    d = np.asarray(a_vals, dtype=np.float64) - np.asarray(b_vals, dtype=np.float64)
    m = float(np.mean(d))
    se = float(np.std(d, ddof=1) / math.sqrt(max(1, len(d))))
    return {"diff_mean": round(m, 4), "ci95": round(1.96 * se, 4)}


def _build_class_specs(suite: dict[str, Any], count_override: int | None = None) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    dist_km = suite.get("mission_distance_km", [[1.8, 2.5]])
    dist_w = suite.get("mission_distance_weights", [1.0])
    fams = ("transit", "slalom", "survey", "orbit", "hold", "figure8", "spiral", "mixed")

    for cname, cfg in suite["classes"].items():
        n = int(count_override or cfg["count"])
        seed0 = int(cfg["seed_start"])
        for i in range(n):
            ep_seed = seed0 + i
            rng = np.random.default_rng(ep_seed + 77777)
            fam = fams[i % len(fams)]
            m_opts: dict[str, Any] = {
                "families": [fam],
                "held_out": True,
                "distance_km": dist_km,
                "distance_weights": dist_w,
            }
            airframe = "rev8_22"
            thrust_scale = 1.0
            wind_field: dict[str, Any] | None = None
            oei: dict[str, Any] | None = None

            if cname == "steady_crosswind":
                lo, hi = cfg["steady_wind_range_mps"]
                wind_field = {
                    "steady_mps": float(rng.uniform(lo, hi)),
                    "steady_az_deg": float(rng.uniform(0.0, 360.0)),
                    "pulses": [],
                }
            elif cname == "gust_1cos":
                w_lo, w_hi = cfg["steady_wind_range_mps"]
                npulses = int(rng.integers(cfg["num_pulses_range"][0], cfg["num_pulses_range"][1] + 1))
                pulses = []
                for k in range(npulses):
                    onset = float(15.0 + k * 25.0 + rng.uniform(0.0, 10.0))
                    dur = float(rng.uniform(*cfg["duration_range_s"]))
                    pulses.append(
                        {
                            "onset_s": onset,
                            "duration_s": dur,
                            "horiz_mps": float(rng.uniform(*cfg["horiz_amp_range_mps"])),
                            "az_deg": float(rng.uniform(0.0, 360.0)),
                            "down_mps": float(rng.uniform(-cfg["vert_amp_max_mps"], cfg["vert_amp_max_mps"])),
                        }
                    )
                wind_field = {
                    "steady_mps": float(rng.uniform(w_lo, w_hi)),
                    "steady_az_deg": float(rng.uniform(0.0, 360.0)),
                    "pulses": pulses,
                }
            elif cname == "mass_cg_thrust":
                airframe = str(rng.choice(cfg["airframes"]))
                thrust_scale = float(rng.uniform(*cfg["thrust_factor_range"]))
            elif cname == "capture_vertical":
                m_opts["min_heading_offset_deg"] = float(cfg["heading_offset_range_deg"][0])
                m_opts["heading_offset_deg"] = float(cfg["heading_offset_range_deg"][1])
                m_opts["min_cross_track_offset_m"] = float(cfg["cross_track_offset_range_m"][0])
                m_opts["cross_track_offset_m"] = float(cfg["cross_track_offset_range_m"][1])
            elif cname == "oei_fault":
                side = str(rng.choice(cfg["sides"]))
                onset = float(rng.uniform(*cfg["onset_range_s"]))
                pers = bool(rng.random() < float(cfg["persistent_prob"]))
                oei = {
                    "side": side,
                    "onset_s": onset,
                    "clear_s": None if pers else onset + float(cfg["transient_dur_s"]),
                    "health": 0.0,
                }

            ropts: dict[str, Any] = {"stage_id": "S7_waypoints", "mission": m_opts}
            if wind_field is not None:
                ropts["wind_field"] = wind_field

            specs.append(
                {
                    "dist_class": cname,
                    "ep_seed": ep_seed,
                    "airframe": airframe,
                    "thrust_scale": thrust_scale,
                    "reset_options": ropts,
                    "oei_fault": oei,
                }
            )
    return specs


def _select_stage2_controllers(stage2: dict[str, Any]) -> list[tuple[str, str, str, float]]:
    controllers: list[tuple[str, str, str, float]] = [
        ("CurvFF_PID", "pid_l1", "", 0.0),
        ("L1_TECS", "l1_tecs", "", 0.0),
        ("PPO_Base", "ppo", str(CKPT_BASE), 0.0),
    ]
    fins = stage2.get("finalists", {})
    for fin_key in ("F1_Standalone_FT", "F2_Standalone_Scratch", "F3_Residual_5Seed"):
        seed_map = fins.get(fin_key, {})
        if not seed_map:
            continue
        # Select strictly on Stage 2 validation best_checkpoint val_score!
        best_run = max(seed_map.values(), key=lambda r: r["best_checkpoint"]["val_score"])
        spec = best_run["spec"]
        ckpt = str(best_run["best_checkpoint"]["ckpt_path"])
        # Stage 2 metadata may contain an absolute path from another checkout.
        suffix = ckpt.replace(chr(92), "/").partition("/experiments/")[2]
        if suffix:
            ckpt = str(_ROOT / "experiments" / suffix)
        alpha = float(spec.get("residual_alpha", 0.0))
        if alpha > 0.0:
            kind = "ppo_res"
        elif spec.get("enable_memory", False):
            kind = "ppo_mem_aw" if spec.get("anti_windup") else "ppo_mem"
        else:
            kind = "ppo"
        controllers.append((fin_key, kind, ckpt, alpha))
    return controllers


def _summarize_group(sub: list[dict[str, Any]]) -> dict[str, Any]:
    noncomp = Counter(r["noncomp_cause"] for r in sub if not r["completed"])
    inc_fams = Counter(r["mission_family"] for r in sub if r["noncomp_cause"] == "timeout_incomplete")
    return {
        "n": len(sub),
        "survival": _wilson_ci95([r["survived"] for r in sub]),
        "stall_free": _wilson_ci95([r["stall_free"] for r in sub]),
        "completion": _wilson_ci95([r["completed"] for r in sub]),
        "ct_rms_m": _ci95_mean([r["ct_rms_m"] for r in sub]),
        "alt_rms_m": _ci95_mean([r["alt_rms_m"] for r in sub]),
        "ias_rms_mps": _ci95_mean([r["ias_rms_mps"] for r in sub]),
        "min_airspeed_margin_mps": {
            "min": round(float(min(r["min_airspeed_margin_mps"] for r in sub)), 3),
            **_ci95_mean([r["min_airspeed_margin_mps"] for r in sub]),
        },
        "act_slew_rms": _ci95_mean([r["act_slew_rms"] for r in sub]),
        "raw_slew_rms": _ci95_mean([r["raw_slew_rms"] for r in sub]),
        "mean_scaled_res": _ci95_mean([r["mean_scaled_res"] for r in sub]),
        "noncomp_causes": dict(noncomp),
        "timeout_families": dict(inc_fams),
    }


def _compute_clmax_sensitivity(rows: list[dict[str, Any]], ctrl_names: list[str]) -> list[dict[str, Any]]:
    out = []
    by_ctrl = {c: sorted([r for r in rows if r["controller"] == c], key=lambda x: (x["dist_class"], x["ep_seed"])) for c in ctrl_names}
    l1_rows = by_ctrl.get("L1_TECS", [])
    for clmax in (0.90, 1.00, 1.05, 1.15, 1.20):
        vs = math.sqrt((2.0 * _MASS_KG * _G) / (_RHO_200M * _AREA_M2 * clmax))
        per_ctrl = {}
        for cname in ctrl_names:
            crows = by_ctrl[cname]
            sf_flags = [bool(r["survived"] and r["min_tas_mps"] >= vs) for r in crows]
            margins = [float(r["min_tas_mps"] - vs) for r in crows]
            entry = {
                "stall_free": _wilson_ci95(sf_flags),
                "n_stall_viol": sum(1 for f in sf_flags if not f),
                "mean_margin_mps": _ci95_mean(margins),
                "min_margin_mps": round(float(min(margins)), 3),
            }
            if l1_rows and cname != "L1_TECS":
                l1_sf = [bool(r["survived"] and r["min_tas_mps"] >= vs) for r in l1_rows]
                entry["paired_vs_l1_tecs"] = _paired_binary_stats(sf_flags, l1_sf)
            per_ctrl[cname] = entry
        out.append({"cl_max": clmax, "vs_1g_200m_mps": round(vs, 3), "controllers": per_ctrl})
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench", action="store_true", help="Benchmark 36 episodes & project runtime")
    parser.add_argument("--count-per-class", type=int, default=None)
    parser.add_argument("--sens-per-class", type=int, default=50)
    parser.add_argument("--skip-sensitivity", action="store_true")
    parser.add_argument("--sensitivity-only", action="store_true", help="Reuse existing stage3_eval.json and run sensitivity sweep only")
    args = parser.parse_args()

    suite = json.loads(SUITE_PATH.read_text(encoding="utf-8"))
    stage2 = json.loads(STAGE2_PATH.read_text(encoding="utf-8"))
    controllers = _select_stage2_controllers(stage2)
    stall_s = float(suite["stall_speed_1g_200m_mps"])

    if args.bench:
        bench_specs = _build_class_specs(suite, count_override=1)
        tasks = [
            FrozenTask(
                ctrl_name=cname,
                ctrl_kind=ckind,
                zip_path=zpath,
                dist_class=es["dist_class"],
                ep_seed=es["ep_seed"],
                airframe=es["airframe"],
                thrust_scale=es["thrust_scale"],
                reset_options=es["reset_options"],
                oei_fault=es["oei_fault"],
                residual_alpha=alpha,
                stall_speed_mps=stall_s,
                tag="bench",
            )
            for cname, ckind, zpath, alpha in controllers
            for es in bench_specs
        ]
        t0 = time.perf_counter()
        with PaperWorkerPool() as pool:
            _ = pool.run(tasks, _eval_worker, sort_key=lambda r: (r["dist_class"], r["controller"], r["ep_seed"]), label="stage3_bench")
        dt = time.perf_counter() - t0
        eps_per_s = len(tasks) / max(1e-6, dt)
        full_main_eps = len(controllers) * 200 * len(suite["classes"])
        full_sens_eps = 0 if args.skip_sensitivity else len(controllers) * args.sens_per_class * 5
        proj_h = (full_main_eps + full_sens_eps) / max(1e-6, eps_per_s) / 3600.0
        print(f"[stage3 bench] {len(tasks)} eps in {dt:.2f}s ({eps_per_s:.2f} eps/s). Projected main+sens ({full_main_eps+full_sens_eps} eps) = {proj_h:.2f} h")
        return 0

    ep_specs = _build_class_specs(suite, count_override=args.count_per_class)
    ctrl_names = [c[0] for c in controllers]
    if args.sensitivity_only:
        existing = json.loads(OUT_EVAL_JSON.read_text(encoding="utf-8"))
        rows = existing["episodes"]
        commit = existing.get("git_commit", subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=_ROOT, text=True).strip())
        print(f"[stage3] Reusing {len(rows)} episodes from {OUT_EVAL_JSON} for sensitivity sweep")
    else:
        tasks = [
            FrozenTask(
                ctrl_name=cname,
                ctrl_kind=ckind,
                zip_path=zpath,
                dist_class=es["dist_class"],
                ep_seed=es["ep_seed"],
                airframe=es["airframe"],
                thrust_scale=es["thrust_scale"],
                reset_options=es["reset_options"],
                oei_fault=es["oei_fault"],
                residual_alpha=alpha,
                stall_speed_mps=stall_s,
                tag="main",
            )
            for cname, ckind, zpath, alpha in controllers
            for es in ep_specs
        ]

        t0 = time.perf_counter()
        with PaperWorkerPool() as pool:
            rows = pool.run(
                tasks,
                _eval_worker,
                sort_key=lambda r: (r["dist_class"], r["controller"], r["ep_seed"]),
                label="stage3_frozen_eval",
            )
        main_dt = time.perf_counter() - t0

        summary_rows = []
        overall_rows = {}
        for dclass in suite["classes"]:
            for cname, _, _, _ in controllers:
                sub = [r for r in rows if r["dist_class"] == dclass and r["controller"] == cname]
                summary_rows.append({"dist_class": dclass, "controller": cname, **_summarize_group(sub)})
        for cname, _, _, _ in controllers:
            sub = [r for r in rows if r["controller"] == cname]
            overall_rows[cname] = _summarize_group(sub)

        # Paired comparisons (overall + per class)
        ctrl_names = [c[0] for c in controllers]
        pair_specs = []
        for cname in ctrl_names:
            if cname != "L1_TECS":
                pair_specs.append((cname, "L1_TECS"))
            if cname != "CurvFF_PID":
                pair_specs.append((cname, "CurvFF_PID"))
        if "F1_Standalone_FT" in ctrl_names and "PPO_Base" in ctrl_names:
            pair_specs.append(("F1_Standalone_FT", "PPO_Base"))
        if "F1_Standalone_FT" in ctrl_names and "F2_Standalone_Scratch" in ctrl_names:
            pair_specs.append(("F1_Standalone_FT", "F2_Standalone_Scratch"))

        paired_overall = {}
        paired_by_class: dict[str, dict[str, Any]] = {dc: {} for dc in suite["classes"]}
        for ca, cb in pair_specs:
            key = f"{ca}_vs_{cb}"
            a_all = sorted([r for r in rows if r["controller"] == ca], key=lambda x: (x["dist_class"], x["ep_seed"]))
            b_all = sorted([r for r in rows if r["controller"] == cb], key=lambda x: (x["dist_class"], x["ep_seed"]))
            assert [(x["dist_class"], x["ep_seed"]) for x in a_all] == [(x["dist_class"], x["ep_seed"]) for x in b_all]
            paired_overall[key] = {
                "survival": _paired_binary_stats([x["survived"] for x in a_all], [x["survived"] for x in b_all]),
                "stall_free": _paired_binary_stats([x["stall_free"] for x in a_all], [x["stall_free"] for x in b_all]),
                "completion": _paired_binary_stats([x["completed"] for x in a_all], [x["completed"] for x in b_all]),
                "ct_rms_m": _paired_cont_stats([x["ct_rms_m"] for x in a_all], [x["ct_rms_m"] for x in b_all]),
                "alt_rms_m": _paired_cont_stats([x["alt_rms_m"] for x in a_all], [x["alt_rms_m"] for x in b_all]),
                "min_airspeed_margin_mps": _paired_cont_stats(
                    [x["min_airspeed_margin_mps"] for x in a_all], [x["min_airspeed_margin_mps"] for x in b_all]
                ),
                "act_slew_rms": _paired_cont_stats([x["act_slew_rms"] for x in a_all], [x["act_slew_rms"] for x in b_all]),
            }
            for dc in suite["classes"]:
                ac = [x for x in a_all if x["dist_class"] == dc]
                bc = [x for x in b_all if x["dist_class"] == dc]
                paired_by_class[dc][key] = {
                    "survival": _paired_binary_stats([x["survived"] for x in ac], [x["survived"] for x in bc]),
                    "stall_free": _paired_binary_stats([x["stall_free"] for x in ac], [x["stall_free"] for x in bc]),
                    "completion": _paired_binary_stats([x["completed"] for x in ac], [x["completed"] for x in bc]),
                    "ct_rms_m": _paired_cont_stats([x["ct_rms_m"] for x in ac], [x["ct_rms_m"] for x in bc]),
                    "min_airspeed_margin_mps": _paired_cont_stats(
                        [x["min_airspeed_margin_mps"] for x in ac], [x["min_airspeed_margin_mps"] for x in bc]
                    ),
                }

        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=_ROOT, text=True).strip()
        eval_payload = {
            "schema_version": "3.0.0",
            "git_commit": commit,
            "suite_config": str(SUITE_PATH.relative_to(_ROOT)),
            "eval_time_s": round(main_dt, 2),
            "controllers": [
                {"name": c[0], "kind": c[1], "zip": c[2], "residual_alpha": c[3]} for c in controllers
            ],
            "overall": overall_rows,
            "summary": summary_rows,
            "paired_overall": paired_overall,
            "paired_by_class": paired_by_class,
            "episodes": rows,
        }
        OUT_EVAL_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_EVAL_JSON.write_text(json.dumps(eval_payload, indent=2), encoding="utf-8")
        print(f"Wrote {OUT_EVAL_JSON} ({len(rows)} episodes in {main_dt:.1f}s)")

    if not args.skip_sensitivity:
        clmax_sens = _compute_clmax_sensitivity(rows, ctrl_names)
        # Paired Drag Sensitivity: rev8_22 (already in rows) vs rev8_22_vspaero_drag (CD0=0.0131)
        sens_classes = ("nominal", "steady_crosswind", "gust_1cos", "capture_vertical", "oei_fault")
        sens_specs = [es for es in ep_specs if es["dist_class"] in sens_classes and es["ep_seed"] % 1000 < args.sens_per_class]
        drag_tasks = [
            FrozenTask(
                ctrl_name=cname,
                ctrl_kind=ckind,
                zip_path=zpath,
                dist_class=es["dist_class"],
                ep_seed=es["ep_seed"],
                airframe="rev8_22_vspaero_drag",
                thrust_scale=es["thrust_scale"],
                reset_options=es["reset_options"],
                oei_fault=es["oei_fault"],
                residual_alpha=alpha,
                stall_speed_mps=stall_s,
                tag="vspaero_drag",
            )
            for cname, ckind, zpath, alpha in controllers
            for es in sens_specs
        ]
        t1 = time.perf_counter()
        with PaperWorkerPool() as pool:
            drag_rows = pool.run(
                drag_tasks,
                _eval_worker,
                sort_key=lambda r: (r["dist_class"], r["controller"], r["ep_seed"]),
                label="stage3_drag_sensitivity",
            )
        drag_dt = time.perf_counter() - t1

        # Match paired baseline rows from stage3_eval.json
        seed_set = {(es["dist_class"], es["ep_seed"]) for es in sens_specs}
        drag_summary = {}
        for cname in ctrl_names:
            base_sub = sorted(
                [r for r in rows if r["controller"] == cname and (r["dist_class"], r["ep_seed"]) in seed_set],
                key=lambda x: (x["dist_class"], x["ep_seed"]),
            )
            vsp_sub = sorted(
                [r for r in drag_rows if r["controller"] == cname],
                key=lambda x: (x["dist_class"], x["ep_seed"]),
            )
            assert [(x["dist_class"], x["ep_seed"]) for x in base_sub] == [(x["dist_class"], x["ep_seed"]) for x in vsp_sub]
            drag_summary[cname] = {
                "n": len(vsp_sub),
                "xml_cd0_041": {
                    **_summarize_group(base_sub),
                    "mean_final_throttle": _ci95_mean([x["final_throttle"] for x in base_sub]),
                },
                "vspaero_cd0_0131": {
                    **_summarize_group(vsp_sub),
                    "mean_final_throttle": _ci95_mean([x["final_throttle"] for x in vsp_sub]),
                },
                "paired_vspaero_minus_xml": {
                    "survival": _paired_binary_stats([x["survived"] for x in vsp_sub], [x["survived"] for x in base_sub]),
                    "stall_free": _paired_binary_stats([x["stall_free"] for x in vsp_sub], [x["stall_free"] for x in base_sub]),
                    "completion": _paired_binary_stats([x["completed"] for x in vsp_sub], [x["completed"] for x in base_sub]),
                    "ct_rms_m": _paired_cont_stats([x["ct_rms_m"] for x in vsp_sub], [x["ct_rms_m"] for x in base_sub]),
                    "min_airspeed_margin_mps": _paired_cont_stats(
                        [x["min_airspeed_margin_mps"] for x in vsp_sub], [x["min_airspeed_margin_mps"] for x in base_sub]
                    ),
                },
            }

        sens_payload = {
            "schema_version": "3.0.0-sensitivity",
            "git_commit": commit,
            "drag_eval_time_s": round(drag_dt, 2),
            "sens_per_class": args.sens_per_class,
            "sens_classes": list(sens_classes),
            "clmax_sensitivity": clmax_sens,
            "drag_sensitivity": drag_summary,
            "vspaero_episodes": drag_rows,
        }
        OUT_SENS_JSON.write_text(json.dumps(sens_payload, indent=2), encoding="utf-8")
        print(f"Wrote {OUT_SENS_JSON} ({len(drag_rows)} vspaero drag eps in {drag_dt:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
