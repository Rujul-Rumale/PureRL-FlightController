"""Phase 4 Frozen Paired-Seed Evaluation (>=200 Episodes per Disturbance Class per Controller).

Evaluates frozen classical baselines (PID_L1, ClassicalL1TECS) and Phase 3 RL finalists
plus base PPO_s81_latest identically across all 6 frozen classes (1,200 episodes/controller)
from configs/evaluation/rev8_frozen_test_suite.json, reporting survival, completion, CT RMS,
Alt RMS, min airspeed margin (V_tas - 8.456 m/s), and actuator slew RMS with 95% CIs.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Any

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.paper._worker_pool import PaperWorkerPool, pin_single_thread_env

pin_single_thread_env()

import numpy as np  # noqa: E402

SUITE_PATH = _ROOT / "configs" / "evaluation" / "rev8_frozen_test_suite.json"
PHASE3_PATH = _ROOT / "experiments" / "runs" / "rev8_goal_v2" / "phase3_ablations.json"
L1_CFG_PATH = _ROOT / "configs" / "evaluation" / "l1_tecs_tuned.json"
CKPT_BASE = _ROOT / "experiments" / "runs" / "rev8_altitude_s81" / "checkpoints" / "rollout_0003096576.zip"
OUT_JSON = _ROOT / "experiments" / "runs" / "rev8_goal_v2" / "final_eval.json"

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


def _get_env(airframe: str, use_mem: bool, res_alpha: float):
    global _L1_CFG_CACHE
    if _L1_CFG_CACHE is None:
        _L1_CFG_CACHE = json.loads(L1_CFG_PATH.read_text(encoding="utf-8")) if L1_CFG_PATH.exists() else {}
    key = (airframe, use_mem, f"{res_alpha:.3f}")
    if key not in _ENV_CACHE:
        from src.rl.goal_env_wrapper import REV8GoalWrapper

        _ENV_CACHE[key] = REV8GoalWrapper(
            aircraft_configs=(f"configs/aircraft/{airframe}.json",),
            stage_id="S7_waypoints",
            enable_dr=False,
            enable_memory=use_mem,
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


def _eval_worker(task: FrozenTask) -> dict[str, Any]:
    from scripts.paper.pid_rev8 import REV8CascadedPID
    from src.controllers.l1_tecs import ClassicalL1TECS, L1TECSConfig

    use_mem = task.ctrl_kind == "ppo_mem"
    res_alpha = task.residual_alpha if task.ctrl_kind == "ppo_res" else 0.0
    env, l1_cfg = _get_env(task.airframe, use_mem, res_alpha)
    opts = json.loads(json.dumps(task.reset_options))
    if task.oei_fault is not None:
        opts["oei_fault"] = task.oei_fault
    obs, info = env.reset(seed=task.ep_seed, options=opts)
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
        pid.reset(info)
    elif task.ctrl_kind == "l1_tecs":
        l1 = ClassicalL1TECS(L1TECSConfig(**l1_cfg))
        l1.reset(info)
    else:
        actor = _get_goal_actor(task.zip_path)

    ct_sq, alt_sq, ias_sq, slew_sq = [], [], [], []
    prev_exec_u = None
    min_tas = float(info["sim_state"].tas_mps)
    viols: list[str] = []
    comp = False
    done = False
    steps = 0

    while not done:
        meas = env._active_env._last_meas
        base_obs = env._last_base_obs
        if pid is not None:
            u = np.asarray(pid.compute_action_from_obs(base_obs, meas), dtype=np.float32)
        elif l1 is not None:
            u = np.asarray(l1.compute_action_from_obs(base_obs, meas), dtype=np.float32)
        else:
            u = actor(obs)

        obs, _, term, trunc, info = env.step(u)
        exec_u = np.asarray(info["executed_action"], dtype=np.float32)
        if prev_exec_u is not None:
            slew_sq.append(float(np.mean(np.square(exec_u - prev_exec_u))))
        prev_exec_u = exec_u.copy()
        steps += 1
        st = info["sim_state"]
        ref = info["ref"]
        ct_sq.append(float(info["cross_track_err_m"]) ** 2)
        alt_sq.append((float(ref.alt_sl_ref_m - st.altitude_sl_m) if ref.alt_active else 0.0) ** 2)
        ias_sq.append(float(ref.ias_ref_mps - st.ias_mps) ** 2)
        min_tas = min(min_tas, float(st.tas_mps))
        if info["envelope_violations"]:
            viols = list(info["envelope_violations"])
        comp = bool(info.get("route_completed", False))
        done = bool(term or trunc)

    return {
        "controller": task.ctrl_name,
        "dist_class": task.dist_class,
        "ep_seed": task.ep_seed,
        "survived": len(viols) == 0,
        "completed": bool(comp and len(viols) == 0),
        "ct_rms_m": float(np.sqrt(np.mean(ct_sq))),
        "alt_rms_m": float(np.sqrt(np.mean(alt_sq))),
        "ias_rms_mps": float(np.sqrt(np.mean(ias_sq))),
        "min_tas_mps": float(min_tas),
        "min_airspeed_margin_mps": float(min_tas - task.stall_speed_mps),
        "act_slew_rms": float(np.sqrt(np.mean(slew_sq))) if slew_sq else 0.0,
        "first_violation": viols[0] if viols else None,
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


def _build_class_specs(suite: dict[str, Any], count_override: int | None = None) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    dist_km = suite.get("mission_distance_km", [[2.0, 4.0]])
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--count-per-class", type=int, default=None)
    args = parser.parse_args()

    suite = json.loads(SUITE_PATH.read_text(encoding="utf-8"))
    ph3 = json.loads(PHASE3_PATH.read_text(encoding="utf-8"))

    # Select best validation seed of each 5-seed finalist cleanly (from Phase 3 validation only!)
    controllers: list[tuple[str, str, str, float]] = [
        ("PID_L1", "pid_l1", "", 0.0),
        ("ClassicalL1TECS", "l1_tecs", "", 0.0),
        ("PPO_s81_latest", "ppo", str(CKPT_BASE), 0.0),
    ]
    for fin in ph3["finalist_summary"]:
        spec = fin["spec"]
        # Pick median/top seed strictly from per_seed validation (say highest completion then lowest ct)
        best_s = sorted(fin["per_seed"], key=lambda p: (-p["survival_rate"], -p["completion_rate"], p["ct_rms_m"]))[0]
        if float(spec.get("residual_alpha", 0.0)) > 0.0:
            kind = "ppo_res"
            alpha = float(spec["residual_alpha"])
            cname = f"PPO_res_{int(round(alpha * 100)):02d}"
        elif spec.get("enable_memory", False):
            kind = "ppo_mem"
            alpha = 0.0
            cname = f"PPO_{fin['base_name']}"
        else:
            kind = "ppo"
            alpha = 0.0
            cname = f"PPO_{fin['base_name']}"
        controllers.append((cname, kind, str(best_s["zip_path"]), alpha))

    ep_specs = _build_class_specs(suite, count_override=args.count_per_class)
    stall_s = float(suite["stall_speed_1g_200m_mps"])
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
        )
        for cname, ckind, zpath, alpha in controllers
        for es in ep_specs
    ]

    with PaperWorkerPool() as pool:
        rows = pool.run(
            tasks,
            _eval_worker,
            sort_key=lambda r: (r["dist_class"], r["controller"], r["ep_seed"]),
            label="phase4_frozen_eval",
        )

    summary_rows = []
    for dclass in suite["classes"]:
        for cname, _, _, _ in controllers:
            sub = [r for r in rows if r["dist_class"] == dclass and r["controller"] == cname]
            summary_rows.append(
                {
                    "dist_class": dclass,
                    "controller": cname,
                    "n": len(sub),
                    "survival": _wilson_ci95([r["survived"] for r in sub]),
                    "completion": _wilson_ci95([r["completed"] for r in sub]),
                    "ct_rms_m": _ci95_mean([r["ct_rms_m"] for r in sub]),
                    "alt_rms_m": _ci95_mean([r["alt_rms_m"] for r in sub]),
                    "ias_rms_mps": _ci95_mean([r["ias_rms_mps"] for r in sub]),
                    "min_airspeed_margin_mps": {
                        "min": round(float(min(r["min_airspeed_margin_mps"] for r in sub)), 3),
                        **_ci95_mean([r["min_airspeed_margin_mps"] for r in sub]),
                    },
                    "act_slew_rms": _ci95_mean([r["act_slew_rms"] for r in sub]),
                }
            )

    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=_ROOT, text=True).strip()
    payload = {
        "schema_version": "2.0.0",
        "git_commit": commit,
        "suite_config": str(SUITE_PATH.relative_to(_ROOT)),
        "controllers": [
            {"name": c[0], "kind": c[1], "zip": c[2], "residual_alpha": c[3]} for c in controllers
        ],
        "summary": summary_rows,
        "episodes": rows,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_JSON} ({len(rows)} total paired episodes)")


if __name__ == "__main__":
    main()
