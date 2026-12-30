"""Phase 2 Documented Classical Baseline Tuning on TRAINING Scenarios Only.

Fixes a strict 12-candidate tuning budget for ClassicalL1TECS (genuine Park L1 +
Lambregts TECS) evaluated strictly on training seeds [1001..1006] (disjoint from
val_seeds 8101..8112 and frozen test suite 50000..55199). Saves the winning config
and full tuning ledger to experiments/runs/rev8_goal_v2/phase2_baseline_tuning.json.
"""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import sys
from typing import Any

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.paper._worker_pool import PaperWorkerPool, pin_single_thread_env

pin_single_thread_env()

import numpy as np  # noqa: E402
from src.controllers.l1_tecs import ClassicalL1TECS, L1TECSConfig  # noqa: E402

OUT_JSON = _ROOT / "experiments" / "runs" / "rev8_goal_v2" / "phase2_baseline_tuning.json"
V_STALL_200M_MPS = 8.456


def _build_training_episodes() -> list[dict[str, Any]]:
    """Training-only tuning scenarios (disjoint seeds 1001..1006, held_out=False)."""
    eps = [
        {"tag": "train_transit", "family": "transit", "seed": 1001, "wind": None},
        {"tag": "train_orbit", "family": "orbit", "seed": 1002, "wind": None},
        {"tag": "train_slalom", "family": "slalom", "seed": 1003, "wind": None},
        {"tag": "train_spiral", "family": "spiral", "seed": 1004, "wind": None},
        {
            "tag": "train_crosswind_4p5",
            "family": "orbit",
            "seed": 1005,
            "wind": {"steady_mps": 4.5, "steady_az_deg": 90.0, "pulses": []},
        },
        {
            "tag": "train_gust_5p5",
            "family": "transit",
            "seed": 1006,
            "wind": {
                "steady_mps": 2.5,
                "steady_az_deg": 90.0,
                "pulses": [
                    {"onset_s": 25.0, "duration_s": 4.5, "horiz_mps": 5.5, "az_deg": 180.0, "down_mps": 2.0},
                    {"onset_s": 65.0, "duration_s": 4.5, "horiz_mps": 5.5, "az_deg": 270.0, "down_mps": -2.0},
                ],
            },
        },
    ]
    return eps


def _eval_candidate_worker(task: tuple[int, str, dict[str, Any], dict[str, Any]]) -> dict[str, Any]:
    cand_id, kind, cfg_dict, ep = task
    from scripts.paper.pid_rev8 import REV8CascadedPID
    from src.envs import FixedWingEnv

    env = FixedWingEnv(
        aircraft_config_path=_ROOT / "configs" / "aircraft" / "rev8_22.json",
        sensor_config_path=_ROOT / "configs" / "sensors" / "cots_esp32s3_suite.json",
        stages_config_path=_ROOT / "configs" / "environment" / "rev8_altitude.json",
        reward_config_path=_ROOT / "configs" / "reward" / "rev8_altitude.json",
        stage_id="S7_waypoints",
    )
    try:
        opts: dict[str, Any] = {"stage_id": "S7_waypoints", "mission": {"families": [ep["family"]], "held_out": False}}
        if ep["wind"] is not None:
            opts["wind_field"] = ep["wind"]
        obs, info = env.reset(seed=ep["seed"], options=opts)

        if kind == "PID_L1":
            ctrl = REV8CascadedPID(use_differential_assist=False)
        else:
            ctrl = ClassicalL1TECS(L1TECSConfig(**cfg_dict))
        ctrl.reset(info)

        ct_sq, alt_sq, ias_sq, slew_sq = [], [], [], []
        min_tas = float(info["sim_state"].tas_mps)
        prev_a = None
        viols: list[str] = []
        comp = False
        done = False
        while not done:
            act = ctrl.compute_action_from_obs(obs, env._last_meas)
            if prev_a is not None:
                slew_sq.append(float(np.mean(np.square(np.asarray(act) - np.asarray(prev_a)))))
            prev_a = act
            obs, _, term, trunc, info = env.step(act)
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
            "cand_id": cand_id,
            "kind": kind,
            "ep_tag": ep["tag"],
            "survived": len(viols) == 0,
            "completed": bool(comp and len(viols) == 0),
            "ct_rms_m": float(np.sqrt(np.mean(ct_sq))),
            "alt_rms_m": float(np.sqrt(np.mean(alt_sq))),
            "ias_rms_mps": float(np.sqrt(np.mean(ias_sq))),
            "min_airspeed_margin_mps": float(min_tas - V_STALL_200M_MPS),
            "slew_rms": float(np.sqrt(np.mean(slew_sq))) if slew_sq else 0.0,
        }
    finally:
        env.close()


def main() -> None:
    # Documented 12-candidate grid for L1 + TECS (vs frozen PID_L1 = cand 0)
    candidates: list[tuple[int, str, dict[str, Any]]] = [(0, "PID_L1", {})]
    grid = [
        L1TECSConfig(l1_period_s=14.0, l1_damping=0.72, tecs_throttle_kp=2.4, tecs_pitch_kp=1.2, tecs_speed_weight=1.2, preview_curv_weight=0.30),
        L1TECSConfig(l1_period_s=16.0, l1_damping=0.75, tecs_throttle_kp=2.6, tecs_pitch_kp=1.35, tecs_speed_weight=1.3, preview_curv_weight=0.35),
        L1TECSConfig(l1_period_s=18.0, l1_damping=0.75, tecs_throttle_kp=2.6, tecs_pitch_kp=1.35, tecs_speed_weight=1.3, preview_curv_weight=0.35),
        L1TECSConfig(l1_period_s=12.0, l1_damping=0.72, tecs_throttle_kp=2.8, tecs_pitch_kp=1.40, tecs_speed_weight=1.4, preview_curv_weight=0.40),
        L1TECSConfig(l1_period_s=13.0, l1_damping=0.75, tecs_throttle_kp=2.2, tecs_pitch_kp=1.10, tecs_speed_weight=1.5, preview_curv_weight=0.25),
        L1TECSConfig(l1_period_s=15.0, l1_damping=0.80, tecs_throttle_kp=3.0, tecs_pitch_kp=1.50, tecs_speed_weight=1.6, preview_curv_weight=0.35),
        L1TECSConfig(l1_period_s=12.0, l1_damping=0.78, tecs_throttle_kp=2.6, tecs_pitch_kp=1.25, tecs_speed_weight=1.6, preview_curv_weight=0.20),
        L1TECSConfig(l1_period_s=14.0, l1_damping=0.75, tecs_throttle_kp=2.4, tecs_pitch_kp=1.00, tecs_speed_weight=1.8, preview_curv_weight=0.30, underspeed_mps=10.0),
        L1TECSConfig(l1_period_s=11.0, l1_damping=0.75, tecs_throttle_kp=2.8, tecs_pitch_kp=1.35, tecs_speed_weight=1.5, preview_curv_weight=0.30),
        L1TECSConfig(l1_period_s=13.0, l1_damping=0.70, tecs_throttle_kp=2.5, tecs_pitch_kp=1.30, tecs_speed_weight=1.4, preview_curv_weight=0.35, alt_to_climb_kp=0.28),
        L1TECSConfig(l1_period_s=15.0, l1_damping=0.72, tecs_throttle_kp=2.8, tecs_pitch_kp=1.45, tecs_speed_weight=1.3, preview_curv_weight=0.45, diff_ay_gain=0.20),
        L1TECSConfig(l1_period_s=12.0, l1_damping=0.75, tecs_throttle_kp=2.5, tecs_pitch_kp=1.20, tecs_speed_weight=1.5, preview_curv_weight=0.25, diff_ay_gain=0.0),
    ]
    for idx, gcfg in enumerate(grid, start=1):
        candidates.append((idx, "L1_TECS", asdict(gcfg)))

    eps = _build_training_episodes()
    tasks = [(cid, kind, cdict, ep) for cid, kind, cdict in candidates for ep in eps]

    with PaperWorkerPool() as pool:
        rows = pool.run(tasks, _eval_candidate_worker, sort_key=lambda r: (r["cand_id"], r["ep_tag"]), label="phase2_tune_l1_tecs")

    summaries = []
    for cid, kind, cdict in candidates:
        sub = [r for r in rows if r["cand_id"] == cid]
        surv = float(np.mean([r["survived"] for r in sub]))
        comp = float(np.mean([r["completed"] for r in sub]))
        ct = float(np.mean([r["ct_rms_m"] for r in sub]))
        alt = float(np.mean([r["alt_rms_m"] for r in sub]))
        ias = float(np.mean([r["ias_rms_mps"] for r in sub]))
        margin = float(np.min([r["min_airspeed_margin_mps"] for r in sub]))
        slew = float(np.mean([r["slew_rms"] for r in sub]))
        # Balanced score: completion/survival first, then low CT + low Alt + airspeed margin
        score = 100.0 * (surv + comp) - ct - 4.0 * alt - 5.0 * ias + 2.0 * min(margin, 0.5)
        summaries.append(
            {
                "cand_id": cid,
                "kind": kind,
                "config": cdict,
                "survival_rate": round(surv, 4),
                "completion_rate": round(comp, 4),
                "ct_rms_m": round(ct, 3),
                "alt_rms_m": round(alt, 3),
                "ias_rms_mps": round(ias, 4),
                "min_airspeed_margin_mps": round(margin, 3),
                "slew_rms": round(slew, 5),
                "train_score": round(score, 3),
            }
        )

    l1_only = sorted([s for s in summaries if s["kind"] == "L1_TECS"], key=lambda s: -s["train_score"])
    best_l1 = l1_only[0]
    payload = {
        "tuning_budget_candidates": len(grid),
        "training_seeds": [e["seed"] for e in eps],
        "pid_l1_ref": summaries[0],
        "best_l1_tecs": best_l1,
        "all_candidates": summaries,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("PID_L1 (train):", summaries[0])
    print("Best L1_TECS (train):", best_l1)


if __name__ == "__main__":
    main()
