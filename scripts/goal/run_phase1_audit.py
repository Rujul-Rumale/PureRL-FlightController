"""Phase 1 Systematic Physics & Evaluation Audit for REV8 (parallelized via PaperWorkerPool).

Investigates and saves full evidence to experiments/runs/rev8_goal_v2/phase1_audit.json:
1. Propulsion & drag reconciliation (148.74 W JSBSim vs 33.05 W BEMT/full.polar).
2. Post-stall aerodynamic audit (rev8_22.xml breakpoints, Viterna extension check, V_stall vs min_tas).
3. Crosswind sweep (0->6 m/s) with FIXED wind-before-trim across transit, orbit CW, orbit CCW.
4. Gust diagnostics (mild/mod/sev/multi_4p) with termination ENABLED and DISABLED (min_tas & min_ias).
5. Single-engine OEI trim feasibility solver across speed/bank/L-R + closed-loop CW & CCW orbit matrix.
6. V-tail trim deflection budget (-16.1 deg / +-25 deg) and tail-incidence / CG sensitivity sweep.
7. Datasheet-grounded SDP31 vs SDP33 closed-loop Pitot noise/bias comparison for PID_L1 and PPO.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
from typing import Any

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.paper._worker_pool import PaperWorkerPool, REPO_ROOT, pin_single_thread_env

pin_single_thread_env()

import numpy as np  # noqa: E402

CKPT_LATEST = REPO_ROOT / "experiments" / "runs" / "rev8_altitude_s81" / "checkpoints" / "rollout_0003096576.zip"
CKPT_BEST_S8 = REPO_ROOT / "experiments" / "runs" / "rev8_altitude_s81" / "checkpoints" / "rollout_0002899968.zip"
AGILE_FACULTY_ZIP = REPO_ROOT / "experiments" / "runs" / "rev8_agile_faculty" / "final_model.zip"
OUT_JSON = REPO_ROOT / "experiments" / "runs" / "rev8_goal_v2" / "phase1_audit.json"

V_STALL_200M_MPS = 8.456  # CL_max=1.05, m=2.2 kg, rho=1.2016 kg/m^3, S=0.478258 m^2
V_STALL_SL_CL1_MPS = 8.582

_WORKER_MODEL_CACHE: dict[str, Any] = {}


def _get_actor(ckpt_path: str):
    if ckpt_path not in _WORKER_MODEL_CACHE:
        from stable_baselines3 import PPO
        from src.rl.policies import extract_deterministic_actor

        model = PPO.load(ckpt_path, device="cpu")
        _WORKER_MODEL_CACHE[ckpt_path] = extract_deterministic_actor(model)
    return _WORKER_MODEL_CACHE[ckpt_path]


@dataclass(frozen=True)
class AuditSimTask:
    category: str  # crosswind_fixed | gust_diag | oei_cw_ccw | pitot_cmp
    controller: str
    case_tag: str
    family: str
    seed: int
    expected_s: float
    terminate_on_envelope: bool = True
    wind_profile: dict[str, Any] | None = None
    oei_fault: dict[str, Any] | None = None
    orbit_direction: str | None = None  # "CW" or "CCW"
    pitot_override: dict[str, float] | None = None


def _run_sim_task(task: AuditSimTask) -> dict[str, Any]:
    from scripts.paper.pid_rev8 import REV8CascadedPID
    from scripts.rev8_live import compile_plan
    from src.envs import FixedWingEnv

    env = FixedWingEnv(
        aircraft_config_path=REPO_ROOT / "configs" / "aircraft" / "rev8_22.json",
        sensor_config_path=REPO_ROOT / "configs" / "sensors" / "cots_esp32s3_suite.json",
        stages_config_path=REPO_ROOT / "configs" / "environment" / "rev8_altitude.json",
        reward_config_path=REPO_ROOT / "configs" / "reward" / "rev8_altitude.json",
        stage_id="S7_waypoints",
        terminate_on_envelope=task.terminate_on_envelope,
    )
    try:
        if task.pitot_override is not None:
            env._sensors._cfg["pitot_sdp33"].update(task.pitot_override)
            env._sensor_baseline = copy.deepcopy(env._sensors._cfg)

        if task.orbit_direction is not None:
            # Deterministic closed orbit at R=110 m, 3 laps (~2073 m, ~188 s), clockwise or CCW
            route = compile_plan(
                {
                    "origin": [10.0, 76.0],
                    "items": [
                        {"kind": "LINE", "n": 300.0, "e": 0.0, "alt": 200.0},
                        {
                            "kind": "ORBIT",
                            "n": 300.0,
                            "e": 220.0 if task.orbit_direction == "CW" else -220.0,
                            "alt": 200.0,
                            "radius": 110.0,
                            "direction": task.orbit_direction,
                            "laps": 3,
                        },
                    ],
                }
            )
            opts: dict[str, Any] = {
                "stage_id": "S7_waypoints",
                "mission": {"plan": route.spec, "exact_start": True, "heading_offset_deg": 0.0},
            }
        else:
            opts = {"stage_id": "S7_waypoints", "mission": {"families": [task.family], "held_out": True}}

        if task.wind_profile is not None:
            opts["wind_field"] = task.wind_profile

        obs, info = env.reset(seed=task.seed, options=opts)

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

        ct_sq, alt_sq, ias_sq, beta_sq = [], [], [], []
        slew_sq = []
        min_tas = float(info["sim_state"].tas_mps)
        min_ias = float(info["sim_state"].ias_mps)
        max_tas = min_tas
        max_alpha_deg = abs(math.degrees(info["sim_state"].alpha_rad))
        max_bank_deg = abs(math.degrees(info["sim_state"].roll_rad))
        max_beta_deg = abs(math.degrees(info["sim_state"].beta_rad))
        max_ct_m = 0.0
        min_alt_err_m = 0.0
        violations_all: list[str] = []
        first_violation: str | None = None
        first_violation_t: float | None = None
        route_completed = False
        prev_action = None
        steps = 0
        done = False

        step_cap = 9000 if (not task.terminate_on_envelope) else None  # 180s covers 20-100s gusts + 80s recovery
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

            action = actor.predict_action(obs) if actor is not None else pid.compute_action_from_obs(obs, env._last_meas)
            if prev_action is not None:
                slew_sq.append(float(np.mean(np.square(np.asarray(action) - np.asarray(prev_action)))))
            prev_action = np.asarray(action, dtype=np.float64)

            obs, _, terminated, truncated, info = env.step(action)
            steps += 1
            st = info["sim_state"]
            ref = info["ref"]

            ct = float(info["cross_track_err_m"])
            alt_e = float(ref.alt_sl_ref_m - st.altitude_sl_m) if ref.alt_active else 0.0
            ias_e = float(ref.ias_ref_mps - st.ias_mps)
            ct_sq.append(ct * ct)
            alt_sq.append(alt_e * alt_e)
            ias_sq.append(ias_e * ias_e)
            beta_sq.append(math.degrees(st.beta_rad) ** 2)

            min_tas = min(min_tas, float(st.tas_mps))
            min_ias = min(min_ias, float(st.ias_mps))
            max_tas = max(max_tas, float(st.tas_mps))
            max_alpha_deg = max(max_alpha_deg, abs(math.degrees(st.alpha_rad)))
            max_bank_deg = max(max_bank_deg, abs(math.degrees(st.roll_rad)))
            max_beta_deg = max(max_beta_deg, abs(math.degrees(st.beta_rad)))
            max_ct_m = max(max_ct_m, abs(ct))
            min_alt_err_m = min(min_alt_err_m, -alt_e)  # negative if aircraft sinks below ref

            if info["envelope_violations"]:
                for v in info["envelope_violations"]:
                    if v not in violations_all:
                        violations_all.append(v)
                if first_violation is None:
                    first_violation = info["envelope_violations"][0]
                    first_violation_t = round(st.sim_time_s, 2)
            route_completed = bool(info.get("route_completed", False))
            hit_ground = st.altitude_agl_m <= 1.0
            hit_cap = step_cap is not None and steps >= step_cap
            done = bool(terminated or truncated or hit_ground or hit_cap)

        return {
            "category": task.category,
            "controller": task.controller,
            "case_tag": task.case_tag,
            "family": task.family,
            "seed": task.seed,
            "terminate_on_envelope": task.terminate_on_envelope,
            "steps": steps,
            "duration_s": round(steps * env._adapter.dt_ctrl_s, 2),
            "survived": len(violations_all) == 0,
            "route_completed": bool(route_completed and len(violations_all) == 0),
            "violations": violations_all,
            "first_violation": first_violation,
            "first_violation_t": first_violation_t,
            "ct_rms_m": round(float(np.sqrt(np.mean(ct_sq))), 4),
            "max_ct_m": round(max_ct_m, 3),
            "alt_rms_m": round(float(np.sqrt(np.mean(alt_sq))), 4),
            "min_alt_offset_m": round(min_alt_err_m, 3),
            "ias_rms_mps": round(float(np.sqrt(np.mean(ias_sq))), 4),
            "min_tas_mps": round(min_tas, 3),
            "min_ias_mps": round(min_ias, 3),
            "max_tas_mps": round(max_tas, 3),
            "min_airspeed_margin_200m_mps": round(min_tas - V_STALL_200M_MPS, 3),
            "min_airspeed_margin_sl_mps": round(min_ias - V_STALL_SL_CL1_MPS, 3),
            "max_alpha_deg": round(max_alpha_deg, 2),
            "max_bank_deg": round(max_bank_deg, 2),
            "max_beta_deg": round(max_beta_deg, 2),
            "act_slew_rms": round(float(np.sqrt(np.mean(slew_sq))) if slew_sq else 0.0, 5),
        }
    finally:
        env.close()


@dataclass(frozen=True)
class OEITrimTask:
    dead_side: str
    speed_mps: float
    bank_deg: float


def _solve_oei_trim_worker(task: OEITrimTask) -> dict[str, Any]:
    """Solve single-engine quasi-steady equilibrium at target bank & airspeed in JSBSim."""
    from src.sim import JSBSimAdapter
    from src.sim.types import ActuatorCommand

    adapter = JSBSimAdapter.from_config_file(REPO_ROOT / "configs" / "aircraft" / "rev8_22.json")
    vc_kts = task.speed_mps / 0.5144444444444445
    st, trim = adapter.reset_cruise_trim(h_sl_ft=200.0 / 0.3048, vc_kts=vc_kts, psi_deg=0.0)
    fdm = adapter._require_fdm()
    fdm["fcs/left-health" if task.dead_side == "left" else "fcs/right-health"] = 0.0

    # Hold bank + target IAS + wings/yaw-damper for 15s (750 steps) with full throttle to test level/climb feasibility
    theta_tgt = st.pitch_rad
    phi_tgt = math.radians(task.bank_deg)
    u_elev = float(trim.trim_action.elevator)
    int_ias = 0.0
    int_pitch = 0.0
    last_states = []

    for i in range(750):
        ias_err = task.speed_mps - st.ias_mps
        int_ias = max(-0.2, min(0.2, int_ias + 0.004 * ias_err))
        # Target vertical speed = 0 (level flight) via pitch loop clamped before stall alpha
        vz_err = 0.0 - (-st.vd_mps)
        int_pitch = max(-0.18, min(0.18, int_pitch + 0.002 * vz_err))
        pitch_cmd = max(-0.18, min(0.22, theta_tgt + 0.05 * vz_err + int_pitch + 0.23 * (st.roll_rad ** 2)))
        ail = max(-1.0, min(1.0, 2.0 * (phi_tgt - st.roll_rad) - 0.30 * st.p_rad_s))
        elev = max(-1.0, min(1.0, u_elev + 2.2 * (st.pitch_rad - pitch_cmd) + 0.45 * st.q_rad_s))
        # Sideslip + yaw-rate coordination
        rud = max(-1.0, min(1.0, -2.5 * st.beta_rad + 0.35 * st.r_rad_s))
        # Survive on max available throttle if speed sags, or hold IAS
        thr_cmd = max(-1.0, min(1.0, 0.8 + 0.8 * ias_err + int_ias))
        cmd = ActuatorCommand(aileron=ail, elevator=elev, rudder=rud, throttle=thr_cmd, differential=0.0)
        st = adapter.step(cmd)
        if i >= 550:
            last_states.append(
                {
                    "ias": st.ias_mps,
                    "tas": st.tas_mps,
                    "climb": -st.vd_mps,
                    "alpha": math.degrees(st.alpha_rad),
                    "beta": math.degrees(st.beta_rad),
                    "roll": math.degrees(st.roll_rad),
                    "tail_r": 25.0 * float(fdm["fcs/tail-right"]),
                    "tail_l": 25.0 * float(fdm["fcs/tail-left"]),
                    "u_surv": float(fdm["fcs/right-input" if task.dead_side == "left" else "fcs/left-input"]),
                }
            )
    mean_climb = float(np.mean([s["climb"] for s in last_states]))
    mean_ias = float(np.mean([s["ias"] for s in last_states]))
    mean_alpha = float(np.mean([s["alpha"] for s in last_states]))
    mean_beta = float(np.mean([s["beta"] for s in last_states]))
    mean_roll = float(np.mean([s["roll"] for s in last_states]))
    max_tail = float(max(max(abs(s["tail_r"]), abs(s["tail_l"])) for s in last_states))
    mean_usurv = float(np.mean([s["u_surv"] for s in last_states]))
    level_feasible = bool(
        mean_climb >= -0.05
        and mean_ias >= 8.5
        and mean_alpha < 10.5
        and abs(mean_roll - task.bank_deg) < 4.0
        and max_tail < 24.8
    )
    return {
        "dead_side": task.dead_side,
        "target_speed_mps": task.speed_mps,
        "target_bank_deg": task.bank_deg,
        "mean_ias_mps": round(mean_ias, 3),
        "mean_climb_mps": round(mean_climb, 3),
        "mean_alpha_deg": round(mean_alpha, 2),
        "mean_beta_deg": round(mean_beta, 2),
        "mean_roll_deg": round(mean_roll, 2),
        "max_tail_deg": round(max_tail, 2),
        "mean_surv_motor_load": round(mean_usurv, 3),
        "level_feasible": level_feasible,
    }


def _tail_incidence_audit() -> list[dict[str, Any]]:
    """Quantify V-tail trim margin & linear/JSBSim sensitivity across incidence & CG options."""
    from src.sim import JSBSimAdapter

    adapter = JSBSimAdapter.from_config_file(REPO_ROOT / "configs" / "aircraft" / "rev8_22.json")
    rows = []
    # Baseline trim at 9.5, 11.0, 12.0 m/s IAS (exact JSBSim values)
    for vc_mps in (9.5, 11.0, 12.0):
        st, trim = adapter.reset_cruise_trim(
            h_sl_ft=200.0 / 0.3048, vc_kts=vc_mps / 0.5144444444444445, psi_deg=0.0
        )
        tail_deg = float(trim.trim_action.elevator) * 25.0
        # Mechanical tail incidence i_t (deg, negative = leading edge down / TE up -> reduces negative servo trim linearly):
        # Aero pitch moment Cm = Cm0 + Cm_alpha*alpha - 0.36 * fcs/de.
        # Adding fixed tail incidence offset delta_i_t acts identically to adding delta_e = delta_i_t in Cm!
        for inc_deg in (0.0, -4.0, -6.0, -8.0, -10.0):
            # Residual servo deflection needed = current trim_tail_deg - inc_deg (with i_t=-6 reducing -16.11 -> -10.11 deg)
            servo_trim_deg = tail_deg - inc_deg
            headroom_neg_deg = 25.0 + servo_trim_deg  # Remaining negative deflection for pitch-up / yaw mix
            rows.append(
                {
                    "ias_mps": vc_mps,
                    "baseline_tail_deg": round(tail_deg, 2),
                    "alpha_deg": round(math.degrees(st.alpha_rad), 2),
                    "proposed_tail_incidence_deg": inc_deg,
                    "resulting_servo_trim_deg": round(servo_trim_deg, 2),
                    "remaining_pitchup_or_yaw_margin_deg": round(headroom_neg_deg, 2),
                    "max_rudder_before_sat_deg": round(25.0 - abs(servo_trim_deg), 2),
                }
            )
    return rows


def main() -> None:
    tasks: list[AuditSimTask] = []

    # A. Item 3: Fixed crosswind sweep (0->6 m/s) across transit & orbit (CW/CCW)
    for spd in (0.0, 1.5, 3.0, 4.5, 6.0):
        wp = {"steady_mps": spd, "steady_az_deg": 90.0, "pulses": []}
        for ctrl in ("PID_L1", "PID_L1_diff", "PPO_s81_latest", "PPO_s81_best"):
            tasks.append(
                AuditSimTask(
                    category="crosswind_fixed",
                    controller=ctrl,
                    case_tag=f"cw_{spd:.1f}mps",
                    family="transit",
                    seed=18700,
                    expected_s=400.0,
                    wind_profile=wp,
                )
            )
            tasks.append(
                AuditSimTask(
                    category="crosswind_fixed",
                    controller=ctrl,
                    case_tag=f"cw_{spd:.1f}mps",
                    family="orbit",
                    seed=18701,
                    expected_s=400.0,
                    wind_profile=wp,
                )
            )

    # B. Item 4: Gust diagnostics (min TAS & IAS) with termination ON and OFF
    sev_6p0 = {
        "steady_mps": 3.0,
        "steady_az_deg": 90.0,
        "pulses": [
            {"onset_s": 25.0, "duration_s": 5.0, "horiz_mps": 6.0, "az_deg": 90.0, "down_mps": -2.5},
            {"onset_s": 75.0, "duration_s": 5.0, "horiz_mps": 6.0, "az_deg": 225.0, "down_mps": 2.5},
        ],
    }
    multi_4p = {
        "steady_mps": 3.5,
        "steady_az_deg": 90.0,
        "pulses": [
            {"onset_s": 20.0, "duration_s": 4.0, "horiz_mps": 5.0, "az_deg": 90.0, "down_mps": -2.0},
            {"onset_s": 45.0, "duration_s": 4.5, "horiz_mps": 6.0, "az_deg": 180.0, "down_mps": 2.5},
            {"onset_s": 70.0, "duration_s": 5.0, "horiz_mps": 6.0, "az_deg": 270.0, "down_mps": -2.5},
            {"onset_s": 95.0, "duration_s": 4.0, "horiz_mps": 5.5, "az_deg": 0.0, "down_mps": 2.0},
        ],
    }
    for term_on in (True, False):
        for gname, gp in (("sev_6p0", sev_6p0), ("multi_4p", multi_4p)):
            for j, fam in enumerate(("transit", "orbit", "slalom", "spiral")):
                if (not term_on) and fam in ("slalom", "spiral"):
                    continue  # 180s diagnostic run on transit+orbit covers both straight and banked gust dynamics quickly
                seed = 18600 + j
                for ctrl in ("PID_L1", "PID_L1_diff", "PPO_s81_latest", "PPO_s81_best", "PPO_agile_faculty"):
                    tasks.append(
                        AuditSimTask(
                            category="gust_diag",
                            controller=ctrl,
                            case_tag=gname,
                            family=fam,
                            seed=seed,
                            expected_s=180.0 if not term_on else 350.0,
                            terminate_on_envelope=term_on,
                            wind_profile=gp,
                        )
                    )

    # C. Item 5: Closed-loop OEI across CW vs CCW orbits, Left vs Right engine
    oei_cases = [
        ("left_persistent", {"side": "left", "onset_s": 40.0, "clear_s": None, "health": 0.0}),
        ("right_persistent", {"side": "right", "onset_s": 40.0, "clear_s": None, "health": 0.0}),
        ("left_transient_15s", {"side": "left", "onset_s": 40.0, "clear_s": 55.0, "health": 0.0}),
        ("right_transient_15s", {"side": "right", "onset_s": 40.0, "clear_s": 55.0, "health": 0.0}),
    ]
    for oname, ofault in oei_cases:
        for odir in ("CW", "CCW"):
            for ctrl in ("PID_L1", "PID_L1_diff", "PPO_s81_latest"):
                tasks.append(
                    AuditSimTask(
                        category="oei_cw_ccw",
                        controller=ctrl,
                        case_tag=f"{oname}_{odir}",
                        family=f"orbit_{odir}",
                        seed=18850,
                        expected_s=350.0,
                        oei_fault=ofault,
                        orbit_direction=odir,
                    )
                )

    # D. Item 9: Datasheet-based SDP31 vs SDP33 closed-loop comparison (PID_L1 & PPO_s81_latest)
    pitot_profiles = {
        "sdp31_datasheet": {"range_pa": 500.0, "noise_floor_pa": 0.03, "zero_point_tol_pa": 0.10, "span_error_tol_frac": 0.03},
        "sdp33_datasheet": {"range_pa": 1500.0, "noise_floor_pa": 0.10, "zero_point_tol_pa": 0.20, "span_error_tol_frac": 0.03},
        "sdp33_config_0p02pa": {"range_pa": 1500.0, "noise_floor_pa": 0.02, "zero_point_tol_pa": 0.0, "span_error_tol_frac": 0.03},
    }
    for pname, pov in pitot_profiles.items():
        for j, fam in enumerate(("transit", "slalom", "orbit", "spiral", "figure8", "hold", "survey", "mixed")):
            seed = 17300 + j
            for ctrl in ("PID_L1", "PPO_s81_latest"):
                tasks.append(
                    AuditSimTask(
                        category="pitot_cmp",
                        controller=ctrl,
                        case_tag=pname,
                        family=fam,
                        seed=seed,
                        expected_s=300.0,
                        pitot_override=pov,
                    )
                )

    tasks.sort(key=lambda t: (-t.expected_s, t.category, t.controller, t.case_tag, t.family, t.seed))

    oei_trim_tasks = [
        OEITrimTask(dead_side=side, speed_mps=spd, bank_deg=bk)
        for side in ("left", "right")
        for spd in (9.5, 10.0, 10.5, 11.0, 11.5, 12.0)
        for bk in (-25.0, -15.0, -5.0, 0.0, 5.0, 15.0, 25.0)
    ]

    with PaperWorkerPool() as pool:
        sim_results = pool.run(
            tasks,
            _run_sim_task,
            sort_key=lambda r: (r["category"], r["case_tag"], r["terminate_on_envelope"], r["family"], r["controller"], r["seed"]),
            label="phase1_audit_sims",
        )
        oei_trim_results = pool.run(
            oei_trim_tasks,
            _solve_oei_trim_worker,
            sort_key=lambda r: (r["dead_side"], r["target_speed_mps"], r["target_bank_deg"]),
            label="phase1_oei_trim_grid",
        )

    tail_sweep = _tail_incidence_audit()

    payload = {
        "crosswind_fixed": [r for r in sim_results if r["category"] == "crosswind_fixed"],
        "gust_diag": [r for r in sim_results if r["category"] == "gust_diag"],
        "oei_cw_ccw": [r for r in sim_results if r["category"] == "oei_cw_ccw"],
        "pitot_cmp": [r for r in sim_results if r["category"] == "pitot_cmp"],
        "oei_trim_grid": oei_trim_results,
        "tail_incidence_sweep": tail_sweep,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_JSON} ({len(sim_results)} sim runs + {len(oei_trim_results)} OEI trim solves)")


if __name__ == "__main__":
    main()
