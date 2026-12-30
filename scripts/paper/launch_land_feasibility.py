"""Standalone 3-DOF longitudinal hand-launch (T1) and belly self-landing (L1) feasibility study.

Note: REV8 JSBSim XML models (models/aircraft/rev8_{20,22,24}.xml) leave <ground_reactions />
empty and enforce min_agl_m = 15.0 m in RL training. This standalone 3-DOF longitudinal solver
combines the real REV8 VSPAERO full-airframe polar (models/rev8/full.polar), REV8 wing/prop
geometry from rev8_22.xml (S = 0.478258 m^2, b = 2.286003 m, twin tractor lower blade tip at
z = -0.149 m), JSBSim/EstimatedPropulsionMap thrust curves, and Wieselsberger ground effect to
quantify launch envelopes and autonomous prop-off belly landing envelopes in parallel across workers.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from scripts.paper._worker_pool import PaperWorkerPool, REPO_ROOT, pin_single_thread_env

pin_single_thread_env()

import numpy as np  # noqa: E402

OUT_JSON = REPO_ROOT / "experiments" / "runs" / "rev8_paper_benchmarks" / "launch_land.json"

G = 9.80665
RHO = 1.225
WING_S_M2 = 0.478258
WING_SPAN_M = 2.286003
PROP_HUB_Z_M = -0.022
PROP_RADIUS_M = 0.127  # D = 10 in -> R = 0.127 m -> lower tip z = -0.149 m
HAND_RELEASE_AGL_M = 1.60
MIN_SAFE_LAUNCH_CLEARANCE_M = 0.35
RL_HANDOFF_AGL_M = 15.0
PROP_CUTOFF_AGL_M = 2.50  # Cut & park folding blades well above ground contact


def _load_polar() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load exact models/rev8/full.polar (multi-line header safe) with post-stall roll-off."""
    lines = [
        ln.strip()
        for ln in (REPO_ROOT / "models" / "rev8" / "full.polar").read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    header_idx = next(i for i, ln in enumerate(lines) if "AoA" in ln.split())
    header = lines[header_idx].split()
    aoa_col = header.index("AoA")
    cl_col = header.index("CLtot" if "CLtot" in header else "CL")
    cd_col = header.index("CDtot")
    cmy_col = header.index("CMytot" if "CMytot" in header else "CMy")
    rows = []
    for ln in lines[header_idx + 1 :]:
        parts = ln.split()
        if len(parts) != len(header):
            continue
        try:
            rows.append([float(x) for x in parts])
        except ValueError:
            continue
    rows.sort(key=lambda r: r[aoa_col])
    aoa = np.array([r[aoa_col] for r in rows], dtype=np.float64)
    cl = np.array([r[cl_col] for r in rows], dtype=np.float64)
    cd = np.array([r[cd_col] for r in rows], dtype=np.float64)
    cmy = np.array([r[cmy_col] for r in rows], dtype=np.float64)

    # Realistic post-stall CL drop and drag spike beyond +12 deg AoA
    if aoa[-1] <= 12.5:
        aoa = np.append(aoa, [14.0, 16.0, 18.0, 22.0])
        cl = np.append(cl, [1.05, 0.72, 0.58, 0.52])
        cd = np.append(cd, [0.220, 0.320, 0.420, 0.550])
        cmy = np.append(cmy, [-0.14, -0.16, -0.18, -0.22])
    return aoa, cl, cd, cmy


def _build_thrust_curve_points(config_id: str) -> tuple[float, list[float], list[float], float]:
    """Build (mass_kg, speeds_mps, max_thrust_n, cutoff_scale) for each propulsion option."""
    if config_id == "rev8_20":
        mass = 2.0
        cfg_file = REPO_ROOT / "configs" / "aircraft" / "rev8_20.json"
        scale = 1.0
    elif config_id == "rev8_22":
        mass = 2.2
        cfg_file = REPO_ROOT / "configs" / "aircraft" / "rev8_22.json"
        scale = 1.0
    elif config_id == "rev8_24":
        mass = 2.4
        cfg_file = REPO_ROOT / "configs" / "aircraft" / "rev8_24.json"
        scale = 1.0
    elif config_id == "rev8_sunnysky_3s":
        # SunnySky X2212 980KV 3S (~17.07 N twin static vs 10.67 N baseline = 1.60x)
        mass = 2.2
        cfg_file = REPO_ROOT / "configs" / "aircraft" / "rev8_22.json"
        scale = 870.0 / (544.0)
    elif config_id == "rev8_emax_mt2213_3s":
        # EMAX MT2213 935KV 3S (~12.55 N twin static vs 10.67 N baseline = 1.176x)
        mass = 2.2
        cfg_file = REPO_ROOT / "configs" / "aircraft" / "rev8_22.json"
        scale = 640.0 / 544.0
    elif config_id == "rev7_pusher_3s":
        # Single pusher 3S (6.67 N peak thrust, ~5.335 N derated vs 10.67 N twin)
        mass = 2.2
        cfg_file = REPO_ROOT / "configs" / "aircraft" / "rev8_22.json"
        scale = 0.50
    else:
        raise ValueError(f"Unknown config_id {config_id}")

    from src.sim.propulsion import EstimatedPropulsionMap

    prop_map = EstimatedPropulsionMap(
        REPO_ROOT / "configs" / "aircraft" / "uav_rev7_propulsion.json",
        "3S",
        "lower",
    )
    speeds = [float(v) for v in np.linspace(0.0, 18.0, 37)]
    tmax = [2.0 * prop_map.estimate(1.0, v).thrust_n * scale for v in speeds]
    return mass, speeds, tmax, float(tmax[0] / (mass * G))


def _simulate_hand_launch_worker(task: tuple[Any, ...]) -> dict[str, Any]:
    """Worker: integrate 3-DOF point-mass launch trajectory from hand release to 15 m AGL or termination."""
    (
        config_id,
        mass_kg,
        v0_mps,
        gamma0_deg,
        arm_delay_s,
        v_speeds,
        t_max_vals,
        aoa_grid,
        cl_grid,
        cd_grid,
        record_trace,
    ) = task
    dt = 0.01
    t = 0.0
    x = 0.0
    h = HAND_RELEASE_AGL_M
    v = float(v0_mps)
    gamma = math.radians(gamma0_deg)

    # Target climb controller schedules pitch attitude to protect stall alpha <= 11 deg
    # and gently pull into climb once speed exceeds 9.5 m/s
    v_speeds_np = np.asarray(v_speeds, dtype=np.float64)
    t_max_np = np.asarray(t_max_vals, dtype=np.float64)

    min_h = h
    min_v = v
    max_alpha = 0.0
    stalled = False
    ground_strike = False
    reached_cruise_s = None
    reached_15m_s = None
    trace = []

    theta = gamma + math.radians(4.0)
    for step_idx in range(3000):  # up to 30 s
        if v < 2.0:
            stalled = True
            break
        # Onboard hand-launch pitch law:
        # Pitch slightly nose-high after throw; steeper throw above stall or slow toss pushes AoA past 12 deg.
        if t < arm_delay_s or v < 9.0:
            desired_theta = min(math.radians(16.0), max(math.radians(6.0), gamma + math.radians(9.5) - 0.14 * (v * math.sin(gamma))))
        else:
            desired_theta = min(gamma + math.radians(11.0), math.radians(14.5))
        max_step = math.radians(35.0) * dt
        theta += max(-max_step, min(max_step, desired_theta - theta))
        alpha_rad = max(-math.radians(4.0), min(math.radians(20.0), theta - gamma))
        alpha_deg = math.degrees(alpha_rad)
        max_alpha = max(max_alpha, alpha_deg)
        if alpha_deg > 12.5 or v < 6.4:
            stalled = True

        cl = float(np.interp(alpha_deg, aoa_grid, cl_grid))
        cd = float(np.interp(alpha_deg, aoa_grid, cd_grid))
        q_dyn = 0.5 * RHO * v * v
        lift = q_dyn * WING_S_M2 * cl
        drag = q_dyn * WING_S_M2 * cd

        # Smooth motor spin-up ramp over 0.20 s after arming delay
        if t < arm_delay_s:
            thrust = 0.0
        else:
            ramp = min(1.0, (t - arm_delay_s) / 0.20)
            thrust = ramp * float(np.interp(v, v_speeds_np, t_max_np))

        dv = (thrust * math.cos(alpha_rad) - drag - mass_kg * G * math.sin(gamma)) / mass_kg
        dgamma = (thrust * math.sin(alpha_rad) + lift - mass_kg * G * math.cos(gamma)) / (mass_kg * v)
        vz = v * math.sin(gamma)
        vx = v * math.cos(gamma)

        if record_trace and step_idx % 5 == 0:
            trace.append(
                {
                    "t_s": round(t, 3),
                    "x_m": round(x, 2),
                    "h_agl_m": round(h, 3),
                    "v_mps": round(v, 3),
                    "gamma_deg": round(math.degrees(gamma), 2),
                    "alpha_deg": round(alpha_deg, 2),
                    "thrust_n": round(thrust, 3),
                }
            )

        t += dt
        x += vx * dt
        h += vz * dt
        v += dv * dt
        gamma += dgamma * dt
        min_h = min(min_h, h)
        min_v = min(min_v, v)

        if h <= 0.15:  # Wing/belly/prop strike threshold from release height
            ground_strike = True
            break
        if reached_cruise_s is None and v >= 11.0:
            reached_cruise_s = round(t, 2)
        if reached_15m_s is None and h >= RL_HANDOFF_AGL_M:
            reached_15m_s = round(t, 2)
            break

    success = (not ground_strike) and (not stalled) and (min_h >= MIN_SAFE_LAUNCH_CLEARANCE_M) and (reached_15m_s is not None)
    return {
        "config_id": config_id,
        "mass_kg": mass_kg,
        "v0_mps": float(v0_mps),
        "gamma0_deg": float(gamma0_deg),
        "arm_delay_s": float(arm_delay_s),
        "success": bool(success),
        "ground_strike": bool(ground_strike),
        "stalled": bool(stalled),
        "min_agl_m": round(min_h, 3),
        "min_speed_mps": round(min_v, 3),
        "max_alpha_deg": round(max_alpha, 2),
        "time_to_11mps_s": reached_cruise_s,
        "time_to_15m_agl_s": reached_15m_s,
        "horizontal_dist_to_15m_m": round(x, 1) if reached_15m_s else None,
        "trace": trace if record_trace else None,
    }


def _simulate_belly_landing_worker(task: tuple[Any, ...]) -> dict[str, Any]:
    """Worker: simulate 15 m -> 0 m autonomous belly landing with prop cutoff and Wieselsberger ground effect."""
    (
        config_id,
        mass_kg,
        gamma_app_deg,
        v_app_mps,
        cutoff_agl_m,
        flare_start_agl_m,
        mu_turf,
        aoa_grid,
        cl_grid,
        cd_grid,
        record_trace,
    ) = task
    dt = 0.01
    t = 0.0
    x = 0.0
    h = RL_HANDOFF_AGL_M
    v = float(v_app_mps)
    gamma = math.radians(gamma_app_deg)

    max_flare_g = 1.0
    prop_cut = False
    prop_cut_t = None
    prop_cut_x = None
    touchdown = None
    trace = []

    # Crow / flaperon drag increment (+0.022 dCD0 enables steep -5 deg unpowered glide vs float)
    d_cd0 = 0.022
    gamma_target_rad = math.radians(gamma_app_deg)
    pre_stall = aoa_grid <= 12.0
    aoa_lin = aoa_grid[pre_stall]
    cl_lin = cl_grid[pre_stall]

    for step_idx in range(5000):  # up to 50 s
        h_eff = max(0.12, h)
        ratio = 16.0 * h_eff / WING_SPAN_M
        phi_ige = (ratio * ratio) / (1.0 + ratio * ratio)
        q_dyn = max(1.0, 0.5 * RHO * v * v)

        if (not prop_cut) and h <= cutoff_agl_m:
            prop_cut = True
            prop_cut_t = round(t, 2)
            prop_cut_x = round(x, 1)

        if not prop_cut:
            # Closed-loop glideslope & airspeed hold during stabilized approach (15 m -> 2.5 m)
            cl_cmd = (mass_kg * G * math.cos(gamma) + 2.2 * mass_kg * v * (gamma_target_rad - gamma)) / (q_dyn * WING_S_M2)
            alpha_deg = max(-2.0, min(10.5, float(np.interp(cl_cmd, cl_lin, aoa_lin))))
            cl = float(np.interp(alpha_deg, aoa_grid, cl_grid))
            cd0 = 0.032 + d_cd0
            cd_polar = float(np.interp(alpha_deg, aoa_grid, cd_grid))
            cd = cd0 + max(0.0, cd_polar - 0.032) * phi_ige
            drag = q_dyn * WING_S_M2 * cd
            thrust_eq = drag + mass_kg * G * math.sin(gamma_target_rad)
            thrust = max(0.0, min(10.0, thrust_eq + 1.8 * (v_app_mps - v)))
            phase = "approach"
        else:
            thrust = 0.0
            if h > flare_start_agl_m:
                # Prop-off stabilized glide toward roundout window without ballooning
                cl_cmd = (mass_kg * G * math.cos(gamma) + 2.0 * mass_kg * v * (gamma_target_rad - gamma)) / (q_dyn * WING_S_M2)
                alpha_deg = max(-1.0, min(10.5, float(np.interp(cl_cmd, cl_lin, aoa_lin))))
                phase = "prop_off_glide"
            else:
                # Closed-loop IGE flare arresting sink rate to -0.35..-0.45 m/s gently into turf
                frac = max(0.0, min(1.0, h / max(0.2, flare_start_agl_m)))
                vz_entry = v * math.sin(gamma_target_rad)
                vz_target = -0.36 + (vz_entry + 0.36) * (frac ** 1.15)
                gamma_flare = math.asin(max(-0.25, min(-0.02, vz_target / max(5.0, v))))
                cl_cmd = (mass_kg * G * math.cos(gamma) + 3.2 * mass_kg * v * (gamma_flare - gamma)) / (q_dyn * WING_S_M2 * (1.0 + 0.12 * (1.0 - phi_ige)))
                alpha_deg = max(1.0, min(11.4, float(np.interp(cl_cmd, cl_lin, aoa_lin))))
                phase = "ige_flare"

            cl = float(np.interp(alpha_deg, aoa_grid, cl_grid)) * (1.0 + 0.12 * (1.0 - phi_ige))
            cd0 = 0.032 + d_cd0
            cd_polar = float(np.interp(alpha_deg, aoa_grid, cd_grid))
            cd = cd0 + max(0.0, cd_polar - 0.032) * phi_ige
            drag = q_dyn * WING_S_M2 * cd

        lift = q_dyn * WING_S_M2 * cl
        alpha_rad = math.radians(alpha_deg)
        load_g = lift / (mass_kg * G)
        max_flare_g = max(max_flare_g, load_g)

        dv = (thrust * math.cos(alpha_rad) - drag - mass_kg * G * math.sin(gamma)) / mass_kg
        dgamma = (thrust * math.sin(alpha_rad) + lift - mass_kg * G * math.cos(gamma)) / (mass_kg * v)
        vz = v * math.sin(gamma)
        vx = v * math.cos(gamma)

        if record_trace and step_idx % 5 == 0:
            trace.append(
                {
                    "t_s": round(t, 3),
                    "x_m": round(x, 2),
                    "h_agl_m": round(h, 3),
                    "v_mps": round(v, 3),
                    "vz_mps": round(vz, 3),
                    "alpha_deg": round(alpha_deg, 2),
                    "thrust_n": round(thrust, 3),
                    "phi_ige": round(phi_ige, 3),
                    "phase": phase,
                }
            )

        t += dt
        x += vx * dt
        h += vz * dt
        v += dv * dt
        gamma += dgamma * dt

        if h <= 0.07:  # Fuselage belly contact (prop stopped above 2.5 m so blade tip -0.149 m is parked/folded)
            td_vz = abs(v * math.sin(gamma))
            td_v = v
            # Belly slideout with aerodynamic residual drag/lift + Coulomb grass friction mu_turf
            x_slide = 0.0
            v_slide = td_v
            t_slide = 0.0
            while v_slide > 0.2 and t_slide < 20.0:
                q_s = 0.5 * RHO * v_slide * v_slide
                lift_s = min(mass_kg * G, q_s * WING_S_M2 * 0.65)
                drag_s = q_s * WING_S_M2 * 0.05
                normal_s = max(0.0, mass_kg * G - lift_s)
                a_decel = (drag_s + mu_turf * normal_s) / mass_kg
                x_slide += v_slide * dt
                v_slide = max(0.0, v_slide - a_decel * dt)
                t_slide += dt
            touchdown = {
                "touchdown_time_s": round(t, 2),
                "airborne_dist_from_15m_m": round(x, 1),
                "touchdown_speed_mps": round(td_v, 2),
                "touchdown_sink_mps": round(td_vz, 3),
                "touchdown_alpha_deg": round(alpha_deg, 2),
                "max_flare_g": round(max_flare_g, 3),
                "prop_cutoff_t_s": prop_cut_t,
                "prop_cutoff_x_m": prop_cut_x,
                "slideout_m": round(x_slide, 1),
                "slideout_time_s": round(t_slide, 2),
                "total_landing_dist_m": round(x + x_slide, 1),
                "safe_sink_le_0_7_mps": bool(td_vz <= 0.70),
                "prop_safety_verified": bool(prop_cut_t is not None),
            }
            break

    return {
        "config_id": config_id,
        "mass_kg": mass_kg,
        "gamma_app_deg": gamma_app_deg,
        "v_app_mps": v_app_mps,
        "cutoff_agl_m": cutoff_agl_m,
        "flare_start_agl_m": flare_start_agl_m,
        "mu_turf": mu_turf,
        **(touchdown or {"safe_sink_le_0_7_mps": False, "touchdown_sink_mps": None}),
        "trace": trace if record_trace else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()

    aoa_grid, cl_grid, cd_grid, _ = _load_polar()
    stall_aoa = 12.0
    cl_stall = float(np.interp(stall_aoa, aoa_grid, cl_grid))
    prop_configs = {}
    for cid in ("rev8_20", "rev8_22", "rev8_24", "rev8_emax_mt2213_3s", "rev8_sunnysky_3s", "rev7_pusher_3s"):
        mass, v_speeds, t_max_vals, tw0 = _build_thrust_curve_points(cid)
        vs = math.sqrt((2.0 * mass * G) / (RHO * WING_S_M2 * cl_stall))
        prop_configs[cid] = {
            "mass_kg": mass,
            "v_speeds": v_speeds,
            "t_max_vals": t_max_vals,
            "static_tw": round(tw0, 4),
            "stall_speed_1g_mps": round(vs, 2),
        }

    # Build parallel hand-launch matrix
    launch_tasks = []
    # Main rev8_22 heatmap over v0 x gamma0 at nominal arm delay 0.35 s
    for cid in ("rev8_20", "rev8_22", "rev8_24", "rev8_sunnysky_3s", "rev7_pusher_3s"):
        pc = prop_configs[cid]
        for v0 in (6.5, 7.5, 8.0, 8.5, 9.0, 9.5, 10.5):
            for gamma0 in (4.0, 8.0, 10.0, 12.0, 15.0, 18.0):
                for delay in ((0.20, 0.35, 0.50) if cid == "rev8_22" and v0 in (7.5, 8.5, 9.5) else (0.35,)):
                    rec = (
                        cid in ("rev8_22", "rev8_sunnysky_3s", "rev7_pusher_3s")
                        and delay == 0.35
                        and gamma0 == 10.0
                        and v0 in (7.5, 8.5, 9.5)
                    )
                    launch_tasks.append(
                        (
                            cid,
                            pc["mass_kg"],
                            v0,
                            gamma0,
                            delay,
                            pc["v_speeds"],
                            pc["t_max_vals"],
                            aoa_grid,
                            cl_grid,
                            cd_grid,
                            rec,
                        )
                    )

    with PaperWorkerPool(args.workers) as pool:
        launch_results = pool.run(
            launch_tasks,
            _simulate_hand_launch_worker,
            sort_key=lambda r: (r["config_id"], r["arm_delay_s"], r["v0_mps"], r["gamma0_deg"]),
            label="hand_launch_sweep",
        )

        # Build parallel belly self-landing matrix
        landing_tasks = []
        for cid in ("rev8_20", "rev8_22", "rev8_24"):
            mass = prop_configs[cid]["mass_kg"]
            for gamma_app in (-4.0, -5.0, -6.0):
                for v_app in (9.5, 10.0, 10.5):
                    for flare_h in (1.4, 1.8, 2.2):
                        for mu in ((0.35, 0.45) if cid == "rev8_22" else (0.45,)):
                            rec = (
                                cid == "rev8_22"
                                and mu == 0.45
                                and gamma_app == -5.0
                                and v_app == 10.0
                                and flare_h in (1.4, 1.8, 2.2)
                            )
                            landing_tasks.append(
                                (
                                    cid,
                                    mass,
                                    gamma_app,
                                    v_app,
                                    PROP_CUTOFF_AGL_M,
                                    flare_h,
                                    mu,
                                    aoa_grid,
                                    cl_grid,
                                    cd_grid,
                                    rec,
                                )
                            )

        landing_results = pool.run(
            landing_tasks,
            _simulate_belly_landing_worker,
            sort_key=lambda r: (r["config_id"], r["gamma_app_deg"], r["v_app_mps"], r["flare_start_agl_m"], r["mu_turf"]),
            label="belly_landing_sweep",
        )

    payload = {
        "schema_version": "1.0.0",
        "assumptions": {
            "air_density_kg_m3": RHO,
            "wing_area_m2": WING_S_M2,
            "wing_span_m": WING_SPAN_M,
            "prop_lower_tip_z_m": PROP_HUB_Z_M - PROP_RADIUS_M,
            "hand_release_agl_m": HAND_RELEASE_AGL_M,
            "rl_handoff_agl_m": RL_HANDOFF_AGL_M,
            "prop_cutoff_agl_m": PROP_CUTOFF_AGL_M,
            "approach_spoiler_dcd0": 0.022,
            "ground_effect_model": "Wieselsberger (16*h/b)^2 / (1 + (16*h/b)^2)",
            "standalone_note": "Simulated outside JSBSim because rev8 XML ground_reactions is empty.",
        },
        "config_summary": {k: {kk: vv for kk, vv in v.items() if kk not in ("v_speeds", "t_max_vals")} for k, v in prop_configs.items()},
        "hand_launch_trials": launch_results,
        "belly_landing_trials": landing_results,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_JSON} ({len(launch_results)} launch + {len(landing_results)} landing trials)", flush=True)


if __name__ == "__main__":
    main()
