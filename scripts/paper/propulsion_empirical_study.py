"""Empirical 2212 motor and UIUC 10-inch propeller cross-validation for REV8.

Parses locally archived UIUC wind-tunnel propeller datasets, manufacturer static
bench test tables for 2212/2213-class brushless motors, and the REV8 aerodynamic
polar (models/rev8/full.polar) alongside JSBSim/EstimatedPropulsionMap trims across
rev8_20, rev8_22, and rev8_24 airframes using a spawned CPU pool.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import re
from typing import Any

from scripts.paper._worker_pool import PaperWorkerPool, REPO_ROOT, pin_single_thread_env

pin_single_thread_env()

import numpy as np  # noqa: E402

UIUC_RAW_DIR = REPO_ROOT / "experiments" / "runs" / "rev8_paper_benchmarks" / "uiuc_raw"
OUT_JSON = REPO_ROOT / "experiments" / "runs" / "rev8_paper_benchmarks" / "propulsion_empirical.json"

PROP_DIA_M = 0.254  # 10 inch = 0.254 m
RHO_SL = 1.225  # kg/m^3 at sea-level standard atmosphere
RHO_200M = 1.2016  # kg/m^3 at 200 m MSL cruise altitude
G = 9.80665

# Verified manufacturer bench tables retrieved during the empirical propulsion survey.
MANUFACTURER_BENCH_TABLES: list[dict[str, Any]] = [
    {
        "motor": "REV7/REV8 Config Baseline (3S)",
        "kv": 1000,
        "prop": "10x4.5 (est. 0.8x derated)",
        "voltage_v": 11.1,
        "source": "configs/aircraft/uav_rev7_propulsion.json + rev8_22.json",
        "rows": [
            {"throttle_pct": 50.0, "current_a": 1.8, "thrust_gf": 2059.4 / 9.80665 * 0.8, "power_w": 19.98, "rpm": None},
            {"throttle_pct": 75.0, "current_a": 5.2, "thrust_gf": 4118.8 / 9.80665 * 0.8, "power_w": 57.72, "rpm": None},
            {"throttle_pct": 100.0, "current_a": 10.0, "thrust_gf": 6668.5 / 9.80665 * 0.8, "power_w": 111.0, "rpm": 7000.0},
        ],
    },
    {
        "motor": "EMAX MT2213 935KV",
        "kv": 935,
        "prop": "1045 (10x4.5)",
        "voltage_v": 11.1,
        "source": "EMAX official MT2213 datasheet (evelta/kitsguru bench table)",
        "rows": [
            {"throttle_pct": 11.6, "current_a": 1.1, "thrust_gf": 130.0, "power_w": 11.0, "rpm": 2940.0},
            {"throttle_pct": 21.1, "current_a": 2.0, "thrust_gf": 220.0, "power_w": 22.0, "rpm": 3860.0},
            {"throttle_pct": 31.6, "current_a": 3.0, "thrust_gf": 290.0, "power_w": 33.0, "rpm": 4400.0},
            {"throttle_pct": 42.1, "current_a": 4.0, "thrust_gf": 360.0, "power_w": 44.0, "rpm": 4940.0},
            {"throttle_pct": 52.6, "current_a": 5.0, "thrust_gf": 430.0, "power_w": 55.0, "rpm": 5340.0},
            {"throttle_pct": 63.2, "current_a": 6.0, "thrust_gf": 490.0, "power_w": 66.0, "rpm": 5720.0},
            {"throttle_pct": 73.7, "current_a": 7.0, "thrust_gf": 540.0, "power_w": 77.0, "rpm": 5980.0},
            {"throttle_pct": 84.2, "current_a": 8.0, "thrust_gf": 580.0, "power_w": 88.0, "rpm": 6170.0},
            {"throttle_pct": 94.7, "current_a": 9.0, "thrust_gf": 620.0, "power_w": 99.0, "rpm": 6410.0},
            {"throttle_pct": 100.0, "current_a": 9.5, "thrust_gf": 640.0, "power_w": 105.5, "rpm": 6530.0},
        ],
    },
    {
        "motor": "SunnySky X2212 980KV",
        "kv": 980,
        "prop": "APC 10x4.7 SF",
        "voltage_v": 11.1,
        "source": "SunnySky X2212 KV980 datasheet (3S 11.1V bench table)",
        "rows": [
            {"throttle_pct": 50.0, "current_a": 4.6, "thrust_gf": 400.0, "power_w": 51.1, "rpm": 4887.0},
            {"throttle_pct": 60.0, "current_a": 6.2, "thrust_gf": 500.0, "power_w": 68.8, "rpm": 5418.0},
            {"throttle_pct": 70.0, "current_a": 8.4, "thrust_gf": 600.0, "power_w": 93.2, "rpm": 5872.0},
            {"throttle_pct": 80.0, "current_a": 10.8, "thrust_gf": 700.0, "power_w": 119.9, "rpm": 6335.0},
            {"throttle_pct": 90.0, "current_a": 13.0, "thrust_gf": 800.0, "power_w": 144.3, "rpm": 6983.0},
            {"throttle_pct": 100.0, "current_a": 13.2, "thrust_gf": 870.0, "power_w": 146.5, "rpm": 7100.0},
        ],
    },
    {
        "motor": "T-Motor AIR2216-II 920KV (4S)",
        "kv": 920,
        "prop": "T1045 (10x4.5)",
        "voltage_v": 16.0,
        "source": "T-Motor AIR2216 official 4S bench table",
        "rows": [
            {"throttle_pct": 30.0, "current_a": 1.44, "thrust_gf": 210.0, "power_w": 23.0, "rpm": 4042.0},
            {"throttle_pct": 40.0, "current_a": 2.29, "thrust_gf": 309.0, "power_w": 37.0, "rpm": 4855.0},
            {"throttle_pct": 50.0, "current_a": 3.60, "thrust_gf": 447.0, "power_w": 58.0, "rpm": 5780.0},
            {"throttle_pct": 60.0, "current_a": 5.61, "thrust_gf": 628.0, "power_w": 90.0, "rpm": 6800.0},
            {"throttle_pct": 70.0, "current_a": 7.92, "thrust_gf": 814.0, "power_w": 126.0, "rpm": 7679.0},
            {"throttle_pct": 75.0, "current_a": 9.20, "thrust_gf": 906.0, "power_w": 147.0, "rpm": 8096.0},
            {"throttle_pct": 85.0, "current_a": 12.11, "thrust_gf": 1087.0, "power_w": 193.0, "rpm": 8867.0},
            {"throttle_pct": 95.0, "current_a": 15.68, "thrust_gf": 1289.0, "power_w": 249.0, "rpm": 9675.0},
            {"throttle_pct": 100.0, "current_a": 16.37, "thrust_gf": 1332.0, "power_w": 260.0, "rpm": 9857.0},
        ],
    },
]

# Focal 10x4.5-10x5 propellers for detailed REV8 matching.
FOCAL_UIUC_PROPS = (
    "apce_10x5",
    "apcsf_10x4.7",
    "apcsp_10x5",
    "gwssf_10x4.7",
    "mas_10x5",
    "ancf_10x5",
)


def _parse_uiuc_file_worker(path_str: str) -> dict[str, Any]:
    """Worker: parse one UIUC wind-tunnel or static propeller data file."""
    path = Path(path_str)
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
    header = lines[0].split()
    rows: list[list[float]] = []
    for ln in lines[1:]:
        parts = ln.split()
        if len(parts) < len(header):
            continue
        try:
            vals = [float(x) for x in parts[: len(header)]]
        except ValueError:
            continue
        if all(math.isfinite(v) for v in vals):
            rows.append(vals)

    stem = path.stem
    # Extract propeller family prefix like apce_10x5 or apcsf_10x4.7
    m = re.match(r"^([a-z0-9]+_10x[0-9.]+)", stem, re.I)
    prop_id = m.group(1) if m else stem
    is_static = "static" in stem.lower()
    rpm_match = re.search(r"_(\d{4})$", stem)
    run_rpm = int(rpm_match.group(1)) if rpm_match else None

    return {
        "file": path.name,
        "prop_id": prop_id,
        "is_static": is_static,
        "run_rpm": run_rpm,
        "header": header,
        "rows": rows,
    }


def _parse_rev8_full_polar() -> list[dict[str, float]]:
    """Parse models/rev8/full.polar VSPAERO curve verbatim (handling multi-line header banners)."""
    lines = [
        ln.strip()
        for ln in (REPO_ROOT / "models" / "rev8" / "full.polar").read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    header_idx = next(i for i, ln in enumerate(lines) if "AoA" in ln.split())
    header = lines[header_idx].split()
    records: list[dict[str, float]] = []
    for ln in lines[header_idx + 1 :]:
        parts = ln.split()
        if len(parts) != len(header):
            continue
        try:
            vals = [float(x) for x in parts]
        except ValueError:
            continue
        row = dict(zip(header, vals))
        records.append(
            {
                "AoA": row["AoA"],
                "CL": row["CLtot"] if "CLtot" in row else row["CL"],
                "CDtot": row["CDtot"],
                "CMy": row["CMytot"] if "CMytot" in row else row.get("CMy", 0.0),
                "L_D": row["L/D"] if "L/D" in row else 0.0,
            }
        )
    records.sort(key=lambda r: r["AoA"])
    return records


def _polar_drag_for_weight_speed(
    polar: list[dict[str, float]],
    mass_kg: float,
    speed_mps: float,
    rho: float = RHO_200M,
    wing_area_m2: float = 0.478258,
) -> dict[str, float]:
    """Interpolate REV8 drag and required level thrust on models/rev8/full.polar."""
    weight_n = mass_kg * G
    q = 0.5 * rho * speed_mps * speed_mps
    cl_req = weight_n / (q * wing_area_m2)
    cls = [r["CL"] for r in polar]
    cdtot = [r["CDtot"] for r in polar]
    aoas = [r["AoA"] for r in polar]
    cmy = [r["CMy"] for r in polar]
    cl_clamped = max(min(cls), min(max(cls), cl_req))
    cd = float(np.interp(cl_clamped, cls, cdtot))
    aoa = float(np.interp(cl_clamped, cls, aoas))
    cm = float(np.interp(cl_clamped, cls, cmy))
    drag_n = q * wing_area_m2 * cd
    return {
        "cl_req": cl_req,
        "cl_in_bounds": float(min(cls) <= cl_req <= max(cls)),
        "cd_tot": cd,
        "aoa_deg": aoa,
        "cmy": cm,
        "drag_n": drag_n,
        "l_over_d": cl_req / cd if cd > 0 else 0.0,
        "power_aero_w": drag_n * speed_mps,
    }


def _solve_prop_sweep_worker(task: tuple[str, str, float, list[float], list[float], list[float], list[dict[str, float]]]) -> dict[str, Any]:
    """Worker: solve propeller operating RPM, electrical power, endurance, and max climb rate."""
    prop_id, airframe_id, mass_kg, j_arr, ct_arr, cp_arr, polar = task
    j_np = np.asarray(j_arr, dtype=np.float64)
    ct_np = np.asarray(ct_arr, dtype=np.float64)
    cp_np = np.asarray(cp_arr, dtype=np.float64)

    # Motor-ESC electromechanical efficiency proxy for 2212 ~935-980 KV on 3S at medium load
    eta_motor_esc = 0.78
    pack_wh = 55.5  # 3S 5000 mAh nominal usable benchmark (11.1 V * 5.0 Ah)
    usable_wh = 0.85 * pack_wh
    n_props = 2

    speeds = np.round(np.arange(8.5, 16.01, 0.5), 2)
    sweep: list[dict[str, Any]] = []
    for v in speeds:
        aero = _polar_drag_for_weight_speed(polar, mass_kg, float(v))
        t_req_per_prop = aero["drag_n"] / n_props

        # Solve 0 = CT(J) * rho * n^2 * D^4 - T_req over n in [25, 165] rps (1500..9900 RPM)
        n_grid = np.linspace(25.0, 165.0, 1401)
        j_grid = v / (n_grid * PROP_DIA_M)
        in_range = (j_grid >= j_np[0]) & (j_grid <= j_np[-1])
        ct_grid = np.interp(np.clip(j_grid, j_np[0], j_np[-1]), j_np, ct_np)
        cp_grid = np.interp(np.clip(j_grid, j_np[0], j_np[-1]), j_np, cp_np)
        t_grid = ct_grid * RHO_200M * (n_grid ** 2) * (PROP_DIA_M ** 4)
        idx = int(np.argmin(np.abs(t_grid - t_req_per_prop)))
        n_sol = float(n_grid[idx])
        rpm_sol = n_sol * 60.0
        j_sol = float(j_grid[idx])
        ct_sol = float(ct_grid[idx])
        cp_sol = float(cp_grid[idx])
        t_sol = float(t_grid[idx])
        eta_prop = float((ct_sol * j_sol / cp_sol) if cp_sol > 1e-6 else 0.0)
        p_shaft_one = cp_sol * RHO_200M * (n_sol ** 3) * (PROP_DIA_M ** 5)
        p_elec_total = n_props * p_shaft_one / eta_motor_esc
        current_a = p_elec_total / 11.1

        # 3S 980KV no-load/loaded RPM cap ~7100 RPM (~118.3 rps) vs 4S ~9857 RPM
        n_max_3s = 7100.0 / 60.0
        j_max_3s = v / (n_max_3s * PROP_DIA_M)
        ct_max_3s = float(np.interp(np.clip(j_max_3s, j_np[0], j_np[-1]), j_np, ct_np))
        t_max_total_3s = n_props * ct_max_3s * RHO_200M * (n_max_3s ** 2) * (PROP_DIA_M ** 4)
        max_climb_3s = (t_max_total_3s - aero["drag_n"]) * float(v) / (mass_kg * G)

        endurance_min = (usable_wh / p_elec_total) * 60.0 if p_elec_total > 1.0 else 0.0
        range_km = (float(v) * endurance_min * 60.0) / 1000.0

        sweep.append(
            {
                "ias_mps": float(v),
                "aoa_deg": round(aero["aoa_deg"], 3),
                "l_over_d": round(aero["l_over_d"], 3),
                "drag_n": round(aero["drag_n"], 4),
                "rpm": round(rpm_sol, 1),
                "advance_ratio_j": round(j_sol, 4),
                "ct": round(ct_sol, 5),
                "cp": round(cp_sol, 5),
                "eta_prop": round(eta_prop, 4),
                "p_elec_total_w": round(p_elec_total, 2),
                "current_total_a": round(current_a, 2),
                "endurance_min_5ah": round(endurance_min, 2),
                "range_km_5ah": round(range_km, 2),
                "max_climb_3s_mps": round(float(max_climb_3s), 3),
                "thrust_margin_3s_n": round(float(t_max_total_3s - aero["drag_n"]), 3),
                "in_uiuc_j_bounds": bool(in_range[idx]),
                "solved_thrust_err_n": round(abs(t_sol - t_req_per_prop), 4),
            }
        )

    cruise_11 = next(row for row in sweep if abs(row["ias_mps"] - 11.0) < 1e-6)
    return {
        "prop_id": prop_id,
        "airframe_id": airframe_id,
        "mass_kg": mass_kg,
        "cruise_11_mps": cruise_11,
        "sweep": sweep,
    }


def _jsbsim_trim_worker(airframe_id: str) -> dict[str, Any]:
    """Worker: measure actual JSBSim + EstimatedPropulsionMap closed-loop trims."""
    from src.envs import FixedWingEnv
    from src.sim.propulsion import EstimatedPropulsionMap

    cfg_path = REPO_ROOT / "configs" / "aircraft" / f"{airframe_id}.json"
    prop_map = EstimatedPropulsionMap(
        REPO_ROOT / "configs" / "aircraft" / "uav_rev7_propulsion.json",
        "3S",
        "lower",
    )
    env = FixedWingEnv(
        aircraft_config_path=cfg_path,
        sensor_config_path=REPO_ROOT / "configs" / "sensors" / "cots_esp32s3_suite.json",
        stages_config_path=REPO_ROOT / "configs" / "environment" / "rev8_altitude.json",
        reward_config_path=REPO_ROOT / "configs" / "reward" / "rev8_altitude.json",
        stage_id="S3_level_flight",
    )
    try:
        rows = []
        for vc_mps in (9.5, 10.0, 10.5, 11.0, 11.5, 12.0, 12.25, 12.5):
            vc_kts = vc_mps / 0.5144444444444445
            try:
                state, trim = env._adapter.reset_cruise_trim(
                    h_sl_ft=200.0 / 0.3048,
                    vc_kts=vc_kts,
                    psi_deg=0.0,
                )
                fdm = env._adapter._require_fdm()
                u_thr = env._adapter._norm_to_throttle(trim.trim_action.throttle)
                est = prop_map.estimate(u_thr, state.tas_mps)
                est_full = prop_map.estimate(1.0, state.tas_mps)
                rows.append(
                    {
                        "ias_mps": vc_mps,
                        "converged": bool(trim.converged),
                        "throttle_01": round(u_thr, 4),
                        "pitch_deg": round(math.degrees(state.pitch_rad), 3),
                        "alpha_deg": round(math.degrees(state.alpha_rad), 3),
                        "elevator_norm": round(trim.trim_action.elevator, 4),
                        "single_thrust_n": round(est.thrust_n, 4),
                        "twin_thrust_n": round(2.0 * est.thrust_n, 4),
                        "jsbsim_trim_thrust_n": round(trim.thrust_n, 4),
                        "twin_current_a": round(2.0 * est.current_a, 3),
                        "twin_power_w": round(2.0 * est.electrical_power_w, 2),
                        "max_available_twin_thrust_n": round(2.0 * est_full.thrust_n, 4),
                        "fdm_tail_right_deg": round(25.0 * float(fdm["fcs/tail-right"]), 3),
                        "fdm_tail_left_deg": round(25.0 * float(fdm["fcs/tail-left"]), 3),
                    }
                )
            except Exception as exc:
                rows.append({"ias_mps": vc_mps, "converged": False, "error": str(exc)})
        return {"airframe_id": airframe_id, "trims": rows}
    finally:
        env.close()


def _summarize_uiuc(parsed_files: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate UIUC runs into per-propeller highest-RPM dynamic & static records."""
    grouped: dict[str, dict[str, Any]] = {}
    for item in parsed_files:
        pid = item["prop_id"].lower()
        entry = grouped.setdefault(pid, {"prop_id": pid, "static_runs": [], "wind_runs": []})
        if item["is_static"]:
            # columns: RPM CT CP
            rows = item["rows"]
            if rows:
                entry["static_runs"].append(
                    {
                        "file": item["file"],
                        "min_rpm": rows[0][0],
                        "max_rpm": rows[-1][0],
                        "ct0_at_max_rpm": rows[-1][1],
                        "cp0_at_max_rpm": rows[-1][2],
                        "points": rows,
                    }
                )
        else:
            # columns: J CT CP eta
            rows = item["rows"]
            if rows:
                j_vals = [r[0] for r in rows]
                ct_vals = [r[1] for r in rows]
                cp_vals = [r[2] for r in rows]
                eta_vals = [r[3] for r in rows]
                # Estimate J_0 where CT crosses 0 linearly if needed
                j_zero = None
                for k in range(len(ct_vals) - 1):
                    if ct_vals[k] >= 0 >= ct_vals[k + 1] and ct_vals[k] != ct_vals[k + 1]:
                        frac = ct_vals[k] / (ct_vals[k] - ct_vals[k + 1])
                        j_zero = j_vals[k] + frac * (j_vals[k + 1] - j_vals[k])
                        break
                entry["wind_runs"].append(
                    {
                        "file": item["file"],
                        "run_rpm": item["run_rpm"] or 0,
                        "j_min": min(j_vals),
                        "j_max": max(j_vals),
                        "eta_max": max(eta_vals),
                        "j_at_eta_max": j_vals[int(np.argmax(eta_vals))],
                        "j_zero_thrust_est": round(j_zero, 4) if j_zero is not None else None,
                        "J": j_vals,
                        "CT": ct_vals,
                        "CP": cp_vals,
                        "eta": eta_vals,
                    }
                )

    summary: dict[str, Any] = {}
    for pid, entry in sorted(grouped.items()):
        entry["wind_runs"].sort(key=lambda r: (r["run_rpm"], r["file"]))
        entry["static_runs"].sort(key=lambda r: r["file"])
        # Select representative highest-RPM wind-tunnel run near REV8 6000-6700 RPM regime
        rep_wind = entry["wind_runs"][-1] if entry["wind_runs"] else None
        rep_static = entry["static_runs"][-1] if entry["static_runs"] else None
        if rep_wind is None:
            continue
        # Combine static point at J=0 if available for full [0, J_max] interpolation
        j_curve = list(rep_wind["J"])
        ct_curve = list(rep_wind["CT"])
        cp_curve = list(rep_wind["CP"])
        eta_curve = list(rep_wind["eta"])
        if rep_static and j_curve[0] > 0.0:
            j_curve.insert(0, 0.0)
            ct_curve.insert(0, rep_static["ct0_at_max_rpm"])
            cp_curve.insert(0, rep_static["cp0_at_max_rpm"])
            eta_curve.insert(0, 0.0)
        summary[pid] = {
            "prop_id": pid,
            "is_focal": pid in FOCAL_UIUC_PROPS,
            "rep_static": rep_static,
            "rep_wind_rpm": rep_wind["run_rpm"],
            "rep_wind_file": rep_wind["file"],
            "eta_max": rep_wind["eta_max"],
            "j_at_eta_max": rep_wind["j_at_eta_max"],
            "j_zero_thrust_est": rep_wind["j_zero_thrust_est"],
            "ct0": ct_curve[0],
            "cp0": cp_curve[0],
            "J": j_curve,
            "CT": ct_curve,
            "CP": cp_curve,
            "eta": eta_curve,
            "all_wind_rpms": [r["run_rpm"] for r in entry["wind_runs"]],
        }
    return summary


def _read_existing_csv_summary(rel_path: str) -> list[dict[str, str]]:
    p = REPO_ROOT / rel_path
    with p.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()

    raw_files = sorted(
        str(p)
        for p in UIUC_RAW_DIR.glob("*.txt")
        if "_geom" not in p.name.lower()
    )
    if not raw_files:
        raise FileNotFoundError(f"No UIUC raw files found in {UIUC_RAW_DIR}")

    with PaperWorkerPool(args.workers) as pool:
        parsed = pool.run(
            raw_files,
            _parse_uiuc_file_worker,
            sort_key=lambda r: r["file"],
            label="uiuc_parse",
        )
        uiuc_summary = _summarize_uiuc(parsed)

        # Load model APC 10x4.5MR curve for apples-to-apples comparison in the same sweep
        apc_ref = json.loads((REPO_ROOT / "data" / "propulsion" / "apc_10x45mr_reference.json").read_text(encoding="utf-8"))
        ref_j = list(apc_ref["advance_ratio"])
        ref_ct = list(apc_ref["ct"])
        ref_cp = list(apc_ref["cp"])
        prop_curves: dict[str, tuple[list[float], list[float], list[float]]] = {
            "model_apc_10x45mr": (ref_j, ref_ct, ref_cp)
        }
        for pid in FOCAL_UIUC_PROPS:
            if pid in uiuc_summary:
                entry = uiuc_summary[pid]
                prop_curves[pid] = (entry["J"], entry["CT"], entry["CP"])

        polar = _parse_rev8_full_polar()
        airframes = [("rev8_20", 2.0), ("rev8_22", 2.2), ("rev8_24", 2.4)]
        sweep_tasks = [
            (pid, af_id, mass_kg, j_arr, ct_arr, cp_arr, polar)
            for pid, (j_arr, ct_arr, cp_arr) in sorted(prop_curves.items())
            for af_id, mass_kg in airframes
        ]

        prop_airframe_sweeps = pool.run(
            sweep_tasks,
            _solve_prop_sweep_worker,
            sort_key=lambda r: (r["prop_id"], r["airframe_id"]),
            label="bemt_airframe_match",
        )

        jsbsim_trims = pool.run(
            [af_id for af_id, _ in airframes],
            _jsbsim_trim_worker,
            sort_key=lambda r: r["airframe_id"],
            label="jsbsim_rev8_trims",
        )

    # Enrich manufacturer static tables with computed thrust (N) and g/W
    enriched_bench = []
    for tbl in MANUFACTURER_BENCH_TABLES:
        new_rows = []
        for row in tbl["rows"]:
            t_gf = float(row["thrust_gf"])
            p_w = float(row["power_w"])
            new_rows.append(
                {
                    **row,
                    "thrust_gf": round(t_gf, 1),
                    "thrust_n": round(t_gf * G / 1000.0, 4),
                    "twin_thrust_n": round(2.0 * t_gf * G / 1000.0, 4),
                    "tw_rev8_22_twin": round((2.0 * t_gf * G / 1000.0) / (2.2 * G), 4),
                    "eff_g_per_w": round(t_gf / p_w, 2) if p_w > 0 else None,
                }
            )
        enriched_bench.append({**tbl, "rows": new_rows})

    payload = {
        "schema_version": "1.0.0",
        "prop_diameter_m": PROP_DIA_M,
        "rho_cruise_200m": RHO_200M,
        "model_reference_apc_10x45mr": apc_ref,
        "manufacturer_static_bench": enriched_bench,
        "uiuc_propellers": uiuc_summary,
        "prop_airframe_matching": prop_airframe_sweeps,
        "jsbsim_trims": jsbsim_trims,
        "existing_rev8_reports": {
            "trim": _read_existing_csv_summary("reports/rev8/trim.csv"),
            "authority": _read_existing_csv_summary("reports/rev8/authority.csv"),
            "bursts": _read_existing_csv_summary("reports/rev8/bursts.csv"),
            "sensitivity": _read_existing_csv_summary("reports/rev8/sensitivity.csv"),
        },
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_JSON} ({OUT_JSON.stat().st_size / 1024:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
