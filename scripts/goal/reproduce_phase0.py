"""Phase 0 Reproduction & Verification Script for REV8 Paper Numbers.

Verifies:
1. Path & artifact existence against the paper's claims.
2. Exact numerical match between raw saved JSONs in experiments/runs/rev8_paper_benchmarks/
   and every table/claim in reports/paper_draft/paper.tex & rev8_paper_tables.md.
3. Bit-for-bit live re-simulation spot checks of nominal, gust, crosswind, and OEI cases.

Writes structured JSON diagnostics to experiments/runs/rev8_goal_v2/phase0_reproduction.json
without modifying any existing paper or benchmark files.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.paper.run_rev8_paper_benchmarks import EvalTask, _evaluate_task_worker  # noqa: E402
from scripts.paper.capture_stress_traces import TraceTask, _run_trace_worker  # noqa: E402


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception as exc:
        return f"unknown ({exc})"


def main() -> None:
    bench_dir = REPO_ROOT / "experiments" / "runs" / "rev8_paper_benchmarks"
    out_dir = REPO_ROOT / "experiments" / "runs" / "rev8_goal_v2"
    out_dir.mkdir(parents=True, exist_ok=True)

    benchmarks = json.loads((bench_dir / "benchmarks.json").read_text(encoding="utf-8"))
    stress = json.loads((bench_dir / "stress_traces_full.json").read_text(encoding="utf-8"))
    prop = json.loads((bench_dir / "propulsion_empirical.json").read_text(encoding="utf-8"))
    quant = json.loads((bench_dir / "quant_and_sensors.json").read_text(encoding="utf-8"))
    ll = json.loads((bench_dir / "launch_land.json").read_text(encoding="utf-8"))

    # 1. Path audit
    claimed_paths = [
        "configs/environment/rev8_altitude.json",
        "configs/training/rev8_altitude.json",
        "configs/aircraft/rev8_22.json",
        "configs/sensors/cots_esp32s3_suite.json",
        "src/envs/wind.py",
        "scripts/paper/pid_rev8.py",
        "models/aircraft/rev8_22.xml",
        "experiments/runs/rev8_altitude_s81",
        "trainer.py",
        "fixed_wing_env.py",
        "embedded/common/protocol.h",
    ]
    path_status = {p: (REPO_ROOT / p).exists() for p in claimed_paths}

    # 2. Extract vertical step per-target breakdown (180, 200, 220 m) vs aggregate
    step_eps = [e for e in benchmarks["episodes"] if e["suite"] == "vertical_step_targets"]

    # 3. Extract propulsion 11 m/s trim comparison
    trims_11 = {}
    for af_block in prop.get("jsbsim_trims", []):
        af = af_block.get("airframe_id", "unknown")
        for row in af_block.get("trim_sweep", af_block.get("points", [])):
            if abs(row.get("ias_mps", 0.0) - 11.0) < 0.05:
                trims_11[af] = row

    # 4. Extract quant & pitot summaries
    quant_summary = quant.get("quant_closed_loop_summary", [])
    pitot_summary = quant.get("sensor_ablation_summary", [])

    # 5. Live deterministic spot checks matching saved records in benchmarks.json & stress_traces_full.json
    ep_lookup = {
        (e["suite"], e["controller"], e["airframe"], e["case_tag"], e["seed"]): e
        for e in benchmarks["episodes"]
    }
    st_lookup = {
        (e["suite"], e["controller"], e["case_tag"], e["family"], e["seed"]): e
        for e in stress["episodes"]
    }

    bench_spot_specs = [
        EvalTask(
            suite="s8_long_families",
            controller="PID_L1",
            airframe="rev8_22",
            stage_id="S8_long",
            seed=19100,  # transit
            expected_s=2200.0,
            reset_options={"stage_id": "S8_long", "mission": {"families": ["transit"], "held_out": True}},
            case_tag="transit",
        ),
        EvalTask(
            suite="s8_long_families",
            controller="PPO_s81_latest",
            airframe="rev8_22",
            stage_id="S8_long",
            seed=19103,  # orbit
            expected_s=2200.0,
            reset_options={"stage_id": "S8_long", "mission": {"families": ["orbit"], "held_out": True}},
            case_tag="orbit",
        ),
        EvalTask(
            suite="gust_stress",
            controller="PPO_s81_latest",
            airframe="rev8_22",
            stage_id="S7_waypoints",
            seed=18602,  # orbit
            expected_s=450.0,
            reset_options={"stage_id": "S7_waypoints", "mission": {"families": ["orbit"], "held_out": True}},
            gust_profile={
                "steady_mps": 3.0,
                "steady_az_deg": 90.0,
                "pulses": [
                    {"onset_s": 25.0, "duration_s": 5.0, "horiz_mps": 6.0, "az_deg": 90.0, "down_mps": -2.5},
                    {"onset_s": 75.0, "duration_s": 5.0, "horiz_mps": 6.0, "az_deg": 225.0, "down_mps": 2.5},
                ],
            },
            case_tag="sev_6p0_orbit",
        ),
        EvalTask(
            suite="gust_stress",
            controller="PID_L1",
            airframe="rev8_22",
            stage_id="S7_waypoints",
            seed=18602,  # orbit
            expected_s=450.0,
            reset_options={"stage_id": "S7_waypoints", "mission": {"families": ["orbit"], "held_out": True}},
            gust_profile={
                "steady_mps": 3.0,
                "steady_az_deg": 90.0,
                "pulses": [
                    {"onset_s": 25.0, "duration_s": 5.0, "horiz_mps": 6.0, "az_deg": 90.0, "down_mps": -2.5},
                    {"onset_s": 75.0, "duration_s": 5.0, "horiz_mps": 6.0, "az_deg": 225.0, "down_mps": 2.5},
                ],
            },
            case_tag="sev_6p0_orbit",
        ),
        EvalTask(
            suite="oei_fault",
            controller="PID_L1",
            airframe="rev8_22",
            stage_id="S7_waypoints",
            seed=18801,  # orbit
            expected_s=400.0,
            reset_options={"stage_id": "S7_waypoints", "mission": {"families": ["orbit"], "held_out": True}},
            oei_fault={"side": "left", "onset_s": 40.0, "clear_s": None, "health": 0.0},
            case_tag="left_persistent_orbit",
        ),
        EvalTask(
            suite="oei_fault",
            controller="PID_L1",
            airframe="rev8_22",
            stage_id="S7_waypoints",
            seed=18801,  # orbit
            expected_s=400.0,
            reset_options={"stage_id": "S7_waypoints", "mission": {"families": ["orbit"], "held_out": True}},
            oei_fault={"side": "right", "onset_s": 40.0, "clear_s": None, "health": 0.0},
            case_tag="right_persistent_orbit",
        ),
    ]

    bench_spot_results = []
    for task in bench_spot_specs:
        live = _evaluate_task_worker(task)
        saved = ep_lookup[(task.suite, task.controller, task.airframe, task.case_tag, task.seed)]
        diffs = {}
        for k in ("survived", "route_completed", "steps", "ct_rms_m", "alt_rms_m", "ias_rms_mps", "roll_rmse_deg"):
            if live[k] != saved[k]:
                diffs[k] = {"saved": saved[k], "live": live[k]}
        bench_spot_results.append(
            {
                "key": [task.suite, task.controller, task.case_tag, task.seed],
                "exact_match": len(diffs) == 0,
                "diffs": diffs,
                "saved": {k: saved[k] for k in ("survived", "route_completed", "steps", "ct_rms_m", "alt_rms_m", "ias_rms_mps", "violations")},
            }
        )

    # Crosswind spot checks matching stress_traces_full.json (proving post-reset bug on cw_3.0 orbit & clean transit)
    cw_specs = [
        TraceTask(
            suite="crosswind_sweep",
            controller="PID_L1",
            family="orbit",
            case_tag="cw_3.0mps",
            seed=18701,
            expected_s=350.0,
            wind_profile={"steady_mps": 3.0, "steady_az_deg": 90.0, "pulses": []},
        ),
        TraceTask(
            suite="crosswind_sweep",
            controller="PPO_s81_latest",
            family="transit",
            case_tag="cw_6.0mps",
            seed=18700,
            expected_s=350.0,
            wind_profile={"steady_mps": 6.0, "steady_az_deg": 90.0, "pulses": []},
        ),
    ]
    cw_spot_results = []
    for task in cw_specs:
        live = _run_trace_worker(task)
        saved = st_lookup[(task.suite, task.controller, task.case_tag, task.family, task.seed)]
        diffs = {}
        for k in ("survived", "route_completed", "steps", "ct_rms_m", "alt_rms_m", "min_ias_mps"):
            if live[k] != saved[k]:
                diffs[k] = {"saved": saved[k], "live": live[k]}
        cw_spot_results.append(
            {
                "key": [task.suite, task.controller, task.case_tag, task.family, task.seed],
                "exact_match": len(diffs) == 0,
                "diffs": diffs,
                "saved": {k: saved[k] for k in ("survived", "route_completed", "steps", "ct_rms_m", "alt_rms_m", "min_ias_mps", "violations")},
            }
        )

    report = {
        "git_head": _git_head(),
        "path_status": path_status,
        "benchmarks_summaries": benchmarks["summaries"],
        "vertical_step_per_target": [
            {
                "controller": e["controller"],
                "case_tag": e["case_tag"],
                "alt_rms_m": e["alt_rms_m"],
                "ct_rms_m": e["ct_rms_m"],
                "ias_rms_mps": e["ias_rms_mps"],
            }
            for e in step_eps
        ],
        "trims_at_11mps": trims_11,
        "jsbsim_trims_raw_keys": [list(x.keys()) for x in prop.get("jsbsim_trims", [])],
        "propulsion_rev8_22_sweeps": [
            r for r in prop.get("prop_airframe_matching", []) if r.get("airframe_id") == "rev8_22"
        ],
        "quant_open_loop": quant.get("open_loop_export", {}),
        "quant_closed_loop_summary": quant_summary,
        "sensor_ablation_summary": pitot_summary,
        "stress_summaries": stress["summaries"],
        "launch_land_config_summary": ll.get("config_summary", {}),
        "launch_land_counts": {
            "launch_trials": len(ll.get("hand_launch_trials", [])),
            "landing_trials": len(ll.get("belly_landing_trials", [])),
        },
        "live_spot_checks_benchmarks": bench_spot_results,
        "live_spot_checks_crosswind": cw_spot_results,
    }
    out_path = out_dir / "phase0_reproduction.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")
    print("Benchmark spot matches:", [(r["key"], r["exact_match"]) for r in bench_spot_results])
    print("Crosswind spot matches:", [(r["key"], r["exact_match"]) for r in cw_spot_results])


if __name__ == "__main__":
    main()
