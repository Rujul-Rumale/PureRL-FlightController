"""Generate audited & reconciled figures and derived analyses for paper_revised.tex.

Writes to isolated outputs without touching legacy reports/figures/rev8_paper/:
  - experiments/runs/rev8_goal_v2/propulsion_reconciled.json
  - experiments/runs/rev8_goal_v2/tail_incidence_recomputed.json
  - reports/figures/rev8_revised/fig_rev_propulsion_reconciled.{pdf,png}
  - reports/figures/rev8_revised/fig_rev_quant_and_pitot_datasheet.{pdf,png}
  - reports/figures/rev8_revised/fig_rev_stage2_learning_curves.{pdf,png}
  - reports/figures/rev8_revised/fig_rev_stage3_paired_eval.{pdf,png}
  - reports/figures/rev8_revised/fig_rev_sensitivity.{pdf,png}
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
GOAL_DIR = ROOT / "experiments" / "runs" / "rev8_goal_v2"
PAPER_BENCH_DIR = ROOT / "experiments" / "runs" / "rev8_paper_benchmarks"
FIG_DIR = ROOT / "reports" / "figures" / "rev8_revised"

PROP_DIA_M = 10.0 * 0.0254
RHO_200M = 1.2016
USABLE_WH_3S_5AH_85DOD = 0.85 * 55.5  # 47.175 Wh
ETA_MOTOR_ESC = 0.78

plt.rcParams.update(
    {
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "legend.fontsize": 7.5,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "figure.dpi": 200,
    }
)


def _solve_bemt_at_drag(v_mps: float, drag_n: float, j_arr: np.ndarray, ct_arr: np.ndarray, cp_arr: np.ndarray) -> dict[str, float]:
    t_req = drag_n / 2.0
    n_grid = np.linspace(25.0, 165.0, 2801)
    j_grid = v_mps / (n_grid * PROP_DIA_M)
    ct_grid = np.interp(np.clip(j_grid, j_arr[0], j_arr[-1]), j_arr, ct_arr)
    cp_grid = np.interp(np.clip(j_grid, j_arr[0], j_arr[-1]), j_arr, cp_arr)
    t_grid = ct_grid * RHO_200M * (n_grid ** 2) * (PROP_DIA_M ** 4)
    idx = int(np.argmin(np.abs(t_grid - t_req)))
    n_sol = float(n_grid[idx])
    j_sol = float(j_grid[idx])
    ct_sol = float(ct_grid[idx])
    cp_sol = float(cp_grid[idx])
    eta_prop = (ct_sol * j_sol / cp_sol) if cp_sol > 1e-6 else 0.0
    p_shaft_one = cp_sol * RHO_200M * (n_sol ** 3) * (PROP_DIA_M ** 5)
    p_elec = 2.0 * p_shaft_one / ETA_MOTOR_ESC
    end_min = (USABLE_WH_3S_5AH_85DOD / p_elec) * 60.0 if p_elec > 1.0 else 0.0
    return {
        "ias_mps": float(v_mps),
        "drag_n": round(float(drag_n), 4),
        "rpm": round(n_sol * 60.0, 1),
        "j": round(j_sol, 4),
        "eta_prop": round(float(eta_prop), 4),
        "p_elec_w": round(float(p_elec), 2),
        "endurance_min": round(float(end_min), 2),
    }


def derive_reconciled_propulsion() -> dict[str, Any]:
    emp = json.loads((PAPER_BENCH_DIR / "propulsion_empirical.json").read_text(encoding="utf-8"))
    trims_22 = [t for a in emp["jsbsim_trims"] if a["airframe_id"] == "rev8_22" for t in a["trims"] if t.get("converged")]

    prop_curves = {
        "sim_apc_10x45mr": (
            "Sim Reference APC 10x4.5MR",
            np.asarray(emp["model_reference_apc_10x45mr"]["advance_ratio"], dtype=np.float64),
            np.asarray(emp["model_reference_apc_10x45mr"]["ct"], dtype=np.float64),
            np.asarray(emp["model_reference_apc_10x45mr"]["cp"], dtype=np.float64),
        ),
        "uiuc_apc_10x5e": (
            "UIUC APC 10x5E",
            np.asarray(emp["uiuc_propellers"]["apce_10x5"]["J"], dtype=np.float64),
            np.asarray(emp["uiuc_propellers"]["apce_10x5"]["CT"], dtype=np.float64),
            np.asarray(emp["uiuc_propellers"]["apce_10x5"]["CP"], dtype=np.float64),
        ),
        "uiuc_apc_10x47sf": (
            "UIUC APC 10x4.7SF",
            np.asarray(emp["uiuc_propellers"]["apcsf_10x4.7"]["J"], dtype=np.float64),
            np.asarray(emp["uiuc_propellers"]["apcsf_10x4.7"]["CT"], dtype=np.float64),
            np.asarray(emp["uiuc_propellers"]["apcsf_10x4.7"]["CP"], dtype=np.float64),
        ),
        "uiuc_ancf_10x5": (
            "UIUC Aeronaut CAM 10x5 Fold",
            np.asarray(emp["uiuc_propellers"]["ancf_10x5"]["J"], dtype=np.float64),
            np.asarray(emp["uiuc_propellers"]["ancf_10x5"]["CT"], dtype=np.float64),
            np.asarray(emp["uiuc_propellers"]["ancf_10x5"]["CP"], dtype=np.float64),
        ),
    }

    # Build clean polar drag lookup from prop_airframe_matching
    polar_drag: dict[float, float] = {}
    for entry in emp["prop_airframe_matching"]:
        if entry["airframe_id"] == "rev8_22":
            for pt in entry["sweep"]:
                polar_drag[round(float(pt["ias_mps"]), 2)] = float(pt["drag_n"])
            break

    xml_bemt: dict[str, list[dict[str, float]]] = {k: [] for k in prop_curves}
    polar_bemt: dict[str, list[dict[str, float]]] = {k: [] for k in prop_curves}
    jsbsim_static_i: list[dict[str, float]] = []

    for tr in trims_22:
        v = float(tr["ias_mps"])
        d_xml = float(tr["jsbsim_trim_thrust_n"])
        p_jsb = float(tr["twin_power_w"])
        end_jsb = (USABLE_WH_3S_5AH_85DOD / p_jsb) * 60.0
        jsbsim_static_i.append(
            {
                "ias_mps": v,
                "drag_n": round(d_xml, 4),
                "throttle_01": float(tr["throttle_01"]),
                "twin_current_a": float(tr["twin_current_a"]),
                "p_elec_w": round(p_jsb, 2),
                "endurance_min": round(end_jsb, 2),
            }
        )
        d_pol = polar_drag.get(round(v, 2))
        for pid, (_, j_a, ct_a, cp_a) in prop_curves.items():
            xml_bemt[pid].append(_solve_bemt_at_drag(v, d_xml, j_a, ct_a, cp_a))
            if d_pol is not None:
                polar_bemt[pid].append(_solve_bemt_at_drag(v, d_pol, j_a, ct_a, cp_a))

    out = {
        "schema_version": "1.0.0",
        "method": "Exact single-prop BEMT balance T = CT(J)*rho*n^2*D^4 = D/2, P_elec = 2*CP(J)*rho*n^3*D^5 / 0.78, E = 47.175 Wh / P_elec * 60",
        "usable_battery_wh": USABLE_WH_3S_5AH_85DOD,
        "eta_motor_esc": ETA_MOTOR_ESC,
        "jsbsim_static_current_rev8_22": jsbsim_static_i,
        "xml_drag_bemt": xml_bemt,
        "clean_polar_bemt": polar_bemt,
    }
    GOAL_DIR.mkdir(parents=True, exist_ok=True)
    (GOAL_DIR / "propulsion_reconciled.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def compute_tail_incidence_recomputed() -> dict[str, Any]:
    rows = []
    with (ROOT / "reports" / "rev8" / "cg_tail.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    # Extract exact cg=303mm slope d(trim)/d(inc)
    r303 = sorted([r for r in rows if int(r["cg_mm"]) == 303], key=lambda x: float(x["tail_incidence"]))
    d_trim = float(r303[-1]["estimated_trim_deg"]) - float(r303[0]["estimated_trim_deg"])
    d_inc = float(r303[-1]["tail_incidence"]) - float(r303[0]["tail_incidence"])
    elev_per_inc = abs(d_trim / d_inc)  # verified 1.500 -> tau_e = 0.6667
    tau_open = 1.0 / elev_per_inc
    tau_glauert_hi = 0.78

    ph1 = json.loads((GOAL_DIR / "phase1_audit.json").read_text(encoding="utf-8"))
    base_11 = -16.11
    recomp_rows = []
    for inc in (0.0, -2.0, -4.0, -6.0, -8.0):
        trim_tau667 = base_11 - inc / tau_open
        trim_tau78 = base_11 - inc / tau_glauert_hi
        naive_1to1 = base_11 - inc
        recomp_rows.append(
            {
                "incidence_deg": inc,
                "trim_tau_0667_deg": round(trim_tau667, 2),
                "headroom_tau_0667_deg": round(25.0 + trim_tau667, 2),
                "trim_tau_078_deg": round(trim_tau78, 2),
                "headroom_tau_078_deg": round(25.0 + trim_tau78, 2),
                "prior_naive_1to1_deg": round(naive_1to1, 2),
            }
        )
    out = {
        "schema_version": "1.0.0",
        "source_csv": "reports/rev8/cg_tail.csv",
        "baseline_11mps_trim_deg": base_11,
        "measured_ratio_elev_per_inc_deg": round(elev_per_inc, 4),
        "tau_e_from_cg_tail": round(tau_open, 4),
        "tau_e_glauert_upper": tau_glauert_hi,
        "rows_11mps": recomp_rows,
    }
    (GOAL_DIR / "tail_incidence_recomputed.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def build_propulsion_and_quant_figures(prop_rec: dict[str, Any]) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    emp = json.loads((PAPER_BENCH_DIR / "propulsion_empirical.json").read_text(encoding="utf-8"))
    quant = json.loads((PAPER_BENCH_DIR / "quant_and_sensors.json").read_text(encoding="utf-8"))
    ph1 = json.loads((GOAL_DIR / "phase1_audit.json").read_text(encoding="utf-8"))

    # --- Figure: Propulsion Empirical + Reconciled Endurance (replaces Fig. 4d) ---
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.8), constrained_layout=True)
    fig.suptitle("Empirical 10-Inch Propeller Polars, Motor Bench Curves, & Drag-Reconciled REV8 Cruise Power", fontweight="bold")

    ax = axes[0, 0]
    ref = emp["model_reference_apc_10x45mr"]
    ax.plot(ref["advance_ratio"], ref["ct"], "k--o", ms=3, lw=1.6, label="Sim Ref: APC 10x4.5MR")
    for key, lbl, col in (
        ("apce_10x5", "UIUC APC 10x5E", "#1f77b4"),
        ("apcsf_10x4.7", "UIUC APC 10x4.7SF", "#2ca02c"),
        ("ancf_10x5", "UIUC Aeronaut CAM 10x5", "#d62728"),
    ):
        u = emp["uiuc_propellers"][key]
        ax.plot(u["J"], u["CT"], "-", lw=1.4, color=col, label=lbl)
    ax.axvspan(0.40, 0.56, color="tan", alpha=0.22, label="11 m/s Cruise J Band")
    ax.set_title("(a) Wind-Tunnel Thrust Coefficient CT(J)")
    ax.set_xlabel("Advance Ratio J = V / (n D)")
    ax.set_ylabel("Thrust Coefficient CT")
    ax.grid(True, alpha=0.28)
    ax.legend(loc="upper right", fontsize=6.8)

    ax = axes[0, 1]
    j_ref = np.asarray(ref["advance_ratio"])
    eta_ref = np.where(np.asarray(ref["cp"]) > 1e-6, np.asarray(ref["ct"]) * j_ref / np.asarray(ref["cp"]), 0.0)
    ax.plot(j_ref, eta_ref, "k--o", ms=3, lw=1.6, label="Sim Ref: APC 10x4.5MR")
    for key, lbl, col in (
        ("apce_10x5", "UIUC APC 10x5E (pk 0.665)", "#1f77b4"),
        ("apcsf_10x4.7", "UIUC APC 10x4.7SF (pk 0.656)", "#2ca02c"),
        ("ancf_10x5", "UIUC CAM 10x5 Fold (pk 0.680)", "#d62728"),
    ):
        u = emp["uiuc_propellers"][key]
        ax.plot(u["J"], u["eta"], "-", lw=1.4, color=col, label=lbl)
    ax.set_title("(b) Propulsive Efficiency Across UIUC Curves")
    ax.set_xlabel("Advance Ratio J = V / (n D)")
    ax.set_ylabel("Propulsive Efficiency eta")
    ax.set_ylim(-0.05, 0.82)
    ax.grid(True, alpha=0.28)
    ax.legend(loc="upper left", fontsize=6.8)

    ax = axes[1, 0]
    for b in emp["manufacturer_static_bench"]:
        pwr = [2.0 * pt["power_w"] for pt in b["rows"]]
        thr = [pt["twin_thrust_n"] for pt in b["rows"]]
        ax.plot(pwr, thr, "-o", ms=3.5, lw=1.4, label=b["motor"])
    ax.axhline(2.2 * 9.80665, ls=":", color="k", lw=1.1, label="T/W = 1.0 (21.57 N)")
    ax.set_title("(c) Twin Static Bench Thrust vs. Electrical Power")
    ax.set_xlabel("Twin Electrical Input Power (W)")
    ax.set_ylabel("Twin Static Thrust (N)")
    ax.grid(True, alpha=0.28)
    ax.legend(loc="lower right", fontsize=6.6)

    ax = axes[1, 1]
    jsb = prop_rec["jsbsim_static_current_rev8_22"]
    v_j = [r["ias_mps"] for r in jsb]
    e_j11 = next(r["endurance_min"] for r in jsb if r["ias_mps"] == 11.0)
    xb_1045 = prop_rec["xml_drag_bemt"]["sim_apc_10x45mr"]
    xb_105e = prop_rec["xml_drag_bemt"]["uiuc_apc_10x5e"]
    cb_1045 = prop_rec["clean_polar_bemt"]["sim_apc_10x45mr"]
    e_x45 = next(r["endurance_min"] for r in xb_1045 if r["ias_mps"] == 11.0)
    e_x5e = next(r["endurance_min"] for r in xb_105e if r["ias_mps"] == 11.0)
    e_c45 = next(r["endurance_min"] for r in cb_1045 if r["ias_mps"] == 11.0)
    ax.plot(v_j, [r["endurance_min"] for r in jsb], "k-s", ms=4, lw=1.8, label=f"JSBSim XML Static-I ({e_j11:.1f} min @ 11 m/s)")
    ax.plot([r["ias_mps"] for r in xb_1045], [r["endurance_min"] for r in xb_1045], "-^", color="#d95f02", lw=1.6, label=f"XML Drag (2.09 N) + APC 10x4.5MR ({e_x45:.1f} min)")
    ax.plot([r["ias_mps"] for r in xb_105e], [r["endurance_min"] for r in xb_105e], "-o", color="#1b9e77", lw=1.6, label=f"XML Drag (2.09 N) + APC 10x5E ({e_x5e:.1f} min)")
    ax.plot([r["ias_mps"] for r in cb_1045], [r["endurance_min"] for r in cb_1045], "--", color="#7570b3", lw=1.4, label=f"Ideal VSPAERO Polar (1.01 N) Ref ({e_c45:.1f} min)")
    ax.axvline(11.0, ls=":", color="gray", lw=1.0)
    ax.set_title("(d) Drag-Reconciled Cruise Endurance Bounds (3S 5Ah, 85% DoD)")
    ax.set_xlabel("Indicated Airspeed IAS (m/s)")
    ax.set_ylabel("Estimated Flight Endurance (min)")
    ax.set_ylim(0, 120)
    ax.grid(True, alpha=0.28)
    ax.legend(loc="upper right", fontsize=6.4)

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig_rev_propulsion_reconciled.{ext}", bbox_inches="tight")
    plt.close(fig)

    # --- Figure: Quantization & Datasheet-Grounded Pitot Comparison (replaces Fig. 5c,d) ---
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.6), constrained_layout=True)
    fig.suptitle("Edge Quantization Parity (Simulation) & Datasheet-Grounded Pitot Noise Comparison", fontweight="bold")

    npz = np.load(PAPER_BENCH_DIR / "quant_cache" / "rev8_44x5_actor_test_vectors.npz")
    fp = npz["float32_outputs"]
    e8 = np.sort(np.abs(npz["int8_outputs"] - fp).ravel())
    e16 = np.sort(np.abs(npz["int16_outputs"] - fp).ravel())
    cdf8 = np.linspace(0, 100, len(e8))
    cdf16 = np.linspace(0, 100, len(e16))

    ax = axes[0, 0]
    ax.semilogx(np.maximum(e16, 1e-6), cdf16, color="#1b9e77", lw=1.8, label=f"INT16 (23.7 KB, max {e16[-1]:.4f})")
    ax.semilogx(np.maximum(e8, 1e-6), cdf8, color="#d95f02", lw=1.8, label=f"INT8 (12.8 KB, max {e8[-1]:.4f})")
    ax.set_title("(a) 44x5 Actor ESP-PPQ Open-Loop Error CDF (PPO_Base)")
    ax.set_xlabel("Open-Loop Action Absolute Error |u_q - u_fp32|")
    ax.set_ylabel("Empirical CDF (%)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="upper left")

    ax = axes[0, 1]
    cl = quant["quant_closed_loop_summary"]
    precs = [r["precision"].upper() for r in cl]
    x = np.arange(len(precs))
    w = 0.25
    ax.bar(x - w, [r["ct_rms_m"] for r in cl], width=w, color="#1f77b4", label="CT RMS (m)")
    ax.bar(x, [r["alt_rms_m"] for r in cl], width=w, color="#1b9e77", label="Alt RMS (m)")
    ax.bar(x + w, [10.0 * r["ias_rms_mps"] for r in cl], width=w, color="#e6ab02", label="10x IAS RMS (dm/s)")
    ax.set_xticks(x, precs)
    ax.set_title("(b) Closed-Loop Rollout Parity (12 Missions Each)")
    ax.set_ylabel("Metric Value")
    ax.set_ylim(0, 10.5)
    ax.grid(True, axis="y", alpha=0.28)
    ax.legend(loc="upper left")

    ax = axes[1, 0]
    ias_grid = np.linspace(8.0, 16.0, 17)
    q_grid = 0.5 * RHO_200M * (ias_grid ** 2)
    ax.plot(ias_grid, 100.0 * q_grid / 500.0, "-s", ms=3.5, lw=1.7, color="#1b9e77", label="SDP31 (+/-500 Pa) % Span")
    ax.plot(ias_grid, 100.0 * q_grid / 1500.0, "-o", ms=3.5, lw=1.7, color="#d95f02", label="SDP33 (+/-1500 Pa) % Span")
    ax.axvline(11.0, ls=":", color="gray", lw=1.0)
    ax2 = ax.twinx()
    dv_sdp31 = 0.03 / (RHO_200M * ias_grid)
    dv_sdp33 = 0.10 / (RHO_200M * ias_grid)
    ax2.plot(ias_grid, dv_sdp31, "--v", ms=3.2, lw=1.4, color="#386cb0", label="dV rep. (SDP31 0.03 Pa)")
    ax2.plot(ias_grid, dv_sdp33, "--^", ms=3.2, lw=1.4, color="#bf5b17", label="dV rep. (SDP33 0.10 Pa)")
    ax.set_title("(c) Sensirion Datasheet Span & Repeatability Noise")
    ax.set_xlabel("Indicated Airspeed IAS (m/s)")
    ax.set_ylabel("Pitot Full-Scale Range Utilization (%)")
    ax2.set_ylabel("Repeatability Airspeed Noise (m/s)")
    ax2.set_ylim(0.0, 0.014)
    ax.grid(True, alpha=0.28)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=6.4)

    ax = axes[1, 1]
    labels = ["CurvFF_PID\nSDP31", "CurvFF_PID\nSDP33", "PPO_Base\nSDP31", "PPO_Base\nSDP33"]
    ct_vals, slew_vals = [], []
    for ctrl, tag in (("PID_L1", "sdp31_datasheet"), ("PID_L1", "sdp33_datasheet"), ("PPO_s81_latest", "sdp31_datasheet"), ("PPO_s81_latest", "sdp33_datasheet")):
        sub = [r for r in ph1["pitot_cmp"] if r["controller"] == ctrl and r["case_tag"] == tag]
        ct_vals.append(float(np.mean([r["ct_rms_m"] for r in sub])))
        slew_vals.append(1000.0 * float(np.mean([r["act_slew_rms"] for r in sub])))
    x = np.arange(4)
    ax.bar(x - 0.18, ct_vals, width=0.35, color="#1f77b4", label="CT RMS (m)")
    ax.bar(x + 0.18, slew_vals, width=0.35, color="#7570b3", label="1000x Act. Slew RMS")
    ax.set_xticks(x, labels)
    ax.set_title("(d) Closed-Loop Datasheet Noise (N=8 S7 Routes; <=2.2% Diff)")
    ax.set_ylabel("Value (m or x10^-3/step)")
    ax.set_ylim(0, 13.0)
    ax.grid(True, axis="y", alpha=0.28)
    ax.legend(loc="upper left", fontsize=7.0)

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig_rev_quant_and_pitot_datasheet.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote propulsion & quant/pitot figures to {FIG_DIR}")


def build_stage2_figure() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    s2 = json.loads((GOAL_DIR / "stage2_ablations.json").read_text(encoding="utf-8"))

    # --- Figure: Stage 2 Learning Curves ---
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), constrained_layout=True)
    fig.suptitle("Stage 2 Validation Learning Curves (3.10M Step Budget, N=11 Disjoint Validation Scenarios)", fontweight="bold")
    l1_ct = s2["classical_val"]["L1_TECS"]["ct_rms_m"]
    l1_sc = s2["classical_val"]["L1_TECS"]["val_score"]

    styles = [
        ("S1_DR", "S1_DR", "#7f7f7f", "-"),
        ("S2_Airfloor", "S2_Airfloor", "#ff7f0e", "-"),
        ("S3_Mirror", "S3_Mirror", "#d62728", "--"),
        ("S4_MemRaw", "S4_MemRaw", "#9467bd", "-."),
        ("S5_MemAW", "S5_MemAW", "#2ca02c", "-"),
        ("S6_AsymCritic", "S6_AsymCritic", "#8c564b", ":"),
        ("S7_Res015", "S7_Res015", "#1f77b4", "-"),
    ]
    for key, lbl, col, ls in styles:
        run = s2["table_a_runs"].get(key)
        if not run:
            continue
        pts = run["learning_curve"]
        xs = [p["step"] / 1e6 for p in pts]
        axes[0].plot(xs, [p["val_score"] for p in pts], ls=ls, color=col, lw=1.6, marker="o", ms=2.5, label=lbl)
        axes[1].plot(xs, [p["ct_rms_m"] for p in pts], ls=ls, color=col, lw=1.6, marker="o", ms=2.5)

    for cname, col, ls in (("C1_DR_Floor_Mirror", "#e377c2", "--"), ("C2_DR_Floor_MemAW_Mirror", "#17becf", "-")):
        run = s2.get("table_b_runs", {}).get(cname)
        if not run:
            continue
        pts = run["learning_curve"]
        xs = [p["step"] / 1e6 for p in pts]
        axes[0].plot(xs, [p["val_score"] for p in pts], ls=ls, color=col, lw=1.5, label=cname.split("_")[0])
        axes[1].plot(xs, [p["ct_rms_m"] for p in pts], ls=ls, color=col, lw=1.5)

    axes[0].axhline(l1_sc, color="k", ls=":", lw=1.2, label=f"L1_TECS (score {l1_sc:.1f} / CT {l1_ct:.2f} m)")
    axes[1].axhline(l1_ct, color="k", ls=":", lw=1.2)
    axes[0].set_title("(a) Validation Composite Score vs. Training Steps")
    axes[0].set_xlabel("Environment Steps (Millions)")
    axes[0].set_ylabel("Validation Composite Score")
    axes[0].grid(True, alpha=0.28)

    axes[1].set_title("(b) Validation Cross-Track RMS vs. Training Steps")
    axes[1].set_xlabel("Environment Steps (Millions)")
    axes[1].set_ylabel("Validation CT RMS (m)")
    axes[1].grid(True, alpha=0.28)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.10), fontsize=7.6)

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig_rev_stage2_learning_curves.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote Stage 2 learning curves to {FIG_DIR}")


def build_stage3_figures() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    s3 = json.loads((GOAL_DIR / "stage3_eval.json").read_text(encoding="utf-8"))
    sens = json.loads((GOAL_DIR / "stage3_sensitivity.json").read_text(encoding="utf-8"))

    # --- Figure: Stage 3 Paired Frozen Evaluation ---
    ctrl_order = [c["name"] for c in s3["controllers"]]
    classes = list(s3["paired_by_class"].keys())
    short_cls = {
        "nominal": "Nominal",
        "steady_crosswind": "Crosswind",
        "gust_1cos": "Gusts",
        "mass_cg_thrust": "Mass/Thr",
        "capture_vertical": "Capture",
        "oei_fault": "OEI Fault",
    }
    colors = ["#7570b3", "#1f78b4", "#e31a1c", "#ff7f00", "#33a02c", "#6a3d9a"]

    by_key = {(r["dist_class"], r["controller"]): r for r in s3["summary"]}
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 6.8), constrained_layout=True)
    fig.suptitle("Stage 3 Unseen 200-Seed Paired Evaluation Across Six Disturbance Classes (N=1,200 Episodes/Controller)", fontweight="bold")

    x = np.arange(len(classes))
    w = 0.82 / max(1, len(ctrl_order))
    offs = (np.arange(len(ctrl_order)) - (len(ctrl_order) - 1) / 2.0) * w

    for ci, cname in enumerate(ctrl_order):
        sf_vals = [100.0 * by_key[(dc, cname)]["stall_free"]["rate"] for dc in classes]
        sf_lo = [100.0 * (by_key[(dc, cname)]["stall_free"]["rate"] - by_key[(dc, cname)]["stall_free"]["ci95_lo"]) for dc in classes]
        sf_hi = [100.0 * (by_key[(dc, cname)]["stall_free"]["ci95_hi"] - by_key[(dc, cname)]["stall_free"]["rate"]) for dc in classes]
        axes[0, 0].bar(x + offs[ci], sf_vals, width=w, color=colors[ci % len(colors)], yerr=[sf_lo, sf_hi], capsize=1.8, label=cname)

        comp_vals = [100.0 * by_key[(dc, cname)]["completion"]["rate"] for dc in classes]
        axes[0, 1].bar(x + offs[ci], comp_vals, width=w, color=colors[ci % len(colors)], label=cname)

        ct_vals = [by_key[(dc, cname)]["ct_rms_m"]["mean"] for dc in classes]
        ct_errs = [by_key[(dc, cname)]["ct_rms_m"]["ci95"] for dc in classes]
        axes[1, 0].bar(x + offs[ci], ct_vals, width=w, color=colors[ci % len(colors)], yerr=ct_errs, capsize=1.8, label=cname)

        slew_vals = [1000.0 * by_key[(dc, cname)]["act_slew_rms"]["mean"] for dc in classes]
        axes[1, 1].bar(x + offs[ci], slew_vals, width=w, color=colors[ci % len(colors)], label=cname)

    for ax in axes.flat:
        ax.set_xticks(x, [short_cls.get(c, c) for c in classes])
        ax.grid(True, axis="y", alpha=0.28)
    axes[0, 0].set_ylim(66, 102.5)
    axes[0, 0].set_title("(a) Stall-Free Survival (%, V_tas >= 8.456 m/s, 95% CI)")
    axes[0, 1].set_ylim(50, 103)
    axes[0, 1].set_title("(b) Pure Route Completion (%)")
    axes[1, 0].set_title("(c) Cross-Track Tracking Error (m, +/-95% CI)")
    axes[1, 1].set_title("(d) Executed Control Slew RMS (x10^-3 / step)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(ctrl_order), bbox_to_anchor=(0.5, 1.03), fontsize=7.5)

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig_rev_stage3_paired_eval.{ext}", bbox_inches="tight")
    plt.close(fig)

    # --- Figure: Sensitivity (CL_max & XML vs VSPAERO Drag) ---
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), constrained_layout=True)
    fig.suptitle("Physical Model Sensitivity: 1g Stall Assumption (CL_max) & Plant Zero-Lift Drag (CD0)", fontweight="bold")
    cl_rows = sens["clmax_sensitivity"]
    cl_x = [r["cl_max"] for r in cl_rows]
    for ci, cname in enumerate(ctrl_order):
        ys = [100.0 * r["controllers"][cname]["stall_free"]["rate"] for r in cl_rows]
        axes[0].plot(cl_x, ys, "-o", ms=3.5, lw=1.6, color=colors[ci % len(colors)], label=cname)
    axes[0].axvline(1.05, ls=":", color="k", lw=1.0)
    axes[0].set_title("(a) Pooled Stall-Free Rate vs. Assumed CL_max (N=1,200)")
    axes[0].set_xlabel("Assumed Wing-Body CL_max")
    axes[0].set_ylabel("Stall-Free Survival (%)")
    axes[0].grid(True, alpha=0.28)
    axes[0].legend(loc="lower right", fontsize=6.8)

    ds = sens["drag_sensitivity"]
    dx = np.arange(len(ctrl_order))
    xml_ct = [ds[c]["xml_cd0_041"]["ct_rms_m"]["mean"] for c in ctrl_order]
    vsp_ct = [ds[c]["vspaero_cd0_0131"]["ct_rms_m"]["mean"] for c in ctrl_order]
    n_drag = ds[ctrl_order[0]]["n"]
    axes[1].bar(dx - 0.18, xml_ct, width=0.35, color="#d95f02", label="XML CD0=0.041 (D=2.09 N)")
    axes[1].bar(dx + 0.18, vsp_ct, width=0.35, color="#1b9e77", label="VSPAERO CD0=0.0131 (D=1.02 N)")
    axes[1].set_xticks(dx, ctrl_order, rotation=18, ha="right")
    axes[1].set_title(f"(b) Cross-Track Sensitivity to Drag Model (N={n_drag} Paired)")
    axes[1].set_ylabel("CT RMS (m)")
    axes[1].set_ylim(0, 10.5)
    axes[1].grid(True, axis="y", alpha=0.28)
    axes[1].legend(loc="upper right", fontsize=7.0)

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig_rev_sensitivity.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote Stage 3 & sensitivity figures to {FIG_DIR}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("prep", "stage2", "stage3", "all"), default="prep")
    args = ap.parse_args()

    if args.phase in ("prep", "all"):
        prop_rec = derive_reconciled_propulsion()
        compute_tail_incidence_recomputed()
        build_propulsion_and_quant_figures(prop_rec)
    if args.phase in ("stage2", "all"):
        build_stage2_figure()
    if args.phase in ("stage3", "all"):
        build_stage3_figures()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
