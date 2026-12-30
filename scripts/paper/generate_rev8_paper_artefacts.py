"""Parallel publication figure, schematic mirror, and Markdown/LaTeX table builder for REV8.

Reads verified simulation outputs from experiments/runs/rev8_paper_benchmarks/,
models/rev8/{clean,full}.polar, and reports/rev8/altitude/progress.csv, then renders
all 7 multi-panel figures (300-DPI PNG + vector PDF) plus 4 schematic PNG mirrors in
parallel across a single-thread-pinned spawned worker pool, and emits canonical
LaTeX (booktabs) and Markdown tables.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

from scripts.paper._worker_pool import PaperWorkerPool, REPO_ROOT, pin_single_thread_env

pin_single_thread_env()

import numpy as np  # noqa: E402

BENCH_DIR = REPO_ROOT / "experiments" / "runs" / "rev8_paper_benchmarks"
FIG_DIR = REPO_ROOT / "reports" / "figures" / "rev8_paper"
TABLE_DIR = REPO_ROOT / "reports" / "paper_draft" / "tables"

# Okabe-Ito colorblind-safe publication palette
PALETTE = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "red": "#D55E00",
    "purple": "#CC79A7",
    "cyan": "#56B4E9",
    "slate": "#334155",
    "dark": "#0F172A",
    "gold": "#B45309",
}


def _configure_mpl():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "legend.fontsize": 7.3,
            "figure.titlesize": 11.0,
            "figure.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.08,
        }
    )
    return plt


def _parse_polar_file(path: Path) -> dict[str, list[float]]:
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.strip().startswith("#")]
    h_idx = next(i for i, ln in enumerate(lines) if "AoA" in ln.split())
    hdr = lines[h_idx].split()
    out: dict[str, list[float]] = {k: [] for k in ("AoA", "CL", "CDtot", "CMy", "LoD")}
    for ln in lines[h_idx + 1 :]:
        parts = ln.split()
        if len(parts) != len(hdr):
            continue
        try:
            vals = dict(zip(hdr, [float(x) for x in parts]))
        except ValueError:
            continue
        out["AoA"].append(vals["AoA"])
        out["CL"].append(vals["CLtot"] if "CLtot" in vals else vals["CL"])
        out["CDtot"].append(vals["CDtot"])
        out["CMy"].append(vals["CMytot"] if "CMytot" in vals else vals.get("CMy", 0.0))
        out["LoD"].append(vals.get("L/D", (out["CL"][-1] / out["CDtot"][-1]) if out["CDtot"][-1] else 0.0))
    return out


def _save_fig(fig, plt, stem: str) -> dict[str, str]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    png_path = FIG_DIR / f"{stem}.png"
    pdf_path = FIG_DIR / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path)
    plt.close(fig)
    return {"stem": stem, "png": str(png_path), "pdf": str(pdf_path)}


def _render_fig1_aerodynamics(prop_data: dict[str, Any]) -> dict[str, str]:
    plt = _configure_mpl()
    clean = _parse_polar_file(REPO_ROOT / "models" / "rev8" / "clean.polar")
    full = _parse_polar_file(REPO_ROOT / "models" / "rev8" / "full.polar")

    fig, axs = plt.subplots(2, 2, figsize=(10.8, 7.6), constrained_layout=True)

    # (a) CL vs AoA
    ax = axs[0, 0]
    ax.plot(clean["AoA"], clean["CL"], "o-", color=PALETTE["cyan"], label="VSPAERO Clean Wing-Tail", ms=4, lw=1.6)
    ax.plot(full["AoA"], full["CL"], "s-", color=PALETTE["blue"], label="VSPAERO Full Airframe", ms=4, lw=1.8)
    for row in prop_data["jsbsim_trims"]:
        af = row["airframe_id"]
        t11 = next((r for r in row["trims"] if abs(r["ias_mps"] - 11.0) < 1e-6 and r["converged"]), None)
        if t11:
            cl11 = float(np.interp(t11["alpha_deg"], full["AoA"], full["CL"]))
            ax.scatter([t11["alpha_deg"]], [cl11], s=42, zorder=5, label=f"{af} cruise (11 m/s: {t11['alpha_deg']:.2f} deg)")
    ax.set_xlabel("Angle of Attack AoA (deg)")
    ax.set_ylabel("Lift Coefficient CL")
    ax.set_title("(a) Lift Curve & 11 m/s Trim Points")
    ax.legend(loc="upper left", frameon=True, framealpha=0.9)

    # (b) Drag Polar
    ax = axs[0, 1]
    ax.plot(clean["CDtot"], clean["CL"], "o-", color=PALETTE["cyan"], label="Clean Airframe", ms=4, lw=1.6)
    ax.plot(full["CDtot"], full["CL"], "s-", color=PALETTE["blue"], label="Full Airframe", ms=4, lw=1.8)
    ax.set_xlabel("Total Drag Coefficient CDtot")
    ax.set_ylabel("Lift Coefficient CL")
    ax.set_title("(b) VSPAERO Viscous + Induced Drag Polar")
    ax.legend(loc="lower right", frameon=True, framealpha=0.9)

    # (c) L/D and CMy vs AoA
    ax = axs[1, 0]
    ax.plot(full["AoA"], full["LoD"], "s-", color=PALETTE["green"], label="Full Airframe L/D", lw=1.8, ms=4)
    ax.set_xlabel("Angle of Attack AoA (deg)")
    ax.set_ylabel("Lift-to-Drag Ratio L/D", color=PALETTE["green"])
    ax.tick_params(axis="y", labelcolor=PALETTE["green"])
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(clean["AoA"], clean["CMy"], "--^", color=PALETTE["red"], label="CMy Clean", lw=1.4, ms=3.5)
    ax2.plot(full["AoA"], full["CMy"], "-o", color=PALETTE["orange"], label="CMy Full (CG 303 mm)", lw=1.6, ms=3.5)
    ax2.set_ylabel("Pitching Moment CMy", color=PALETTE["red"])
    ax2.tick_params(axis="y", labelcolor=PALETTE["red"])
    lines1, lbls1 = ax.get_legend_handles_labels()
    lines2, lbls2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, lbls1 + lbls2, loc="upper left", frameon=True, framealpha=0.9)
    ax.set_title("(c) Glide Efficiency L/D & Longitudinal Stability")

    # (d) JSBSim Trim Throttle across airframes & airspeeds
    ax = axs[1, 1]
    colors_af = {"rev8_20": PALETTE["green"], "rev8_22": PALETTE["blue"], "rev8_24": PALETTE["red"]}
    for row in prop_data["jsbsim_trims"]:
        af = row["airframe_id"]
        conv = [t for t in row["trims"] if t.get("converged")]
        ax.plot(
            [t["ias_mps"] for t in conv],
            [100.0 * t["throttle_01"] for t in conv],
            "o-",
            color=colors_af.get(af, PALETTE["slate"]),
            lw=1.8,
            ms=4.5,
            label=f"{af} ({af[-2]}.{'0' if af[-1]=='0' else af[-1]} kg)",
        )
    ax.axhline(100.0, color="black", ls=":", lw=1.2, label="Max Static/Dynamic Throttle (100%)")
    ax.axvline(11.0, color=PALETTE["slate"], ls="--", lw=1.1, label="Nominal Cruise (11.0 m/s)")
    ax.set_xlabel("Indicated Airspeed IAS (m/s)")
    ax.set_ylabel("Level Trim Throttle (%)")
    ax.set_ylim(55, 106)
    ax.set_title("(d) Closed-Loop JSBSim Trim Throttle vs. Airspeed")
    ax.legend(loc="lower right", frameon=True, framealpha=0.9)

    fig.suptitle("REV8 VSPAERO Aerodynamics, Static Margin, and JSBSim Airspeed Trim Envelope")
    return _save_fig(fig, plt, "fig1_rev8_vspaero_aerodynamics")


def _render_fig2_propulsion(prop_data: dict[str, Any]) -> dict[str, str]:
    plt = _configure_mpl()
    fig, axs = plt.subplots(2, 2, figsize=(11.0, 7.8), constrained_layout=True)

    ref = prop_data["model_reference_apc_10x45mr"]
    uiuc = prop_data["uiuc_propellers"]
    prop_styles = {
        "apce_10x5": ("UIUC APC 10x5E", PALETTE["blue"], "-o"),
        "apcsf_10x4.7": ("UIUC APC 10x4.7SF", PALETTE["green"], "-s"),
        "ancf_10x5": ("UIUC Aeronaut CAM 10x5 Fold", PALETTE["purple"], "-D"),
        "mas_10x5": ("UIUC Master Airscrew 10x5", PALETTE["orange"], "-^"),
        "gwssf_10x4.7": ("UIUC GWS 10x4.7SF", PALETTE["cyan"], "--v"),
    }

    # (a) CT vs J
    ax = axs[0, 0]
    ax.plot(ref["advance_ratio"], ref["ct"], "k--P", lw=2.0, ms=5, label="Sim Ref: APC 10x4.5MR (7000 RPM)")
    for pid, (lbl, col, fmt) in prop_styles.items():
        if pid in uiuc:
            ax.plot(uiuc[pid]["J"], uiuc[pid]["CT"], fmt, color=col, lw=1.5, ms=3.3, label=f"{lbl} ({uiuc[pid]['rep_wind_rpm']} RPM)")
    ax.axvspan(0.41, 0.56, color=PALETTE["gold"], alpha=0.14, label="REV8 11 m/s Cruise J Band")
    ax.set_xlabel("Advance Ratio J = V / (n D)")
    ax.set_ylabel("Thrust Coefficient CT")
    ax.set_title("(a) Wind-Tunnel Thrust Lapse vs. Simulator Reference")
    ax.legend(loc="lower left", fontsize=6.6, frameon=True, framealpha=0.92)

    # (b) Eta vs J
    ax = axs[0, 1]
    j_r = np.asarray(ref["advance_ratio"], dtype=float)
    ct_r = np.asarray(ref["ct"], dtype=float)
    cp_r = np.asarray(ref["cp"], dtype=float)
    eta_r = np.where(cp_r > 1e-6, ct_r * j_r / cp_r, 0.0)
    ax.plot(j_r, eta_r, "k--P", lw=2.0, ms=5, label="Sim Ref: APC 10x4.5MR")
    for pid, (lbl, col, fmt) in prop_styles.items():
        if pid in uiuc:
            ax.plot(uiuc[pid]["J"], uiuc[pid]["eta"], fmt, color=col, lw=1.5, ms=3.3, label=f"{lbl} (peak {uiuc[pid]['eta_max']:.3f})")
    ax.set_xlabel("Advance Ratio J = V / (n D)")
    ax.set_ylabel("Propeller Efficiency eta")
    ax.set_ylim(0.0, 0.96)
    ax.set_title("(b) Propeller Propulsive Efficiency Across UIUC Curves")
    ax.legend(loc="upper left", ncol=2, fontsize=6.1, frameon=True, framealpha=0.94)

    # (c) Manufacturer static bench comparison (Twin thrust vs Twin Electrical Power)
    ax = axs[1, 0]
    bench_colors = [PALETTE["slate"], PALETTE["blue"], PALETTE["green"], PALETTE["red"]]
    for tbl, col in zip(prop_data["manufacturer_static_bench"], bench_colors):
        pw = [2.0 * r["power_w"] for r in tbl["rows"]]
        tn = [r["twin_thrust_n"] for r in tbl["rows"]]
        ax.plot(pw, tn, "o-", color=col, lw=1.8, ms=4.2, label=tbl["motor"])
    ax.axhline(2.2 * 9.80665, color="black", ls=":", lw=1.1, label="T/W = 1.0 (2.2 kg = 21.57 N)")
    ax.axhline(2.2 * 9.80665 * 0.495, color=PALETTE["gold"], ls="--", lw=1.1, label="REV8 3S Peak (10.67 N, T/W=0.495)")
    ax.set_xlabel("Twin Electrical Input Power (W)")
    ax.set_ylabel("Twin Static Thrust (N)")
    ax.set_title("(c) Empirical 2212-Class Motor Bench Curves (Twin)")
    ax.legend(loc="lower right", fontsize=6.6, frameon=True, framealpha=0.92)

    # (d) Coupled REV8 2.2 kg BEMT cruise endurance vs IAS
    ax = axs[1, 1]
    for pid, lbl, col in [
        ("model_apc_10x45mr", "Sim APC 10x4.5MR", PALETTE["slate"]),
        ("ancf_10x5", "Aeronaut CAM 10x5 Fold", PALETTE["purple"]),
        ("apce_10x5", "APC 10x5E", PALETTE["blue"]),
        ("apcsf_10x4.7", "APC 10x4.7SF", PALETTE["green"]),
        ("mas_10x5", "Master Airscrew 10x5", PALETTE["orange"]),
    ]:
        match = next((m for m in prop_data["prop_airframe_matching"] if m["prop_id"] == pid and m["airframe_id"] == "rev8_22"), None)
        if match:
            sw = [r for r in match["sweep"] if 9.0 <= r["ias_mps"] <= 15.0]
            ax.plot(
                [r["ias_mps"] for r in sw],
                [r["endurance_min_5ah"] for r in sw],
                "o-",
                color=col,
                lw=1.7,
                ms=3.8,
                label=f"{lbl} (@11 m/s: {match['cruise_11_mps']['endurance_min_5ah']:.1f} min)",
            )
    ax.axvline(11.0, color="black", ls=":", lw=1.1)
    ax.set_xlabel("Cruise Airspeed IAS (m/s)")
    ax.set_ylabel("Est. Flight Endurance (min, 3S 5Ah 85% DoD)")
    ax.set_title("(d) Polar-Matched Twin REV8 (2.2 kg) Endurance Envelope")
    ax.legend(loc="upper right", fontsize=6.6, frameon=True, framealpha=0.92)

    fig.suptitle("Empirical 2212 Brushless Bench Data & UIUC 10-Inch Propeller Cross-Validation")
    return _save_fig(fig, plt, "fig2_rev8_propulsion_empirical")


def _render_fig3_curriculum(bench_data: dict[str, Any]) -> dict[str, str]:
    plt = _configure_mpl()
    prog_rows = list(csv.DictReader((REPO_ROOT / "reports" / "rev8" / "altitude" / "progress.csv").open("r", encoding="utf-8")))
    val_full = bench_data["validation_history_full"]

    steps_m = [float(r["actual_steps"]) / 1e6 for r in val_full]
    promos_m = [float(r["actual_steps"]) / 1e6 for r in prog_rows if r["gate_passed"] == "True"]

    fig, axs = plt.subplots(2, 2, figsize=(11.2, 7.8), constrained_layout=True)

    # (a) Survival & Route Completion + promotions
    ax = axs[0, 0]
    ax.plot(steps_m, [100.0 * r["survival_rate"] for r in val_full], "o-", color=PALETTE["blue"], ms=3, lw=1.7, label="Survival Rate (%)")
    ax.plot(steps_m, [100.0 * r["route_completion_rate"] for r in val_full], "s-", color=PALETTE["green"], ms=3, lw=1.7, label="Route Completion (%)")
    for p in promos_m:
        ax.axvline(p, color=PALETTE["green"], alpha=0.32, lw=1.1, ls="--")
    ax.axvline(2.408, color=PALETTE["gold"], ls=":", lw=1.1, label="S6 Promotion (2.41M)")
    ax.axvline(2.851, color=PALETTE["purple"], ls=":", lw=1.1, label="S7 Promotion (2.85M)")
    ax.set_xlabel("PPO Environment Transitions (Millions)")
    ax.set_ylabel("Validation Rate (%)")
    ax.set_ylim(-4, 108)
    ax.set_title("(a) 11-Stage Curriculum Progression & Gate Promotions")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92)

    # (b) Tracking metrics
    ax = axs[0, 1]
    ax.plot(steps_m, [r["mean_ct_rms_m"] for r in val_full], "o-", color=PALETTE["blue"], ms=2.8, lw=1.5, label="Cross-Track RMS (m)")
    ax.plot(steps_m, [r["mean_alt_rms_m"] for r in val_full], "s-", color=PALETTE["green"], ms=2.8, lw=1.5, label="Altitude RMS (m)")
    ax.plot(steps_m, [10.0 * r["mean_ias_rms_mps"] for r in val_full], "^-", color=PALETTE["orange"], ms=2.8, lw=1.4, label="10 x IAS RMS (dm/s)")
    ax.axhline(8.0, color=PALETTE["blue"], ls=":", lw=1.0, alpha=0.7, label="CT Gate Limit (8 m)")
    ax.axhline(3.0, color=PALETTE["green"], ls=":", lw=1.0, alpha=0.7, label="Alt Gate Limit (3 m)")
    for p in promos_m:
        ax.axvline(p, color=PALETTE["slate"], alpha=0.2, lw=0.9, ls="--")
    ax.set_xlabel("PPO Environment Transitions (Millions)")
    ax.set_ylabel("Validation Tracking Error")
    ax.set_ylim(0, 16.5)
    ax.set_title("(b) Closed-Loop Validation Tracking Error Convergence")
    ax.legend(loc="upper right", fontsize=6.7, frameon=True, framealpha=0.92)

    # (c) Full 0->3.10M Reward Tracking Terms
    ax = axs[1, 0]
    for k, lbl, col in [
        ("alt_tracking", "Altitude Track", PALETTE["green"]),
        ("alt_recovery", "Altitude Recovery", PALETTE["cyan"]),
        ("cross_track", "Cross-Track", PALETTE["blue"]),
        ("track_direction", "Track Heading", PALETTE["purple"]),
        ("ias_tracking", "IAS Track", PALETTE["orange"]),
        ("att_tracking", "Attitude (S1-S3)", PALETTE["slate"]),
    ]:
        ax.plot(steps_m, [r["reward_means"].get(k, 0.0) for r in val_full], ".-", color=col, lw=1.4, ms=3, label=lbl)
    ax.set_xlabel("PPO Environment Transitions (Millions)")
    ax.set_ylabel("Mean Step Reward Component")
    ax.set_title("(c) Complete 0 -> 3.10M Positive Tracking Rewards")
    ax.legend(loc="best", ncol=2, fontsize=6.7, frameon=True, framealpha=0.92)

    # (d) Full 0->3.10M Regularization / Penalty Terms
    ax = axs[1, 1]
    for k, lbl, col in [
        ("tecs_energy", "TECS Energy", PALETTE["red"]),
        ("tecs_balance", "TECS Balance", PALETTE["purple"]),
        ("power", "Power Cost", PALETTE["orange"]),
        ("imbalance", "Motor Imbalance", PALETTE["blue"]),
        ("sideslip_damping", "Sideslip Damp", PALETTE["green"]),
        ("rate_damping", "Rate Damp", PALETTE["slate"]),
    ]:
        ax.plot(steps_m, [r["reward_means"].get(k, 0.0) for r in val_full], ".-", color=col, lw=1.4, ms=3, label=lbl)
    ax.set_xlabel("PPO Environment Transitions (Millions)")
    ax.set_ylabel("Mean Step Penalty Component")
    ax.set_title("(d) Complete 0 -> 3.10M Energy, TECS & Actuator Penalties")
    ax.legend(loc="lower right", ncol=2, fontsize=6.7, frameon=True, framealpha=0.92)

    fig.suptitle("REV8 Seed 81 Full 3.10M Transition Curriculum & Validation Decomposition (63 Checkpoints)")
    return _save_fig(fig, plt, "fig3_rev8_curriculum_and_reward_3m")


def _render_fig4_wgs84(bench_data: dict[str, Any]) -> dict[str, str]:
    plt = _configure_mpl()
    traces = bench_data["traces"]
    sums = bench_data["summaries"]

    fig, axs = plt.subplots(2, 2, figsize=(11.2, 7.8), constrained_layout=True)

    # (a) S8_long Slalom 2D track (east vs north, ref vs PPO vs PID)
    ax = axs[0, 0]
    for ctrl, lbl, col, ls in [
        ("PPO_s81_latest", "PPO 3.10M", PALETTE["blue"], "-"),
        ("PID_L1", "REV8 PID+L1", PALETTE["red"], "--"),
    ]:
        tkey = next((k for k in traces if k.startswith(f"s8_long_families__{ctrl}__slalom")), None)
        if tkey:
            tr = traces[tkey]
            if ctrl == "PPO_s81_latest" and tr["reference_ne_alt"]:
                ref = np.asarray(tr["reference_ne_alt"])
                ax.plot(ref[:, 1], ref[:, 0], color="black", lw=1.2, ls=":", label="WGS84 Reference")
            pts = tr["points"]
            ax.plot([p["e"] for p in pts], [p["n"] for p in pts], ls=ls, color=col, lw=1.5, label=f"{lbl} (CT={tr['meta']['ct_rms_m']:.2f}m)")
    ax.set_xlabel("East Position (m)")
    ax.set_ylabel("North Position (m)")
    ax.set_title("(a) S8_long Slalom (~15-30 km WGS84 Plan View)")
    ax.legend(loc="best", frameon=True, framealpha=0.92)

    # (b) S8_long Orbit/Spiral track
    ax = axs[0, 1]
    for ctrl, lbl, col, ls in [
        ("PPO_s81_latest", "PPO 3.10M", PALETTE["blue"], "-"),
        ("PID_L1", "REV8 PID+L1", PALETTE["red"], "--"),
    ]:
        tkey = next((k for k in traces if k.startswith(f"s8_long_families__{ctrl}__spiral")), None)
        if tkey:
            tr = traces[tkey]
            if ctrl == "PPO_s81_latest" and tr["reference_ne_alt"]:
                ref = np.asarray(tr["reference_ne_alt"])
                ax.plot(ref[:, 1], ref[:, 0], color="black", lw=1.2, ls=":", label="WGS84 Reference")
            pts = tr["points"]
            ax.plot([p["e"] for p in pts], [p["n"] for p in pts], ls=ls, color=col, lw=1.5, label=f"{lbl} (Alt={tr['meta']['alt_rms_m']:.2f}m)")
    ax.set_xlabel("East Position (m)")
    ax.set_ylabel("North Position (m)")
    ax.set_title("(b) S8_long Multi-Lap Helical Spiral Track")
    ax.legend(loc="best", frameon=True, framealpha=0.92)

    # (c) Step-climb 220 m comparison (PPO vs PID_L1 vs PID_L1_legacy)
    ax = axs[1, 0]
    for ctrl, lbl, col, ls in [
        ("PPO_s81_latest", "PPO 3.10M", PALETTE["blue"], "-"),
        ("PID_L1", "REV8 PID+L1 (Vert)", PALETTE["green"], "-."),
        ("PID_L1_legacy", "Original PID (Pos Only)", PALETTE["red"], "--"),
    ]:
        tkey = f"vertical_step_targets__{ctrl}__step_220m__s801"
        if tkey in traces:
            pts = traces[tkey]["points"]
            if ctrl == "PPO_s81_latest":
                ax.plot([p["t"] for p in pts], [p["alt_ref_m"] for p in pts], "k:", lw=1.2, label="Target (220 m)")
            ax.plot([p["t"] for p in pts], [p["alt_m"] for p in pts], ls=ls, color=col, lw=1.7, label=f"{lbl} (RMS {traces[tkey]['meta']['alt_rms_m']:.2f}m)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Altitude MSL (m)")
    ax.set_title("(c) +20 m Step-Climb Altitude Tracking Fidelity")
    ax.legend(loc="lower right", fontsize=6.8, frameon=True, framealpha=0.92)

    # (d) Grouped bar across all 8 S7 families: PPO vs PID_L1 vs PID_L1_diff
    ax = axs[1, 1]
    fams = ["transit", "slalom", "survey", "orbit", "hold", "figure8", "spiral", "mixed"]
    x = np.arange(len(fams))
    w = 0.27
    for idx, (ctrl, lbl, col) in enumerate([
        ("PPO_s81_latest", "PPO 3.10M", PALETTE["blue"]),
        ("PID_L1", "PID+L1", PALETTE["green"]),
        ("PID_L1_diff", "PID+L1+Diff", PALETTE["orange"]),
    ]):
        vals = []
        for f in fams:
            row = next((r for r in sums["s7_waypoints_by_family"] if r["controller"] == ctrl and r["family"] == f), None)
            vals.append(row["ct_rms_m"] if row else 0.0)
        ax.bar(x + (idx - 1) * w, vals, width=w, color=col, label=lbl, edgecolor="black", linewidth=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels([f.capitalize() for f in fams], rotation=22, ha="right")
    ax.set_ylabel("Cross-Track RMS Error (m)")
    ax.set_ylim(0.0, 8.8)
    ax.set_title("(d) S7 Cross-Track Error Across All 8 WGS84 Families")
    ax.legend(loc="upper left", ncol=3, frameon=True, framealpha=0.92)

    fig.suptitle("REV8 Closed-Loop WGS84 Navigation & Vertical Guidance: PPO vs. Tuned PID+L1")
    return _save_fig(fig, plt, "fig4_rev8_closed_loop_wgs84")


def _render_fig5_stress(bench_data: dict[str, Any]) -> dict[str, str]:
    plt = _configure_mpl()
    traces = bench_data["traces"]
    sums = bench_data["summaries"]

    fig, axs = plt.subplots(2, 2, figsize=(11.2, 7.8), constrained_layout=True)

    # (a) OEI Left Persistent fault: motor inputs & V-tail deflections
    ax = axs[0, 0]
    tkey_ppo = next((k for k in traces if k.startswith("oei_fault__PPO_s81_latest__left_persistent_transit")), None)
    tkey_pid = next((k for k in traces if k.startswith("oei_fault__PID_L1__left_persistent_transit")), None)
    if tkey_ppo:
        pts = [p for p in traces[tkey_ppo]["points"] if 25.0 <= p["t"] <= 95.0]
        t = [p["t"] for p in pts]
        ax.plot(t, [p["tail_r_deg"] for p in pts], color=PALETTE["blue"], lw=1.6, label="PPO Tail-R (deg)")
        ax.plot(t, [p["tail_l_deg"] for p in pts], color=PALETTE["cyan"], ls="--", lw=1.5, label="PPO Tail-L (deg)")
        ax.plot(t, [20.0 * p["differential"] for p in pts], color=PALETTE["purple"], lw=1.4, label="20 x PPO Diff Cmd")
    if tkey_pid:
        pts_p = [p for p in traces[tkey_pid]["points"] if 25.0 <= p["t"] <= 95.0]
        ax.plot([p["t"] for p in pts_p], [p["tail_r_deg"] for p in pts_p], color=PALETTE["red"], ls=":", lw=1.6, label="PID Tail-R (deg)")
    ax.axvline(40.0, color="red", ls="--", lw=1.2, label="Left Engine Out (t=40s)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Deflection (deg) / Scaled Cmd")
    ax.set_title("(a) Mid-Flight Left-Engine Failure: V-Tail & Mixer Response")
    ax.legend(loc="best", fontsize=6.6, frameon=True, framealpha=0.92)

    # (b) OEI response: Cross-Track & Bank
    ax = axs[0, 1]
    for k, lbl, col, ls in [
        (tkey_ppo, "PPO 3.10M", PALETTE["blue"], "-"),
        (tkey_pid, "PID+L1", PALETTE["red"], "--"),
    ]:
        if k:
            pts = [p for p in traces[k]["points"] if 25.0 <= p["t"] <= 95.0]
            ax.plot([p["t"] for p in pts], [p["ct_m"] for p in pts], ls=ls, color=col, lw=1.7, label=f"{lbl} CT Err (m)")
    ax.axvline(40.0, color="red", ls="--", lw=1.2)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Cross-Track Error (m)")
    ax.set_title("(b) Persistent Left-OEI Lateral Path Excursion")
    ax.legend(loc="best", frameon=True, framealpha=0.92)

    # (c) Discrete 1-cos 6.0 m/s gust disturbance on Slalom
    ax = axs[1, 0]
    gk_ppo = next((k for k in traces if k.startswith("gust_stress__PPO_s81_latest__sev_6p0_slalom")), None)
    gk_pid = next((k for k in traces if k.startswith("gust_stress__PID_L1__sev_6p0_slalom")), None)
    for k, lbl, col, ls in [(gk_ppo, "PPO 3.10M", PALETTE["blue"], "-"), (gk_pid, "PID+L1", PALETTE["red"], "--")]:
        if k:
            pts = [p for p in traces[k]["points"] if p["t"] <= 115.0]
            ax.plot([p["t"] for p in pts], [p["alt_m"] - p["alt_ref_m"] for p in pts], ls=ls, color=col, lw=1.6, label=f"{lbl} Alt Error (m)")
    ax.axvspan(25.0, 30.0, color=PALETTE["gold"], alpha=0.18, label="6 m/s + -2.5 m/s Gust")
    ax.axvspan(75.0, 80.0, color=PALETTE["gold"], alpha=0.18)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Altitude Deviation (m)")
    ax.set_title("(c) Unseen 1-Cosine Gust Rejection (6.0 m/s + 2.5 m/s V)")
    ax.legend(loc="best", frameon=True, framealpha=0.92)

    # (d) Mass Generalization + Capture summary bars
    ax = axs[1, 1]
    cats = ["rev8_20\n(2.0 kg)", "rev8_22\n(2.2 kg)", "rev8_24\n(2.4 kg)", "Capture\n45-60 deg"]
    x = np.arange(len(cats))
    w = 0.34
    ppo_ct = [
        next(r["ct_rms_m"] for r in sums["mass_generalization"] if r["controller"] == "PPO_s81_latest" and r["airframe"] == af)
        for af in ("rev8_20", "rev8_22", "rev8_24")
    ] + [next(r["ct_rms_m"] for r in sums["capture_offset_45_60"] if r["controller"] == "PPO_s81_latest")]
    pid_ct = [
        next(r["ct_rms_m"] for r in sums["mass_generalization"] if r["controller"] == "PID_L1" and r["airframe"] == af)
        for af in ("rev8_20", "rev8_22", "rev8_24")
    ] + [next(r["ct_rms_m"] for r in sums["capture_offset_45_60"] if r["controller"] == "PID_L1")]
    ax.bar(x - w / 2, ppo_ct, width=w, color=PALETTE["blue"], label="PPO 3.10M", edgecolor="black", lw=0.4)
    ax.bar(x + w / 2, pid_ct, width=w, color=PALETTE["green"], label="REV8 PID+L1", edgecolor="black", lw=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_ylabel("Mean Cross-Track RMS (m)")
    ax.set_ylim(0.0, 8.2)
    ax.set_title("(d) Zero-Shot Mass Generalization & Large-Offset Capture")
    ax.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.92)

    fig.suptitle("Stress Resilience: Mid-Flight OEI Faults, Discrete 1-Cosine Gusts, & Payload Shifts")
    return _save_fig(fig, plt, "fig5_rev8_stress_gust_oei_mass")


def _render_fig6_quant_pitot(qdata: dict[str, Any]) -> dict[str, str]:
    plt = _configure_mpl()
    fig, axs = plt.subplots(2, 2, figsize=(11.0, 7.6), constrained_layout=True)

    # Load saved test vectors npz cleanly
    vec_file = Path(qdata["open_loop_export"]["test_vectors_file"])
    npz = np.load(vec_file)
    f32 = npz["float32_outputs"]
    i8 = npz["int8_outputs"]
    i16 = npz["int16_outputs"]

    # (a) Open-loop action error ECDF across 44x5 -> INT8 & INT16
    ax = axs[0, 0]
    err_i8 = np.sort(np.abs(f32 - i8).ravel())
    err_i16 = np.sort(np.abs(f32 - i16).ravel())
    cdf = np.linspace(0, 100, len(err_i8))
    v8 = qdata["open_loop_export"]["variants"]["int8"]
    v16 = qdata["open_loop_export"]["variants"]["int16"]
    ax.semilogx(np.maximum(1e-6, err_i16), cdf, color=PALETTE["green"], lw=2.0, label=f"INT16 ({v16['espdl_bytes']/1024:.1f} KB, max {v16['max_abs_err']:.4f})")
    ax.semilogx(np.maximum(1e-6, err_i8), cdf, color=PALETTE["orange"], lw=2.0, label=f"INT8 ({v8['espdl_bytes']/1024:.1f} KB, max {v8['max_abs_err']:.4f})")
    ax.set_xlabel("Open-Loop Action Absolute Error |u_q - u_fp32|")
    ax.set_ylabel("Empirical CDF (%)")
    ax.set_title("(a) 44x5 Actor ESP-PPQ Open-Loop Error CDF (ESP32-S3)")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92)

    # (b) Closed-loop quantization parity summary
    ax = axs[0, 1]
    qs = qdata["quant_closed_loop_summary"]
    precs = [r["precision"].upper() for r in qs]
    x = np.arange(len(precs))
    w = 0.26
    ax.bar(x - w, [r["ct_rms_m"] for r in qs], width=w, color=PALETTE["blue"], label="CT RMS (m)", edgecolor="black", lw=0.4)
    ax.bar(x, [r["alt_rms_m"] for r in qs], width=w, color=PALETTE["green"], label="Alt RMS (m)", edgecolor="black", lw=0.4)
    ax.bar(x + w, [10.0 * r["ias_rms_mps"] for r in qs], width=w, color=PALETTE["orange"], label="10 x IAS RMS (dm/s)", edgecolor="black", lw=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(precs)
    ax.set_ylabel("Closed-Loop Metric Value")
    ax.set_ylim(0.0, 10.6)
    ax.set_title("(b) Closed-Loop JSBSim Rollout Parity (12 Missions Each)")
    ax.legend(loc="upper left", ncol=3, fontsize=6.8, frameon=True, framealpha=0.92)

    # (c) Pitot theoretical FSR & airspeed RMS vs IAS
    ax = axs[1, 0]
    pt = qdata["pitot_theory_curve"]
    v = [r["ias_mps"] for r in pt]
    ax.plot(v, [r["sdp33_fsr_pct_of_3000pa_span"] for r in pt], "o-", color=PALETTE["red"], lw=1.7, ms=3.5, label="SDP33 (+/-1500 Pa) % Span")
    ax.plot(v, [r["sdp31_fsr_pct_of_500pa"] for r in pt], "s-", color=PALETTE["green"], lw=1.7, ms=3.5, label="SDP31 (+/-500 Pa) % Span")
    ax.axvline(11.0, color="black", ls=":", lw=1.1)
    ax.set_xlabel("Indicated Airspeed IAS (m/s)")
    ax.set_ylabel("Pitot Full-Scale Range Utilization (%)")
    ax.set_ylim(0.0, 41.0)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(v, [r["dv_rms_sdp33_2p75pa_mps"] for r in pt], "--^", color=PALETTE["purple"], lw=1.5, ms=3, label="dV Noise (2.75 Pa RMS)")
    ax2.plot(v, [r["dv_rms_sdp31_0p80pa_mps"] for r in pt], ":v", color=PALETTE["blue"], lw=1.5, ms=3, label="dV Noise (0.80 Pa RMS)")
    ax2.set_ylabel("Equivalent IAS Noise (m/s RMS)", color=PALETTE["purple"])
    ax2.tick_params(axis="y", labelcolor=PALETTE["purple"])
    ax2.set_ylim(0.02, 0.36)
    l1, b1 = ax.get_legend_handles_labels()
    l2, b2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, b1 + b2, loc="upper left", ncol=2, fontsize=6.1, frameon=True, framealpha=0.94)
    ax.set_title("(c) Pitot Range & Noise Sensitivity at REV8 Slow Cruise")

    # (d) Closed-loop sensor ablation
    ax = axs[1, 1]
    ss = qdata["sensor_ablation_summary"]
    short_names = {
        "sdp31_tight_500pa": "SDP31\n0.01 Pa",
        "sdp33_cfg_nominal_0p02pa": "SDP33\n0.02 Pa",
        "sdp33_bench_0p80pa": "SDP33\n0.80 Pa",
        "noisy_pitot_2p75pa": "Noisy\n2.75 Pa",
        "high_noise_5p0pa": "Severe\n5.00 Pa",
        "sdp33_gnss_outage_5s": "5s GNSS\nOutage",
    }
    lbls = [short_names.get(r["sensor_profile"], r["sensor_profile"]) for r in ss]
    x = np.arange(len(ss))
    w = 0.34
    ax.bar(x - w / 2, [10.0 * r["ias_rms_mps"] for r in ss], width=w, color=PALETTE["orange"], label="10 x IAS RMS (dm/s)", edgecolor="black", lw=0.4)
    ax.bar(x + w / 2, [100.0 * r["act_slew_rms"] for r in ss], width=w, color=PALETTE["purple"], label="100 x Act. Slew RMS", edgecolor="black", lw=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(lbls, fontsize=7.0)
    ax.set_ylabel("Closed-Loop Impact Index")
    ax.set_title("(d) Closed-Loop Pitot Noise & GNSS Dropout Ablation")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)

    fig.suptitle("Edge Quantization Parity (ESP32-S3 INT8/INT16) & Pitot/GNSS Sensor Tradeoffs")
    return _save_fig(fig, plt, "fig6_rev8_quantization_and_pitot")


def _render_fig7_launch_land(ll_data: dict[str, Any]) -> dict[str, str]:
    plt = _configure_mpl()
    fig, axs = plt.subplots(2, 2, figsize=(11.2, 7.8), constrained_layout=True)

    launches = ll_data["hand_launch_trials"]
    landings = ll_data["belly_landing_trials"]

    # (a) Heatmap of rev8_22 min_agl_m across v0 x gamma0 (delay=0.35s)
    ax = axs[0, 0]
    sub = [r for r in launches if r["config_id"] == "rev8_22" and abs(r["arm_delay_s"] - 0.35) < 1e-6]
    v0s = sorted(set(r["v0_mps"] for r in sub))
    g0s = sorted(set(r["gamma0_deg"] for r in sub))
    grid = np.zeros((len(g0s), len(v0s)))
    ok_grid = np.zeros_like(grid)
    for gi, g0 in enumerate(g0s):
        for vi, v0 in enumerate(v0s):
            cell = next(r for r in sub if r["v0_mps"] == v0 and r["gamma0_deg"] == g0)
            grid[gi, vi] = cell["min_agl_m"]
            ok_grid[gi, vi] = 1.0 if cell["success"] else 0.0
    im = ax.imshow(grid, origin="lower", aspect="auto", cmap="viridis", vmin=0.0, vmax=1.65)
    ax.set_xticks(np.arange(len(v0s)))
    ax.set_xticklabels([f"{v:.1f}" for v in v0s])
    ax.set_yticks(np.arange(len(g0s)))
    ax.set_yticklabels([f"{int(g)}" for g in g0s])
    for gi in range(len(g0s)):
        for vi in range(len(v0s)):
            mark = "OK" if ok_grid[gi, vi] > 0.5 else "X"
            col = "black" if grid[gi, vi] > 0.95 else "white"
            ax.text(vi, gi, f"{grid[gi, vi]:.2f}\n({mark})", ha="center", va="center", color=col, fontsize=6.4, weight="bold")
    fig.colorbar(im, ax=ax, label="Minimum Launch Clearance AGL (m)")
    ax.set_xlabel("Hand Release Speed v0 (m/s)")
    ax.set_ylabel("Release Pitch Path gamma0 (deg)")
    ax.set_title("(a) REV8 2.2 kg Hand-Launch Safe Envelope (0.35 s Delay)")

    # (b) Hand-launch climbout trajectories
    ax = axs[0, 1]
    for cid, v0, lbl, col, ls in [
        ("rev8_22", 7.5, "REV8 2.2 kg @ 7.5 m/s", PALETTE["red"], "--"),
        ("rev8_22", 8.5, "REV8 2.2 kg @ 8.5 m/s", PALETTE["blue"], "-"),
        ("rev8_22", 9.5, "REV8 2.2 kg @ 9.5 m/s", PALETTE["green"], "-."),
        ("rev8_sunnysky_3s", 7.5, "SunnySky 980KV @ 7.5 m/s", PALETTE["purple"], "-"),
        ("rev7_pusher_3s", 8.5, "REV7 3S Pusher @ 8.5 m/s", PALETTE["orange"], ":"),
    ]:
        row = next((r for r in launches if r["config_id"] == cid and r["v0_mps"] == v0 and r["gamma0_deg"] == 10.0 and abs(r["arm_delay_s"] - 0.35) < 1e-6 and r["trace"]), None)
        if row:
            tr = row["trace"]
            ax.plot([p["t_s"] for p in tr], [p["h_agl_m"] for p in tr], ls=ls, color=col, lw=1.7, label=lbl)
    ax.axhline(0.35, color="black", ls=":", lw=1.0, label="Min Safe Clearance (0.35 m)")
    ax.axhline(15.0, color=PALETTE["slate"], ls="--", lw=1.0, label="RL Handoff Floor (15.0 m)")
    ax.set_xlabel("Time Since Release (s)")
    ax.set_ylabel("Height AGL (m)")
    ax.set_ylim(0, 16.5)
    ax.set_title("(b) Climbout Comparison: Baseline vs. Upgrade & Pusher")
    ax.legend(loc="upper left", fontsize=6.5, frameon=True, framealpha=0.92)

    # (c) Belly self-landing trajectory + prop cutoff + IGE flare
    ax = axs[1, 0]
    row_l = next((r for r in landings if r["config_id"] == "rev8_22" and r["gamma_app_deg"] == -5.0 and r["v_app_mps"] == 10.0 and r["flare_start_agl_m"] == 1.8 and r["mu_turf"] == 0.45 and r["trace"]), None)
    if row_l:
        tr = row_l["trace"]
        x_m = [p["x_m"] for p in tr]
        ax.plot(x_m, [p["h_agl_m"] for p in tr], color=PALETTE["blue"], lw=2.0, label="Height AGL (m)")
        ax.axhline(2.5, color=PALETTE["red"], ls="--", lw=1.2, label="Prop-Off Cutoff (2.5 m)")
        ax.axvline(row_l["prop_cutoff_x_m"], color=PALETTE["red"], ls=":", lw=1.1)
        ax2 = ax.twinx()
        ax2.spines["top"].set_visible(False)
        ax2.plot(x_m, [-p["vz_mps"] for p in tr], color=PALETTE["green"], ls="-.", lw=1.6, label="Sink Rate -Vz (m/s)")
        ax2.axhline(0.70, color=PALETTE["green"], ls=":", lw=1.0, label="Max Safe Touchdown Sink (0.7 m/s)")
        ax2.set_ylabel("Sink Rate (m/s)", color=PALETTE["green"])
        ax2.tick_params(axis="y", labelcolor=PALETTE["green"])
        ax2.set_ylim(0.32, 1.06)
        l1, b1 = ax.get_legend_handles_labels()
        l2, b2 = ax2.get_legend_handles_labels()
        ax.legend(l1 + l2, b1 + b2, loc="lower left", fontsize=6.5, frameon=True, framealpha=0.94)
    ax.set_xlabel("Downrange Distance from 15 m Gate (m)")
    ax.set_ylabel("Height AGL (m)")
    ax.set_ylim(-0.5, 16.2)
    ax.set_title("(c) Autonomous Prop-Off Belly Approach & IGE Flare (rev8_22)")

    # (d) Belly touchdown sink vs approach slope & mass
    ax = axs[1, 1]
    masses = ["rev8_20", "rev8_22", "rev8_24"]
    x = np.arange(len(masses))
    w = 0.25
    for idx, (g_app, col) in enumerate([(-4.0, PALETTE["green"]), (-5.0, PALETTE["blue"]), (-6.0, PALETTE["orange"])]):
        sinks = []
        for af in masses:
            matches = [r["touchdown_sink_mps"] for r in landings if r["config_id"] == af and r["gamma_app_deg"] == g_app and r["mu_turf"] == 0.45 and r["touchdown_sink_mps"] is not None]
            sinks.append(float(np.mean(matches)) if matches else 0.0)
        ax.bar(x + (idx - 1) * w, sinks, width=w, color=col, label=f"Approach {g_app:.0f} deg", edgecolor="black", lw=0.4)
    ax.axhline(0.70, color="red", ls="--", lw=1.2, label="Safe Belly Sink Limit (0.70 m/s)")
    ax.set_xticks(x)
    ax.set_xticklabels(["rev8_20 (2.0 kg)", "rev8_22 (2.2 kg)", "rev8_24 (2.4 kg)"])
    ax.set_ylabel("Mean Touchdown Sink Rate (m/s)")
    ax.set_ylim(0.0, 0.85)
    ax.set_title("(d) Belly Touchdown Sink Rate Sensitivity Across Payload Masses")
    ax.legend(loc="upper left", ncol=2, fontsize=6.6, frameon=True, framealpha=0.92)

    fig.suptitle("Terminal Flight Envelope Feasibility (3-DOF Longitudinal + Wieselsberger Ground Effect)")
    return _save_fig(fig, plt, "fig7_rev8_launch_and_landing")


def _render_diag_mirror(diag_id: str) -> dict[str, str]:
    """Render clean high-DPI PNG schematic mirrors for Markdown draft alongside vector TikZ."""
    plt = _configure_mpl()
    from matplotlib.patches import FancyBboxPatch

    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.2)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc="#EFF6FF", ec="#1D4ED8"):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.015,rounding_size=0.09", facecolor=fc, edgecolor=ec, lw=1.4)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h * 0.72, title, ha="center", va="center", fontsize=8.4, fontweight="bold", color="#0F172A")
        ax.text(x + w / 2, y + h * 0.34, body, ha="center", va="center", fontsize=6.9, color="#334155")

    def arrow(x1, y1, x2, y2, lbl="", lx=None, ly=None):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", lw=1.4, color="#334155"))
        if lbl:
            ax.text(
                lx if lx is not None else (x1 + x2) / 2,
                ly if ly is not None else (y1 + y2) / 2,
                lbl,
                ha="center",
                va="center",
                fontsize=6.7,
                color="#0F172A",
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.92),
            )

    if diag_id == "diag1_system_architecture":
        box(0.15, 2.3, 1.85, 1.35, "WGS84 Route + Vert", "8 Families, Previews @1,2,4s\nh_dot in [-1.19,+0.60] m/s", "#EFF6FF", "#1D4ED8")
        box(2.45, 2.3, 1.85, 1.35, "44-D Obs Builder", "rev8-44x5-v2 Schema\n1.0 m/s IAS Norm, Clip [-5,5]", "#ECFEFF", "#0E7490")
        box(4.85, 2.3, 1.95, 1.35, "Controller (50 Hz)", "PPO 44->64->64->5 (7,365p)\nor Tuned REV8 PID+L1", "#FFF7ED", "#C2410C")
        box(7.35, 2.3, 2.50, 1.35, "Actuator Mix + JSBSim", "V-Tail +-25 deg, Diff <=0.25\n200 Hz rev8_22 + Faults", "#F0FDF4", "#15803D")
        box(2.45, 0.35, 4.35, 1.25, "COTS Sensor Model (ESP32-S3)", "ICM-42688-P IMU (50 Hz) | SDP33/31 Pitot\nMAX-M10S GNSS (10 Hz) | BMP390 Baro", "#FEFCE8", "#A16207")
        box(7.35, 0.35, 2.50, 1.25, "Stress & Fault Injection", "1-cos Gusts (2-6 m/s)\nfcs/left-right-health = 0", "#FEF2F2", "#B91C1C")
        arrow(2.02, 2.98, 2.43, 2.98)
        arrow(4.32, 2.98, 4.83, 2.98, "o_t (44)", lx=4.58, ly=3.26)
        arrow(6.82, 2.98, 7.33, 2.98, "u_t (5)", lx=7.08, ly=3.26)
        arrow(8.05, 2.28, 6.82, 1.05, "true x_t", lx=7.18, ly=1.82)
        arrow(2.43, 1.05, 3.30, 2.28, "meas y_t", lx=2.62, ly=1.82)
        arrow(8.90, 1.62, 8.90, 2.28, "w(t), OEI", lx=9.42, ly=1.95)
        title = "REV8 Twin-Tractor Closed-Loop Guidance, Control & Hardware-Representative Plant"
    elif diag_id == "diag2_airframe_mixers":
        box(0.25, 2.0, 4.3, 1.8, "REV8 Planform & Mass Stations", "b=2.286 m | S=0.4783 m^2 | c_bar=0.209 m\nBattery 139mm | Twin 1045 @ 196mm (y=+-350mm)\nCG 303.0mm | NP 319.6mm (7.93% Static Margin)", "#ECFEFF", "#0E7490")
        box(5.0, 2.1, 4.7, 1.7, "Twin Differential & V-Tail Mixing", "tau_R = clip(elev + rud, -1, 1); tau_L = clip(elev - rud, -1, 1)\ndelta_e = 0.21817*(tau_R + tau_L); delta_r = 0.21817*(tau_R - tau_L)\ndelta = min(0.25, u, 1-u)*u_diff; u_L=(u+delta)*h_L, u_R=(u-delta)*h_R", "#F5F3FF", "#6D28D9")
        box(0.25, 0.3, 9.45, 1.25, "Propeller Ground-Clearance Geometry Constraint (T1 / L1)", "10-in tractor disc (D = 0.254 m) at z_hub = -0.022 m places lower tip at z_tip = -0.149 m below fuselage belly.\nRequires arming delay (<=0.35 s) on hand launch and prop-off cutoff at h <= 2.5 m AGL with folding blades before belly flare.", "#FEF2F2", "#B91C1C")
        title = "REV8 Airframe Geometry, Twin Tractor Differential Mixers, and Prop Clearance"
    elif diag_id == "diag3_curriculum_lifecycle":
        stages = [
            ("S1-S3\n0->1.18M", "Attitude, Straight,\nLevel (2x Pass)"),
            ("S4A-S4B-S4\n1.18->1.92M", "Vert Ramps +-60m,\nCapture & Comb"),
            ("S5-S6\n1.92->2.41M", "Turns, Spirals,\n80-155m Geom"),
            ("S7-S8_long\n2.41->3.10M", "2-30 km WGS84\nVertical Routes"),
            ("ESP-PPQ\n& Terminal", "INT8/16 .espdl\nT1 Launch / L1 Land"),
        ]
        for i, (st, bd) in enumerate(stages):
            fc = "#EFF6FF" if i < 2 else "#F0FDF4" if i < 4 else "#FFF7ED"
            ec = "#1D4ED8" if i < 2 else "#15803D" if i < 4 else "#C2410C"
            x = 0.2 + i * 1.95
            box(x, 1.9, 1.75, 1.65, st, bd, fc, ec)
            if i < len(stages) - 1:
                arrow(x + 1.75, 2.72, x + 1.95, 2.72)
        box(2.15, 0.25, 3.7, 1.15, "Agile Research Branch (rev8_agile A1-A9)", "Forked at S4A step 1,425,408 | Faculty pilot 16,384 steps\nKinetic burst allowance: +1.45 / -2.30 m/s", "#FFFBEB", "#B45309")
        arrow(3.0, 1.9, 3.9, 1.4, "fork")
        title = "REV8 Seed 81 Curriculum Lifecycle, Agile Fork, and Edge Deployment Pipeline"
    else:
        steps_p = [
            ("1. OpenVSP CAD", "twin.vspscript\nSTL hinges"),
            ("2. VSPAERO", "6 runs [-4..+12]\nCG 307.4mm audit"),
            ("3. JSBSim Plant", "rev8_{20,22,24}\nUIUC + 2212 fit"),
            ("4. ESP-PPQ", "INT8/INT16 .espdl\n7,365 params"),
            ("5. HIL Target", "ESP32-S3 50 Hz\nNFWA protocol.h"),
        ]
        for i, (t, b) in enumerate(steps_p):
            x = 0.2 + i * 1.95
            box(x, 1.9, 1.75, 1.65, t, b, "#ECFEFF", "#0E7490")
            if i < len(steps_p) - 1:
                arrow(x + 1.75, 2.72, x + 1.95, 2.72)
        box(0.2, 0.25, 9.55, 1.15, "Verified Gaps Disclosed by Static & Dynamic Code Audit", "VSPAERO Xcg=307.4mm & no slipstream | S81 allow_gusts=false | SDP33 <5% FSR @ 11 m/s | protocol.h capped at 39x4 (vs 44x5)", "#FEF2F2", "#B91C1C")
        title = "End-to-End CAD-to-Avionics Pipeline and Audited Engineering Discrepancies"

    ax.set_title(title, fontsize=10.5, fontweight="bold", pad=8)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    png_path = FIG_DIR / f"{diag_id}.png"
    fig.savefig(png_path, dpi=250)
    plt.close(fig)
    return {"stem": diag_id, "png": str(png_path)}


def _render_job_worker(job: tuple[str, dict[str, Any]]) -> dict[str, str]:
    kind, data = job
    if kind == "fig1":
        return _render_fig1_aerodynamics(data)
    if kind == "fig2":
        return _render_fig2_propulsion(data)
    if kind == "fig3":
        return _render_fig3_curriculum(data)
    if kind == "fig4":
        return _render_fig4_wgs84(data)
    if kind == "fig5":
        return _render_fig5_stress(data)
    if kind == "fig6":
        return _render_fig6_quant_pitot(data)
    if kind == "fig7":
        return _render_fig7_launch_land(data)
    if kind.startswith("diag"):
        return _render_diag_mirror(kind)
    raise ValueError(f"Unknown figure kind: {kind}")


def _emit_tables(
    prop_data: dict[str, Any],
    bench_data: dict[str, Any],
    quant_data: dict[str, Any],
    ll_data: dict[str, Any],
) -> None:
    """Write deterministic canonical Markdown and LaTeX (booktabs) tables."""
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    md_parts = ["# REV8 Paper Canonical Verified Tables\n"]
    tex_parts = ["% Auto-generated canonical verified tables for IEEEtran REV8 manuscript.\n"]

    # Table 1: Propulsion Empirical & UIUC Cross-Validation @ 11 m/s (2.2 kg)
    md_parts.append("## Table I: 10-Inch Propeller & 2212-Class Motor Empirical Comparison (REV8 2.2 kg @ 11 m/s)\n")
    md_parts.append("| Prop / Model | Source | Peak Eta | Static CT0 | 11 m/s RPM | Elec Power (W) | 3S 5Ah Endur. (min) | Max 3S Climb (m/s) |")
    md_parts.append("|---|---|---:|---:|---:|---:|---:|---:|")
    tex_parts.append(
        r"""\begin{table*}[t]
\centering
\caption{Empirical 10-Inch Propeller Matching on REV8 ($2.2$\,kg) at Nominal Cruise ($11.0$\,m/s, $200$\,m MSL)}
\label{tab:propulsion_match}
\begin{tabular}{@{}llcccccc@{}}
\toprule
Propeller Designation & Source & Peak $\eta$ & Static $C_{T0}$ & Cruise RPM & Elec.\ Power (W) & 3S 5\,Ah End.\ (min) & 3S Climb Cap (m/s) \\
\midrule"""
    )
    uiuc = prop_data["uiuc_propellers"]
    for pid, nice in [
        ("model_apc_10x45mr", "APC 10x4.5MR (Sim Ref)"),
        ("apce_10x5", "APC 10x5E (Thin Elec)"),
        ("apcsf_10x4.7", "APC 10x4.7SF (Slow Flyer)"),
        ("ancf_10x5", "Aeronaut CAM 10x5 (Fold)"),
        ("apcsp_10x5", "APC 10x5 Sport"),
        ("mas_10x5", "Master Airscrew 10x5"),
        ("gwssf_10x4.7", "GWS 10x4.7SF"),
    ]:
        m = next((x for x in prop_data["prop_airframe_matching"] if x["prop_id"] == pid and x["airframe_id"] == "rev8_22"), None)
        if not m:
            continue
        c11 = m["cruise_11_mps"]
        if pid == "model_apc_10x45mr":
            src = "APC 7000 RPM Sim"
            peak_eta = max(ct * j / cp if cp > 1e-6 else 0.0 for j, ct, cp in zip(prop_data["model_reference_apc_10x45mr"]["advance_ratio"], prop_data["model_reference_apc_10x45mr"]["ct"], prop_data["model_reference_apc_10x45mr"]["cp"]))
            ct0 = prop_data["model_reference_apc_10x45mr"]["ct"][0]
        else:
            u = uiuc[pid]
            src = f"UIUC ({u['rep_wind_rpm']} RPM)"
            peak_eta = u["eta_max"]
            ct0 = u["ct0"]
        md_parts.append(
            f"| {nice} | {src} | {peak_eta:.3f} | {ct0:.4f} | {c11['rpm']:.0f} | {c11['p_elec_total_w']:.1f} | {c11['endurance_min_5ah']:.1f} | {c11['max_climb_3s_mps']:+.2f} |"
        )
        nice_tex = nice.replace("&", "\\&")
        tex_parts.append(
            f"{nice_tex} & {src} & {peak_eta:.3f} & {ct0:.4f} & {c11['rpm']:.0f} & {c11['p_elec_total_w']:.1f} & {c11['endurance_min_5ah']:.1f} & {c11['max_climb_3s_mps']:+.2f} \\\\"
        )
    tex_parts.append(r"""\bottomrule
\end{tabular}
\end{table*}
""")

    # Table 2: Closed-Loop Controller Stress Comparison (PPO vs PID+L1 vs PID+L1_diff)
    md_parts.append("\n## Table II: Closed-Loop Benchmark Comparison Across Missions & Stress Suites (REV8)\n")
    md_parts.append("| Suite | Controller | N | Surv. | Comp. | CT RMS (m) | Alt RMS (m) | IAS RMS (m/s) | Roll RMSE (deg) |")
    md_parts.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    tex_parts.append(
        r"""\begin{table*}[t]
\centering
\caption{Closed-Loop Stress-Test Benchmarks on REV8 ($2.2$\,kg Nominal Plus Off-Nominal Mass, Gust, and OEI Faults)}
\label{tab:benchmarks}
\begin{tabular}{@{}llccccccc@{}}
\toprule
Suite / Condition & Controller & $N$ & Surv. & Comp. & CT RMS (m) & Alt RMS (m) & IAS RMS (m/s) & Roll RMSE ($^\circ$) \\
\midrule"""
    )
    sums = bench_data["summaries"]
    suite_rows = [
        ("S8\\_long (15--30 km)", "s8_long_by_controller"),
        ("S7\\_waypoints (2--14 km)", "s7_waypoints_by_controller"),
        ("45$^\\circ$--60$^\\circ$ Capture Offset", "capture_offset_45_60"),
        ("Vertical Step Targets (180--220 m)", "vertical_step_targets"),
        ("S4A Ramps ($\\pm 20$--$60$ m)", "vertical_ramps_s4a"),
    ]
    for s_lbl, skey in suite_rows:
        for row in sums[skey]:
            c_lbl = row["controller"].replace("_", "\\_")
            s_md = s_lbl.replace("$^\\circ$", " deg").replace("\\_", "_").replace("$\\pm ", "+/-").replace("$", "")
            md_parts.append(
                f"| {s_md} | {row['controller']} | {row['n']} | {row['survival_rate']*100:.1f}% | {row['completion_rate']*100:.1f}% | {row['ct_rms_m']:.2f} | {row['alt_rms_m']:.2f} | {row['ias_rms_mps']:.3f} | {row['roll_rmse_deg']:.2f} |"
            )
            tex_parts.append(
                f"{s_lbl} & \\texttt{{{c_lbl}}} & {row['n']} & {row['survival_rate']*100:.1f}\\% & {row['completion_rate']*100:.1f}\\% & {row['ct_rms_m']:.2f} & {row['alt_rms_m']:.2f} & {row['ias_rms_mps']:.3f} & {row['roll_rmse_deg']:.2f} \\\\"
            )
        tex_parts.append(r"\midrule")

    for row in sums["mass_generalization"]:
        c_lbl = row["controller"].replace("_", "\\_")
        af_lbl = row["airframe"].replace("_", "\\_")
        md_parts.append(
            f"| Mass Gen. ({row['airframe']}) | {row['controller']} | {row['n']} | {row['survival_rate']*100:.1f}% | {row['completion_rate']*100:.1f}% | {row['ct_rms_m']:.2f} | {row['alt_rms_m']:.2f} | {row['ias_rms_mps']:.3f} | {row['roll_rmse_deg']:.2f} |"
        )
        tex_parts.append(
            f"Mass Gen.\\ (\\texttt{{{af_lbl}}}) & \\texttt{{{c_lbl}}} & {row['n']} & {row['survival_rate']*100:.1f}\\% & {row['completion_rate']*100:.1f}\\% & {row['ct_rms_m']:.2f} & {row['alt_rms_m']:.2f} & {row['ias_rms_mps']:.3f} & {row['roll_rmse_deg']:.2f} \\\\"
        )
    tex_parts.append(r"\midrule")

    for row in sums["gust_stress"]:
        c_lbl = row["controller"].replace("_", "\\_")
        g_lbl = row["gust_level"].replace("_", "\\_")
        md_parts.append(
            f"| Gust ({row['gust_level']}) | {row['controller']} | {row['n']} | {row['survival_rate']*100:.1f}% | {row['completion_rate']*100:.1f}% | {row['ct_rms_m']:.2f} | {row['alt_rms_m']:.2f} | {row['ias_rms_mps']:.3f} | {row['roll_rmse_deg']:.2f} |"
        )
        tex_parts.append(
            f"Gust (\\texttt{{{g_lbl}}}) & \\texttt{{{c_lbl}}} & {row['n']} & {row['survival_rate']*100:.1f}\\% & {row['completion_rate']*100:.1f}\\% & {row['ct_rms_m']:.2f} & {row['alt_rms_m']:.2f} & {row['ias_rms_mps']:.3f} & {row['roll_rmse_deg']:.2f} \\\\"
        )
    tex_parts.append(r"\midrule")

    for row in sums["oei_fault"]:
        c_lbl = row["controller"].replace("_", "\\_")
        f_lbl = row["fault_mode"].replace("_", "\\_")
        md_parts.append(
            f"| OEI ({row['fault_mode']}) | {row['controller']} | {row['n']} | {row['survival_rate']*100:.1f}% | {row['completion_rate']*100:.1f}% | {row['ct_rms_m']:.2f} | {row['alt_rms_m']:.2f} | {row['ias_rms_mps']:.3f} | {row['roll_rmse_deg']:.2f} |"
        )
        tex_parts.append(
            f"OEI (\\texttt{{{f_lbl}}}) & \\texttt{{{c_lbl}}} & {row['n']} & {row['survival_rate']*100:.1f}\\% & {row['completion_rate']*100:.1f}\\% & {row['ct_rms_m']:.2f} & {row['alt_rms_m']:.2f} & {row['ias_rms_mps']:.3f} & {row['roll_rmse_deg']:.2f} \\\\"
        )
    tex_parts.append(r"""\bottomrule
\end{tabular}
\end{table*}
""")

    # Table 3: Quantization & Pitot Sensor Table (S7 route completion reported strictly over wp-active S7 episodes)
    md_parts.append("\n## Table III: 44x5 Edge Quantization Parity & Pitot/GNSS Sensor Ablation\n")
    md_parts.append("| Variant / Profile | Bytes / Noise | N (S7+S4A) | Surv. | S7 WP Comp. | CT RMS (m) | Alt RMS (m) | IAS RMS (m/s) | Max / Slew |")
    md_parts.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    tex_parts.append(
        r"""\begin{table}[t]
\centering
\caption{Edge Quantization ($44\times 5$, $7{,}365$ Params) and Pitot/GNSS Ablation}
\label{tab:quant_sensor}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{@{}lcccccc@{}}
\toprule
Profile & Info & S7 Comp. & CT (m) & Alt (m) & IAS (m/s) & Open Max / Slew \\
\midrule"""
    )
    ol = quant_data["open_loop_export"]["variants"]
    q_eps = quant_data["quant_closed_loop_episodes"]
    for row in quant_data["quant_closed_loop_summary"]:
        p = row["precision"]
        s7_comp = float(np.mean([e["route_completed"] for e in q_eps if e["precision"] == p and e["stage_id"] == "S7_waypoints"]))
        info_s = "FP32" if p == "float32" else f"{ol[p]['espdl_bytes']/1024:.1f} KB"
        mx_s = "0.0000" if p == "float32" else f"{ol[p]['max_abs_err']:.4f}"
        md_parts.append(
            f"| Quant {p.upper()} | {info_s} | {row['n']} | {row['survival_rate']*100:.1f}% | {s7_comp*100:.1f}% | {row['ct_rms_m']:.2f} | {row['alt_rms_m']:.2f} | {row['ias_rms_mps']:.3f} | max {mx_s} |"
        )
        tex_parts.append(
            f"Quant {p.upper()} & {info_s} & {s7_comp*100:.0f}\\% & {row['ct_rms_m']:.2f} & {row['alt_rms_m']:.2f} & {row['ias_rms_mps']:.3f} & {mx_s} \\\\"
        )
    tex_parts.append(r"\midrule")
    s_eps = quant_data["sensor_ablation_episodes"]
    for row in quant_data["sensor_ablation_summary"]:
        sn = row["sensor_profile"].replace("_", "\\_")
        s7_comp = float(np.mean([e["route_completed"] for e in s_eps if e["sensor_profile"] == row["sensor_profile"] and e["stage_id"] == "S7_waypoints"]))
        md_parts.append(
            f"| {row['sensor_profile']} | {row['pitot_noise_pa']:.2f} Pa | {row['n']} | {row['survival_rate']*100:.1f}% | {s7_comp*100:.1f}% | {row['ct_rms_m']:.2f} | {row['alt_rms_m']:.2f} | {row['ias_rms_mps']:.3f} | slew {row['act_slew_rms']:.4f} |"
        )
        tex_parts.append(
            f"\\texttt{{{sn}}} & {row['pitot_noise_pa']:.2f}\\,Pa & {s7_comp*100:.0f}\\% & {row['ct_rms_m']:.2f} & {row['alt_rms_m']:.2f} & {row['ias_rms_mps']:.3f} & {row['act_slew_rms']:.4f} \\\\"
        )
    tex_parts.append(r"""\bottomrule
\end{tabular}}
\end{table}
""")

    # Table 4: Launch & Landing Feasibility Summary
    md_parts.append("\n## Table IV: Standalone T1 Hand-Launch & L1 Prop-Off Belly Landing Envelopes\n")
    md_parts.append("| Config | T/W0 | Stall Vs (m/s) | Safe Launch Rate (0.35s) | Min Safe v0 @ 10deg (m/s) | Mean Belly Sink (m/s) | Mean Total Rollout (m) |")
    md_parts.append("|---|---:|---:|---:|---:|---:|---:|")
    tex_parts.append(
        r"""\begin{table}[t]
\centering
\caption{Standalone Hand-Launch ($T_1$) and Belly Self-Landing ($L_1$) Feasibility}
\label{tab:launch_land}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{@{}lcccccc@{}}
\toprule
Airframe / Setup & $(T/W)_0$ & $V_s$ (m/s) & Safe $T_1$ & Min $v_0$ ($10^\circ$) & $\overline{|\dot{h}_{\text{td}}|}$ & $\overline{x}_{\text{tot}}$ (m) \\
\midrule"""
    )
    cs = ll_data["config_summary"]
    for cid in ("rev8_20", "rev8_22", "rev8_24", "rev8_sunnysky_3s", "rev7_pusher_3s"):
        lt = [r for r in ll_data["hand_launch_trials"] if r["config_id"] == cid and abs(r["arm_delay_s"] - 0.35) < 1e-6]
        srate = np.mean([r["success"] for r in lt]) if lt else 0.0
        ok10 = sorted(r["v0_mps"] for r in lt if r["gamma0_deg"] == 10.0 and r["success"])
        min_v0 = f"{ok10[0]:.1f}" if ok10 else "None"
        bl = [r for r in ll_data["belly_landing_trials"] if r["config_id"] == cid and r["touchdown_sink_mps"] is not None]
        msink = f"{np.mean([r['touchdown_sink_mps'] for r in bl]):.3f}" if bl else "--"
        mtot = f"{np.mean([r['total_landing_dist_m'] for r in bl]):.1f}" if bl else "--"
        c_lbl = cid.replace("_", "\\_")
        md_parts.append(
            f"| {cid} | {cs[cid]['static_tw']:.3f} | {cs[cid]['stall_speed_1g_mps']:.2f} | {srate*100:.1f}% | {min_v0} | {msink} | {mtot} |"
        )
        tex_parts.append(
            f"\\texttt{{{c_lbl}}} & {cs[cid]['static_tw']:.3f} & {cs[cid]['stall_speed_1g_mps']:.2f} & {srate*100:.1f}\\% & {min_v0} & {msink} & {mtot} \\\\"
        )
    tex_parts.append(r"""\bottomrule
\end{tabular}}
\end{table}
""")

    (TABLE_DIR / "rev8_paper_tables.md").write_text("\n".join(md_parts) + "\n", encoding="utf-8")
    (TABLE_DIR / "rev8_paper_tables.tex").write_text("\n".join(tex_parts) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()

    prop_data = json.loads((BENCH_DIR / "propulsion_empirical.json").read_text(encoding="utf-8"))
    bench_data = json.loads((BENCH_DIR / "benchmarks.json").read_text(encoding="utf-8"))
    quant_data = json.loads((BENCH_DIR / "quant_and_sensors.json").read_text(encoding="utf-8"))
    ll_data = json.loads((BENCH_DIR / "launch_land.json").read_text(encoding="utf-8"))

    bench_val_only = {"validation_history_full": bench_data["validation_history_full"]}
    bench_fig4 = {
        "summaries": bench_data["summaries"],
        "traces": {k: v for k, v in bench_data["traces"].items() if k.startswith(("s8_long_families__", "vertical_step_targets__"))},
    }
    bench_fig5 = {
        "summaries": bench_data["summaries"],
        "traces": {k: v for k, v in bench_data["traces"].items() if k.startswith(("oei_fault__", "gust_stress__"))},
    }

    jobs: list[tuple[str, dict[str, Any]]] = [
        ("fig1", {"jsbsim_trims": prop_data["jsbsim_trims"]}),
        ("fig2", prop_data),
        ("fig3", bench_val_only),
        ("fig4", bench_fig4),
        ("fig5", bench_fig5),
        ("fig6", quant_data),
        ("fig7", ll_data),
        ("diag1_system_architecture", {}),
        ("diag2_airframe_mixers", {}),
        ("diag3_curriculum_lifecycle", {}),
        ("diag4_cad_to_avionics", {}),
    ]

    with PaperWorkerPool(args.workers) as pool:
        rendered = pool.run(jobs, _render_job_worker, sort_key=lambda r: r["stem"], label="render_rev8_figures")

    _emit_tables(prop_data, bench_data, quant_data, ll_data)
    print(f"Rendered {len(rendered)} figures/diagrams to {FIG_DIR} and tables to {TABLE_DIR}", flush=True)


if __name__ == "__main__":
    main()
