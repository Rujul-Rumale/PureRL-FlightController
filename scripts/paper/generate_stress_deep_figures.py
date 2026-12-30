"""Render comprehensive multi-channel gust/crosswind (fig5), symmetric OEI (fig8),
and mass/capture generalization (fig9) figures from benchmarks.json and stress_traces_full.json.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from scripts.paper._worker_pool import REPO_ROOT, pin_single_thread_env

pin_single_thread_env()

OUT_DIR = REPO_ROOT / "reports" / "figures" / "rev8_paper"
BENCH_JSON = REPO_ROOT / "experiments" / "runs" / "rev8_paper_benchmarks" / "benchmarks.json"
STRESS_JSON = REPO_ROOT / "experiments" / "runs" / "rev8_paper_benchmarks" / "stress_traces_full.json"

PALETTE = {
    "blue": "#0072B2",
    "cyan": "#56B4E9",
    "green": "#009E73",
    "orange": "#E69F00",
    "red": "#D55E00",
    "purple": "#CC79A7",
    "gold": "#F0E442",
    "gray": "#595959",
    "black": "#1A1A1A",
}


def _configure_mpl():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 8.5,
            "axes.titlesize": 9.3,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.2,
            "legend.fontsize": 6.8,
            "xtick.labelsize": 7.4,
            "ytick.labelsize": 7.4,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "lines.linewidth": 1.5,
            "savefig.dpi": 300,
        }
    )
    return plt


def _save(fig, plt, stem: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        p = OUT_DIR / f"{stem}.{ext}"
        fig.savefig(p, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Saved {stem}.{{png,pdf}}", flush=True)


def _shade_pulses(ax, pulses: list[tuple[float, float]], label: str | None = None) -> None:
    for i, (t0, t1) in enumerate(pulses):
        ax.axvspan(t0, t1, color=PALETTE["orange"], alpha=0.14, label=(label if i == 0 else None))


def render_fig5_gust_crosswind(stress: dict[str, Any]) -> None:
    plt = _configure_mpl()
    traces = stress["traces"]
    sums = stress["summaries"]

    def get_tr(case_tag: str, fam: str, ctrl: str, suite: str = "gust_sev6_all_ctrl"):
        return next((v for k, v in traces.items() if v["meta"]["suite"] == suite and v["meta"]["case_tag"] == case_tag and v["meta"]["family"] == fam and v["meta"]["controller"] == ctrl), None)

    fig, axs = plt.subplots(3, 2, figsize=(11.4, 9.6), constrained_layout=True)
    pulses = [(25.0, 30.0), (75.0, 80.0)]

    # (a) Exact 1-cosine gust waveform (sev_6p0_orbit)
    ax = axs[0, 0]
    ref_tr = get_tr("sev_6p0", "orbit", "PID_L1")
    if ref_tr:
        pts = [p for p in ref_tr["points"] if p["t"] <= 115.0]
        t = [p["t"] for p in pts]
        ax.plot(t, [p["w_e"] for p in pts], color=PALETTE["blue"], label="East wind w_E (m/s)")
        ax.plot(t, [p["w_n"] for p in pts], color=PALETTE["green"], ls="--", label="North wind w_N (m/s)")
        ax.plot(t, [p["w_d"] for p in pts], color=PALETTE["red"], ls="-.", label="Vertical w_D (+down, m/s)")
    _shade_pulses(ax, pulses, "1-cos gust window")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Wind Velocity (m/s)")
    ax.set_title("(a) Injected sev_6p0 Wind Profile (3 m/s Steady + Two 6 m/s Gusts)")
    ax.legend(loc="best", frameon=True, framealpha=0.92)

    # (b) Failing sev_6p0_orbit IAS response vs 8.0 m/s min_tas boundary
    ax = axs[0, 1]
    ctrl_styles = [
        ("PPO_s81_latest", "PPO 3.10M", PALETTE["blue"], "-"),
        ("PPO_s81_best", "PPO 2.90M", PALETTE["cyan"], "-."),
        ("PID_L1", "PID+L1", PALETTE["red"], "--"),
        ("PID_L1_diff", "PID+L1+Diff", PALETTE["green"], ":"),
    ]
    for ctrl, lbl, col, ls in ctrl_styles:
        tr = get_tr("sev_6p0", "orbit", ctrl)
        if tr:
            pts = [p for p in tr["points"] if p["t"] <= 115.0]
            ax.plot([p["t"] for p in pts], [p["ias_mps"] for p in pts], color=col, ls=ls, lw=1.6, label=lbl)
            if not tr["meta"]["survived"]:
                last = pts[-1]
                ax.scatter([last["t"]], [last["ias_mps"]], color="crimson", marker="X", s=65, zorder=6, label=f"{lbl} fail ({tr['meta']['violations'][0]})")
    ax.axhline(8.0, color="black", ls=":", lw=1.2, label="min_tas limit (8.0 m/s)")
    _shade_pulses(ax, pulses)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Indicated Airspeed (m/s)")
    ax.set_title("(b) sev_6p0 Orbit: Airspeed & Low-Speed Envelope Breach")
    ax.legend(loc="lower left", fontsize=6.4, frameon=True, framealpha=0.92)

    # (c) Altitude deviation (sev_6p0_orbit)
    ax = axs[1, 0]
    for ctrl, lbl, col, ls in ctrl_styles:
        tr = get_tr("sev_6p0", "orbit", ctrl)
        if tr:
            pts = [p for p in tr["points"] if p["t"] <= 115.0]
            ax.plot([p["t"] for p in pts], [p["alt_err_m"] for p in pts], color=col, ls=ls, lw=1.55, label=lbl)
    _shade_pulses(ax, pulses)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Altitude Deviation (m)")
    ax.set_title("(c) sev_6p0 Orbit: Altitude Error During Updraft & Downdraft")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)

    # (d) Cross-track error (sev_6p0_orbit)
    ax = axs[1, 1]
    for ctrl, lbl, col, ls in ctrl_styles:
        tr = get_tr("sev_6p0", "orbit", ctrl)
        if tr:
            pts = [p for p in tr["points"] if p["t"] <= 115.0]
            ax.plot([p["t"] for p in pts], [p["ct_m"] for p in pts], color=col, ls=ls, lw=1.55, label=lbl)
    _shade_pulses(ax, pulses)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Cross-Track Error (m)")
    ax.set_title("(d) sev_6p0 Orbit: Lateral Cross-Track Excursion")
    ax.legend(loc="best", frameon=True, framealpha=0.92)

    # (e) Bank angle & throttle response on sev_6p0_orbit (PPO 3.10M vs PID+L1)
    ax = axs[2, 0]
    ax2 = ax.twinx()
    for ctrl, lbl, col, ls in [("PPO_s81_latest", "PPO 3.10M", PALETTE["blue"], "-"), ("PID_L1", "PID+L1", PALETTE["red"], "--")]:
        tr = get_tr("sev_6p0", "orbit", ctrl)
        if tr:
            pts = [p for p in tr["points"] if p["t"] <= 115.0]
            t = [p["t"] for p in pts]
            ax.plot(t, [p["pitch_deg"] for p in pts], color=col, ls=ls, lw=1.5, label=f"{lbl} Pitch (deg)")
            ax2.plot(t, [100.0 * p["throttle"] for p in pts], color=col, ls=":", lw=1.35, alpha=0.85, label=f"{lbl} Throttle (%)")
    _shade_pulses(ax, pulses)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Pitch Angle (deg)")
    ax2.set_ylabel("Normalized Throttle (%)", color=PALETTE["gray"])
    ax2.spines["top"].set_visible(False)
    ax.set_title("(e) sev_6p0 Orbit: Pitch & Throttle Recovery Actions")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=6.3, ncol=2, frameon=True, framealpha=0.92)

    # (f) Steady Crosswind Sweep (0 -> 6.0 m/s East) CT RMS
    ax = axs[2, 1]
    cw_rows = sums["crosswind_sweep"]
    speeds = [0.0, 1.5, 3.0, 4.5, 6.0]
    tags = [f"cw_{s:.1f}mps" for s in speeds]
    for ctrl, lbl, col, mk in [
        ("PPO_s81_latest", "PPO 3.10M", PALETTE["blue"], "o"),
        ("PPO_s81_best", "PPO 2.90M", PALETTE["cyan"], "s"),
        ("PID_L1", "PID+L1", PALETTE["red"], "^"),
        ("PID_L1_diff", "PID+L1+Diff", PALETTE["green"], "D"),
    ]:
        ys = [next(r["ct_rms_m"] for r in cw_rows if r["controller"] == ctrl and r["case_tag"] == tg) for tg in tags]
        ax.plot(speeds, ys, color=col, marker=mk, markersize=4.5, lw=1.6, label=lbl)
    ax.axvline(1.5, color="black", ls=":", lw=1.0, label="Max training steady wind (1.5 m/s)")
    ax.set_xlabel("Steady East Crosswind Speed (m/s)")
    ax.set_ylabel("Mean Cross-Track RMS (m)")
    ax.set_title("(f) Steady Crosswind Generalization Sweep (Transit + Orbit)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)

    fig.suptitle("Multi-Channel Discrete 1-Cosine Gust Dynamics & Steady Crosswind Generalization (REV8 2.2 kg)")
    _save(fig, plt, "fig5_rev8_gust_and_crosswind")


def render_fig8_oei_symmetric(stress: dict[str, Any]) -> None:
    plt = _configure_mpl()
    traces = stress["traces"]

    def get_oei(case_tag: str, fam: str, ctrl: str):
        return next((v for k, v in traces.items() if v["meta"]["suite"] == "oei_symmetric" and v["meta"]["case_tag"] == case_tag and v["meta"]["family"] == fam and v["meta"]["controller"] == ctrl), None)

    fig, axs = plt.subplots(3, 2, figsize=(11.4, 9.6), constrained_layout=True)

    # (a) Symmetric Left vs Right 15s Transient on Transit
    ax = axs[0, 0]
    for side, col, ls_p, ls_d in [("left", PALETTE["blue"], "-", "--"), ("right", PALETTE["red"], "-", "--")]:
        tr_p = get_oei(f"{side}_transient_15s", "transit", "PPO_s81_latest")
        tr_c = get_oei(f"{side}_transient_15s", "transit", "PID_L1")
        if tr_p:
            pts = [p for p in tr_p["points"] if 25.0 <= p["t"] <= 110.0]
            ax.plot([p["t"] for p in pts], [p["ct_m"] for p in pts], color=col, ls=ls_p, lw=1.6, label=f"PPO {side.title()} 15s")
        if tr_c:
            pts = [p for p in tr_c["points"] if 25.0 <= p["t"] <= 110.0]
            ax.plot([p["t"] for p in pts], [p["ct_m"] for p in pts], color=col, ls=ls_d, lw=1.4, label=f"PID+L1 {side.title()} 15s")
    ax.axvspan(40.0, 55.0, color=PALETTE["red"], alpha=0.12, label="Engine off (40–55 s)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Cross-Track Error (m)")
    ax.set_title("(a) Transient 15 s OEI (Transit): Symmetric Left vs. Right Recovery")
    ax.legend(loc="best", fontsize=6.4, ncol=2, frameon=True, framealpha=0.92)

    # (b) Persistent Left vs Right OEI on Transit
    ax = axs[0, 1]
    for side, col in [("left", PALETTE["blue"]), ("right", PALETTE["red"])]:
        tr_p = get_oei(f"{side}_persistent", "transit", "PPO_s81_latest")
        tr_c = get_oei(f"{side}_persistent", "transit", "PID_L1")
        if tr_p:
            pts = [p for p in tr_p["points"] if 25.0 <= p["t"] <= 160.0]
            ax.plot([p["t"] for p in pts], [p["ct_m"] for p in pts], color=col, ls="-", lw=1.6, label=f"PPO {side.title()} Pers.")
        if tr_c:
            pts = [p for p in tr_c["points"] if 25.0 <= p["t"] <= 160.0]
            ax.plot([p["t"] for p in pts], [p["ct_m"] for p in pts], color=col, ls="--", lw=1.4, label=f"PID+L1 {side.title()} Pers.")
    ax.axvline(40.0, color="black", ls=":", lw=1.2, label="Fault onset (t=40 s)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Cross-Track Error (m)")
    ax.set_title("(b) Persistent OEI (Transit): Steady Crabbing vs. Drift")
    ax.legend(loc="best", fontsize=6.4, ncol=2, frameon=True, framealpha=0.92)

    # (c) Persistent Left vs Right OEI on Orbit: Cross-Track Error (PPO 100m breach)
    ax = axs[1, 0]
    for side, ctrl, lbl, col, ls in [
        ("left", "PPO_s81_latest", "PPO Left Pers. (CT fail)", PALETTE["blue"], "-"),
        ("left", "PID_L1", "PID+L1 Left Pers. (OK)", PALETTE["cyan"], "--"),
        ("right", "PPO_s81_latest", "PPO Right Pers.", PALETTE["red"], "-"),
        ("right", "PID_L1", "PID+L1 Right Pers.", PALETTE["orange"], "--"),
    ]:
        tr = get_oei(f"{side}_persistent", "orbit", ctrl)
        if tr:
            pts = [p for p in tr["points"] if 25.0 <= p["t"] <= 265.0]
            ax.plot([p["t"] for p in pts], [p["ct_m"] for p in pts], color=col, ls=ls, lw=1.55, label=lbl)
            if not tr["meta"]["survived"] and "max_cross_track" in tr["meta"]["violations"]:
                ax.scatter([pts[-1]["t"]], [pts[-1]["ct_m"]], color="crimson", marker="X", s=65, zorder=6)
    ax.axvline(40.0, color="black", ls=":", lw=1.2)
    ax.axhline(-100.0, color="black", ls="-.", lw=1.0, alpha=0.6, label="±100 m CT limit")
    ax.axhline(100.0, color="black", ls="-.", lw=1.0, alpha=0.6)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Cross-Track Error (m)")
    ax.set_title("(c) Persistent OEI (Orbit): Lateral Divergence & Left-Out Breach")
    ax.legend(loc="lower left", fontsize=6.2, frameon=True, framealpha=0.92)

    # (d) Persistent Left vs Right OEI on Orbit: Altitude Deviation (Right-Out Energy Loss)
    ax = axs[1, 1]
    for side, ctrl, lbl, col, ls in [
        ("left", "PPO_s81_latest", "PPO Left Pers.", PALETTE["blue"], "-"),
        ("left", "PID_L1", "PID+L1 Left Pers. (OK)", PALETTE["cyan"], "--"),
        ("right", "PPO_s81_latest", "PPO Right Pers. (Alt fail)", PALETTE["red"], "-"),
        ("right", "PID_L1", "PID+L1 Right Pers. (Alt fail)", PALETTE["orange"], "--"),
    ]:
        tr = get_oei(f"{side}_persistent", "orbit", ctrl)
        if tr:
            pts = [p for p in tr["points"] if 25.0 <= p["t"] <= 265.0]
            ax.plot([p["t"] for p in pts], [p["alt_err_m"] for p in pts], color=col, ls=ls, lw=1.55, label=lbl)
            if not tr["meta"]["survived"] and "max_alt_deviation" in tr["meta"]["violations"]:
                ax.scatter([pts[-1]["t"]], [pts[-1]["alt_err_m"]], color="crimson", marker="X", s=65, zorder=6)
    ax.axvline(40.0, color="black", ls=":", lw=1.2)
    ax.axhline(-30.0, color="black", ls="-.", lw=1.0, alpha=0.6, label="-30 m Alt limit")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Altitude Deviation (m)")
    ax.set_title("(d) Persistent OEI (Orbit): Right-Out Single-Engine Energy Deficit")
    ax.legend(loc="lower left", fontsize=6.2, frameon=True, framealpha=0.92)

    # (e) Sideslip Angle & Airspeed asymmetry under Orbit Persistent OEI (PID+L1 & PPO)
    ax = axs[2, 0]
    ax2 = ax.twinx()
    for side, col in [("left", PALETTE["blue"]), ("right", PALETTE["red"])]:
        tr = get_oei(f"{side}_persistent", "orbit", "PID_L1")
        if tr:
            pts = [p for p in tr["points"] if 25.0 <= p["t"] <= 265.0]
            t = [p["t"] for p in pts]
            ax.plot(t, [p["beta_deg"] for p in pts], color=col, ls="-", lw=1.5, label=f"PID {side.title()} beta (deg)")
            ax2.plot(t, [p["ias_mps"] for p in pts], color=col, ls="--", lw=1.3, alpha=0.85, label=f"PID {side.title()} IAS (m/s)")
    ax.axvline(40.0, color="black", ls=":", lw=1.2)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Sideslip Angle β (deg)")
    ax.set_ylim(-19.5, 22.5)
    ax2.set_ylabel("Indicated Airspeed (m/s)", color=PALETTE["gray"])
    ax2.spines["top"].set_visible(False)
    ax.set_title("(e) Orbit Persistent OEI: Sideslip Drag & Airspeed Decay (PID+L1)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper center", fontsize=6.2, ncol=2, frameon=True, framealpha=0.95)

    # (f) V-Tail Deflections & Surviving Motor Command (PPO vs PID+L1 on Right Persistent Orbit)
    ax = axs[2, 1]
    tr_pp = get_oei("right_persistent", "orbit", "PPO_s81_latest")
    tr_pd = get_oei("right_persistent", "orbit", "PID_L1")
    if tr_pp:
        pts = [p for p in tr_pp["points"] if 25.0 <= p["t"] <= 175.0]
        t = [p["t"] for p in pts]
        ax.plot(t, [p["tail_r_deg"] for p in pts], color=PALETTE["blue"], lw=1.5, label="PPO Tail-R (deg)")
        ax.plot(t, [p["tail_l_deg"] for p in pts], color=PALETTE["cyan"], ls="--", lw=1.4, label="PPO Tail-L (deg)")
        ax.plot(t, [20.0 * p["left_motor"] for p in pts], color=PALETTE["purple"], lw=1.3, label="20× PPO Left Motor")
    if tr_pd:
        pts = [p for p in tr_pd["points"] if 25.0 <= p["t"] <= 175.0]
        t = [p["t"] for p in pts]
        ax.plot(t, [p["tail_r_deg"] for p in pts], color=PALETTE["red"], ls=":", lw=1.6, label="PID Tail-R (deg)")
    ax.axvline(40.0, color="black", ls=":", lw=1.2, label="Right engine out (t=40 s)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Deflection (deg) / Scaled Motor")
    ax.set_title("(f) Right-Persistent Orbit: V-Tail Saturation & Surviving Engine Load")
    ax.legend(loc="best", fontsize=6.2, frameon=True, framealpha=0.92)

    fig.suptitle("Symmetric Left vs. Right One-Engine-Inoperative (OEI) Fault Dynamics (REV8 2.2 kg)")
    _save(fig, plt, "fig8_rev8_oei_symmetric")


def render_fig9_mass_capture(bench: dict[str, Any]) -> None:
    plt = _configure_mpl()
    sums = bench["summaries"]

    fig, axs = plt.subplots(1, 2, figsize=(10.2, 3.8), constrained_layout=True)

    # (a) Mass generalization CT RMS & Alt RMS
    ax = axs[0]
    afs = ["rev8_20", "rev8_22", "rev8_24"]
    x = np.arange(len(afs))
    w = 0.25
    ppo_ct = [next(r["ct_rms_m"] for r in sums["mass_generalization"] if r["controller"] == "PPO_s81_latest" and r["airframe"] == a) for a in afs]
    pid_ct = [next(r["ct_rms_m"] for r in sums["mass_generalization"] if r["controller"] == "PID_L1" and r["airframe"] == a) for a in afs]
    ppo_alt = [next(r["alt_rms_m"] for r in sums["mass_generalization"] if r["controller"] == "PPO_s81_latest" and r["airframe"] == a) for a in afs]
    ax.bar(x - w, ppo_ct, width=w, color=PALETTE["blue"], edgecolor="black", lw=0.4, label="PPO 3.10M CT (m)")
    ax.bar(x, pid_ct, width=w, color=PALETTE["green"], edgecolor="black", lw=0.4, label="PID+L1 CT (m)")
    ax.bar(x + w, ppo_alt, width=w, color=PALETTE["orange"], edgecolor="black", lw=0.4, label="PPO 3.10M Alt (m)")
    ax.set_xticks(x)
    ax.set_xticklabels(["rev8_20\n(2.0 kg)", "rev8_22\n(2.2 kg, Nom.)", "rev8_24\n(2.4 kg, 87.5% Comp.)"])
    ax.set_ylabel("RMS Tracking Error (m)")
    ax.set_ylim(0.0, 7.4)
    ax.set_title("(a) Zero-Shot Payload Mass Generalization (8 Families)")
    ax.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.95)

    # (b) Capture offset 45-60 deg
    ax = axs[1]
    ctrls = ["PID_L1", "PPO_agile_faculty", "PPO_s81_latest"]
    labels = ["PID+L1", "PPO Agile\n(16k A1)", "PPO 3.10M\n(s81)"]
    xc = np.arange(len(ctrls))
    ct_c = [next(r["ct_rms_m"] for r in sums["capture_offset_45_60"] if r["controller"] == c) for c in ctrls]
    alt_c = [next(r["alt_rms_m"] for r in sums["capture_offset_45_60"] if r["controller"] == c) for c in ctrls]
    ax.bar(xc - 0.17, ct_c, width=0.34, color=PALETTE["blue"], edgecolor="black", lw=0.4, label="CT RMS (m)")
    ax.bar(xc + 0.17, alt_c, width=0.34, color=PALETTE["orange"], edgecolor="black", lw=0.4, label="Alt RMS (m)")
    ax.set_xticks(xc)
    ax.set_xticklabels(labels)
    ax.set_ylabel("RMS Tracking Error (m)")
    ax.set_ylim(0.0, 8.2)
    ax.set_title("(b) 45°–60° Heading & 25–30 m Offset Capture (100% Surv.)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.95)

    fig.suptitle("Zero-Shot Airframe Mass Generalization & Aggressive Initial Capture Recovery")
    _save(fig, plt, "fig9_rev8_mass_and_capture")


def main() -> None:
    bench = json.loads(BENCH_JSON.read_text(encoding="utf-8"))
    stress = json.loads(STRESS_JSON.read_text(encoding="utf-8"))
    render_fig5_gust_crosswind(stress)
    render_fig8_oei_symmetric(stress)
    render_fig9_mass_capture(bench)


if __name__ == "__main__":
    main()
