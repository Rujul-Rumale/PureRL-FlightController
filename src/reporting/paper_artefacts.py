"""Generate publication-ready figures and Markdown/LaTeX tables strictly from experiment JSONs."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", str((Path.cwd() / ".mplcache").resolve()))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


STAGES_ORDER = [
    "S1_attitude",
    "S2a_straight_calm",
    "S2b_straight_wind",
    "S3_level_flight",
    "S4_combined_refs",
    "S5_coordinated_turns",
    "S6_geometric_paths",
    "S7_waypoints",
]

SHORT_STAGE = {
    "S1_attitude": "S1 Att",
    "S2a_straight_calm": "S2a Calm",
    "S2b_straight_wind": "S2b Wind",
    "S3_level_flight": "S3 Lvl",
    "S4_combined_refs": "S4 Comb",
    "S5_coordinated_turns": "S5 Turn",
    "S6_geometric_paths": "S6 Path",
    "S7_waypoints": "S7 Wpt",
}


def generate_curriculum_learning_figure(
    curriculum_manifests: list[dict[str, Any]],
    direct_manifest: dict[str, Any] | None,
    out_fig: str | Path,
) -> Path:
    """Plot validation survival and tracking metrics vs. env steps across curriculum seeds."""
    out_p = Path(out_fig)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=160)
    ax_surv, ax_ct = axes

    for m in curriculum_manifests:
        seed = m["seed"]
        steps = [row["total_steps"] / 1e3 for row in m["history"]]
        surv = [row["survival_rate"] * 100.0 for row in m["history"]]
        ct = [row["mean_ct_rms_m"] for row in m["history"]]
        ax_surv.plot(steps, surv, marker="o", markersize=3, linewidth=1.6, label=f"Curriculum seed {seed}")
        ax_ct.plot(steps, ct, marker="o", markersize=3, linewidth=1.6, label=f"Curriculum seed {seed}")

    if direct_manifest and direct_manifest.get("history"):
        steps_d = [row["total_steps"] / 1e3 for row in direct_manifest["history"]]
        surv_d = [row["probes"]["S2b_straight_wind"]["survival_rate"] * 100.0 for row in direct_manifest["history"]]
        ct_d = [row["probes"]["S2b_straight_wind"]["mean_ct_rms_m"] for row in direct_manifest["history"]]
        ax_surv.plot(steps_d, surv_d, "--", color="black", linewidth=1.8, label="Direct-mix S2b probe")
        ax_ct.plot(steps_d, ct_d, "--", color="black", linewidth=1.8, label="Direct-mix S2b probe")

    ax_surv.set_title("Curriculum Phase Validation Survival")
    ax_surv.set_xlabel("Total Environment Steps (k)")
    ax_surv.set_ylabel("Survival Rate (%)")
    ax_surv.set_ylim(-5, 105)
    ax_surv.grid(True, alpha=0.3)
    ax_surv.legend(fontsize=8)

    ax_ct.set_title("Active-Stage Cross-Track RMS Error")
    ax_ct.set_xlabel("Total Environment Steps (k)")
    ax_ct.set_ylabel("Mean Cross-Track RMS (m)")
    ax_ct.grid(True, alpha=0.3)
    ax_ct.legend(fontsize=8)

    plt.tight_layout()
    out_p.unlink(missing_ok=True)
    fig.savefig(str(out_p))
    plt.close(fig)
    return out_p


def generate_frozen_comparison_figure(
    frozen_eval: dict[str, Any],
    out_fig: str | Path,
) -> Path:
    """Plot PID vs multi-seed PPO vs direct-mix across S1-S7 on frozen test seeds."""
    out_p = Path(out_fig)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    ctrls = frozen_eval["controllers"]
    stages = [s for s in STAGES_ORDER if s in frozen_eval["stages"]]
    x = np.arange(len(stages))
    labels = [SHORT_STAGE[s] for s in stages]

    curr_names = [k for k in ctrls if k.startswith("ppo_curriculum")]
    dir_names = [k for k in ctrls if k.startswith("ppo_direct")]

    fig, axes = plt.subplots(2, 1, figsize=(11, 7.5), dpi=160, sharex=True)

    # Panel 1: Survival rate (%)
    pid_surv = [ctrls["pid_c172p_v1"]["stages"][s]["survival_rate"] * 100.0 for s in stages]
    axes[0].plot(x, pid_surv, "s-", color="#2ca02c", linewidth=2.2, label="PID Baseline (pid_c172p_v1)")

    if curr_names:
        curr_surv_mat = np.array([[ctrls[c]["stages"][s]["survival_rate"] * 100.0 for s in stages] for c in curr_names])
        mean_s = curr_surv_mat.mean(axis=0)
        std_s = curr_surv_mat.std(axis=0)
        axes[0].plot(x, mean_s, "o-", color="#1f77b4", linewidth=2.2, label=f"PPO Curriculum (mean ± std, n={len(curr_names)})")
        axes[0].fill_between(x, np.clip(mean_s - std_s, 0, 100), np.clip(mean_s + std_s, 0, 100), color="#1f77b4", alpha=0.2)

    for dn in dir_names:
        d_surv = [ctrls[dn]["stages"][s]["survival_rate"] * 100.0 for s in stages]
        axes[0].plot(x, d_surv, "^--", color="#d62728", linewidth=1.8, label=f"Ablation ({dn})")

    axes[0].set_ylabel("Survival Rate (%)")
    axes[0].set_ylim(-5, 108)
    axes[0].set_title("Frozen Held-Out Robustness Across Curriculum Stages (Seeds 2001–2008)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    # Panel 2: Mean Cross-Track RMS on tracking stages (log/linear clean comparison)
    pid_ct = [ctrls["pid_c172p_v1"]["stages"][s]["mean_ct_rms_m"] for s in stages]
    axes[1].plot(x, pid_ct, "s-", color="#2ca02c", linewidth=2.2, label="PID Baseline")

    if curr_names:
        curr_ct_mat = np.array([[ctrls[c]["stages"][s]["mean_ct_rms_m"] for s in stages] for c in curr_names])
        mean_c = curr_ct_mat.mean(axis=0)
        std_c = curr_ct_mat.std(axis=0)
        axes[1].plot(x, mean_c, "o-", color="#1f77b4", linewidth=2.2, label="PPO Curriculum")
        axes[1].fill_between(x, np.maximum(0.0, mean_c - std_c), mean_c + std_c, color="#1f77b4", alpha=0.2)

    for dn in dir_names:
        d_ct = [ctrls[dn]["stages"][s]["mean_ct_rms_m"] for s in stages]
        axes[1].plot(x, d_ct, "^--", color="#d62728", linewidth=1.8, label=f"Ablation ({dn})")

    axes[1].set_ylabel("Cross-Track RMS (m)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    out_p.unlink(missing_ok=True)
    fig.savefig(str(out_p))
    plt.close(fig)
    return out_p


def generate_quantization_figure(
    export_report: dict[str, Any],
    closed_loop_eval: dict[str, Any],
    out_fig: str | Path,
) -> Path:
    """Plot Float32 vs INT16 vs INT8 closed-loop survival and return parity."""
    out_p = Path(out_fig)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    ctrls = closed_loop_eval["controllers"]
    variants = [k for k in ("pid_c172p_v1", "ppo_float32", "ppo_int16_espdl", "ppo_int8_espdl") if k in ctrls]
    stages = [s for s in STAGES_ORDER if s in closed_loop_eval["stages"]]
    x = np.arange(len(stages))
    width = 0.2

    fig, ax = plt.subplots(figsize=(11, 4.8), dpi=160)
    colors = {"pid_c172p_v1": "#2ca02c", "ppo_float32": "#1f77b4", "ppo_int16_espdl": "#ff7f0e", "ppo_int8_espdl": "#9467bd"}
    for idx, v in enumerate(variants):
        surv = [ctrls[v]["stages"][s]["survival_rate"] * 100.0 for s in stages]
        ax.bar(x + (idx - (len(variants) - 1) / 2.0) * width, surv, width=width, color=colors.get(v), label=v)

    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_STAGE[s] for s in stages])
    ax.set_ylabel("Closed-Loop Survival Rate (%)")
    ax.set_ylim(0, 110)
    i8_err = export_report["variants"]["int8"]["rmse"]
    i16_err = export_report["variants"]["int16"]["rmse"]
    ax.set_title(
        f"Closed-Loop Quantization Parity on Frozen Suite (INT16 RMSE={i16_err:.5f}, INT8 RMSE={i8_err:.5f})"
    )
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    plt.tight_layout()
    out_p.unlink(missing_ok=True)
    fig.savefig(str(out_p))
    plt.close(fig)
    return out_p


def generate_markdown_tables(
    frozen_eval: dict[str, Any],
    quant_closed_loop: dict[str, Any],
    export_report: dict[str, Any],
    cosim_report: dict[str, Any] | None,
    out_md_path: str | Path,
) -> Path:
    """Write reproducible Markdown tables summarizing all frozen evaluations from raw JSONs."""
    out_p = Path(out_md_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = [
        "# Generated Results Tables",
        "",
        "All numbers below are parsed directly from committed JSON experiment outputs.",
        "",
        "## Table 1: Aggregate Frozen Held-Out Test Performance (Seeds 2001–2008)",
        "",
        "| Controller | Kind | Mean Survival | Mean Return | Mean Track-Stage CT RMS (m) |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for name, cdata in frozen_eval["controllers"].items():
        agg = cdata["aggregate"]
        lines.append(
            f"| `{name}` | `{cdata['kind']}` | {agg['mean_survival_rate']*100:.1f}% | "
            f"{agg['mean_return_across_stages']:.1f} | {agg['mean_ct_rms_m_across_track_stages']:.1f} |"
        )

    lines.extend([
        "",
        "## Table 2: Per-Stage Comparison (PID vs. Best Curriculum Seed vs. Quantized INT8/INT16)",
        "",
        "| Stage | PID Surv | PID CT (m) | PPO-F32 Surv | PPO-F32 CT (m) | INT16 Surv | INT16 CT (m) | INT8 Surv | INT8 CT (m) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    qctrls = quant_closed_loop["controllers"]
    for st in STAGES_ORDER:
        if st not in quant_closed_loop["stages"]:
            continue
        p = qctrls["pid_c172p_v1"]["stages"][st]
        f32 = qctrls["ppo_float32"]["stages"][st]
        i16 = qctrls["ppo_int16_espdl"]["stages"][st]
        i8 = qctrls["ppo_int8_espdl"]["stages"][st]
        lines.append(
            f"| `{st}` | {p['survival_rate']*100:.0f}% | {p['mean_ct_rms_m']:.1f} | "
            f"{f32['survival_rate']*100:.0f}% | {f32['mean_ct_rms_m']:.1f} | "
            f"{i16['survival_rate']*100:.0f}% | {i16['mean_ct_rms_m']:.1f} | "
            f"{i8['survival_rate']*100:.0f}% | {i8['mean_ct_rms_m']:.1f} |"
        )

    lines.extend([
        "",
        "## Table 3: ESP-DL Quantization Tensor Parity & Artifact Sizes",
        "",
        "| Variant | Target | Param Count | `.espdl` Size (bytes) | Test Vectors | Max Abs Err | Mean Abs Err | RMSE |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for k, v in export_report["variants"].items():
        lines.append(
            f"| `{k}` | `{v['target']}` | {v['param_count']} | {v['espdl_bytes']} | "
            f"{v['num_test_vectors']} | {v['max_abs_err']:.5f} | {v['mean_abs_err']:.5f} | {v['rmse']:.5f} |"
        )

    if cosim_report is not None:
        lines.extend([
            "",
            "## Table 4: Host SIL UDP Co-Simulation Telemetry (Process-Boundary Runtime)",
            "",
            f"- Quantized INT8 host-process packets served: `{cosim_report['total_packets']}`",
            f"- Failsafe/fallback triggers: `{cosim_report['fallback_steps']}`",
            f"- Inference latency (p50 / p95): `{cosim_report['infer_us_p50']:.1f} us` / `{cosim_report['infer_us_p95']:.1f} us`",
            f"- End-to-end UDP round-trip latency (p50 / p95 / max): `{cosim_report['rtt_us_p50']:.1f} us` / `{cosim_report['rtt_us_p95']:.1f} us` / `{cosim_report['rtt_us_max']:.1f} us`",
        ])

    out_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_p
