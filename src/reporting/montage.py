"""Offline 3D timelapse montage renderer comparing training progression snapshots."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", str((Path.cwd() / ".mplcache").resolve()))
import matplotlib
matplotlib.use("Agg")
from matplotlib.animation import FuncAnimation, PillowWriter
import matplotlib.pyplot as plt
import numpy as np


def _load_snapshots(snapshot_files: list[str | Path]) -> list[dict[str, Any]]:
    loaded = []
    for p in snapshot_files:
        data = json.loads(Path(p).read_text(encoding="utf-8"))
        if data.get("trajectory", {}).get("points"):
            loaded.append(data)
    return loaded


def render_training_montage(
    snapshot_files: list[str | Path],
    out_gif_path: str | Path,
    out_storyboard_path: str | Path | None = None,
    max_snapshots: int = 4,
    fps: int = 12,
    title: str = "Fixed-Wing Neural Autopilot — Training Progression Montage",
) -> dict[str, Any]:
    """Render an offline YouTube-style 3D trajectory timelapse GIF and storyboard PNG.

    Takes decoupled saved trajectory snapshots from training checkpoints (never runs
    inside the batch RL simulation loop).
    """
    snaps = _load_snapshots(snapshot_files)
    if not snaps:
        raise ValueError("No valid trajectory snapshots provided for montage rendering")

    # Select evenly spaced milestones including first and last
    if len(snaps) > max_snapshots:
        indices = np.linspace(0, len(snaps) - 1, max_snapshots, dtype=int)
        snaps = [snaps[i] for i in indices]

    out_gif = Path(out_gif_path)
    out_gif.parent.mkdir(parents=True, exist_ok=True)

    colors = ["#d62728", "#ff7f0e", "#1f77b4", "#2ca02c", "#9467bd"]

    # Extract arrays per snapshot
    series: list[dict[str, Any]] = []
    max_len = 0
    for idx, s in enumerate(snaps):
        pts = s["trajectory"]["points"]
        t = np.array([p["t"] for p in pts], dtype=np.float64)
        e = np.array([p["e"] for p in pts], dtype=np.float64)
        n = np.array([p["n"] for p in pts], dtype=np.float64)
        alt = np.array([p["alt_m"] for p in pts], dtype=np.float64)
        ct = np.array([p["ct_m"] for p in pts], dtype=np.float64)
        label = f"{s['label']} ({s['total_steps']:,} steps, {'OK' if s['trajectory']['survived'] else 'TERM'})"
        series.append(
            {
                "label": label,
                "t": t,
                "e": e,
                "n": n,
                "alt": alt,
                "ct": ct,
                "color": colors[idx % len(colors)],
            }
        )
        max_len = max(max_len, len(t))

    # Downsample animation frames cleanly to keep GIF crisp and fast
    frame_indices = np.linspace(1, max_len, min(60, max_len), dtype=int)

    fig = plt.figure(figsize=(12, 6), dpi=110)
    ax3d = fig.add_subplot(1, 2, 1, projection="3d")
    ax_err = fig.add_subplot(1, 2, 2)

    all_e = np.concatenate([s["e"] for s in series])
    all_n = np.concatenate([s["n"] for s in series])
    all_alt = np.concatenate([s["alt"] for s in series])
    all_t = np.concatenate([s["t"] for s in series])
    all_ct = np.concatenate([s["ct"] for s in series])

    e_pad = max(50.0, 0.1 * (all_e.max() - all_e.min()))
    n_pad = max(50.0, 0.1 * (all_n.max() - all_n.min()))
    a_pad = max(20.0, 0.1 * (all_alt.max() - all_alt.min()))

    ax3d.set_xlim(all_e.min() - e_pad, all_e.max() + e_pad)
    ax3d.set_ylim(all_n.min() - n_pad, all_n.max() + n_pad)
    ax3d.set_zlim(all_alt.min() - a_pad, all_alt.max() + a_pad)
    ax3d.set_xlabel("East (m)")
    ax3d.set_ylabel("North (m)")
    ax3d.set_zlabel("Altitude SL (m)")
    ax3d.set_title("3D Flight Path Across Checkpoints")

    ax_err.set_xlim(0.0, max(1.0, float(all_t.max())))
    ax_err.set_ylim(0.0, max(20.0, float(np.percentile(all_ct, 98)) * 1.15))
    ax_err.set_xlabel("Time (s)")
    ax_err.set_ylabel("Cross-Track Error (m)")
    ax_err.set_title("Path-Keeping Error vs Training Progress")
    ax_err.grid(True, alpha=0.3)

    lines_3d = []
    markers_3d = []
    lines_err = []
    for s in series:
        (l3d,) = ax3d.plot([], [], [], color=s["color"], linewidth=2.0, label=s["label"])
        (m3d,) = ax3d.plot([], [], [], marker="o", markersize=6, color=s["color"])
        (lerr,) = ax_err.plot([], [], color=s["color"], linewidth=2.0, label=s["label"])
        lines_3d.append(l3d)
        markers_3d.append(m3d)
        lines_err.append(lerr)

    ax_err.legend(loc="upper right", fontsize=8)
    fig.suptitle(title, fontsize=12, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])

    def _update(frame_pos: int):
        k = int(frame_indices[frame_pos])
        for i, s in enumerate(series):
            kk = min(k, len(s["t"]))
            lines_3d[i].set_data(s["e"][:kk], s["n"][:kk])
            lines_3d[i].set_3d_properties(s["alt"][:kk])
            if kk > 0:
                markers_3d[i].set_data([s["e"][kk - 1]], [s["n"][kk - 1]])
                markers_3d[i].set_3d_properties([s["alt"][kk - 1]])
            lines_err[i].set_data(s["t"][:kk], s["ct"][:kk])
        return [*lines_3d, *markers_3d, *lines_err]

    anim = FuncAnimation(fig, _update, frames=len(frame_indices), interval=int(1000 / fps), blit=False)
    anim.save(str(out_gif), writer=PillowWriter(fps=fps))

    if out_storyboard_path is not None:
        sb_path = Path(out_storyboard_path)
        sb_path.parent.mkdir(parents=True, exist_ok=True)
        _update(len(frame_indices) - 1)
        fig.savefig(str(sb_path), dpi=150)

    plt.close(fig)
    return {
        "gif_path": str(out_gif),
        "storyboard_path": str(out_storyboard_path) if out_storyboard_path else None,
        "num_snapshots": len(series),
        "num_frames": len(frame_indices),
    }
