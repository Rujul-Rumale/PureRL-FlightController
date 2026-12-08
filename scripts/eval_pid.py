"""A-007: Evaluate frozen cascaded PID baseline across curriculum stages S1-S7."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", str((Path.cwd() / ".mplcache").resolve()))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.controllers import CascadedPIDController
from src.envs import FixedWingEnv

STAGES = [
    "S1_attitude",
    "S2a_straight_calm",
    "S2b_straight_wind",
    "S3_level_flight",
    "S4_combined_refs",
    "S5_coordinated_turns",
    "S6_geometric_paths",
    "S7_waypoints",
]


def _wrap_pi(angle_rad: float) -> float:
    return (angle_rad + math.pi) % (2.0 * math.pi) - math.pi


def evaluate_stage(
    stage_id: str,
    seeds: list[int],
    pid_cfg_path: Path = Path("configs/evaluation/pid_c172p.json"),
) -> dict:
    env = FixedWingEnv(stage_id=stage_id)
    pid = CascadedPIDController.from_config_file(pid_cfg_path)
    dt_s = 1.0 / 50.0

    ep_records = []
    sample_traj = None
    for idx, seed in enumerate(seeds):
        _, info = env.reset(seed=seed)
        pid.reset()
        roll_errs, pitch_errs, ct_errs, trk_errs, hdg_errs, alt_errs, ias_errs, betas = (
            [], [], [], [], [], [], [], []
        )
        traj_n, traj_e, traj_alt, traj_t = [], [], [], []
        total_reward = 0.0
        terminated = False
        truncated = False
        violations: list[str] = []
        route_completed = False

        while not (terminated or truncated):
            action = pid.compute_action(info["meas"], info["ref"], dt_s)
            _, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            st = info["sim_state"]
            ref = info["ref"]
            roll_errs.append(math.degrees(_wrap_pi(ref.roll_ref_rad - st.roll_rad)))
            pitch_errs.append(math.degrees(_wrap_pi(ref.pitch_ref_rad - st.pitch_rad)))
            ct_errs.append(abs(info["cross_track_err_m"]))
            trk_errs.append(math.degrees(abs(info["track_err_rad"])))
            hdg_errs.append(math.degrees(abs(info["heading_err_rad"])))
            alt_errs.append(abs(ref.alt_sl_ref_m - st.altitude_sl_m))
            ias_errs.append(abs(ref.ias_ref_mps - st.ias_mps))
            betas.append(math.degrees(abs(st.beta_rad)))
            traj_t.append(st.sim_time_s)
            traj_n.append(st.north_m)
            traj_e.append(st.east_m)
            traj_alt.append(st.altitude_sl_m)
            if info["envelope_violations"]:
                violations = list(info["envelope_violations"])
            route_completed = bool(info.get("route_completed", False))

        if idx == 0:
            sample_traj = {
                "t": traj_t, "n": traj_n, "e": traj_e, "alt": traj_alt,
                "ct": ct_errs, "trk": trk_errs,
            }

        ep_records.append({
            "seed": seed,
            "steps": len(traj_t),
            "return": float(total_reward),
            "survived": len(violations) == 0,
            "route_completed": route_completed,
            "violations": violations,
            "roll_rmse_deg": float(np.sqrt(np.mean(np.square(roll_errs)))),
            "pitch_rmse_deg": float(np.sqrt(np.mean(np.square(pitch_errs)))),
            "ct_rms_m": float(np.sqrt(np.mean(np.square(ct_errs)))),
            "ct_max_m": float(np.max(ct_errs)),
            "trk_rms_deg": float(np.sqrt(np.mean(np.square(trk_errs)))),
            "hdg_rms_deg": float(np.sqrt(np.mean(np.square(hdg_errs)))),
            "alt_rms_m": float(np.sqrt(np.mean(np.square(alt_errs)))),
            "ias_rms_mps": float(np.sqrt(np.mean(np.square(ias_errs)))),
            "beta_rms_deg": float(np.sqrt(np.mean(np.square(betas)))),
        })

    env.close()
    survival_rate = float(np.mean([1.0 if r["survived"] else 0.0 for r in ep_records]))
    return {
        "stage_id": stage_id,
        "num_episodes": len(ep_records),
        "survival_rate": survival_rate,
        "mean_return": float(np.mean([r["return"] for r in ep_records])),
        "mean_roll_rmse_deg": float(np.mean([r["roll_rmse_deg"] for r in ep_records])),
        "mean_pitch_rmse_deg": float(np.mean([r["pitch_rmse_deg"] for r in ep_records])),
        "mean_ct_rms_m": float(np.mean([r["ct_rms_m"] for r in ep_records])),
        "mean_trk_rms_deg": float(np.mean([r["trk_rms_deg"] for r in ep_records])),
        "mean_hdg_rms_deg": float(np.mean([r["hdg_rms_deg"] for r in ep_records])),
        "mean_alt_rms_m": float(np.mean([r["alt_rms_m"] for r in ep_records])),
        "mean_ias_rms_mps": float(np.mean([r["ias_rms_mps"] for r in ep_records])),
        "mean_beta_rms_deg": float(np.mean([r["beta_rms_deg"] for r in ep_records])),
        "episodes": ep_records,
        "sample_traj": sample_traj,
    }


def main() -> None:
    val_seeds = [1001, 1002, 1003, 1004, 1005]
    results = {}
    for st in STAGES:
        res = evaluate_stage(st, val_seeds)
        results[st] = {k: v for k, v in res.items() if k != "sample_traj"}
        print(
            f"{st:22s} | surv={res['survival_rate']*100:5.1f}% "
            f"ret={res['mean_return']:8.1f} | roll_rmse={res['mean_roll_rmse_deg']:5.2f}deg "
            f"pitch_rmse={res['mean_pitch_rmse_deg']:5.2f}deg | ct_rms={res['mean_ct_rms_m']:6.2f}m "
            f"trk_rms={res['mean_trk_rms_deg']:5.2f}deg hdg_rms={res['mean_hdg_rms_deg']:5.2f}deg "
            f"alt_rms={res['mean_alt_rms_m']:5.2f}m ias_rms={res['mean_ias_rms_mps']:4.2f}m/s"
        )

        if st == "S2b_straight_wind" and res["sample_traj"]:
            tr = res["sample_traj"]
            fig, axes = plt.subplots(1, 2, figsize=(10, 4))
            axes[0].plot(tr["e"], tr["n"])
            axes[0].set_title("PID S2b Steady-Wind Ground Track (Seed 1001)")
            axes[0].set_xlabel("East (m)")
            axes[0].set_ylabel("North (m)")
            axes[0].axis("equal")
            axes[0].grid(True, alpha=0.3)

            axes[1].plot(tr["t"], tr["ct"], label="Cross-track |e_ct| (m)")
            axes[1].plot(tr["t"], tr["trk"], label="Track err |e_chi| (deg)")
            axes[1].set_title("PID S2b Tracking Error vs Time")
            axes[1].set_xlabel("Time (s)")
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)
            fig.tight_layout()
            out_fig = Path("reports/figures/pid_s2b_baseline.png").resolve()
            out_fig.parent.mkdir(parents=True, exist_ok=True)
            out_fig.unlink(missing_ok=True)
            fig.savefig(str(out_fig), dpi=150)
            plt.close(fig)

    commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    Path("experiments").mkdir(parents=True, exist_ok=True)
    manifest = {
        "experiment": "E1_pid_baseline",
        "git_commit": commit,
        "seeds": val_seeds,
        "controller": "pid_c172p_v1",
        "results": results,
    }
    Path("experiments/pid_baseline_val.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
