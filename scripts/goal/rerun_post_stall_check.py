"""Phase 1 Post-Stall Rerun Verification (PID_L1 vs PPO_s81_latest on updated post-stall XML).

Per Phase 1 physics-correction rule: both classical and RL controllers are rerun
and min_tas, min_ias, min_airspeed_margin, max_alpha, and survival are recorded.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.paper._worker_pool import PaperWorkerPool, pin_single_thread_env

pin_single_thread_env()

from scripts.goal.run_phase1_audit import AuditSimTask, _run_sim_task


def main() -> None:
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
    tasks = []
    for term_on in (True, False):
        for gname, gp in (("sev_6p0", sev_6p0), ("multi_4p", multi_4p)):
            for j, fam in enumerate(("transit", "orbit")):
                seed = 18600 + j
                for ctrl in ("PID_L1", "PPO_s81_latest"):
                    tasks.append(
                        AuditSimTask(
                            category="post_stall_rerun",
                            controller=ctrl,
                            case_tag=gname,
                            family=fam,
                            seed=seed,
                            expected_s=180.0 if not term_on else 350.0,
                            terminate_on_envelope=term_on,
                            wind_profile=gp,
                        )
                    )
    with PaperWorkerPool() as pool:
        res = pool.run(
            tasks,
            _run_sim_task,
            sort_key=lambda r: (r["case_tag"], r["terminate_on_envelope"], r["controller"], r["family"]),
            label="phase1_post_stall_rerun",
        )
    out = _ROOT / "experiments" / "runs" / "rev8_goal_v2" / "phase1_post_stall_rerun.json"
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    for r in res:
        print(
            f"term={str(r['terminate_on_envelope']):5s} {r['case_tag']:8s} {r['family']:7s} "
            f"{r['controller']:14s} surv={str(r['survived']):5s} minTAS={r['min_tas_mps']:.3f} "
            f"minIAS={r['min_ias_mps']:.3f} margin={r['min_airspeed_margin_200m_mps']:+.3f} "
            f"maxAlpha={r['max_alpha_deg']:.2f} viol={r['first_violation']}"
        )


if __name__ == "__main__":
    main()
