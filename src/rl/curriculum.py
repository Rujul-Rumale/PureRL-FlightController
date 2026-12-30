"""Curriculum gate evaluation, gust-gate enforcement, and explicit task mixing."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import time
from typing import Any, Callable

import numpy as np

from src.envs import FixedWingEnv


def _wrap_deg(angle_rad: float) -> float:
    return math.degrees((angle_rad + math.pi) % (2.0 * math.pi) - math.pi)


@dataclass(frozen=True)
class GateResult:
    stage_id: str
    passed: bool
    reasons: list[str]
    metrics: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class StageEvalMetrics:
    stage_id: str
    num_episodes: int
    survival_rate: float
    mean_return: float
    mean_roll_rmse_deg: float
    mean_pitch_rmse_deg: float
    mean_ct_rms_m: float
    mean_trk_rms_deg: float
    mean_hdg_rms_deg: float
    mean_alt_rms_m: float
    mean_ias_rms_mps: float
    mean_beta_rms_deg: float
    mean_ctrl_effort: float
    route_completion_rate: float
    episodes: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_stage_mix(
    active_stage: str,
    prior_stages: list[str],
    active_prob: float,
) -> dict[str, float]:
    """Build explicit task-mixing distribution preserving prior curriculum skills."""
    if not prior_stages:
        return {active_stage: 1.0}
    clamped = max(0.1, min(1.0, float(active_prob)))
    mix: dict[str, float] = {active_stage: clamped}
    rem = 1.0 - clamped
    if rem > 0.0:
        per_prior = rem / len(prior_stages)
        for st in prior_stages:
            mix[st] = per_prior
    return mix


def evaluate_policy_on_stage(
    env: FixedWingEnv,
    predict_fn: Callable[[np.ndarray], np.ndarray],
    stage_id: str,
    seeds: list[int],
    record_trajectory: bool = False,
    reset_options: dict | None = None,
    deadline_unix: float | None = None,
    trajectory_stride: int = 5,
) -> tuple[StageEvalMetrics, list[dict[str, Any]]]:
    """Run deterministic evaluation episodes on a single stage and compute decomposed metrics."""
    ep_rows: list[dict[str, Any]] = []
    trajectories: list[dict[str, Any]] = []

    for seed in seeds:
        obs, reset_info = env.reset(seed=int(seed), options={**(reset_options or {}), "stage_id": stage_id})
        ep_return = 0.0
        roll_sq: list[float] = []
        pitch_sq: list[float] = []
        ct_sq: list[float] = []
        trk_sq: list[float] = []
        hdg_sq: list[float] = []
        alt_sq: list[float] = []
        ias_sq: list[float] = []
        beta_sq: list[float] = []
        effort_vals: list[float] = []
        violations: list[str] = []
        route_completed = False
        steps = 0
        max_bank_deg = 0.0
        min_tas_mps = float(reset_info["sim_state"].tas_mps)
        stall_ref_mps = float(env._adapter._cfg.get("envelope_limits", {}).get("stall_speed_1g_mps", 8.456 if env._twin else 0.0))
        rates=[]
        saturation=0
        directions={"up":[],"down":[]}

        traj: list[dict[str, float]] = []
        plan = reset_info.get("plan")

        done = False
        while not done:
            if deadline_unix and steps % 50 == 0 and time.time() >= deadline_unix:
                raise TimeoutError("Evaluation stopped at training wall-clock deadline")
            action = predict_fn(obs)
            obs, reward, terminated, truncated, info = env.step(action)
            if "plan" in info:
                plan = info["plan"]
            ep_return += float(reward)
            steps += 1

            st = info["sim_state"]
            max_bank_deg = max(max_bank_deg, abs(math.degrees(st.roll_rad)))
            min_tas_mps = min(min_tas_mps, float(st.tas_mps))
            ref = info["ref"]
            nav=info.get("navigation",{})
            if "climb_ref_mps" in nav:
                rates.append((nav["climb_ref_mps"]-nav["climb_mps"])**2)
                saturation+=max(map(abs,nav["tail_deg"]))>=24.99
                if env._mission is not None:
                    slope=env._mission.legs[env._mission.index_at(env._truth_nav.s)].slope
                    if abs(slope)>1e-5:
                        directions["up" if slope>0 else "down"].append((ref.alt_sl_ref_m-st.altitude_sl_m)**2)
            roll_sq.append(_wrap_deg(ref.roll_ref_rad - st.roll_rad) ** 2)
            pitch_sq.append(_wrap_deg(ref.pitch_ref_rad - st.pitch_rad) ** 2)
            ct_sq.append(float(info["cross_track_err_m"]) ** 2)
            trk_sq.append(math.degrees(float(info["track_err_rad"])) ** 2)
            hdg_sq.append(math.degrees(float(info["heading_err_rad"])) ** 2)
            alt_sq.append((ref.alt_sl_ref_m - st.altitude_sl_m) ** 2)
            ias_sq.append((st.ias_mps - ref.ias_ref_mps) ** 2)
            beta_sq.append(math.degrees(st.beta_rad) ** 2)
            act_arr = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
            effort_vals.append(float(np.mean(act_arr[:3] ** 2)))

            if info["envelope_violations"]:
                violations.extend(info["envelope_violations"])
            if info.get("route_completed") and not info["envelope_violations"]:
                route_completed = True

            if record_trajectory and (steps % trajectory_stride == 0 or terminated or truncated):
                traj.append(
                    {
                        "t": float(st.sim_time_s),
                        "n": float(st.north_m),
                        "e": float(st.east_m),
                        "alt_m": float(st.altitude_sl_m),
                        "roll_deg": math.degrees(st.roll_rad),
                        "pitch_deg": math.degrees(st.pitch_rad),
                        "yaw_deg": math.degrees(st.yaw_rad),
                        "ias_mps": float(st.ias_mps),
                        "ct_m": float(info["cross_track_err_m"]),
                        **({"nav": info["navigation"], "reward_components": info["reward_components"]}
                           if "navigation" in info else {}),
                    }
                )
            done = bool(terminated or truncated)

        survived = len(violations) == 0
        ep_rows.append(
            {
                "seed": int(seed),
                "steps": steps,
                "return": float(ep_return),
                "survived": survived,
                "route_completed": route_completed,
                "timed_out": bool(truncated),
                "mission_family": info.get("mission_family"),
                "path_shape": info.get("path_shape"),
                "initial_track_error_deg": info.get("initial_track_error_deg"),
                "s6_tangent_aligned": info.get("s6_tangent_aligned"),
                "route_progress": info.get("route_progress"),
                "duration_s": float(st.sim_time_s),
                "max_bank_deg": max_bank_deg,
                "min_tas_mps": float(min_tas_mps),
                "min_airspeed_margin_mps": float(min_tas_mps - stall_ref_mps),
                "violations": sorted(set(violations)),
                "roll_rmse_deg": float(np.sqrt(np.mean(roll_sq))),
                "pitch_rmse_deg": float(np.sqrt(np.mean(pitch_sq))),
                "ct_rms_m": float(np.sqrt(np.mean(ct_sq))),
                "ct_max_m": float(np.sqrt(np.max(ct_sq))),
                "trk_rms_deg": float(np.sqrt(np.mean(trk_sq))),
                "hdg_rms_deg": float(np.sqrt(np.mean(hdg_sq))),
                "alt_rms_m": float(np.sqrt(np.mean(alt_sq))),
                **({"vs_rms_mps":float(np.sqrt(np.mean(rates))),"saturation":float(saturation/steps),
                    "destination_m":float(abs(st.altitude_sl_m-env._mission.end[1])) if env._mission else 0.,
                    **{d+"_alt_rms_m":float(np.sqrt(np.mean(values))) for d,values in directions.items() if values}}
                    if rates else {}),
                "ias_rms_mps": float(np.sqrt(np.mean(ias_sq))),
                "beta_rms_deg": float(np.sqrt(np.mean(beta_sq))),
                "ctrl_effort": float(np.mean(effort_vals)),
                **({"ct_p95_m": float(np.sqrt(np.percentile(ct_sq,95))),
                    "alt_p95_m": float(np.sqrt(np.percentile(alt_sq,95))),
                    "ias_p95_mps": float(np.sqrt(np.percentile(ias_sq,95))),
                    "route_length_m":info["route_length_m"]} if plan else {}),
            }
        )
        if record_trajectory:
            trajectories.append({"seed": int(seed), "survived": survived, "points": traj,
                                 **({"origin": reset_info["navigation_origin"]}
                                    if "navigation_origin" in reset_info else {}),
                                 **({"plan": plan} if plan else {})})

    n = len(ep_rows)
    metrics = StageEvalMetrics(
        stage_id=stage_id,
        num_episodes=n,
        survival_rate=float(sum(1 for e in ep_rows if e["survived"]) / max(1, n)),
        mean_return=float(np.mean([e["return"] for e in ep_rows])),
        mean_roll_rmse_deg=float(np.mean([e["roll_rmse_deg"] for e in ep_rows])),
        mean_pitch_rmse_deg=float(np.mean([e["pitch_rmse_deg"] for e in ep_rows])),
        mean_ct_rms_m=float(np.mean([e["ct_rms_m"] for e in ep_rows])),
        mean_trk_rms_deg=float(np.mean([e["trk_rms_deg"] for e in ep_rows])),
        mean_hdg_rms_deg=float(np.mean([e["hdg_rms_deg"] for e in ep_rows])),
        mean_alt_rms_m=float(np.mean([e["alt_rms_m"] for e in ep_rows])),
        mean_ias_rms_mps=float(np.mean([e["ias_rms_mps"] for e in ep_rows])),
        mean_beta_rms_deg=float(np.mean([e["beta_rms_deg"] for e in ep_rows])),
        mean_ctrl_effort=float(np.mean([e["ctrl_effort"] for e in ep_rows])),
        route_completion_rate=float(sum(1 for e in ep_rows if e["route_completed"]) / max(1, n)),
        episodes=ep_rows,
    )
    return metrics, trajectories


class CurriculumManager:
    """Enforces staged gate criteria including mandatory straight-track gust gates."""

    def __init__(self, phases: list[dict[str, Any]], gust_gate_stages: list[str]) -> None:
        self.phases = phases
        self.gust_gate_stages = list(gust_gate_stages)
        self.passed_stages: set[str] = set()

    def check_gate(self, stage_id: str, gate_cfg: dict[str, float], metrics: StageEvalMetrics) -> GateResult:
        reasons: list[str] = []
        if "min_route_completion_rate" in gate_cfg and metrics.route_completion_rate < gate_cfg["min_route_completion_rate"]:
            reasons.append(f"completion {metrics.route_completion_rate:.2f} < {gate_cfg['min_route_completion_rate']:.2f}")
        if "min_survival_rate" in gate_cfg and metrics.survival_rate < gate_cfg["min_survival_rate"]:
            reasons.append(f"survival {metrics.survival_rate:.2f} < {gate_cfg['min_survival_rate']:.2f}")
        if "max_roll_rmse_deg" in gate_cfg and metrics.mean_roll_rmse_deg > gate_cfg["max_roll_rmse_deg"]:
            reasons.append(f"roll_rmse {metrics.mean_roll_rmse_deg:.2f} > {gate_cfg['max_roll_rmse_deg']:.2f}")
        if "max_pitch_rmse_deg" in gate_cfg and metrics.mean_pitch_rmse_deg > gate_cfg["max_pitch_rmse_deg"]:
            reasons.append(f"pitch_rmse {metrics.mean_pitch_rmse_deg:.2f} > {gate_cfg['max_pitch_rmse_deg']:.2f}")
        if "max_ct_rms_m" in gate_cfg and metrics.mean_ct_rms_m > gate_cfg["max_ct_rms_m"]:
            reasons.append(f"ct_rms {metrics.mean_ct_rms_m:.2f} > {gate_cfg['max_ct_rms_m']:.2f}")
        if "max_trk_rms_deg" in gate_cfg and metrics.mean_trk_rms_deg > gate_cfg["max_trk_rms_deg"]:
            reasons.append(f"trk_rms {metrics.mean_trk_rms_deg:.2f} > {gate_cfg['max_trk_rms_deg']:.2f}")
        if "max_alt_rms_m" in gate_cfg and metrics.mean_alt_rms_m > gate_cfg["max_alt_rms_m"]:
            reasons.append(f"alt_rms {metrics.mean_alt_rms_m:.2f} > {gate_cfg['max_alt_rms_m']:.2f}")
        if "max_ias_rms_mps" in gate_cfg and metrics.mean_ias_rms_mps > gate_cfg["max_ias_rms_mps"]:
            reasons.append(f"ias_rms {metrics.mean_ias_rms_mps:.2f} > {gate_cfg['max_ias_rms_mps']:.2f}")
        if "min_airspeed_margin_mps" in gate_cfg:
            margins = [ep["min_airspeed_margin_mps"] for ep in metrics.episodes if "min_airspeed_margin_mps" in ep]
            min_m = min(margins) if margins else -999.0
            if min_m < float(gate_cfg["min_airspeed_margin_mps"]):
                reasons.append(f"min_airspeed_margin {min_m:.3f} < {gate_cfg['min_airspeed_margin_mps']:.3f}")

        for key in ("vs_rms_mps","saturation","destination_m","up_alt_rms_m","down_alt_rms_m"):
            limit=gate_cfg.get("max_"+key)
            if limit is None: continue
            vals=[ep[key] for ep in metrics.episodes if key in ep and (key!="destination_m" or ep["route_completed"])]
            if not vals or np.mean(vals)>limit:
                reasons.append(f"{key} exceeds {limit} or missing samples")
        passed = len(reasons) == 0
        if passed:
            self.passed_stages.add(stage_id)
        return GateResult(
            stage_id=stage_id,
            passed=passed,
            reasons=reasons,
            metrics={
                "survival_rate": metrics.survival_rate,
                "mean_return": metrics.mean_return,
                "mean_roll_rmse_deg": metrics.mean_roll_rmse_deg,
                "mean_pitch_rmse_deg": metrics.mean_pitch_rmse_deg,
                "mean_ct_rms_m": metrics.mean_ct_rms_m,
                "mean_trk_rms_deg": metrics.mean_trk_rms_deg,
                "mean_alt_rms_m": metrics.mean_alt_rms_m,
                "mean_ias_rms_mps": metrics.mean_ias_rms_mps,
            },
        )

    def gusts_unlocked(self) -> bool:
        """Gust stages remain locked until both calm and steady-wind straight-track gates pass."""
        return all(st in self.passed_stages for st in self.gust_gate_stages)

    def can_enter_phase(self, phase: dict[str, Any]) -> bool:
        if phase.get("requires_gust_gate", False):
            return self.gusts_unlocked()
        return True
