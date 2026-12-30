"""Stage 2 Rigorous RL Training, Single-Change vs. Cumulative Ablations, & 5-Seed Finalists.

Key design guarantees:
- Reference budget = 3,096,576 env steps (252 PPO updates @ 12 envs x 1024 steps = 12,288/upd).
- Checkpoints & 11-scenario held-out validation evals logged every 258,048 steps (21 updates).
- Stated plateau stop after >= 1,548,288 steps (126 updates) if over 3 consecutive checkpoints:
    |d_score| < max(1.0, 0.01*|mean|) AND |d_ct| < 0.15 m AND |d_margin| < 0.05 m/s.
- True single-change Table A isolated from common base S1_DR (+ S1_DR from S0_Base), kept
  strictly separate from cumulative Table B combinations.
- Memory anti-windup (S5_MemAW) tested before any rejection.
- Finalists trained 5 seeds each: F1 standalone fine-tuned, F2 standalone from-scratch curriculum,
  and F3 residual RL over L1_TECS (with std=0.30, action_net*0.25 exploration).
- Strictly isolated from frozen Stage 3 test suite; atomic per-run JSON persistence.
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.paper._worker_pool import PaperWorkerPool, boost_windows_worker, pin_single_thread_env

pin_single_thread_env()

import numpy as np  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize  # noqa: E402
import torch  # noqa: E402

from src.controllers.l1_tecs import ClassicalL1TECS, L1TECSConfig  # noqa: E402
from src.rl.goal_env_wrapper import REV8GoalWrapper, V_STALL_1G_200M_MPS  # noqa: E402
from src.rl.goal_trainer import (  # noqa: E402
    AsymmetricActorCriticPolicy,
    MirrorSymmetricPPO,
    extract_goal_actor,
    load_warmstart_weights,
)

CKPT_BASE = _ROOT / "experiments" / "runs" / "rev8_altitude_s81" / "checkpoints" / "rollout_0003096576.zip"
L1_TECS_CFG_PATH = _ROOT / "configs" / "evaluation" / "l1_tecs_tuned.json"
OUT_DIR = _ROOT / "experiments" / "runs" / "rev8_goal_v2" / "stage2_models"
OUT_JSON = _ROOT / "experiments" / "runs" / "rev8_goal_v2" / "stage2_ablations.json"

N_ENVS = 12
N_STEPS = 1024
STEPS_PER_UPDATE = N_ENVS * N_STEPS  # 12,288
UPDATES_PER_EVAL = 21
EVAL_CHUNK_STEPS = UPDATES_PER_EVAL * STEPS_PER_UPDATE  # 258,048 (12 chunks = 3,096,576)
MAX_BUDGET_STEPS = 12 * EVAL_CHUNK_STEPS  # 3,096,576 (252 updates)
PLATEAU_MIN_STEPS = 6 * EVAL_CHUNK_STEPS  # 1,548,288 (126 updates)
INIT_TRIM_BIAS = [0.0, -0.6444049283187911, 0.0, 0.6562375852251408, 0.0]

# Per-env local step thresholds for 12-env from-scratch curriculum (~3.10M global = ~258k/worker)
SCRATCH_SCHEDULE: tuple[tuple[int, str, bool], ...] = (
    (0, "S1_attitude", False),
    (15000, "S3_level_flight", False),
    (35000, "S5_coordinated_turns", False),
    (65000, "S7_waypoints", True),
)


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def _make_stage2_env_fn(spec: dict[str, Any], rank: int, base_seed: int):
    def _init():
        boost_windows_worker()
        os.environ["OMP_NUM_THREADS"] = "1"
        os.environ["MKL_NUM_THREADS"] = "1"
        torch.set_num_threads(1)
        l1_cfg = json.loads(L1_TECS_CFG_PATH.read_text(encoding="utf-8")) if L1_TECS_CFG_PATH.exists() else None
        use_dr = bool(spec.get("enable_dr", False))
        env = REV8GoalWrapper(
            aircraft_configs=(
                "configs/aircraft/rev8_20.json",
                "configs/aircraft/rev8_22.json",
                "configs/aircraft/rev8_24.json",
            )
            if (use_dr or spec.get("scratch_curriculum", False))
            else ("configs/aircraft/rev8_22.json",),
            stage_id="S7_waypoints",
            enable_dr=use_dr,
            enable_memory=bool(spec.get("enable_memory", False)),
            anti_windup=bool(spec.get("anti_windup", False)),
            enable_asym_critic=bool(spec.get("enable_asym_critic", False)),
            residual_alpha=float(spec.get("residual_alpha", 0.0)),
            residual_l1_tecs_cfg=l1_cfg,
            enable_airspeed_floor=bool(spec.get("enable_airspeed_floor", False)),
            stage_schedule=SCRATCH_SCHEDULE if spec.get("scratch_curriculum", False) else None,
        )
        env.reset(seed=base_seed + rank * 97)
        return env

    return _init


def _init_residual_weights(model: PPO, log_std_val: float = -1.2, weight_scale: float = 0.25) -> None:
    """Initialize residual actor zero-centered with sufficient std (exp(-1.2)=0.301) to explore."""
    with torch.no_grad():
        model.policy.action_net.weight.mul_(float(weight_scale))
        model.policy.action_net.bias.zero_()
        model.policy.log_std.fill_(float(log_std_val))


def _init_scratch_weights(model: PPO, log_std_val: float = -1.5) -> None:
    """Initialize scratch policy around REV8 cruise trim bias."""
    with torch.no_grad():
        model.policy.action_net.weight.mul_(0.1)
        bias = torch.as_tensor(INIT_TRIM_BIAS, dtype=model.policy.action_net.bias.dtype)
        model.policy.action_net.bias.copy_(bias)
        model.policy.log_std.fill_(float(log_std_val))


@dataclass(frozen=True)
class ValTask:
    tag: str
    zip_path: str
    spec: dict[str, Any]
    ctrl_kind: str  # ppo | l1_tecs | pid_l1
    val_case: str
    family: str
    ep_seed: int
    wind_profile: dict[str, Any] | None = None
    oei_fault: dict[str, Any] | None = None


def _build_val_suite(tag: str, zip_path: str, spec: dict[str, Any], ctrl_kind: str = "ppo") -> list[ValTask]:
    # Strictly held-out validation seeds 8101..8123 (never frozen test seeds 60000+)
    tasks: list[ValTask] = []
    gust_prof = {
        "steady_mps": 3.0,
        "steady_az_deg": 90.0,
        "pulses": [
            {"onset_s": 25.0, "duration_s": 5.0, "horiz_mps": 6.0, "az_deg": 90.0, "down_mps": -2.5},
            {"onset_s": 60.0, "duration_s": 4.5, "horiz_mps": 6.0, "az_deg": 225.0, "down_mps": 2.5},
        ],
    }
    cw_prof = {"steady_mps": 5.0, "steady_az_deg": 90.0, "pulses": []}
    for fam, s in (("transit", 8101), ("orbit", 8102), ("slalom", 8103)):
        tasks.append(ValTask(tag, zip_path, spec, ctrl_kind, "nominal", fam, s))
        tasks.append(ValTask(tag, zip_path, spec, ctrl_kind, "crosswind_5", fam, s + 10, wind_profile=cw_prof))
        tasks.append(ValTask(tag, zip_path, spec, ctrl_kind, "gust_6", fam, s + 20, wind_profile=gust_prof))
    for side, s in (("left", 8105), ("right", 8106)):
        tasks.append(
            ValTask(
                tag, zip_path, spec, ctrl_kind, f"oei_{side}", "transit", s,
                oei_fault={"side": side, "onset_s": 35.0, "clear_s": None, "health": 0.0},
            )
        )
    return tasks


def _eval_val_worker(task: ValTask) -> dict[str, Any]:
    l1_cfg = json.loads(L1_TECS_CFG_PATH.read_text(encoding="utf-8")) if L1_TECS_CFG_PATH.exists() else {}
    res_alpha = float(task.spec.get("residual_alpha", 0.0)) if task.ctrl_kind == "ppo" else 0.0
    env = REV8GoalWrapper(
        aircraft_configs=("configs/aircraft/rev8_22.json",),
        stage_id="S7_waypoints",
        enable_dr=False,
        enable_memory=bool(task.spec.get("enable_memory", False)),
        anti_windup=bool(task.spec.get("anti_windup", False)),
        enable_asym_critic=bool(task.spec.get("enable_asym_critic", False)),
        residual_alpha=res_alpha,
        residual_l1_tecs_cfg=l1_cfg,
        enable_airspeed_floor=False,
    )
    try:
        l1 = None
        pid = None
        actor = None
        if task.ctrl_kind == "l1_tecs":
            l1 = ClassicalL1TECS(L1TECSConfig(**l1_cfg))
        elif task.ctrl_kind == "pid_l1":
            from scripts.paper.pid_rev8 import REV8CascadedPID
            pid = REV8CascadedPID(use_differential_assist=False)
        else:
            model = PPO.load(task.zip_path, device="cpu")
            actor = extract_goal_actor(model)

        opts: dict[str, Any] = {"stage_id": "S7_waypoints", "mission": {"families": [task.family], "held_out": True}}
        if task.wind_profile is not None:
            opts["wind_field"] = task.wind_profile
        if task.oei_fault is not None:
            opts["oei_fault"] = task.oei_fault

        obs, info = env.reset(seed=task.ep_seed, options=opts)
        if l1 is not None:
            l1.reset(info)
        if pid is not None:
            pid.reset(info)

        ct_sq, alt_sq, ias_sq = [], [], []
        raw_slew_sq, exec_slew_sq = [], []
        scaled_res_abs = []
        prev_raw, prev_exec = None, None
        min_tas = float(info["sim_state"].tas_mps)
        viols: list[str] = []
        comp = False
        done = False

        while not done:
            in_vec = obs["obs"] if isinstance(obs, dict) else obs
            if l1 is not None:
                act = np.asarray(l1.compute_action_from_obs(env._last_base_obs, env._active_env._last_meas), dtype=np.float32)
            elif pid is not None:
                act = np.asarray(pid.compute_action_from_obs(env._last_base_obs, env._active_env._last_meas), dtype=np.float32)
            else:
                act = np.asarray(actor.predict_action(in_vec), dtype=np.float32)

            if res_alpha > 0.0:
                scaled_res_abs.append(float(np.mean(np.abs(res_alpha * act))))
            if prev_raw is not None:
                raw_slew_sq.append(float(np.mean(np.square(act - prev_raw))))
            prev_raw = act.copy()

            obs, _, term, trunc, info = env.step(act)
            exec_u = np.asarray(info["executed_action"], dtype=np.float32)
            if prev_exec is not None:
                exec_slew_sq.append(float(np.mean(np.square(exec_u - prev_exec))))
            prev_exec = exec_u.copy()

            st = info["sim_state"]
            ref = info["ref"]
            ct_sq.append(float(info["cross_track_err_m"]) ** 2)
            alt_sq.append((float(ref.alt_sl_ref_m - st.altitude_sl_m) if ref.alt_active else 0.0) ** 2)
            ias_sq.append(float(ref.ias_ref_mps - st.ias_mps) ** 2)
            min_tas = min(min_tas, float(st.tas_mps))
            if info["envelope_violations"]:
                viols = list(info["envelope_violations"])
            comp = bool(info.get("route_completed", False))
            done = bool(term or trunc)

        return {
            "tag": task.tag,
            "val_case": task.val_case,
            "family": task.family,
            "ep_seed": task.ep_seed,
            "survived": len(viols) == 0,
            "completed": bool(comp and len(viols) == 0),
            "ct_rms_m": float(np.sqrt(np.mean(ct_sq))),
            "alt_rms_m": float(np.sqrt(np.mean(alt_sq))),
            "ias_rms_mps": float(np.sqrt(np.mean(ias_sq))),
            "min_tas_mps": min_tas,
            "min_airspeed_margin_mps": float(min_tas - V_STALL_1G_200M_MPS),
            "raw_slew_rms": float(np.sqrt(np.mean(raw_slew_sq))) if raw_slew_sq else 0.0,
            "exec_slew_rms": float(np.sqrt(np.mean(exec_slew_sq))) if exec_slew_sq else 0.0,
            "mean_scaled_res": float(np.mean(scaled_res_abs)) if scaled_res_abs else 0.0,
        }
    finally:
        env.close()


def _summarize_val(rows: list[dict[str, Any]], step: int, updates: int, ckpt_path: str) -> dict[str, Any]:
    surv = float(np.mean([r["survived"] for r in rows]))
    comp = float(np.mean([r["completed"] for r in rows]))
    stall_free = float(np.mean([r["min_airspeed_margin_mps"] >= 0.0 for r in rows]))
    ct = float(np.mean([r["ct_rms_m"] for r in rows]))
    alt = float(np.mean([r["alt_rms_m"] for r in rows]))
    margin = float(np.min([r["min_airspeed_margin_mps"] for r in rows]))
    raw_slew = float(np.mean([r["raw_slew_rms"] for r in rows]))
    exec_slew = float(np.mean([r["exec_slew_rms"] for r in rows]))
    res_mag = float(np.mean([r["mean_scaled_res"] for r in rows]))
    score = 100.0 * (surv + comp) - ct - 3.0 * alt + 4.0 * min(margin, 0.5)
    oei_l = next(r for r in rows if r["val_case"] == "oei_left")
    oei_r = next(r for r in rows if r["val_case"] == "oei_right")
    return {
        "step": int(step),
        "updates": int(updates),
        "ckpt_path": str(ckpt_path),
        "survival_rate": round(surv, 4),
        "stall_free_rate": round(stall_free, 4),
        "completion_rate": round(comp, 4),
        "ct_rms_m": round(ct, 3),
        "alt_rms_m": round(alt, 3),
        "min_airspeed_margin_mps": round(margin, 3),
        "raw_slew_rms": round(raw_slew, 5),
        "exec_slew_rms": round(exec_slew, 5),
        "mean_scaled_res": round(res_mag, 5),
        "oei_left_ct_m": round(float(oei_l["ct_rms_m"]), 2),
        "oei_left_comp": bool(oei_l["completed"]),
        "oei_right_ct_m": round(float(oei_r["ct_rms_m"]), 2),
        "oei_right_comp": bool(oei_r["completed"]),
        "val_score": round(score, 3),
    }


def _evaluate_checkpoint_parallel(zip_path: str, spec: dict[str, Any], step: int, updates: int, ctrl_kind: str = "ppo") -> tuple[dict[str, Any], list[dict[str, Any]]]:
    tasks = _build_val_suite(f"{Path(zip_path).stem}_{step}", str(zip_path), spec, ctrl_kind=ctrl_kind)
    with PaperWorkerPool(max_workers=11) as pool:
        rows = pool.run(tasks, _eval_val_worker, sort_key=lambda r: (r["val_case"], r["family"], r["ep_seed"]), label=f"val@{step}")
    return _summarize_val(rows, step, updates, zip_path), rows


def _is_plateau(curve: list[dict[str, Any]]) -> bool:
    """True when >= PLATEAU_MIN_STEPS reached and last 3 eval points converged cleanly."""
    if len(curve) < 4 or curve[-1]["step"] < PLATEAU_MIN_STEPS:
        return False
    w = curve[-3:]
    scores = [p["val_score"] for p in w]
    cts = [p["ct_rms_m"] for p in w]
    margins = [p["min_airspeed_margin_mps"] for p in w]
    mean_abs = max(1.0, abs(float(np.mean(scores))))
    score_span = max(scores) - min(scores)
    ct_span = max(cts) - min(cts)
    mar_span = max(margins) - min(margins)
    return bool(score_span < max(1.0, 0.01 * mean_abs) and ct_span < 0.15 and mar_span < 0.05)


class _Stage2EvalCallback(BaseCallback):
    """Evaluates held-out validation suite at fixed intervals and stops early on plateau."""

    def __init__(self, *, name: str, seed: int, spec: dict[str, Any], run_dir: Path, max_steps: int) -> None:
        super().__init__(verbose=0)
        self.name = name
        self.seed = seed
        self.spec = spec
        self.run_dir = run_dir
        self.max_steps = max_steps
        self.next_eval_step = EVAL_CHUNK_STEPS
        self.curve: list[dict[str, Any]] = []
        self.best_pt: dict[str, Any] | None = None
        self.best_rows: list[dict[str, Any]] = []
        self.stopped_reason = "max_budget"

    def record_initial(self, model: PPO) -> None:
        ckpt0 = self.run_dir / "step_0000000.zip"
        model.save(str(ckpt0))
        pt0, rows0 = _evaluate_checkpoint_parallel(str(ckpt0), self.spec, 0, 0)
        self.curve.append(pt0)
        self.best_pt, self.best_rows = pt0, rows0
        print(
            f"  [{self.name} s{self.seed}] step=      0 (upd=  0) | surv={pt0['survival_rate']:.2f} "
            f"comp={pt0['completion_rate']:.2f} ct={pt0['ct_rms_m']:.2f} alt={pt0['alt_rms_m']:.2f} "
            f"mar={pt0['min_airspeed_margin_mps']:+.2f} score={pt0['val_score']:.1f}",
            flush=True,
        )

    def _on_step(self) -> bool:
        if self.num_timesteps < self.next_eval_step:
            return True
        steps_done = int(self.num_timesteps)
        updates_done = steps_done // STEPS_PER_UPDATE
        ckpt_p = self.run_dir / f"step_{steps_done:07d}.zip"
        self.model.save(str(ckpt_p))

        pt, rows = _evaluate_checkpoint_parallel(str(ckpt_p), self.spec, steps_done, updates_done)
        self.curve.append(pt)
        if self.best_pt is None or pt["val_score"] > self.best_pt["val_score"]:
            self.best_pt, self.best_rows = pt, rows

        print(
            f"  [{self.name} s{self.seed}] step={steps_done:7d} (upd={updates_done:3d}) | surv={pt['survival_rate']:.2f} "
            f"comp={pt['completion_rate']:.2f} ct={pt['ct_rms_m']:.2f} alt={pt['alt_rms_m']:.2f} "
            f"mar={pt['min_airspeed_margin_mps']:+.2f} res={pt['mean_scaled_res']:.4f} score={pt['val_score']:.1f}",
            flush=True,
        )
        self.next_eval_step += EVAL_CHUNK_STEPS
        if _is_plateau(self.curve):
            self.stopped_reason = "plateau"
            print(
                f"  [{self.name} s{self.seed}] -> Plateau criterion met at {steps_done} steps ({updates_done} updates).",
                flush=True,
            )
            return False
        return True


def train_to_plateau(name: str, spec: dict[str, Any], seed: int, max_steps: int = MAX_BUDGET_STEPS) -> dict[str, Any]:
    run_dir = OUT_DIR / f"{name}_s{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    meta_path = run_dir / "run_result.json"
    if meta_path.exists():
        print(f"[Stage2] Skipping cached completed run {name} seed={seed}", flush=True)
        return json.loads(meta_path.read_text(encoding="utf-8"))

    if spec.get("zero_steps"):
        pt, rows = _evaluate_checkpoint_parallel(str(CKPT_BASE), spec, step=0, updates=0)
        res = {
            "name": name,
            "seed": seed,
            "spec": spec,
            "total_steps": 0,
            "total_updates": 0,
            "stopped_reason": "reference_baseline",
            "train_s": 0.0,
            "fps": 0.0,
            "learning_curve": [pt],
            "best_checkpoint": pt,
            "last_val_rows": rows,
        }
        meta_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
        return res

    # Linear LR decay from 1e-4 to 2e-5 across full max_steps
    def _lr_sched(progress_rem: float) -> float:
        return 2e-5 + 8e-5 * float(progress_rem)

    vec = SubprocVecEnv([_make_stage2_env_fn(spec, r, seed) for r in range(N_ENVS)], start_method="spawn")
    vec_norm = VecNormalize(vec, norm_obs=False, norm_reward=True, clip_reward=10.0, gamma=0.9993)
    cb = _Stage2EvalCallback(name=name, seed=seed, spec=spec, run_dir=run_dir, max_steps=max_steps)
    t0 = time.perf_counter()

    try:
        policy_cls: Any = AsymmetricActorCriticPolicy if spec.get("enable_asym_critic") else "MlpPolicy"
        ppo_cls: Any = MirrorSymmetricPPO if float(spec.get("mirror_coef", 0.0)) > 0.0 else PPO
        kwargs: dict[str, Any] = dict(
            policy=policy_cls,
            env=vec_norm,
            learning_rate=_lr_sched,
            n_steps=N_STEPS,
            batch_size=512,
            n_epochs=6,
            gamma=0.9993,
            gae_lambda=0.995,
            clip_range=0.2,
            ent_coef=0.0002,
            max_grad_norm=0.5,
            seed=seed,
            device="cpu",
            verbose=0,
        )
        if not spec.get("enable_asym_critic"):
            kwargs["policy_kwargs"] = dict(net_arch=dict(pi=[64, 64], vf=[64, 64]), activation_fn=torch.nn.Tanh)
        if ppo_cls is MirrorSymmetricPPO:
            kwargs["mirror_coef"] = float(spec.get("mirror_coef", 0.25))

        model = ppo_cls(**kwargs)
        if float(spec.get("residual_alpha", 0.0)) > 0.0:
            _init_residual_weights(model, log_std_val=-1.2, weight_scale=0.25)
        elif spec.get("scratch_curriculum", False):
            _init_scratch_weights(model, log_std_val=-1.5)
        else:
            load_warmstart_weights(model, CKPT_BASE)

        print(f"\n[Stage2] START {name} (seed={seed}, max_steps={max_steps})", flush=True)
        cb.record_initial(model)
        model.learn(total_timesteps=max_steps, callback=cb, reset_num_timesteps=True)
        steps_done = int(model.num_timesteps)
        updates_done = steps_done // STEPS_PER_UPDATE
    finally:
        vec_norm.close()

    elapsed = time.perf_counter() - t0
    best_copy = run_dir / "best_model.zip"
    import shutil
    shutil.copy2(cb.best_pt["ckpt_path"], best_copy)
    best_pt_out = {**cb.best_pt, "ckpt_path": str(best_copy)}

    res = {
        "name": name,
        "seed": seed,
        "spec": spec,
        "total_steps": int(steps_done),
        "total_updates": int(updates_done),
        "n_envs": N_ENVS,
        "n_steps": N_STEPS,
        "stopped_reason": cb.stopped_reason,
        "train_s": round(elapsed, 2),
        "fps": round(steps_done / max(1e-6, elapsed), 1),
        "learning_curve": cb.curve,
        "best_checkpoint": best_pt_out,
        "last_checkpoint": cb.curve[-1],
        "best_val_rows": cb.best_rows,
    }
    meta_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def _save_payload(data: dict[str, Any]) -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(data, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("all", "screen", "finalists"), default="all")
    args = parser.parse_args()

    payload: dict[str, Any] = json.loads(OUT_JSON.read_text(encoding="utf-8")) if OUT_JSON.exists() else {}
    payload["git_commit"] = _git_commit()
    payload["budget"] = {
        "n_envs": N_ENVS,
        "n_steps": N_STEPS,
        "steps_per_update": STEPS_PER_UPDATE,
        "eval_interval_steps": EVAL_CHUNK_STEPS,
        "max_steps": MAX_BUDGET_STEPS,
        "plateau_min_steps": PLATEAU_MIN_STEPS,
    }

    # Classical baselines on identical 11-scenario validation suite
    if "classical_val" not in payload:
        pt_l1, _ = _evaluate_checkpoint_parallel("L1_TECS", {}, 0, 0, ctrl_kind="l1_tecs")
        pt_pid, _ = _evaluate_checkpoint_parallel("PID_L1", {}, 0, 0, ctrl_kind="pid_l1")
        payload["classical_val"] = {"L1_TECS": pt_l1, "PID_L1": pt_pid}
        _save_payload(payload)

    # Table A: True Single-Change Ablations from common base S1_DR (+ S1_DR from S0_Base)
    table_a_specs: list[tuple[str, dict[str, Any]]] = [
        ("S0_Base", {"zero_steps": True}),
        ("S1_DR", {"enable_dr": True}),
        ("S2_Airfloor", {"enable_dr": True, "enable_airspeed_floor": True}),
        ("S3_Mirror", {"enable_dr": True, "mirror_coef": 0.25}),
        ("S4_MemRaw", {"enable_dr": True, "enable_memory": True, "anti_windup": False}),
        ("S5_MemAW", {"enable_dr": True, "enable_memory": True, "anti_windup": True}),
        ("S6_AsymCritic", {"enable_dr": True, "enable_asym_critic": True}),
        ("S7_Res015", {"enable_dr": True, "residual_alpha": 0.15}),
        ("S8_Res030", {"enable_dr": True, "residual_alpha": 0.30}),
    ]
    # Table B: Cumulative Combinations
    table_b_specs: list[tuple[str, dict[str, Any]]] = [
        ("C1_DR_Floor_Mirror", {"enable_dr": True, "enable_airspeed_floor": True, "mirror_coef": 0.25}),
        ("C2_DR_Floor_MemAW_Mirror", {"enable_dr": True, "enable_airspeed_floor": True, "enable_memory": True, "anti_windup": True, "mirror_coef": 0.25}),
    ]

    if args.phase in ("all", "screen"):
        payload.setdefault("table_a_runs", {})
        for name, spec in table_a_specs:
            if name not in payload["table_a_runs"]:
                res = train_to_plateau(name, spec, seed=101, max_steps=MAX_BUDGET_STEPS)
                payload["table_a_runs"][name] = res
                _save_payload(payload)

        payload.setdefault("table_b_runs", {})
        for name, spec in table_b_specs:
            if name not in payload["table_b_runs"]:
                res = train_to_plateau(name, spec, seed=101, max_steps=MAX_BUDGET_STEPS)
                payload["table_b_runs"][name] = res
                _save_payload(payload)

    # Select finalists purely from Table A/B validation scores
    if args.phase in ("all", "finalists"):
        full_cands = [
            payload["table_a_runs"][k] for k in ("S1_DR", "S2_Airfloor", "S3_Mirror", "S4_MemRaw", "S5_MemAW", "S6_AsymCritic")
        ] + [payload["table_b_runs"][k] for k in ("C1_DR_Floor_Mirror", "C2_DR_Floor_MemAW_Mirror")]
        best_full = sorted(full_cands, key=lambda r: -r["best_checkpoint"]["val_score"])[0]
        res_cands = [payload["table_a_runs"][k] for k in ("S7_Res015", "S8_Res030")]
        best_res = sorted(res_cands, key=lambda r: -r["best_checkpoint"]["val_score"])[0]

        payload["selected_finalists"] = {
            "standalone_name": best_full["name"],
            "standalone_spec": best_full["spec"],
            "residual_name": best_res["name"],
            "residual_spec": best_res["spec"],
        }
        payload.setdefault("finalists", {"F1_Standalone_FT": {}, "F2_Standalone_Scratch": {}, "F3_Residual_5Seed": {}})
        _save_payload(payload)

        seeds = (101, 202, 303, 404, 505)
        # F1: Standalone Fine-Tuned (reuse seed 101 if already trained cleanly)
        for s in seeds:
            if str(s) not in payload["finalists"]["F1_Standalone_FT"]:
                if s == 101:
                    payload["finalists"]["F1_Standalone_FT"][str(s)] = best_full
                else:
                    payload["finalists"]["F1_Standalone_FT"][str(s)] = train_to_plateau(
                        f"F1_{best_full['name']}", best_full["spec"], seed=s, max_steps=MAX_BUDGET_STEPS
                    )
                _save_payload(payload)

        # F2: Standalone From Scratch (same winning architecture, curriculum from trim bias)
        scratch_spec = {**best_full["spec"], "scratch_curriculum": True}
        for s in seeds:
            if str(s) not in payload["finalists"]["F2_Standalone_Scratch"]:
                payload["finalists"]["F2_Standalone_Scratch"][str(s)] = train_to_plateau(
                    f"F2_{best_full['name']}_Scratch", scratch_spec, seed=s, max_steps=MAX_BUDGET_STEPS
                )
                _save_payload(payload)

        # F3: Residual 5-Seed
        for s in seeds:
            if str(s) not in payload["finalists"]["F3_Residual_5Seed"]:
                if s == 101:
                    payload["finalists"]["F3_Residual_5Seed"][str(s)] = best_res
                else:
                    payload["finalists"]["F3_Residual_5Seed"][str(s)] = train_to_plateau(
                        f"F3_{best_res['name']}", best_res["spec"], seed=s, max_steps=MAX_BUDGET_STEPS
                    )
                _save_payload(payload)

        print("\n[Stage2] ALL TRAINING COMPLETE! Summary:", flush=True)
        for fg, runs_dict in payload["finalists"].items():
            scores = [r["best_checkpoint"]["val_score"] for r in runs_dict.values()]
            cts = [r["best_checkpoint"]["ct_rms_m"] for r in runs_dict.values()]
            survs = [r["best_checkpoint"]["survival_rate"] for r in runs_dict.values()]
            comps = [r["best_checkpoint"]["completion_rate"] for r in runs_dict.values()]
            print(
                f"  {fg:22s}: surv={100*np.mean(survs):.1f}% comp={100*np.mean(comps):.1f}% "
                f"ct={np.mean(cts):.3f}+-{np.std(cts):.3f} score={np.mean(scores):.1f}+-{np.std(scores):.1f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
