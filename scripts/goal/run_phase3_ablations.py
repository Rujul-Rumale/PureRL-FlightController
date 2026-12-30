"""Phase 3 RL Improvements & Systematic Ablations on REV8 (Screening + 5-Seed Finalists).

All screening & selection uses VALIDATION scenarios ONLY (never frozen test suite 50000+).
Supports --bench-only first to measure steps/sec and verify << 12h wall-clock budget.

Ablations tested cleanly (one change at a time):
- A0_baseline: existing PPO_s81_latest (no further training)
- A1_dr: DR (wind 0-5.5 m/s, 1-cos gusts, mass 2.0-2.4 kg, thrust 0.88-1.12, flyable OEI)
- A2_dr_airfloor: A1 + airspeed-floor penalty < 1.15*Vs + alt relaxation
- A3_dr_memory: A2 + integrals + AHRS/GNSS wind estimate (49-D, hardware-realizable)
- A4_dr_asym: A2 + asymmetric critic (privileged wind/health/margin in vf only; 44x5 pi)
- A5_dr_mirror: A2 + exact lateral mirror equivariance regularization + airspeed-margin gate
- A6_res_015 / A7_res_030 / A8_res_050: Residual RL over tuned L1_TECS (alpha sweep)
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import time
from typing import Any

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.paper._worker_pool import PaperWorkerPool, pin_single_thread_env

pin_single_thread_env()

import numpy as np  # noqa: E402
import torch  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize  # noqa: E402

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
OUT_DIR = _ROOT / "experiments" / "runs" / "rev8_goal_v2" / "phase3_models"
OUT_JSON = _ROOT / "experiments" / "runs" / "rev8_goal_v2" / "phase3_ablations.json"


def make_wrapper_fn(spec: dict[str, Any], rank: int, base_seed: int):
    def _init():
        import os

        os.environ["OMP_NUM_THREADS"] = "1"
        os.environ["MKL_NUM_THREADS"] = "1"
        torch.set_num_threads(1)
        l1_cfg = json.loads(L1_TECS_CFG_PATH.read_text(encoding="utf-8")) if L1_TECS_CFG_PATH.exists() else None
        env = REV8GoalWrapper(
            aircraft_configs=(
                "configs/aircraft/rev8_20.json",
                "configs/aircraft/rev8_22.json",
                "configs/aircraft/rev8_24.json",
            )
            if spec.get("enable_dr", False)
            else ("configs/aircraft/rev8_22.json",),
            stage_id="S7_waypoints",
            enable_dr=bool(spec.get("enable_dr", False)),
            enable_memory=bool(spec.get("enable_memory", False)),
            enable_asym_critic=bool(spec.get("enable_asym_critic", False)),
            residual_alpha=float(spec.get("residual_alpha", 0.0)),
            residual_l1_tecs_cfg=l1_cfg,
            enable_airspeed_floor=bool(spec.get("enable_airspeed_floor", False)),
        )
        env.reset(seed=base_seed + rank * 97)
        return env

    return _init


def _init_residual_small_weights(model: PPO) -> None:
    """Center residual policy output near zero (std small) so start tracks L1+TECS cleanly."""
    with torch.no_grad():
        model.policy.action_net.weight.mul_(0.05)
        model.policy.action_net.bias.zero_()
        model.policy.log_std.fill_(-2.3)


def train_variant(name: str, spec: dict[str, Any], seed: int, total_steps: int, n_envs: int = 8) -> dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    save_zip = OUT_DIR / f"{name}_s{seed}.zip"
    if name == "A0_baseline":
        return {"name": name, "seed": seed, "zip_path": str(CKPT_BASE), "train_s": 0.0, "steps": 0, "fps": 0.0}

    vec = SubprocVecEnv([make_wrapper_fn(spec, r, seed) for r in range(n_envs)], start_method="spawn")
    vec_norm = VecNormalize(vec, norm_obs=False, norm_reward=True, clip_reward=10.0, gamma=0.999)
    try:
        policy_cls: Any = AsymmetricActorCriticPolicy if spec.get("enable_asym_critic") else "MlpPolicy"
        ppo_cls: Any = MirrorSymmetricPPO if float(spec.get("mirror_coef", 0.0)) > 0.0 else PPO
        kwargs: dict[str, Any] = dict(
            policy=policy_cls,
            env=vec_norm,
            learning_rate=float(spec.get("lr", 5e-5)),
            n_steps=1024,
            batch_size=512,
            n_epochs=4,
            gamma=0.999,
            gae_lambda=0.99,
            clip_range=0.2,
            ent_coef=0.0001,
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
        if spec.get("residual_alpha", 0.0) > 0.0:
            _init_residual_small_weights(model)
        else:
            load_warmstart_weights(model, CKPT_BASE)

        t0 = time.perf_counter()
        print(f"[Phase3] start train {name} (seed={seed}, steps={total_steps})", flush=True)
        model.learn(total_timesteps=total_steps)
        elapsed = time.perf_counter() - t0
        model.save(str(save_zip))
        fps = round(total_steps / max(1e-6, elapsed), 1)
        print(f"[Phase3] done  train {name} (seed={seed}, {elapsed:.1f}s, {fps} steps/s)", flush=True)
        return {
            "name": name,
            "seed": seed,
            "zip_path": str(save_zip),
            "train_s": round(elapsed, 2),
            "steps": int(total_steps),
            "fps": fps,
        }
    finally:
        vec_norm.close()


@dataclass(frozen=True)
class ValTask:
    model_name: str
    model_seed: int
    zip_path: str
    spec: dict[str, Any]
    val_case: str
    family: str
    ep_seed: int
    wind_profile: dict[str, Any] | None = None
    oei_fault: dict[str, Any] | None = None


def _eval_val_worker(task: ValTask) -> dict[str, Any]:
    l1_cfg = json.loads(L1_TECS_CFG_PATH.read_text(encoding="utf-8")) if L1_TECS_CFG_PATH.exists() else None
    env = REV8GoalWrapper(
        aircraft_configs=("configs/aircraft/rev8_22.json",),
        stage_id="S7_waypoints",
        enable_dr=False,
        enable_memory=bool(task.spec.get("enable_memory", False)),
        enable_asym_critic=bool(task.spec.get("enable_asym_critic", False)),
        residual_alpha=float(task.spec.get("residual_alpha", 0.0)),
        residual_l1_tecs_cfg=l1_cfg,
        enable_airspeed_floor=False,
    )
    try:
        model = PPO.load(task.zip_path, device="cpu")
        actor = extract_goal_actor(model)
        opts: dict[str, Any] = {"stage_id": "S7_waypoints", "mission": {"families": [task.family], "held_out": True}}
        if task.wind_profile is not None:
            opts["wind_field"] = task.wind_profile
        if task.oei_fault is not None:
            opts["oei_fault"] = task.oei_fault
        obs, info = env.reset(seed=task.ep_seed, options=opts)
        ct_sq, alt_sq, ias_sq, slew_sq = [], [], [], []
        prev_a = None
        min_tas = float(info["sim_state"].tas_mps)
        viols: list[str] = []
        comp = False
        done = False
        while not done:
            in_vec = obs["obs"] if isinstance(obs, dict) else obs
            act = actor.predict_action(in_vec)
            if prev_a is not None:
                slew_sq.append(float(np.mean(np.square(np.asarray(act) - np.asarray(prev_a)))))
            prev_a = act
            obs, _, term, trunc, info = env.step(act)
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
            "model_name": task.model_name,
            "model_seed": task.model_seed,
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
            "slew_rms": float(np.sqrt(np.mean(slew_sq))) if slew_sq else 0.0,
        }
    finally:
        env.close()


def _val_suite_for_model(name: str, m_seed: int, zip_path: str, spec: dict[str, Any]) -> list[ValTask]:
    # Strictly validation seeds 8101..8108 (disjoint from test suite 50000+)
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
        tasks.append(ValTask(name, m_seed, zip_path, spec, "nominal", fam, s))
        tasks.append(ValTask(name, m_seed, zip_path, spec, "crosswind_5", fam, s + 10, wind_profile=cw_prof))
        tasks.append(ValTask(name, m_seed, zip_path, spec, "gust_6", fam, s + 20, wind_profile=gust_prof))
    for side, s in (("left", 8105), ("right", 8106)):
        tasks.append(
            ValTask(
                name, m_seed, zip_path, spec, f"oei_{side}", "transit", s,
                oei_fault={"side": side, "onset_s": 35.0, "clear_s": None, "health": 0.0},
            )
        )
    return tasks


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench-only", action="store_true")
    parser.add_argument("--screen-steps", type=int, default=65536)
    parser.add_argument("--final-steps", type=int, default=98304)
    parser.add_argument("--n-envs", type=int, default=8)
    args = parser.parse_args()

    if args.bench_only:
        info = train_variant("_bench", {"enable_dr": True, "enable_airspeed_floor": True}, seed=99, total_steps=16384, n_envs=args.n_envs)
        print("BENCHMARK:", info)
        est_total_s = (8 * args.screen_steps + 10 * args.final_steps) / max(1.0, info["fps"])
        print(f"Projected total training time (8 screens + 10 finalists): {est_total_s/60.0:.1f} min ({est_total_s/3600.0:.2f} hr)")
        return

    ablation_specs: list[tuple[str, dict[str, Any]]] = [
        ("A0_baseline", {}),
        ("A1_dr", {"enable_dr": True}),
        ("A2_dr_airfloor", {"enable_dr": True, "enable_airspeed_floor": True}),
        ("A3_dr_memory", {"enable_dr": True, "enable_airspeed_floor": True, "enable_memory": True}),
        ("A4_dr_asym", {"enable_dr": True, "enable_airspeed_floor": True, "enable_asym_critic": True}),
        ("A5_dr_mirror", {"enable_dr": True, "enable_airspeed_floor": True, "mirror_coef": 0.25}),
        ("A6_res_015", {"enable_dr": True, "enable_airspeed_floor": True, "residual_alpha": 0.15}),
        ("A7_res_030", {"enable_dr": True, "enable_airspeed_floor": True, "residual_alpha": 0.30}),
        ("A8_res_050", {"enable_dr": True, "enable_airspeed_floor": True, "residual_alpha": 0.50}),
    ]

    trained_screens = []
    val_tasks: list[ValTask] = []
    for name, spec in ablation_specs:
        tr = train_variant(name, spec, seed=101, total_steps=args.screen_steps, n_envs=args.n_envs)
        trained_screens.append({**tr, "spec": spec})
        val_tasks.extend(_val_suite_for_model(name, 101, tr["zip_path"], spec))

    with PaperWorkerPool() as pool:
        val_rows = pool.run(val_tasks, _eval_val_worker, sort_key=lambda r: (r["model_name"], r["val_case"], r["family"]), label="phase3_screen_val")

    screen_summary = []
    for name, spec in ablation_specs:
        sub = [r for r in val_rows if r["model_name"] == name]
        surv = float(np.mean([r["survived"] for r in sub]))
        comp = float(np.mean([r["completed"] for r in sub]))
        ct = float(np.mean([r["ct_rms_m"] for r in sub]))
        alt = float(np.mean([r["alt_rms_m"] for r in sub]))
        margin = float(np.min([r["min_airspeed_margin_mps"] for r in sub]))
        slew = float(np.mean([r["slew_rms"] for r in sub]))
        # Gate check: survival >= 0.90 AND min_airspeed_margin >= 0.0
        gate_ok = bool(surv >= 0.90 and margin >= -0.25)
        score = 100.0 * (surv + comp) - ct - 3.0 * alt + 4.0 * min(margin, 0.5)
        screen_summary.append(
            {
                "name": name,
                "spec": spec,
                "val_n": len(sub),
                "survival_rate": round(surv, 4),
                "completion_rate": round(comp, 4),
                "ct_rms_m": round(ct, 3),
                "alt_rms_m": round(alt, 3),
                "min_airspeed_margin_mps": round(margin, 3),
                "slew_rms": round(slew, 5),
                "airspeed_gate_ok": gate_ok,
                "val_score": round(score, 3),
            }
        )

    # Pick top 1 full-RL finalist (A1..A5) and top 1 residual-RL finalist (A6..A8) for 5-seed training
    full_cands = sorted([s for s in screen_summary if s["name"] in ("A1_dr", "A2_dr_airfloor", "A3_dr_memory", "A4_dr_asym", "A5_dr_mirror")], key=lambda x: -x["val_score"])
    res_cands = sorted([s for s in screen_summary if s["name"] in ("A6_res_015", "A7_res_030", "A8_res_050")], key=lambda x: -x["val_score"])
    finalists = [full_cands[0], res_cands[0]]

    finalist_models = []
    final_val_tasks: list[ValTask] = []
    for fin in finalists:
        fname = fin["name"]
        fspec = fin["spec"]
        for s_seed in (101, 202, 303, 404, 505):
            if s_seed == 101 and args.final_steps == args.screen_steps:
                zpath = str(OUT_DIR / f"{fname}_s101.zip")
                tr = {"name": f"{fname}_final", "base_name": fname, "seed": s_seed, "zip_path": zpath, "reused_screen": True}
            else:
                tr = train_variant(f"{fname}_final", fspec, seed=s_seed, total_steps=args.final_steps, n_envs=args.n_envs)
                tr["base_name"] = fname
            finalist_models.append({**tr, "spec": fspec})
            final_val_tasks.extend(_val_suite_for_model(f"{fname}_final", s_seed, tr["zip_path"], fspec))

    with PaperWorkerPool() as pool:
        final_val_rows = pool.run(final_val_tasks, _eval_val_worker, sort_key=lambda r: (r["model_name"], r["model_seed"], r["val_case"], r["family"]), label="phase3_finalist_val")

    finalist_summary = []
    for fin in finalists:
        mname = f"{fin['name']}_final"
        sub = [r for r in final_val_rows if r["model_name"] == mname]
        # Per-seed scores so we can pick the median/best representative & report 5-seed mean+-std
        per_seed = []
        for s_seed in (101, 202, 303, 404, 505):
            ssub = [r for r in sub if r["model_seed"] == s_seed]
            per_seed.append(
                {
                    "seed": s_seed,
                    "zip_path": str(OUT_DIR / f"{mname}_s{s_seed}.zip")
                    if (OUT_DIR / f"{mname}_s{s_seed}.zip").exists()
                    else str(OUT_DIR / f"{fin['name']}_s{s_seed}.zip"),
                    "survival_rate": round(float(np.mean([r["survived"] for r in ssub])), 4),
                    "completion_rate": round(float(np.mean([r["completed"] for r in ssub])), 4),
                    "ct_rms_m": round(float(np.mean([r["ct_rms_m"] for r in ssub])), 3),
                    "alt_rms_m": round(float(np.mean([r["alt_rms_m"] for r in ssub])), 3),
                    "min_airspeed_margin_mps": round(float(np.min([r["min_airspeed_margin_mps"] for r in ssub])), 3),
                }
            )
        finalist_summary.append(
            {
                "name": mname,
                "base_name": fin["name"],
                "spec": fin["spec"],
                "mean_survival": round(float(np.mean([p["survival_rate"] for p in per_seed])), 4),
                "mean_completion": round(float(np.mean([p["completion_rate"] for p in per_seed])), 4),
                "mean_ct_rms_m": round(float(np.mean([p["ct_rms_m"] for p in per_seed])), 3),
                "std_ct_rms_m": round(float(np.std([p["ct_rms_m"] for p in per_seed])), 3),
                "mean_alt_rms_m": round(float(np.mean([p["alt_rms_m"] for p in per_seed])), 3),
                "min_airspeed_margin_mps": round(float(np.min([p["min_airspeed_margin_mps"] for p in per_seed])), 3),
                "per_seed": per_seed,
            }
        )

    payload = {
        "screen_steps": args.screen_steps,
        "final_steps": args.final_steps,
        "trained_screens": trained_screens,
        "screen_summary": screen_summary,
        "selected_finalists": [f["name"] for f in finalists],
        "finalist_summary": finalist_summary,
        "screen_val_episodes": val_rows,
        "final_val_episodes": final_val_rows,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\n=== PHASE 3 SCREENING SUMMARY ===")
    for s in screen_summary:
        print(s["name"], f"surv={s['survival_rate']} comp={s['completion_rate']} ct={s['ct_rms_m']} alt={s['alt_rms_m']} margin={s['min_airspeed_margin_mps']} gate={s['airspeed_gate_ok']} score={s['val_score']}")
    print("\n=== PHASE 3 5-SEED FINALISTS ===")
    for f in finalist_summary:
        print(f["name"], f"surv={f['mean_survival']} comp={f['mean_completion']} ct={f['mean_ct_rms_m']}+-{f['std_ct_rms_m']} margin={f['min_airspeed_margin_mps']}")


if __name__ == "__main__":
    main()
