"""Supervise a finite unattended training session with durable diagnostics.

Run as a detached process. Only this process and its children are managed.
Create RUN_DIR/STOP to request a checkpointed stop; never modifies OS power plans.
"""
from __future__ import annotations

import argparse
import ctypes
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
import zipfile


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def resource_status():
    result = {"epoch": time.time(), "disk_free_bytes": shutil.disk_usage(Path.cwd()).free}
    if os.name == "nt":
        class Memory(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                (name, ctypes.c_ulonglong) for name in ("total", "available", "page_total", "page_available", "virtual_total", "virtual_available", "extended")]
        memory = Memory()
        memory.length = ctypes.sizeof(memory)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)):
            result.update(memory_load_percent=memory.load, memory_available_bytes=memory.available)
        idle, kernel, user = ctypes.c_ulonglong(), ctypes.c_ulonglong(), ctypes.c_ulonglong()
        if ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)):
            current = (idle.value, kernel.value + user.value)
            previous = getattr(resource_status, "previous_cpu", None)
            if previous and current[1] > previous[1]:
                result["cpu_percent"] = 100 * (1 - (current[0]-previous[0]) / (current[1]-previous[1]))
            resource_status.previous_cpu = current
    return result


def snapshot(root, cfg):
    archive = root / "source_snapshot.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
        for folder in ("src", "scripts", "configs", "tests", "embedded", "docs"):
            for path in Path(folder).rglob("*"):
                if path.is_file() and path.suffix in (".py", ".json", ".md", ".hpp", ".h", ".cpp", ".toml"):
                    bundle.write(path)
        bundle.write("README.md")
        bundle.write("pyproject.toml")
    for key in ("aircraft_config", "sensor_config", "stages_config", "reward_config"):
        destination = root / "frozen_configs" / Path(cfg[key]).name
        destination.parent.mkdir(exist_ok=True)
        shutil.copy2(cfg[key], destination)
        cfg[key] = str(destination.resolve())
    for command, name in ((["git", "diff", "--binary"], "working_tree.patch"),
                          (["git", "status", "--short"], "git_status.txt"),
                          ([sys.executable, "-m", "pip", "freeze"], "dependencies.txt")):
        with (root / name).open("w", encoding="utf-8") as stream:
            subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True)


def summarize(root, state):
    history = []
    for path in sorted(root.glob("segment_*/validation_history.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                history.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    now = time.time()
    start_epoch = datetime.fromisoformat(state["started_utc"]).timestamp()
    end_epoch = datetime.fromisoformat(state["deadline_utc"]).timestamp()
    summary = {**state, "elapsed_hours": (now-start_epoch)/3600,
               "remaining_hours": max(0, (end_epoch-now)/3600),
               "validation_count": len(history), "latest_validation": history[-1] if history else None}
    atomic_json(root / "SUMMARY.json", summary)
    lines = ["Mission v2 overnight run", f"Status: {state['status']}",
             f"Started UTC: {state['started_utc']}", f"Scheduled end UTC: {state['deadline_utc']}",
             f"Latest checkpoint: {state.get('checkpoint')}", f"Validation checkpoints: {len(history)}"]
    lines.extend([f"Elapsed: {summary['elapsed_hours']:.2f} hours",
                  f"Time until original deadline: {summary['remaining_hours']:.2f} hours"])
    if history:
        row = history[-1]
        lines.extend([f"Current stage: {row['stage_id']}", f"Survival: {row['survival_rate']:.1%}",
                      f"Route completion: {row['route_completion_rate']:.1%}",
                      f"Cross-track RMS: {row['mean_ct_rms_m']:.2f} m", f"Gate: {row['gate_passed']}",
                      f"Gate reasons: {row['gate_reasons']}"])
    lines.append("Survival is not mission completion. Only evaluated stages have supporting evidence.")
    (root / "SUMMARY.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def worker(args):
    import torch
    from src.rl.trainer import run_training
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cfg = json.loads(Path(args.config).read_text())
    run_training(cfg, args.run_dir, resume_checkpoint=args.resume,
                 record_snapshots=False, eval_final=False)


def plot_history(root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = [json.loads(line) for path in sorted(root.glob("segment_*/validation_history.jsonl"))
            for line in path.read_text().splitlines() if line.strip()]
    if not rows:
        return
    fig, axes = plt.subplots(3, 2, figsize=(13, 10), constrained_layout=True)
    fields = [("survival_rate", "Survival"), ("route_completion_rate", "Route completion (S7 only)"),
              ("mean_ct_rms_m", "Cross-track RMS (m)"), ("mean_alt_rms_m", "Altitude RMS (m)"),
              ("mean_return", "Episode return"), ("mean_roll_rmse_deg", "Roll RMSE (degrees)")]
    for ax, (field, title) in zip(axes.flat, fields):
        for stage in dict.fromkeys(row["stage_id"] for row in rows):
            selected = [row for row in rows if row["stage_id"] == stage and
                        (field != "route_completion_rate" or stage == "S7_waypoints")]
            if selected:
                ax.plot([row.get("actual_steps", row["total_steps"]) for row in selected],
                        [row[field] for row in selected], marker=".", label=stage)
        ax.set(title=title, xlabel="Cumulative simulator steps")
        ax.grid(alpha=.25)
        if ax.lines:
            ax.legend(fontsize=7)
    fig.savefig(root / "training_progress.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--config", default="configs/training/ppo_missions_v2.json")
    parser.add_argument("--hours", type=float, default=8)
    parser.add_argument("--deadline-unix", type=float, help="Absolute stop time when continuing an existing session")
    parser.add_argument("--n-envs", type=int, default=6)
    parser.add_argument("--eval-workers", type=int, default=1)
    parser.add_argument("--report-roots", nargs="*", default=[])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--resume")
    args = parser.parse_args()
    if args.worker:
        worker(args)
        return
    if not 0 < args.hours <= 24 or not 1 <= args.n_envs <= 12:
        parser.error("hours must be in (0,24], n-envs in [1,12]")
    started = time.time()
    deadline = args.deadline_unix if args.deadline_unix is not None else started + args.hours * 3600
    if deadline <= started:
        parser.error("The requested deadline has already passed")
    root = Path(args.run_dir).resolve()
    root.mkdir(parents=True, exist_ok=False)
    state = {"status": "starting", "supervisor_pid": os.getpid(),
             "started_utc": datetime.fromtimestamp(started, timezone.utc).isoformat(),
             "deadline_utc": datetime.fromtimestamp(deadline, timezone.utc).isoformat(),
             "n_envs": args.n_envs, "eval_workers": args.eval_workers, "seed": args.seed,
             "checkpoint": str(Path(args.resume).resolve()) if args.resume else None}
    cfg = json.loads(Path(args.config).read_text())
    cfg.update(seed=args.seed, n_envs=args.n_envs, device="cpu", detailed_logging=True,
               eval_workers=args.eval_workers,
               deadline_unix=deadline, eval_interval_steps=32768, checkpoint_interval_steps=32768)
    snapshot(root, cfg)
    atomic_json(root / "config.json", cfg)
    atomic_json(root / "resources_initial.json", resource_status())
    (root / "supervisor.pid").write_text(str(os.getpid()))
    child = None
    failures = 0
    segment = 0
    if os.name == "nt":
        state["sleep_inhibition_active"] = bool(ctypes.windll.kernel32.SetThreadExecutionState(0x80000001))
    try:
        while time.time() < deadline and not (root / "STOP").exists():
            segment_dir = root / f"segment_{segment:03d}"
            segment_dir.mkdir()
            command = [sys.executable, "-u", "-m", "scripts.overnight_train", "--worker",
                       "--config", str(root / "config.json"), "--run-dir", str(segment_dir)]
            if state["checkpoint"]:
                command += ["--resume", state["checkpoint"]]
            env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                       OPENBLAS_NUM_THREADS="1", PYTHONUNBUFFERED="1", PYTHONUTF8="1")
            with (segment_dir / "stdout.log").open("w", encoding="utf-8") as stdout, (segment_dir / "stderr.log").open("w", encoding="utf-8") as stderr:
                child = subprocess.Popen(command, stdout=stdout, stderr=stderr, env=env,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
                state.update(status="training", segment=segment, child_pid=child.pid)
                summarize(root, state)
                while child.poll() is None:
                    resources = resource_status()
                    with (root / "resources.jsonl").open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps(resources) + "\n")
                    if resources["disk_free_bytes"] < 2 * 1024**3:
                        (root / "STOP").touch()
                        state["stop_reason"] = "disk_below_2GiB"
                    candidates = list(segment_dir.glob("checkpoints/*.training.json"))
                    if candidates:
                        latest = max(candidates, key=lambda p: p.stat().st_mtime)
                        state["checkpoint"] = str(latest.with_suffix("").with_suffix(".zip"))
                    state["heartbeat_epoch"] = time.time()
                    summarize(root, state)
                    # Worker checkpoints at deadline. This is only a final guard
                    # against a hung simulator/evaluation, scoped to our child tree.
                    if time.time() > deadline + 300:
                        if os.name == "nt":
                            subprocess.run(["taskkill", "/PID", str(child.pid), "/T", "/F"], capture_output=True)
                        else:
                            child.terminate()
                        state["stop_reason"] = "deadline_grace_exceeded"
                        break
                    time.sleep(15)
                code = child.wait()
            state["last_exit_code"] = code
            final_model = segment_dir / "final_model.zip"
            if code == 0 and final_model.exists():
                state["checkpoint"] = str(final_model)
                failures = 0
                if not cfg.get("extend_phase_budget", False) and time.time() < deadline:
                    # A successful worker has consumed its phase budget or passed
                    # its final gate. Restarting would repeat a zero-step segment.
                    state["status"] = "completed_curriculum_budget"
                    break
            else:
                failures += 1
                if failures >= 3 or not state["checkpoint"]:
                    state.update(status="failed", stop_reason="worker_failure")
                    break
            segment += 1
        if state["status"] != "failed" and (state["status"] != "completed_curriculum_budget"
                                            or (root / "STOP").exists()):
            state["status"] = "stopped" if (root / "STOP").exists() else "completed_time_budget"
    except BaseException:
        state["status"] = "supervisor_error"
        (root / "supervisor_error.txt").write_text(traceback.format_exc())
        raise
    finally:
        if child is not None and child.poll() is None:
            (root / "STOP").touch()
        state["finished_utc"] = datetime.now(timezone.utc).isoformat()
        summarize(root, state)
        try:
            plot_history(root)
        except Exception:
            (root / "plot_error.txt").write_text(traceback.format_exc())
        if args.report_roots:
            state["report_status"] = "rendering"
            state["report_path"] = str(root / "learning_report")
            summarize(root, state)
            with (root / "report.log").open("w", encoding="utf-8") as report_log:
                result = subprocess.run([sys.executable, "-u", "-m", "scripts.build_learning_report",
                    "--roots", *args.report_roots, str(root), "--out", str(root / "learning_report")],
                    stdout=report_log, stderr=subprocess.STDOUT)
            state["report_exit_code"] = result.returncode
            state["report_status"] = "complete" if result.returncode == 0 else "failed"
            summarize(root, state)
        if os.name == "nt":
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__ == "__main__":
    main()
