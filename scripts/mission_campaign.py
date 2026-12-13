"""Finite, checkpointed coordinate mission campaign. Run from the repository root."""
from __future__ import annotations
import argparse
import ctypes
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone

from scripts.overnight_train import atomic_json, resource_status, snapshot

BASE = Path("experiments/overnight_missions_v2_fast_20261209/segment_002/checkpoints/step_0032768_S7_waypoints.zip")
TRAIN = Path("configs/training/ppo_missions_v3.json")
PILOT = 196608
DEV = ["slalom","transit","orbit","hold","survey","spiral","figure8",
       "mixed","slalom","hold","transit","figure8"]


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sidecar(model):
    return read(model.with_suffix(".training.json"))


def suite(families, low, high, cross=30, heading=15, held_out=False):
    return {"mission":dict(families=families, distance_km=[[low,high]],distance_weights=[1.],
                           cross_track_offset_m=cross,heading_offset_deg=heading,held_out=held_out)}


def prepare(folder, base, branch, steps, deadline, smoke=False):
    folder.mkdir(parents=True,exist_ok=True)
    cfg=read(TRAIN)
    start=sidecar(base)["actual_steps"]
    snapshot(folder,cfg)
    stage=Path(cfg["stages_config"])
    spec=read(stage)
    spec["missions"]["cap_progress"]=branch=="B"
    atomic_json(stage,spec)
    cfg.update(deadline_unix=deadline, campaign=dict(start=start,target=start+steps,
        ramp_steps=1600000,adapt=folder.name=="overnight",branch=branch))
    if folder.name!="overnight":
        cfg["eval_interval_steps"]=steps
    if smoke:
        cfg["val_seeds"]=[1001,1002,1003]
        cfg["checkpoint_interval_steps"]=4096
    cfg["eval_options"]={str(seed):suite(["transit"] if smoke else [DEV[i]],
        .6 if smoke else 5, .7 if smoke else 10, 30 if i<8 else 105, 15 if i<8 else 45)
        for i,seed in enumerate(cfg["val_seeds"])}
    cfg["resume"]=str(base.resolve())
    atomic_json(folder/"config.json",cfg)
    return cfg


def latest(folder):
    files=list(folder.glob("segment_*/checkpoints/*.training.json"))+list(folder.glob("segment_*/final_model.training.json"))
    if not files:
        return Path(read(folder/"config.json")["resume"])
    f=max(files,key=lambda p:(read(p)["actual_steps"],p.stat().st_mtime_ns))
    return f.with_suffix("").with_suffix(".zip")


def summary(root,stage,**extra):
    atomic_json(root/"SUMMARY.json",dict(stage=stage,updated_utc=datetime.now(timezone.utc).isoformat(),**extra))


def run_phase(root,folder):
    cfg=read(folder/"config.json")
    target=cfg["campaign"]["target"]
    deadline=cfg["deadline_unix"]
    for attempt in range(3):
        base=latest(folder)
        old=sidecar(base)
        if (old["actual_steps"]>=target and not old.get("pending_validation")) or time.time()>=deadline:
            return base
        segment=folder/f"segment_{len(list(folder.glob('segment_*'))):03d}"
        segment.mkdir()
        cmd=[sys.executable,"-u","-m","scripts.overnight_train","--worker","--config",
             str(folder/"config.json"),"--run-dir",str(segment),"--resume",str(base)]
        start=time.time()
        with (segment/"stdout.log").open("w") as out,(segment/"stderr.log").open("w") as err:
            worker=subprocess.Popen(cmd,stdout=out,stderr=err)
            while worker.poll() is None:
                stats=resource_status()
                with (folder/"resources.jsonl").open("a") as stream:
                    stream.write(json.dumps(stats)+"\n")
                if (root/"STOP").exists() or stats["disk_free_bytes"]<3*1024**3:
                    (folder/"STOP").touch()
                beat=segment/"heartbeat.json"
                heartbeat=read(beat) if beat.exists() else {}
                history=segment/"live_status.json"
                summary(root,folder.name,segment=segment.name,worker=worker.pid,attempt=attempt,
                        target=target,deadline_utc=datetime.fromtimestamp(deadline,timezone.utc).isoformat(),
                        checkpoint=str(latest(folder)),heartbeat=heartbeat,resources=stats,
                        last_validation=read(history) if history.exists() else None)
                if time.time()>deadline+240 or time.time()-heartbeat.get("epoch",start)>1800:
                    # Only terminate the worker tree launched by this supervisor.
                    if os.name=="nt":
                        subprocess.run(["taskkill","/PID",str(worker.pid),"/T","/F"],capture_output=True)
                    else:
                        worker.terminate()
                    break
                try:
                    worker.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    pass
            code=worker.wait()
        if (folder/"STOP").exists():
            raise InterruptedError("Stop requested or less than 3 GiB free")
        if not code:
            model=segment/"final_model.zip"
            if not model.exists():
                raise RuntimeError("No final checkpoint")
            if time.time()<deadline and sidecar(model)["actual_steps"]!=target:
                raise RuntimeError("Unexpected early exit")
            return model
    raise RuntimeError(f"Three worker failures in {folder}")


def result(folder):
    files=sorted(folder.glob("segment_*/validation_*.json.gz"),key=lambda f:f.name)
    if not files:
        raise RuntimeError(f"No complete validation for {folder}")
    with gzip.open(files[-1],"rt") as stream:
        return json.load(stream)


def preflight(root):
    base=BASE
    for i in (1,2):
        folder=root/f"preflight_{i}"
        if not (folder/"config.json").exists():
            prepare(folder,base,"A",4096,time.time()+600,True)
        else:
            cfg=read(folder/"config.json")
            cfg["deadline_unix"]=time.time()+600
            atomic_json(folder/"config.json",cfg)
        base=run_phase(root,folder)
        state=sidecar(base)
        if state["actual_steps"]!=sidecar(BASE)["actual_steps"]+4096*i or state["phase_steps"]!=sidecar(BASE)["phase_steps"]+4096*i:
            raise RuntimeError("Incorrect restored PPO or phase counters")
        counts=sum(sum(n["counts"].values()) for n in state["navigation_state"])
        if counts!=4096*i or len(result(folder)["metrics"]["episodes"])!=3:
            raise RuntimeError("Missing transitions or parallel evaluations")
        samples=list(folder.glob("segment_*/flight_samples.jsonl.gz"))
        with gzip.open(samples[-1],"rt") as f:
            rows=[json.loads(x) for x in f]
        if not rows or not any("navigation" in r for r in rows):
            raise RuntimeError("Missing telemetry")
        fps=4096/read(base.parent/"manifest.json")["wall_time_s"]
        resources=[json.loads(line) for line in (folder/"resources.jsonl").read_text().splitlines()]
        memory=min(r.get("memory_available_bytes",1<<50) for r in resources)
        print("Preflight",i,"checkpoint",state["actual_steps"],"overall steps/s",round(fps),"free MiB",memory//2**20,flush=True)
        if memory<1024**3 or fps<10:
            raise RuntimeError("Insufficient benchmark headroom")
    summary(root,"preflight_complete",checkpoint=str(base))


def choose(a,b):
    if [t["plan"] for t in a["trajectories"]] != [t["plan"] for t in b["trajectories"]]:
        raise ValueError("Validation routes differ")
    a,b=a["metrics"],b["metrics"]
    checks=dict(ias=b["mean_ias_rms_mps"]<=.9*a["mean_ias_rms_mps"],
                survival=b["survival_rate"]>=a["survival_rate"],
                completion=b["route_completion_rate"]>=a["route_completion_rate"],
                cross_track=b["mean_ct_rms_m"]<=1.05*a["mean_ct_rms_m"],
                altitude=b["mean_alt_rms_m"]<=1.05*a["mean_alt_rms_m"])
    return dict(selected="B" if all(checks.values()) else "A",checks=checks,A=a,B=b)

def campaign(root):
    smoke=root/"preflight_2"
    if (not (smoke/"config.json").exists() or
        sidecar(latest(smoke))["actual_steps"]!=sidecar(BASE)["actual_steps"]+8192 or
        sidecar(latest(smoke)).get("pending_validation")):
        preflight(root)
    check=latest(root/"preflight_2")
    if sidecar(check)["actual_steps"]!=sidecar(BASE)["actual_steps"]+8192:
        raise RuntimeError("Incomplete preflight")
    models={}
    for branch in ("A","B"):
        folder=root/branch
        if not (folder/"config.json").exists():
            prepare(folder,BASE,branch,PILOT,time.time()+7200)
        models[branch]=run_phase(root,folder)
        state=sidecar(models[branch])
        if state["actual_steps"] != sidecar(BASE)["actual_steps"]+PILOT or state.get("pending_validation"):
            raise RuntimeError(f"Pilot {branch} did not complete its matched budget")
    decision=choose(result(root/"A"),result(root/"B"))
    atomic_json(root/"pilot_comparison.json",decision)
    branch=decision["selected"]
    night=root/"overnight"
    if not (night/"config.json").exists():
        prepare(night,models[branch],branch,32768*900,time.time()+8*3600)
    final=run_phase(root,night)
    summary(root,"final_evaluation",branch=branch,checkpoint=str(final))
    subprocess.run([sys.executable,"-u","-m","scripts.campaign_finish","--root",str(root)],check=True)
    summary(root,"complete",branch=branch,checkpoint=read(root/"selection.json")["checkpoint"],
            report=str(root/"learning_report"))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,required=True)
    args=parser.parse_args()
    root=args.root.resolve()
    root.mkdir(parents=True,exist_ok=True)
    if (root/"STOP").exists():
        raise SystemExit("STOP requested")
    os.environ.update(OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",PYTHONUTF8="1")
    if os.name=="nt":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        (root/"supervisor.pid").write_text(str(os.getpid()))
        campaign(root)
    except InterruptedError as e:
        summary(root,"stopped",reason=str(e))
    except BaseException:
        summary(root,"failed",error=traceback.format_exc())
        raise
    finally:
        if os.name=="nt":
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__=="__main__":
    main()
