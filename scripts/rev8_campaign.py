"""Run the capped altitude curriculum and produce a final acceptance report."""
import os
from pathlib import Path
import argparse
import json
import subprocess
import sys

ROOT=Path("experiments/runs/rev8_altitude_s81")
CONFIG=Path("configs/training/rev8_altitude.json")

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--resume",type=Path)
    args=parser.parse_args()
    for key in ["OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"]:
        os.environ[key]="1"
    from src.rl.trainer import run_training
    cfg=json.loads(CONFIG.read_text())
    if not args.resume and (ROOT/"checkpoints").exists():
        raise SystemExit("Existing campaign. Specify --resume with a checkpoint.")
    if args.resume:
        state=json.loads(args.resume.with_suffix(".training.json").read_text())
        if state["config"]!=cfg:raise SystemExit("Resume configuration mismatch")
        phase=state["phase_idx"]
        if cfg["phases"][phase]["stage_id"] in state["passed_stages"]:
            phase+=1
            if phase==len(cfg["phases"]):raise SystemExit("Curriculum already passed")
    else:phase=0
    manifest=run_training(cfg,ROOT,resume_checkpoint=args.resume,start_phase_idx=phase,eval_final=False,
                          record_snapshots=False)
    print("Training ended",manifest["passed_stages"],flush=True)
    subprocess.run([sys.executable,"-m","scripts.rev8_review","--final"],check=True)
