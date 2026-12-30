"""Run the agile pilot, then schedule the independent research campaign."""
import json
import time
from pathlib import Path
import argparse
from scripts.rev8_campaign import ROOT

AG=ROOT.parent/'rev8_agile_s82'
def baseline():
    rows=[json.loads(s) for s in (ROOT/'validation_history.jsonl').read_text().splitlines()]
    passed=[r for r in rows if r['gate_passed']]
    if not passed:raise RuntimeError("No passed baseline stage")
    r=passed[-1]
    return ROOT/'checkpoints'/f"step_{r['actual_steps']:07d}_{r['stage_id']}.zip"

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--pilot',action='store_true')
    ap.add_argument('--wait',action='store_true')
    ap.add_argument('--class-pilot',action='store_true')
    args=ap.parse_args()
    if args.wait:
        while not (ROOT/'manifest.json').exists():
            if (ROOT.parent/'STOP').exists():return
            time.sleep(30)
    from src.rl.trainer import run_training
    cfg=json.loads(Path('configs/training/rev8_agile.json').read_text())
    cfg['initial_policy']=str(baseline())
    dest=AG
    if args.class_pilot:
        dest=AG.parent/'rev8_agile_faculty'
        cfg.update(n_envs=1,eval_workers=1,val_seeds=[8251,8252,8253,8254],phases=cfg['phases'][:1],eval_interval_steps=8192)
        cfg['phases'][0].update(min_steps=8192,max_steps=16384)
    elif args.pilot:
        dest=AG.parent/'rev8_agile_pilot'
        cfg.update(n_envs=1,eval_workers=1,val_seeds=[8251,8252],phases=cfg['phases'][:1],eval_interval_steps=4096)
        cfg['phases'][0].update(min_steps=4096,max_steps=4096)
    if (dest/'checkpoints').exists():raise RuntimeError("Existing output directory")
    print(cfg['initial_policy'],dest,flush=True)
    run_training(cfg,dest,record_snapshots=False,eval_final=False)
    if not args.pilot and not args.class_pilot:
        from scripts.rev8_agile_report import report
        report(dest)
if __name__=='__main__':main()
