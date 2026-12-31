"""Isolate the Stage 3 memory setting on development missions only."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
from study.run import ev,OUT,controllers,specs
from study.analyze import METRICS,paired
import numpy as np

AUDIT=OUT/"observer_audit"


def replay(args):
    controller,case,enabled=args
    name,kind,path,alpha=controller
    assert kind=="ppo_mem_aw" and alpha==0
    dest=AUDIT/f"{name}-{case['ep_seed']}-{'on' if enabled else 'off'}.json"
    if dest.exists():
        return json.loads(dest.read_text())
    row=ev._eval_worker(ev.FrozenTask(name,kind if enabled else "ppo_mem",path,tag="observer",**case))
    assert row["anti_windup"]==enabled
    if enabled and case["ep_seed"]%1000==0:
        original=json.loads((OUT/f"dev-{name}-{case['ep_seed']}.json").read_text())
        assert all(row[m]==original[m] for m in METRICS)
    dest.write_text(json.dumps(row,indent=2))
    print(dest,flush=True)
    return row


if __name__=="__main__":
    AUDIT.mkdir(exist_ok=True)
    models=controllers()[3:5]
    jobs=[(c,case,flag) for case in specs("dev",8) for c in models for flag in [True,False]]
    with ProcessPoolExecutor(2) as pool:
        rows=list(pool.map(replay,jobs))
    report={}
    for name,*_ in models:
        on,off=[{r["ep_seed"]:r for r in rows if r["controller"]==name and r["anti_windup"]==enabled}
                for enabled in [True,False]]
        report[name]={flag:{m:float(np.mean([r[m] for r in data.values()])) for m in METRICS}
                      for flag,data in [("on",on),("off",off)]}
        report[name]["on_relative_to_off"]=paired(on,off)
        report[name]["completion_switches"]=sum(on[s]["completed"]!=off[s]["completed"] for s in on)
    (OUT/"observer_audit.json").write_text(json.dumps(report,indent=2))
