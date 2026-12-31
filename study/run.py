"""Run from the repository root with python -m study.run."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import json
import scripts.goal.run_stage3_eval as ev
import numpy as np

ROOT = Path("study")
OUT = ROOT / "results"
MODELS = ROOT / "models"


def controllers():
    items = ev._select_stage2_controllers(json.loads(ev.STAGE2_PATH.read_text()))
    return [(name,kind,str(Path(path).relative_to(ev._ROOT)) if path else "",alpha)
            for name,kind,path,alpha in items]


def specs(split, count):
    suite = json.loads(ev.SUITE_PATH.read_text())
    offset = dict(train=20000, dev=30000, confirm=40000, final=50000)[split]
    for cfg in suite["classes"].values():
        cfg["seed_start"] += offset
    return ev._build_class_specs(suite, count)


def fly(job):
    split, ctrl, case = job
    name, kind, path, alpha = ctrl
    stem = OUT / f"{split}-{name}-{case['ep_seed']}"
    record=stem.with_suffix(".json")
    if record.exists():
        json.loads(record.read_text())
        return
    x, u, xyz, sensors = [], [], [], []

    def sample(obs, action, info, meas):
        if split == "train":
            x.append(obs.copy())
            u.append(action.copy())
            sensors.append([meas.ground_speed_mps, meas.ias_mps, meas.climb_rate_mps, meas.ay_mps2])
        if len(xyz) < 50000:
            st = info["sim_state"]
            xyz.append((st.north_m, st.east_m, st.altitude_sl_m, info.get("cross_track_err_m", 0)))

    fn = None
    if path.endswith(".npz"):
        from study.network import predict
        fn = predict(path, name.split("_")[-1])
    row = ev._eval_worker(ev.FrozenTask(name, kind, path, residual_alpha=alpha, **case),
                          fn, sample if split == "train" or case["ep_seed"] % 100 == 0 else None)
    if xyz:
        np.savez_compressed(str(stem) + ".npz", xyz=np.array(xyz)[::10], x=x, u=u, sensors=sensors)
    temp=record.with_suffix(".tmp")
    temp.write_text(json.dumps(row, indent=2))
    temp.replace(record)
    print(stem, row["sim_time_s"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=["train","dev","confirm","final"])
    p.add_argument("--count", type=int, default=1, choices=range(1,201))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--students", action="store_true")
    a = p.parse_args()
    ctrls = controllers()
    if a.split == "train":
        ctrls = ctrls[2:4]
    elif a.students:
        from study.network import students
        ctrls.extend(students(a.split))
    with ProcessPoolExecutor(a.workers) as pool:
        cases = sorted(specs(a.split, a.count), key=lambda case: case["ep_seed"] % 1000)
        list(pool.map(fly, [(a.split,c,s) for s in cases for c in ctrls]))

