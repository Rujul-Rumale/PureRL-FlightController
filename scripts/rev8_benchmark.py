"""Measure parallel JSBSim, IPC and batched inference speed."""
import time
import json
from pathlib import Path

if __name__=='__main__':
    from src.rl.trainer import build_vec_env,build_ppo_model
    cfg=json.loads(Path("configs/training/rev8_altitude.json").read_text())
    results={}
    for n in [8,12,16]:
        env=build_vec_env(cfg,'S4A_vertical',None,81,n)
        try:
            model=build_ppo_model(cfg,env,81)
            obs=env.reset()
            for k in range(600):
                if k==100:start=time.perf_counter()
                obs,*_=env.step(model.predict(obs,deterministic=True)[0])
            results[n]=round(500*n/(time.perf_counter()-start))
            print(results,flush=True)
        finally:
            env.close()
        Path('reports/rev8/benchmark.json').write_text(json.dumps(results,indent=2))
