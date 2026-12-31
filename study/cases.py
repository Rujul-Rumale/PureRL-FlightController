"""Reconstruct the realized reset parameters, including simulator-sampled winds."""
from copy import deepcopy
from dataclasses import asdict
import json
import math
from study.run import specs,OUT,ev


def realize(case):
    env,_=ev._get_env(case["airframe"],False,0)
    opts=deepcopy(case["reset_options"])
    if case["oei_fault"]:
        opts["oei_fault"]=case["oei_fault"]
    _,info=env.reset(seed=case["ep_seed"],options=opts)
    active=env._active_env
    mission=active._mission
    field=active._wind_field
    return dict(**case,family=mission.family,route_length_m=mission.length_m,
                acceptance_m=mission.radius,alt_tolerance_m=active._truth_nav.alt_tolerance,
                time_limit_s=active._max_steps*env._dt,wind=asdict(field.steady),
                wind_speed_mps=math.hypot(field.steady.north_mps,field.steady.east_mps),
                gusts=[asdict(p) for p in field.gusts],
                initial_cross_track_m=info["initial_cross_track_m"],
                initial_track_error_deg=info["initial_track_error_deg"])


if __name__=="__main__":
    counts={"train":2,"dev":8,"confirm":8,"final":200}
    cases={}
    for split,n in counts.items():
        for case in specs(split,n):
            row=realize(case)
            row["split"]=split
            cases[str(case["ep_seed"])]=row
        print(split,len(cases),flush=True)
    (OUT/"cases.json").write_text(json.dumps(cases,indent=2))
