"""Matched comparisons. Negative binary losses favour the student."""
import csv
import json
from collections import defaultdict, Counter
import numpy as np
from study.run import OUT
from statistics import NormalDist

METRICS=["survived","completed","ct_rms_m","alt_rms_m","ias_rms_mps"]
LIMITS=np.array([.01,.02,.1,.1,.1])


def paired(a,b):
    if set(a)!=set(b) or not a:
        raise ValueError("unmatched episodes")
    keys=sorted(a)
    def matrix(records):
        return np.array([[records[k][m] for m in METRICS] for k in keys],float)
    student,teacher=matrix(a),matrix(b)
    def loss(s,t):
        return np.concatenate((t[...,:2]-s[...,:2],s[...,2:]/np.maximum(t[...,2:],1e-12)-1),axis=-1)
    observed=loss(student.mean(0),teacher.mean(0))
    rng=np.random.default_rng(928)
    # Bound peak allocation on the full 1,200-mission study.
    draws=np.empty((4000,len(METRICS)))
    for start in range(0,4000,100):
        ix=rng.integers(len(keys),size=(100,len(keys)))
        draws[start:start+100]=loss(student[ix].mean(1),teacher[ix].mean(1))
    lo,hi=np.quantile(draws,[.025,.975],axis=0)
    # Guard against degenerate binary bootstrap intervals. Simultaneous
    # Wilson bounds for the two discordance proportions (Bonferroni).
    n=len(keys)
    z=NormalDist().inv_cdf(.9875)
    def wilson(p):
        m=(p+z*z/(2*n))/(1+z*z/n)
        h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
        return m-h,m+h
    for j in [0,1]:
        diff=teacher[:,j]-student[:,j]
        l,h=wilson(np.mean(diff>0))
        u,v=wilson(np.mean(diff<0))
        lo[j],hi[j]=l-v,h-u
    return dict(n=n,loss=observed.tolist(),lower=lo.tolist(),upper=hi.tolist(),
                empirical_flight=bool(np.all(observed<=LIMITS+1e-12)),
                interval_flight=bool(np.all(hi<=LIMITS)))


def summarize(split, count=None):
    groups=defaultdict(dict)
    manifest=json.loads((OUT/"cases.json").read_text())
    for p in OUT.glob(split+"-*.json"):
        r=json.loads(p.read_text())
        if count and r["ep_seed"]%1000>=count:
            continue
        case=manifest[str(r["ep_seed"])]
        if (case["split"]!=split or case["dist_class"]!=r["dist_class"] or
            abs(case["route_length_m"]-r["route_length_m"])>.051 or
            case["family"]!=r["mission_family"] or case["airframe"]!=r["airframe"]):
            raise ValueError(f"Scenario mismatch {p}")
        # Explicit overrides alone omit the winds sampled by the simulator at reset.
        r["steady_wind_mps"]=case["wind_speed_mps"]
        for field in ("thrust_scale","time_limit_s","initial_cross_track_m","initial_track_error_deg"):
            r[field]=case[field]
        key=(r["dist_class"],r["ep_seed"])
        g=groups[r["controller"]]
        if key in g:
            raise ValueError("duplicate seed")
        g[key]=r
    from study.run import specs, controllers
    from study.network import students
    expected={c[0] for c in controllers()} | {c[0] for c in students(split)}
    if expected!=set(groups):
        raise ValueError(f"Missing or unexpected controllers: {expected^set(groups)}")
    design={(s["dist_class"],s["ep_seed"]):s for s in specs(split,count or 200)}
    report={}
    for name,cases in sorted(groups.items()):
        if count and len(cases)!=6*count:
            raise ValueError(f"Incomplete {split} for {name}")
        for key,record in cases.items():
            design_case=design[key]
            if (record["airframe"]!=design_case["airframe"] or
                record["mission_family"]!=design_case["reset_options"]["mission"]["families"][0]):
                raise ValueError(f"Mission mismatch {name} {key}")
        rows=[cases[key] for key in sorted(cases)]
        summary={m:float(np.mean([r[m] for r in rows])) for m in METRICS+
                 ["act_slew_rms","destination_accepted","terminal_alt_error_m"]}
        recover=[r["recovery_s"] for r in rows if r["recovery_s"] is not None]
        summary.update(n=len(rows),causes=dict(Counter(r["noncomp_cause"] for r in rows)),
                       events=sum(r["event_reached"] for r in rows),recoveries=len(recover),
                       median_recovery_s=float(np.median(recover)) if recover else None)
        teacher=("PPO_Base" if name.startswith("d44") else "F1_Standalone_FT"
                 if name.startswith("d49") else "L1_TECS")
        summary["reference"]=teacher
        summary["paired"]=paired(cases,groups[teacher])
        report[name]=summary
    (OUT/(split+"_summary.json")).write_text(json.dumps(report,indent=2))
    with (OUT/(split+"_episodes.csv")).open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        for name in sorted(groups):
            writer.writerows(groups[name][key] for key in sorted(groups[name]))
    return report


def qualify(report,hardware):
    index={r["id"]:r for r in json.loads((OUT/"screen.json").read_text())}
    qualified=defaultdict(list)
    for h in hardware:
        name=h["model"]
        if name not in report or name not in index or h["mode"] not in ("SPI","software"):
            continue
        r=index[name]
        if not all(h.get(k) for k in ("n","max_us","flash_bytes","flash_limit","peak_ram_bytes","ram_limit","hil_pass")):
            continue
        valid=(int(h["n"])>=10000 and 0<float(h["max_us"])<=10000 and
               0<int(h["flash_bytes"])<=int(h["flash_limit"]) and
               0<int(h["peak_ram_bytes"])<=int(h["ram_limit"]) and h["hil_pass"]=="yes")
        if h["mode"]=="SPI":
            if not all(h.get(k) for k in ("logic_used","logic_total","bram_bits","fmax_mhz","placement","routing")):
                continue
            valid=(valid and r["fmt"]=="int8" and r["bram"]<=4096 and h["routed"]=="yes"
                   and 0<int(h["logic_used"])<=int(h["logic_total"])
                   and r["bram"]*8<=int(h["bram_bits"])<=32768 and float(h["fmax_mhz"])>=4)
        if valid and report[name]["paired"]["empirical_flight"]:
            qualified[h["board"]+"/"+h["mode"]].append((r["params"],r["storage"],name))
    return {k:min(v)[2] for k,v in qualified.items()}


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--count",type=int,default=200,choices=range(1,201))
    args=parser.parse_args()
    for split in ["dev","confirm","final"]:
        results=summarize(split,args.count if split=="final" else (8 if split=="confirm" else 1))
    with (OUT/"hardware.csv").open() as f:
        qualified=qualify(results,csv.DictReader(f))
    (OUT/"qualified.json").write_text(json.dumps(qualified,indent=2))
