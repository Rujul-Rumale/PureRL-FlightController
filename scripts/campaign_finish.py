"""Freeze a candidate using development data, then evaluate and report without training."""
import argparse
import csv
import gzip
import json
import math
import subprocess
import sys
from concurrent.futures import as_completed
from pathlib import Path
from statistics import mean
from collections import defaultdict
import time

import numpy as np
from scripts.mission_campaign import read, suite, summary, result
from scripts.overnight_train import atomic_json
from src.rl.parallel_eval import evaluate_seed, make_eval_pool

S7="S7_waypoints"
HERE=Path(__file__).resolve().parents[1]
LEGACY=[HERE/"experiments"/name for name in ("overnight_missions_v2_20261208",
         "overnight_missions_v2_fixed_20261209","overnight_missions_v2_fast_20261209")]
BUCKETS={
    "ordinary":suite(["transit","survey","slalom","hold","orbit","figure8"],6,20),
    "unseen_compositions":suite(["mixed"],12,24,held_out=True),
    "long":suite(["mixed","spiral","transit","survey","hold"],20,80,held_out=True),
    "acquisition":suite(["transit","survey","slalom","hold","figure8"],6,20,150,60),
}
COMPOSITIONS = (["SPIRAL","FIGURE8"],["FIGURE8","SPIRAL"],
                ["SPIRAL","ORBIT"],["FIGURE8","ORBIT"])


def test_suites(cfg):
    base=read(HERE/"configs/evaluation/missions_v2_test.json")["test_seeds"]
    used=set(cfg["val_seeds"])
    suites={}
    for index,(bucket,options) in enumerate(BUCKETS.items()):
        seeds=[seed+1000*index for seed in base]
        if len(seeds)!=32 or len(set(seeds))!=32 or used.intersection(seeds):
            raise ValueError("Invalid independent test split")
        used.update(seeds)
        by_seed={}
        families=options["mission"]["families"]
        for i,seed in enumerate(seeds):
            mission=dict(options["mission"],families=[families[i%len(families)]])
            if bucket=="unseen_compositions":
                mission.update(composition=COMPOSITIONS[i%len(COMPOSITIONS)])
            if bucket=="acquisition":
                mission.update(min_cross_track_offset_m=100,min_heading_offset_deg=40)
            by_seed[str(seed)]=dict(mission=mission)
        suites[bucket]=by_seed
    return suites


def table(path, rows):
    with path.open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def validation_paths(root):
    return sorted(root.glob("segment_*/validation_*.json.gz"),key=lambda p:p.name)


def candidates(root, winner):
    trials={}
    for folder in [root/winner,root/"overnight"]:
        for path in validation_paths(folder):
            steps=int(path.name.split("_")[1].split(".")[0])
            model=path.parent/"checkpoints"/f"rollout_{steps:010d}.zip"
            if not model.exists():
                continue
            with gzip.open(path,"rt") as f:
                metrics=json.load(f)["metrics"]
            trials[steps]=dict(checkpoint=str(model),steps=steps,validation=str(path),
                **{k:metrics[k] for k in ("survival_rate","route_completion_rate","mean_ct_rms_m",
                    "mean_ias_rms_mps","mean_alt_rms_m")})
    return list(trials.values())


def rank(c):
    return (c["route_completion_rate"],c["survival_rate"],c.get("retention",0),
            -(c["mean_ct_rms_m"]/75+c["mean_alt_rms_m"]/24+c["mean_ias_rms_mps"]/2))


def select(root,pool,cfg,winner):
    if (root/"selection.json").exists():
        return read(root/"selection.json")
    trials=sorted(candidates(root,winner),key=rank,reverse=True)[:3]
    if not trials:
        raise RuntimeError("No validated candidates")
    for c in trials:
        jobs=[pool.submit(evaluate_seed,c["checkpoint"],cfg,stage,seed,None,False)
              for stage,seeds in [("S4_combined_refs",[1005,1006]),("S6_geometric_paths",[1002,1005,1007])]
              for seed in seeds]
        retained=[j.result()[0].episodes[0] for j in jobs]
        c["retention"]=mean(e["survived"] for e in retained)
        c["retention_cases"]=retained
        summary(root,"retention",candidate=c["steps"],survival=c["retention"])
    best=max(trials,key=rank)
    atomic_json(root/"shortlist.json",trials)
    atomic_json(root/"selection.json",best)
    return best


def diagnostics(root):
    rows=[]
    flights={}
    for branch in ("A","B"):
        data=result(root/branch)
        episodes={e["seed"]:e for e in data["metrics"]["episodes"]}
        segments=defaultdict(list)
        for t in data["trajectories"]:
            e=episodes[t["seed"]]
            row=flights.setdefault(t["seed"],dict(seed=t["seed"],family=e["mission_family"],
                route_length_m=e["route_length_m"]))
            points=t["points"]
            row.update({branch+"_"+key:e[key] for key in ("route_completed","survived","ias_rms_mps",
                "ct_rms_m","alt_rms_m","max_bank_deg","duration_s")})
            row[branch+"_ias_bias_mps"]=mean(p["ias_mps"]-p["nav"]["ias_ref_mps"] for p in points)
            row[branch+"_sensor_bias_mps"]=mean(p["nav"]["ias_meas_mps"]-p["ias_mps"] for p in points)
            row[branch+"_throttle_mae"]=mean(abs(p["nav"]["throttle_request"]-p["nav"]["throttle_applied"]) for p in points)
            row[branch+"_throttle_saturated_fraction"]=mean(abs(p["nav"]["throttle_request"])>=.99 for p in points)
            row[branch+"_progress_capped_fraction"]=mean(p["nav"]["credited_delta_m"]<p["nav"]["delta_m"] for p in points)
            for p in t["points"]:
                nav=p["nav"]
                slope=nav["slope"]
                key="climb" if slope>.001 else "descent" if slope<-.001 else "level"
                wind=nav["wind_ne_down_mps"]
                category="turn" if nav["curvature"] else "straight"
                segments[key,category,"high" if math.hypot(*wind[:2])>=5 else "low"].append(p)
        for (slope,kind,wind),points in segments.items():
            rows.append(dict(branch=branch,slope=slope,geometry=kind,wind=wind,samples=len(points),
                ias_bias_mps=mean(p["ias_mps"]-p["nav"]["ias_ref_mps"] for p in points),
                ias_rms_mps=math.sqrt(mean((p["ias_mps"]-p["nav"]["ias_ref_mps"])**2 for p in points)),
                mean_pitch_deg=mean(p["pitch_deg"] for p in points),
                **{k:mean(p["nav"][k] for p in points) for k in
                   ("throttle_request","throttle_applied","credited_delta_m","delta_m")},
                **{k:mean(p["reward_components"][k] for p in points) for k in
                   ("ias_tracking","tecs_energy","tecs_balance","along_track_progress","alive_bonus")}))
    table(root/"paired_airspeed.csv",rows)
    table(root/"paired_flights.csv",list(flights.values()))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(14,6),sharey=True,layout="constrained")
    labels=[str(r["seed"])+"   "+r["family"] for r in flights.values()]
    for ax,key,title in zip(axes,("ias_rms_mps","ct_rms_m","alt_rms_m"),
                           ("Airspeed RMS (m/s)","Cross-track RMS (m)","Altitude RMS (m)")):
        y=np.arange(len(labels))
        a=[r["A_"+key] for r in flights.values()]
        b=[r["B_"+key] for r in flights.values()]
        ax.hlines(y,a,b,color="#91A6B7",linewidth=2)
        ax.scatter(a,y,s=60,color="#185F88",label="A   Original",zorder=3)
        ax.scatter(b,y,s=44,color="#D96621",marker="D",label="B   Capped",zorder=4)
        ax.set(yticks=y,yticklabels=labels,title=title,xlim=(0,None))
        ax.grid(axis="x",alpha=.2)
    axes[0].invert_yaxis()
    axes[0].legend(loc="upper center",bbox_to_anchor=(.5,-.06),ncols=2)
    fig.suptitle("Matched development flights   /   196,608 additional transitions per pilot",fontsize=16)
    fig.savefig(root/"pilot_comparison.png",dpi=150)
    plt.close(fig)


def evaluate(root,pool,cfg,selected):
    folder=root/"test"
    folder.mkdir(exist_ok=True)
    reports={}
    suites=test_suites(cfg)
    atomic_json(folder/"suite.json",suites)
    for bucket,options_by_seed in suites.items():
        seeds=list(map(int,options_by_seed))
        jobs={}
        paths={seed:folder/f"{bucket}_{seed}.json.gz" for seed in seeds}
        for seed,path in paths.items():
            if not path.exists():
                job=pool.submit(evaluate_seed,selected["checkpoint"],{**cfg,"eval_options":options_by_seed},
                                S7,seed,None,True)
                jobs[job]=path
        for job in as_completed(jobs):
            if (root/"STOP").exists():
                for j in jobs:
                    j.cancel()
                raise InterruptedError("Test stopped")
            path=jobs[job]
            metrics,trajectories=job.result()
            tmp=path.with_suffix(".tmp")
            with gzip.open(tmp,"wt",encoding="utf8") as stream:
                json.dump(dict(checkpoint=selected["steps"],episode=metrics.episodes[0],
                               trajectory=trajectories[0]),stream)
            tmp.replace(path)
            summary(root,"held_out",bucket=bucket,completed=sum(p.exists() for p in paths.values()),total=32,
                    checkpoint=selected["checkpoint"])
        episodes=[]
        samples=[]
        for path in paths.values():
            with gzip.open(path,"rt") as stream:
                data=json.load(stream)
            if data["checkpoint"]!=selected["steps"]:
                raise ValueError("Test records from a different model")
            episodes.append(data["episode"])
            samples.extend(data["trajectory"]["points"])
        hours=sum(e["duration_s"] for e in episodes)/3600
        survival=mean(e["survived"] for e in episodes)
        completion=mean(e["route_completed"] for e in episodes)
        ias=mean(e["ias_rms_mps"] for e in episodes)
        reports[bucket]=dict(flights=len(episodes),flight_hours=hours,survival=survival,
            completion=completion,timeouts=sum(e["timed_out"] for e in episodes),
            failures_per_hour=sum(not e["survived"] for e in episodes)/hours,
            max_bank_deg=max(e["max_bank_deg"] for e in episodes),
            failed_by_10s=sum(not e["survived"] and e["duration_s"]<=10 for e in episodes),
            failed_10_to_30s=sum(not e["survived"] and 10<e["duration_s"]<=30 for e in episodes),
            failed_after_30s=sum(not e["survived"] and e["duration_s"]>30 for e in episodes),
            ct_sample_p95_m=float(np.percentile([abs(p["ct_m"]) for p in samples],95)),
            ias_sample_p95_mps=float(np.percentile([abs(p["ias_mps"]-p["nav"]["ias_ref_mps"]) for p in samples],95)),
            **{k:mean(e[k] for e in episodes) for k in
               ("ct_rms_m","alt_rms_m","ias_rms_mps","ct_p95_m","alt_p95_m","ias_p95_mps")},
            accepted=survival>=.95 and completion>=.90 and ias<2)
        table(folder/f"{bucket}.csv",episodes)
        atomic_json(folder/"summary.json",reports)
    table(folder/"summary.csv",[dict(bucket=k,**v) for k,v in reports.items()])


def report(root, winner):
    out=root/"learning_report"
    sources=[*LEGACY,root/winner,root/"overnight"]
    summary(root,"report",report=str(out))
    with (root/"report.log").open("w") as stream:
        subprocess.run([sys.executable,"-u","-m","scripts.build_learning_report","--roots",
            *map(str,sources),"--out",str(out),"--selected",read(root/"selection.json")["validation"]],
            stdout=stream,stderr=subprocess.STDOUT,check=True)
    decision=read(root/"pilot_comparison.json")
    selected=read(root/"selection.json")
    scores=read(root/"test/summary.json")
    lines=["Mission v3  /  JSBSim C172P",f"Winning pilot {winner}  |  checks for B {decision['checks']}",
           f"Selected {selected['steps']:,} steps  |  retention survival {selected['retention']:.1%}",
           "Development cases are separate from the four reserved test buckets.",""]
    for label in ("A","B"):
        r=decision[label]
        lines.append(f"Pilot {label}  |  completion {r['route_completion_rate']:.1%}  |  IAS RMS {r['mean_ias_rms_mps']:.2f} m/s  |  cross-track RMS {r['mean_ct_rms_m']:.2f} m")
    for name,r in scores.items():
        lines.append(f"{name}  |  {'PASS' if r['accepted'] else 'BELOW TARGET'}  |  survival {r['survival']:.1%}  |  completion {r['completion']:.1%}  |  IAS RMS {r['ias_rms_mps']:.2f} m/s  |  timeouts {r['timeouts']}")
    lines.extend(["","Each test bucket contains 32 flights. RMS and p95 columns average per-flight statistics.",
        "Sample p95 uses one-second samples pooled across flights. Wind high means at least 5 m/s horizontal.",
        "Final missions show the selected development checkpoint. The full progression includes earlier v2 stages.",
        "See ../paired_airspeed.csv, ../test/summary.csv, ../test/*.csv and ../shortlist.json for diagnostics."])
    (out/"results.txt").write_text("\n".join(lines)+"\n",encoding="utf8")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,required=True)
    root=parser.parse_args().root.resolve()
    winner=read(root/"pilot_comparison.json")["selected"]
    cfg=read(root/"overnight/config.json")
    diagnostics(root)
    with make_eval_pool(cfg["eval_workers"]) as pool:
        selected=select(root,pool,cfg,winner)
        evaluate(root,pool,cfg,selected)
    report(root,winner)
    followup = root / "before_8am" / "schedule.json"
    if followup.exists() and not (root / "STOP").exists():
        deadline = float(read(followup)["deadline_unix"])
        with (followup.parent / "supervisor.log").open("a", encoding="utf-8") as stream:
            try:
                subprocess.run([sys.executable, "-u", "-m", "scripts.mission_followup",
                                "--root", str(root), "--deadline", str(deadline)],
                               stdout=stream, stderr=subprocess.STDOUT,
                               timeout=max(60, deadline - time.time() + 60), check=False)
            except subprocess.TimeoutExpired:
                stream.write("Follow-up exceeded its grace period. Main report is complete.\n")


if __name__=="__main__":
    main()
