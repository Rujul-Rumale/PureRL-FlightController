"""Build manuscript tables from completed matched runs only."""
from study.run import OUT,ROOT
import json
import numpy as np
from pathlib import Path

labels={"CurvFF_PID":"PID","L1_TECS":"L1 + TECS","PPO_Base":"Original PPO",
        "F1_Standalone_FT":"Fine-tuned","F2_Standalone_Scratch":"Scratch","F3_Residual_5Seed":"Residual"}
def label(name):
    if name in labels:return labels[name]
    d,w,s,fmt=name.split("_")
    return d[1:]+"/"+w[1:]+" "+fmt.upper()

def write(file,rows):
    (ROOT/(file+".tex")).write_text("\n".join(" & ".join(row)+r" \\" for row in rows)+"\n")

def build():
    data=json.loads((OUT/"final_summary.json").read_text())
    confirm=json.loads((OUT/"confirm_summary.json").read_text())
    names=list(labels)+sorted(set(data)-set(labels))
    assert len(names)==12
    n=data["PPO_Base"]["n"]
    rows,delta,details=[],[],[]
    for key in names:
        r=data[key]
        assert r["n"]==n
        rows.append([label(key),str(round(r["survived"]*n)),str(round(r["completed"]*n))]+
                    [f'{r[m]:.3f}' for m in ["ct_rms_m","alt_rms_m","ias_rms_mps","act_slew_rms"]])
        p=r["paired"]
        if key!="L1_TECS":
            details.append([label(key)]+[f'{100*v:.1f} [{100*l:.1f}, {100*h:.1f}]' for v,l,h in zip(p["loss"],p["lower"],p["upper"])])
        if key in labels:continue
        similar=[item for name,item in confirm.items() if name.startswith(key.split("_s")[0]+"_s") and name.endswith(key.split("_")[-1])]
        assert len(similar)==5
        delta.append([label(key),str(sum(it["paired"]["empirical_flight"] for it in similar))+"/5",
                      *[f'{v*100:+.1f}' for v in p["loss"]],"yes" if p["empirical_flight"] else "no"])
    write("flightrows",rows)
    write("deltas",delta)
    write("intervals",details)
    best=min(labels,key=lambda k:data[k]["ct_rms_m"])
    complete=max(data[k]["completed"] for k in labels)
    ok=[label(k) for k in names[6:] if data[k]["paired"]["empirical_flight"]]
    facts={"perclass":n//6,"episodes":n,"totalepisodes":n*12,"bestct":label(best),"besterror":f'{data[best]["ct_rms_m"]:.3f}',
           "bestcomplete":round(complete*n),"passed":len(ok),"namelist":", ".join(ok) or "none",
           "demonstrated":sum(data[k]["paired"]["interval_flight"] for k in names[6:])}
    (ROOT/"facts.tex").write_text("".join("\\newcommand{\\"+k+"}{"+str(v)+"}\n" for k,v in facts.items()))
    import csv
    with (OUT/"final_episodes.csv").open() as f:
        episodes=list(csv.DictReader(f))
    classes=["nominal","steady_crosswind","gust_1cos","mass_cg_thrust","capture_vertical","oei_fault"]
    counts=[]
    for name in names:
        r=data[name]
        counts.append([label(name),*[str(sum(item["completed"]=="True" for item in episodes
                       if item["controller"]==name and item["dist_class"]==c)) for c in classes],
                       f'{r["recoveries"]}/{r["events"]}',
                       f'{r["median_recovery_s"]:.2f}' if r["median_recovery_s"] else "--"])
    write("classes",counts)
    print(facts)

if __name__=="__main__":build()
