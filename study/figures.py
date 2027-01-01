"""Generate editable SVGs and print-ready vector figures."""
import json
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np
from study.run import OUT

FIG=Path("study/figures")
FIG.mkdir(exist_ok=True)
plt.rcParams.update({"font.size":8,"axes.spines.top":False,"axes.spines.right":False,
                     "svg.fonttype":"none","pdf.fonttype":42,"axes.grid":True,
                     "grid.alpha":.18,"axes.axisbelow":True})
colors=["#006B72","#BD4E2A","#375B9B","#643670","#697781","#B18B23"]
def save(fig,key):
    fig.tight_layout()
    for ext in ["pdf","svg"]:
        fig.savefig(FIG/(key+"."+ext),bbox_inches="tight")
    plt.close(fig)

def diagram(name,rows):
    fig,ax=plt.subplots(figsize=(7,1.0*len(rows)))
    ax.set(xlim=(0,1),ylim=(0,len(rows)))
    ax.axis("off")
    for j,row in enumerate(rows):
        y=len(rows)-j-.5
        for k,label in enumerate(row):
            x=(k+.5)/len(row)
            node=ax.text(x,y,label,ha="center",va="center",color=colors[j%4],fontsize=9,
                    bbox=dict(boxstyle="round,pad=.6",fc="white",ec=colors[j%4]))
            if k:
                ax.annotate("",(x,y),(x-1/len(row),y),
                            arrowprops=dict(arrowstyle="->",color=colors[j%4],
                                            patchA=prev,patchB=node.get_bbox_patch()))
            prev=node.get_bbox_patch()
    save(fig,name)

def diagrams():
    diagram("path",[["JSBSim\nAircraft","Sensor suite\nAHRS, GNSS, IAS","Navigation\n44 or 49 values","Controller\nfive actions"],
        ["Host replay","Serial link","ESP32-S3\nCPU or SPI","Action reply"],
        ["Simulated truth","Route scorer","Paired episodes","Flight metrics"]])
    diagram("control",[["Path curvature","Bank feedforward\n+ course and offset","Roll PD\n+ climb PI","PID commands"],
        ["Path preview","L1 intercept","Energy and\nbalance PI","L1 + TECS"],
        ["Measured state","44 features or\n49 with memory","Two tanh layers","Clipped PPO"],
        ["Teacher outputs","Action MSE","Student weights","FP32 actor"]])
    diagram("silicon",[["Float weights","Layer scaling","Rounded codes","Packed image"],
        ["Byte RAM","Signed shift-add","32-bit sum","tanh table\nor output clip"],
        ["SPI 0x49","D input bytes","Wait clocks","0xA5 and\nfive codes"]])
    fig,ax=plt.subplots(figsize=(5,1.9))
    ax.plot([0,10],[0,0],color=colors[0],lw=2)
    ax.plot([3,3],[0,2],"--",color=colors[1])
    ax.annotate("",(5,2.6),(3,2),arrowprops=dict(arrowstyle="->"))
    ax.scatter([3,6,10],[2,0,0],color=[colors[1],colors[0],colors[0]])
    for x,y,t in [(3.1,1,"cross-track error"),(2,2.35,"aircraft"),(5.2,2.5,"ground track"),
                  (5,-.55,"preview"),(8.4,-.55,"destination"),(.1,-.55,"reference route")]:
        ax.text(x,y,t)
    ax.set(xlim=(-.3,10.5),ylim=(-.8,3))
    ax.axis("off")
    save(fig,"navigation")

def plots():
    data=json.loads((OUT/"screen.json").read_text())
    hist=json.loads((OUT/"history.json").read_text())
    fig,axes=plt.subplots(1,2,figsize=(7,2.6))
    for i,d in enumerate([44,49]):
        w=32 if d==44 else 16
        curves=np.array([hist[f"d{d}_w{w}_s{s}"] for s in range(4,9)])
        mean=curves.mean(0)
        band=2.776*curves.std(0,ddof=1)/np.sqrt(5)
        x=np.arange(1,31)
        axes[0].plot(x,mean,color=colors[i],label=f"{d} inputs, width {w}")
        axes[0].fill_between(x,np.maximum(mean-band,1e-6),mean+band,color=colors[i],alpha=.17)
        r=[e for e in data if e["inputs"]==d and e["fmt"]=="int8" and e["seed"]==1]
        axes[1].plot([e["width"] for e in r],[e["bram"] for e in r],"o-",color=colors[i],label=f"{d} inputs")
    axes[0].set(yscale="log",xlabel="Epoch",ylabel="Training action MSE")
    axes[1].axhline(4096,color="black",ls="--",label="4096 bytes")
    axes[1].set(xlabel="Hidden width",ylabel="Logical memory (bytes)")
    for ax in axes:ax.legend(frameon=False)
    save(fig,"training")
    summary=json.loads((OUT/"dev_summary.json").read_text())
    fig,axes=plt.subplots(1,2,figsize=(7,2.6))
    for i,d in enumerate([44,49]):
        for j,fmt in enumerate(["fp32","int16","int8"]):
            r=[e for e in data if e["inputs"]==d and e["fmt"]==fmt and e["dev"]]
            x=sorted(set(e["params"] for e in r))
            ys=[[summary[e["id"]]["ct_rms_m"] for e in r if e["params"]==n] for n in x]
            axes[i].plot(x,np.mean(ys,axis=1),"o-",color=colors[j],ms=3,label=fmt.upper())
        axes[i].set(title=f"{d} inputs",xlabel="Student parameters",ylabel="Mean cross-track RMS (m)")
        axes[i].legend(frameon=False)
    save(fig,"tracking")
    names=["CurvFF_PID","L1_TECS","PPO_Base","F1_Standalone_FT","F2_Standalone_Scratch","F3_Residual_5Seed"]
    labels=["PID","L1 + TECS","Original","Fine-tuned","Scratch","Residual"]
    fig=plt.figure(figsize=(7,3.2))
    ax=fig.add_subplot(121,projection="3d")
    bx=fig.add_subplot(122)
    for j,name in enumerate(names):
        n,e,h,ct=np.load(OUT/f"final-{name}-112000.npz")["xyz"].T
        ax.plot(e,n,h,color=colors[j],lw=1)
        bx.plot(np.arange(len(ct))*.2,ct,color=colors[j],label=labels[j],lw=.85)
    ax.set(xlabel="East (m)",ylabel="North (m)",zlabel="Altitude (m)")
    from matplotlib.ticker import MaxNLocator
    for axis in (ax.xaxis,ax.yaxis,ax.zaxis):
        axis.set_major_locator(MaxNLocator(4))
    ax.tick_params(labelsize=6)
    bx.set(xlabel="Simulation time (s)",ylabel="Signed path error (m)")
    bx.legend(frameon=False,ncol=2,fontsize=7)
    save(fig,"flight")
    rows=list(csv.DictReader((OUT/"final_episodes.csv").open()))
    fig,ax=plt.subplots(figsize=(6.8,2.6))
    previous=np.zeros(6)
    for j,cause in enumerate(["completed","insufficient_time","terminal_altitude","destination_acceptance","viol:","other_incomplete"]):
        counts=np.array([sum(r["controller"]==name and r["noncomp_cause"].startswith(cause) for r in rows) for name in names])
        if counts.sum():
            ax.barh(labels,counts,left=previous,color=colors[j],label=cause.replace("_"," ").replace("viol:","envelope"))
            previous+=counts
    ax.legend(loc="center left",bbox_to_anchor=(1, .5),frameon=False)
    ax.set_xlabel("Independent missions (count)")
    save(fig,"outcomes")

if __name__=="__main__":
    diagrams()
    plots()
