"""Visualize observed paired losses against all five prespecified margins."""
import json
import numpy as np
from study.run import OUT
from study.figures import plt,save,colors
from study.tables import label,write


def intervals():
    data=json.loads((OUT/"final_summary.json").read_text())
    names=sorted(n for n in data if n.startswith("d"))
    bounds={f:100*np.array([data[n]["paired"][f] for n in names]) for f in ["lower","loss","upper"]}
    fig,axes=plt.subplots(1,5,figsize=(7.7,2.75),sharey=True)
    for j,(title,limit) in enumerate(zip(["Survival","Completion","Lateral","Height","IAS"],[1,2,10,10,10])):
        ax=axes[j]
        ax.set_title(title,fontsize=9)
        ax.set_xlabel("points" if j<2 else "percent")
        ax.axvline(0,color="#BBC4C9",lw=.75)
        ax.axvline(limit,color="#813534",ls="--",lw=1)
        for i,n in enumerate(names):
            l,v,u=[bounds[k][i,j] for k in ["lower","loss","upper"]]
            ax.plot([l,u],[i,i],lw=1,color=colors[2])
            ax.scatter(v,i,s=22,c=colors[1] if v>limit else colors[0],zorder=4)
        ax.tick_params(axis="both",labelsize=7)
        ax.set_yticks(np.arange(6),[label(n) for n in names])
    axes[0].invert_yaxis()
    save(fig,"margins")
    diagnostics=[]
    for name in ["CurvFF_PID","L1_TECS","PPO_Base","F1_Standalone_FT",
                 "F2_Standalone_Scratch","F3_Residual_5Seed"]+names:
        r=data[name]
        causes=r["causes"]
        categories=[causes.get(k,0) for k in ["completed","destination_acceptance",
                                               "insufficient_time","terminal_altitude"]]
        categories.append(sum(v for k,v in causes.items() if k.startswith("viol:")))
        assert sum(categories)==r["n"]
        diagnostics.append([label(name),*map(str,categories)])
    write("failures",diagnostics)


if __name__=="__main__":
    intervals()
