"""Plot only recorded measurements. Skip unavailable hardware comparisons."""
import csv
import json
import numpy as np
from study.figures import plt,save,colors
from study.run import OUT


def frontier(points):
    # All costs decrease in the preferred direction.
    a=np.asarray(points,float)
    if a.ndim!=2 or not np.isfinite(a).all():
        raise ValueError("finite cost matrix required")
    return [i for i,p in enumerate(a) if not np.any(np.all(a<=p,axis=1)&np.any(a<p,axis=1))]


def main():
    with (OUT/"hardware.csv").open() as f:
        rows=[r for r in csv.DictReader(f) if int(r["n"])>=10000]
    models={r["id"]:r for r in json.loads((OUT/"screen.json").read_text())}
    flights=json.loads((OUT/"final_summary.json").read_text())
    groups=sorted({(r["board"],r["mode"]) for r in rows if r["mode"] in ("SPI","software")})
    if not groups:
        print("No board measurements available")
        return
    fig,axes=plt.subplots(1,2,figsize=(7,2.9))
    frontier_rows=[]
    for j,(board,mode) in enumerate(groups):
        sub=[r for r in rows if (r["board"],r["mode"])==(board,mode) and r["model"] in flights]
        if not sub:continue
        points=[(models[r["model"]]["storage"],float(r["p99_us"]),flights[r["model"]]["ct_rms_m"]) for r in sub]
        idx=frontier(points)
        frontier_rows.extend(sub[i] for i in idx)
        c=colors[j%len(colors)]
        axes[0].scatter([models[r["model"]]["params"] for r in sub],[p[1] for p in points],
                        color=c,label=board+" "+mode)
        for i,(size,t,error) in enumerate(points):
            axes[1].scatter(t,error,s=10+size/150,color=c,marker="o" if i in idx else "x")
    axes[0].set(xlabel="Parameters",ylabel="99th percentile (us)")
    axes[0].legend(frameon=False)
    axes[1].set(xlabel="99th percentile (us)",ylabel="Cross-track RMS (m)")
    save(fig,"hardware")
    (OUT/"frontier.json").write_text(json.dumps(frontier_rows,indent=2))
    routed=[r for r in rows if r["mode"]=="SPI" and r["routed"]=="yes"]
    if routed:
        fig,ax=plt.subplots(figsize=(7,3))
        x=np.arange(len(routed))
        ax.bar(x-.18,[100*int(r["logic_used"])/int(r["logic_total"]) for r in routed],.36,label="Logic")
        ax.bar(x+.18,[100*int(r["bram_bits"])/32768 for r in routed],.36,label="Block RAM")
        ax.set_xticks(x,[r["model"] for r in routed],rotation=30,ha="right")
        ax.set_ylabel("Used capacity (%)")
        ax.legend()
        save(fig,"utilization")


if __name__=="__main__":main()
