"""Derive the device tables and resource figures from tool reports."""
import json
from study.run import OUT
from study.tables import write,label
from study.figures import plt,save,colors

def main():
    synth=json.loads((OUT/"synthesis.json").read_text())
    builds=json.loads((OUT/"builds.json").read_text())
    if len(builds)!=14 or len(synth)!=8:
        raise RuntimeError("Incomplete device matrix")
    write("compiled",[[label(r["model"]),r["board"],f'{r["program_bytes"]:,}',f'{r["global_bytes"]:,}']
                      for r in builds])
    rows=[]
    fig,axes=plt.subplots(1,3,figsize=(7,2.2))
    for i,d in enumerate([44,49]):
        family=[s for s in synth if s["inputs"]==d]
        widths=[s["width"] for s in family]
        clocks=[int(s["parity"].split()[-1].rstrip(".")) for s in family]
        for s,n in zip(family,clocks):
            assert s["parity"].startswith("PASS 35")
            rows.append([str(x) for x in (d,s["width"],s["bytes"],s["banks"],s["lut5"],s["ff"],n)])
        for ax,values in zip(axes,[[s["lut5"] for s in family],[s["banks"] for s in family],
                                   [n/4000 for n in clocks]]):
            ax.plot(widths,values,color=colors[i],marker=["o","s"][i],ms=4,
                    mfc="white" if i==1 else colors[i],ls=["-","--"][i],label=f"{d} inputs")
            ax.set(xticks=widths,xlabel="Hidden width")
    axes[0].set_ylabel("Generic 5-LUT count")
    axes[0].legend(frameon=False,fontsize=7)
    axes[1].set(ylabel="512-byte banks",ylim=(0,8.5))
    axes[1].axhline(8,color="#333333",ls=":",lw=.8)
    axes[2].set(ylabel="Wire time at 4 MHz (ms)",ylim=(0,10.5))
    axes[2].axhline(10,color="#333333",ls=":",lw=.8)
    save(fig,"resources")
    write("banked",rows)

if __name__=="__main__": main()
