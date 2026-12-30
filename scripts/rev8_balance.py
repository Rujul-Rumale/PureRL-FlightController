"""Mass moments in g and mm. Residual mass includes ESCs, mounts and wiring."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scripts.rev8 import table,out

def battery(mass,arm,target,fc):
    return (mass*target-140*216.5-100*fc-(mass-690)*arm)/450

def main():
    ap=ArgumentParser()
    ap.add_argument('--arm',type=float,default=360,help='Remaining assembly CG from nose, mm')
    ap.add_argument('--fc',type=float,default=303)
    args=ap.parse_args()
    aero=[]
    for p in Path('models/rev8').glob('*.polar'):
        rows=np.loadtxt(p,skiprows=3,ndmin=2)
        if len(rows)!=3: continue
        for row in rows:
            aero.append(dict(case=p.stem,alpha=row[2],CL=row[6],CD=row[9],CMx=row[21],CMy=row[22],CMz=row[23]))
    table('aerodynamics',aero)
    xref=307.365811
    chord=209.211446
    xle=266.01407
    a=np.loadtxt('models/rev8/full.polar',skiprows=3)
    neutral=xref-chord*np.polyfit(a[:,6],a[:,22],1)[0]
    target=303.0
    print('Neutral, target, MAC %',neutral,target,100*(target-xle)/chord)
    import csv
    nominal=next(float(r['tail_deg']) for r in csv.DictReader((out/'trim.csv').open()) if r['model']=='rev8_22' and r['ias']=='11.0')
    sweep=[]
    for x in np.arange(295,326,1):
        for incidence in [-4,-2,0,2]:
            # Local moment sensitivity, assume incidence = 1.5 times tail control effectiveness.
            correction=(x-target)/chord*.60
            sweep.append(dict(cg_mm=x,margin_pct=(neutral-x)*100/chord,tail_incidence=incidence,
                estimated_trim_deg=nominal+np.degrees(correction/.36)-1.5*incidence))
    table('cg_tail',sweep)
    rows=[]
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    for m in [2000,2200,2400]:
        print(m,battery(m,args.arm,target,args.fc))
        arms=np.arange(310,411,1)
        positions=battery(m,arms,target,args.fc)
        axes[0].plot(arms,positions,label=f'{m} g')
        for x,b in zip(arms,positions):
            rows.append(dict(mass_g=m,residual_arm_mm=x,battery_center_mm=b,fc_mm=args.fc,
                cg_mm=target,shift_per_10mm_battery=4500/m))
    table('battery',rows)
    axes[0].axvline(args.arm,ls=':',color='k')
    axes[0].axhspan(100,235,color='teal',alpha=.1,label='Illustrative battery rail')
    axes[0].set(xlabel='Remaining assembly balance from nose (mm)',ylabel='Battery center from nose (mm)',title='450 g pack · 140 g motors · 100 g FC')
    for i in [-4,-2,0,2]:
        pts=[r for r in sweep if r['tail_incidence']==i]
        axes[1].plot([p['cg_mm'] for p in pts],[p['estimated_trim_deg'] for p in pts],label=f'{i}° incidence')
    axes[1].axvline(target,ls=':',color='k')
    axes[1].set(xlabel='CG from nose (mm)',ylabel='Estimated ruddervator trim (deg)',title='Linear sensitivity only · assumed incidence effectiveness')
    for ax in axes:
        ax.legend(fontsize=8)
        ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(out/'balance.png',dpi=160)

if __name__=='__main__':
    main()
