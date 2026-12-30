"""REV8 simulation-only burst/recovery screening with unchanged envelope."""
import csv
import math
from dataclasses import replace
from pathlib import Path
import numpy as np
from src.sim import JSBSimAdapter

def measure(sim,v,bank,rate):
    s,t=sim.reset_cruise_trim(vc_kts=v/.51444444)
    u=t.trim_action
    base=s.pitch_rad
    rows=[]
    reason=[]
    for i in range(900):
        r=rate if 250<=i<400 else 0
        b=math.radians(bank if i<400 else 0)
        target=base+.069*r+.033*(r+s.vd_mps)+.23*s.roll_rad**2
        cmd=replace(u,aileron=np.clip(1.5*(b-s.roll_rad)-.27*s.p_rad_s,-1,1),
            elevator=np.clip(u.elevator+2*(s.pitch_rad-target)+.4*s.q_rad_s,-1,1),
            rudder=.18*s.r_rad_s,throttle=np.clip(u.throttle+.35*r+.45*(v-s.ias_mps)+.42*b*b,-1,1))
        s=sim.step(cmd)
        rows.append([-s.vd_mps,s.ias_mps,math.degrees(s.alpha_rad),sim._fdm["accelerations/Nz"],
                     math.degrees(s.roll_rad),s.altitude_sl_m])
        reason=sim.check_airborne_envelope(s)
        if reason:break
    a=np.array(rows)
    burst=a[250:400]
    return dict(ias=v,bank=bank,requested=rate,actual=burst[:,0].mean() if len(burst) else None,
        min_ias=a[:,1].min(),max_ias=a[:,1].max(),min_alpha=a[:,2].min(),max_alpha=a[:,2].max(),
        min_g=a[:,3].min(),max_g=a[:,3].max(),peak_bank=abs(a[:,4]).max(),end_vs=a[-1,0],
        recovery_loss=a[399,5]-min(a[399:,5]) if len(a)>399 else None,
        violation=",".join(reason),recovered=not reason and abs(a[-1,0])<.25 and abs(v-a[-1,1])<.35)
if __name__=="__main__":
    sim=JSBSimAdapter.from_config_file("configs/aircraft/rev8_22.json")
    with Path("reports/rev8/bursts.csv").open("w",newline="") as f:
        for v in [11,10,12]:
            for bank in [0,25,35,40,45]:
                for rate in [0,1,1.5,2,3,-1.5,-2,-3,-4]:
                    result=measure(sim,v,bank,rate)
                    if not f.tell():
                        writer=csv.DictWriter(f,fieldnames=result)
                        writer.writeheader()
                    writer.writerow(result)
                f.flush()
