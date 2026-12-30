"""Closed-loop vertical authority survey and one-second symmetric control pulses."""
import math
import csv
from pathlib import Path
from dataclasses import replace
import numpy as np
from src.sim import JSBSimAdapter

def trial(sim, speed, bank, pulse, rate):
    s,trim=sim.reset_cruise_trim(vc_kts=speed/.51444444)
    u=trim.trim_action
    theta=s.pitch_rad
    roll=math.radians(bank)
    samples=[]
    integral=energy=0.
    for i in range(500 if pulse else 1500):
        err=rate+s.vd_mps
        integral=float(np.clip(integral+.00032*err,-.16,.16))
        energy=float(np.clip(energy+.001*(speed-s.ias_mps),-.3,.3))
        target=theta+.065*rate+.032*err+integral+.23*roll**2
        throttle=u.throttle+.35*rate+.45*(speed-s.ias_mps)+.42*roll**2+energy
        el=u.elevator+2*(s.pitch_rad-target)+.4*s.q_rad_s
        if pulse and i<50:
            el=u.elevator+pulse/25
        cmd=replace(u,aileron=1.5*(roll-s.roll_rad)-.27*s.p_rad_s,
                    throttle=np.clip(throttle,-1,1),elevator=np.clip(el,-1,1),rudder=.18*s.r_rad_s)
        s=sim.step(cmd)
        samples.append([s.ias_mps,-s.vd_mps,math.degrees(s.pitch_rad-theta),
                        sim._fdm['fcs/left-input'],25*sim._fdm['fcs/tail-left'],
                        25*sim._fdm['fcs/tail-right'],math.degrees(s.roll_rad)])
        if sim.check_airborne_envelope(s):break
    a=np.array(samples)
    v,climb,pitch,power,left,right,actual_bank=a[-250:].mean(0)
    stable=(len(a)==1500 and abs(v-speed)<.45 and abs(climb-rate)<.18 and
            abs(actual_bank-bank)<3 and .03<power<.98 and a[-250:,1].std()<.08)
    return dict(speed=speed,bank=bank,pulse=pulse,request=rate,achieved=climb,stable=stable,
        ias=v,min_ias=min(a[:,0]),max_ias=max(a[:,0]),power=power,bank_measured=actual_bank,
        pitch_1s=a[min(len(a),50)-1,2],accel_1s=a[min(len(a),50)-1,1],
        tail_left_1s=a[min(len(a),50)-1,4],tail_right_1s=a[min(len(a),50)-1,5],
        tail_trim=u.elevator*25,recovery_pitch=a[-1,2],final_vspeed=a[-1,1],duration=len(a)/50)

if __name__=='__main__':
    sim=JSBSimAdapter.from_config_file('configs/aircraft/rev8_22.json')
    rows=[trial(sim,11,0,p,0) for p in (-6,-4,-2,-1,1,2,4,6)]
    for speed in (11,10,12):
        for bank in (0,25):
            tests=[trial(sim,speed,bank,0,r/10) for r in (-15,-12,-10,-8,-6,-4,-2,0,2,3,4,5,6,8,10,12)]
            rows.extend(tests)
            print(speed,bank,[round(t['achieved'],3) for t in tests if t['stable']],flush=True)
    with Path('reports/rev8/authority.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
