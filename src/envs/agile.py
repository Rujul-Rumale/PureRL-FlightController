"""Simulation-only REV8 agility profiles. No additional policy sensors."""
import math
import numpy as np
from .coordinates import Frame, Route, unit, sample_route, TAU


def mission(rng,cfg):
    stage=cfg["drill"]
    if stage==9:
        route,_=sample_route(rng,{**cfg,"vertical":True,"distance_km":[[3,8],[8,15],[15,30]],
                                  "distance_weights":[.25,.35,.4]})
        return route.spec
    origin=[float(rng.uniform(-52,52)),float(rng.uniform(-175,175))]
    frame=Frame(*origin)
    chi=rng.uniform(-math.pi,math.pi)
    u=unit(chi)
    side=int(rng.choice([-1,1]))
    h=float(rng.uniform(230,360))
    cmd=[]
    name=["","energy","climb","descent","turn","helix","eight","intercept","recovery"][stage]
    spec=dict(version=3,origin=origin,start=frame.geo(0j,h),commands=cmd,family=name)
    def line(d,z):cmd.append(dict(type="LINE",to=frame.geo(u*d,z)))
    if stage in (4,5,6):
        radius=float(rng.uniform(26,42) if stage==4 else rng.uniform(50,95))
        center=side*1j*u*radius
        arc=dict(type="FIGURE8" if stage==6 else "ORBIT",center=frame.geo(center,h),
                 direction="CW" if side==1 else "CCW",radius_m=radius,laps=2)
        if stage==6:arc["second_center"]=frame.geo(-center,h)
        cmd.append(arc)
        if stage>=5:
            dh=min(18.,TAU*radius*.021)*side
            spec["vertical_profile"]=[[0,h],[.25,h+dh],[.5,h],[.75,h-dh],[1,h]]
    elif stage==7:
        p=0j
        for i in range(6):
            p+=unit(chi+side*(-1)**i*(.45 if i else 0))*rng.uniform(190,310)
            cmd.append(dict(type="WAYPOINT",to=frame.geo(p,h+(i%2)*5)))
    elif stage in (2,3):
        # A short burst followed by a steady segment to restore airspeed.
        change=float(rng.uniform(2,3.3) if stage==2 else -rng.uniform(3,5))
        line(180,h)
        line(210,h+change)
        line(430,h+change)
        line(430+max(110,abs(change)*26),h)
        line(820,h)
    else:
        line(1050,h)
    return spec


def compile_route(spec):
    route=Route(spec,13,35,11,agile=True)
    # Sliding burst allowance, shared across contiguous short legs.
    budget=0.
    for leg in route.legs:
        rate=leg.slope*13
        cap=.60 if rate>=0 else 1.19
        if abs(rate)>cap:
            budget+=leg.length/11
            if budget>3.01 or (leg.k and abs(rate)>.8):
                raise ValueError("Shorten the burst or lengthen the altitude transition")
        else:
            budget=max(0.,budget-leg.length/66)
    return route


def limits(ias,bank):
    # IAS-based kinetic head spread over three seconds. Bank reduces usable reserve.
    head=(ias**2-9.5**2)/19.6133
    fraction=max(0.,min(1.,1-abs(bank)/.8))
    up=min(1.45,.6+max(0.,head)/3)*fraction
    down=min(2.3,1.19+max(0.,14-ias)*.32)*(.7+.3*fraction)
    return up,down


def diagnostics(env,s):
    nz=float(env._adapter._fdm["accelerations/Nz"])
    alpha=math.degrees(s.alpha_rad)
    motors=[float(env._adapter._fdm["fcs/"+k+"-input"]) for k in ("left","right")]
    # Interpolate existing 3S static points. Provisional 5 Ah pack.
    amps=sum(float(np.interp(x,[0,.5,.75,1],[0,1.8,5.2,10])) for x in motors)
    env._ah+=amps*env._adapter.dt_ctrl_s/3600
    margin=min(8-alpha,alpha+12)
    penalties=dict(alpha_margin=-.8*max(0.,2-margin)**2,
        load_margin=-.6*max(0.,abs(nz-1)-.55)**2,
        speed_margin=-.5*max(0.,9.35-s.ias_mps,s.ias_mps-14.5)**2,
        reserve=-.2*max(0.,env._ah-4)**2)
    return penalties,dict(alpha_deg=alpha,stall_margin_proxy_deg=margin,load_g=nz,
        estimated_amps=amps,estimated_wh=11.1*env._ah,remaining_fraction=max(0.,1-env._ah/5))
