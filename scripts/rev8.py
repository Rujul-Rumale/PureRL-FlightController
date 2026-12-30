"""Generate twin models, performance tables and training inputs."""
from pathlib import Path
import math, json, csv
from dataclasses import replace
import numpy as np
import matplotlib.pyplot as plt
from src.sim import JSBSimAdapter
from src.sim.propulsion import EstimatedPropulsionMap
from scripts.build_uav_rev7_sim import build

out=Path('reports/rev8')
out.mkdir(parents=True,exist_ok=True)
def save(path,data):
    Path(path).write_text(json.dumps(data,indent=2)+'\n')
def read(path):
    return json.loads(Path(path).read_text())
def table(name,rows):
    with (out/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def configure(trim):
    e=read('configs/environment/coordinate_curriculum.json')
    e['observation_schema']='rev8-40x5-v1'
    e['missions'].update(cruise_mps=11,design_speed_mps=13,design_bank_deg=25,
        randomize_hardware=False,cross_track_offset_m=10,heading_offset_deg=10,
        distance_km=[[2,4],[4,8],[8,14]],radius_range_m=[80,155],spiral_change_m=[6,16],slalom_leg_m=500)
    stages=e['stages']
    for (name,s),duration in zip(stages.items(),[75,120,160,200,300,360,600,600]):
        wind=name.startswith(('S2b','S4','S5','S6','S7'))
        s.update(episode_s=duration,cruise_alt_choices_m=[200,250],wind_mode='steady' if wind else 'calm',
            max_steady_wind_mps=1.5 if wind else 0,allow_gusts=False)
        if name.startswith('S2'):
            s.update(init_heading_offset_deg=10,init_cross_track_m=10)
    stages['S1_attitude'].update(init_roll_offset_deg=8,init_pitch_offset_deg=3,ref_roll_max_deg=6,ref_pitch_max_deg=3)
    stages['S3_level_flight'].update(init_alt_offset_m=3,init_ias_offset_mps=.2)
    stages['S4_combined_refs'].update(min_alt_step_m=4,alt_step_m=10,ias_min_kts=20.6,ias_max_kts=22)
    stages['S5_coordinated_turns'].update(turn_radius_min_m=85,turn_radius_max_m=145)
    stages['S6_geometric_paths'].update(radius_min_m=85,radius_max_m=145,design_speed_mps=13,design_bank_deg=25)
    stages['S7_waypoints']['wp_accept_radius_m']=12
    save('configs/environment/rev8.json',e)
    r=read('configs/reward/uav_rev7_v2b.json')
    r.update(reward_version='rev8-1')
    r['weights'].update(imbalance=.18,power=.08,saturation=1.5)
    r['scales'].update(trim_elevator=trim.elevator,recovery_max_climb_mps=.5)
    save('configs/reward/rev8.json',r)
    t=read('configs/training/ppo_uav_rev7_2kg_v2b.json')
    t.update(aircraft_config='configs/aircraft/rev8_22.json',reward_config='configs/reward/rev8.json',
        stages_config='configs/environment/rev8.json',seed=80,phases=read('configs/training/ppo_curriculum.json')['phases'])
    t['policy_arch']['init_action_bias']=[0,trim.elevator,0,trim.throttle,0]
    for phase in t['phases']:
        phase.update(requires_gust_gate=False,min_steps=196608,max_steps=983040)
        if phase['stage_id'].startswith(('S6','S7')):
            phase['gate']['min_route_completion_rate']=.9
        if phase['stage_id'].startswith(('S5','S6')):
            phase['gate']['max_alt_rms_m']=4
        for k,v in [('max_ct_rms_m',10),('max_alt_rms_m',4),('max_ias_rms_mps',.6)]:
            if k in phase['gate']:
                phase['gate'][k]=v
    save('configs/training/rev8.json',t)

def main():
    motor=EstimatedPropulsionMap('configs/aircraft/uav_rev7_propulsion.json','3S','lower')
    fig,ax=plt.subplots(2,3,figsize=(15,8))
    curves=[]
    for u in [.5,.65,.75,.85,1]:
        v=np.arange(0,18,.25)
        forces=[2*motor.estimate(u,x).thrust_n for x in v]
        ax[0,0].plot(v,forces,label=f'{u:.0%}')
        curves.extend(dict(throttle=u,tas=x,net_N=y) for x,y in zip(v,forces))
    table('forces',curves)
    sensitivity=[]
    for mass in [2.,2.2,2.4]:
        for clmax in [.9,1.05,1.2]:
            for bank in [0,15,25,35]:
                load=1/math.cos(math.radians(bank))
                stall=math.sqrt(2*mass*9.80665*load/(1.225*.478258*clmax))
                sensitivity.append(dict(kg=mass,CLmax=clmax,bank_deg=bank,stall_equivalent_mps=stall,
                    radius_at_11TAS_m=11**2/(9.80665*math.tan(math.radians(bank))) if bank else None))
    table('stall_turns',sensitivity)
    table('sensitivity',[dict(voltage=volts,local_flow_mps=flow,thrust_N=2*motor.estimate(1,flow,1.202,volts).thrust_n,
        wing_lift_factor=1+.508/2.286*(wash**2-1),assumed_slipstream_speed_ratio=wash)
        for volts in [10.5,11.1,12.6] for flow in [10,11,12] for wash in [1,1.1,1.2]])
    rows=[]
    dynamics=[]
    for mass in [2.,2.2,2.4,None]:
        if mass:
            build('3S',mass)
        name=f'rev8_{round(mass*10)}' if mass else 'uav_rev7_3s'
        a=JSBSimAdapter.from_config_file('configs/aircraft/'+name+'.json')
        group=[]
        for v in np.arange(9.,16.1,.25):
            try:
                st,tr=a.reset_cruise_trim(h_sl_ft=200/.3048,vc_kts=v/.51444444444)
            except RuntimeError:
                continue
            u=(tr.trim_action.throttle+1)/2
            n=2 if mass else 1
            power=n*motor.estimate(u,st.tas_mps).electrical_power_w
            excess=n*motor.estimate(1,st.tas_mps,1.202).thrust_n-st.thrust_n
            drag=st.thrust_n*math.cos(tr.alpha_rad)
            weight=(mass or 2.2)*9.80665
            group.append(dict(model=name,ias=v,tas=st.tas_mps,alpha=math.degrees(tr.alpha_rad),throttle=u,
                tail_deg=25*tr.trim_action.elevator,drag_N=drag,lift_N=weight-st.thrust_n*math.sin(tr.alpha_rad),
                useful_W=drag*st.tas_mps,electrical_W=power,amps=power/11.1,
                climb_est_mps=excess*st.tas_mps/weight,minutes_per_Ah_80pct=48*11.1/power,
                radius25_m=st.tas_mps**2/(9.80665*math.tan(math.radians(25)))))
        rows+=group
        for axis,key in zip(ax.flat[1:],['throttle','tail_deg','drag_N','climb_est_mps','electrical_W']):
            axis.plot([r['ias'] for r in group],[r[key] for r in group],label=name)
        for case in ['level','aileron','rudder','elevator']+(['differential','loss_left','loss_right','bank25'] if mass else []):
            st,tr=a.reset_cruise_trim(h_sl_ft=200/.3048,vc_kts=11/.51444444444)
            cmd=tr.trim_action
            if mass==2.2 and case=='level':
                configure(cmd)
            if case.startswith('loss'):
                a._fdm['fcs/'+case[5:]+'-health']=0
            elif case not in ['level','bank25']:
                cmd=replace(cmd,**{case:getattr(cmd,case)+.15})
            low=200
            for _ in range({'level':6000,'bank25':1500}.get(case,25)):
                if case=='bank25':
                    cmd=replace(cmd,aileron=1.4*(.43633-st.roll_rad)-.25*st.p_rad_s)
                st=a.step(cmd)
                low=min(low,st.altitude_sl_m)
                if a.check_airborne_envelope(st):
                    break
            dynamics.append(dict(model=name,case=case,seconds=st.sim_time_s,bank=math.degrees(st.roll_rad),
                delta_h=st.altitude_sl_m-200,loss_m=200-low,ias=st.ias_mps,p=st.p_rad_s,q=st.q_rad_s,r=st.r_rad_s,
                violations=','.join(a.check_airborne_envelope(st))))
    table('trim',rows)
    table('response',dynamics)
    for axis,title in zip(ax.flat,['Twin thrust (N) vs TAS','Throttle fraction','Tail trim (deg)','Drag (N)','Excess power climb estimate (m/s)','Input power estimate (W)']):
        axis.set(title=title,xlabel='TAS (m/s)' if axis==ax[0,0] else 'IAS (m/s)')
        axis.grid(alpha=.2)
        axis.legend(fontsize=8)
    fig.suptitle('REV 8  •  3S lower estimate  /  200 m MSL  /  airborne trim solutions only')
    fig.tight_layout()
    fig.savefig(out/'performance.png',dpi=160)

if __name__=='__main__':
    main()
