"""Build live and final reports from real REV8 checkpoints."""
import argparse
import csv
import gzip
import json
from pathlib import Path
import sys
import subprocess
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scripts.rev8_campaign import ROOT,CONFIG
from scripts.rev8_live import compile_plan,feedback
from src.envs import FixedWingEnv
from src.envs.coordinates import Route,FAMILIES

OUT=Path("reports/rev8/altitude")
CFG=json.loads(CONFIG.read_text())

def table(name,rows):
    if not rows:return
    with (OUT/(name+".csv")).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader()
        w.writerows(rows)

def progress():
    rows=[json.loads(line) for line in (ROOT/'validation_history.jsonl').read_text().splitlines() if line]
    table("progress",rows)
    failures=[]
    for r in rows:
        path=ROOT/f"validation_{r['actual_steps']:010d}.json.gz"
        if not path.exists():continue
        summary=OUT/(path.stem.split('.')[0]+".csv")
        if not summary.exists():
            with gzip.open(path,"rt") as f: result=json.load(f)
            table(summary.stem,result["metrics"]["episodes"])
        with summary.open() as f:
            for e in csv.DictReader(f):
                failures.append(dict(step=r["actual_steps"],stage=r["stage_id"],**e))
    table("episodes",failures)
    fig,axes=plt.subplots(4,2,figsize=(14,12),sharex=True)
    for ax,keys in zip(axes.flat,[['mean_return'],['survival_rate','route_completion_rate'],['mean_roll_rmse_deg','mean_pitch_rmse_deg'],
        ['mean_ct_rms_m'],['mean_alt_rms_m','up_alt_rms_m','down_alt_rms_m'],['mean_ias_rms_mps'],['vs_rms_mps'],['saturation']]):
        for k in keys:
            ax.plot([r['actual_steps'] for r in rows],[r.get(k,np.nan) for r in rows],'.-',label=k)
        for r in rows:
            if r['gate_passed']:ax.axvline(r['actual_steps'],color='green',alpha=.4)
        ax.legend(fontsize=8)
        ax.grid(alpha=.2)
    fig.suptitle('REV8   /   Seed 81   /   '+rows[-1]['stage_id']+'   /   green lines mark promotion')
    fig.supxlabel('PPO transitions')
    fig.tight_layout()
    fig.savefig(OUT/'progress.png')
    plt.close(fig)
    return rows

def fly(env,target,actor,legacy=False):
    route=compile_plan(dict(origin=[10,76],items=[dict(kind='LINE',n=n,e=0,alt=target) for n in (440,660)]))
    obs,info=env.reset(seed=801,options=dict(stage_id='S7_waypoints',mission=dict(plan=route.spec,exact_start=True,heading_offset_deg=0)))
    theta=env._last_state.pitch_rad
    trim=env._prev_action
    integrals=[0.,0.]
    points=[]
    while True:
        act=actor(obs) if actor else feedback(env._last_state,info['ref'],integrals,theta,trim,legacy)
        obs,_,done,timeout,info=env.step(act)
        s=info['sim_state']
        nav=info['navigation']
        if env._step_count%10==0 or done or timeout:
            points.append(dict(t=s.sim_time_s,n=s.north_m,e=s.east_m,alt_m=s.altitude_sl_m,
                roll_deg=np.degrees(s.roll_rad),pitch_deg=np.degrees(s.pitch_rad),yaw_deg=np.degrees(s.yaw_rad),
                ias_mps=s.ias_mps,ct_m=info['cross_track_err_m'],alt_ref=nav['alt_ref_m'],
                climb=nav['climb_mps'],rate=nav['climb_ref_mps'],right=nav['tail_deg'][0],left=nav['tail_deg'][1],
                power=np.mean(nav['motors']),sat=max(map(abs,nav['tail_deg']))>=24.99))
        if done or timeout:break
    ep=dict(seed=801,route_completed=info['route_completed'] and not info['envelope_violations'],
            violations=info['envelope_violations'],target=target,final_alt=points[-1]['alt_m'],
            rms=float(np.sqrt(np.mean([(x['alt_ref']-x['alt_m'])**2 for x in points]))))
    return ep,dict(points=points,plan=route.spec)

def reward_chart(rows):
    totals=[]
    for row in rows:
        path=ROOT/f"validation_{row['actual_steps']:010d}.json.gz"
        with gzip.open(path,'rt') as f:
            tracks=json.load(f)['trajectories']
        samples=[p['reward_components'] for t in tracks for p in t['points']]
        keys=sorted(set().union(*(p.keys() for p in samples)))
        totals.append(dict(step=row['actual_steps'],stage=row['stage_id'],
                           **{k:sum(s.get(k,0.) for s in samples)/len(samples) for k in keys}))
    table("reward_means",totals)
    fig,axes=plt.subplots(3,1,figsize=(14,10),sharex=True)
    for ax,labels in zip(axes,[["att_tracking","alt_tracking","alt_recovery","ias_tracking","cross_track","track_direction"],
                               ["ctrl_effort","ctrl_slew","saturation","power","rate_damping","imbalance"],
                               ["tecs_energy","tecs_balance","safe_bank_margin","sideslip_damping"]]):
        for key in labels:
            ax.plot([t["step"] for t in totals],[t.get(key,0.) for t in totals],".-",label=key)
        ax.grid(alpha=.2)
        ax.legend(ncol=3)
    fig.suptitle("REV8 validation reward components / means over recorded samples")
    fig.tight_layout()
    fig.savefig(OUT/"rewards.png")
    plt.close(fig)


def compare(checkpoint=None):
    env=FixedWingEnv(**{k+'_path':CFG[k] for k in ('aircraft_config','sensor_config','reward_config','stages_config')})
    env._stages_cfg["S7_waypoints"].update(wind_mode="calm",max_steady_wind_mps=0.,randomize_hardware=False)
    methods={'Original feedback':None,'Vertical feedback':None}
    if checkpoint:
        methods['PPO']=actor(checkpoint)
    fig,axes=plt.subplots(5,3,figsize=(16,12),sharex='col')
    table_rows=[]
    for j,target in enumerate([220,180,200]):
        axes[0,j].set_title(str(target)+' m target')
        for label,fn in methods.items():
            ep,track=fly(env,target,fn,label=='Original feedback')
            table_rows.append(dict(controller=label,**ep))
            pts=track['points']
            table(label.replace(' ','_')+'_'+str(target),pts)
            for i,key in enumerate(['alt_m','climb','ias_mps','right','power']):
                ax=axes[i,j]
                ax.plot([p['t'] for p in pts],[p[key] for p in pts],label=label)
                ax.set_ylabel(['MSL (m)','Climb (m/s)','IAS (m/s)','Right tail (deg)','Throttle'][i])
                ax.grid(alpha=.25)
                if i==0 and label=='Vertical feedback':
                    ax.plot([p['t'] for p in pts],[p['alt_ref'] for p in pts],'k--',label='Reference')
        axes[-1,j].set_xlabel('Time (s)')
    axes[0,0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT/'comparison.png')
    plt.close(fig)
    table('comparison',table_rows)
    env.close()

def actor(path):
    from stable_baselines3 import PPO
    from src.rl.policies import extract_deterministic_actor
    return extract_deterministic_actor(PPO.load(path,device='cpu')).predict_action

def video(folder,items):
    from src.reporting.flight_3d import render_clip,join
    clips=[]
    frames=0
    directory=OUT/folder
    directory.mkdir(exist_ok=True)
    for name,ep,track,steps in items:
        track['reference_ne_alt']=Route(track['plan'],13,35 if name.startswith('A') else 25,11,agile=name.startswith('A')).points[:,:3]
        case=dict(track=track,episode=ep,title=name,run="REV8 twin",stage="S7",steps=steps,aircraft="rev8")
        path=directory/f"{len(clips):04d}.mp4"
        speed=max(5,round(track['points'][-1]['t']/45))
        frames+=render_clip(path,case,playback=speed,height=1080)
        clips.append(path)
    if clips:join(clips,directory/(folder+'.mp4'),frames)

def learning(rows):
    env=FixedWingEnv(**{k+'_path':CFG[k] for k in ('aircraft_config','sensor_config','reward_config','stages_config')})
    env._stages_cfg['S7_waypoints'].update(wind_mode='calm',max_steady_wind_mps=0.,randomize_hardware=False)
    try:
        for row in rows:
            steps=row['actual_steps']
            ep,track=fly(env,220,actor(ROOT/'checkpoints'/f'rollout_{steps:010d}.zip'))
            yield row['stage_id']+'   /   20 m climb',ep,track,steps
    finally:env.close()

def acceptance(manifest,checkpoint):
    from src.rl.parallel_eval import make_eval_pool,evaluate_parallel
    from src.rl.curriculum import CurriculumManager
    manager=CurriculumManager(CFG['phases'],[])
    accepted=True
    episodes=[]
    cases=[]
    with make_eval_pool(CFG['eval_workers']) as pool:
        for i,phase in enumerate(CFG['phases']):
            stage=phase['stage_id']
            if i<9:
                seeds=CFG['val_seeds']
            else:
                seeds=list(range(9100+25*(i-9),9125+25*(i-9)))
                CFG['eval_stage_options'][stage]={str(seed):dict(mission=dict(
                    families=[FAMILIES[j%len(FAMILIES)]],held_out=True)) for j,seed in enumerate(seeds)}
            result,tracks=evaluate_parallel(pool,checkpoint,CFG,stage,seeds,None,i>=9)
            gate=manager.check_gate(stage,phase['gate'],result)
            accepted &= gate.passed
            for ep in result.episodes:episodes.append(dict(stage=stage,gate=gate.passed,**ep))
            if tracks:
                with gzip.open(OUT/(stage+'.json.gz'),'wt') as f:json.dump(dict(metrics=result.to_dict(),trajectories=tracks),f)
                for ep,track in zip(result.episodes,tracks):
                    cases.append((stage+' / '+ep['mission_family'],ep,track,manifest['history'][-1]['actual_steps']))
            table('acceptance',episodes)
    (OUT/'acceptance.json').write_text(json.dumps(dict(accepted=accepted,checkpoint=str(checkpoint)),indent=2))
    families=[]
    for family in FAMILIES:
        group=[e for e in episodes if e['stage'].startswith(('S7','S8')) and e['mission_family']==family]
        if group:families.append(dict(family=family,count=len(group),completed=sum(e['route_completed'] for e in group),
            altitude_rms=np.mean([e['alt_rms_m'] for e in group]),kills=sum(not e['survived'] for e in group)))
    table('families',families)
    if accepted:
        with (OUT/'validated_server.log').open('a') as log:
            subprocess.Popen([sys.executable,'-m','scripts.rev8_live','--port','8790','--model',str(checkpoint)],
                stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    video('held_out',cases)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--final',action='store_true')
    parser.add_argument('--preview',action='store_true')
    parser.add_argument('--watch',action='store_true')
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    if args.watch:
        import time
        last=None
        while not (ROOT/"manifest.json").exists():
            path=ROOT/"validation_history.jsonl"
            if path.exists() and path.stat().st_size!=last:
                try:
                    size=path.stat().st_size
                    progress()
                    last=size
                except (OSError,ValueError):
                    pass
            if time.time()-(ROOT/"heartbeat.json").stat().st_mtime>3600:break
            time.sleep(30)
        sys.exit()
    rows=progress()
    reward_chart(rows)
    if args.final:
        manifest=json.loads((ROOT/'manifest.json').read_text())
        stage=rows[-1]['stage_id']
        checkpoint=Path(json.loads((ROOT/f'best_{stage}.json').read_text())['checkpoint'])
        compare(checkpoint)
        if len(manifest['passed_stages'])==len(CFG['phases']):
            acceptance(manifest,checkpoint)
        video('learning',learning(rows))
    else:
        compare()
        if args.preview:video('preview',learning(rows[-1:]))
