"""Local-only live classroom trainer. All model paths are managed by this application."""
import os,sys
from pathlib import Path
BASE=Path(__file__).resolve().parent
os.chdir(BASE)
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
OUT=BASE/'results'/('classroom' if __name__=='__main__' else 'diagnostic')
OUT.mkdir(exist_ok=True,parents=True)
os.environ['MPLCONFIGDIR']=str(OUT/'mpl')
import json,math,time,threading,traceback,webbrowser,re
from http import HTTPStatus
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv,VecNormalize
from websockets.sync.server import serve
from websockets.exceptions import ConnectionClosed
from src.envs import FixedWingEnv,agile
from src.envs.coordinates import Route
from src.rl.trainer import build_ppo_model
from src.rl.policies import extract_deterministic_actor
from scripts import rev8_live as studio

torch.set_num_threads(1)
def read(p):return json.loads(Path(p).read_text())
def config(ag=True):return read("configs/training/rev8_"+("agile" if ag else "altitude")+".json")
def environment(ag=True):
    c=config(ag)
    return FixedWingEnv(**{k+"_path":c[k] for k in ("aircraft_config","sensor_config","stages_config","reward_config")})
def public(state):
    return json.dumps(state,default=lambda x:x.item(),allow_nan=False)
def checkpoint_list():
    choices={k:Path('checkpoints')/k for k in ('agile','baseline')}
    saves=sorted((p.parent for p in OUT.glob('[0-9]*/info.json')),key=lambda p:p.name,reverse=True)
    if saves:choices['last']=saves[0]
    choices.update({p.name:p for p in saves})
    choices.update({p.name:p for p in OUT.glob('import_*') if (p/'info.json').exists()})
    return choices
def model_options():
    options={}
    for key,path in checkpoint_list().items():
        try:
            info=read(path/'info.json')
        except FileNotFoundError:
            # Autosaves can expire between directory enumeration and this read.
            continue
        options[key]={k:v for k,v in info.items() if k in
            ('steps','stage','validation','experimental','passed','source','inherited')}
    return options

def save_json(p,v):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(public(v))
    tmp.replace(p)

def row(info):
    s=info['sim_state']
    nav=info['navigation']
    return [s.north_m,s.east_m,s.altitude_sl_m,s.ias_mps,s.roll_rad,s.pitch_rad,s.yaw_rad,s.sim_time_s,
        info['cross_track_err_m'],*nav['motors'],nav['aileron'],*[x/25 for x in nav['tail_deg']],
        nav['alt_ref_m'],nav['climb_mps'],nav['climb_ref_mps'],math.degrees(s.alpha_rad),
        nav.get('load_g'),nav.get('estimated_wh'),nav.get('stall_margin_proxy_deg'),
        *nav['wind_ne_down_mps'][:2]]

class Model:
    def __init__(self,module,label):
        self.module=module
        self.name=label
        self.observation_space=type('Shape',(),{'shape':(44,)})
    def predict(self,obs,deterministic=True):
        return self.module.predict_action(obs),None

class Lab:
    def __init__(self):
        self.thread=None
        self.paused=False
        self.stop=False
        self.speed=1
        self.save_requested=False
        self.save_name=''
        self.current=None
        self.frame={}
        self.meta={'phase':'Ready'}
        self.net={}
        self.selected=0
        self.history=[]
        self.line=[]
        self.lock=threading.Lock()
        self.logs=[]
    def model(self,key):
        if key=='feedback':return None
        if key=='current':
            if self.current is None:raise ValueError("No training snapshot yet")
            return self.current
        path=checkpoint_list()[key]
        info=read(path/'info.json')
        if key.startswith('import_'):
            return self.numeric(read(path/'actor.json'),key)
        return Model(extract_deterministic_actor(PPO.load(path/'model.zip',device='cpu')),key+' / '+str(info['steps'])+' steps')
    def numeric(self,packet,key):
        if packet["schema"]!="rev8-44x5-v2":raise ValueError("Incompatible actor schema")
        from src.rl.policies import ClippedActorMLP
        from torch import nn
        net=ClippedActorMLP([nn.Linear(44,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,5),nn.Hardtanh()])
        params={k:torch.tensor(v,dtype=torch.float32) for k,v in packet["weights"].items()}
        if not all(torch.isfinite(t).all() for t in params.values()):raise ValueError("Nonfinite weights")
        net.load_state_dict(params)
        return Model(net.eval(),key)
    def start(self,m):
        with self.lock:
            if self.thread and self.thread.is_alive():raise ValueError("Stop this run before starting another")
            self.paused=self.stop=False
            self.frame={};self.history=[];self.logs=[];self.net={};self.current=None
            self.thread=threading.Thread(target=self.train,args=(m,),daemon=True)
            self.thread.start()
    def train(self,m):
        vec=None
        try:
            self.meta={'phase':'Loading'}
            self.weights=[]
            mode=m.get('mode','agile')
            resume=mode=='resume'
            source=checkpoint_list().get('last' if resume else mode)
            info=read(source/'info.json') if source else {}
            if resume and not source:raise ValueError("No classroom save available")
            course=info['course'] if resume else mode
            c=config(course=='agile')
            n=info['workers'] if resume else int(m.get('workers',4))
            if n not in (2,4,8):raise ValueError('Select 2, 4 or 8 workers')
            phases=c['phases']
            if course=='full':phases=phases+config(True)['phases']
            first=info['phase_index'] if resume else (min(len(info.get('passed',[])),len(phases)-1) if course=='baseline' else 0)
            self.idx=first
            self.course=course
            c['ppo_params'].update(n_steps=128,batch_size=128,n_epochs=3)
            self.seed=int(info.get('seed',int(time.time())%100000))
            self.round=int(info.get('round',0))
            vec=DummyVecEnv([lambda i=i:Agent(self,i,course=='agile') for i in range(n)])
            self.envs=vec.envs
            self.phases=phases[:1] if course=="fresh" else phases
            self.new_round()
            if resume:
                vec=VecNormalize.load(str(source/'model.vecnormalize.pkl'),vec)
                model=PPO.load(source/'model.zip',env=vec,device='cpu')
                self.history=info['history']
            else:
                vec=VecNormalize(vec,norm_obs=False,norm_reward=True,gamma=c['ppo_params']['gamma'])
                model=build_ppo_model(c,vec,self.seed)
                if source:model.policy.load_state_dict(PPO.load(source/'model.zip',device='cpu').policy.state_dict())
            self.base=info.get('inherited',info.get('steps',0))
            if not resume and info.get('base'):
                parent=re.search(r"step_(\d+)",info['base'])
                if parent:self.base+=int(parent[1])
            self.meta=dict(phase='Training',workers=n,course=course,inherited=self.base,
                           steps=model.num_timesteps,updates=info.get('updates',0),episodes=info.get('episodes',0),
                           stage=self.stage,round=self.round,validation=info.get('validation','Pending'))
            self.meta.update(stage_index=self.idx+1,stages=len(self.phases))
            self.publish(model)
            observer=Observe(self)
            self.since=info.get('since',0)
            self.streak=info.get('streak',0)
            self.run_id=info.get('run_id',time.time_ns())
            while not self.stop:
                self.hold(model)
                if self.stop:break
                self.meta['phase']='Training'
                observer.deadline=time.monotonic()
                model.learn(n*128,callback=observer,reset_num_timesteps=False,progress_bar=False)
                self.meta['steps']=model.num_timesteps
                if self.stop:break
                self.meta['updates']+=1
                self.since+=n*128
                self.publish(model)
                if all(a.finished for a in self.envs):
                    self.meta['phase']='Validation'
                    self.validate()
                    if self.stop:break
                    self.new_round()
                    model._last_obs=None
                self.save(model)
            self.save(model,True)
            self.meta['phase']='Stopped and saved'
        except Exception as exc:
            traceback.print_exc()
            self.meta['phase']='Error: '+str(exc)
            (OUT/'error.txt').write_text(traceback.format_exc())
        finally:
            if vec:vec.close()
    def hold(self,model):
        while self.paused and not self.stop:
            self.meta['phase']='Paused'
            if self.save_requested:self.save(model,True)
            time.sleep(.08)
        if not self.stop:self.meta['phase']='Training' 
    def new_round(self):
        self.round+=1
        self.stage=self.phases[self.idx]['stage_id']
        if self.course=='full' and self.stage.startswith('A'):
            for a in self.envs:
                if not a._agile:
                    # Switch to the agile task definitions without replacing the vector environment.
                    other=environment(True)
                    a._stages_cfg=other._stages_cfg
                    a._mission_cfg=other._mission_cfg
                    a._rewards=other._rewards
                    a._agile=True
                    other.close()
        first=self.envs[0]
        first.reset(seed=self.seed+self.round,options={'stage_id':self.stage,'mission':{'exact_start':True}})
        self.spec=first._mission.spec if first._mission else None
        self.line=first._mission.points[:,:3].tolist() if first._mission else []
        for a in self.envs:
            a.finished=False
            a.episode=0
        self.meta.update(stage=self.stage,round=self.round,stage_index=self.idx+1,stages=len(self.phases))
    def validate(self):
        # Short classroom probe, separate from research qualification.
        from src.rl.curriculum import evaluate_policy_on_stage,CurriculumManager
        phase=self.phases[self.idx]
        env=environment(self.stage.startswith('A'))
        try:
            metrics,_=evaluate_policy_on_stage(env,self.current.module.predict_action,self.stage,[8601,8602])
        finally:env.close()
        result=CurriculumManager(self.phases,[]).check_gate(self.stage,phase['gate'],metrics)
        self.streak=self.streak+1 if result.passed else 0
        self.meta['validation']='Class probe '+('passed' if result.passed else ', '.join(result.reasons))
        if self.streak>=2 and self.idx+1<len(self.phases):
            self.idx+=1
            self.since=self.streak=0
    def publish(self,model):
        self.current=Model(extract_deterministic_actor(model),'Live update '+str(self.meta['updates']))
        self.weights=[m.weight.detach().numpy().round(4).tolist() for m in self.current.module.net if isinstance(m,torch.nn.Linear)]
    def save(self,model,manual=False):
        manual=manual or self.save_requested
        self.save_requested=False
        tag=('_manual_'+self.save_name).rstrip('_') if manual else '_auto'
        self.save_name=''
        path=OUT/(str(time.time_ns())+tag)
        path.mkdir()
        model.save(path/'model.zip')
        if manual:
            save_json(path/'actor.json',dict(schema='rev8-44x5-v2',weights={
                k:v.tolist() for k,v in self.current.module.state_dict().items()}))
        model.get_vec_normalize_env().save(str(path/'model.vecnormalize.pkl'))
        save_json(path/'info.json',dict(self.meta,phase_index=self.idx,history=self.history[-300:],
            seed=self.seed,since=self.since,streak=self.streak,run_id=self.run_id))
        self.meta['saved']=path.name
        for old in sorted(p for p in OUT.glob('*_auto') if p.name.removesuffix('_auto').isdigit())[:-12]:
            for name in ('info.json','model.zip','model.vecnormalize.pkl'):
                try:(old/name).unlink(missing_ok=True)
                except PermissionError:pass
            try:old.rmdir()
            except OSError:pass

class Agent(FixedWingEnv):
    def __init__(self,lab,index,ag):
        self.lab,self.index=lab,index
        self.episode=0
        self.finished=False
        cfg=config(ag)
        super().__init__(**{k+"_path":cfg[k] for k in ("aircraft_config","sensor_config","stages_config","reward_config")})
    def reset(self,seed=None,options=None):
        lab=self.lab
        self.ret=0.
        if options is not None:return super().reset(seed=seed,options=options)
        self.episode+=1
        i=self.index%4
        setting=self._stages_cfg[lab.stage]
        setting.update(wind_mode='steady' if i==3 else 'calm',max_steady_wind_mps=1.25 if i==3 else 0.)
        mission={'exact_start':True,'start_offset':[(0,0),(9,0),(0,5),(-8,-2)][i],'heading_offset_deg':0}
        if lab.spec:mission['plan']=lab.spec
        seed=lab.seed+lab.round+1000*self.index+100*self.episode
        if lab.stage=='S1_attitude':
            seed=lab.seed+lab.round
            setting['init_roll_offset_deg']=[0,4,8,7][i]
            setting['init_pitch_offset_deg']=[0,2,3,4][i]
        obs,info=super().reset(seed=seed,options={'stage_id':lab.stage,'mission':mission})
        return obs,info

    def step(self,action):
        obs,r,done,timeout,info=super().step(action)
        self.ret+=r
        info['episode_total']=self.ret
        return obs,r,done,timeout,info

class Observe(BaseCallback):
    def __init__(self,lab):
        super().__init__()
        self.lab=lab
        self.last=0.
    def _on_rollout_end(self):
        self.lab.meta['phase']='Updating PPO'
    def _on_step(self):
        lab=self.lab
        if lab.paused:
            lab.hold(self.model)
            self.deadline=time.monotonic()
        if lab.stop:return False
        infos=self.locals['infos']
        for i,(a,inf) in enumerate(zip(lab.envs,infos)):
            # DummyVecEnv auto-resets before invoking the callback.
            value=sum(inf['reward_components'].values())
            if self.locals['dones'][i]:
                a.finished=True
                lab.meta['episodes']+=1
                reason=', '.join(inf['envelope_violations']) or ('Completed' if inf['route_completed'] else 'Time limit')
                event=dict(complete=inf["route_completed"],agent=i+1,reason=reason,reward=round(inf['episode_total'],2),step=self.num_timesteps,
                    stage=lab.stage,success=not inf['envelope_violations'],elapsed=inf['sim_state'].sim_time_s)
                lab.logs=(lab.logs+[event])[-8:]
                lab.history=(lab.history+[event])[-300:]
                with (OUT/'episodes.jsonl').open('a') as f:f.write(public(event)+'\n')
        now=time.monotonic()
        if now-self.last>.05 or any(self.locals['dones']):
            self.last=now
            idx=min(lab.selected,len(infos)-1)
            layers=[]
            with torch.no_grad():
                x=torch.tensor(self.model._last_obs[idx])
                layers.append(x.tolist())
                for layer in lab.current.module.net:
                    x=layer(x)
                    if isinstance(layer,(torch.nn.Tanh,torch.nn.Hardtanh)):layers.append(x.tolist())
            lab.net=layers
            lab.meta['steps']=self.num_timesteps
            lab.frame=dict(seq=self.num_timesteps,states=[row(k) for k in infos[:4]],
                scores=[float(k['episode_total']) for k in infos[:4]],
                rewards=[round(sum(k['reward_components'].values()),2) for k in infos[:4]],
                components=infos[idx]['reward_components'])
        if lab.speed:
            self.deadline+=.02/lab.speed
            time.sleep(max(0,min(.1,self.deadline-time.monotonic())))
        else:self.deadline=now
        return True

lab=Lab()
def compare(ws,msg):
    route=studio.compile_plan(msg["data"],agile_mode=True)
    keys=msg["models"]
    if not 1<=len(keys)<=3:raise ValueError("Select one to three policies")
    sims=[]
    try:
        for key in keys:
            env=environment()
            env._stages_cfg["S7_waypoints"].update(wind_mode="calm",max_steady_wind_mps=0.,randomize_hardware=False)
            obs,info=env.reset(seed=801,options=dict(stage_id="S7_waypoints",mission=dict(
                plan=route.spec,exact_start=True,heading_offset_deg=0,target_ias=msg.get("ias",11))))
            sims.append(dict(env=env,obs=obs,info=info,actor=lab.model(key),trim=env._prev_action,
                theta=env._last_state.pitch_rad,ints=[0.,0.],status="Flying",values=np.zeros(5),count=0,peak=0.))
        ws.send(public(dict(line=route.points[:,:3].tolist(),models=keys)))
        while any(c['status']=='Flying' for c in sims):
            for c in sims:
                for _ in range(8):
                    if c['status']!='Flying':break
                    env=c['env']
                    a=c['actor'].predict(c['obs'])[0] if c['actor'] else studio.feedback(
                        env._last_state,c['info']['ref'],c['ints'],c['theta'],c['trim'])
                    c['obs'],_,done,timeout,inf=env.step(a)
                    c['info']=inf
                    s=inf['sim_state']
                    c['count']+=1
                    c['peak']=max(c['peak'],abs(math.degrees(s.roll_rad)))
                    c['values']+=np.array([inf['cross_track_err_m']**2,(s.altitude_sl_m-inf['ref'].alt_sl_ref_m)**2,
                        (s.ias_mps-inf['ref'].ias_ref_mps)**2,max(map(abs,inf['navigation']['tail_deg']))>24.99,1])
                    if done or timeout:c['status']=', '.join(inf['envelope_violations']) or ('Completed' if inf['route_completed'] else 'Timeout')
            ws.send(public(dict(states=[row(c['info']) for c in sims],metrics=[
                [c['status'],*np.sqrt(c['values'][:3]/c['count']),c['peak'],c['values'][3]*100/c['count'],
                 c['info']['navigation']['estimated_wh']] for c in sims])))
            time.sleep(.035)
    finally:
        for c in sims:c['env'].close()

def handle(ws):
    try:
        if ws.request.path=='/live':return studio.session(ws,None,lab.model)
        last=None
        measured=time.monotonic()
        cpu=time.process_time()
        steps=lab.meta.get("steps",0)
        while True:
            try:m=json.loads(ws.recv(timeout=.05))
            except TimeoutError:m={}
            op=m.get('op')
            if op=='compare':return compare(ws,m)
            if op=='start':lab.start(m)
            if op=='pause':lab.paused=not lab.paused
            if op=='stop':lab.stop=True
            if op=='save':
                lab.save_name=re.sub('[^A-Za-z0-9_-]','',str(m.get('name','')))[:24]
                lab.save_requested=True
            if op=='import':
                try:
                    packet=m['packet']
                    lab.numeric(packet,'test')
                    directory=OUT/('import_'+str(time.time_ns()))
                    directory.mkdir()
                    save_json(directory/'actor.json',packet)
                    save_json(directory/'info.json',dict(steps=0,validation='Imported actor, unverified'))
                    op='models'
                except Exception as exc:
                    ws.send(public(dict(error='Import failed: '+str(exc))))
                    continue
            if op=='speed':lab.speed=float(m['value']) if m['value'] in [0,.5,1,2,5] else 1
            if op=='select':lab.selected=max(0,min(int(m['value']),3))
            key=(lab.meta.get('updates'),lab.meta.get('round'),lab.meta.get('saved'),lab.meta.get('course'))
            elapsed=time.monotonic()-measured
            if elapsed>2:
                import ctypes
                counters=(ctypes.c_size_t*12)()
                counters[0]=ctypes.sizeof(counters)
                ok=ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.windll.kernel32.GetCurrentProcess(),
                    ctypes.byref(counters),ctypes.sizeof(counters))
                current=lab.meta.get("steps",0)
                lab.meta.update(cpu=round(100*(time.process_time()-cpu)/elapsed/(os.cpu_count() or 1)),
                        ram=round(counters[2]/1048576) if ok else 0,sps=max(0,round((current-steps)/elapsed)))
                measured,cpu,steps=time.monotonic(),time.process_time(),current
            msg=dict(meta=lab.meta,frame=lab.frame,layers=lab.net,events=lab.logs)
            if last!=key or op=='models':
                msg.update(line=lab.line,history=lab.history,weights=getattr(lab,'weights',[]),
                    options=model_options())
                last=key
            ws.send(public(msg))
    except ConnectionClosed:pass
    except Exception as exc:
        traceback.print_exc()
        try:ws.send(public(dict(error=str(exc))))
        except ConnectionClosed:pass

def page(conn,req):
    if req.path in ('/stream','/live'):return
    if req.path in ('/','/display.js','/screen.css','/portable.js'):
        file=BASE/'dashboard'/('index.html' if req.path=='/' else req.path[1:])
        response=conn.respond(HTTPStatus.OK,file.read_text(encoding='utf8'))
        del response.headers['Content-Type']
        response.headers['Content-Type']={'.js':'text/javascript','.html':'text/html','.css':'text/css'}[file.suffix]+'; charset=utf-8'
        return response
    return studio.page(conn,req)

if __name__=='__main__':
    if '--check' in sys.argv:
        env=environment()
        o,_=env.reset(seed=82,options=dict(stage_id="A1_energy"))
        for k in ('baseline','agile'):
            env.step(lab.model(k).predict(o)[0])
        env.close()
        print('PASS | JSBSim + PyTorch CPU + both policy files',sys.executable)
        sys.exit()
    for port in range(8840,8860):
        origin=f'http://127.0.0.1:{port}'
        try:
            server=serve(handle,'127.0.0.1',port,origins=[origin],process_request=page)
            break
        except OSError:continue
    else:raise RuntimeError("Ports 8840-8859 busy")
    with server:
        print(origin,flush=True)
        if '--auto' in sys.argv:
            lab.start(dict(mode='resume' if 'last' in checkpoint_list() else 'agile',workers=4))
        if '--quiet' not in sys.argv:webbrowser.open(origin)
        try:server.serve_forever()
        except KeyboardInterrupt:
            lab.stop=True
            if lab.thread:lab.thread.join(timeout=15)

