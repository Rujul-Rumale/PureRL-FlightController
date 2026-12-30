"""Local-only WGS84 mission editor with JSBSim telemetry."""
import argparse, json, math, time
from pathlib import Path
from http import HTTPStatus
from websockets.http11 import Response
from websockets.datastructures import Headers
from websockets.sync.server import serve
from websockets.exceptions import ConnectionClosed
from src.envs.coordinates import Frame, Route, wrap
from src.envs.fixed_wing_env import FixedWingEnv

def compile_plan(data, agile_mode=False):
    def build(spec):
        if agile_mode:
            from src.envs.agile import compile_route
            route=compile_route(spec)
            route.duration_s=route.length_m/11*1.35
            return route
        return Route(spec,13,25,11)
    if 'commands' in data:
        return build(data)
    frame=Frame(*data['origin'])
    start=complex(0)
    cmds=[]
    for item in data['items']:
        p=complex(item['n'],item['e'])
        alt=item['alt']
        kind=item['kind']
        def fix(x):
            return frame.geo(x,alt)
        if kind in ('LINE','WAYPOINT','SURVEY'):
            cmd=dict(type=kind,to=fix(p))
            if kind=='SURVEY':
                cmd.update(side='right',passes=item['laps'],spacing_m=item['radius']*2)
            cmds.append(cmd)
            start=p
        else:
            r=item['radius']
            sign=1 if item['direction']=='CW' else -1
            d=p-start
            if abs(d)<=r:
                raise ValueError('Move the orbit center more than one radius from the preceding fix')
            # Tangent entry from previous fix.
            length=math.sqrt(abs(d)**2-r*r)
            heading=d/complex(length,sign*r)
            start=start+length*heading
            cmds.append(dict(type='LINE',to=fix(start)))
            cmd=dict(type=kind,exit_tangent=True,center=fix(p),radius_m=r,direction=item['direction'],laps=item['laps'])
            if kind=='FIGURE8':
                cmd.update(second_center=fix(2*start-p))
            if kind=='HOLD':
                cmd.update(straight_m=2*r)
            if kind=='SPIRAL':
                cmd.update(end_alt_m=item['end'])
            cmds.append(cmd)
    return build(dict(version=3,origin=data['origin'],start=frame.geo(0j,200),commands=cmds))

def page(conn,request):
    web=Path(__file__).with_name("rev8_web")
    parts=Path("models/rev8/parts")
    assets={"/"+p.name:p for folder in (web,parts) for p in folder.iterdir()
            if p.suffix in (".js",".css",".json",".stl",".html")}
    if request.path in assets:
        file=assets[request.path]
        body=file.read_bytes()
        mime={".js":"text/javascript",".css":"text/css",".html":"text/html",".json":"application/json"}
        return Response(200,"OK",Headers({"Content-Type":mime.get(file.suffix,"application/octet-stream"),
                        "Content-Length":str(len(body)),"Cache-Control":"no-cache"}),body)
    if request.path=='/':
        response=conn.respond(HTTPStatus.OK,(web/'index.html').read_text(encoding='utf8'))
        del response.headers['Content-Type']
        response.headers['Content-Type']='text/html; charset=utf-8'
        return response
    if request.path!='/live':
        return conn.respond(HTTPStatus.NOT_FOUND,'Unknown path')

def feedback(st,ref,integrals,theta,trim,legacy=False):
    course=wrap(ref.track_ref_rad-st.ground_track_rad)
    bank=math.atan(st.ground_speed_mps**2*ref.curvature_ref_inv_m/9.81)+1.25*course-.017*ref.cross_track_err_m
    bank=max(-.44,min(.44,bank))
    if legacy:
        target=theta+max(-.075,min(.075,.014*(ref.alt_sl_ref_m-st.altitude_sl_m)+.022*st.vd_mps))
        power=trim.throttle+.26*(11-st.ias_mps)+.25*bank**2
    else:
        rate=ref.climb_ref_mps
        err=rate+st.vd_mps
        integrals[0]=max(-.16,min(.16,integrals[0]+.00032*err))
        integrals[1]=max(-.30,min(.30,integrals[1]+.001*(ref.ias_ref_mps-st.ias_mps)))
        target=theta+max(-.2,min(.2,.065*rate+.032*err+integrals[0]+.23*st.roll_rad**2))
        power=trim.throttle+.35*rate+.45*(ref.ias_ref_mps-st.ias_mps)+.42*bank**2+integrals[1]
    return [1.5*(bank-st.roll_rad)-.27*st.p_rad_s,trim.elevator+2*(st.pitch_rad-target)+.4*st.q_rad_s,
            .18*st.r_rad_s,power,0.]

def session(ws,policy,selector=None):
    legacy=policy is not None and policy.observation_space.shape==(40,)
    cfg=json.loads(Path('configs/training/rev8.json' if legacy else 'configs/training/rev8_altitude.json').read_text())
    if selector:cfg=json.loads(Path('configs/training/rev8_agile.json').read_text())
    env=FixedWingEnv(**{k+'_path':cfg[k] for k in ('aircraft_config','sensor_config','reward_config','stages_config')})
    env._stages_cfg["S7_waypoints"].update(wind_mode="calm",max_steady_wind_mps=0.,randomize_hardware=False)
    running=False
    active=None
    rate=1
    try:
        while True:
            begin=time.monotonic()
            try:
                msg=json.loads(ws.recv(timeout=0 if running else None))
                op=msg['op']
                if op in ('preview','start','apply'):
                    route=compile_plan(msg['data'],agile_mode=bool(selector))
                    if selector and op=='start':
                        next_policy=selector(msg.get('model','agile'))
                        target=float(msg.get('ias',11))
                        if not 10<=target<=12:raise ValueError("IAS must be between 10 and 12")
                        policy=next_policy
                    if not legacy and not selector:
                        if any(not -1.19<=leg.slope*13<=.6 for leg in route.legs):
                            raise ValueError("Lengthen this leg or reduce altitude change (0.60 up, 1.19 down at 13 m/s)")
                        route.duration_s=route.length_m/11*1.35
                    if op=='start':
                        integrals=[0.,0.]
                        obs,info=env.reset(seed=801,options={'stage_id':'S7_waypoints','mission':{'plan':route.spec,'heading_offset_deg':0,'exact_start':True,'target_ias':target if selector else None}})
                        if selector:env._custom_speed=target
                        active=route
                        trim=env._prev_action
                        theta=env._last_state.pitch_rad
                        running=True
                    if op=='apply':
                        if not active: raise ValueError('Start a flight first')
                        cursor=max(env._truth_nav.s,env._measured_nav.s)
                        i=active.index_at(cursor)+1
                        if (route.spec['origin']!=active.spec['origin'] or route.legs[:i]!=active.legs[:i]
                            or route.length_m<=cursor or route.required[:env._truth_nav.next_required]!=active.required[:env._truth_nav.next_required]):
                            raise ValueError('The change affects a flown or current leg. Edit a later waypoint.')
                        env._truth_nav.mission=env._measured_nav.mission=env._mission=active=route
                        env._max_steps=env._step_count+round((route.length_m-cursor)/11*1.35*50)
                    ws.send(json.dumps(dict(plan=route.spec,line=route.points[:,:3].tolist(),heading=route.legs[0].chi,revision=msg.get('revision'),length=route.length_m,
                        seconds=route.duration_s,mode=('PPO / '+(policy.name if selector else Path(args.model).stem)) if policy else 'REV8 / vertical feedback',event=op)))
                elif op=='pause': running=False
                elif op=='resume': running=bool(active)
                elif op=='reset': running=False; active=None
                elif op=='rate': rate=max(1,min(16,int(msg['rate'])))
            except TimeoutError:
                pass
            except (KeyError,TypeError,ValueError,RuntimeError,ArithmeticError,IndexError) as exc:
                ws.send(json.dumps(dict(error=str(exc),revision=msg.get('revision'))))
            if not running: continue
            for _ in range(2*rate):
                st=env._last_state
                ref=info['ref']
                if policy:
                    act=policy.predict(obs,deterministic=True)[0]
                else:
                    act=feedback(st,ref,integrals,theta,trim)
                obs,_,done,trunc,info=env.step(act)
                if done or trunc:
                    active=None
                    running=False
                    break
            s=info['sim_state']
            ws.send(json.dumps(dict(state=[s.north_m,s.east_m,s.altitude_sl_m,s.ias_mps,s.roll_rad,s.pitch_rad,s.yaw_rad,
                s.sim_time_s,info['cross_track_err_m'],*info['navigation']['motors'],
                *[float(env._adapter._fdm["fcs/"+name]) for name in ("aileron-total","tail-right","tail-left")],
                info["ref"].alt_sl_ref_m,-s.vd_mps,info["ref"].climb_ref_mps],status='Flying' if running else
                'Complete' if info['route_completed'] else ', '.join(info['envelope_violations']) or 'Time limit')))
            time.sleep(max(0.,.04-(time.monotonic()-begin)))
    except ConnectionClosed:
        pass
    finally:
        env.close()

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--model')
    ap.add_argument('--port',type=int,default=8787)
    args=ap.parse_args()
    policy=None
    if args.model:
        from stable_baselines3 import PPO
        policy=PPO.load(args.model,device='cpu')
        if policy.observation_space.shape not in ((40,),(44,)) or policy.action_space.shape!=(5,):
            raise ValueError('Expected a REV 8 40 or 44-input, 5-output policy')
    origin=f'http://127.0.0.1:{args.port}'
    print(origin,flush=True)
    with serve(lambda ws:session(ws,policy),'127.0.0.1',args.port,process_request=page,
               origins=[origin]) as server:
        server.serve_forever()
