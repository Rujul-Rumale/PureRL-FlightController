"""Compare deployed observation construction and five commands on a deterministic sensor trace."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace
import numpy as np
from study.network import MODELS,OUT,predict
from study.export import export
from src.envs.fixed_wing_env import FixedWingEnv
from src.rl.goal_env_wrapper import REV8GoalWrapper

CPP=r'''
#include <stdio.h>
#include "policy_runner.hpp"
int main(){
    nfwa::PolicyRunner policy;
    nfwa::ActuatorOutputs prev{}, action{};
    float z[29];
    for(int t=0;t<256;t++){
        for(auto &v:z) if(scanf("%f",&v)!=1) return 2;
        nfwa::RawSensorFrame s{};
        s.roll_rad=z[0];s.pitch_rad=z[1];s.yaw_rad=z[2];
        s.p_rad_s=z[3];s.q_rad_s=z[4];s.r_rad_s=z[5];s.ay_mps2=z[6];
        s.ias_mps=z[7];s.alt_sl_m=z[8];s.climb_rate_mps=z[9];
        s.ground_track_rad=z[10];s.ground_speed_mps=z[11];
        s.imu_ok=s.baro_ok=s.airspeed_ok=s.gnss_ok=true;
        nfwa::GuidanceRef r{};
        r.track_active=r.alt_active=r.wp_active=true;
        r.track_ref_rad=z[12];r.alt_sl_ref_m=z[13];r.ias_ref_mps=z[14];
        r.cross_track_err_m=z[15];r.curvature_ref_inv_m=z[16];r.wp_dist_m=z[17];
        r.climb_ref_mps=z[18];r.gradient_8s=z[19];
        for(int j=0;j<9;j++) r.mission_preview[j]=z[20+j];
        float x[44];
        if(t%128==0){policy.reset();prev={};}
        nfwa::build_observation_vec(s,r,prev,x);
        if(!policy.step(x,s,action)) return 3;
        for(float v:x) printf("%.9g ",v);
        printf("%.9g %.9g %.9g %.9g %.9g\n",action.aileron,action.elevator,
               action.rudder,action.throttle,action.differential);
        prev=action;
    }
}
'''

def check(d):
    path=MODELS/("d44_w32_s4.npz" if d==44 else "d49_w16_s4.npz")
    shape=(256,29)
    x=np.random.default_rng(421).uniform(-1,1,shape)
    x[:,7:20]=x[:,7:20]*[2,4,2,3,3,3,3,1,45,.05,900,1,.12]+[11,200,0,0,11,0,200,11,0,0,1000,0,0]
    x=x.astype(np.float32)
    with tempfile.TemporaryDirectory(dir="study") as td:
        tmp=Path(td)
        headers=tmp/"embedded/esp_idf/main"
        headers.mkdir(parents=True)
        for file in Path("embedded/esp_idf/main").glob("*.hpp"):
            shutil.copy(file,headers)
        shutil.copy("embedded/common/protocol.h",headers)
        bench=tmp/"study/bench"
        bench.mkdir(parents=True)
        shutil.copy("study/bench/infer.h",bench)
        export(path,"int8",bench/"model.h")
        (headers/"test.cpp").write_text(CPP)
        zig=Path(".rev8tools/compiler/ziglang/zig.exe")
        cmd=[str(zig),"c++"] if zig.exists() else [os.getenv("CXX","g++")]
        exe=tmp/"test.exe"
        subprocess.run([*cmd,"-std=c++17","-O2",str(headers/"test.cpp"),"-o",str(exe)],check=True)
        packet=" ".join(format(v,".9g") for v in x.ravel())
        result=np.fromstring(subprocess.check_output([str(exe)],text=True,input=packet),
                             sep=" ",dtype=np.float32).reshape(256,49)
    cfg=json.loads(Path("configs/aircraft/rev8_22.json").read_text())
    dummy=SimpleNamespace(_adapter=SimpleNamespace(_cfg=cfg),_mission_cfg=True,_vertical=True,_twin=True)
    w=object.__new__(REV8GoalWrapper)
    w._dt=.02
    w.anti_windup=True
    infer=predict(path,"int8")
    errors=[]
    for t,(z,row) in enumerate(zip(x.astype(float),result)):
        if t%128==0:
            w._last_exec_u=np.zeros(5)
            w._ct_int=w._alt_int=w._ias_int=0.
        m=SimpleNamespace(**dict(zip(("roll_rad","pitch_rad","yaw_rad","p_rad_s","q_rad_s","r_rad_s",
            "ay_mps2","ias_mps","altitude_sl_m","climb_rate_mps","ground_track_rad","ground_speed_mps"),z[:12])))
        r=SimpleNamespace(att_active=False,turn_active=False,wp_active=True,alt_active=True,track_active=True,
            track_ref_rad=z[12],alt_sl_ref_m=z[13],ias_ref_mps=z[14],cross_track_err_m=z[15],
            curvature_ref_inv_m=z[16],wp_dist_m=z[17],climb_ref_mps=z[18],gradient_8s=z[19])
        prev=SimpleNamespace(**dict(zip(("aileron","elevator","rudder","throttle","differential"),w._last_exec_u)))
        obs=FixedWingEnv._observation(dummy,m,r,prev,z[20:])
        errors.append(float(np.max(abs(obs-row[:44]))))
        if d==49:
            obs=np.concatenate((obs,w._compute_memory_vec(obs,m)))
        w._last_exec_u=infer(obs)
        np.testing.assert_array_equal(row[44:],w._last_exec_u)
    assert max(errors)<2e-5
    return dict(steps=len(errors),max_observation_error=max(errors),action_mismatches=0)

if __name__=="__main__":
    results={d:check(d) for d in [44,49]}
    print(results)
    (OUT/"observer.json").write_text(json.dumps(results,indent=2))


