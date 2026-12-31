"""Test compiled controller kernels on the same 32 recorded frames."""
import os
import shutil
import tempfile
import subprocess
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from study.export import export,vectors
from study.network import predict,MODELS,FORMATS,OUT
from study.run import ev
from scripts.paper.pid_rev8 import REV8CascadedPID
from src.controllers.l1_tecs import ClassicalL1TECS,L1TECSConfig

CPP=r'''
#include <stdio.h>
#include "infer.h"
int main(){
    rev8::Classical pid,tecs;
    for(int i=0;i<32;i++){
        float y[15];
        const float *x=samples+i*D,*aux=sensors+4*i;
        if(!rev8::infer(x,y)) return 1;
        pid.step(false,x,aux,y+5);
        tecs.step(true,x,aux,y+10);
        for(float v:y) printf("%.9g ",v);
    }
}
'''

def check(d,fmt):
    path=MODELS/("d44_w32_s4.npz" if d==44 else "d49_w16_s4.npz")
    x,aux=vectors(d)
    with tempfile.TemporaryDirectory(dir="study") as td:
        tmp=Path(td)
        export(path,fmt,tmp/"model.h")
        shutil.copy("study/bench/infer.h",tmp)
        (tmp/"check.cpp").write_text(CPP)
        zig=Path(".rev8tools/compiler/ziglang/zig.exe")
        cmd=[str(zig),"c++","-nostdlib++"] if zig.exists() else [os.getenv("CXX","g++")]
        exe=tmp/"check.exe"
        subprocess.run([*cmd,"-std=c++17","-O2",str(tmp/"check.cpp"),"-o",str(exe)],check=True)
        got=np.fromstring(subprocess.check_output([str(exe)],text=True),sep=" ",dtype=np.float32).reshape(32,15)
    pid=REV8CascadedPID(use_differential_assist=False)
    l1=ClassicalL1TECS(L1TECSConfig(**json.loads(ev.L1_CFG_PATH.read_text())))
    pid.reset_calibrated()
    l1.reset_calibrated()
    expected=[]
    for row,(vg,ias,climb,ay) in zip(x,aux):
        m=SimpleNamespace(roll_rad=np.arctan2(row[0],row[1]),pitch_rad=np.arctan2(row[2],row[3]),
            p_rad_s=row[4]*np.pi,q_rad_s=row[5]*np.pi,r_rad_s=row[6]*np.pi,ground_speed_mps=vg,
            ias_mps=ias,climb_rate_mps=climb,ay_mps2=ay)
        expected.append(pid.compute_action_from_obs(row,m)+l1.compute_action_from_obs(row,m))
    ref=np.column_stack((predict(path,fmt)(x),expected)).astype(np.float32)
    errors=np.abs(got-ref).reshape(32,3,5).max(axis=(0,2))
    assert errors.max()<2e-5 and (fmt=="fp32" or errors[0]==0),errors
    return errors.tolist()

if __name__=="__main__":
    results={}
    for d in [44,49]:
        for fmt in FORMATS:
            results[f"{d}_{fmt}"]=check(d,fmt)
            print(d,fmt,results[f"{d}_{fmt}"],flush=True)
    (OUT/"parity.json").write_text(json.dumps(results,indent=2))
