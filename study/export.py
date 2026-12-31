"""Generate a single-format firmware image and verify the SPI RTL."""
import argparse
from pathlib import Path
import subprocess
import tempfile
import numpy as np
from study.network import layers, FORMATS, MODELS, OUT, LUT16
from src.rl.fpga_actor import TANH_ROM, FixedActor, quantize_obs

RTL = Path("study/rtl").resolve()


def image(params):
    return np.concatenate([w.ravel() for w,b,s in params]).astype("i1").tobytes()+b"".join(
        b.astype(">i4").tobytes() for w,b,s in params)+TANH_ROM.astype("i1").tobytes()


def vectors(d):
    source = "PPO_Base" if d==44 else "F1_Standalone_FT"
    with np.load(OUT/f"train-{source}-82000.npz") as sample:
        ix = np.linspace(0,len(sample["x"])-1,32,dtype=int)
        return sample["x"][ix], sample["sensors"][ix]


def verify(path, workshop=None):
    params = layers(path,"int8")
    w,d = params[0][0].shape
    data = image(params)
    if len(data)+d+2*w>4096:
        raise ValueError("BRAM capacity exceeded")
    x = quantize_obs(np.vstack((vectors(d)[0],np.zeros(d),np.full(d,5),np.full(d,-5))))
    y = FixedActor(params).integer(x)
    args = dict(INPUTS_N=d,WIDTH=w,VECTORS=len(x),**{f"SHIFT{i}":s for i,(_,_,s) in enumerate(params)})
    with tempfile.TemporaryDirectory(dir="study") as tmp:
        for name,b in [("config",data),("inputs",x.astype("i1").tobytes()),("expected",y.astype("i1").tobytes())]:
            Path(tmp,name+".hex").write_text("\n".join(f"{n:02x}" for n in b)+"\n")
        extra = [] if workshop is None else ["-DBANKED",str(workshop/"shrike_top.v"),
                                              str(workshop/"bram_model.v")]
        subprocess.run(["iverilog","-g2012","-s","spi_actor_tb","-o","test.vvp",
                        *(f"-Pspi_actor_tb.{k}={v}" for k,v in args.items()),
                        *extra, *map(str,RTL.glob("*.v"))],cwd=tmp,check=True)
        return subprocess.check_output(["vvp","test.vvp"],cwd=tmp,text=True).splitlines()[0]


def export(path,fmt,header=Path("study/bench/model.h")):
    params = layers(path,fmt)
    w,d = params[0][0].shape
    bits = int(fmt[-2:]) if fmt!="int8" else 8
    lines = ["#pragma once","#include <stdint.h>",f"#define MODEL_BITS {bits}",
             f"constexpr int D={d}, W={w};",f'constexpr char model_id[]="{path.stem}_{fmt}";']
    def array(typ,key,a):
        values = (f"{v:.9e}f" if typ=="float" else str(int(v)) for v in np.ravel(a))
        lines.append(f"static const {typ} {key}[]={{"+",".join(values)+"};")
    if bits==8:
        array("uint8_t","blob",np.frombuffer(image(params),dtype="u1"))
    else:
        array("float" if bits==32 else "int16_t","weights",np.concatenate([a.ravel() for a,b,s in params]))
        array("float" if bits==32 else "int64_t","biases",np.concatenate([b for a,b,s in params]))
        if bits==16:
            array("int16_t","lut",LUT16)
    array("int","shifts",[s for a,b,s in params])
    x,s = vectors(d)
    array("float","samples",x)
    array("float","sensors",s)
    header.write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--model",default="d44_w32_s4")
    p.add_argument("--format",choices=FORMATS,default="int8")
    p.add_argument("--rtl",action="store_true")
    a=p.parse_args()
    export(MODELS/(a.model+".npz"),a.format)
    if a.rtl:
        with (OUT/"rtl.txt").open("w") as f:
            for d in [44,49]:
                for w in [8,16,24,32]:
                    path=MODELS/f"d{d}_w{w}_s{4 if (d,w) in [(44,32),(49,16)] else 1}.npz"
                    print(path.stem,verify(path),file=f,flush=True)

