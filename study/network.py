"""Distillation and integer reference. All files contain weights only."""
from pathlib import Path
import json
import numpy as np
from src.rl.fpga_actor import FixedActor, rounded_shift
from study.run import OUT, MODELS

WIDTHS = (8,16,24,32,48,64)
FORMATS = ("fp32","int16","int8")
LUT16 = np.rint(32767*np.tanh(np.arange(4097)/512)).astype(np.int64)


def layers(path, fmt):
    with np.load(path) as data:
        w,b = [[data[f"{key}{i}"] for i in range(3)] for key in "wb"]
    if fmt == "fp32":
        return list(zip(w,b,[0]*3))
    if fmt == "int8":
        return FixedActor.from_float(w,b).layers
    assert fmt == "int16"
    out = []
    for i,(weight,bias) in enumerate(zip(w,b)):
        bits = min(24,int(np.floor(np.log2(32767/max(abs(weight).max(),1e-6)))))
        fine = bits + (12 if i == 0 else 15)
        out.append((np.rint(weight.astype(float)*2**bits).astype(np.int64),
                    np.rint(bias.astype(float)*2**fine).astype(np.int64), fine-(15 if i==2 else 9)))
    return out


def predict(path, fmt):
    params = layers(path,fmt)
    if fmt == "int8":
        return FixedActor(params).predict
    def infer(obs):
        x = obs
        if fmt == "int16":
            x = np.rint(np.clip(obs,-5,5)*4096).astype(np.int64)
        for i,(w,b,s) in enumerate(params):
            x = x @ w.T + b
            if fmt == "fp32":
                x = np.tanh(x) if i<2 else np.clip(x,-1,1)
            else:
                x = rounded_shift(x,s)
                x = (np.sign(x)*LUT16[np.minimum(abs(x),4096)] if i<2
                     else np.clip(x,-32767,32767).astype(np.float32)/32768)
        return x
    return infer


def students(split):
    index = json.loads((OUT/"screen.json").read_text())
    for item in index:
        if not item[split]:
            continue
        yield item["id"], "ppo" if item["inputs"]==44 else "ppo_mem_aw", item["path"], 0.


def train():
    import torch
    from torch import nn
    torch.set_num_threads(1)
    records,history = [],{}
    for d,teacher in [(44,"PPO_Base"),(49,"F1_Standalone_FT")]:
        files = sorted(OUT.glob(f"train-{teacher}-*.npz"))
        assert len(files)==12
        def dataset(paths):
            return [np.concatenate([np.load(p)[k][::3] for p in paths]) for k in ("x","u")]
        x,y = map(torch.from_numpy,dataset(files[::2]))
        vx,vy = dataset(files[1::2])
        def fit(width,seed):
            torch.manual_seed(seed)
            net = nn.Sequential(nn.Linear(d,width),nn.Tanh(),nn.Linear(width,width),
                                nn.Tanh(),nn.Linear(width,5),nn.Hardtanh())
            opt = torch.optim.Adam(net.parameters(),lr=.003)
            name = f"d{d}_w{width}_s{seed}"
            curve = history[name] = []
            for epoch in range(30):
                if epoch == 23:
                    opt.param_groups[0]["lr"] = .0005
                losses = []
                for ix in torch.randperm(len(x)).split(512):
                    loss = (net(x[ix])-y[ix]).square().mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    losses.append(loss.item())
                curve.append(float(np.mean(losses)))
            path = MODELS/(name+".npz")
            np.savez(path, **{k+str(i):param.detach().numpy() for i in range(3)
                              for k,param in zip("wb",net[2*i].parameters())})
            for fmt in FORMATS:
                rms = float(np.sqrt(np.mean((predict(path,fmt)(vx)-vy)**2)))
                n = width*(d+width+5)
                b = 2*width+5
                size = dict(fp32=4*(n+b),int8=n+4*b+129,int16=2*n+8*b+8194)[fmt]
                records.append(dict(id=name+"_"+fmt, inputs=d,width=width,seed=seed,fmt=fmt,
                    params=n+b,storage=size,bram=size+d+2*width if fmt=="int8" else None,
                    action_rms=rms,path=path.as_posix(),dev=False,confirm=False,final=False))
            print(name,curve[-1],flush=True)
        for w in WIDTHS:
            for s in range(1,4):
                fit(w,s)
        # Shortlist a single width per family using held-out teacher trajectories.
        def score(w):
            return np.mean([r["action_rms"] for r in records if r["inputs"]==d and
                            r["width"]==w and r["fmt"]=="int8" and r["bram"]<=4096])
        best = min((8,16,24,32),key=score)
        for s in range(4,9):
            fit(best,s)
        for r in records:
            if r["inputs"]==d:
                r["dev"] = r["seed"]<=3
                r["confirm"] = r["seed"]>=4
                r["final"] = r["seed"]==4
    for name,data in [("history",history),("screen",records)]:
        (OUT/(name+".json")).write_text(json.dumps(data,indent=2))


if __name__=="__main__":
    train()
