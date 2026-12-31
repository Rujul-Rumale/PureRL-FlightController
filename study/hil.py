"""Disconnected bench only. A synchronous simulation steps once per reply."""
import argparse
import csv
import json
import time
import numpy as np
from study.run import specs, ev, OUT, MODELS
from study.network import predict

def benchmark_rows(lines, model, platform):
    """Accept one complete benchmark, independent of serial reset chatter."""
    start=next((i for i,line in enumerate(lines) if line.startswith("board,model,mode,")),None)
    if start is None:
        raise ValueError("Missing timer header")
    rows=list(csv.DictReader(lines[start:]))
    expected=["PID","L1_TECS","software"]+(["SPI"] if platform=="spi" else [])
    if [r["mode"] for r in rows]!=expected:
        raise ValueError("Incomplete timing modes")
    board="onboard" if platform=="spi" else platform
    for r in rows:
        if r["model"]!=model or r["board"]!=board or int(r["n"])<10000:
            raise ValueError("Wrong model, board or sample count")
        stats=[float(r[k]) for k in ["median_us","p95_us","p99_us","max_us"]]
        if not np.all(np.isfinite(stats)) or min(stats)<0 or stats!=sorted(stats):
            raise ValueError("Invalid latency summary")
        if not 0<=int(r["late20"])<=int(r["late10"])<=int(r["n"]):
            raise ValueError("Invalid deadline counts")
    return rows


def main():
    import serial
    p=argparse.ArgumentParser()
    p.add_argument("port")
    p.add_argument("model")
    p.add_argument("--actuators-disconnected",action="store_true",required=True)
    p.add_argument("--platform",required=True,choices=["standalone","onboard","spi"])
    args=p.parse_args()
    stem,fmt=args.model.rsplit("_",1)
    path=MODELS/(stem+".npz")
    reference=predict(path,fmt)
    kind="ppo_mem_aw" if stem.startswith("d49_") else "ppo"
    prefix=OUT/("hil-"+args.platform+"-"+args.model+"-"+str(time.time_ns()))
    lines=[]
    with serial.Serial(args.port,921600,timeout=180,write_timeout=2) as port, prefix.with_suffix(".txt").open("w") as log:
        # Wait for optional reset and discard startup bytes, then request a fresh run.
        time.sleep(2.5)
        port.reset_input_buffer()
        port.write(b"BENCH\n")
        while True:
            line=port.readline()
            if not line: raise TimeoutError("Boot benchmark did not complete")
            text=line.decode(errors="replace").strip()
            print(text,file=log,flush=True)
            if "ERROR" in text: raise RuntimeError(text)
            if text.startswith("READY"):
                if text!=f"READY {args.model} {args.platform}": raise ValueError("Firmware model or platform mismatch")
                break
            lines.append(text)
        measurements=benchmark_rows(lines,args.model,args.platform)
        port.timeout=1
        def actor(x):
            packet=(" ".join(format(v,".9g") for v in x)+"\n").encode()
            start=time.perf_counter_ns()
            port.write(packet)
            reply=port.readline()
            times.append((time.perf_counter_ns()-start)/1000)
            y=np.array(reply.split(),dtype=np.float32)
            if y.shape!=(5,) or not np.all(np.isfinite(y)): raise ValueError(reply)
            np.testing.assert_allclose(y,reference(x),atol=2e-5 if fmt=="fp32" else 0,rtol=0)
            return y
        with prefix.with_suffix(".jsonl").open("w") as output:
            for case in specs("confirm",1):
                times=[]
                row=ev._eval_worker(ev.FrozenTask(args.model,kind,str(path),**case),actor)
                row["serial_roundtrip_us"]=np.percentile(times,[50,95,99,100]).tolist()
                print(json.dumps(row),file=output,flush=True)

    # Only the controller used for the six completed serial replays receives a pass.
    with (OUT/"hardware.csv").open() as template, prefix.with_suffix(".csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=next(csv.reader(template)))
        writer.writeheader()
        for r in measurements:
            r["hil_pass"]="yes" if r["mode"]==("SPI" if args.platform=="spi" else "software") else ""
            writer.writerow(r)
    print(f"Saved raw log, six replay records and timing rows under {prefix}")

if __name__=="__main__":
    main()
