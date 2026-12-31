"""Generate SLG47910 Workshop ports and synthesize generic LUT estimates."""
import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
import tempfile
from scripts.check_fpga_actor import wrapper,bram_model,YOSYS
from study.export import RTL,MODELS,OUT,layers,image,verify


def build(path, yosys):
    params=layers(path,"int8")
    w,d=params[0][0].shape
    shifts=[s for _,_,s in params]
    payload=image(params)
    used=len(payload)+d+2*w
    banks=math.ceil(used/512)
    if banks>8:
        raise ValueError(f"{path} exceeds eight banks")
    folder=Path("study/workshop")/path.stem
    folder.mkdir(parents=True,exist_ok=True)
    (folder/"shrike_top.v").write_text(wrapper(w,shifts,banks,inputs=d))
    (folder/"bram_model.v").write_text(bram_model(banks))
    (folder/"spi_clock.sdc").write_text("create_clock -name spi_sck -period 250 [get_ports sck]\n")
    (folder/"coefficients.bin").write_bytes(payload)
    report=dict(model=path.stem,inputs=d,width=w,shifts=shifts,bytes=used,banks=banks,
                allocated_bits=banks*4096,placement=None,routing=None,measured_us=None)
    report["parity"]=verify(path,folder.resolve())
    if yosys:
        with tempfile.TemporaryDirectory(dir="study") as tmp:
            for name in ["actor.v","spi_actor.v"]:
                shutil.copy(RTL/name,tmp)
            shutil.copy(folder/"shrike_top.v",tmp)
            script=("read_verilog actor.v spi_actor.v shrike_top.v; "
                    "synth -top shrike_top -flatten -lut 5; check -assert; write_json net.json")
            with (folder/"synthesis.txt").open("w") as log:
                subprocess.run([str(yosys),"-Q","-p",script],cwd=tmp,stdout=log,
                               stderr=subprocess.STDOUT,check=True)
            cells=json.loads(Path(tmp,"net.json").read_text())["modules"]["shrike_top"]["cells"].values()
            report["lut5"]=sum(c["type"]=="$lut" for c in cells)
            report["ff"]=sum("DFF" in c["type"] for c in cells)
    (folder/"manifest.json").write_text(json.dumps(report,indent=2))
    print(report,flush=True)
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--yosys",type=Path,default=YOSYS if YOSYS.exists() else shutil.which("yosys"))
    args=p.parse_args()
    reports=[]
    for d in [44,49]:
        for w in [8,16,24,32]:
            seed=4 if (d,w) in [(44,32),(49,16)] else 1
            reports.append(build(MODELS/f"d{d}_w{w}_s{seed}.npz",args.yosys))
    (OUT/"synthesis.json").write_text(json.dumps(reports,indent=2))
