"""Cross-compile the complete shortlisted firmware matrix without opening any serial port."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

from study.export import export,MODELS,OUT,FORMATS

FQBN="esp32:esp32:esp32s3"
FIRMWARE=Path("study/firmware")
CACHE=Path(".rev8tools/board-check").resolve()
DEFAULT=Path(os.getenv("LOCALAPPDATA","."))/"Programs/Arduino IDE/resources/app/lib/backend/resources/arduino-cli.exe"


def compile_model(cli,stem,fmt,board):
    sketch=CACHE/"bench"
    sketch.mkdir(exist_ok=True,parents=True)
    build=CACHE/"build"
    name=f"{stem}_{fmt}_{board}"
    source=Path("study/bench")
    export(MODELS/(stem+".npz"),fmt,sketch/"model.h")
    shutil.copyfile(source/"infer.h",sketch/"infer.h")
    defines='#define BOARD_LABEL "onboard"\n' if board!="standalone" else ""
    if board=="spi":
        defines+="#define FPGA_CS 10\n#define FPGA_SCK 12\n#define FPGA_MOSI 11\n#define FPGA_MISO 13\n"
    (sketch/"bench.ino").write_text(defines+(source/"bench.ino").read_text(encoding="utf-8-sig"))
    result=subprocess.run([cli,"compile","--fqbn",FQBN,"--jobs","2","--build-path",
                           str(build),str(sketch)],capture_output=True,text=True)
    log=result.stdout+result.stderr
    (FIRMWARE/(name+".txt")).write_text(log)
    if result.returncode:
        raise RuntimeError(log[-2000:])
    binary=FIRMWARE/(name+".bin")
    shutil.copyfile(build/"bench.ino.bin",binary)
    row=dict(model=stem+"_"+fmt,board=board,fqbn=FQBN,
             program_bytes=int(re.search(r"Sketch uses (\d+) bytes",log)[1]),
             global_bytes=int(re.search(r"Global variables use (\d+) bytes",log)[1]),
             binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest())
    print(row,flush=True)
    return row


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--cli",default=shutil.which("arduino-cli") or str(DEFAULT))
    args=p.parse_args()
    FIRMWARE.mkdir(exist_ok=True)
    rows=[]
    for stem in ("d44_w32_s4","d49_w16_s4"):
        for fmt in FORMATS:
            for board in ["standalone","onboard"]+(["spi"] if fmt=="int8" else []):
                rows.append(compile_model(args.cli,stem,fmt,board))
                (OUT/"builds.json").write_text(json.dumps(rows,indent=2))
