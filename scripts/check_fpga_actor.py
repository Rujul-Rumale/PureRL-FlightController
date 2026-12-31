"""Package a trained actor, verify SPI parity, and estimate its logic footprint."""
import argparse
import json
import math
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np

from src.rl.fpga_actor import FixedActor, TANH_ROM

ROOT = Path(__file__).resolve().parents[1]
RTL = ROOT / "embedded" / "shrike_fpga"
YOSYS = (Path("C:/Program Files/Renesas Electronics/Go Configure Software Hub")
         / "external/yosys/v59/yosys.exe")


def wrapper(width, shifts, banks, *, inputs=None):
    # Legacy 39x4 core has 11-bit addresses. REV8 has 12 and up to eight banks.
    high = 10 if inputs is None else 11
    if not 1 <= banks <= (1 << (high-8)):
        raise ValueError("Invalid RAM bank count")
    input_config = "" if inputs is None else f".INPUTS_N({inputs}), "
    ports = [("input", "", "sck"), ("input", "", "cs_n"), ("input", "", "mosi"),
             ("output", "", "miso"), ("output", "", "miso_oe"),
             ("output", "", "ext_en0"), ("output", "", "sck_out")]
    implementation = []
    for i in range(banks):
        ports.extend((direction, size, f"BRAM{i}_{name}") for direction, size, name in [
            ("input", "[7:0]", "DATA_OUT"), ("output", "[7:0]", "DATA_IN"),
            ("output", "[8:0]", "READ_ADDR"), ("output", "[8:0]", "WRITE_ADDR"),
            ("output", "[1:0]", "RATIO"), ("output", "", "REN"), ("output", "", "WEN"),
            ("output", "", "RCLKEN"), ("output", "", "WCLKEN")])
        implementation.extend([
            f"assign BRAM{i}_DATA_IN = write_data;",
            f"assign BRAM{i}_READ_ADDR = read_addr[8:0];",
            f"assign BRAM{i}_WRITE_ADDR = write_addr[8:0];",
            f"assign BRAM{i}_RATIO = 2'b00;",
            f"assign BRAM{i}_REN = read_addr[{high}:9] != {i};",
            f"assign BRAM{i}_RCLKEN = BRAM{i}_REN;",
            f"assign BRAM{i}_WEN = !memory_write || write_addr[{high}:9] != {i};",
            f"assign BRAM{i}_WCLKEN = BRAM{i}_WEN;",
        ])
    declaration = ",\n".join(f'    (* iopad_external_pin{", clkbuf_inhibit" if name=="sck" else ""} *) '
                              f'{direction} wire {size} {name}' for direction, size, name in ports)
    mux = " ".join(f"{i}: read_data = BRAM{i}_DATA_OUT;" for i in range(banks))
    bank_logic = "\n".join(implementation)
    return f"""(* top *) module shrike_top (
{declaration}
);
wire [{high}:0] read_addr, write_addr;
wire [7:0] write_data;
reg [7:0] read_data;
wire memory_write;
reg [{high-9}:0] read_bank;
assign ext_en0 = 1'b1;
assign sck_out = sck;
always @(posedge sck) read_bank <= read_addr[{high}:9];
always @* begin
  case (read_bank)
    {mux}
    default: read_data = 8'b0;
  endcase
end
{bank_logic}
spi_actor #({input_config}.WIDTH({width}), .SHIFT0({shifts[0]}), .SHIFT1({shifts[1]}), .SHIFT2({shifts[2]})) policy (
 .sck(sck), .cs_n(cs_n), .mosi(mosi), .miso(miso), .miso_en(miso_oe),
 .read_addr(read_addr), .write_addr(write_addr), .read_data(read_data),
 .write_data(write_data), .memory_write(memory_write)
);
endmodule
"""


def command(args, cwd, log):
    with (cwd / log).open("w", encoding="utf8") as stream:
        subprocess.run([str(arg) for arg in args], cwd=cwd, stdout=stream, stderr=subprocess.STDOUT,
                       check=True, timeout=180)
    return (cwd / log).read_text(encoding="utf8", errors="replace")


def bram_model(banks):
    blocks = []
    connections = [".sck(sck)", ".cs_n(cs_n)", ".mosi(mosi)", ".miso(miso)"]
    for i in range(banks):
        blocks.append(f"""
reg [7:0] memory{i} [0:511];
reg [7:0] data_out{i};
wire [7:0] data_in{i};
wire [8:0] read_addr{i}, write_addr{i};
wire ren{i}, wen{i}, rclken{i}, wclken{i};
always @(posedge sck) begin
    if (!ren{i} && !rclken{i}) data_out{i} <= memory{i}[read_addr{i}];
    if (!wen{i} && !wclken{i}) memory{i}[write_addr{i}] <= data_in{i};
end
""")
        connections.extend(f".BRAM{i}_{pin}({net}{i})" for pin, net in [
            ("DATA_OUT", "data_out"), ("DATA_IN", "data_in"), ("READ_ADDR", "read_addr"),
            ("WRITE_ADDR", "write_addr"), ("REN", "ren"), ("WEN", "wen"),
            ("RCLKEN", "rclken"), ("WCLKEN", "wclken")])
    return ("module shrike_bram_model(input wire sck, cs_n, mosi, output wire miso);\n"
            + "".join(blocks) + "shrike_top mapped (" + ", ".join(connections) + ");\nendmodule\n")


def package(folder, yosys):
    meta = json.loads((folder / "manifest.json").read_text())
    width, shifts, vectors = (meta[key] for key in ("width", "shifts", "vectors"))
    actor = FixedActor.load(folder / "fixed_actor.npz")
    weights = b"".join(w.astype(np.int8).tobytes() for w, _, _ in actor.layers)
    biases = b"".join(b.astype(">i4").tobytes() for _, b, _ in actor.layers)
    payload = weights + biases + TANH_ROM.astype(np.uint8).tobytes()
    (folder / "model_coefficients.bin").write_bytes(payload)
    (folder / "config.hex").write_text("".join(f"{b:02x}\n" for b in payload), encoding="ascii")
    hardware = folder / "workshop"
    hardware.mkdir(exist_ok=True)
    banks = math.ceil((len(payload) + 39 + 2 * width) / 512)
    (hardware / "shrike_top.v").write_text(wrapper(width, shifts, banks), encoding="ascii")
    (hardware / "spi_clock.sdc").write_text(
        "create_clock -name spi_sck -period 500 [get_ports sck]\n", encoding="ascii")
    (hardware / "bram_model.v").write_text(bram_model(banks), encoding="ascii")
    for name in ("actor.v", "spi_actor.v", "spi_actor_tb.v"):
        shutil.copy2(RTL / name, hardware / name)
    config = {"WIDTH": width, "VECTORS": vectors}
    command(["iverilog", "-g2012", "-s", "spi_actor_tb",
             *[f"-Pspi_actor_tb.{k}={v}" for k, v in config.items()], "-o", "rtl_test.vvp",
             "workshop/actor.v", "workshop/spi_actor.v", "workshop/shrike_top.v",
             "workshop/bram_model.v", "workshop/spi_actor_tb.v"], folder, "iverilog.log")
    log = command(["vvp", "rtl_test.vvp"], folder, "rtl_parity.log")
    match = re.search(r"PASS (\d+) vectors\. Wire clocks per inference (\d+)\.", log)
    if not match:
        raise RuntimeError(f"Missing parity result for {width}")
    clocks = int(match[2])
    report = dict(width=width, parity_vectors=int(match[1]), wire_clocks=clocks,
                  wire_ms_at_2mhz=clocks / 2000, coefficient_bytes=len(payload), bram_banks=banks,
                  placement_routing="pending", board_roundtrip="pending")
    bench = folder / "bench"
    bench.mkdir(exist_ok=True)
    shutil.copy2(RTL / "bench.ino", bench / "bench.ino")
    observation = bytes(int(s, 16) for s in (folder / "inputs.hex").read_text().split()[:39])
    expected = bytes(int(s, 16) for s in (folder / "expected.hex").read_text().split()[:4])
    arrays = {"coefficients": payload, "observation": observation, "expected_action": expected}
    header = ["#pragma once", "#include <stdint.h>", f"const size_t wait_bytes = {clocks // 8 - 45};"]
    for name, data in arrays.items():
        header.append(f"const uint8_t {name}[] = {{")
        header.extend("    " + ", ".join(f"0x{b:02x}" for b in data[i:i+16]) + ","
                      for i in range(0, len(data), 16))
        header.append("};")
    (bench / "model.h").write_text("\n".join(header) + "\n", encoding="ascii")
    if yosys and yosys.exists():
        command([yosys, "-Q", "-p",
                 "read_verilog actor.v spi_actor.v shrike_top.v; synth -top shrike_top -flatten -lut 5; write_json estimate.json"],
                hardware, "yosys.log")
        netlist = json.loads((hardware / "estimate.json").read_text())
        cells = netlist["modules"]["shrike_top"]["cells"].values()
        report["generic_5lut_estimate"] = sum(cell["type"] == "$lut" for cell in cells)
        report["generic_ff_estimate"] = sum("DFF" in cell["type"] for cell in cells)
    (folder / "hardware_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--yosys", type=Path, default=YOSYS)
    args = parser.parse_args()
    for folder in args.folders:
        package(folder.resolve(), args.yosys)


if __name__ == "__main__":
    main()
