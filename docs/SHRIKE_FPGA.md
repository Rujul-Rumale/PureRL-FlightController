# Shrike-fi compact policy experiment

The experiment starts with the selected 39-input, four-output C172P simulator policy. It compares two-hidden-layer actors with 8, 16 and 24 neurons per layer. The original and compressed policies use the same observation order, actuator order and simulator configuration.

## Reproduce

```powershell
.\.venv\Scripts\python.exe -u -m scripts.train_fpga_actors --workers 5
.\.venv\Scripts\python.exe -u -m scripts.check_fpga_actor experiments/runs/shrike_fpga/actor_8 experiments/runs/shrike_fpga/actor_16 experiments/runs/shrike_fpga/actor_24
```

The training script stores teacher observations and actions from 76 seeded flights, then labels observations from 38 student-driven flights per candidate. The scripts retain completed per-seed artifacts so an interruption can resume. Use a fresh `--out` directory when changing the model, seeds, environment or training settings.

The development run evaluates the teacher, each float student and each fixed-point student on 72 cases with disjoint seeds. It includes 16 flights in each of the four mission buckets and four flights for each of S4 and S6. The smallest fixed-point candidate with no survival or completion regression and no mission tracking RMS increase above 10% is frozen for the independent test. A null width in `selection.json` means all candidates missed the gate. The held-out suite is only evaluated after a candidate qualifies.

## FPGA data and validation

The exported actor uses signed INT8 weights, Q4 observations, Q7 hidden and output codes, INT32 biases and a 32-bit serial accumulator. Hidden activation is a 129-entry magnitude table with a sign. Requantization rounds ties away from zero and output codes saturate to ±127. The generated Arduino bench sketch supplies already-quantized observations and checks the four signed response bytes.

Coefficients load over SPI after the bitstream has been programmed because the SLG47910's block RAM cannot be initialized by the configuration image. The configuration transaction carries one command byte, the weights, big-endian biases and activation table, then reads an acknowledgment. Inference sends a command and 39 signed observation bytes, clocks a fixed compute interval, then reads a status byte and four output bytes. The RTL test drives the same SPI transactions through the generated bank decoder and modeled synchronous 512 × 8 memories. [Renesas BRAM details](https://www.renesas.com/en/document/dst/slg47910-datasheet#page=45) · [Renesas initialization support](https://www.renesas.com/en/products/slg47921?tab=software-tools)

## Device build and measurements

1. In ForgeFPGA Workshop create an SLG47910 project and add `actor.v`, `spi_actor.v`, `shrike_top.v` and `spi_clock.sdc` from the candidate's generated `workshop` directory. Select `shrike_top`. The Icarus testbench and behavioral RAM model are simulation files.
2. Assign SCK to FPGA GPIO3, CS to GPIO4, MOSI to GPIO5 and MISO to GPIO6 with its matching output-enable signal. Map the generated `BRAMn_*` ports to their 512 × 8 banks. Use the same external SCK reference for the RTL core and the read and write clocks of each active bank. Map `sck_out` and `ext_en0` to the external clock input and enable following the vendor BRAM example. [Shrike-fi pinout](https://vicharak-in.github.io/shrike/shrike_pinouts.html) · [Workshop build instructions](https://vicharak-in.github.io/shrike/generating_your_first_bitstream.html)
3. Generate the bitstream and save the utilization and post-route timing reports in the candidate directory. Load the bitstream using the board's FPGA programming flow and run the generated `bench/bench.ino` with `model.h` on the ESP32-S3. The bench checks 200 round trips and prints the worst time. Passing requires all outputs to match and the worst measured round trip to be at most 10 ms.

Each `hardware_report.json` records exact Icarus parity, modeled SPI clock count, coefficient bytes, required RAM banks and a generic five-input LUT estimate from Yosys. Treat the LUT count as a synthesis estimate and the wire-only time as a lower bound on measured end-to-end latency. The SLG47910 placement report and hardware timing remain separate acceptance gates. [ForgeFPGA Workshop manual](https://www.renesas.com/en/document/gde/forgefpga-workshop-user-guide)
