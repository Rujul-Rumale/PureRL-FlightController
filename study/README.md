# Hardware-aware compression of neural flight controllers



[IEEE manuscript](paper.pdf) · [Illustrated supplement](supplement.pdf) · [Episode data](results/final_episodes.csv) · [Paired intervals](results/final_summary.json) · [Model index](results/screen.json) · [Logic estimates](results/synthesis.json) · [Firmware builds](results/builds.json)



All commands below run from the repository root on Windows. The project uses Python 3.11, JSBSim and CPU PyTorch. Use the original virtual environment or install the project with its dependencies. See [environment.txt](environment.txt) for the versions in the study. PySerial is needed only for bench replay. The toolchain uses Icarus Verilog, Yosys, Arduino CLI with ESP32 core 3.3.12, a C++17 compiler and MiKTeX with IEEEtran.



## What is included



- The 44-input original and 49-input fine-tuned actors supply the training labels. Two further PPO policies, a tuned geometric and energy controller, and a curvature-feedforward PID provide comparison cases.

- [Models](models) contains float weights and biases in NumPy archives. Array names are w0, b0 through w2, b2. Layer matrices store outputs by inputs. The fixed-point references derive scales from each saved model. The index reports the full precision, INT16 and INT8 action errors and encoded payload sizes.

- [Independent results](results/final_summary.json) include episode means, loss estimates and intervals. The ordered endpoints are survival, completion, cross-track RMS, height RMS and airspeed RMS. Positive loss is worse. Multiply the first two losses by 100 for percentage points and the others by 100 for relative percentages. Classical and teacher comparisons use L1 + TECS as the reference. Students use their corresponding deterministic teacher.

- [Development](results/dev_episodes.csv) covers all screened students. [Confirmation](results/confirm_episodes.csv) covers all five new training seeds per shortlist. Failures stay in both files. Episode RMS values extend up to termination. A missing recovery duration is censored when event_reached is true. Other missing durations are inapplicable.

- [RTL](rtl), [Workshop files](workshop), [ESP32 bench](bench) and [firmware](firmware) are intended for a disconnected bench only. No command here programs a board or drives actuators. Physical results remain empty until collected.

- The simulator's original files in experiments/runs/rev8_goal_v2 are historical evidence. The study writes new results in study/results. The separate corrected Stage 3 entry point writes stage3_corrected.json and stage3_corrected_sensitivity.json. It uses the historical v3 seed range and is separate from this study.



## Reproduce



Use a fresh checkout for a from-scratch study. In a checkout with delivered results, the flight runner resumes by case file name. Existing records should only be reused with the same inputs, controllers, code and seed definitions. For a clean rerun move the delivered study/results and study/models to a separate location first, recreate those directories and retain the empty results/hardware.csv header. Preserve the four archived teacher checkpoints and the Stage 2 metadata. The additional historical replay requires restoring the data archive below.



~~~powershell

$py = '.\.venv\Scripts\python.exe'

& $py -m study.reproduce

& $py -m study.cases

& $py -m study.run train --count 2 --workers 5

& $py -m study.network

& $py -m study.run dev --students --count 1 --workers 7

& $py -m study.audit

& $py -m study.run confirm --students --count 8 --workers 7

& $py -m study.run final --students --count 200 --workers 8

& $py -m study.analyze --count 200

& $py -m study.tables

& $py -m study.figures

& $py -m study.interval_plot

& $py -m study.hardware

~~~



The [case manifest](results/cases.json) records the actual steady winds, gusts, engine events, initial offsets, acceptance bounds and time limits. The episode CSV uses the realized wind magnitude from a separate deterministic reset. The original per-episode JSON wind field recorded only explicit wind overrides and reads zero for simulator-sampled winds. Analysis checks the reconstructed aircraft, route family, length and disturbance against every record. No flight metrics are recomputed from the wind field.



The simulator interleaves classes by within-class index. Each mission starts with a fresh reset. It uses the original frozen generator and shifts the class starts by 20,000, 30,000, 40,000 and 50,000, respectively. The eight mission families repeat in fixed order. Only the first two training cases per class are used, one transit for optimization and one slalom for action validation. Confirmation uses one of each of the eight mission families per class, expanded from an initial transit-only check after the first independent batch without changing selection. The first fresh initialization (seed 4) is fixed for independent comparison. The compression shortlist uses validation action error and logical memory fit. Archived teacher selection uses Stage 2 validation scores. Training uses three initializations per width and five new ones for each shortlisted width. Changing this protocol creates a new experiment.



The selected checkpoints are the original rollout_0003096576, S5_MemAW_s101, F2_S5_MemAW_Scratch_s101 and F3_S7_Res015_s303. Actor inputs contain the previous commanded controls, including the command at simulated cruise initialization. The classical offsets come from the nominal aircraft cruise initialization (seed 90000), held constant across cases. The observer uses command saturation in place of the historical hidden engine-health switch. The simulated engine fault is still applied in the plant. These changes prevent treating the new scores as reproductions of the original table.



## Check firmware and hardware logic



~~~powershell

& $py -m study.export --model d44_w32_s4 --format int8 --rtl

& $py -m study.parity

& $py -m study.observe

& $py -m study.synthesis

& $py -m study.build

& $py -m study.resources

& $py -m pytest tests -q

~~~



Set CXX to the host C++ compiler if g++ is unavailable. The parity utilities also recognize a local Zig installation in .rev8tools/compiler/ziglang. Use study.synthesis --yosys PATH and study.build --cli PATH to override tool discovery. Build reports count program bytes and static globals. App binaries are compiled for the generic ESP32-S3 profile. They exclude the bootloader and partition table. Rebuild for each board's actual configuration before any bench use.



For the FPGA, use the matching model folder under workshop. Add rtl/actor.v, rtl/spi_actor.v, the model's shrike_top.v and spi_clock.sdc to the SLG47910 project. The top module is shrike_top. The simulation-only bram_model.v and spi_actor_tb.v must stay out of the device build. Use separate synchronous 512 by 8 banks, active-low enables, noninverted read and write clocks and the external SPI clock. Connect MISO output enable. The controller is clocked by SCK. The 250 ns constraint specifies a 4 MHz target. Placement, routing, timing closure and actual board use require the vendor project. See the [Renesas datasheet, pp. 44·46](https://www.renesas.com/en/document/dst/slg47910-datasheet#page=44), [Workshop guide](https://www.renesas.com/en/document/gde/forgefpga-workshop-user-guide) and [Shrike-Fi pin mapping](https://vicharak-in.github.io/shrike/shrike_pinouts.html). The MCU pins for SCK, CS, MOSI and MISO are 12, 10, 11 and 13. The MCU supplies coefficients after bitstream configuration. The sketch assumes the FPGA is powered, enabled and configured with that model's shifts.



On a disconnected bench, the host opens a designated serial port at 921600 baud, requests BENCH and checks the reported model and platform. Only use --actuators-disconnected after physically isolating all actuator outputs. Substitute the correct serial port and platform, choosing standalone, onboard or spi.



~~~powershell

& $py -m study.hil COM_PORT d49_w16_s4_int8 --platform spi --actuators-disconnected

~~~



The bench performs 256 warm-ups and 10,000 timed calls per mode. Median, nearest-rank p95/p99, maximum and peak-to-peak jitter use microseconds. Thresholds are 10 ms and 20 ms. The SPI wait measurement includes padded clocks and driver gaps. The rest includes request preparation and response transfer. A logic trace is needed for useful compute time alone. The serial replay checks five actions against Python before advancing simulation. Serial round-trip times include host overhead. 



The harness saves a timestamped serial log, replay JSONL and CSV for each session. After review, copy the rows into results/hardware.csv once per build. For an SPI build the additional software row is a diagnostic. Use the onboard-only software image for the direct comparison. Fill flash and RAM limits from the physical board configuration, peak RAM from instrumentation covering static, heap and stack use, and routing fields from the device tools. Peak heap alone is insufficient. Mark hil_pass only after the complete disconnected replay. Leave unavailable power measurements blank. Run study.analyze and study.hardware again. The hardware plot uses marker area to indicate payload size and circles for points undominated in payload bytes, p99 latency and lateral RMS within each platform. Crosses are dominated. Utilization plots require routed results. No candidate is declared deployable on the strength of modeled clocks alone.



## Compile the documents



~~~powershell

Push-Location study

foreach ($doc in 'paper','supplement') {

    pdflatex -interaction=nonstopmode -halt-on-error "$doc.tex"

    pdflatex -interaction=nonstopmode -halt-on-error "$doc.tex"

}

Pop-Location

~~~



Figures have both PDF and editable SVG versions. Regenerate the tables and figures before compiling. The aircraft drawing uses the preserved project rendering and links back to the OpenVSP geometry in models/rev8.



## Recover the GitHub data archive



The separate public backup branch includes source files and an ordered set of binary archive parts in backup-data. Download all parts and SHA256SUMS from the same completed commit. With Python 3.11 or later, verify the checksums and gzip stream, or restore into a separate new directory.



~~~powershell

python -m study.archive backup-data

python -m study.archive backup-data --restore recovered-project-data

~~~



Merge the recovered project data with a fresh checkout for historical experiments. The utility refuses existing restoration directories. Local virtual environments, scratch tool installations, machine caches, downloaded solver installers and Git credentials are outside the project backup.


CAD revision numbers identify geometry iterations. Existing revision-based paths and software identifiers are retained for reproducibility. Controller rankings provide supporting validation in the supplement. The manuscript centers on teacher-to-student compression and embedded implementation costs. Author details remain unset pending accurate attribution.
