# PureRL-FlightController

## Coordinate missions and training

See the [mission demo and evaluation results](reports/mission_v3/README.md) and [setup, route examples and resume instructions](docs/COORDINATE_MISSIONS.md). The portable checkpoint bundles include the model selected for demos and the final training state.

## Original flight-control release

> End-to-end fixed-wing neural flight control — straight from `30` noisy onboard sensor features to raw actuator deflections (`aileron, elevator, rudder, throttle`), trained via curriculum-gated PPO in **200 Hz JSBSim 6-DoF dynamics** and quantized to a **12 KiB `INT8` `.espdl` policy** targeting the **ESP32-S3**.

No cascaded PID inner loop. Just a compact **`6,404`-parameter (`30 -> 64 -> 64 -> 4` Tanh MLP)** flying full 6-DoF maneuvers, turbulence gusts, and 16 distinct 3D waypoint topologies directly at `50 Hz`.

---

## Visual Highlights

| Multi-Controller 3D Flight Passes (`PID` vs `F32` vs `INT8` vs `Direct-Mix`) | All 16 3D Waypoint Topologies (`150–500 m` Altitudes + Gusts) |
| :---: | :---: |
| ![3D Showcase Passes](reports/figures/showcase_passes_3d.png) | ![16 Waypoint Topologies Poster](reports/figures/s7_16_topologies_poster.png) |

| `v1 -> v2 -> v3` Curriculum & Strict-Kill Showcase Video | Live 3D Waypoint Flight Telemetry (`PPO-INT8` vs `PID`) |
| :---: | :---: |
| Watch: [v3_refinement_and_16_topologies.mp4](reports/figures/v3_refinement_and_16_topologies.mp4) (`57.1 s`, Top-20% NN synapses + reward HUD) | ![S7 Telemetry](reports/figures/flight_telemetry_s7_waypoints.png) |

Also included in [reports/figures/](reports/figures/): animated pass rollouts ([showcase_passes_3d.gif](reports/figures/showcase_passes_3d.gif), [flight_telemetry_s7_waypoints.gif](reports/figures/flight_telemetry_s7_waypoints.gif)), quantization parity ([fig3_quantization_parity.png](reports/figures/fig3_quantization_parity.png)), and frozen comparison charts ([fig2_frozen_comparison.png](reports/figures/fig2_frozen_comparison.png)).

---

## Why This Architecture?

Most RL flight controllers either command high-level setpoints into a classical PID inner loop or test only float32 weights in ideal calm air. Here, the neural policy **is** the flight controller:

```
COTS Sensor Model (50 Hz / 10 Hz GNSS) ──▶ 30-D Schema (clipped [-5, 5])
   ICM-42688-P IMU (ZRO/scale/16-bit ADC)         │
   BMP390 Baro + SDP33 Pitot + MAX-M10S GNSS      ▼
                                        ClippedActorMLP (6,404 params)
                                        30 ─▶ 64 (tanh) ─▶ 64 (tanh) ─▶ 4 (Hardtanh)
                                                  │  (INT8: 12,176 B via ESP-PPQ)
                                                  ▼
200 Hz JSBSim 6-DoF FDM (`c172p`) ◀── ActuatorBank (clip ─▶ 20ms delay ─▶ lag ─▶ rate limit)
```

---

## Results Snapshot (Strict Envelope, Held-Out Seeds `2001–2008`)

Tested under the strict airborne kill envelope (`60°` max roll, `35°` max pitch, `28–62 m/s` TAS, `> 300 m` cross-track kill, `> 120 m` altitude deviation kill) across `64` frozen episodes per controller ([results_tables.md](reports/tables/results_tables.md)):

| Controller | Mean Survival | Mean Return | Track-Stage CT RMS | Notes |
| --- | ---: | ---: | ---: | --- |
| `pid_c172p_v1` | **96.9%** | `6271.0` | `30.4 m` | Classical cascaded PID baseline |
| `ppo_curriculum_s44_v3` (**Float32**) | **93.8%** | `5812.9` | **25.1 m** | Refined `alive_bonus=2.0` + 16 `S7` topologies |
| `ppo_int8_espdl` (**INT8 `s44_v3`**) | **93.8%** | `5771.9` | **25.3 m** | `12,176 B`, `RMSE = 0.01000` vs Float32 (`S7`: `15.0 m` CT) |
| `ppo_curriculum_s44` (`v1`) | `95.3%` | `4249.3` | `28.0 m` | Initial curriculum champion |
| `ppo_direct_s42` (No-Curriculum) | `48.4%` | `-1469.3` | `33.4 m` | Uniform stage mix collapses under strict envelope |

- **Quantization Parity ([export report](experiments/exported_policy/autopilot_actor_export_report.json)):** `INT8` packs into **`12,176` bytes** (`max_abs_err = 0.04610`, `mean_abs_err = 0.00755`, `RMSE = 0.01000`); `INT16` packs into **`26,480` bytes** (`RMSE = 0.00047`).
- **Process-Boundary UDP SIL Co-Simulation ([host_cosim_results.json](experiments/host_cosim_results.json)):** `27,000` quantized `INT8` runtime packets served with **`0` failsafe fallbacks** (`1.54 ms` median inference, `1.73 ms` median UDP RTT).

![Frozen Comparison](reports/figures/fig2_frozen_comparison.png)

---

## Curriculum & 16 Waypoint Topologies

Instead of throwing a random policy straight into wind gusts and 3D waypoints, [ppo_curriculum.json](configs/training/ppo_curriculum.json) gates progression sequentially from `S1` through `S7`, locking `1-cosine` gusts until calm + steady-wind straight tracking pass:

1. `S1_attitude` — Roll/pitch stabilization & attitude step tracking
2. `S2a_straight_calm` / `S2b_straight_wind` — Ground-track alignment & wind crabbing (**gust gate**)
3. `S3_level_flight` — Coupled altitude + airspeed regulation (`200 / 300 / 400 m`)
4. `S4_combined_refs` — Combined heading, altitude ramps, and IAS steps
5. `S5_coordinated_turns` — Smooth turn coordination + gust rejection
6. `S6_geometric_paths` — Continuous-curvature racetracks, orbits, S-curves, figure-8s
7. `S7_waypoints` — **16 randomized 3D waypoint topologies** (`polygon`, `slalom_corridor`, `dogleg_climb`, `horizontal_scan`, `vertical_scan`, `spiral_climb`, `spiral_descend`, `zigzag_sweep`, `bowtie_cross`, `box_patrol`, `staircase_ridge`, `double_s_valley`, `helix_orbit`, `star_pentagram`, `clover_leaf`, `random_smooth`) spanning `150–500 m` with `400 m` C1 corner fillets

---

## Quickstart

### 1. Setup

```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -e ".[dev,export]"
```

### 2. Verify Everything Passes

```powershell
.\.venv\Scripts\pytest.exe -v
```

### 3. Train, Evaluate & Export

```powershell
# Curriculum training (or warm-start refinement with --resume)
.\.venv\Scripts\python.exe scripts\train.py --run-dir experiments\ppo_run --seed 44

# Evaluate PPO & PID on frozen held-out test suite
.\.venv\Scripts\python.exe scripts\eval_pid.py
.\.venv\Scripts\python.exe scripts\evaluate.py --ppo ppo_curriculum_s44_v3=experiments/ppo_curriculum_s44_v3/final_model.zip

# Export Float32 -> INT8 & INT16 .espdl + verify closed-loop parity
.\.venv\Scripts\python.exe scripts\export_policy.py --model-zip experiments\ppo_curriculum_s44_v3\final_model.zip

# Process-boundary UDP SIL co-simulation
.\.venv\Scripts\python.exe scripts\run_host_cosim.py --model-zip experiments\ppo_curriculum_s44_v3\final_model.zip --calib-npz experiments\exported_policy\autopilot_actor_test_vectors.npz

# Regenerate comparison figures & Markdown tables
.\.venv\Scripts\python.exe scripts\generate_paper_artefacts.py `
  --curriculum-manifests experiments\ppo_curriculum_s42\manifest.json experiments\ppo_curriculum_s43\manifest.json experiments\ppo_curriculum_s44\manifest.json experiments\ppo_curriculum_s44_v2\manifest.json experiments\ppo_curriculum_s44_v3\manifest.json `
  --direct-manifest experiments\ppo_direct_s42\manifest.json `
  --frozen-eval experiments\frozen_eval_results.json `
  --export-report experiments\exported_policy\autopilot_actor_export_report.json `
  --quant-closed-loop experiments\exported_policy\quantized_closed_loop.json `
  --cosim-report experiments\host_cosim_results.json
```

---

## Repository Structure

```text
PureRL-FlightController/
├── configs/                 # Aircraft envelope, reward v1.4.0, COTS sensors, curriculum & eval suites
├── docs/                    # Schema, MDP/reward spec, protocol, audit & ESP32-S3 build notes
├── embedded/                # Binary UDP SIL wire protocol, host runtime & ESP-IDF C++17 firmware
│   └── esp_idf/main/        # CMake + ESP-DL PolicyRunner / SensorHAL / ActuatorHAL skeleton
├── experiments/             # Saved manifests, frozen benchmark JSONs, co-sim & quantized metadata
├── reports/                 # Paper draft, generated results tables, plots & showcase media
├── scripts/                 # Clean CLI entrypoints (train, evaluate, export_policy, run_host_cosim, ...)
├── src/
│   ├── controllers/         # Classical cascaded PID baseline
│   ├── envs/                # FixedWingEnv, rewards, wind/1-cosine gusts, 16 S7 waypoint tasks
│   ├── evaluation/          # Frozen 8-seed test suite & metrics
│   ├── export/              # ESP-PPQ INT8/INT16 quantization & parity checker
│   ├── reporting/           # Figure & table generators
│   ├── rl/                  # Curriculum gating, ClippedActorMLP extractor, SB3 PPO trainer
│   └── sim/                 # 200 Hz JSBSim adapter, actuator lag/rate limits, COTS sensor models, schema
└── tests/                   # 45 unit + integration tests (FDM, env, PID, RL, export parity, UDP co-sim)
```

---

## Scope & Honest Limitations

- **Airframe Scope:** Validated on the fixed JSBSim `c172p` dynamics (`S1`–`S7`); cross-airframe transfer and autonomous runway takeoff (`S8`) are out of scope ([LIMITATIONS.md](docs/LIMITATIONS.md)).
- **ESP32-S3 Hardware Build:** The firmware skeleton (`embedded/esp_idf/`) matches the exported `.espdl` tensor contract and wire protocol, while on-target `idf.py build` / FreeRTOS cycle timing remains ready to compile on a host with Espressif ESP-IDF v5.3+ installed ([ESP32_BUILD_REPORT.md](docs/ESP32_BUILD_REPORT.md)).
- **Sharp Hairpin Turns under Strict Kills:** In [s7_16_topologies_poster.png](reports/figures/s7_16_topologies_poster.png), aggressive switchback topologies (`horizontal_scan`, `vertical_scan`, `zigzag_sweep`, `bowtie_cross`, `star_pentagram`) visibly trigger `[KILL(max_roll)]` at `60°` bank rather than masking instability — demonstrating the safety envelope working as intended.
