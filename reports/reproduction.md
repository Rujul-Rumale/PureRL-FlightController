# Phase 0: Repository Inventory & Paper Reproduction Report

**Branch:** `rev8-rigor-goal`  
**Base Commit Hash Verified:** `fec25c0d8805e67c14fc267c979321c0f759f86f`  
**Python Environment Used:** `.venv\Scripts\python.exe` (Python 3.11.9, PyTorch `2.15.0+cpu`, JSBSim `1.3.3`, pytest `9.2.0`). Global `python` on Windows PATH lacks `torch`/`jsbsim`.  
**Baseline Test Suite Check (`pytest tests -q` before edits):** `88 passed, 10 warnings in 166.61s`.

---

## 1. Context Path Verification

| Claimed Path (from `/goal` Context / Paper) | Exists? | Actual Repository Path / Finding | Status |
|---|---|---|---|
| `configs/environment/rev8_altitude.json` | Yes | `configs/environment/rev8_altitude.json` | **Matched** |
| `configs/training/rev8_altitude.json` | Yes | `configs/training/rev8_altitude.json` | **Matched** |
| `configs/aircraft/rev8_22.json` | Yes | `configs/aircraft/rev8_22.json` (notes stale `policy_schema: "rev8-40x5-v1"`, overridden by env config `"rev8-44x5-v2"`) | **Matched** |
| `configs/sensors/cots_esp32s3_suite.json` | Yes | `configs/sensors/cots_esp32s3_suite.json` | **Matched** |
| `src/envs/wind.py` | Yes | `src/envs/wind.py` | **Matched** |
| `scripts/paper/pid_rev8.py` | Yes | `scripts/paper/pid_rev8.py` | **Matched** |
| `models/aircraft/rev8_22.xml` | **No** | `models/aircraft/rev8_22/rev8_22.xml` | **Mismatched path** |
| `experiments/runs/rev8_altitude_s81` | Yes | `experiments/runs/rev8_altitude_s81` (63 `validation_*.json.gz` files, final checkpoint `rollout_0003096576.zip`) | **Matched** |
| `trainer.py` | **No** | `src/rl/trainer.py` | **Mismatched path** |
| `fixed_wing_env.py` | **No** | `src/envs/fixed_wing_env.py` | **Mismatched path** |
| `embedded/common/protocol.h` | Yes | `embedded/common/protocol.h` (`NFWA_OBS_DIM in {30,39}`, `NFWA_ACT_DIM=4`, not `44x5`) | **Matched** |

Additional notable repository files inventoried:
- Airframe XMLs: `models/aircraft/rev8_{20,22,24}/rev8_{20,22,24}.xml`, `models/aircraft/uav_rev7_{2kg_3s,3s,4s}/`.
- OpenVSP / VSPAERO artifacts: `models/rev8/{REV8.vsp3, clean.polar, full.polar, pitch.polar, roll.polar, yaw.polar, mixed.polar}`.
- Existing frozen/eval suites: `configs/evaluation/{frozen_test_suite, missions_v2_test, missions_v2_validation}.json` (note `frozen_test_suite.json` still references `c172p.json`, confirming no REV8 frozen 200-seed test suite existed prior to this goal).
- Saved paper artifacts: `experiments/runs/rev8_paper_benchmarks/{benchmarks, stress_traces_full, propulsion_empirical, quant_and_sensors, launch_land}.json` and `reports/paper_draft/{paper.tex, PAPER_DRAFT.md, tables/rev8_paper_tables.md}`.

---

## 2. Live Deterministic Simulation Reproduction Checks

Running `scripts/goal/reproduce_phase0.py` (`experiments/runs/rev8_goal_v2/phase0_reproduction.json`) re-executed 8 representative closed-loop JSBSim episodes directly via `_evaluate_task_worker` and `_run_trace_worker` and compared them against the saved JSON records:

| Suite | Controller | Case / Family | Seed | Saved vs. Live Outcome | Status |
|---|---|---|---|---|---|
| `s8_long_families` | `PID_L1` | `transit` | `19100` | `survived=True, completed=True, ct_rms_m=0.436` | **Matched (bit-for-bit)** |
| `s8_long_families` | `PPO_s81_latest` | `orbit` | `19103` | `survived=True, completed=True, ct_rms_m=7.696` | **Matched (bit-for-bit)** |
| `gust_stress` | `PPO_s81_latest` | `sev_6p0_orbit` | `18602` | `survived=False (min_tas), ct_rms_m=7.349` | **Matched (bit-for-bit)** |
| `gust_stress` | `PID_L1` | `sev_6p0_orbit` | `18602` | `survived=True, completed=True, ct_rms_m=3.196` | **Matched (bit-for-bit)** |
| `crosswind_sweep` | `PID_L1` | `cw_3.0mps` (`orbit`) | `18701` | `survived=False, steps=1, min_tas (3.0 m/s)` | **Matched (bit-for-bit, reproduces bug)** |
| `crosswind_sweep` | `PPO_s81_latest` | `cw_6.0mps` (`transit`) | `18700` | `survived=True, completed=False, ct_rms_m=15.324` | **Matched (bit-for-bit)** |
| `oei_fault` | `PID_L1` | `left_persistent_orbit` | `18801` | `survived=True, completed=True, ct_rms_m=2.521` | **Matched (bit-for-bit)** |
| `oei_fault` | `PID_L1` | `right_persistent_orbit` | `18801` | `survived=False (max_alt_deviation)` | **Matched (bit-for-bit)** |

---

## 3. Audit of Every Claimed Paper Number (`reports/paper_draft/paper.tex` & `rev8_paper_tables.md`)

### A. Table I (`paper.tex` `tab:sensors` & `tab:propulsion_match`) & Section IV Propulsion Numbers

| Paper Claim | Saved JSON / Repo Value | Status |
|---|---|---|
| `rev8_22` JSBSim trim @ 11 m/s: `82.81%`, `148.74 W`, `13.40 A`, `alpha=2.44 deg`, `tail=-16.11 deg`, `+1.126 m/s` climb est | `reports/rev8/trim.csv` & `propulsion_empirical.json`: `throttle=0.8281`, `electrical_W=148.737`, `amps=13.400`, `alpha=2.4426`, `tail_deg=-16.110`, `climb_est=1.1255` | **Matched** |
| `uav_rev7_3s` @ 11 m/s: `97.70%`, `106.10 W`, `tail=-18.23 deg`, `+0.0771 m/s` | `reports/rev8/trim.csv`: `throttle=0.9770`, `electrical_W=106.097`, `tail_deg=-18.228`, `climb_est=0.0771` | **Matched** |
| `rev8_20`: `81.86%`, `144.70 W`, `alpha=1.82 deg`, `+1.304 m/s`; `rev8_24`: `83.90%`, `153.36 W`, `alpha=3.07 deg`, `+0.969 m/s` | `reports/rev8/trim.csv`: exact to rounding | **Matched** |
| Prop matching Table II (`APC 10x4.5MR` `33.0 W`/`85.7 min`/`+3.08`; `APC 10x5E` `24.3 W`/`116.5 min`/`+3.71`; `APC 10x4.7SF` `33.3 W`/`84.9 min`/`+4.61`; `ANCF 10x5` `26.9 W`/`105.0 min`/`+3.16`; `APC 10x5 Sport` `25.8 W`/`109.5 min`/`+3.94`; `MAS 10x5` `35.6 W`/`79.6 min`/`+3.78`; `GWS 10x4.7SF` `39.8 W`/`71.2 min`/`+4.30`) | `propulsion_empirical.json` (`model_apc_10x45mr` `W=33.05`, `apce_10x5` `24.3`, etc.) | **Matched** (model discrepancy between `33 W` BEMT on `full.polar` vs `148.74 W` JSBSim audited in Phase 1) |
| Manufacturer static bench curves (`EMAX MT2213` 640 gf / 12.55 N, `SunnySky X2212` 870 gf / 17.06 N, `T-Motor AIR2216 4S` 1332 gf) | Hardcoded datasheet tables in `scripts/paper/propulsion_empirical_study.py` | **Matched to script**; raw datasheets not locally archived |

### B. Table III (`tab:benchmarks` in `paper.tex` / Table II in `rev8_paper_tables.md`)

| Suite / Controller | Claimed Surv / Comp / CT / Alt / IAS / Roll | Saved `benchmarks.json` Values | Status |
|---|---|---|---|
| `S8_long` `PID_L1` (`N=8`) | `100% / 100% / 3.60 / 0.31 / 0.107 / 4.94` | `1.0 / 1.0 / 3.6 / 0.313 / 0.107 / 4.942` | **Matched** |
| `S8_long` `PPO_s81_best` (`N=8`) | `100% / 100% / 6.81 / 0.55 / 0.104 / 5.25` | `1.0 / 1.0 / 6.807 / 0.553 / 0.1043 / 5.247` | **Matched** |
| `S8_long` `PPO_s81_latest` (`N=8`) | `100% / 100% / 5.38 / 0.54 / 0.155 / 5.26` | `1.0 / 1.0 / 5.385 / 0.543 / 0.155 / 5.256` (rounded 5.385 -> 5.38/5.39) | **Matched** |
| `S7_waypoints` (`N=16`, `PID_L1`, `PID_L1_diff`, `PPO_s81_latest`) | `3.63 / 3.78 / 5.42` CT | `3.629 / 3.784 / 5.422` CT | **Matched** |
| `Capture Offset 45-60 deg` (`N=8`) | `5.28 / 6.11 / 6.75` CT | `5.279 / 6.107 / 6.755` CT | **Matched** |
| `Vertical Step Targets` (`N=3` mean over 180/200/220 m) | `0.33 / 2.28 / 0.33 / 0.32 / 0.49` Alt | `0.326 / 2.283 / 0.326 / 0.321 / 0.495` Alt | **Matched** (Note: prose quotes `220 m`-only numbers `3.485 m` vs `0.256 m` vs `0.529 m`, which match `case_tag=="step_220m"` in `episodes`, while CT on `step_220m` for `PPO_s81_latest` is `13.005 m` — omitted in prose!) |
| `S4A Ramps` (`N=6`) | `100% surv / 0% comp / 0.30, 3.80, 10.76` CT | `1.0 / 0.0 / 0.299, 3.798, 10.76` | **Matched** |
| `Mass Gen` (`rev8_{20,22,24}`, `N=8` each) | `PID` `3.49, 3.54, 3.60`; `PPO` `5.53, 5.40, 6.01`, `87.5%` comp on `rev8_24` | Exact match | **Matched** |
| `Gust (mild_2p5, mod_4p5, sev_6p0)` (`N=4`) | `PID` `100%`; `PPO_latest` `100% / 100% / 75%` (`6.24 m` CT) | Exact match | **Matched** |
| `OEI` (`left/right`, `transient_15s/persistent`, `N=2`) | `PID` `100%/100%/50%/100%`, `PPO` `50%` `left_persistent` (`0%` comp, `36.56 m`), `50%` `right_persistent` (`17.61 m`) | Exact match | **Matched** |

### C. Gust, Crosswind & Symmetric OEI (`stress_traces_full.json`, `tab:gust_crosswind`)

| Paper Claim | Saved `stress_traces_full.json` Value | Status |
|---|---|---|
| `sev_6p0` (`N=4`, 5 controllers) | `PID_L1`/`PID_L1_diff` `100%` (minIAS `8.11`), all 3 `PPO` `75%` (minIAS `7.88-7.90`) | **Matched** |
| `multi_4p` (`N=4`, 4 controllers) | `PID_L1`/`PID_L1_diff` `100%` (minIAS `7.902/7.901`), `PPO_best/latest` `25%` (`7.874/7.866`) | **Matched** |
| `Crosswind sweep` `PID_L1` `3.60-3.82 m` CT vs `PPO` `4.88 -> 11.21 m` (`cw_3.0..6.0` `orbit` fail at `t=0.02s`) | `PID_L1` `3.604-3.816`, `PPO_latest` `4.879-11.211`; `cw_3.0..6.0` `orbit` fail at `steps=1` (`min_tas` `6.78, 5.341, 3.925`) | **Matched** (confirms post-reset wind bug) |

### D. Quantization & Sensor Ablation (`quant_and_sensors.json`, `tab:quant_sensor`)

| Paper Claim | Saved `quant_and_sensors.json` Value | Status |
|---|---|---|
| Open-loop 44x5 (`7,365` params, `3,360` vectors) `INT16` `24,224 B (23.7 KB)` max `0.001652`; `INT8` `13,136 B (12.8 KB)` max `0.092589` | Exact match | **Matched** |
| Closed-loop `N=12` (`FP32/INT16/INT8`): `100%` surv, `S7` `100%` comp, CT `7.18 / 7.18 / 8.40 m`, Alt `0.72 / 0.72 / 0.69 m` | `7.179 / 7.179 / 8.405 m`, `0.719 / 0.719 / 0.686 m`, overall comp `0.6667` (`8/12` because 4 `S4A` runs have `wp_active=False`) | **Matched** (column relabeling clarity noted) |
| Pitot slew `0.02 Pa -> 5.00 Pa`: `0.00666 -> 0.04427` (`6.6x`) | Exact match (`0.00666 -> 0.04427`, `CT 9.038 -> 8.982 m`) | **Matched** |
| Claimed ESP32-S3 hardware deployability ("Edge-Deployable" in title/abstract) | **No on-device ESP32-S3 latency/RAM benchmark recorded** in repo (`embedded/` targets `39x4`/`30x4` protocol) | **Not Reproducible on Hardware** (simulation/ESP-PPQ only) |

### E. Launch & Landing (`launch_land.json`, `tab:launch_land`)

| Paper Claim | Saved `launch_land.json` Value | Status |
|---|---|---|
| Safe `T1` (`0.35 s` arm): `rev8_20` `71.4%` (`8.0`), `rev8_22` `57.1%` (`8.5`), `rev8_24` `42.9%` (`9.0`), `sunnysky_3s` `66.7%` (`8.0`), `rev7_pusher_3s` `0.0%` | Exact match (`30/42`, `24/42`, `18/42`, `28/42`, `0/42`) | **Matched** |
| Mean belly sink (`m/s`): `0.408 / 0.422 / 0.441` and range `206.1 / 209.2 / 205.9 m` | `0.4079 / 0.4216 / 0.4410 m/s`; `206.06 / 209.17 / 205.94 m` | **Matched** |
| Prose claim `"22.8 m grass slideout assuming mu = 0.45"` | Actual `rev8_22` mean `slideout_m` is **`26.73 m` overall** and **`24.55 m` at `mu_turf = 0.45`** (`N=27`) | **Mismatched** |

### F. Consistency & Structural Bugs Flagged for Phase 1 Audit

1. **Eq. 5 vs `pid_rev8.py`:** Equation 5 (`atan(V_g^2 kappa / g) + 1.25 e_chi - 0.017 e_ct`) has NO geometric Park $L_1$ lookahead circle, despite being labeled `PID_L1` / `$L_1$-style`.
2. **CG (`fig1(c)` vs `rev8.py`):** `fig1(c)` legend says `CG 303 mm`, whereas `models/rev8/full.vspscript` ran with `Xcg = 0.307365811 m` (`307.366 mm`).
3. **Diagram `S8_long` range & axis labels:** `diagrams/rev8_curriculum_lifecycle.tex` prints `S8_long 10--45 km`, whereas `configs/environment/rev8_altitude.json` specifies `[15, 30] km`; `diagrams/rev8_airframe_mixers.tex` swaps `+y`/`-y` port/starboard prop labels relative to JSBSim `+Y = starboard`.
4. **Three `S7` CT numbers for `PPO_s81_latest`:** `5.42 m` (Table III, `S7_waypoints`, `N=16`), `7.18 m` (Table V Quant FP32, `8 S7 + 4 S4A`, `N=12` unheld-out seeds), `9.04 m` (Table V Pitot nominal, `4 S7 + 2 S4A`, `N=6`). Different suites/seeds cleanly explain the split, but the table needed explicit disaggregation.
