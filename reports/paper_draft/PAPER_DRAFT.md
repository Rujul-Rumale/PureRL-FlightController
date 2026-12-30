# Edge-Deployable Deep Reinforcement Learning vs. Classical Guidance for a 2.2 kg Twin-Tractor Fixed-Wing UAV (REV8)

**Authors:** Major Project Research Group  
**Targets:** `IEEEtran` Manuscript ([paper.tex](paper.tex), [paper.pdf](paper.pdf)) · Canonical Tables ([rev8_paper_tables.md](tables/rev8_paper_tables.md))

---

## Abstract

We present an end-to-end aerodynamic, propulsive, guidance, disturbance-rejection, fault-tolerance, edge-quantization, and terminal-envelope investigation of the **REV8** 2.2 kg twin-tractor V-tail fixed-wing UAV (`2.286 m` span, `0.4783 m^2` Clark Y `+2 deg` wing, counter-rotating `10x4.5` tractors). Bridging OpenVSP/VSPAERO vortex-lattice polars into a `200 Hz` JSBSim 6-DOF flight-dynamics simulator stepped at `50 Hz` under datasheet-grounded COTS ESP32-S3 sensor models, we evaluate a 44-input, 5-output (`7,365`-parameter) Proximal Policy Optimization (PPO) controller (`rev8-44x5-v2`) with direct symmetric V-tail ruddervator mixing (`+-25 deg`) and bounded differential thrust (`<= 25%`) trained across an 11-stage WGS84 and vertical-profile curriculum (`3,096,576` transitions). Cross-validating the simulator propulsion model against `104` raw UIUC low-Reynolds propeller files and three commercial 2212/2213/2216 static bench curves exposes conservative 3S thrust derating (`10.67 N` twin vs. `12.55–17.06 N` physical hardware) and quantifies cruise endurance expansion from `85.7 min` (`APC 10x4.5MR` ref) to `116.5 min` (`APC 10x5E`) and `105.0 min` (`Aeronaut CAM 10x5` folding) on a `3S 5 Ah` battery.

Across **`225` held-out stress rollouts** (`benchmarks.json`) plus **`100` targeted crosswind, multi-gust, and symmetric one-engine-inoperative (OEI) telemetry runs** (`stress_traces_full.json`) matching an identical noisy sensor boundary, the `3.10M`-step PPO actor completes `100%` of nominal `15–30 km` `S8_long` routes (`5.38 m` cross-track, `0.54 m` altitude RMS) and cuts `220 m` step-climb error from `3.485 m` (position-only legacy PID) to `0.256 m`. However, out-of-distribution disturbance tests—motivated directly by finding **`allow_gusts = false`** and **`gust_gate_stages = []`** in the training configs—reveal critical robustness gaps: tuned curvature-feedforward `PID_L1` sustains `100%` survival under both two-pulse `6.0 m/s` (`sev_6p0`) and four-pulse (`multi_4p`) discrete `1 - cos` gusts, whereas all three PPO checkpoints breach the `8.0 m/s` `min_tas` floor (`75.0%` survival on `sev_6p0`; `25.0%` on `multi_4p`). Symmetric left- vs. right-engine OEI traces on clockwise orbits uncover an **inside- vs. outside-engine turn asymmetry** in which right-engine failure drives `-12 deg` to `-17.1 deg` sideslip, V-tail saturation, and `-30 m` altitude-loss violations across *all* controllers. Post-training quantization via `esp-ppq` preserves exact closed-loop parity at `INT16` (`23.7 KB`, `7.18 m` CT vs. `7.18 m` FP32), while Pitot ablations expose a `6.6x` actuator-slew rise from `0.02 Pa` to `5.00 Pa` RMS (`SDP33` uses `4.85%` span at `11 m/s`). Finally, a standalone 3-DOF Wieselsberger ground-effect study bounds safe hand launch (`v0 >= 8.5 m/s`) and prop-off belly landing (`h <= 2.5 m` cut, `0.408–0.441 m/s` mean sink).

---

## 1. Introduction & Motivation

Sub-2.5 kg autonomous fixed-wing UAVs operate in a fundamentally different flight regime from full-scale general aviation surrogates: chord Reynolds numbers fall in `Re ~ 1.5–2.5 x 10^5`, static thrust-to-weight ratios sit around `(T/W)_0 ~ 0.45–0.80`, and airspeed envelopes remain tight relative to ambient atmospheric gusts. Evaluating RL controllers exclusively on full-scale surrogates hides actuator rate saturation, propeller-failure asymmetries, low-dynamic-pressure Pitot noise amplification, and ground-clearance constraints during hand launch and belly landing.

The **REV8 Twin-Tractor** platform was developed to break through the propulsion ceiling of the earlier single-pusher 3S prototype (`uav_rev7_3s`), which required `97.70%` trim throttle at `11.0 m/s` IAS (`106.10 W`, only `+0.0771 m/s` climb margin) and failed to trim at or above `11.5 m/s`. Moving thrust onto twin counter-rotating `10-inch` tractor propellers flanking a `2.286 m` wing restores `+1.126 m/s` climb margin at `2.2 kg` and adds direct differential-thrust yaw authority. At the same time, it introduces coupled V-tail ruddervator saturation (`+-25 deg`), strong asymmetric OEI yaw moments, exposed lower blade tips (`z_tip = -0.149 m`), and tight airspeed-error scaling behind COTS differential-pressure sensors.

This paper delivers five reproducible, transparently audited engineering pillars:
1. **OpenVSP/VSPAERO Digital Twin, Mixers & Datasheet Sensor Suite:** Complete geometry, mixing laws, control-authority tests, and COTS ESP32-S3 sensor noise specs.
2. **Empirical 2212-Class Motor & UIUC 10-Inch Propeller Cross-Validation:** Parsing `104` raw UIUC files plus `3` commercial dynamometer curves to quantify simulator thrust derating and cruise endurance sensitivity.
3. **11-Stage Curriculum (`3.10M` Steps) & Fair Multi-Controller Benchmarks:** Full `63`-checkpoint convergence extraction alongside `225` held-out episodes matching an identical noisy sensor interface across PPO checkpoints and analytical `PID_L1` baselines.
4. **Deep Multi-Channel Gust, Crosswind & Symmetric OEI Forensics (`100` Extra Runs):** Answering *why* gusts were absent during training, capturing full `28`-channel (`10 Hz`) traces of failing `sev_6p0_orbit` and `multi_4p` gusts, sweeping steady crosswinds (`0–6 m/s`), and explaining the clockwise-orbit left- vs. right-engine OEI asymmetry.
5. **ESP32-S3 Quantization, Pitot Coupling & Terminal Launch/Landing Envelopes:** Closed-loop `.espdl` parity (`FP32/INT16/INT8`), Pitot noise-to-slew amplification, and 3-DOF Wieselsberger ground-effect boundaries (`T1` hand launch & `L1` prop-off belly landing).

---

## 2. Related Work Context

Nonlinear `L1` path-following guidance (`Park, Deyst, and How 2004`) supplies analytic curvature feedforward (`arctan(V_g^2 * kappa / g)`) with predictable damping under steady crosswinds, while Total Energy Control Systems (`TECS`, `Lambregts 1983`) decouple total specific energy (thrust) from kinetic/potential energy distribution (pitch). Learning-based flight controllers using PPO (`Schulman et al. 2017`; `Bohn et al. 2019`) demonstrate agile closed-loop tracking, yet published benchmarks frequently omit gust robustness, OEI asymmetries, and sensor-quantization coupling. This study places PPO and a tuned vertical-rate `PID_L1` controller behind the exact same noisy observation boundary (`ICM-42688-P`, `BMP390`, `SDP33`, `MAX-M10S`, `RM3100`) and grounds propulsion physics in UIUC low-Reynolds wind-tunnel measurements (`Brandt and Selig 2011`).

---

## 3. REV8 Platform Architecture, Mixers & COTS Sensor Suite

![REV8 Closed-Loop Architecture Diagram](../figures/rev8_paper/diag1_system_architecture.png)

The closed-loop stack executes an analytic WGS84 route generator and vertical profiler at `50 Hz`, feeding noisy synthetic measurements from `cots_esp32s3_suite.json` into the `44`-dimensional `rev8-44x5-v2` observation builder. Either the PPO actor or `REV8CascadedPID` outputs `u_t in [-1, 1]^5`, filtered through first-order servo lags and mixers before stepping JSBSim~v1.3.3 at `200 Hz` (`4` physics substeps per control tick).

### 3.1 Geometric & Inertial Parameters

![REV8 Planform, Mixers & Clearance Diagram](../figures/rev8_paper/diag2_airframe_mixers.png)

From OpenVSP (`models/rev8/twin.vspscript`, `cut.vspscript`), REV8 spans `b = 2.286003 m` (`S = 0.478258 m^2`, `AR = 10.927`, `c_bar = 0.209211 m`, Clark Y `+2 deg` incidence) with an `860 mm` fuselage and a `30 deg` V-tail carrying `+-25 deg` ruddervators. Three mass configurations share identical external aerodynamics: `rev8_20` (`2.0 kg`), nominal `rev8_22` (`2.2 kg`), and `rev8_24` (`2.4 kg`). Battery center sits at `139 mm`, CG at `[303.0, 0, 5.0] mm`, `AERORP` at `[307.366, 0, 5.0] mm`, and neutral point at `319.58 mm` (`7.93%` static margin). Twin `10 in` (`D = 0.254 m`) counter-rotating tractors sit at `x = 196.014 mm, y = +-350.0 mm, z = -22.0 mm`, placing lower blade tips at **`z_tip = -0.149 m`** below the fuselage belly datum.

### 3.2 V-Tail & Differential-Thrust Mixing Laws

Servo dynamics (`tau = 0.04 s`, `4.0/s` rate limit, `1`-step delay on surfaces; `tau = 0.10 s`, `2.0/s` rate limit on throttle) feed the symmetric V-tail and bounded differential mixers:

```text
tau_R = clip(u_elev + u_rud, -1, 1),     tau_L = clip(u_elev - u_rud, -1, 1)
delta_e = 0.21817 * (tau_R + tau_L),     delta_r = 0.21817 * (tau_R - tau_L)
u = 0.5 * (u_thr + 1) in [0, 1],         Delta = min(0.25, u, 1 - u) * u_diff
u_L = (u + Delta) * fcs/left-health,     u_R = (u - Delta) * fcs/right-health
```

Because cruise trim sits at `u_elev = -0.644` (`delta_e = -16.11 deg`), only `0.356` of normalized stroke remains before one ruddervator hits `-25 deg` during combined pitch and yaw demand. Likewise, `min(0.25, u, 1-u)` shrinks differential yaw authority to zero whenever average throttle saturates near `0` or `1`. Open-loop `0.5 s` step tests (`11.0 m/s`) confirm `+0.5` differential thrust produces `r = +0.0550 rad/s` with just `+0.094 deg` roll coupling, whereas single-engine loss (`left/right-health = 0`) injects `r = -/+ 0.1801 / +0.1804 rad/s` (**`3.3x` stronger yaw moment**), `-/+ 0.478 deg` bank, and speed sag to `10.82 m/s` within `0.5 s`.

### 3.3 VSPAERO Polars & Closed-Loop JSBSim Trim Advantage

![REV8 VSPAERO Polars and JSBSim Trim Curves](../figures/rev8_paper/fig1_rev8_vspaero_aerodynamics.png)

Six VSPAERO vortex-lattice sweeps (`clean`, `full`, `roll`, `pitch`, `yaw`, `mixed`) at `Re = 2.12e5` yield `clean` `CL(0, 2, 4 deg) = {0.4619, 0.6423, 0.8215}` (`CMy = -0.0919` to `-0.1207`) and `full` airframe `CL = {0.4398, 0.6219, 0.8044}` (`CMy = -0.0831` to `-0.1044`, `L/D > 23` near `4 deg` AoA). In closed-loop `200 m` MSL JSBSim trims at `11.0 m/s`:
- **`uav_rev7_3s` (single pusher):** `97.70%` throttle (`106.10 W`, tail `-18.23 deg`, `+0.0771 m/s` climb margin; fails `>= 11.5 m/s`).
- **`rev8_20` (`2.0 kg` twin):** `81.86%` throttle (`144.70 W`, `alpha = 1.82 deg`, `+1.304 m/s` climb estimate).
- **`rev8_22` (`2.2 kg` twin):** `82.81%` throttle (`148.74 W`, `13.40 A`, `alpha = 2.44 deg`, tail `-16.11 deg`, `+1.126 m/s` climb estimate; trims up to `12.25 m/s`).
- **`rev8_24` (`2.4 kg` twin):** `83.90%` throttle (`153.36 W`, `alpha = 3.07 deg`, `+0.969 m/s` climb estimate; trims up to `12.0 m/s`).

### 3.4 Datasheet-Grounded COTS Sensor Suite & Envelope Limits

From `configs/sensors/cots_esp32s3_suite.json` (`cots_esp32s3_v1`):
| Sensor / Module | Rate | Noise / RMS | Bias / Tolerance |
|---|---:|---|---|
| ICM-42688-P Gyro | 50 Hz | `0.0028 dps/sqrt(Hz)` | `+-0.5 dps` ZRO, `0.5%` scale |
| ICM-42688-P Accel | 50 Hz | `70 ug/sqrt(Hz)` | `+-0.02 g` zero-g, 16-bit |
| BMP390 Barometer | 50 Hz | `0.02 Pa` RMS | `+-3.0 Pa` (`12.01 Pa/m`) |
| SDP33 Pitot Tube | 50 Hz | `0.02 Pa` floor | `+-1500 Pa` FSR, `3%` span tol |
| u-blox MAX-M10S | 10 Hz | `1.5 m` horiz CEP | `0.05 m/s` vel median |
| RM3100 AHRS Eff. | 50 Hz | `0.15 deg` att / `0.25 deg` hdg | `0.5 deg` att / `1.0 deg` hdg tol |

Hard episode-termination bounds (`rev8_22.json`): AGL in `[15.0, 3000.0] m`, `|roll| <= 45 deg`, `|pitch| <= 25 deg`, `TAS in [8.0, 16.0] m/s` (`min_tas` / `max_tas`), angular rate `<= 2.0 rad/s`, `|CT| <= 100.0 m`, and `|alt_dev| <= 30.0 m`.

---

## 4. Empirical 2212-Class Motor & UIUC 10-Inch Propeller Cross-Validation

REV8's `EstimatedPropulsionMap` anchors on `uav_rev7_propulsion.json` static 3S points derated by `0.8x` (**`5.335 N`/motor, `10.67 N` twin, `(T/W)_0 = 0.495`**) and applies thrust lapse from an `APC 10x4.5MR` table (`CT0 = 0.1076`, zero-thrust `J_0 = 0.5879`). Cross-checking against `104` raw UIUC wind-tunnel/static `.txt` files and three commercial dynamometer sheets (**EMAX MT2213 935 KV:** `12.55 N` twin, `T/W = 0.582`; **SunnySky X2212 980 KV:** `17.06 N` twin, `T/W = 0.791`; **T-Motor AIR2216-II 920 KV 4S:** `26.12 N` twin, `T/W > 1.21`) confirms the simulator is intentionally conservative relative to real 3S hardware by `15%–37%` and reaches zero thrust prematurely (`J_0 = 0.5879` vs. `>0.67` on `APC 10x5E`).

| Prop / Model | Source | Peak Eta | Static CT0 | 11 m/s RPM | Elec Power (W) | 3S 5Ah Endur. (min) | Max 3S Climb (m/s) |
|---|---|---:|---:|---:|---:|---:|---:|
| APC 10x4.5MR (Sim Ref) | APC 7000 RPM Sim | 0.612 | 0.1076 | 4956 | 33.0 | 85.7 | +3.08 |
| APC 10x5E (Thin Elec) | UIUC (6710 RPM) | 0.665 | 0.0994 | 4470 | 24.3 | 116.5 | +3.71 |
| APC 10x4.7SF (Slow Flyer) | UIUC (6513 RPM) | 0.656 | 0.1299 | 4374 | 33.3 | 84.9 | +4.61 |
| Aeronaut CAM 10x5 (Fold) | UIUC (6052 RPM) | 0.680 | 0.0958 | 4680 | 26.9 | 105.0 | +3.16 |
| APC 10x5 Sport | UIUC (6309 RPM) | 0.634 | 0.1061 | 4320 | 25.8 | 109.5 | +3.94 |
| Master Airscrew 10x5 | UIUC (6517 RPM) | 0.535 | 0.1021 | 4278 | 35.6 | 79.6 | +3.78 |
| GWS 10x4.7SF | UIUC (5015 RPM) | 0.600 | 0.1374 | 4632 | 39.8 | 71.2 | +4.30 |

Polar-matched BEMT (`eta_m,esc = 0.78`, `3S 5 Ah` `85%` usable = `47.18 Wh`) explains why JSBSim trims at `148.74 W` while steady-RPM blade equilibrium predicts `24.3–39.8 W`: JSBSim's steep advance-ratio lapse and `0.8x` factor inflate cruise throttle. Upgrading to **`Aeronaut CAM 10x5` folding blades** achieves peak efficiency (`0.680`, `105.0 min`, `+22.5%`) *and* allows folding protection for belly landings.

![Empirical 2212 Bench & UIUC Wind-Tunnel Curves](../figures/rev8_paper/fig2_rev8_propulsion_empirical.png)

---

## 5. Policy Interface, PPO Hyperparameters & Full 3.10M Curriculum

The `rev8-44x5-v2` policy maps `44` clipped observations (`[-5, 5]`) through a `[64, 64]` `tanh` MLP (`ClippedActorMLP`, `7,365` trainable params, output bias `[0, -0.6444, 0, +0.6562, 0]` matching `11 m/s` trim) into `[-1, 1]^5`. Key scalings include `obs[8] = (V_ias - V_ref) / 1.0` (`15x` tighter than full-scale defaults), `obs[18] = CT / 10.0`, `obs[19] = kappa * 45.0`, `obs[30..38]` (`1/2/4 s` lookahead previews), `obs[39]` (previous differential command), and `obs[40..43]` (TECS vertical guidance cues with `climb_ref` clamped to `[-1.19, +0.60] m/s`). Note a minor config metadata mismatch: `configs/aircraft/rev8_22.json` retains `policy_schema: "rev8-40x5-v1"`, overridden at runtime by `rev8_altitude.json` (`rev8-44x5-v2`).

Training (`rev8_altitude_s81`, `seed = 81`, `16` `SubprocVecEnv` workers) used `learning_rate = 1e-4`, `n_steps = 1024`, `batch_size = 512`, `n_epochs = 6`, `gamma = 0.9993`, `gae_lambda = 0.995`, `clip_range = 0.2`, `ent_coef = 0.0002`, `vf_coef = 0.5`, `max_grad_norm = 0.5`, normalized rewards clipped to `+-10.0`, and validation every `49,152` steps across `12` seeds (`8101..8112`). Reward weights (`rev8-altitude-2`): `alt_tracking = 3.5`, `cross_track = 2.0`, `track_direction = 2.0`, `alt_recovery = 2.0`, `ias_tracking = 1.5`, `safe_bank_margin = 1.5`, `saturation = 1.5`, `att_tracking = 1.0`, `tecs_energy = 0.8`, `tecs_balance = 0.6`, `alive_bonus = 0.25`, `along_track_progress = 0.25`, `rate_damping = 0.25`, `sideslip_damping = 0.25`, `lat_accel_damping = 0.2`, `imbalance = 0.18`, `ctrl_slew = 0.05`, `power = 0.04`, `ctrl_effort = 0.01`, `+5.0` waypoint, `+20.0` completion, `-1000.0` envelope violation.

![REV8 Curriculum Lifecycle & Deployment Flow](../figures/rev8_paper/diag3_curriculum_lifecycle.png)

**Why wasn't the PPO policy trained with gusts?** Auditing both configs reveals `"allow_gusts": false` across *every single stage* (`S1`–`S8_long`) in `configs/environment/rev8_altitude.json` and `"gust_gate_stages": []` in `configs/training/rev8_altitude.json`—even though valid `gust_bounds` (`2.0–6.0 m/s` horiz, `+-2.5 m/s` vert, `2.0–6.0 s` dur) are already configured. Because this isolated paper study prohibits modifying core configs or launching multi-hour training runs, we probe the deployed checkpoints **out-of-distribution** against severe gusts and crosswinds in Section 7 to expose the exact cost of that omission.

Extracting all `63` compressed `validation_*.json.gz` checkpoints (because cached `rewards.png` stopped at `442,368` steps) traces all `10` promotions through `S7` (`2,850,816`), peaking at `957,600.04` return (`2,899,968`, `PPO_s81_best`) and ending at `3,096,576` (`PPO_s81_latest`: `12/12` seeds `100%` surv/comp, `4.767 m` CT, `0.507 m` Alt, `0.146 m/s` IAS, `0.0667 m/s` VS, `0.433 m` final alt err, `0.0` saturation).

![Full 3.10M REV8 Curriculum and Reward Curves](../figures/rev8_paper/fig3_rev8_curriculum_and_reward_3m.png)

---

## 6. Nominal, Vertical, Payload Mass & Capture Benchmarks (`225` Episodes)

All controllers operated strictly on identical noisy `obs` + `meas` inputs (`REV8CascadedPID.compute_action_from_obs`): `phi_cmd = clip(atan(V_g^2 * kappa / 9.81) + 1.25 * e_chi - 0.017 * e_ct, -0.44, 0.44)`, vertical-rate feedforward with integral trims (`k_ih = 0.00032`, `k_iV = 0.001`) and `phi^2` bank compensation (`PID_L1`), optional differential yaw damper `u_diff = -0.25 a_y + 0.125 r` (`PID_L1_diff`), and legacy position-only pitch feedback (`PID_L1_legacy`). Full 31-row tables reside in [rev8_paper_tables.md](tables/rev8_paper_tables.md).

![REV8 Closed-Loop WGS84 Navigation & Step Climbs](../figures/rev8_paper/fig4_rev8_closed_loop_wgs84.png)

- **Long-Haul `S8_long` & `S7_waypoints`:** Both `PPO_s81_latest` and `PID_L1` hit `100%` survival & completion. `PPO_s81_latest` (`5.38 m` CT, `0.54 m` Alt) improves `-21.0%` over `PPO_s81_best` (`6.81 m`) and beats `PID_L1` on continuous `spiral` (`5.10 vs. 6.74 m`) and `figure8` (`4.99 vs. 5.59 m`), while `PID_L1` holds tighter steady `CT` overall (`3.60 m` `S8_long`, `3.63 m` `S7`) and dominates abrupt `slalom` turns (`1.54 vs. 6.69 m`) via exact curvature feedforward.
- **Vertical Step Targets & `S4A` Clarification:** On the `200 -> 220 m` step climb (Fig. 4c), `PPO_s81_latest` achieves `0.256 m` RMS (`-92.7%` vs. `3.485 m` `PID_L1_legacy`) and vertical-rate `PID_L1` achieves `0.529 m` (`0.33 m` 3-target mean). On `S4A Ramps` (`+-20–60 m`), the `0.0%` waypoint completion shown in Table II **does NOT indicate failure**—`S4A_vertical` sets `wp_active = False` (no waypoints exist), and all controllers survived `100%` with `0.46–0.87 m` Alt RMS.
- **Zero-Shot Mass & Capture Offsets (Fig. 9 below):** Trained solely on `2.2 kg`, `PPO_s81_latest` survives `100%` across `2.0 kg` (`5.53 m` CT, `1.12 m` Alt) and `2.4 kg` (`6.01 m` CT, `0.50 m` Alt; the lone non-completed `rev8_24_spiral` run had `0` violations, `CT = 10.04 m`, missing waypoint timeout on the heavier spiral) and survives `100%` of `45–60 deg` / `25–30 m` offset captures (`6.75 m` CT; `PPO_agile_faculty` `6.11 m`; `PID_L1` `5.28 m`).

![Zero-Shot Mass Generalization and Capture Offset](../figures/rev8_paper/fig9_rev8_mass_and_capture.png)

---

## 7. Multi-Channel Discrete 1-Cosine Gusts & Steady Crosswinds

To replace the earlier altitude-only gust snippet and test *all* controllers symmetrically, `stress_traces_full.json` injects smooth `1 - cos` pulses (`w(t) = w_steady + sum A_k * 0.5 * (1 - cos(2*pi*(t-t0)/T))`) across two severe gust suites plus a `0 -> 6.0 m/s` steady East crosswind sweep (`100` runs total, `10 Hz` 28-channel telemetry):

| Profile | Controller | N | Surv. | Comp. | CT RMS (m) | Alt RMS (m) | Min IAS (m/s) |
|---|---|---:|---:|---:|---:|---:|---:|
| `sev_6p0` (3 m/s + two 6 m/s) | `PID_L1` | 4 | 100.0% | 100.0% | 3.24 | 0.79 | 8.11 |
| `sev_6p0` | `PID_L1_diff` | 4 | 100.0% | 100.0% | 3.30 | 0.79 | 8.11 |
| `sev_6p0` | `PPO_agile_faculty` | 4 | 75.0% | 75.0% | 7.00 | 1.13 | **7.90** |
| `sev_6p0` | `PPO_s81_best` | 4 | 75.0% | 75.0% | 6.37 | 0.81 | **7.88** |
| `sev_6p0` | `PPO_s81_latest` | 4 | 75.0% | 75.0% | 6.24 | 0.90 | **7.89** |
| `multi_4p` (3.5 m/s + four 5–6 m/s) | `PID_L1` | 4 | 100.0% | 100.0% | 3.18 | 1.03 | 7.90* |
| `multi_4p` | `PID_L1_diff` | 4 | 100.0% | 100.0% | 3.23 | 1.03 | 7.90* |
| `multi_4p` | `PPO_s81_best` | 4 | **25.0%** | **25.0%** | 8.14 | 1.02 | **7.87** |
| `multi_4p` | `PPO_s81_latest` | 4 | **25.0%** | **25.0%** | 8.30 | 1.10 | **7.87** |

*\*Environment terminates on `min_tas` (`TAS < 8.0 m/s`); PID IAS briefly dipped to `7.90 m/s` while TAS remained `>= 8.0 m/s`.*

![Multi-Channel Gust Dynamics & Crosswind Sweep](../figures/rev8_paper/fig5_rev8_gust_and_crosswind.png)

**Exact Failure Mechanism Revealed in Fig. 5(a–e):**
- **Pulse 1 (`25–30 s`, East Gust + `-2.5 m/s` Updraft):** Airspeed surges (`13.3 m/s` on PPO) while altitude climbs `+1.7 m` (PPO) vs. `+3.6 m` (PID); all controllers survive comfortably.
- **Pulse 2 (`75–80 s`, SW Tailwind + `+2.5 m/s` Downdraft):** Just `1.6 s` after onset, airspeed shears downward `>3 m/s`. **All three PPO checkpoints** pull steeply nose-up toward `+10.5 deg` (panel e) even at `100%` throttle to arrest the `-4.0 m` altitude drop, driving kinetic energy straight below the `8.0 m/s` `min_tas` floor (`PPO_agile_faculty`: `7.895 m/s` at `t = 76.56 s`, `PPO_s81_latest`: `7.886 m/s` at `t = 76.66 s`, `PPO_s81_best`: `7.881 m/s` at `t = 76.72 s`). Both `PID_L1` and `PID_L1_diff` clear the floor (`8.105 m/s`) and recover cleanly.
- **Four-Pulse Gust Train (`multi_4p`):** Under repeated gusts, PPO survival collapses to **`25.0%`** (`3/4` `min_tas` failures on `orbit`, `spiral`, and `transit` at `t = 46.5–48.6 s`), while `PID_L1` and `PID_L1_diff` both finish `4/4` (`100%`).
- **Steady Crosswind Sweep (panel f):** `PID_L1` maintains flat `3.60–3.82 m` CT RMS across `0–6.0 m/s` (`4x` training wind cap), whereas `PPO_s81_latest` degrades monotonically `4.88 -> 6.32 -> 7.84 -> 9.67 -> 11.21 m` (missing waypoint completion on `transit` at `4.5` and `6.0 m/s`). *Transparent harness note:* on `cw_3.0..6.0 mps orbit`, overriding `env._wind_field` immediately after `env.reset()` trimmed in calm air induced an instant `t = 0.02 s` tailwind drop (`6.78 / 5.34 / 3.93 m/s` IAS) across **all four** controllers identically; future suites should apply steady wind prior to trim.

---

## 8. Symmetric Left vs. Right One-Engine-Inoperative (OEI) Analysis

Earlier plots examined only straight `left_persistent` flights. Figure 8 below plots the complete symmetric matrix across **both** left and right motors, **both** transient (`15 s`, `t = 40–55 s`) and persistent (`t >= 40 s`) failures, and **both** straight `transit` and banked `orbit` missions.

![Symmetric Left vs. Right OEI Fault Dynamics](../figures/rev8_paper/fig8_rev8_oei_symmetric.png)

1. **Transient `15 s` Faults (`transit`, panel a):** Mirror-symmetric lateral drift (`~ -/+ 8.8 m` on `PID_L1`; `-18.2 / +14.7 m` on `PPO_s81_latest`) followed by smooth recovery to `< 2 m` after thrust returns at `t = 55 s` (`100%` survival/completion everywhere).
2. **Persistent Faults (`transit`, panel b):** `PID_L1` holds a steady crabbed offset (`~ -/+ 9.0 m`, `beta ~ +-8.1 deg`, `alt_err < 0.85 m`) on *both* left and right losses. `PPO_s81_latest` completes `right_persistent_transit` (`13.27 m` CT RMS) yet drifts `-29 m` (peak `-41.67 m`, `1273.4 s` timeout, zero violations) on `left_persistent_transit`.
3. **Outside- vs. Inside-Engine Asymmetry on Clockwise `orbit` (panels c–f):** Because the held-out `orbit` circles **clockwise (right)** (monotonically increasing `yaw_deg` at `+6 deg/s`, positive bank `+11–14 deg`):
   - **Left (Outside) Engine Out:** Produces left yaw (`beta = +11.8` to `+15.0 deg`) compatible with coordinated right banking. `PID_L1` completes cleanly (`2.52 m` CT RMS, `0.65 m` Alt RMS), whereas `PPO_s81_latest` enters growing oscillations and breaches **`-100.04 m` `max_cross_track`** at `t = 174.62 s`.
   - **Right (Inside) Engine Out:** The surviving left (outside) motor drives severe *right* yaw (`beta = -12` to `-17.1 deg`), forcing **all three controllers** into counter-banking oscillations (`-7.8` to `+10.0 deg` roll on `PID_L1`), **`-25 deg` V-tail ruddervator saturation** (panel f), and `95–100%` surviving left-motor load. Extreme sideslip drag depletes energy below level flight, decaying airspeed (`8.50 m/s` PID, `7.96 m/s` PPO) and driving an unavoidable sink through `-30 m` `max_alt_deviation` (`PPO` at `t = 172.04 s`; `PID_L1`/`PID_L1_diff` at `t = 254.24 s`). Note also that `PID_L1_diff` behaves identically to `PID_L1` under OEI because zeroed `health` removes differential restoring torque.

---

## 9. ESP32-S3 Quantization Parity & Pitot/GNSS Sensor Ablations

Calibrating `esp-ppq` (`target="esp32s3"`) on `3,360` closed-loop states and evaluating `3,360` held-out states plus `36` closed-loop rollouts (`8 S7 + 4 S4A` per precision) and `36` sensor-ablation runs yields:
- **`INT16` (`24,224 B` / `23.7 KB`) is the clear target:** Reduces open-loop error `>50x` below `INT8` (`RMSE = 0.000261`, max `0.001652`) and matches `FP32` closed-loop tracking identically (`7.18 m` CT, `0.72 m` Alt, `0.255 m/s` IAS, `100%` `S7` completion). `INT8` (`13,136 B` / `12.8 KB`, `/net/net.2/Gemm` SNR `0.693%`, max `0.092589`) degrades CT RMS `+17.0%` (`8.40 m`) and IAS RMS `+15.3%` (`0.294 m/s`).
- **Pitot Range & Slew Coupling:** `SDP33` (`+-1500 Pa`) utilizes only **`4.85%` FSR** at `11.0 m/s` (`q = 72.7 Pa`), whereas `SDP31` (`+-500 Pa`) triples utilization (`14.54%`). Raising Pitot noise `0.02 -> 5.00 Pa` RMS inflates high-frequency actuator slew RMS **`6.6x` (`0.00666 -> 0.04427`)** through `obs[8]`'s `1.0 m/s` scaling, even though bulk CT stays near `9.0 m`. A `5 s` GNSS outage barely perturbs CT (`9.04 -> 9.12 m`).

![Quantization Parity and Pitot Noise Sensitivity](../figures/rev8_paper/fig6_rev8_quantization_and_pitot.png)

---

## 10. Standalone Terminal Envelopes (`T1` Hand Launch & `L1` Belly Landing)

With `rev8_22.xml` carrying an empty `<ground_reactions />` block and RL training enforcing `min_agl_m = 15.0 m`, our 3-DOF longitudinal + Wieselsberger ground-effect solver (`phi_IGE = (16h/b)^2 / (1 + (16h/b)^2)`) evaluates `246` hand-launch and `108` prop-off belly-landing runs:
- **Hand Launch (`T1`, `1.60 m` release, `0.35 s` arming delay, `0.20 s` ramp):** `rev8_22` (`V_s = 8.58 m/s`, `T/W = 0.495`) clears `15 m` safely across all `4–18 deg` release angles strictly when **`v0 >= 8.5 m/s`** (`57.1%` overall grid rate; `rev8_20`: `8.0 m/s`; `rev8_24`: `9.0 m/s`; `SunnySky X2212`: `8.0 m/s`). Legacy `rev7_pusher_3s` (`T/W = 0.247`) fails `0.0%` of throws up to `10.5 m/s`.
- **Prop-Off Belly Landing (`L1`):** Clean REV8 (`L/D > 22`, `-2.6 deg` glide) floats in ground effect. Adding `+0.022 dCD0` crow/flaperon drag (`-4 deg` to `-6 deg` approach), cutting and folding `ANCF 10x5` blades at **`h <= 2.5 m` AGL** to protect `-0.149 m` tractor tips, and flaring limits mean sink rate to **`0.408–0.441 m/s`** (`100% <= 0.70 m/s`) over `206–209 m` total range (`209.2 m` mean on `rev8_22`, `22.8 m` grass slideout at `mu = 0.45`).

![Hand Launch and Belly Self-Landing Envelopes](../figures/rev8_paper/fig7_rev8_launch_and_landing.png)

---

## 11. Honest Engineering Audit, Threats to Validity & Conclusion

![End-to-End CAD-to-Avionics Pipeline & Audited Gaps](../figures/rev8_paper/diag4_cad_to_avionics.png)

Five concrete repo discrepancies require resolution prior to free flight: (1) bumping `embedded/common/protocol.h` from `{30, 39} x 4` to `44 x 5` for ESP32-S3 HIL testing; (2) enabling `allow_gusts = true`, `gust_gate_stages`, and partial motor-fault randomization to close the `25–75%` PPO gust gap and OEI margin; (3) aligning VSPAERO `X_cg` from `0.307366 m` to `0.303 m` and adding inner-wing tractor slipstream; (4) swapping `SDP33` to low-pass-filtered `SDP31`; and (5) generalizing `stage_id == "S7_waypoints"` hooks in `trainer.py` and decoupling `alive_bonus` progress gating in `fixed_wing_env.py`.

**Threats to Validity:** 3-DOF terminal simulations omit lateral crosswind flare drift and blade-brake latency; OEI (`N=2`) and gust suites (`N=4`) expose deterministic failure modes cleanly but require larger randomized Monte Carlo sweeps for certification; `cw_3.0..6.0 mps orbit` reflects a post-reset tailwind initialization artifact; and `rev8_22` inertias remain provisional estimates pending physical prototype tests.

**Conclusion:** REV8 eliminates the single-pusher thrust ceiling (`+1.126` vs. `+0.0771 m/s` climb margin), excels with `Aeronaut CAM 10x5` folding blades (`105.0 min` endurance + belly-land protection), and quantizes losslessly to `23.7 KB` `INT16` on ESP32-S3. Yet out-of-distribution tests prove that omitting gusts from RL training leaves PPO vulnerable to repeated `6.0 m/s` gusts (`25.0%` survival vs. `100.0%` for `PID_L1`) and that inside-engine OEI failures on clockwise orbits trigger unavoidable `-30 m` energy deficits across both learned and classical controllers—pinpointing exact retraining, sensing, and protocol upgrades required before flight testing.
